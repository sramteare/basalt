// tests/program/batch_round_test.cpp - CPU pin for Runtime::batch_round_part's emitted token lines and call order.

#include "state.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace basalt::program::serve;

static int g_failures = 0;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                               \
        }                                                               \
    } while (0)

#ifdef BASALT_BATCH_ROUND_TEST_OUTPUT_DIR
#define BATCH_ROUND_TEST_OUT_DIR BASALT_BATCH_ROUND_TEST_OUTPUT_DIR
#else
#define BATCH_ROUND_TEST_OUT_DIR "."
#endif

// K16b1-b5 extension points (reserved for the launch/wait split, no code yet):
// - FakeSession can record a launch/wait split for each window without changing the visible BT/BDONE product.
// - FakeRuntime can expose where a future round splits host launch work from model wait work.
// Keep future hooks out of K16b0's assertions; this section marks where later work can extend the fake.

namespace {

constexpr int kVocab = 4096;
constexpr int32_t kEos = 3;
constexpr int kMaxWindow = 6;
constexpr int64_t kContext = 1 << 20;
constexpr int kRoundCap = 10000;

using Session = basalt::model::ModelSession;
using Status = basalt::model::Status;
using Result = basalt::model::Result;
using DecodeReq = basalt::model::DecodeRequest;
using PrefillReq = basalt::model::PrefillRequest;
using WindowParts = basalt::core::WindowParts;
using DraftNeed = Session::DraftNeed;

uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

int32_t model_pick(const std::vector<int32_t>& ctx) {
    uint64_t h = 0x243f6a8885a308d3ULL ^ (uint64_t) ctx.size();
    for (const int32_t t : ctx) {
        h = mix64(h ^ ((uint64_t) (uint32_t) t + 0x9e3779b97f4a7c15ULL));
    }
    const uint64_t idx = h % (uint64_t) (kVocab - 2);
    int32_t v = (int32_t) idx + 1;
    if (v >= kEos) ++v;
    return v;
}

int32_t falsify(int32_t t) {
    for (int32_t off = 1; off <= 2; ++off) {
        const int32_t v = (int32_t) (((uint64_t) (uint32_t) t + (uint64_t) off) % (uint64_t) kVocab);
        if (v != 0 && v != kEos && v != t) return v;
    }
    int32_t v = (int32_t) ((((uint64_t) (uint32_t) t * 3ULL) + 7ULL) % (uint64_t) kVocab);
    if (v == 0 || v == kEos || v == t) v = 1;
    return v;
}

std::vector<int32_t> greedy(const std::vector<int32_t>& prompt, int64_t max_new) {
    std::vector<int32_t> ctx = prompt;
    std::vector<int32_t> out;
    out.reserve((size_t) max_new);
    for (int64_t i = 0; i < max_new; ++i) {
        const int32_t y = model_pick(ctx);
        out.push_back(y);
        ctx.push_back(y);
    }
    return out;
}

enum class CallKind { Begin, Decode, Lone, Kept, DraftBegin, DraftEnd };

const char* call_kind_name(CallKind kind) {
    switch (kind) {
        case CallKind::Begin: return "Begin";
        case CallKind::Decode: return "Decode";
        case CallKind::Lone: return "Lone";
        case CallKind::Kept: return "Kept";
        case CallKind::DraftBegin: return "DraftBegin";
        case CallKind::DraftEnd: return "DraftEnd";
    }
    return "Unknown";
}

struct Call {
    uint64_t seq = 0;
    CallKind kind = CallKind::Begin;
    int window = -1;
    size_t lines_before = 0;
};

uint64_t g_call_seq = 0;

class FakeSession final : public Session {
public:
    explicit FakeSession(std::vector<int32_t> prompt, int rows, std::string capture_path)
        : rows_(rows), capture_path_(std::move(capture_path)) {
        if (prompt.empty()) prompt.push_back(1);
        hist_ = std::move(prompt);
        hist_.pop_back();
    }

    const std::vector<Call>& calls() const { return calls_; }
    int64_t expected_windows() const { return expected_windows_; }
    int64_t expected_offered() const { return expected_offered_; }
    int64_t expected_accepted() const { return expected_accepted_; }
    int64_t batch_decodes() const { return batch_decodes_; }
    int64_t lone_decodes() const { return lone_decodes_; }
    int64_t count_kind(CallKind kind) const {
        int64_t n = 0;
        for (const Call& c : calls_) {
            if (c.kind == kind) ++n;
        }
        return n;
    }
    void set_lone_solo(bool on) { lone_solo_ = on; }

    Result decode_window(const DecodeReq& r) override {
        keep_group_ = std::vector<Session*>{this};
        return decode_and_count(r, CallKind::Decode);
    }

    bool lone_solo() const override { return lone_solo_; }

    Result decode_lone(const DecodeReq& r) override {
        keep_group_ = std::vector<Session*>{this};
        return decode_and_count(r, CallKind::Lone);
    }

    Result prefill_chunk(const PrefillReq&) override {
        return {Status::NotImplemented, "batch_round_test fake session does not prefill"};
    }

    int batch_rows() const override { return rows_; }

    Result decode_batch(Session* const* sessions, const DecodeReq* reqs, int n) override {
        if (n <= 0) return {Status::Error, "decode_batch with no sessions"};
        for (int i = 0; i < n; ++i) {
            if (sessions[i] == nullptr) return {Status::Error, "decode_batch with a null session"};
        }
        const std::vector<Session*> group(sessions, sessions + n);
        for (int i = 0; i < n; ++i) {
            auto* fs = static_cast<FakeSession*>(sessions[i]);
            fs->keep_group_ = group;
            ++fs->batch_decodes_;
            if (const Result r = fs->decode_and_count(reqs[i], CallKind::Decode); !r.ok()) return r;
        }
        return {};
    }

    Result decode_kept(Session* const* sessions, const int* kept, int n) override {
        if (n <= 0) return {Status::Error, "decode_kept with no sessions"};
        for (int i = 0; i < n; ++i) {
            if (sessions[i] == nullptr) return {Status::Error, "decode_kept with a null session"};
        }
        if ((int) keep_group_.size() != n) return {Status::Error, "decode_kept group size does not match the last decode"};
        for (int i = 0; i < n; ++i) {
            if (sessions[i] != keep_group_[(size_t) i]) {
                return {Status::Error, "decode_kept group order does not match the last decode"};
            }
        }
        for (int i = 0; i < n; ++i) {
            auto* fs = static_cast<FakeSession*>(sessions[i]);
            if (const Result r = fs->commit_kept(kept[i]); !r.ok()) return r;
            fs->keep_group_.clear();
        }
        return {};
    }

    int max_window() const override { return kMaxWindow; }
    bool window_cold() const override { return false; }
    bool window_parts(WindowParts& parts) const override { (void) parts; return false; }

    int window_limit(int64_t pos) const override {
        (void) pos;
        ++begins_since_counted_;
        log_call(CallKind::Begin);
        return 0;
    }

    int own_window(const float* chance, int n) const override {
        (void) chance;
        CHECK(n == pending_count_);
        if (n <= 0) return 1;
        return std::min(kMaxWindow, n + 1);
    }

    Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        log_call(CallKind::DraftBegin);
        CHECK(pos == (int64_t) hist_.size());
        CHECK(anchor == next_anchor_);
        if (n < 0) return {Status::Error, "draft_begin with a negative count"};
        if (n > kMaxWindow - 1) return {Status::Error, "draft_begin asked for too many drafts"};
        draft_anchor_ = anchor;
        draft_requested_ = n;
        return {};
    }

    Result draft_batch(Session* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                              int count) override {
        for (int i = 0; i < count; ++i) {
            if (peers[i] == nullptr) return {Status::Error, "draft_batch with a null session"};
            auto* fs = static_cast<FakeSession*>(peers[i]);
            if (const Result r = fs->draft_begin(anchors[i], pos[i], n[i]); !r.ok()) return r;
        }
        return {};
    }

    Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override {
        log_call(CallKind::DraftEnd);
        (void) need;
        if (max_n < 0) return {Status::Error, "draft_end with a negative max_n"};
        const int req = std::min(std::max(draft_requested_, 0), max_n);
        if (req > 0 && (ids == nullptr || conf == nullptr)) {
            return {Status::Error, "draft_end is missing the draft arrays"};
        }
        ++draft_calls_;
        const int truthful = req == 0 ? 0 : (int) (draft_calls_ % (uint64_t) (req + 1));
        std::vector<int32_t> ctx = hist_;
        ctx.push_back(draft_anchor_);
        for (int j = 0; j < req; ++j) {
            const int32_t t = model_pick(ctx);
            ids[j] = j < truthful ? t : falsify(t);
            conf[j] = 0.9f;
            ctx.push_back(t);
        }
        pending_count_ = req;
        pending_truth_ = truthful;
        draft_requested_ = 0;
        n = req;
        return {};
    }

private:
    size_t emitted_lines() const {
        if (capture_path_.empty()) return 0;
        std::ifstream in(capture_path_, std::ios::binary);
        size_t n = 0;
        char ch = 0;
        while (in.get(ch)) {
            if (ch == '\n') ++n;
        }
        return n;
    }

    int call_window(CallKind kind) const {
        return kind == CallKind::Begin || kind == CallKind::Decode || kind == CallKind::Lone ? (int) expected_windows_
                                                                                              : (int) expected_windows_ - 1;
    }

    void log_call(CallKind kind) const { calls_.push_back(Call{g_call_seq++, kind, call_window(kind), emitted_lines()}); }

    Result run_decode(const DecodeReq& r) {
        if (r.tokens == nullptr || r.n_tokens <= 0) return {Status::Error, "decode_window with no tokens"};
        CHECK(r.pos == (int64_t) hist_.size());
        std::vector<int32_t> ctx = hist_;
        last_out_.assign((size_t) r.n_tokens, -1);
        for (int i = 0; i < r.n_tokens; ++i) {
            ctx.push_back(r.tokens[i]);
            const int32_t y = model_pick(ctx);
            last_out_[(size_t) i] = y;
            if (r.row_tokens != nullptr) {
                r.row_tokens[i] = y;
            } else if (i + 1 == r.n_tokens) {
                if (r.next_token == nullptr) return {Status::Error, "decode_window missing next_token"};
                *r.next_token = y;
            }
        }
        last_row_.assign(r.tokens, r.tokens + r.n_tokens);
        return {};
    }

    void count_window(int T) {
        begins_since_counted_ = 0;
        ++expected_windows_;
        expected_offered_ += T - 1;
        expected_accepted_ += std::min(T - 1, std::max(0, pending_truth_));
    }

    Result decode_and_count(const DecodeReq& r, CallKind kind) {
        log_call(kind);
        if (kind == CallKind::Lone) ++lone_decodes_;
        const int offered = r.n_tokens - 1;
        const bool share_capped = begins_since_counted_ > 1 && offered < pending_count_;
        CHECK(offered == pending_count_ || share_capped);
        if (const Result res = run_decode(r); !res.ok()) return res;
        count_window(r.n_tokens);
        return {};
    }

    Result commit_kept(int k) {
        log_call(CallKind::Kept);
        if (k < 1) return {Status::Error, "decode_kept with no kept row"};
        if (k > (int) last_row_.size()) return {Status::Error, "decode_kept kept more rows than decoded"};
        hist_.insert(hist_.end(), last_row_.begin(), last_row_.begin() + k);
        next_anchor_ = k > 0 ? last_out_[(size_t) (k - 1)] : -1;
        last_row_.clear();
        last_out_.clear();
        pending_count_ = 0;
        return {};
    }

    int rows_ = 0;
    std::string capture_path_;
    std::vector<int32_t> hist_;
    std::vector<int32_t> last_row_;
    std::vector<int32_t> last_out_;
    std::vector<Session*> keep_group_;
    mutable std::vector<Call> calls_;
    int64_t expected_windows_ = 0;
    int64_t expected_offered_ = 0;
    int64_t expected_accepted_ = 0;
    int32_t draft_anchor_ = 0;
    int32_t next_anchor_ = -1;
    int draft_requested_ = 0;
    int pending_count_ = 0;
    int pending_truth_ = 0;
    mutable int begins_since_counted_ = 0;
    uint64_t draft_calls_ = 0;
    int64_t batch_decodes_ = 0;
    int64_t lone_decodes_ = 0;
    bool lone_solo_ = false;
};

void check_call_order(int slot, const std::vector<Call>& calls, const char* case_name) {
    int state = 0;
    for (const Call& c : calls) {
        const int state_before = state;
        bool ok = true;
        switch (c.kind) {
            case CallKind::Begin:
                ok = state == 0 || state == 1 || state == 3 || state == 5;
                state = 1;
                break;
            case CallKind::Decode:
            case CallKind::Lone:
                ok = state == 1;
                state = 2;
                break;
            case CallKind::Kept:
                ok = state == 2;
                state = 3;
                break;
            case CallKind::DraftBegin:
                ok = state == 3;
                state = 4;
                break;
            case CallKind::DraftEnd:
                ok = state == 4;
                state = 5;
                break;
        }
        if (!ok) {
            std::fprintf(stderr,
                         "FAIL call order %s slot %d: seq %llu state before %d, after %d, call %s window %d\n",
                         case_name, slot, (unsigned long long) c.seq, state_before, state, call_kind_name(c.kind),
                         c.window);
            ++g_failures;
        }
    }
    if (state != 3 && state != 5) {
        std::fprintf(stderr, "FAIL call order %s slot %d: final state %d, want 3 or 5\n", case_name, slot, state);
        ++g_failures;
    }
}

struct SlotProtocol {
    std::vector<int32_t> tokens;
    bool done = false;
    std::string fin;
    int64_t produced = -1;
    int64_t accepted = -1;
    int64_t offered = -1;
    int64_t windows = -1;
    uint64_t last_bt = 0;
    uint64_t done_seq = 0;
    std::vector<uint64_t> bt_seq;
};

struct EmittedLine {
    uint64_t seq = 0;
    int slot = -1;
    bool done = false;
};

struct ParsedProtocol {
    std::vector<SlotProtocol> slots;
    std::vector<EmittedLine> lines;
    bool err = false;
};

void parse_protocol(const std::string& text, size_t slots, ParsedProtocol& out) {
    out.slots.resize(slots);
    std::istringstream in(text);
    std::string line;
    uint64_t seq = 0;
    while (std::getline(in, line)) {
        ++seq;
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string tag;
        if (!(iss >> tag)) continue;
        if (tag == "ERR") {
            out.err = true;
            break;
        }
        if (tag == "BT") {
            int b = -1;
            if (!(iss >> b) || b < 0 || (size_t) b >= out.slots.size()) {
                CHECK(false);
                continue;
            }
            auto& sp = out.slots[(size_t) b];
            if (sp.done) {
                CHECK(false);
                continue;
            }
            int32_t y = 0;
            while (iss >> y) sp.tokens.push_back(y);
            sp.last_bt = seq;
            sp.bt_seq.push_back(seq);
            out.lines.push_back(EmittedLine{seq, b, false});
        } else if (tag == "BDONE") {
            int b = -1;
            long long produced = 0;
            std::string fin;
            double ms = 0.0;
            long long accepted = 0;
            long long offered = 0;
            long long windows = 0;
            if (!(iss >> b >> produced >> fin >> ms >> accepted >> offered >> windows) || b < 0 ||
                (size_t) b >= out.slots.size()) {
                CHECK(false);
                continue;
            }
            auto& sp = out.slots[(size_t) b];
            if (sp.done) {
                CHECK(false);
                continue;
            }
            sp.done = true;
            sp.fin = fin;
            sp.produced = produced;
            sp.accepted = accepted;
            sp.offered = offered;
            sp.windows = windows;
            sp.done_seq = seq;
            if (sp.last_bt != 0) CHECK(sp.last_bt < sp.done_seq);
            out.lines.push_back(EmittedLine{seq, b, true});
        }
    }
}

std::string read_capture(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

struct Capture {
    std::string path;
    explicit Capture(std::string p) : path(std::move(p)) {
        std::remove(path.c_str());
        if (std::freopen(path.c_str(), "w", stdout) == nullptr) CHECK(false);
    }
    ~Capture() { std::remove(path.c_str()); }
};

class FakeRuntime final : public Runtime {
public:
    std::vector<std::unique_ptr<FakeSession>> sessions;
    std::vector<bool> kv_wait_;
    std::vector<int> card_override_;

    FakeRuntime(basalt::program::CommonOptions& options, basalt::core::ModelFile& file, std::string& error,
                const int64_t& vocab, std::optional<basalt::program::grammar::PackVocab>& vocab_tables)
        : Runtime(options, file, error, vocab, vocab_tables) {}

    using Runtime::batch_round;
    using Runtime::batch_round_part;

    bool slot_ready(int b) override {
        return b < 0 || (size_t) b >= kv_wait_.size() || !kv_wait_[(size_t) b];
    }

    int slot_card(int b) const override {
        if (b < 0 || (size_t) b >= card_override_.size()) return 0;
        return card_override_[(size_t) b];
    }

    basalt::model::ModelSession& slot_session(int b) override {
        if (b < 0 || (size_t) b >= sessions.size()) std::abort();
        return *sessions[(size_t) b];
    }
    int64_t slot_context(int) const override { return kContext; }

    int init_before_input() override { std::abort(); }
    int init_after_input() override { std::abort(); }
    void print_info() override { std::abort(); }
    bool next_batch_window() override { std::abort(); }
    void probe_command(const std::string&, std::string&) override { std::abort(); }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { std::abort(); }
    void sleep_command(bool, std::string&) override { std::abort(); }
    void between_requests(const std::string&) override { std::abort(); }
    Flow run_request() override { std::abort(); }
    bool park_current(size_t, int64_t) override { std::abort(); }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { std::abort(); }
    bool copy_to_slot(int, const std::vector<int32_t>&, int64_t, std::string&, std::optional<CardHold>*,
                      int* = nullptr) override {
        std::abort();
    }
    bool slot0_solo() const override { std::abort(); }
    void enc_command(const std::string&) override { std::abort(); }
    size_t spill_to_disk(bool, size_t) override { std::abort(); }
    bool park_idle_engine(std::string&) override { std::abort(); }
    int64_t disk_min_tokens() const override { std::abort(); }
};

struct OrderEvent {
    uint64_t seq = 0;
    int slot = -1;
    int window = -1;
    CallKind kind = CallKind::Begin;
    size_t lines = 0;
};

struct OrderGroup {
    size_t base = 0;
    std::vector<OrderEvent> pre;
    std::vector<OrderEvent> draft_end;
    bool saw_draft_end = false;
};

void check_global_order(const FakeRuntime& rt, const ParsedProtocol& parsed, const char* case_name) {
    std::vector<OrderEvent> events;
    for (size_t i = 0; i < rt.sessions.size(); ++i) {
        for (const Call& c : rt.sessions[i]->calls()) {
            events.push_back(OrderEvent{c.seq, (int) i, c.window, c.kind, c.lines_before});
        }
    }
    std::sort(events.begin(), events.end(), [](const OrderEvent& a, const OrderEvent& b) { return a.seq < b.seq; });

    std::vector<OrderGroup> groups;
    for (const OrderEvent& e : events) {
        if (e.kind == CallKind::DraftEnd) {
            if (groups.empty()) {
                CHECK(false);
                continue;
            }
            groups.back().draft_end.push_back(e);
            groups.back().saw_draft_end = true;
            continue;
        }
        if (groups.empty() || groups.back().base != e.lines || groups.back().saw_draft_end) {
            groups.push_back(OrderGroup{e.lines, {}, {}, false});
        }
        groups.back().pre.push_back(e);
    }

    std::vector<uint64_t> checked_bt;
    for (size_t g = 0; g < groups.size(); ++g) {
        const OrderGroup& group = groups[g];
        bool saw_decode = false;
        bool saw_kept = false;
        bool saw_draft_begin = false;
        for (const OrderEvent& e : group.pre) {
            bool ok = true;
            switch (e.kind) {
                case CallKind::Begin:
                    ok = !saw_decode && !saw_kept && !saw_draft_begin;
                    break;
                case CallKind::Decode:
                case CallKind::Lone:
                    ok = !saw_kept && !saw_draft_begin;
                    saw_decode = true;
                    break;
                case CallKind::Kept:
                    ok = saw_decode && !saw_draft_begin;
                    saw_kept = true;
                    break;
                case CallKind::DraftBegin:
                    ok = saw_kept;
                    saw_draft_begin = true;
                    break;
                case CallKind::DraftEnd:
                    ok = false;
                    break;
            }
            CHECK(ok);
        }
        CHECK(saw_decode);

        const size_t next_base = g + 1 < groups.size() ? groups[g + 1].base : 0;
        for (const OrderEvent& e : group.pre) {
            if (e.kind != CallKind::Decode && e.kind != CallKind::Lone) continue;
            if (e.slot < 0 || e.window < 0 || (size_t) e.slot >= parsed.slots.size() ||
                (size_t) e.window >= parsed.slots[(size_t) e.slot].bt_seq.size()) {
                CHECK(false);
                continue;
            }
            const uint64_t bt = parsed.slots[(size_t) e.slot].bt_seq[(size_t) e.window];
            CHECK(bt > group.base);
            if (g + 1 < groups.size()) CHECK(bt <= next_base);
            checked_bt.push_back(bt);
        }
        std::sort(checked_bt.begin(), checked_bt.end());
        const auto last = std::unique(checked_bt.begin(), checked_bt.end());
        CHECK(last == checked_bt.end());
        checked_bt.erase(last, checked_bt.end());

        for (const OrderEvent& e : group.draft_end) {
            CHECK(saw_draft_begin);
            CHECK(e.lines > group.base);
            if (e.slot < 0 || e.window < 0 || (size_t) e.slot >= parsed.slots.size() ||
                (size_t) e.window >= parsed.slots[(size_t) e.slot].bt_seq.size()) {
                CHECK(false);
                continue;
            }
            const uint64_t bt = parsed.slots[(size_t) e.slot].bt_seq[(size_t) e.window];
            CHECK(e.lines == bt);
            if (parsed.slots[(size_t) e.slot].done) CHECK(parsed.slots[(size_t) e.slot].done_seq > e.lines);
        }
    }

    size_t bt_lines = 0;
    for (const EmittedLine& l : parsed.lines) {
        if (!l.done) ++bt_lines;
    }
    CHECK(checked_bt.size() == bt_lines);
    (void) case_name;
}

struct Golden {
    int64_t produced = 0;
    int64_t offered = 0;
    int64_t accepted = 0;
    int64_t windows = 0;
};

struct SlotSetup {
    std::vector<int32_t> prompt;
    int64_t max_new = 1;
    Golden golden;
};

void init_slot(FakeRuntime& rt, size_t i, const SlotSetup& setup) {
    auto& sl = rt.bs[i];
    sl.active = true;
    sl.stop = false;
    sl.x = setup.prompt.back();
    sl.p = (int64_t) setup.prompt.size() - 1;
    sl.produced = 0;
    sl.max_new = setup.max_new;
    sl.t0 = Clock::now();
    sl.ids.assign(setup.prompt.begin(), setup.prompt.end() - 1);
    sl.pen_n = 0;
    sl.lp_top = -1;
    sl.cached = false;
    sl.sfx.reset();
    rt.slot_sampling[i] = {};
}

bool run_active(FakeRuntime& rt, std::vector<int>& active, const char* case_name, int stop_slot = -1,
                int stop_round = -1) {
    int rounds = 0;
    while (!active.empty()) {
        if (++rounds > kRoundCap) {
            std::fprintf(stderr, "FAIL round cap hit: %s\n", case_name);
            ++g_failures;
            return false;
        }
        if (stop_slot >= 0 && rounds == stop_round) rt.bs[(size_t) stop_slot].stop = true;
        if (!rt.batch_round_part(active)) {
            CHECK(false);
            return false;
        }
        for (auto it = active.begin(); it != active.end();) {
            if (!rt.bs[(size_t) *it].active)
                it = active.erase(it);
            else
                ++it;
        }
    }
    return true;
}

bool run_batch_rounds(FakeRuntime& rt, const char* case_name, int stop_slot = -1, int stop_round = -1) {
    int rounds = 0;
    const auto any_active = [&rt]() {
        for (const auto& sl : rt.bs)
            if (sl.active) return true;
        return false;
    };
    while (any_active()) {
        if (++rounds > kRoundCap) {
            std::fprintf(stderr, "FAIL round cap hit: %s\n", case_name);
            ++g_failures;
            return false;
        }
        if (stop_slot >= 0 && rounds == stop_round) rt.bs[(size_t) stop_slot].stop = true;
        if (!rt.batch_round()) {
            CHECK(false);
            return false;
        }
    }
    return true;
}

void verify_simple(const char* case_name, const std::vector<SlotSetup>& setups, const FakeRuntime& rt,
                   const ParsedProtocol& parsed) {
    for (size_t i = 0; i < setups.size(); ++i) {
        const auto& sp = parsed.slots[i];
        const auto& fs = *rt.sessions[i];
        CHECK(sp.done);
        CHECK(sp.produced == (long long) sp.tokens.size());
        const auto full = greedy(setups[i].prompt, setups[i].max_new);
        CHECK(sp.tokens.size() == full.size());
        if (sp.tokens.size() <= full.size()) CHECK(std::equal(sp.tokens.begin(), sp.tokens.end(), full.begin()));
        CHECK(sp.fin == "length");
        CHECK(sp.produced == (long long) setups[i].max_new);
        CHECK(sp.produced == (long long) setups[i].golden.produced);
        CHECK(sp.offered == (long long) setups[i].golden.offered);
        CHECK(sp.accepted == (long long) setups[i].golden.accepted);
        CHECK(sp.windows == (long long) setups[i].golden.windows);
        CHECK(sp.last_bt != 0);
        CHECK(sp.last_bt < sp.done_seq);
        CHECK(sp.accepted == fs.expected_accepted());
        CHECK(sp.offered == fs.expected_offered());
        CHECK(sp.windows == fs.expected_windows());
        CHECK(fs.expected_offered() == setups[i].golden.offered);
        CHECK(fs.expected_accepted() == setups[i].golden.accepted);
        CHECK(fs.expected_windows() == setups[i].golden.windows);
        CHECK(fs.expected_offered() > 0);
        CHECK(fs.expected_accepted() > 0);
        CHECK(fs.expected_windows() > 1);
        CHECK(sp.bt_seq.size() == (size_t) sp.windows);
        CHECK(!rt.bs[i].active);
        if (setups.size() > 1) CHECK(fs.batch_decodes() > 0);
        check_call_order((int) i, fs.calls(), case_name);
    }
    check_global_order(rt, parsed, case_name);
}

void verify_stopped(const char* case_name, const std::vector<SlotSetup>& setups, const FakeRuntime& rt,
                    const ParsedProtocol& parsed, int stop_slot) {
    for (size_t i = 0; i < setups.size(); ++i) {
        const auto& sp = parsed.slots[i];
        const auto& fs = *rt.sessions[i];
        CHECK(sp.done);
        CHECK(sp.produced == (long long) sp.tokens.size());
        const auto full = greedy(setups[i].prompt, setups[i].max_new);
        CHECK(sp.tokens.size() <= full.size());
        if (sp.tokens.size() <= full.size()) CHECK(std::equal(sp.tokens.begin(), sp.tokens.end(), full.begin()));
        CHECK(sp.last_bt != 0);
        CHECK(sp.last_bt < sp.done_seq);
        if ((int) i == stop_slot) {
            CHECK(sp.fin == "cancel");
            CHECK(sp.produced > 0);
            CHECK(sp.produced < (long long) setups[i].max_new);
            CHECK(fs.expected_windows() >= 1);
            if (setups.size() == 1) CHECK(sp.last_bt + 1 == sp.done_seq);
        } else {
            CHECK(sp.fin == "length");
            CHECK(sp.produced == (long long) setups[i].max_new);
            CHECK(sp.tokens.size() == full.size());
        }
        CHECK(sp.produced == (long long) setups[i].golden.produced);
        CHECK(sp.offered == (long long) setups[i].golden.offered);
        CHECK(sp.accepted == (long long) setups[i].golden.accepted);
        CHECK(sp.windows == (long long) setups[i].golden.windows);
        CHECK(sp.accepted == fs.expected_accepted());
        CHECK(sp.offered == fs.expected_offered());
        CHECK(sp.windows == fs.expected_windows());
        CHECK(fs.expected_offered() == setups[i].golden.offered);
        CHECK(fs.expected_accepted() == setups[i].golden.accepted);
        CHECK(fs.expected_windows() == setups[i].golden.windows);
        if ((int) i == stop_slot) {
            CHECK(fs.expected_offered() >= 0);
            CHECK(fs.expected_accepted() >= 0);
        } else {
            CHECK(fs.expected_offered() > 0);
            CHECK(fs.expected_accepted() > 0);
        }
        CHECK(sp.bt_seq.size() == (size_t) sp.windows);
        CHECK(!rt.bs[i].active);
        if (setups.size() > 1) CHECK(fs.batch_decodes() > 0);
        check_call_order((int) i, fs.calls(), case_name);
    }
    check_global_order(rt, parsed, case_name);
}

void run_case(const char* case_name, const std::vector<SlotSetup>& setups, int batch_rows, int stop_slot = -1,
              int stop_round = -1, bool use_batch_round = false, bool force_lone_all = false) {
    std::string capture_path = std::string(BATCH_ROUND_TEST_OUT_DIR) + "/batch_round_test_" + case_name + "_" +
                               std::to_string((long long) getpid()) + ".capture";
    Capture capture(capture_path);
    const int failures_before = g_failures;

    basalt::program::CommonOptions opts;
    opts.eos_ids.clear();
    opts.prompt_cache = 0;
    opts.max_context = kContext;

    basalt::core::ModelFile file;
    std::string error;
    int64_t vocab = kVocab;
    std::optional<basalt::program::grammar::PackVocab> vocab_tables;

    FakeRuntime rt(opts, file, error, vocab, vocab_tables);
    rt.bs.resize(setups.size());
    rt.slot_sampling.resize(setups.size());
    rt.bpolicy.emplace(basalt::spec::DraftPolicy::kMaxT, 0.03, false);

    for (size_t i = 0; i < setups.size(); ++i) {
        init_slot(rt, i, setups[i]);
        auto sess = std::make_unique<FakeSession>(setups[i].prompt, batch_rows, capture_path);
        if (force_lone_all) sess->set_lone_solo(true);
        rt.sessions.push_back(std::move(sess));
    }

    std::vector<int> active;
    for (size_t i = 0; i < setups.size(); ++i) active.push_back((int) i);

    const bool ran = use_batch_round ? run_batch_rounds(rt, case_name, stop_slot, stop_round)
                                     : run_active(rt, active, case_name, stop_slot, stop_round);
    CHECK(ran);

    const std::string text = read_capture(capture_path);
    ParsedProtocol parsed;
    parse_protocol(text, setups.size(), parsed);
    CHECK(!parsed.err);
    if (stop_slot >= 0)
        verify_stopped(case_name, setups, rt, parsed, stop_slot);
    else
        verify_simple(case_name, setups, rt, parsed);

    if (force_lone_all) {
        for (size_t i = 0; i < setups.size(); ++i) {
            const auto& fs = *rt.sessions[i];
            CHECK(fs.count_kind(CallKind::Decode) == 0);
            CHECK(fs.count_kind(CallKind::Lone) == fs.expected_windows());
            CHECK(fs.lone_decodes() == fs.expected_windows());
            CHECK(fs.batch_decodes() == 0);
        }
    } else {
        for (size_t i = 0; i < setups.size(); ++i) {
            CHECK(rt.sessions[i]->count_kind(CallKind::Lone) == 0);
        }
    }

    if (g_failures != failures_before) {
        std::fprintf(stderr, "FAIL %s capture follows\n", case_name);
        std::fflush(stdout);
        std::fwrite(text.data(), 1, text.size(), stderr);
        std::fflush(stderr);
    }
    std::fprintf(stderr, "batch_round_test %s reached end\n", case_name);
}

struct RoundMark {
    uint64_t first = 0;
    uint64_t last = 0;
    int active_on_card = 0;
};

ParsedProtocol run_join_leave(const std::vector<SlotSetup>& setups, int batch_rows, int join_round, bool enable_lone,
                              const char* case_name, std::vector<RoundMark>* marks) {
    if (setups.size() != 2) {
        CHECK(false);
        return {};
    }

    std::string capture_path = std::string(BATCH_ROUND_TEST_OUT_DIR) + "/batch_round_test_" + case_name + "_" +
                               std::to_string((long long) getpid()) + ".capture";
    Capture capture(capture_path);
    const int failures_before = g_failures;

    basalt::program::CommonOptions opts;
    opts.eos_ids.clear();
    opts.prompt_cache = 0;
    opts.max_context = kContext;

    basalt::core::ModelFile file;
    std::string error;
    int64_t vocab = kVocab;
    std::optional<basalt::program::grammar::PackVocab> vocab_tables;

    FakeRuntime rt(opts, file, error, vocab, vocab_tables);
    rt.bs.resize(setups.size());
    rt.slot_sampling.resize(setups.size());
    rt.bpolicy.emplace(basalt::spec::DraftPolicy::kMaxT, 0.03, false);

    init_slot(rt, 0, setups[0]);
    rt.bs[1].active = false;
    rt.bs[1].stop = false;
    for (size_t i = 0; i < setups.size(); ++i) {
        auto sess = std::make_unique<FakeSession>(setups[i].prompt, batch_rows, capture_path);
        sess->set_lone_solo(enable_lone);
        rt.sessions.push_back(std::move(sess));
    }

    const auto active_slots = [&rt]() {
        std::vector<int> a;
        for (size_t i = 0; i < rt.bs.size(); ++i) {
            if (rt.bs[i].active) a.push_back((int) i);
        }
        return a;
    };

    int rounds = 0;
    while (true) {
        std::vector<int> active = active_slots();
        if (active.empty()) break;
        if (++rounds > kRoundCap) {
            std::fprintf(stderr, "FAIL round cap hit: %s\n", case_name);
            ++g_failures;
            break;
        }
        if (rounds == join_round) {
            CHECK(!rt.bs[1].active);
            init_slot(rt, 1, setups[1]);
        }
        active = active_slots();
        CHECK(!active.empty());
        RoundMark mark{g_call_seq, 0, (int) active.size()};
        if (!rt.batch_round_part(active)) {
            CHECK(false);
            break;
        }
        mark.last = g_call_seq;
        if (marks) marks->push_back(mark);
    }

    std::fflush(stdout);
    const std::string text = read_capture(capture_path);
    ParsedProtocol parsed;
    parse_protocol(text, setups.size(), parsed);
    CHECK(!parsed.err);

    for (size_t i = 0; i < setups.size(); ++i) {
        const auto& sp = parsed.slots[i];
        const auto& fs = *rt.sessions[i];
        const auto full = greedy(setups[i].prompt, setups[i].max_new);
        CHECK(sp.done);
        CHECK(sp.fin == "length");
        CHECK(sp.produced == (long long) sp.tokens.size());
        CHECK(sp.produced == (long long) setups[i].max_new);
        CHECK(sp.tokens.size() == full.size());
        if (sp.tokens.size() <= full.size()) CHECK(std::equal(sp.tokens.begin(), sp.tokens.end(), full.begin()));
        CHECK(sp.last_bt != 0);
        CHECK(sp.last_bt < sp.done_seq);
        CHECK(sp.accepted == fs.expected_accepted());
        CHECK(sp.offered == fs.expected_offered());
        CHECK(sp.windows == fs.expected_windows());
        CHECK(sp.bt_seq.size() == (size_t) sp.windows);
        CHECK(fs.expected_offered() > 0);
        CHECK(fs.expected_accepted() > 0);
        CHECK(fs.expected_windows() > 1);
        CHECK(!rt.bs[i].active);
        check_call_order((int) i, fs.calls(), case_name);
    }
    check_global_order(rt, parsed, case_name);
    if (!enable_lone) {
        for (const auto& sess : rt.sessions) CHECK(sess->count_kind(CallKind::Lone) == 0);
    }

    if (marks) {
        int solo_before = 0, batched = 0, solo_after = 0;
        bool seen_batch = false;
        for (const RoundMark& m : *marks) {
            int lone_calls = 0, decode_calls = 0;
            for (const auto& sess : rt.sessions) {
                for (const Call& c : sess->calls()) {
                    if (c.seq < m.first || c.seq >= m.last) continue;
                    if (c.kind == CallKind::Lone) ++lone_calls;
                    else if (c.kind == CallKind::Decode) ++decode_calls;
                }
            }
            if (m.active_on_card == 1) {
                CHECK(lone_calls == 1);
                CHECK(decode_calls == 0);
                if (seen_batch) ++solo_after;
                else ++solo_before;
            } else {
                CHECK(decode_calls == m.active_on_card);
                CHECK(lone_calls == 0);
                seen_batch = true;
                ++batched;
            }
        }
        CHECK(solo_before >= 1);
        CHECK(batched >= 1);
        CHECK(solo_after >= 1);
    }

    if (g_failures != failures_before) {
        std::fprintf(stderr, "FAIL %s capture follows\n", case_name);
        std::fflush(stdout);
        std::fwrite(text.data(), 1, text.size(), stderr);
        std::fflush(stderr);
    }
    std::fprintf(stderr, "batch_round_test %s reached end\n", case_name);
    return parsed;
}

void run_case_g_join_leave() {
    std::vector<SlotSetup> setups = {
        {{std::vector<int32_t>{11, 23, 37, 59}, 12, {}}, {std::vector<int32_t>{101, 7, 211}, 4, {}}},
    };
    const ParsedProtocol batch = run_join_leave(setups, 8, 3, false, "g_join_leave_batch", nullptr);
    std::vector<RoundMark> marks;
    const ParsedProtocol lone = run_join_leave(setups, 8, 3, true, "g_join_leave_lone", &marks);
    CHECK(batch.slots[1].done_seq < batch.slots[0].done_seq);
    CHECK(lone.slots[1].done_seq < lone.slots[0].done_seq);
    for (size_t i = 0; i < setups.size(); ++i) {
        const auto& a = batch.slots[i];
        const auto& b = lone.slots[i];
        CHECK(a.tokens == b.tokens);
        CHECK(a.fin == b.fin);
        CHECK(a.produced == b.produced);
        CHECK(a.offered == b.offered);
        CHECK(a.accepted == b.accepted);
        CHECK(a.windows == b.windows);
        CHECK(a.bt_seq.size() == (size_t) b.windows);
        CHECK(b.bt_seq.size() == (size_t) b.windows);
    }
}

void run_case_h_kv_wait() {
    std::vector<SlotSetup> setups;
    setups.reserve(2);
    SlotSetup s0;
    s0.prompt = std::vector<int32_t>{11, 23, 37, 59};
    s0.max_new = 7;
    setups.push_back(s0);
    SlotSetup s1;
    s1.prompt = std::vector<int32_t>{101, 7, 211};
    s1.max_new = 7;
    setups.push_back(s1);
    std::string capture_path = std::string(BATCH_ROUND_TEST_OUT_DIR) + "/batch_round_test_h_kv_wait_" +
                               std::to_string((long long) getpid()) + ".capture";
    Capture capture(capture_path);
    const int failures_before = g_failures;

    basalt::program::CommonOptions opts;
    opts.eos_ids.clear();
    opts.prompt_cache = 0;
    opts.max_context = kContext;

    basalt::core::ModelFile file;
    std::string error;
    int64_t vocab = kVocab;
    std::optional<basalt::program::grammar::PackVocab> vocab_tables;

    FakeRuntime rt(opts, file, error, vocab, vocab_tables);
    rt.bs.resize(setups.size());
    rt.slot_sampling.resize(setups.size());
    rt.bpolicy.emplace(basalt::spec::DraftPolicy::kMaxT, 0.03, false);

    for (size_t i = 0; i < setups.size(); ++i) {
        init_slot(rt, i, setups[i]);
        auto sess = std::make_unique<FakeSession>(setups[i].prompt, 8, capture_path);
        sess->set_lone_solo(true);
        rt.sessions.push_back(std::move(sess));
    }
    rt.kv_wait_.assign(setups.size(), false);
    rt.kv_wait_[1] = true;

    bool slot0_done = false;
    for (int round = 0; round < 32 && !slot0_done; ++round) {
        if (!rt.batch_round()) {
            CHECK(false);
            break;
        }
        if (!rt.bs[0].active) slot0_done = true;
    }
    CHECK(slot0_done);

    std::fflush(stdout);
    const std::string text = read_capture(capture_path);
    ParsedProtocol parsed;
    parse_protocol(text, setups.size(), parsed);
    CHECK(!parsed.err);
    const auto& sp0 = parsed.slots[0];
    const auto& sp1 = parsed.slots[1];
    const auto& fs0 = *rt.sessions[0];
    const auto& fs1 = *rt.sessions[1];
    const auto full0 = greedy(setups[0].prompt, setups[0].max_new);

    CHECK(sp0.done);
    CHECK(sp0.fin == "length");
    CHECK(sp0.produced == (long long) sp0.tokens.size());
    CHECK(sp0.produced == (long long) setups[0].max_new);
    CHECK(sp0.tokens.size() == full0.size());
    if (sp0.tokens.size() <= full0.size()) CHECK(std::equal(sp0.tokens.begin(), sp0.tokens.end(), full0.begin()));
    CHECK(sp0.last_bt != 0);
    CHECK(sp0.last_bt < sp0.done_seq);
    CHECK(sp0.accepted == fs0.expected_accepted());
    CHECK(sp0.offered == fs0.expected_offered());
    CHECK(sp0.windows == fs0.expected_windows());
    CHECK(sp0.bt_seq.size() == (size_t) sp0.windows);
    CHECK(fs0.expected_offered() > 0);
    CHECK(fs0.expected_accepted() > 0);
    CHECK(fs0.expected_windows() > 1);
    CHECK(fs0.count_kind(CallKind::Decode) == fs0.expected_windows());
    CHECK(fs0.count_kind(CallKind::Lone) == 0);
    CHECK(fs0.lone_decodes() == 0);
    CHECK(fs0.batch_decodes() == 0);
    CHECK(fs1.calls().empty());
    CHECK(fs1.expected_windows() == 0);
    CHECK(fs1.lone_decodes() == 0);
    CHECK(fs1.batch_decodes() == 0);
    CHECK(!rt.bs[0].active);
    CHECK(rt.bs[1].active);
    CHECK(!sp1.done);
    check_call_order(0, fs0.calls(), "h_kv_wait");
    check_global_order(rt, parsed, "h_kv_wait");

    if (g_failures != failures_before) {
        std::fprintf(stderr, "FAIL h_kv_wait capture follows\n");
        std::fflush(stdout);
        std::fwrite(text.data(), 1, text.size(), stderr);
        std::fflush(stderr);
    }
    std::fprintf(stderr, "batch_round_test h_kv_wait reached end\n");
}

void run_case_i_two_cards() {
    std::vector<SlotSetup> setups;
    setups.reserve(2);
    SlotSetup s0;
    s0.prompt = std::vector<int32_t>{101, 7, 211};
    s0.max_new = 5;
    setups.push_back(s0);
    SlotSetup s1;
    s1.prompt = std::vector<int32_t>{43, 199, 23, 31};
    s1.max_new = 7;
    setups.push_back(s1);
    std::string capture_path = std::string(BATCH_ROUND_TEST_OUT_DIR) + "/batch_round_test_i_two_cards_" +
                               std::to_string((long long) getpid()) + ".capture";
    Capture capture(capture_path);
    const int failures_before = g_failures;

    basalt::program::CommonOptions opts;
    opts.eos_ids.clear();
    opts.prompt_cache = 0;
    opts.max_context = kContext;

    basalt::core::ModelFile file;
    std::string error;
    int64_t vocab = kVocab;
    std::optional<basalt::program::grammar::PackVocab> vocab_tables;

    FakeRuntime rt(opts, file, error, vocab, vocab_tables);
    rt.bs.resize(setups.size());
    rt.slot_sampling.resize(setups.size());
    rt.bpolicy.emplace(basalt::spec::DraftPolicy::kMaxT, 0.03, false);

    for (size_t i = 0; i < setups.size(); ++i) {
        init_slot(rt, i, setups[i]);
        auto sess = std::make_unique<FakeSession>(setups[i].prompt, 8, capture_path);
        sess->set_lone_solo(true);
        rt.sessions.push_back(std::move(sess));
    }
    rt.card_override_ = {0, 1};

    for (int round = 0; round < 32 && (rt.bs[0].active || rt.bs[1].active); ++round) {
        if (rt.bs[0].active) {
            const std::vector<int> act0{0};
            CHECK(rt.batch_round_part(act0));
        }
        if (rt.bs[1].active) {
            const std::vector<int> act1{1};
            CHECK(rt.batch_round_part(act1));
        }
    }
    CHECK(!rt.bs[0].active);
    CHECK(!rt.bs[1].active);

    std::fflush(stdout);
    const std::string text = read_capture(capture_path);
    ParsedProtocol parsed;
    parse_protocol(text, setups.size(), parsed);
    CHECK(!parsed.err);
    const auto& sp0 = parsed.slots[0];
    const auto& sp1 = parsed.slots[1];
    const auto& fs0 = *rt.sessions[0];
    const auto& fs1 = *rt.sessions[1];
    const auto full0 = greedy(setups[0].prompt, setups[0].max_new);
    const auto full1 = greedy(setups[1].prompt, setups[1].max_new);

    CHECK(rt.slot_card(0) == 0);
    CHECK(rt.slot_card(1) == 1);
    CHECK(sp0.done);
    CHECK(sp1.done);
    CHECK(sp0.fin == "length");
    CHECK(sp1.fin == "length");
    CHECK(sp0.produced == (long long) sp0.tokens.size());
    CHECK(sp1.produced == (long long) sp1.tokens.size());
    CHECK(sp0.produced == (long long) setups[0].max_new);
    CHECK(sp1.produced == (long long) setups[1].max_new);
    CHECK(sp0.tokens.size() == full0.size());
    CHECK(sp1.tokens.size() == full1.size());
    if (sp0.tokens.size() <= full0.size()) CHECK(std::equal(sp0.tokens.begin(), sp0.tokens.end(), full0.begin()));
    if (sp1.tokens.size() <= full1.size()) CHECK(std::equal(sp1.tokens.begin(), sp1.tokens.end(), full1.begin()));
    CHECK(sp0.accepted == fs0.expected_accepted());
    CHECK(sp0.offered == fs0.expected_offered());
    CHECK(sp0.windows == fs0.expected_windows());
    CHECK(sp1.accepted == fs1.expected_accepted());
    CHECK(sp1.offered == fs1.expected_offered());
    CHECK(sp1.windows == fs1.expected_windows());
    CHECK(fs0.expected_windows() > 1);
    CHECK(fs1.expected_windows() > 1);
    CHECK(fs0.count_kind(CallKind::Decode) == 0);
    CHECK(fs0.count_kind(CallKind::Lone) == fs0.expected_windows());
    CHECK(fs0.lone_decodes() == fs0.expected_windows());
    CHECK(fs0.batch_decodes() == 0);
    CHECK(fs1.count_kind(CallKind::Decode) == 0);
    CHECK(fs1.count_kind(CallKind::Lone) == fs1.expected_windows());
    CHECK(fs1.lone_decodes() == fs1.expected_windows());
    CHECK(fs1.batch_decodes() == 0);
    check_call_order(0, fs0.calls(), "i_two_cards");
    check_call_order(1, fs1.calls(), "i_two_cards");
    check_global_order(rt, parsed, "i_two_cards");

    if (g_failures != failures_before) {
        std::fprintf(stderr, "FAIL i_two_cards capture follows\n");
        std::fflush(stdout);
        std::fwrite(text.data(), 1, text.size(), stderr);
        std::fflush(stderr);
    }
    std::fprintf(stderr, "batch_round_test i_two_cards reached end\n");
}

}  // namespace

int main() {
    run_case("a_single_own",
             {{{std::vector<int32_t>{11, 23, 37, 59}, 7, {7, 9, 6, 4}}}},
             8);
    run_case("b_two_slots",
             {{{std::vector<int32_t>{101, 7, 211}, 5, {5, 5, 3, 3}},
               {std::vector<int32_t>{43, 199, 23, 31}, 7, {7, 8, 6, 4}}}},
             8);
    run_case("c_three_slots",
             {{{std::vector<int32_t>{101, 7, 211}, 7, {7, 6, 3, 4}},
               {std::vector<int32_t>{43, 199, 23, 31}, 5, {5, 4, 3, 3}},
               {std::vector<int32_t>{71, 83, 97, 103, 109}, 9, {9, 16, 2, 7}}}},
             8);
    run_case("d_one_cancel",
             {{{std::vector<int32_t>{11, 23, 37, 59}, 7, {2, 2, 1, 2}}}},
             8, 0, 2);
    run_case("e_batch_round_cancel",
             {{{std::vector<int32_t>{11, 23, 37, 59}, 7, {1, 0, 0, 1}}}},
             8, 0, 2, true);
    run_case("f_lone_solo",
             {{{std::vector<int32_t>{11, 23, 37, 59}, 7, {7, 9, 6, 4}}}},
             8, -1, -1, false, true);
    run_case_g_join_leave();
    run_case_h_kv_wait();
    run_case_i_two_cards();

    std::fprintf(stderr, "batch_round_test reached end: failures=%d\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
