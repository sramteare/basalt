// src/models/qwen4exp/serve/qfn_state.hpp - Flash-Next's serving state, ordered by resource lifetime.
#pragma once

#include "basalt/models/qwen4exp/shared_names.hpp"
#include "../../../program/serve/state.hpp"
#include "qfn_runtime.hpp"
#include "basalt/model/adapter.hpp"
#include "../../../program/cli/tokens.hpp"
#include "loans.hpp"
#include "loan_moves.hpp"
#include "read_card.hpp"
#include "kv_wait_stat.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/program/community_row.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/core/logit_bias.hpp"
#include "basalt/core/window_parts.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/draft_cum.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/core/conversation_memory.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/core/staged_copy.hpp"
#include "basalt/core/thread_annotations.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/cpu/cpu_quota.hpp"
#include "basalt/program/image_loan.hpp"
#include "basalt/program/tokenizer.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "basalt/program/conv_cache.hpp"
#include "basalt/program/ppl_gate.hpp"
#include "basalt/program/probe_rates.hpp"
namespace basalt::models::qwen4exp { std::shared_ptr<basalt::program::ProbePeerPath> make_probe_peer_path(); }
#include "basalt/model/batch_driver.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "basalt/spec/suffix_drafter.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/preprocess.hpp"
#include <cerrno>
#include <cstddef>   // std::ptrdiff_t

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <algorithm>
#include <iostream>
#include <future>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <new>
#include <charconv>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <set>
#include <tuple>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::models::qwen4exp::serve {
namespace serve_loans = basalt::models::qwen4exp::serve;
using engine_local::Drive;
using engine_local::GpuStage;
using engine_local::JobRunner;
using engine_local::PromptStage;
using engine_local::SplitDrive;
using engine_local::biggest_chunk;
using engine_local::drive_pool_multi;
using engine_local::drive_pool_split;
using engine_local::kSatBoost;
using engine_local::peer_hot_share_order;

// ---- --serve's conversation cache.  A chat or an agent sends the whole conversation again with every request, and
// reading it again would make a long session wait for every turn.  What a sequence leaves behind splits in
// two, and only one half needs copying:
//   * positional state - the KV cache of the 12 QSA layers and their pooled indexer keys, the draft layer's KV.  A
//     cell is written once for its position and read only by later positions (the block scores take `dead` for the
//     block being filled, never its pooled row), so rewinding to a position just means writing from there again.
//   * running state - the 36 GDN recurrences and conv histories, each QSA layer's indexer tail (the unfinished
//     block's raw keys) and the PLE's normalized history.  Each describes "everything so far" and cannot be
//     rewound, so a checkpoint is a copy of exactly these, the same set the verifier snapshots to roll
//     back rejected drafts.
// A checkpoint is only valid while the positional cells below it still hold its tokens, so the serve loop keeps
// just the checkpoints that are prefixes of the tokens the session holds now.
using ConvStateSizes = basalt::core::ConversationStateSizes;

// A round that found at least kSatRatio times --adapt-swaps misses to swap (the pipeline is saturated) lets the next
// round swap kSatBoost times --adapt-swaps into the main card; the free RAM places are sized for it.  Fewer misses than
// that are not worth the extra copies.
inline constexpr int kSatRatio = 2;
/// Pipelined windows: the least chance (the cumulative draft rule's product up to the guess) a window's successor is
/// launched on, and how far below the window threshold the chain runs on past its window so there are drafts for it.
inline constexpr float kPairTheta = 0.50f;
inline constexpr float kPairChainScale = 0.25f;
inline constexpr double kPairFull = 0.70;   ///< the share of windows accepted whole from which the chain runs on

ConvStateSizes conv_state_sizes(const basalt::core::ModelGeometry& g, const basalt::core::SessionState& ss);
bool checkpoint_save(ConvCheckpoint& c, const basalt::core::SessionState& ss, const basalt::core::ModelGeometry& g);
bool checkpoint_restore(const ConvCheckpoint& c, basalt::core::SessionState& ss, const basalt::core::ModelGeometry& g);
uint64_t conversation_identity(const Options& o, const basalt::core::ModelGeometry& g);
void seed_usage_from_prompt(std::vector<float>& usage, const std::vector<uint32_t>& hist, int64_t tokens,
                            const std::vector<int32_t>& host_res, int64_t n_expert, const basalt::core::PeerExperts& peer);


class QfnRequest;
class QfnRuntime;

/// The batch rounds' timing counters a card's windows write, one per card (card 0's is the runtime's `bt`; the baselines
/// `bt_wait0` ... `bt_start` stay card 0's members)
struct BatchTimes {
    double bt_run{}, bt_commit{}, bt_draft{};
    int64_t bt_windows{}, bt_rows{}, bt_tokens{}, bt_slotwin{}, bt_dr_off{}, bt_dr_acc{};
    double bt_solo_run{};                          // ms of bt_run spent in solo windows
    int64_t bt_solo{}, bt_solo_fb{}, bt_to_batch{};   // solo windows; decode_lone fell back (ar off); bt_to_batch: one per slot segment whose last window was a solo one, counted when its next window runs batch (batch.cpp:279) - the solo->batch switches
    void reset() { bt_run = bt_commit = bt_draft = 0; bt_windows = bt_rows = bt_tokens = bt_slotwin = bt_dr_off = bt_dr_acc = 0; bt_solo_run = 0; bt_solo = bt_solo_fb = bt_to_batch = 0; }
};

/// The two per-window run averages of the pool solo summary: `solo_ms` is bt_solo_run / bt_solo, `batch_ms` the same
/// over the batch windows, (bt_run - bt_solo_run) / (bt_windows - bt_solo); each is 0 when its window count is 0.
/// Pure: host-only arithmetic on the counters, no device, no logging (the CPU test runs it directly).
inline void solo_batch_ms(const BatchTimes& t, double& solo_ms, double& batch_ms) {
    solo_ms = t.bt_solo > 0 ? t.bt_solo_run / (double) t.bt_solo : 0.0;
    const int64_t batch_n = t.bt_windows - t.bt_solo;
    batch_ms = batch_n > 0 ? (t.bt_run - t.bt_solo_run) / (double) batch_n : 0.0;
}

/// gpu-mode pool: a replica card's last-window state and penalty history (card 0's are the runtime's own members)
struct PoolCardState {
    basalt::core::PoolMultiFn pool_fn{};
    void* pool_user{};
    int32_t win_out[basalt::kernels::kVerifyMaxT] = {};
    int win_rows{}, win_segs{};
    bool commit_open{};
    int32_t* d_hist{};
    std::vector<int32_t> hist_stage{};
    int hist_dev{};
    std::optional<basalt::spec::DraftPolicy> policy;   ///< its slots' draft policy (the runtime's `bpolicy` is card 0's)
    BatchTimes times{};                                ///< its rounds' counters
    std::vector<basalt::core::SessionState> views;     ///< pool_solo: its local slots' solo card views (solo_view.hpp), sized once at load and never resized so the SlotCard pointers into it stay valid
};

/// The slot side of one card (docs/design/batching.md, one call at a time per card): the verifier its slots' windows run
/// on, its drafter and expert dispatch, and its last window's state. Card 0's points at the runtime's own objects; a
/// gpu-mode pool replica's (a later step) at the replica's. Its slots are the engine's [first, first + n); slot
/// `first + j` is the card's local slot j on its verifier and its drafter's store j.
struct SlotCard {
    int card = 0;                                   ///< its index in gpu (0: the main card)
    int dev = 0;                                    ///< its CUDA device
    int first = 0, n = 0;                           ///< its engine slots
    basalt::core::Verifier* ver = nullptr;
    basalt::model::BatchShared* shared = nullptr;
    basalt::core::MtpDrafter* mtp = nullptr;
    engine_local::Drive* drive = nullptr;
    basalt::core::SessionState* main_ss = nullptr;  ///< the drafter's PLE session a draft batch restores (null: card 0, the runtime's `rsp`)
    basalt::core::PoolMultiFn* pool_fn = nullptr;   ///< the pool callback its windows pass the verifier, and its user
    void** pool_user = nullptr;
    std::vector<basalt::core::SessionState*> states;   ///< local slot j's session
    basalt::core::SessionState* home = nullptr;        ///< the session its verifier re-binds after a window (card 0: the runtime's `ss`; a replica: its `st.ss`)
    basalt::core::SessionState* views = nullptr;       ///< pool_solo: local slot j's solo card view in `PoolCardState::views` (null: none captured)
    bool solo_ready = false;                           ///< pool_solo: this card's solo windows are captured and its `views` are usable
    int32_t* win_out = nullptr;                     ///< kVerifyMaxT picks of its last window
    int* win_rows = nullptr;
    int* win_segs = nullptr;
    bool* commit_open = nullptr;
    int32_t** d_hist = nullptr;                     ///< its penalty-history buffer, host staging and device
    std::vector<int32_t>* hist_stage = nullptr;
    int* hist_dev = nullptr;
    basalt::spec::DraftPolicy* policy = nullptr;    ///< its card's draft policy (card 0: the runtime's `bpolicy`)
    BatchTimes* times = nullptr;                    ///< its card's round counters (card 0: the runtime's `bt`)
};

inline bool view_bound(const SlotCard& c) {   // the card's verifier is bound to one of its own solo views
    const basalt::core::SessionState* b = c.ver != nullptr ? c.ver->bound() : nullptr;
    return c.views != nullptr && b != nullptr && b >= c.views && b < c.views + c.n;
}

// ---- who borrows, and from whose cache.  One entry per prompt path: CUDA0's (layers [0, split_at[0]), which is
// the whole model without a split) borrowing the tail of CUDA0's cache, then one per stage borrowing the tail
// of its own cache.  A loan is sized by the exact `Prefill::bytes_needed` for the chunk, is laid out by
// `Prefill::relayout`, and is refilled before any window reads - so outside the prompt the whole cache is
// expert cache.  A stage may only lend the rows for its own layers: `host_res` is one table whose slot values
// are indices into whichever cache owns the layer, so a loan that marked rows by slot number alone would hand
// CUDA0 a slot belonging to another stage's cache.
struct PfPart {
    basalt::core::ExpertCache* cache = nullptr;
    const basalt::core::SessionState* ses = nullptr;
    basalt::prefill::Prefill* sp = nullptr;
    int dev = -1;                  // -1: leave the device alone (CUDA0)
    int64_t lb = 0, le = 0;        // the layers whose rows this cache holds - the only rows it may lend
    int32_t first = -1;            // the first slot it may lend, for the chunk that was chosen
    int32_t first_now = -1;        // where its buffers are laid out now
    int64_t lent_chunk = 0;
    std::vector<std::pair<int32_t, int32_t>> lent;
    // A read beside the decoding slots lays its buffers in memory of its own when the card has room for them:
    // then no cache slot is lent, no table entry changes, and every window computes the experts where they lie.
    void* own = nullptr;             // the buffers of a read beside decoding slots, null when the card had no room
    uint64_t own_bytes = 0;          // the bytes `own` holds
    bool own_now = false;            // the prompt path's layout sits in `own` now
};

/// The read side of one card: the objects a prompt read uses there. Card 0's entry points at the runtime's own
/// objects; a gpu-mode pool replica gets one from init_read_card (pool_cards.cpp) when its prompt path could be
/// built. References only, no ownership. Fields are added by the steps that route more of the request path through it.
struct ReadCard {
    int card = 0;                                   ///< its index in gpu (0: the main card); the CardHold index
    int dev = 0;                                    ///< its CUDA device
    basalt::prefill::Prefill* sp = nullptr;         ///< its prompt path
    basalt::core::Verifier* ver = nullptr;          ///< the verifier a windowed read runs on
    basalt::core::MtpDrafter* mtp = nullptr;        ///< its drafter (the read writes its main store)
    engine_local::Drive* drive = nullptr;           ///< its expert dispatch
    basalt::core::PoolMultiFn* pool_fn = nullptr;   ///< the pool callback a windowed read passes the verifier, and its user
    void** pool_user = nullptr;
    int32_t** d_hist = nullptr;                     ///< its penalty-history device buffer
    std::vector<PfPart>* parts = nullptr;           ///< who lends for its read, and from whose cache (card 0: the runtime's `pf_parts`)
    std::atomic<bool>* loan_out = nullptr;          ///< set while a loan of its cache tail is out (card 0: `card0_loan_out`)
    std::vector<int32_t>* host_res = nullptr;       ///< its residency table (layer * n_expert + expert -> its cache slot)
    std::function<void()> upload_res;               ///< puts `host_res` on its device(s) (card 0: `res_upload()`)
    /// (false: its read never lends; the chunk shrinks until its buffers fit)
    bool loan_fallback = true;   ///< its read may lend cache slots when its own memory does not fit
    basalt::core::SessionState** rsp = nullptr;     ///< the session its read writes, through the pointer the request
                                                    ///< path moves (card 0: the runtime's `rsp`)
    void* const* cs = nullptr;                      ///< its compute stream as the session helpers take it
                                                    ///< (card 0: `main_cs`)
    cudaStream_t* stream = nullptr;                 ///< the same stream as CUDA takes it (card 0: `main_stream`)
    const basalt::core::QsaState* const* mtp_kv = nullptr;   ///< its drafter's K/V state, null pointer inside when
                                                             ///< there is no drafter (card 0: `mtp_kv`)
    std::atomic<bool>* ov_active = nullptr;   ///< set while an overlapped read runs on it (card 0: the runtime's
                                              ///< `ov_active`)
    int64_t read_cap = 0;                     ///< the chunk cap a read here uses: card 0 reads `runtime_.read_cap()`
                                              ///< at run time; a replica's is fixed when the read side is built
    basalt::core::CheckpointDeferral* ckd = nullptr;   ///< its deferred checkpoint save, null: it saves at once
                                                       ///< (card 0: the runtime's `ckd`)
};

/// What a replica card's ReadCard points into that the Replica itself does not hold (card 0's are runtime
/// members).  Held by pointer in `read_states`, so its address never moves.
struct ReadCardState {
    std::vector<PfPart> parts{};                  ///< its one loan participant: its own cache, session, prompt path
    std::atomic<bool> loan_out{false};            ///< a loan of its cache tail is out
    std::atomic<bool> ov_active{false};           ///< an overlapped read runs on it
    basalt::core::SessionState* rsp = nullptr;    ///< the session its read writes (its replica's `st.ss`)
    void* cs = nullptr;                           ///< its compute stream as the session helpers take it
    const basalt::core::QsaState* mtp_kv = nullptr;   ///< its drafter's K/V state, null without a drafter
};

// A batch slot as a session of the shared batch driver (docs/design/batching.md): its windows run on the runtime's
// verifier over the slot's own state (Verifier::run_slot_segs), a window's kept rows are committed at once (decode_kept),
// and its drafts come from the drafter's store of the slot, by the drafter's own length rule.
class QfnSlotSession final : public basalt::model::BatchSession {
public:
    QfnSlotSession(QfnRuntime& rt, int b, int c, int j) : rt_(rt), b_(b), c_(c), j_(j) {}
    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override;
    bool lone_solo() const override;
    basalt::model::Result decode_lone(const basalt::model::DecodeRequest& r) override;
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override;
    int batch_rows() const override;
    basalt::model::Result decode_kept(basalt::model::ModelSession* const* sessions, const int* kept, int n) override;
    int max_window() const override;
    int own_window(const float* chance, int n) const override;
    basalt::model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    basalt::model::Result draft_batch(basalt::model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                                      const int* n, int count) override;
    basalt::model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    basalt::model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    basalt::model::Result copy_logits(int row, float* out) override;
    basalt::model::Result resample_row(int row, const float* bias, int32_t& token) override;
    bool window_parts(basalt::core::WindowParts& p) const override;
    /// A new request in the slot: its drafter's length rule and draft share start over.
    void reset();

protected:
    const char* batch_name() const override { return "qwen4exp"; }
    int64_t batch_context() const override;
    basalt::model::BatchShared& batch_shared() override;
    cudaStream_t batch_stream() const override;
    bool batch_reserve(const basalt::model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const basalt::model::BatchView&, basalt::model::GraphLru<basalt::core::CapturedGraph>::Key&, std::string&) override {
        return true;
    }
    bool batch_forward(const basalt::model::BatchView& v, std::string& err) override;
    bool batch_captured() const override { return false; }
    void batch_take(const basalt::model::BatchView& v, int i) override;
    const int32_t* batch_draw(const basalt::model::BatchView& v, int i, std::string& err) override;

private:
    friend class QfnRuntime;
    SlotCard& card() const;   // defined after QfnRuntime
    QfnRuntime& rt_;
    const int b_;
    const int c_;   // index in rt.cards
    const int j_;   // its local slot on that card
    // its segment of the last window: first row, rows, position, whether the drafts were its drafter's, the rows kept
    int r0_ = 0, rows_ = 0, kept_ = 0;
    int64_t pos0_ = 0;
    bool own_ = false;
    bool solo_last_ = false;   // the last window was this slot's solo one (decode_lone): the commit and resample are solo ones
    // the drafter's side: the draft-length rule, the share of drafts accepted and the windows since it last drafted (who
    // takes a draft chain when not every slot can), the drafts it made and their probabilities
    basalt::core::DraftCumAdapt cum_;
    double acc_ = 0.6;
    int64_t since_draft_ = 0;
    int32_t dr_[basalt::spec::DraftPolicy::kMaxT] = {};
    float dp_[basalt::spec::DraftPolicy::kMaxT] = {};
    int n_dr_ = 0;
};

// Flash-Next's serving state over the shared one.
class QfnRuntime final : public Runtime, private Context {
public:
    explicit QfnRuntime(Context& context)
        : Runtime(context.o, context.model_file, context.err, context.n_vocab, context.grammar_vocab), Context(context) {
        // EK11b: one worker record per card (card 0 plus one per replica); `replicas` is filled by load before the
        // runtime is built, and nothing adds a replica afterwards
        workers = std::make_unique<CardWorker[]>(replicas.size() + 1);
    }
    /// The error path never calls at_exit, and a joinable card worker at destruction would abort the process.
    ~QfnRuntime() override;
    void stop_round_threads() override;
    int init_before_input() override;
    int init_after_input() override;
    void after_input_start() override;
    void print_info() override;
    /// The experts every card's cache and tier hold now: the engine's expert slots.
    int64_t gpu_slots() const;
    basalt::program::serve::LookupCounts lookup_counts(int card) override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::vector<CardFacts> card_facts() override;
    void at_exit() override;
    bool next_batch_window() override;
    basalt::model::ModelSession& slot_session(int b) override { return *slot_ss[(size_t) b]; }
    bool slot_ready(int b) override { return kv_wait.empty() || !kv_wait[(size_t) b]; }
    // the two flags round_prologue's kv_fit reads to forbid a shrink (batch.cpp:42): an overlapped
    // read beside decoding slots, or a prompt/encoder loan of card 0's cache tail
    bool card_lent(int card) const override { return card == 0 && (ov_active.load() || card0_loan_out.load()); }
    int slot_card(int b) const override { return slot_card_of.empty() ? 0 : slot_card_of[(size_t) b]; }
    // gpu-mode pool: these answer for whichever card has a worker on (card 0's too, `--exp pool_worker0` defaults on):
    // card 0's worker runs only when card 1's does (batch.cpp:470-477)
    bool slot_on_worker(int b) const override { return card_on_worker(slot_card(b)); }
    std::mutex* card_mutex(int card) const override { return card_on_worker(card) ? &workers[(size_t) card].mu : nullptr; }
    void card_waiting(int card, int delta) const override { if (card >= 0 && card < worker_count()) workers[(size_t) card].waiting += delta; }
    /// card_fair: does `card`'s round worker want its worker mutex right now? If so, set `taken` to the worker's take
    /// counter (so a CardHold hands the lock over when it moves) and return true. A worker never started (`!on`), idle,
    /// napping or stopped leaves `wants` 0, so this is false and no hold waits for it.
    bool card_worker_wants(int card, uint64_t& taken) const override {
        if (!card_on_worker(card)) return false;
        const CardWorker& w = workers[(size_t) card];
        if (w.wants.load(std::memory_order_relaxed) <= 0) return false;
        taken = w.taken.load(std::memory_order_relaxed);
        return true;
    }
    void slot_admitted(int b) override { if (slot_on_worker(b)) workers[(size_t) slot_card(b)].cv.notify_one(); }
    /// gpu-mode pool (6g): a slot's card cannot see a cancelled slot's stale wait marks as the new conversation's own
    /// wait (round_prologue keeps an old park_ask_served once kv_wait says "already waiting", kv.cpp's futile-ask
    /// check; EK10c: and card1_park_service would serve an old park_need1 ask for a slot that no longer waits).
    /// The activation calls this under the card's hold, before the slot becomes active.
    void slot_activating(int b) override {
        if (b >= 0 && b < (int) kv_wait.size()) kv_wait[(size_t) b] = 0;
        if (b >= 0 && b < (int) park_ask_served.size()) park_ask_served[(size_t) b] = -1;
        if (park_need1 && b >= 0 && b < (int) park_ask_served.size())
            park_need1[(size_t) b].store(0, std::memory_order_release);   // EK10c: its card-1 ask too
        if (b >= 0 && b < (int) kv_wait_log.size()) kv_wait_log[(size_t) b].reset();   // its reason log too
    }
    bool worker_failed() const override {
        for (int c = 0; c < worker_count(); ++c)
            if (workers[(size_t) c].failed.load()) return true;
        return false;
    }
    bool worker_running() const override {
        for (int c = 0; c < worker_count(); ++c) {
            const CardWorker& w = workers[(size_t) c];
            if (w.on && w.thr.joinable() && !w.failed.load()) return true;
        }
        return false;
    }
    int card_count() const override { return (int) cards.size(); }
    basalt::spec::DraftPolicy& batch_policy(int b) override { return *card_of(b).policy; }   // gpu-mode pool: each card its own
    void probe_command(const std::string& line, std::string& e) override;
    void sleep_command(bool down, std::string& e) override;
    void between_requests(const std::string& line) override;
    Flow run_request() override;
    int batch_check();
    bool slot0_solo() const override { return slot0_is_solo; }
    bool replica_pool() const override { return pool_mode; }
    bool layer_split() const override { return !stages.empty(); }
    int64_t slot_context(int slot) const override { return slot_cap[(size_t) slot % slot_cap.size()]; }   // gpu-mode pool: every card's slots have card 0's contexts
    /// The running totals behind a window's time (core/window_parts.hpp), over both verifier chains.
    bool window_parts(basalt::core::WindowParts& p) const;
    /// The same over card `ci`'s verifier chain(s): a slot reads its own card, not card 0's.  Card 0 is the runtime's own
    /// two chains; a gpu-mode pool replica runs its windows on `cards[ci].ver` and has no second chain.  False when `ci`
    /// is no card of this engine or that card has no verifier.  The chain's `launch_ms` only counts the solo and
    /// prompt-read paths (the Verifier's own run_begin times it - a prompt read's windows reach it too,
    /// prompt_windows.cpp:49 -> Verifier::run); a batch round never adds to it, so a batch window, and a pool replica,
    /// report 0 - "not measured" there, not "no launch time".  `gpu_wait_ms` is each stage's ms_wait (the per-layer
    /// waits, where a layer hands off to its CPU experts) plus its ms_sync (a batch window's end-of-window sync);
    /// `cpu_offload_ms` is 0 on an all-resident card, which means none: no CPU experts ran.
    bool card_window_parts(int ci, basalt::core::WindowParts& p) const;

private:
    friend class QfnRequest;
    friend class QfnSlotSession;
    using Context::o;
    using Context::model_file;
    using Context::err;
    using Context::n_vocab;
    using Context::grammar_vocab;
    friend class Request;
    basalt::prefill::Prefill sp{};
    void* borrow{};
    uint64_t borrow_bytes{};
    int32_t lend_first{};
    std::vector<PfPart> pf_parts{};
    /// gpu-mode pool (F2): does a prompt or encoder loan still hold card 0's cache tail, or does a read's layout sit
    /// on memory of its own (the shrink must stay off while either keeps experts out of the cache)?  The command
    /// thread's, read and written under its card 0 holds; card 0's round prologue reads `card0_loan_out` (batch.cpp)
    static bool any_loan_out(const std::vector<PfPart>& parts) {
        for (const PfPart& p : parts) if (!p.lent.empty() || p.own_now) return true;
        return false;
    }
    bool any_loan_out() const { return any_loan_out(pf_parts); }
    // A prompt read beside decoding slots lends at most this many cache slots, so their experts stay in the
    // cache, and its streamed ring is this deep (the loan shrinks with it); otherwise the ring is full depth.
    static constexpr int64_t kLendCapDecoding = 1216;
    static constexpr int kRingDecoding = 64;
    // The free VRAM a read beside the decoding slots leaves above the reserve when it takes memory of its own: the
    // cells the slots back while it runs (beside a read the elastic KV grows only out of free memory; 1 GiB is tens
    // of thousands of cells, more than two slots decode during the longest read) and whatever else allocates meanwhile.
    static constexpr uint64_t kOwnHeadroom = 1ull << 30;
    // A read of at most this many tokens runs alone even while slots decode: they wait for it (a few seconds at
    // most) and it lends and reads as on an idle engine.  A longer read goes beside them, within the limits above,
    // and so does the rest of one that gave way to a shorter request (in its chunk).
    static constexpr int64_t kReadAlone = 16384;
    // A read beside the slots whose loan holds fewer tokens than this streams a chunk's experts again for too few
    // tokens, slower than the slots' own windows: it runs alone instead, in the full ring, and they wait for the
    // whole part.
    static constexpr int64_t kBesideChunkFloor = 4096;
    bool any_loan{};
    static constexpr int64_t kStepChunks[] = {6144, 4096, 3072, 2048, 1536, 1024, 512};
    int64_t split_chunk_max{};
    bool split_ready{};
    std::vector<uint32_t> split_hist{};   // the routed entries the stages counted in the last split read
    int64_t split_hist_tokens{};
    // the penalty-history buffer: one row per verify-window row (`penalty_rows`), each the last `penalty_last_n`
    // tokens that row's pick follows, -1 padded in front.  Allocated once at the cap for the widest window; a
    // request without penalties gets a null buffer and takes the byte-for-byte neutral path (no upload, no buffer
    // handed to the sampler).
    static constexpr size_t kHistSlots = (size_t) kPenaltyWindowCap* (size_t) basalt::kernels::kVerifyMaxT;
    int32_t* d_hist{};
    std::vector<int32_t> hist_stage{};
    int hist_dev{};
    basalt::core::Verifier ver{};
    basalt::core::VerifyHits vh{};
    // --diag-fixed-experts: the windows' residency tables, no expert in VRAM (the host's, and one per card), so the CPU
    // pool computes every row of a window whatever the cards hold
    std::vector<int32_t> fixed_res{};
    std::vector<std::pair<int, int32_t*>> fixed_res_d{};
    // Layer split: `ver` runs layers [0, K1) and hands its residual to the next stage's verifier, and so on; the
    // last runs the head.  The hand-offs are mapped pinned memory, portable: a stage on another GPU reads it.
    basalt::core::Verifier ver_same{};
    SplitDrive split_drive{};
    SplitDrive split_drive_b{};
    basalt::core::Verifier ver_b{};   // pipelined windows: the second chain over the same sessions (stage 0)
    void* pair_snap{};
    int n_stages{};
    bool pipe_on{};
    basalt::core::PoolMultiFn win_pool_fn{};
    void* win_pool_user{};
    std::vector<basalt::core::SessionState> rviews{};
    std::vector<basalt::core::SessionState> c0_views;   // pool_solo=1: card 0's slot views, sized once at load
    basalt::core::SessionState* rsp{};
    // A layer split's mid-prompt checkpoints: when the last stage reports a chunk, the earlier ones already read
    // the next, so each stage saves its own part when it reaches a checkpoint position (the same rule as the main card's:
    // every `prompt_cache_every` tokens from where the request resumed), and the last stage puts them together.
    basalt::core::Mutex part_mu{};
    BASALT_GUARDED_BY(part_mu) std::map<int64_t, std::vector<ConvCheckpoint>> part_at{};   // position -> one part per stage
    // not GUARDED_BY: set at init (conversation.cpp:633), refilled under part_mu in prompt_parts_reset
    // (qfn_restore.cpp:332); each layer-split stage's on_stage_chunk reads and writes only its own element [i]
    // (conversation.cpp:723-724), which GUARDED_BY cannot express
    std::vector<int64_t> part_next{};
    bool all_experts_resident{};
    // --expert-profile-save: what the adaptive tier learned, kept across restarts (opt-in; off: `heat` stays empty
    // and nothing below runs).  It needs the adaptive tier's counts and the residency table.
    std::vector<double> heat{};
    Clock::time_point profile_saved_at{};
    cudaStream_t adapt_stream{};
    // swaps in flight - (residency index, slot) admitted when adapt_ev has completed
    std::vector<std::pair<int32_t, int32_t>> pending{};
    std::vector<std::array<int32_t, 3>> promoted{};   // (layer, in, out) of swaps from the peer
    cudaEvent_t adapt_ev{};
    bool peer_landing{};
    std::vector<uint8_t> xlanding{};
    std::vector<std::pair<int32_t, int32_t>> pending_spare{};   // the RAM places the incoming experts free once resident
    // the VRAM tier follows the conversation
    // the peer's experts are candidates too, so the ones a workload routes most move to
    // CUDA0 (from their RAM copy, as any other swap) and its coldest go to the CPU
    // routings a peer expert needs above CUDA0's victim before it moves
    static constexpr float promote_margin = 10.0f;
    // the count at which a CPU-tier expert routed about once lately takes a slot the round leaves unused
    static constexpr float once_bar = 1.0f;
    // at most this many of them a round: more copies cost the CPU tier host memory bandwidth on routing that rarely
    // comes back (JSON output)
    static constexpr size_t kOnceSwaps = 16;
    // the round's swaps, best first: the most-routed missing experts against the least-routed resident ones, per
    // layer, or over all layers (`across`: the incoming expert takes a slot of the outgoing one's layer `lout`)
    struct Swap { float gain; int32_t layer, in, out, lout; };
    // a layer whose peer experts take more than this share of its 10 routed entries per token promotes them without
    // the margin (a layer's peer share, not the step's, sets how late the peer is)
    static constexpr float promote_load = 0.0f;
    std::vector<int32_t> prof_rank{};
    bool adapt_fast{};
    float fast_decay{};
    struct XSwap { int32_t layer, in, out, lout, slot; uint64_t off; bool xchg, promo, p2p; };
    bool peer_excl{};
    bool xq_across{};
    std::vector<XSwap> xq{};
    int xq_stage{};
    bool xq_saturated{};
    // since the start: the swaps the rounds queued, and those a round left for a later one (no free RAM place)
    int64_t xq_swapped{};
    int64_t xq_noplace{};
    // The landed words (Verifier::landed_words): a round's incoming copies are queued in layer order, each layer's
    // followed by a 4-byte copy of the round's number into the layer's word.  The copies' sources are a pinned
    // ring of rounds (every layer's word, then the round's number).
    static constexpr int kXqPinRounds = 4;
    uint32_t xq_no{};
    bool xq_words{};
    uint32_t* xq_pin{};
    cudaEvent_t p2p_ev{};
    bool xq_unsettled{};
    std::vector<std::pair<int32_t, int32_t>> xq_released{};
    int S{};
    int S_mtp{};
    std::vector<int32_t> res_at_start{};
    std::vector<int32_t> peer_at_start{};
    std::vector<int32_t> prof_rank_start{};
    int64_t rounds{};
    std::optional<basalt::spec::SuffixDrafter> sfx;
    std::optional<basalt::spec::DraftPolicy> policy;
    bool mrope_identity{};
    std::vector<float> img_rows{};
    std::vector<const float*> row_ptr{};
    std::vector<std::pair<int32_t, int32_t>> vram_evicted{};   // (residency index, slot) the shrinks took
    int64_t chunk_full{};
    int64_t kKvGrowCells{};
    static constexpr int64_t kKvWindowCells = 2* basalt::kernels::kVerifyMaxT + 64;   // a decoding session's next window
    static constexpr int64_t kPeerTakeCells = 32768;   // a fit backing this many new cells hands its experts to the peer
    int64_t kv_moves{};
    int64_t kv_ceiling_sent = -1;   // the elastic KV's ceiling the server was last told (INFO elastic_kv_ceiling)
    bool kv_short{};
    /// gpu-mode pool (EK4, EK11: one flag per card): each replica card's own refusal flag, never shared with card
    /// 0's `kv_short` nor between the replica cards: their fits run concurrently under different locks (each card's
    /// own worker mutex, or a CardHold on that card), and card 0's kv_fit resets `kv_short` at its entry.
    /// `kv_fit_card1` clears the session's card's flag at its entry and sets it true on a refusal; every reader of a
    /// replica refusal (round_prologue's replica iterations, make_room's replica fit, the admission copy C2) reads
    /// the slot's / session's card's flag, never `kv_short`.  Written and read only while the writer holds that
    /// card's lock.  Indexed by card (entry 0 unused, card 0 has `kv_short`); allocated in init_batch with the slots
    std::unique_ptr<std::atomic<bool>[]> kv_short_c{};
    /// gpu-mode pool (6d8): card 0's round worker refused a grow that only a park could fit, and parking is the
    /// command thread's (kv_fit's may_park false): the bytes still short (asks take the max), 0 when none.
    /// park_want_at: when the current ask was first set (ns on the steady clock, the service times its wait).
    /// park_want_any: the asks' park policy OR-ed over the current wait (ask_park(false) whose time is up,
    /// ask_park(true) any idle one): the service parks with it and clears it with park_want.
    std::atomic<int64_t> park_want{};
    std::atomic<int64_t> park_want_at{};
    std::atomic<bool> park_want_any{false};
    /// what the last card0_park_service gave back (<= 0: nothing), and how many services have run: a slot whose
    /// wait has seen a service since its ask that gave <= 0 goes on without another one (kv.cpp's ask points)
    std::atomic<int64_t> park_last_given{};
    std::atomic<int64_t> park_served{};
    /// EK10b: the replica cards' own asks, never shared with card 0's above (as `kv_short_c` with `kv_short`, EK4 +
    /// EK11: one set per card, the cards' fits and services run concurrently under different locks): per slot, the
    /// bytes that card's round worker is short of (kv_fit_card1's ask, EK10c: the slot's own entry, not one max -
    /// its worker clears it when the wait ends, with or without a service; card1_park_service serves each card's
    /// max over its slots and clears none), what that card's last park service gave back (<= 0: nothing) and how
    /// many services that card ran - a slot whose wait has seen a service since its ask that gave <= 0 refuses for
    /// real.
    /// No replica-card code touches card 0's park_* atomics, and a replica ask has no park_want_at/any counterpart:
    /// its service always parks any idle conversation of the card (park_idle's `card != 0` rule, conversation.cpp).
    /// park_need1 is per slot (sized with the slots in init_batch, all 0): written only by the slot's card worker on
    /// its own wait, read by card1_park_service on the command thread - hence the atomics.  The last two are
    /// indexed by card like `kv_short_c` (entry 0 unused), allocated with it in init_batch
    std::unique_ptr<std::atomic<int64_t>[]> park_need1{};
    std::unique_ptr<std::atomic<int64_t>[]> park_last_given_c{};
    std::unique_ptr<std::atomic<int64_t>[]> park_served_c{};
    /// EK11: the park service count of card `ci` (card 0's `park_served`, a replica card's `park_served_c` entry)
    int64_t served_of_card(int ci) const {
        return ci == 0 ? park_served.load(std::memory_order_acquire)
                       : park_served_c[(size_t) ci].load(std::memory_order_acquire);
    }
    /// EK11b (review F7): steady-clock ms of the START of the prompt-read run in progress (one Prefill `sp->run` on
    /// any read card; set right before the run and cleared to 0 right after it in serve/prompt_read.cpp): a replica
    /// slot's park wait is not ended for real while a run is in progress - the command thread only reaches
    /// card1_park_service between commands and at the read runs' boundaries, so that run's service comes when the
    /// run ends - and the wait still never runs past `--exp card1_park_wait_max_ms` since the ask (kv.cpp)
    std::atomic<int64_t> read_run_started_ms{0};
    /// the last kv_fit on this thread refused a grow that only a park could fit (may_park false): the bytes it was
    /// short by, 0 none - round_prologue logs the slot's wait with it, once per wait
    int64_t park_asked{};
    /// the last kv_fit on this thread refused a grow in the no-shrink path (a prompt read beside the slots blocks
    /// the shrink: its loan out, or an overlapped read): the bytes it was short of free VRAM, 0 none -
    /// round_prologue logs the wait's (L) line with it
    int64_t loan_short_b{};
    /// the last kv_fit on this thread ended a wait on a service that gave nothing back (above): round_prologue logs it
    bool park_futile{};
    bool kv_keep_routed{};   // an admission while slots decode: a shrink keeps their routed experts
    // a solo request's fits before its prompt read leave their handoffs to the peer to that read: (peer slot, its
    // expert, the expert it takes), done by the split's loan of the slot or else before the first window
    bool peer_defer{};
    std::vector<std::array<int32_t, 3>> peer_due{};
    int64_t peer_due_off{}, peer_due_lent_n{};
    bool batch_spec{};
    /// the solo conversation's draft K/V waits in slot 0's store while a request in another slot holds the main one
    bool solo_draft_in0{};
    int S_all{};
    // the batch slots' sessions (the shared rounds run them), their driver state, the last window's picks and rows, its
    // commit while it runs beside the drafts, and the slots whose next cells wait for a prompt read beside them
    std::vector<std::unique_ptr<QfnSlotSession>> slot_ss{};
    std::vector<SlotCard> cards{};              ///< the cards holding batch slots (today: card 0, the runtime's own objects)
    /// the cards a prompt can be read on: card 0's entry (init_read_cards) plus one per replica card whose prompt
    /// path init_read_card could build (pool_cards.cpp)
    std::vector<ReadCard> read_cards{};
    /// fills read_cards (qfn_commands.cpp), in EVERY mode: each request reads through its entry (rc_), so the
    /// table is never empty once init_before_input started; it holds card 0's entry, and init_read_card adds a
    /// replica card's entry when that card's prompt path could be built
    void init_read_cards();
    std::vector<std::unique_ptr<ReadCardState>> read_states{};   ///< gpu-mode pool: the replica cards' read state
    static constexpr bool kCard1ReadsBuilt = true;   ///< the slot copies and gates a card-1 read needs exist (A6a,
    /// A6b, A7a); --exp card1_reads=1 turns the reads on
    /// gpu-mode pool: replica ci's read side, built once at start (pool_cards.cpp); 0 built/skipped, else stop code
    int init_read_card(size_t ci);
    /// installs the prompt path's progress and chunk hooks on rc->sp; they reach the card's objects through rc
    void install_read_hooks(ReadCard* rc);
    /// the conversation bookkeeping (live, live_imgs, live_ok, cvec_cached, checks) of each read card while another
    /// card's is loaded in the runtime's members; the members hold `book_card`'s.  Between requests that is always
    /// card 0's: the idle parking and the disk spill read the members as card 0's solo conversation
    std::vector<SoloBook> read_books{};
    int book_card = 0;
    /// makes `card`'s bookkeeping the loaded one (read_card.hpp); while another card than 0 is loaded, `solo_out`
    /// points at card 0's book on the shelf, as it does while a request works in a slot
    void load_read_book(int card);
    std::vector<int> slot_card_of{};            ///< engine slot -> index in cards
    // gpu-mode pool: one worker per card.  A card whose worker is `on` runs its slots' rounds on its own thread.
    struct CardWorker {
        bool on = false;                      ///< gpu-mode pool: this card's slots run on its own round thread
        bool ok = false;                      ///< gpu-mode pool: the gate let it run (pool_worker_gate, set in init_batch); card_start starts it
        mutable std::mutex mu;                ///< gpu-mode pool: held by the worker for one round, and by the command thread's CardHolds
        std::thread thr{};                    ///< gpu-mode pool: the card's round thread (card_loop)
        std::condition_variable cv{};         ///< wakes it when a slot is admitted (or at quit) while it idles
        bool quit = false;                    ///< mu-guarded: the loop ends and card_stop joins the thread
        mutable std::atomic<int> waiting{0};  ///< command-thread CardHolds waiting for mu: the worker yields the lock to them
        std::atomic<int> wants{0};            ///< card_fair: card_loop sits between wanting mu and holding it (0 or 1); a CardHold gives way while it is set
        std::atomic<uint64_t> taken{0};       ///< card_fair: rounds in which the worker held mu; a giving-way CardHold stops when it moves
        std::atomic<bool> failed{false};      ///< its round failed: dispatch ends the run with Flow::error
        std::vector<float> pro_ms{};          ///< card_loop's own round_prologue times, ms; reported and cleared at idle (this thread only: no lock)
    };
    /// indexed by card (cards[ci].card): card 0 plus one record per replica (`worker_count`), allocated in the ctor.
    /// unique_ptr<CardWorker[]> and not std::vector: CardWorker holds a mutex and a condition_variable, so it is
    /// neither movable nor copyable, and no std::vector could ever be resized while holding one
    std::unique_ptr<CardWorker[]> workers{};
    /// gpu-mode pool: the worker records' count: card 0 plus one per replica (the cards[]/slot_card index space;
    /// `replicas` is filled by load before the runtime is built, so this is also cards.size() after init_batch)
    int worker_count() const { return (int) replicas.size() + 1; }
    /// gpu-mode pool: does card `ci` have a worker running its rounds?  False for a card with no worker record
    bool card_on_worker(int ci) const { return ci >= 0 && ci < worker_count() && workers[(size_t) ci].on; }
    /// does a slot decode on the card `rc` reads on? (read_card.hpp)
    bool read_beside(const ReadCard& rc) {
        return read_beside_for(rc.card, reads_beside_decoding(), card_slot_active(rc.card));
    }
    std::vector<std::unique_ptr<PoolCardState>> pool_cards{};   ///< gpu-mode pool: each replica card's window state (unique_ptr: the SlotCards keep pointers into it)
    SlotCard& card_of(int b) { return cards[(size_t) slot_card_of[(size_t) b]]; }
    basalt::model::BatchShared slot_shared{};
    int32_t win_out[basalt::kernels::kVerifyMaxT] = {};
    int win_rows{};
    int win_segs{};
    bool commit_open{};
    std::vector<uint8_t> kv_wait{};
    /// gpu-mode pool (6d8): per slot, park_served at its wait's first ask (-1: no ask of the current wait yet):
    /// a service past that mark that gave <= 0 ends the wait as the old park() returning 0 did (kv.cpp, batch.cpp)
    std::vector<int64_t> park_ask_served{};
    /// EK10b3: per replica slot, the steady-clock ms of the current wait's first ask (0: none): a wait still
    /// unserved `--exp card1_park_wait_ms` (default 2000) with no read run in progress, or `card1_park_wait_max_ms`
    /// (default 60000) outright, after it is refused for real (EK11b, kv.cpp).  Set with
    /// park_ask_served's -1 -> served-count step on the wait's first ask; touched only by the slot's card worker on
    /// its own slots, so no lock guards it beyond park_ask_served's
    std::vector<int64_t> park_ask_at1{};
    /// per slot, the K/V wait's reason log (kv_wait_stat.hpp): its current reason and segment, the loan/park/other
    /// ms split and which reason lines went.  Written only by round_prologue and slot_activating - the command
    /// thread (next_batch_window)
    /// when card 0 has no worker, its worker (card_loop) when it has one, the activation under the card's hold:
    /// the same thread and lock that own kv_wait and park_ask_served, so no lock guards these
    std::vector<KvWaitStat> kv_wait_log{};
    /// per slot, how many K/V waits it has begun (round_prologue's `wait_log` counts a new one at its Start): never
    /// reset, so the difference between the count at make_room's pre-grow and the count at the read's end is the
    /// number of K/V waits this slot began during the read (the pre-grow's end line).  Written only by
    /// round_prologue, like kv_wait_log, under the same lock.
    std::vector<uint64_t> kv_wait_started{};
    bool slot_windows(QfnSlotSession* const* ss, const basalt::model::DecodeRequest* reqs, int n, std::string& e);
    /// the window segments' penalty histories, one row of pen_h per window row (slot_windows' staging, the solo path's too)
    bool stage_penalties(SlotCard& c, QfnSlotSession* const* ss, const basalt::model::DecodeRequest* reqs, int n, int pen_h, std::string& e);
    bool commit_settle(std::string& e);
    bool commit_settle(SlotCard& c, std::string& e);
    BatchTimes bt{};   // card 0's round counters (a replica's are its PoolCardState's)
    bool logit_hash{};
    bool batch_adapt{};
    int64_t ba_win{};
    int64_t ba_swaps{};
    int64_t ba_rounds{};
    int64_t ba_swaps_l{};
    int64_t ba_rounds_l{};
    int64_t ba_h_l{};
    int64_t ba_m_l{};
    int64_t ba_noplace{};   // the batch rounds' swaps deferred for want of a free RAM place
    double ba_ms{};
    JobRunner ba_thr{};   // queues the adaptive copies beside the windows
    bool ba_job{};
    double bt_wait0{};
    double bt_pool0{};
    int64_t bt_miss0{};
    int64_t bt_hits0{};
    int64_t bt_pcie0{};
    Clock::time_point bt_start{};
    std::atomic<bool> ov_active{false};   // the command thread writes it around an overlapped prompt read; a round's
                                          // prologue (a card worker's too) reads it
    std::atomic<int64_t> ov_read_pos{-1};   // rtrace: the read's end position (p0 + T): its side thread stores it in
                                            // the chunk wrapper, only while round_trace is on; card 0's round loads it
    std::atomic<int64_t> ov_read_chunk{0};  // rtrace: the chunk (sp.chunk()) that chunk was read at, same wrapper
    int ov_ckpts_skipped{};   // --exp beside_checkpoints=0: the mid-read checkpoints an overlapped read skipped: the
                              // command thread counts them in its chunk jobs and reads the count at the read's end
    std::atomic<bool> card0_loan_out{false};   // F2: a prompt or encoder loan holds card 0's cache tail: the command
                                               // thread sets it under its card 0 holds, and card 0's round prologue
                                               // keeps the elastic-KV shrink off while a loan is out (batch.cpp)
    std::function<bool ()> ov_post{};   // what the overlapped read's thread does right after its last chunk
    bool ov_post_done{};

    int64_t part_slots(const PfPart& p, int64_t c, int depth);   // the slots a `c`-token chunk at ring `depth` borrows
    uint64_t part_bytes(const PfPart& p, int32_t first);
    int init_prompt_paths();
    bool split_region(PromptStage& st, int64_t cells, int64_t chunk, int64_t l0, int64_t l1, uint8_t*& w_at, uint8_t*& s_at, uint8_t*& b_at);
    basalt::core::Verifier& stage_ver(int st);
    int pcie_num_of(double f);
    basalt::core::Verifier& stage_verb(int st);
    bool fixed_experts(basalt::core::VerifyHits& h, int dev);
    bool park_current(size_t held, int64_t kept) override;
    bool gpu_sync_ok();
    bool checkpoint_at(const ReadCard& rc, int64_t L, std::vector<ConvCheckpoint>* parts = nullptr, bool defer = false,
                       ConvCheckpoint::Source source = ConvCheckpoint::kPeriodic);
    bool checkpoint_at(int64_t L, std::vector<ConvCheckpoint>* parts = nullptr, bool defer = false,
                       ConvCheckpoint::Source source = ConvCheckpoint::kPeriodic) {
        return checkpoint_at(read_cards[0], L, parts, defer, source);
    }
    void res_upload();
    bool adapt_peers(const std::vector<int32_t>& r0, std::string& perr);
    void apply_pending(bool wait, bool exchanges = true);
    void rank_swaps(std::vector<Swap>& swaps, bool across);
    void rank_once(std::vector<Swap>& swaps, size_t room);
    bool adapt();
    void xq_settle();
    bool xq_round(std::vector<Swap>* ranked = nullptr);
    bool xq_advance(bool wait);
    bool xq_drain();
    void save_profile(const char* why);
    void make_view(basalt::core::SessionState& v, int b);
    /// gpu-mode pool: slot b's own session (card 0's: the same object as `*bslot_ss[0][b]`)
    basalt::core::SessionState& slot_state(int b);
    int32_t loan_plan(int64_t live, int64_t& chunk);
    void relend();
    bool home_given_up(int64_t live, std::string& e);
    bool vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply = nullptr) override;
    int64_t cache_floor_slots();
    int64_t kv_ceiling();
    void kv_ceiling_note() override;
    bool move_routed_below(int64_t first, const char* why, std::string& e,
                           const std::vector<serve_loans::LentEntry>* lent_out = nullptr);
    bool kv_drain(std::string& e);
    bool cache_regrow(std::string& e);
    bool peer_take(const std::vector<int32_t>& off, std::string& e);
    void peer_due_lent(std::vector<std::pair<int32_t, int32_t>>& lent);
    bool peer_due_apply(std::string& e);
    /// `may_park` false (card 0's round worker, 6d8): no idle conversation is parked here, parking is the command
    /// thread's; a park that would have let the grow through asks the command thread (park_want) and returns false
    /// with `e` empty and kv_short false, so round_prologue waits the slot instead of stopping it.  `no_park` true
    /// (make_room's pre-grow ahead of a prompt read): neither - where a park would have been tried the fit goes on as
    /// if it had given nothing, to the `min_cells` partial fit and the floor refusal (`kv_short`), so a headroom it
    /// cannot buy without dropping an idle conversation's K/V is the headroom it does not get.  `no_park` wins over
    /// `may_park` (kv_park_policy.hpp); every caller that leaves it out behaves as before.  `slot`: the
    /// batch slot this fit is for (round_prologue, -1 elsewhere): what keeps its wait's park_served-at-ask mark
    bool kv_fit(basalt::core::SessionState& s, int64_t cells, std::string& e, bool shrink = true, int64_t min_cells = -1,
                bool may_park = true, int slot = -1, bool no_park = false);
    bool kv_release(basalt::core::SessionState& s, int64_t cells, std::string& e);
    /// gpu-mode pool: the card a session was carved on: a replica's `st.dev` for its solo session and for that
    /// card's slot sessions (the objects load/sessions.cpp carved), 0 for card 0's sessions and unknown ones
    int session_card(const basalt::core::SessionState& s);
    /// EK11: the same mapping in the CARD-index space (`cards`/`workers`/`slot_card`'s index, the replica's position
    /// in `replicas` + 1), for the per-card K/V and park state: `session_card` returns the device, which is only
    /// the same number while a card's device number equals its card index
    int session_card_index(const basalt::core::SessionState& s);
    /// gpu-mode pool (EK3): kv_fit/kv_release of a card-1 session (`session_card` nonzero): the cells are paid for
    /// with that card's free VRAM above `o.vram_reserve_mib` alone and its expert cache is never touched (never
    /// shrunk, never regrown).  A grow it cannot pay (or cannot map) is refused like card 0's refusal at the cache
    /// floor (the session's card's `kv_short_c` entry with the error), and a release just unmaps the session's own
    /// arenas.
    /// `min_cells` (EK4, -1: none) is card 0's partial-fit floor: the grow falls back to max(min_cells, backed)
    /// when `cells` does not fit the free VRAM but that does.  `slot` (EK10b, -1: none): the batch slot
    /// round_prologue is fitting - on the card's round worker its room refusal asks card1_park_service
    /// (the slot's park_need1 entry) and comes back with `e` empty and the card's `kv_short_c` entry false
    /// (= wait) instead of stopping the reply.
    bool kv_fit_card1(basalt::core::SessionState& s, int64_t cells, std::string& e, int64_t min_cells = -1,
                      int slot = -1);
    bool kv_release_card1(basalt::core::SessionState& s, int64_t cells, std::string& e);
    /// EK10a: how many bytes a `kv_fit_card1(s, cells)` that just refused with the session's card's `kv_short_c`
    /// entry was short of its card's room (`session_kv_grow_bytes` minus the free VRAM above the reserve and the
    /// replica-card K/V margin, as the fit computes it) - the `need` for
    /// the `park_idle` before the one retry (0: the refusal was a failed map, a park cannot pay for it)
    int64_t kv_card1_short_bytes(basalt::core::SessionState& s, int64_t cells);
    /// the FNV-1a hash of one row of head logits, read from the verifier `v` that ran the window holding row `t`
    uint64_t row_hash(const basalt::core::Verifier& v, int t);
    bool kv_give_back(int64_t ss_keep, const basalt::core::SessionState* skip, int skip_slot, const std::function<bool()>& enough, int64_t& given, std::string& e);
    /// EK10a: `card` (default 0, every existing call unchanged): 0 lists card 0's slots and the solo session as
    /// ever; another card lists only that card's slots, through that card's slot sessions, and ignores
    /// kParkAfterBusy (its cells are given back only on demand, never on an idle timer).  `skip` (-1: none) is a
    /// slot never to park (EK10a: an admission's target, whose cells the fit just asked for)
    std::vector<std::pair<double, int>> idle_list(const basalt::core::SessionState* s, bool any, int card = 0,
                                                  int skip = -1);
    int64_t park_idle(const basalt::core::SessionState* s, int64_t need, bool any, std::string& e, int card = 0,
                      int skip = -1);
    bool park_one(int b, std::string& e);
    bool park_idle_engine(std::string& e) override;
    /// dispatch between commands and between the worker-slice waits: parks what card 0's worker asked for
    /// (park_want, kv.cpp) under card 0's lock, wakes the worker, and says what it did
    void card0_park_service() override;
    /// EK10b (EK11: every replica card, not only card 1): the same for the replica cards' worker asks (park_need1,
    /// kv_fit_card1): for each replica card with a worker that has asks, parks that card's idle conversations under
    /// that card's lock, wakes its worker, and says what it did.  Called from card0_park_service's end (EK10c:
    /// after card 0's own service on every path out of it, never nested in its hold), so every existing call site
    /// serves the replica cards too.  Not virtual: no generic code needs to know it exists.
    void card1_park_service();
    void enc_command(const std::string& cmd) override;
    bool copy_to_slot(int b, const std::vector<int32_t>& ids, int64_t tail_id, std::string& e,
                      std::optional<basalt::program::serve::CardHold>* keep = nullptr,
                      int* refused_card = nullptr) override;
    /// Everything that wrote the solo session (`rsp`) waited for - the verifier's commit event, the drafter's
    /// stream - in place of the admission copy's device sync, which would stop card 0's round streams too (slots.cpp)
    bool rsp_settled(const ReadCard& rc, std::string& e);
    bool rsp_settled(std::string& e) { return rsp_settled(read_cards[0], e); }
    bool hold_slot(int b, const ConvCheckpoint* at, std::string& e);
    bool copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) override;
    void solo_draft_back(bool keep) override;
    size_t spill_to_disk(bool at_exit, size_t limit) override;
    int64_t disk_min_tokens() const override { return 8192; }
    bool probe_adapt(const std::string& cmd, std::string& e);
    int init_prompt();
    int init_verify();
    int init_conversations();
    int init_tiers();
    int init_memory();
    int capture_windows();
    int init_pool_cards();
    /// gpu-mode pool: may the card 1 worker run?  False with the first reason that fails in `why` (pool_cards.cpp)
    bool pool_worker_gate(std::string& why);
    /// gpu-mode pool: a replica card's idle summary: the `pool: CUDA%d: ...` line from its round counters
    /// (next_batch_window's round end, and a worker card's own thread when that card goes idle)
    static void print_pool_replica_summary(int dev, const BatchTimes& t);
    /// pool_solo (K17f): the idle solo summary of a card WITH solo views: the `pool solo: CUDA%d: ...` line from its
    /// round counters (card_loop's idle branch, after the replica summary and before the counters are reset)
    static void print_pool_solo_summary(int dev, const BatchTimes& t);
    /// gpu-mode pool: starts card ci's round thread when workers[ci].ok (pool_cards.cpp)
    void card_start(int ci);
    /// gpu-mode pool: asks card ci's round thread to quit and joins it (pool_cards.cpp)
    void card_stop(int ci);
    /// gpu-mode pool: card ci's round thread: one round per wake-up under workers[ci].mu (pool_cards.cpp)
    void card_loop(int ci);
    /// gpu-mode pool: card 0's round-end summary from its round counters and stats: the command thread prints it at a
    /// round end, or card 0's own worker prints it when that card goes idle
    void print_card0_round_summary();
    /// the round's elastic K/V prologue (batch.cpp): the active slots of `card` get their next cells backed, the ones
    /// whose grow is refused end here (BDONE "length"), the ones that must wait take kv_wait, which gets that slot's
    /// fresh mark (0 or 1); the caller clears the card's slots' entries first.  The waiting and its marks are card
    /// 0's: a gpu-mode pool card's slots (EK3) grow from their own card's free VRAM only (kv.cpp's kv_fit_card1) and
    /// a refusal there ends the reply instead of waiting.  next_batch_window runs it here, card_loop on the card.
    bool round_prologue(int card, std::string& e);
    int init_batch();
};

inline SlotCard& QfnSlotSession::card() const { return rt_.cards[(size_t) c_]; }
inline bool QfnSlotSession::window_parts(basalt::core::WindowParts& p) const { return rt_.card_window_parts(c_, p); }

}  // namespace basalt::models::qwen4exp::serve
