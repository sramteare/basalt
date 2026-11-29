// src/program/serve/decode_gaps.hpp - a warning line when a decode gap goes over the bar and why it did, plus the
// counters the XGAP line and /metrics read.  The shared serve code fills one WindowRecord per decode window of a
// slot and calls on_window; the cause picker, the counters, the line limiter and the XGAP text live here.  The
// gap warning lines wait in a queue the command thread drains with take_lines().
//
//   slot=... cause=... gap_ms=... bar_ms=... site=... card=... window_ms=... round_ms=... ... t=... suppressed=...
//       a warning line per over-bar gap: at most one per (slot, cause) per second (unless `all`) and at most 1000
//       lines per hour, then one "gap warnings capped for this hour" line; at the next hour one line with how many
//       were dropped.  A `kv` gap is counted but never makes a line (making KV room is normal work); a `loan`
//       gap does: the wait happened while a prompt or encoder read held the slot's card cache.
//   XGAP v=1 enabled=... bar_ms=... now_ms=... start_ms=... counts=... gap_max_ms=... decode_busy_s=...
//       decode_tokens=... last=... last_cards=... slots=...
//       the state line, at most once a second and only when a window was judged since the last line (xgap_due,
//       xgap_line) - its slots= and decode totals are a live gauge, so they refresh while decoding runs under the
//       bar too
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "basalt/core/thread_annotations.hpp"
#include "basalt/core/window_parts.hpp"
#include "basalt/log.hpp"

namespace basalt::program::serve {

using GapClock = std::chrono::steady_clock;

/// Why a decode gap went over the bar.  Fixed names (they are a protocol: XGAP, /metrics); 7 is unused and 10..15 are
/// reserved (the pool's ids are fixed at 8+, loan = 8, card_lock = 9).
/// `loan` is a `kv` wait that happened while a prompt or encoder read held the slot's card cache.
/// `card_lock` is a card worker's wait to get its card's lock back (outside KV waits), counted as `command` before.
enum class GapCause : uint8_t {
    window_gpu, cpu_offload, kv, emit, idle, command, other, loan = 8, card_lock = 9, kReserved = 10, kCount = 16
};

/// The name of a cause; "reserved" for 10..15, which the protocol never says.
inline const char* cause_name(GapCause c) {
    switch (c) {
        case GapCause::window_gpu: return "window_gpu";
        case GapCause::cpu_offload: return "cpu_offload";
        case GapCause::kv: return "kv";
        case GapCause::emit: return "emit";
        case GapCause::idle: return "idle";
        case GapCause::command: return "command";
        case GapCause::other: return "other";
        case GapCause::loan: return "loan";
        case GapCause::card_lock: return "card_lock";
        default: return "reserved";
    }
}

/// One decode window of one slot, filled once by the shared serve code and passed by reference.  Times in ms.
struct WindowRecord {
    int slot = 0;
    int card = -1;               ///< the slot's card, -1 when not known (solo windows, a model without cards)
    const char* site = "";             ///< trace::site_name of the window ("decode_window" solo, "batch_window")
    GapClock::time_point emitted{};   ///< when its token line was written (end of the emit)
    double gap_ms = -1;                ///< since the slot's previous emit; < 0: no previous emit (no gap to judge)
    double window_ms = 0;              ///< wall time of the model's decode_window/run_window call
    double round_ms = 0;               ///< batch: the round's other decode work within the gap (other slots' and groups' windows, decode_kept, drafts); solo 0
    double emit_ms = 0;                ///< the token line writes within the gap (batch: every slot's)
    double kv_ms = 0;                  ///< making KV room before the window (a batch slot: its waits for room inside the gap)
    bool kv_lent = false;              ///< the KV wait in kv_ms happened while the slot's card was lent (a prompt or encoder read held it)
    double idle_ms = 0;                ///< command thread waiting for input/napping within the gap
    double command_ms = 0;             ///< command thread busy between windows within the gap (not idle)
    double lock_ms = 0;                ///< a card worker getting its card's lock back within the gap (outside KV waits)
    bool have_parts = false;           ///< `parts` holds this window's difference of WindowParts
    basalt::core::WindowParts parts;   ///< differences over the window (not running totals)
    bool excluded = false;             ///< first window after admission or a read, park/cancel, cold (graph capture)
};

/// The difference of a window's WindowParts running totals: a value below the one before means the model reset
/// them, so the window starts again from the newer one.
inline basalt::core::WindowParts parts_diff(const basalt::core::WindowParts& now, const basalt::core::WindowParts& before) {
    const auto d = [](auto x, auto y) { const auto v = x - y; return v < 0 ? x : v; };
    basalt::core::WindowParts p;
    p.gpu_wait_ms = d(now.gpu_wait_ms, before.gpu_wait_ms);
    p.cpu_offload_ms = d(now.cpu_offload_ms, before.cpu_offload_ms);
    p.host_ms = d(now.host_ms, before.host_ms);
    p.launch_ms = d(now.launch_ms, before.launch_ms);
    return p;
}

/// The cause: the largest of window_gpu (window_ms + round_ms minus parts.cpu_offload_ms when have_parts: a batch
/// round's other decode work is GPU time too), cpu_offload (parts.cpu_offload_ms clamped to [0, window_ms]: a model
/// whose chains overlap can count more offload than the window's wall time), kv, emit, idle, command, card_lock, and
/// other = gap_ms minus the sum of all of those (when > 0).  Ties go to the earlier name in this list's order (the
/// candidate order, not the enum's: card_lock = 9 sits after other = 6).  With kv_lent the kv cause carries the name
/// `loan` (same value, same place).
inline GapCause pick_cause(const WindowRecord& r) {
    const double off = r.have_parts ? std::min(r.window_ms, std::max(0.0, r.parts.cpu_offload_ms)) : 0;
    const double win = r.window_ms + r.round_ms - off;
    const double v[8] = {win, off, r.kv_ms, r.emit_ms, r.idle_ms, r.command_ms, r.lock_ms,
                         r.gap_ms - (win + off + r.kv_ms + r.emit_ms + r.idle_ms + r.command_ms + r.lock_ms)};
    static constexpr GapCause kPick[8] = {GapCause::window_gpu, GapCause::cpu_offload, GapCause::kv, GapCause::emit,
                                          GapCause::idle, GapCause::command, GapCause::card_lock, GapCause::other};
    int best = 0;
    for (int i = 1; i < 7; ++i)
        if (v[i] > v[best]) best = i;
    if (v[7] > 0 && v[7] > v[best]) best = 7;
    if (best == 2 && r.kv_lent) return GapCause::loan;   // the wait was a loan of the card's cache, not plain KV work
    return kPick[best];
}

/// The record's spans from the gap's baseline deltas and its KV waits (slot_window_end calls it): the
/// between-rounds span holds the idle waits, the KV waits and the card worker's lock waits, so idle loses the waits'
/// idle, lock loses the waits' lock (it belongs to the waits, they are already inside kv_between), command is what
/// is left of between, and the decode work done during a wait is the wait's, not window_gpu's (round_ms).
inline void gap_record_spans(double work_ms, double win_ms, double kv_work, double idle_ms, double between_ms,
                             double kv_idle, double kv_between, double lock_ms, double kv_lock, WindowRecord& r) {
    r.round_ms = std::max(0.0, work_ms - win_ms - kv_work);
    r.idle_ms = std::max(0.0, idle_ms - kv_idle);
    r.lock_ms = std::max(0.0, lock_ms - kv_lock);   // the lock waits outside the KV waits; the waits' stay with them
    r.command_ms = std::max(0.0, (between_ms - idle_ms) - (kv_between - kv_idle) - r.lock_ms);
}

/// The gap warning lines of the decode gaps that went over the bar, their counters and their limiter: at most 1000
/// lines per hour, then one capped line; at the next hour one line with how many were dropped.  One per engine; its
/// callers are end_slot, the request finish and the stats tick, on the command thread and on card workers.  Its mutex
/// is a leaf: no other lock is taken under it and nothing is written under it (its methods return the strings; the
/// callers write them after the lock is gone).
class GapWarnings {
public:
    static constexpr int kMaxSlots = 64;       ///< the fixed per-slot tables' size; slots outside it are ignored
    static constexpr int kHourCap = 1000;      ///< gap warning lines per hour, then one "gap warnings capped for this hour"
    static constexpr int64_t kHourMs = 3600000;  ///< the hour kHourCap counts over, on the records' own emitted clock
    static constexpr int64_t kRateMs = 1000;   ///< the per-(slot, cause) line limit

    GapWarnings() {
        const basalt::core::LockGuard<basalt::core::Mutex> lk(mu_);
        for (int s = 0; s < kMaxSlots; ++s) {
            last_gap_[s] = -1;
            req_card_[s] = -1;
            for (const GapCause c : kNamed) {
                last_line_ms_[s][(int) c] = kNoLine;
                suppressed_[s][(int) c] = 0;
            }
        }
    }

    /// Gap warnings on/off, the bar in ms (default 50), `all` = no per-slot limit (the process cap still holds).
    void configure(bool enabled, double bar_ms = 50, bool all = false) {
        const basalt::core::LockGuard<basalt::core::Mutex> lk(mu_);
        enabled_ = enabled;
        bar_ms_ = bar_ms;
        all_ = all;
    }

    /// One decode window of one slot: true when its gap went over the bar and was counted.  Records of excluded
    /// windows, of gaps without a previous emit and of slots outside the tables count nothing.  The counters run
    /// whether gap warnings are on or not; only the lines need `enabled`.
    bool on_window(const WindowRecord& r) {
        const basalt::core::LockGuard<basalt::core::Mutex> lk(mu_);
        if (r.excluded || r.gap_ms < 0 || r.slot < 0 || r.slot >= kMaxSlots) return false;
        last_gap_[r.slot] = r.gap_ms;
        req_card_[r.slot] = r.card;   // the request's card: the latest judged window's
        ++version_;   // every judged window moves the XGAP gauge, also the ones under the bar
        if (r.gap_ms <= bar_ms_) return false;
        const GapCause cause = pick_cause(r);
        const int c = (int) cause;
        ++counts_[c];
        if (r.gap_ms > gap_max_ms_) gap_max_ms_ = r.gap_ms;
        note_last(r, cause);
        ++req_[r.slot].counts[c];
        if (r.gap_ms > req_[r.slot].gap_max_ms) req_[r.slot].gap_max_ms = r.gap_ms;
        if (enabled_ && cause != GapCause::kv) warn_line(r, cause);
        return true;
    }

    /// The queued gap warning lines; the command thread writes them.
    std::vector<std::string> take_lines() {
        const basalt::core::LockGuard<basalt::core::Mutex> lk(mu_);
        if (pending_.empty()) return {};
        std::vector<std::string> out;
        out.swap(pending_);
        return out;
    }

    /// A request starts in `slot`: its tally (the over-bar gaps by cause and the max gap) starts from zero.
    void request_begin(int slot) {
        const basalt::core::LockGuard<basalt::core::Mutex> lk(mu_);
        if (slot < 0 || slot >= kMaxSlots) return;
        req_[slot] = RequestTally{};
        req_card_[slot] = -1;
    }

    /// One warning line with the request's over-bar gaps by cause; empty when gap warnings are off or it had none.
    /// Takes the slot's tally with it: reset whether or not a line came out, so the summary can print only once.
    std::string take_request_summary(int slot) {
        const basalt::core::LockGuard<basalt::core::Mutex> lk(mu_);
        if (slot < 0 || slot >= kMaxSlots) return "";
        const RequestTally q = req_[slot];
        const int card = req_card_[slot];
        req_[slot] = RequestTally{};
        req_card_[slot] = -1;
        if (!enabled_) return "";
        int64_t over = 0;
        for (const GapCause c : kNamed) over += q.counts[(int) c];
        if (over == 0) return "";
        return basalt::log::render(basalt::log::Level::warning, "basalt gap",
                                   "summary slot=%d card=%d over_bar=%lld gap_max_ms=%.1f window_gpu=%lld cpu_offload=%lld "
                                   "kv=%lld emit=%lld idle=%lld command=%lld other=%lld loan=%lld card_lock=%lld",
                                   slot, card, (long long) over, q.gap_max_ms, (long long) q.counts[0],
                                   (long long) q.counts[1], (long long) q.counts[2], (long long) q.counts[3],
                                   (long long) q.counts[4], (long long) q.counts[5], (long long) q.counts[6],
                                   (long long) q.counts[(int) GapCause::loan], (long long) q.counts[(int) GapCause::card_lock]);
    }

    /// The XGAP state line: the counters, the latest over-bar gaps and the last gap of every slot that had one.
    std::string xgap_line(GapClock::time_point now, GapClock::time_point start) const {
        const basalt::core::LockGuard<basalt::core::Mutex> lk(mu_);
        char buf[128];
        std::string s = "XGAP v=1 enabled=";
        s += enabled_ ? "1" : "0";
        std::snprintf(buf, sizeof buf, " bar_ms=%g now_ms=%lld start_ms=%lld", bar_ms_,
                      (long long) steady_ms(now), (long long) steady_ms(start));
        s += buf;
        s += " counts=";
        bool first_cause = true;
        for (const GapCause c : kNamed) {   // the named causes, card_lock last; the reserved columns never show
            if (!first_cause) s += ",";
            first_cause = false;
            s += cause_name(c);
            s += ":";
            s += std::to_string(counts_[(int) c]);
        }
        std::snprintf(buf, sizeof buf, " gap_max_ms=%.1f decode_busy_s=%.3f decode_tokens=%lld", gap_max_ms_,
                      decode_busy_s_, (long long) decode_tokens_);
        s += buf;
        s += " last=";
        if (last_n_ == 0) {
            s += "-";
        } else {
            for (int i = 0; i < last_n_; ++i) {
                const LastGap& g = last_[(last_head_ + i) % kLastRing];   // oldest first
                s += (i ? ";" : "") + std::to_string(g.slot) + ":" + std::to_string(g.t_ms) + ":" + num1(g.gap_ms) +
                     ":" + cause_name(g.cause) + ":" + g.site;
            }
        }
        s += " last_cards=";   // the same entries' cards, same order: -1 unknown, - when last= is -
        if (last_n_ == 0) {
            s += "-";
        } else {
            for (int i = 0; i < last_n_; ++i)
                s += (i ? ";" : "") + std::to_string(last_[(last_head_ + i) % kLastRing].card);
        }
        s += " slots=";
        int shown = 0;
        for (int b = 0; b < kMaxSlots; ++b) {
            if (last_gap_[b] < 0) continue;
            s += (shown++ ? "," : "") + std::to_string(b) + ":" + num1(last_gap_[b]);
        }
        if (!shown) s += "-";
        return s + "\n";
    }

    /// Whether an XGAP line is due: at most once a second and only when a window was judged since the last line
    /// (or on the first call).  The caller that gets true writes the xgap_line.
    bool xgap_due(GapClock::time_point now) {
        const basalt::core::LockGuard<basalt::core::Mutex> lk(mu_);
        if (!first_xgap_) {
            if (steady_ms(now) - steady_ms(xgap_at_) < kRateMs) return false;
            if (version_ == sent_version_) return false;
        }
        first_xgap_ = false;
        xgap_at_ = now;
        sent_version_ = version_;
        return true;
    }

    int64_t counts(GapCause c) const {
        const basalt::core::LockGuard<basalt::core::Mutex> lk(mu_);
        const int i = (int) c;
        return i >= 0 && i < (int) GapCause::kCount ? counts_[i] : 0;
    }
    double gap_max_ms() const {
        const basalt::core::LockGuard<basalt::core::Mutex> lk(mu_);
        return gap_max_ms_;
    }
    double last_gap_ms(int slot) const {
        const basalt::core::LockGuard<basalt::core::Mutex> lk(mu_);
        return slot >= 0 && slot < kMaxSlots ? last_gap_[slot] : -1;
    }

    /// The XGAP line's decode busy total and token count: running totals every thread that runs a window adds to (a
    /// card worker, or the command thread), so xgap_line reads them itself.  add_busy takes seconds (`win_ms / 1000`).
    void add_busy(double s) {
        const basalt::core::LockGuard<basalt::core::Mutex> lk(mu_);
        decode_busy_s_ += s;
    }
    void add_tokens(int64_t n) {
        const basalt::core::LockGuard<basalt::core::Mutex> lk(mu_);
        decode_tokens_ += n;
    }

private:
    /// The named causes, in the enum's order: the lines print them in this order, the tables index them by value.
    static constexpr GapCause kNamed[] = {GapCause::window_gpu, GapCause::cpu_offload, GapCause::kv, GapCause::emit,
                                          GapCause::idle, GapCause::command, GapCause::other, GapCause::loan,
                                          GapCause::card_lock};
    static constexpr int kLastRing = 8;    ///< the latest over-bar gaps kept for XGAP
    static constexpr int64_t kNoLine = -1; ///< (slot, cause) never made a line

    struct RequestTally {
        int64_t counts[(int) GapCause::kCount] = {};   ///< by cause value; kNamed carries it into the lines
        double gap_max_ms = 0;
    };
    struct LastGap {
        int slot = 0;
        int card = -1;
        int64_t t_ms = 0;
        double gap_ms = 0;
        GapCause cause = GapCause::other;
        char site[32] = {};
    };

    static int64_t steady_ms(GapClock::time_point t) {
        return std::chrono::duration_cast<std::chrono::milliseconds>(t.time_since_epoch()).count();
    }
    static std::string num1(double v) {
        char b[32];
        std::snprintf(b, sizeof b, "%.1f", v);
        return b;
    }

    /// The newest over-bar gaps, oldest first; the ring overwrites its oldest entry when full.
    BASALT_REQUIRES(mu_) void note_last(const WindowRecord& r, GapCause cause) {
        LastGap g;
        g.slot = r.slot;
        g.card = r.card;
        g.t_ms = steady_ms(r.emitted);
        g.gap_ms = r.gap_ms;
        g.cause = cause;
        std::snprintf(g.site, sizeof g.site, "%s", r.site ? r.site : "");
        if (last_n_ < kLastRing) {
            last_[last_n_++] = g;
        } else {
            last_[last_head_] = g;
            last_head_ = (last_head_ + 1) % kLastRing;
        }
    }

    /// The limiter and the queue of one over-bar gap's line (never called for `kv`).  A line dropped by the
    /// per-(slot, cause) limit adds 1 to that pair's suppressed count; the next line for it says so and resets.
    BASALT_REQUIRES(mu_) void warn_line(const WindowRecord& r, GapCause cause) {
        const int64_t now = steady_ms(r.emitted);
        if (budget_start_ms_ == kNoLine)
            budget_start_ms_ = now;   // the first line opens the hour's budget window
        else if (now - budget_start_ms_ >= kHourMs) {   // the hour turned: report what it suppressed, budget afresh
            if (capped_)
                pending_.push_back(basalt::log::render(basalt::log::Level::warning, "basalt gap",
                                                       "gap warnings: %lld lines suppressed in the last hour",
                                                       (long long) capped_dropped_));
            lines_ = 0;
            capped_ = false;
            capped_dropped_ = 0;
            budget_start_ms_ = now;
        }
        if (capped_) { ++capped_dropped_; return; }   // the hour's lines are spent: count it, no line
        const int c = (int) cause;
        if (!all_ && last_line_ms_[r.slot][c] != kNoLine && now - last_line_ms_[r.slot][c] < kRateMs) {
            ++suppressed_[r.slot][c];
            return;
        }
        std::string line;
        if (lines_ >= kHourCap) {
            capped_ = true;
            line = basalt::log::render(basalt::log::Level::warning, "basalt gap", "gap warnings capped for this hour");
        } else {
            const int64_t sup = suppressed_[r.slot][c];
            suppressed_[r.slot][c] = 0;
            last_line_ms_[r.slot][c] = now;
            ++lines_;
            const char* site = r.site ? r.site : "";
            line = r.have_parts
                       ? basalt::log::render(basalt::log::Level::warning, "basalt gap",
                                             "slot=%d cause=%s gap_ms=%.1f bar_ms=%g site=%s card=%d window_ms=%.1f round_ms=%.1f "
                                             "emit_ms=%.1f kv_ms=%.1f idle_ms=%.1f command_ms=%.1f lock_ms=%.1f gpu_wait_ms=%.1f "
                                             "cpu_offload_ms=%.1f host_ms=%.1f launch_ms=%.1f t=%lld suppressed=%lld",
                                             r.slot, cause_name(cause), r.gap_ms, bar_ms_, site, r.card, r.window_ms, r.round_ms,
                                             r.emit_ms, r.kv_ms, r.idle_ms, r.command_ms, r.lock_ms, r.parts.gpu_wait_ms,
                                             r.parts.cpu_offload_ms, r.parts.host_ms, r.parts.launch_ms,
                                             (long long) now, (long long) sup)
                       : basalt::log::render(basalt::log::Level::warning, "basalt gap",
                                             "slot=%d cause=%s gap_ms=%.1f bar_ms=%g site=%s card=%d window_ms=%.1f round_ms=%.1f "
                                             "emit_ms=%.1f kv_ms=%.1f idle_ms=%.1f command_ms=%.1f lock_ms=%.1f t=%lld "
                                             "suppressed=%lld",
                                             r.slot, cause_name(cause), r.gap_ms, bar_ms_, site, r.card, r.window_ms, r.round_ms,
                                             r.emit_ms, r.kv_ms, r.idle_ms, r.command_ms, r.lock_ms, (long long) now,
                                             (long long) sup);
        }
        pending_.push_back(std::move(line));
    }

    mutable basalt::core::Mutex mu_;   ///< a leaf: guards all the state below; nothing is taken or written under it
    BASALT_GUARDED_BY(mu_) bool enabled_ = false;
    BASALT_GUARDED_BY(mu_) double bar_ms_ = 50;
    BASALT_GUARDED_BY(mu_) bool all_ = false;
    BASALT_GUARDED_BY(mu_) double gap_max_ms_ = 0;
    BASALT_GUARDED_BY(mu_) double decode_busy_s_ = 0;   ///< the decode busy seconds, added by add_busy
    BASALT_GUARDED_BY(mu_) int64_t decode_tokens_ = 0;  ///< the decode tokens, added by add_tokens
    BASALT_GUARDED_BY(mu_) int64_t counts_[(int) GapCause::kCount] = {};
    BASALT_GUARDED_BY(mu_) double last_gap_[kMaxSlots];               ///< the slot's last gap, -1 when it had none
    BASALT_GUARDED_BY(mu_) RequestTally req_[kMaxSlots];              ///< the current request's tally per slot
    BASALT_GUARDED_BY(mu_) int req_card_[kMaxSlots];                  ///< the current request's card per slot: the latest judged window's
    BASALT_GUARDED_BY(mu_) int64_t last_line_ms_[kMaxSlots][(int) GapCause::kCount];   ///< when the pair last made a line
    BASALT_GUARDED_BY(mu_) int64_t suppressed_[kMaxSlots][(int) GapCause::kCount];   ///< lines dropped for the pair since its last line
    BASALT_GUARDED_BY(mu_) int64_t lines_ = 0;                        ///< gap warning lines made in the current hour window, against the cap
    BASALT_GUARDED_BY(mu_) bool capped_ = false;                      ///< the hour's cap is hit: its further lines count into capped_dropped_
    BASALT_GUARDED_BY(mu_) int64_t budget_start_ms_ = kNoLine;        ///< the current hour window's start, on the records' own emitted clock
    BASALT_GUARDED_BY(mu_) int64_t capped_dropped_ = 0;               ///< lines the cap dropped within the current window
    BASALT_GUARDED_BY(mu_) LastGap last_[kLastRing];
    BASALT_GUARDED_BY(mu_) int last_n_ = 0;
    BASALT_GUARDED_BY(mu_) int last_head_ = 0;
    BASALT_GUARDED_BY(mu_) uint64_t version_ = 0;          ///< grows with every judged window (over the bar or not)
    BASALT_GUARDED_BY(mu_) uint64_t sent_version_ = 0;     ///< version_ when the last XGAP line was taken
    BASALT_GUARDED_BY(mu_) bool first_xgap_ = true;
    BASALT_GUARDED_BY(mu_) GapClock::time_point xgap_at_{};
    BASALT_GUARDED_BY(mu_) std::vector<std::string> pending_;
};

}  // namespace basalt::program::serve
