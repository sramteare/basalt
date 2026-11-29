// src/models/qwen4exp/serve/kv_wait_stat.hpp - the log state of one card 0 batch slot's K/V wait: why the slot
// waits - (L) a prompt read beside the slot blocks the elastic-KV shrink (its loan out, or an overlapped read),
// (P) the command thread is asked to park, (O) the grow was refused with neither of those set (a guard: no such
// kv_fit path today) - and how
// many ms each took.  Pure: no clock, no logging.  round_prologue (serve/batch.cpp) feeds it one visit per round
// and logs what the verdict asks for; slot_activating (qfn_state.hpp) resets it when a slot is reactivated, as it
// does for kv_wait and park_ask_served.  A slot's state is touched only on the thread that runs card 0's round
// prologue (its worker, or the command thread when card 0 has none) and under that card's hold.
#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp::serve {

struct KvWaitStat {
    enum Reason : uint8_t { NoWait = 0, Loan = 1, Park = 2, Other = 3 };
    enum Verdict : int { Stay = 0, Start = 1, Turn = 2, End = 3 };

    int64_t seg_ns{};     // the current reason's segment: the previous prologue of this slot
    double loan_ms{};     // time spent in (L): a prompt read beside the slot blocking the shrink
    double park_ms{};     // time spent in (P): waiting for the command thread's park service
    double other_ms{};    // time spent in (O): a grow refusal with neither of those set (a guard)
    Reason reason{NoWait};   // the reason the previous prologue saw (NoWait: no wait in progress)
    uint8_t logged{};        // bit r-1: the reason r's line logged

    /// One prologue visit of this slot at `now_ns` (steady-clock ns).  `waiting`: the slot must wait again this
    /// round; `r`: this round's reason (used when `waiting`); `ends`: the wait ends at this prologue (the fit
    /// succeeded, or the slot stops at the expert cache's floor).  The time from the previous prologue to this one
    /// goes to the reason the previous one saw; the wait's first round starts its clock (its time before was a
    /// running slot), and the ending round closes the last segment.  Start and Turn say log this round's reason
    /// line - once per reason per wait; End says log the split line, `loan_ms`, `park_ms` and `other_ms` holding
    /// the totals,
    /// and the caller calls reset() after logging it.  `waiting` and `ends` are never both set.  A wait can only
    /// end without a visit (a cancelled slot) if slot_activating resets the state first, so a live state here is
    /// always the wait in progress and `reason == NoWait` marks a new one.
    Verdict visit(int64_t now_ns, bool waiting, Reason r, bool ends) {
        if (waiting) {
            if (reason == NoWait) {   // the wait's first round: fresh totals, its line goes once
                reason = r;
                seg_ns = now_ns;
                loan_ms = park_ms = other_ms = 0;
                logged = static_cast<uint8_t>(1u << (r - 1));
                return Start;
            }
            add(now_ns - seg_ns);
            seg_ns = now_ns;
            if (r == reason) return Stay;
            reason = r;
            const uint8_t bit = static_cast<uint8_t>(1u << (r - 1));
            if ((logged & bit) != 0) return Stay;   // this reason's line went already
            logged |= bit;
            return Turn;
        }
        if (ends) {
            if (reason == NoWait) return Stay;   // it stopped without a wait of ours: no line
            add(now_ns - seg_ns);
            return End;
        }
        reset();   // its wait mark vanished between prologues (a cancelled slot): dropped in silence
        return Stay;
    }

    void reset() {
        seg_ns = 0;
        loan_ms = park_ms = other_ms = 0;
        reason = NoWait;
        logged = 0;
    }

  private:
    void add(int64_t ns) {
        const double ms = static_cast<double>(ns) / 1e6;
        if (reason == Loan) loan_ms += ms;
        else if (reason == Park) park_ms += ms;
        else if (reason == Other) other_ms += ms;
    }
};

}  // namespace basalt::models::qwen4exp::serve
