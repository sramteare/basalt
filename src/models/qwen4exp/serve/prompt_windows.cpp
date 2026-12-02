// src/models/qwen4exp/serve/prompt_windows.cpp - request prompt_windows operations.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_request.hpp"

namespace basalt::models::qwen4exp::serve {

bool QfnRequest::reads_as_worker0() const {
    return runtime_.card_on_worker(rc_->card) || basalt::core::exp_flag("read_as_worker0", 0) == 1;
}

// A short part of the prompt - the new message of a chat that continues from a checkpoint, the assistant
// header - goes through the verify windows, S tokens at a time, as decode reads them.  The batched path has
// a high fixed cost per run however few tokens it has (it streams every expert the chunk routes to that is
// not in VRAM over PCIe) and it borrows slots it must refill after; a window costs little per token, with
// the misses on the CPU.  Each part below is decided on its own, so a long first message is read batched
// and its header still goes through the windows.  Picture rows need the batched path.
bool QfnRequest::windows_ok(int64_t a, int64_t b) {
    if ((in_slot && !solo_req) || b - a > runtime_.o.short_read) return false;   // (the verifier is bound to this request's state)
    if (rc_->sp->embd_rows != nullptr)
        for (int64_t i = a; i < b; ++i)
            if (rc_->sp->embd_rows[i] != nullptr) return false;
    return true;
}

// tokens [a, b) through the windows: commit all of them, then give the draft layer their residuals
bool QfnRequest::read_windows(int64_t a, int64_t b, std::string& e) {
    basalt::core::progress_at("reading the prompt (verify windows), from token", a);   // not "batched"
    // every token is committed and the picks are discarded: no head sampling while card 0 is held (see set_head_sampling)
    struct NoHeadSampling {
        basalt::core::Verifier& v;
        explicit NoHeadSampling(basalt::core::Verifier& x) : v(x) { v.set_head_sampling(false); }
        ~NoHeadSampling() { v.set_head_sampling(true); }
    };
    std::vector<int32_t> win((size_t) runtime_.S), outw((size_t) runtime_.S), nxt((size_t) runtime_.S);
    for (int64_t q = a; q < b;) {
        if (runtime_.halted()) { e = "cancelled"; return false; }
        const int T = (int) std::min<int64_t>(runtime_.S, b - q);
        for (int t = 0; t < T; ++t) {
            win[(size_t) t] = (int32_t) runtime_.cur[(size_t) (q + t)];
            nxt[(size_t) t] = (int32_t) runtime_.cur[(size_t) (q + t + 1)];
        }
        {   // card 0 per window: run → commit → prefill in one hold - a round between the holds overwrites final_R_all()
            const basalt::program::serve::CardHold hold(runtime_, rc_->card, "read_win");
            // The bound() checks run on cards with solo views only: a verifier left bound to one of its card's own views
            // is not the session this prompt read must run on.
            if (rc_->card >= 0 && rc_->card < (int) runtime_.cards.size()) {
                const SlotCard& vc = runtime_.cards[(size_t) rc_->card];
                if (view_bound(vc)) {
                    e = "read_windows: the card's verifier is bound to a slot view"; return false;
                }
                // a pool card's verifier sits on its home session at every release, and home is the read's rsp session;
                // cards without views (card 0 outside pool, which may hold an SGEN rview between holds) are unchecked
                if (vc.views != nullptr && rc_->ver->bound() != *rc_->rsp) {
                    e = "read_windows: the card's verifier is not bound to the read's session"; return false;
                }
            }
            const NoHeadSampling no_head_sampling(*rc_->ver);   // switched only while held, restored before releasing
            if (runtime_.mtp_on && !rc_->mtp->use_main(e)) return false;   // a round leaves the last slot's drafter store current
            rc_->drive->d.layers = 0;
            rc_->drive->d.experts = 0;
            rc_->drive->d.failed = false;
            if (!rc_->ver->run(T, win.data(), q, *rc_->pool_fn, *rc_->pool_user, outw.data(), e) || rc_->drive->d.failed) {
                if (rc_->drive->d.failed && rc_->drive->d.fail) e = rc_->drive->d.fail;
                return false;
            }
            if (!rc_->ver->commit(T, e) || (runtime_.mtp_on && !rc_->mtp->prefill(rc_->ver->final_R_all(), nxt.data(), T, q, e))) return false;
            q += T;
            runtime_.pp_reached = q;
        }
    }
    // the batched prompt path (other streams), checkpoints and snapshots may follow: the last commit first, card 0's
    // round kept off it: a round orders on the pending commit but may only read the session complete after it
    bool wc = false;
    {
        const basalt::program::serve::CardHold hold(runtime_, rc_->card, "read_win_wait");
        wc = rc_->ver->wait_commit(e);
    }
    if (!wc) return false;
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - runtime_.pp_t0).count();
    std::printf("PP %lld %lld %.0f %.1f\n", (long long) b, (long long) runtime_.pp_total, ms,
                ms > 0.0 ? 1000.0 * (double) (b - runtime_.pp_from) / ms : 0.0);
    basalt::core::progress_beat();
    std::fflush(stdout);
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
