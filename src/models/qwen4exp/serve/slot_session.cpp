// src/models/qwen4exp/serve/slot_session.cpp - a batch slot as a session of the shared batch driver: its windows on the
// verifier, its kept rows committed at once, its drafts from the drafter's store of the slot.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_state.hpp"
#include "solo_view.hpp"

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

namespace {
// stable insertion sort for the few slots a window holds
template <class Less>
void sort_small(int* v, int n, Less less) {
    for (int i = 1; i < n; ++i) {
        const int x = v[i];
        int j = i;
        for (; j > 0 && less(x, v[j - 1]); --j) v[j] = v[j - 1];
        v[j] = x;
    }
}
}  // namespace

void QfnSlotSession::reset() {
    cum_ = basalt::core::DraftCumAdapt{};
    acc_ = 0.6;
    since_draft_ = 0;
    n_dr_ = 0;
}

int QfnSlotSession::batch_rows() const { return std::min(basalt::kernels::kVerifyMaxT, card().ver->max_t()); }
int QfnSlotSession::max_window() const { return rt_.batch_spec ? rt_.S : 1; }
int64_t QfnSlotSession::batch_context() const { return rt_.slot_context(b_); }   // gpu-mode pool: a replica slot maps to card 0's contexts
basalt::model::BatchShared& QfnSlotSession::batch_shared() { return *card().shared; }
cudaStream_t QfnSlotSession::batch_stream() const { return card().ver->stream(); }

// the last window's commit lands before this window's rows are staged
bool QfnSlotSession::batch_reserve(const basalt::model::DecodeRequest&, std::string& err) { return rt_.commit_settle(card(), err); }

bool QfnSlotSession::batch_forward(const basalt::model::BatchView& v, std::string& err) {
    QfnSlotSession* ss[basalt::kernels::kVerifyMaxT] = {};
    if (v.n > basalt::kernels::kVerifyMaxT) { err = "a batch of more slots than the verifier's window"; return false; }
    for (int i = 0; i < v.n; ++i) ss[i] = static_cast<QfnSlotSession*>(v.ss[i]);   // the driver checked they are this model's
    return rt_.slot_windows(ss, v.reqs, v.n, err);
}

void QfnSlotSession::batch_take(const basalt::model::BatchView& v, int i) {
    const basalt::model::DecodeRequest& r = v.reqs[i];
    if (r.logits != nullptr) card().ver->copy_logits(r0_ + rows_ - 1, r.logits);
}

// the window's picks are on the host already (the verifier draws every row with the slot's sampling)
const int32_t* QfnSlotSession::batch_draw(const basalt::model::BatchView& v, int i, std::string&) {
    return card().win_out + r0_ + rows_ - v.head[i];
}

Result QfnSlotSession::decode_window(const basalt::model::DecodeRequest& r) {
    QfnSlotSession* self = this;
    std::string err;
    if (!rt_.slot_windows(&self, &r, 1, err)) return {Status::Error, err};
    if (r.row_tokens != nullptr) std::copy(card().win_out, card().win_out + r.n_tokens, r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = card().win_out[r.n_tokens - 1];
    if (r.logits != nullptr && !card().ver->copy_logits(r.n_tokens - 1, r.logits)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

// pool_solo: the solo path serves this slot's lone windows when ALL hold: the card's slot views are captured (both
// cards with pool_solo=1), this thread is the card's round worker (it holds the card's lock, and
// run_solo must read none of the command thread's unlocked sampler state), every expert is resident, the batch-spec
// path is on, and the request asks for no logprobs and has no grammar guard (a logprobs or grammar round reads the last
// window's head through paths the solo window does not feed).
bool QfnSlotSession::lone_solo() const {
    const SlotCard& c = card();
    if (!c.solo_ready || c.views == nullptr) return false;
    if (!Runtime::on_round_worker) return false;
    return c.ver->ar_on() && rt_.batch_spec && rt_.bs[(size_t) b_].lp_top < 0 && rt_.bs[(size_t) b_].guard == nullptr;
}

// The lone slot's window on its card's solo path (run_solo): the one-segment window slot_windows builds, on the
// card's verifier bound to the slot's view (solo_view.hpp) with the slot's own sampling.  The kept rows commit on
// the view later (decode_kept's solo branch), which is why the slot's PLE copy comes back from it there.
Result QfnSlotSession::decode_lone(const basalt::model::DecodeRequest& r) {
    SlotCard& c = card();
    std::string err;
    if (!rt_.commit_settle(c, err)) return {Status::Error, err};   // the last batch window's open commit lands first
    // lone_solo() read ar_on() before the path was chosen, but only run_begin refreshes it: another read on this card
    // may have lent the card's cache tail since.  Re-read now; with ar off the solo run would find it inside run_begin
    // and capture a doorbell graph for the view mid-round - fall back instead to exactly the window the driver takes
    // when lone_solo() is false (slot_windows clears solo_last_, so the kept commit that follows is the batch one)
    c.ver->refresh_ar();
    if (!c.ver->ar_on()) { ++c.times->bt_solo_fb; return decode_window(r); }
    if (r.n_tokens < 1 || r.n_tokens > basalt::kernels::kVerifyMaxT)
        return {Status::Error, "a batch window of more than " + std::to_string(basalt::kernels::kVerifyMaxT) + " rows"};
    QfnSlotSession* self = this;
    r0_ = 0;
    rows_ = r.n_tokens;
    pos0_ = r.pos;
    own_ = r.drawn_drafts;
    solo_last_ = false;
    const int pen_h = r.history != nullptr ? r.history_len : 0;
    if (pen_h > 0 && !rt_.stage_penalties(c, &self, &r, 1, pen_h, err)) return {Status::Error, err};
    // The view is the card's session carrying the slot's own state, built once at load (K17a): NOT rebuilt from home
    // each window - on a card with solo views home is also the prompt-read session, which the command thread writes
    // outside the card's lock (serve/prompt_read.cpp:293-295).  Its pointers never move; if this check ever fails the
    // slot's state did, and the view points at a stale one: fail loud, never run a window on it
    basalt::core::SessionState& view = c.views[(size_t) j_];
    const basalt::core::SessionState& slot = *c.states[(size_t) j_];
    if (view.gdn_state != slot.gdn_state || view.qsa_states != slot.qsa_states || view.ple_hist != slot.ple_hist)
        return {Status::Error, "pool_solo: slot " + std::to_string(j_) + "'s state moved since its view was captured"};
    // The view's OWN state pointer moved is one thing; the template's pointers it copied are the other: every one
    // of them is written only at load (solo_view.hpp `view_template_ok` lists them and the exclusions), so reading
    // home here races nothing the command thread does (its prompt read writes home's data, never these pointers)
    if (c.home == nullptr) return {Status::Error, "pool_solo: card has no home session"};   // pool_cards guards the same way
    std::string moved;
    if (!view_template_ok(view, *c.home, moved))
        return {Status::Error, "pool_solo: slot " + std::to_string(j_) + "'s view: " + moved +
                                   " moved since the view was captured"};
    view_ple_in(view, slot);   // the PLE window the batch path advanced in the slot (this worker owns it)
    if (!c.ver->bind_session(&view, err)) return {Status::Error, err};
    c.drive->d.layers = 0;
    c.drive->d.experts = 0;
    c.drive->d.failed = false;
    const Clock::time_point w0 = Clock::now();
    if (!c.ver->run_solo(r.n_tokens, r.tokens, r.pos, *c.pool_fn, *c.pool_user, c.win_out, c.ver->slot_sampling(j_),
                         pen_h > 0 ? *c.d_hist : nullptr, pen_h, err) || c.drive->d.failed) {
        if (c.drive->d.failed && c.drive->d.fail) err = c.drive->d.fail;
        return {Status::Error, err};
    }
    *c.win_rows = r.n_tokens;
    *c.win_segs = 1;
    const double w_ms = std::chrono::duration<double, std::milli>(Clock::now() - w0).count();
    c.times->bt_run += w_ms;
    c.times->bt_solo_run += w_ms;
    ++c.times->bt_solo;
    ++c.times->bt_windows;
    c.times->bt_rows += r.n_tokens;
    solo_last_ = true;
    if (r.row_tokens != nullptr) std::copy(c.win_out, c.win_out + r.n_tokens, r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = c.win_out[r.n_tokens - 1];
    if (r.logits != nullptr && !c.ver->copy_logits(r.n_tokens - 1, r.logits)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

// The prompt through the slot's own windows, each kept whole: exact and slow, for the batch check (a served prompt is read
// by the runtime's prompt path and copied into the slot).
Result QfnSlotSession::prefill_chunk(const basalt::model::PrefillRequest& r) {
    std::vector<int32_t> picks((size_t) batch_rows());
    for (int at = 0; at < r.n_tokens;) {
        basalt::model::DecodeRequest d;
        d.tokens = r.tokens + at;
        d.n_tokens = std::min(batch_rows(), r.n_tokens - at);
        d.pos = r.pos + at;
        d.row_tokens = picks.data();
        basalt::model::ModelSession* self = this;
        if (Result e = decode_window(d); !e.ok()) return e;
        if (Result e = decode_kept(&self, &d.n_tokens, 1); !e.ok()) return e;
        at += d.n_tokens;
    }
    std::string err;
    return rt_.commit_settle(card(), err) ? Result{} : Result{Status::Error, err};
}

// The rows each segment of the last window keeps: the drafter's length rule and draft share learn from them, then the
// commit, beside the drafts when they follow (draft_batch waits for it), else at once.
Result QfnSlotSession::decode_kept(basalt::model::ModelSession* const* sessions, const int* kept, int n) {
    QfnRuntime& rt = rt_;
    if (n != *card().win_segs) return {Status::Error, "qwen4exp: the kept rows do not match the last window's segments"};
    int nk[basalt::kernels::kVerifyMaxT] = {};
    for (int i = 0; i < n; ++i) {
        QfnSlotSession& s = *static_cast<QfnSlotSession*>(sessions[i]);
        if (kept[i] < 1 || kept[i] > s.rows_) return {Status::Error, "qwen4exp: a kept row count out of range"};
        nk[i] = s.kept_ = kept[i];
        const int a = kept[i] - 1, Tw = s.rows_;
        if (Tw > 1 && s.own_) s.cum_.observe(s.dp_, Tw - 1, a);
        if (Tw > 1) s.acc_ = 0.8 * s.acc_ + 0.2 * ((double) a / (double) (Tw - 1));
        card().times->bt_slotwin += 1;
        card().times->bt_tokens += kept[i];
        card().times->bt_dr_off += Tw - 1;
        card().times->bt_dr_acc += a;
        if (rt.logit_hash)
            for (int e = 0; e < kept[i]; ++e)
                basalt::log::raw("LH %d %lld %016llx\n", s.b_, (long long) (s.pos0_ + e), (unsigned long long) rt.row_hash(*card().ver, s.r0_ + e));
    }
    std::string err;
    const Clock::time_point c0 = Clock::now();
    if (solo_last_) {
        // the last window was this slot's solo one (n is its single segment): the solo commit lands the kept rows on
        // the bound view and advances ITS PLE window (verify/commit.cpp), so the slot's copy - what every later batch
        // window, draft and make_view reads - takes it back; no batch commit is open and none opens (*commit_open stays false)
        if (!card().ver->commit(kept[0], err, 3)) return {Status::Error, err};
        view_ple_out(card().views[(size_t) j_], *card().states[(size_t) j_]);
    } else if (rt.batch_spec) {
        if (!card().ver->commit_slots_begin(nk, err)) return {Status::Error, err};
        *card().commit_open = true;
    } else if (!card().ver->commit_slots(nk, err)) {
        return {Status::Error, err};
    }
    card().times->bt_commit += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    return {};
}

Result QfnSlotSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    basalt::model::ModelSession* self = this;
    return draft_batch(&self, &anchor, &pos, &n, 1);
}

// The next windows' drafts of the slots that go on, one slot at a time on its own draft K/V, beside the last window's
// commit.  When not every slot can verify drafts (the window holds as many rows as slots), the slots likeliest to use
// them draft and the others only advance their draft K/V.
Result QfnSlotSession::draft_batch(basalt::model::ModelSession* const* peers, const int32_t*, const int64_t* pos, const int*, int count) {
    constexpr int MR = basalt::kernels::kVerifyMaxT;
    QfnRuntime& rt = rt_;
    if (!rt.batch_spec) return {Status::NotImplemented, "qwen4exp: the slots draft nothing"};
    if (count < 1 || count > MR) return {Status::Error, "qwen4exp: drafts for more slots than a window holds"};
    QfnSlotSession* ss[MR] = {};
    for (int i = 0; i < count; ++i) {
        ss[i] = static_cast<QfnSlotSession*>(peers[i]);
        if (ss[i]->c_ != c_) return {Status::Error, "qwen4exp: drafts for slots of two cards in one call"};
        if (pos[i] != ss[i]->pos0_ + ss[i]->kept_) return {Status::Error, "qwen4exp: drafts after a window the slot did not keep"};
    }
    const Clock::time_point d0 = Clock::now();
    std::string err;
    int ord[MR];
    for (int i = 0; i < count; ++i) ord[i] = i;
    sort_small(ord, count, [&](int x1, int x2) {
        return ss[x1]->acc_ + 0.05 * (double) ss[x1]->since_draft_ > ss[x2]->acc_ + 0.05 * (double) ss[x2]->since_draft_;
    });
    const int nfull = std::min(count, MR - count);
    SlotCard& c = card();   // one card (checked above): its drafter and its last window
    const float* Rw = c.mtp->keep_rows(c.ver->final_R_all(), *c.win_rows, err);
    if (Rw == nullptr) return {Status::Error, err};
    const int64_t HCN = (int64_t) rt.g.hc * rt.g.n_embd;
    basalt::core::SessionState* const ple_was = c.mtp->ple_session();   // what the drafter pointed at before the loop
    for (int ci = 0; ci < count; ++ci) {
        QfnSlotSession& s = *ss[ord[ci]];
        const float* rows = Rw + (size_t) s.r0_ * HCN;
        const int32_t* picks = c.win_out + s.r0_;
        c.mtp->set_ple_session(c.states[(size_t) s.j_]);
        s.n_dr_ = 0;
        if (ci < nfull) {
            c.mtp->set_cum_th(s.cum_.th());
            int nd = 0;
            if (!c.mtp->draft_seq(s.j_, rows, s.rows_, picks, s.pos0_, s.kept_ - 1, s.dr_, err, s.dp_, &nd))
                return {Status::Error, err};
            s.n_dr_ = nd;
            s.since_draft_ = 0;
        } else {
            ++s.since_draft_;
            if (!c.mtp->defer_rows(s.j_, rows, picks, s.kept_, s.pos0_, err)) return {Status::Error, err};
        }
    }
    c.mtp->set_ple_session(ple_was);   // back to what the card's drafter had: a round never names the command thread's rsp
    if (!c.mtp->idle(err)) return {Status::Error, err};   // (the kept rows are copied)
    c.times->bt_draft += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
    if (!rt.commit_settle(c, err)) return {Status::Error, err};
    return {};
}

// every draft the chain made (a lookup proposal is matched against the first)
Result QfnSlotSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = std::min(n_dr_, max_n);
    std::copy(dr_, dr_ + n, ids);
    std::copy(dp_, dp_ + n, conf);
    return {};
}

// the drafts the draft-length rule keeps, as the chain applied it, within the drafter's windows
int QfnSlotSession::own_window(const float* chance, int n) const {
    int T = 1;
    while (T < rt_.S_mtp && T - 1 < n && basalt::core::draft_keep(chance, T - 1, cum_.th())) ++T;
    return T;
}

Result QfnSlotSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || row0 + n > rows_) return {Status::Error, "qwen4exp: logprobs of rows outside the slot's window"};
    if (!card().ver->row_logprobs(r0_ + row0, n, picks, top, out)) return {Status::Error, "logprobs: the head logits read failed"};
    return {};
}

Result QfnSlotSession::copy_logits(int row, float* out) {
    if (row < 0 || row >= rows_ || !card().ver->copy_logits(r0_ + row, out)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

Result QfnSlotSession::resample_row(int row, const float* bias, int32_t& token) {
    if (row < 0 || row >= rows_) return {Status::Error, "qwen4exp: a draw outside the slot's window"};
    const std::vector<float> b(bias, bias + rt_.n_vocab);
    std::string err;
    if (!card().ver->resample_row(r0_ + row, pos0_, b, token, err)) return {Status::Error, err};
    return {};
}

}  // namespace basalt::models::qwen4exp::serve
