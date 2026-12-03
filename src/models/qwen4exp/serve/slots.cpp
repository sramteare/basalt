// src/models/qwen4exp/serve/slots.cpp - slots operations.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_request.hpp"
#include "basalt/core/copy_stream.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {
bool sync_device(const char* what, std::string& e) {
    const cudaError_t ce = cudaDeviceSynchronize();
    if (ce != cudaSuccess) {
        e = std::string(what) + ": " + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

// The in-scope copy stream's own wait: with no stream open the copy helpers took the legacy path, where every
// copy has landed when it returns, so there is nothing to wait for.
bool sync_stream(const char* what, cudaStream_t s, std::string& e) {
    if (s == nullptr) return true;
    const cudaError_t ce = cudaStreamSynchronize(s);
    if (ce != cudaSuccess) {
        e = std::string(what) + ": " + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

// FNV-1a 64 over finished host bytes: the copy-checksums diagnostic (off unless --exp copy_checksums=1). Each
// overload hashes the payload only - a vector's size(), a ConversationBuffer's logical size(), never either's
// capacity or a segment's spare room.
uint64_t fnv1a(uint64_t h, const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}
uint64_t fnv1a(uint64_t h, const basalt::core::ConversationBuffer& buf) {
    buf.visit(0, buf.size(), [&](const uint8_t* p, size_t n, size_t) { h = fnv1a(h, p, n); return true; });
    return h;
}
uint64_t fnv1a(uint64_t h, const basalt::core::ConversationBuffer& buf, size_t off, size_t n) {
    buf.visit(off, n, [&](const uint8_t* p, size_t m, size_t) { h = fnv1a(h, p, m); return true; });
    return h;
}
uint64_t fnv1a(uint64_t h, const basalt::core::CheckpointBytes& v) { return fnv1a(h, v.data(), v.size()); }

// The bytes of the image buffer at page `page`, head `head`, in a per-cell layout: `[page][head][cell in page][row]`
// (fp16 and int8 codes, int8 scales, q4 blocks - the head_dim fastest, the groups never cross a cell). The row is
// the buffer's bytes per cell per head, derived from the image metadata: size() = cells * heads * row. False when
// the buffer is not that shape (a format or a layout this helper does not know).
bool draft_cell_rows(const basalt::core::ConversationKv& img, const basalt::core::ConversationBuffer& buf,
                     size_t& page_stride, size_t& row) {
    if (img.cells <= 0 || img.heads <= 0 || img.page_size <= 0 || buf.size() == 0) return false;
    if (img.cells % img.page_size != 0) return false;
    const size_t cell_rows = (size_t) (img.cells / img.page_size);
    if (buf.size() % cell_rows != 0) return false;
    const size_t pb = buf.size() / cell_rows;
    if (pb % (size_t) img.heads != 0) return false;
    page_stride = pb;
    row = pb / (size_t) img.heads;
    return true;
}

// head = the image's cells [0, upto), tail = [upto, cells): the page-quantized split of the draft image (the
// split-hash diagnostic, off unless --exp copy_checksums=1). A buffer whose cell rows cannot be derived hashes
// whole pages below `upto` as head and the last partial page as tail.
void fnv1a_draft_split(uint64_t& head, uint64_t& tail, const basalt::core::ConversationKv& img,
                       const basalt::core::ConversationBuffer& buf, int64_t upto) {
    if (buf.size() == 0 || img.page_size <= 0) return;
    const int64_t ps = img.page_size;
    size_t page_stride = 0, row = 0;
    if (draft_cell_rows(img, buf, page_stride, row)) {
        const int64_t pages = img.cells / ps;
        for (int64_t p = 0; p < pages; ++p) {
            const int64_t c0 = p * ps, c1 = (p + 1) * ps;
            const int64_t h_hi = std::min(upto, c1);   // head part of the page: cells [c0, h_hi)
            const int64_t t_lo = std::max(upto, c0);   // tail part of the page: cells [t_lo, c1)
            for (int64_t h = 0; h < img.heads; ++h) {
                const size_t base = (size_t) ((uint64_t) ((uint64_t) p * (uint64_t) img.heads + (uint64_t) h) *
                                               (uint64_t) page_stride);
                if (h_hi > c0) head = fnv1a(head, buf, base, (size_t) ((uint64_t) (h_hi - c0) * row));
                if (t_lo < c1) tail = fnv1a(tail, buf, base + (size_t) ((uint64_t) (t_lo - c0) * row),
                                            (size_t) ((uint64_t) (c1 - t_lo) * row));
            }
        }
        return;
    }
    if (buf.size() % (size_t) (img.cells / ps) != 0) return;   // not a page-uniform layout either: leave it unhashed
    const size_t pb = buf.size() / (size_t) (img.cells / ps);
    const size_t head_pages = std::min<size_t>((size_t) ((upto + ps - 1) / ps), (size_t) (img.cells / ps));
    head = fnv1a(head, buf, 0, pb * head_pages);
    tail = fnv1a(tail, buf, pb * head_pages, pb * ((size_t) img.cells / (size_t) ps - head_pages));
}

// The --exp draft_copy_exact=1 diagnostic: zero the image's cells [upto, cells), so what the slot's store gets past
// the prompt's last cell is zeros - never what the main store's last page held from before. A buffer whose cells
// cannot be laid out on their own is left as it is.
void zero_draft_tail(basalt::core::ConversationKv& img, basalt::core::ConversationBuffer& buf, int64_t upto) {
    size_t page_stride = 0, row = 0;
    if (!draft_cell_rows(img, buf, page_stride, row)) return;
    const int64_t ps = img.page_size;
    for (int64_t p = upto / ps; p < img.cells / ps; ++p) {
        const int64_t t_lo = std::max(upto, p * ps);
        for (int64_t h = 0; h < img.heads; ++h) {
            const size_t base = (size_t) ((uint64_t) ((uint64_t) p * (uint64_t) img.heads + (uint64_t) h) *
                                          (uint64_t) page_stride);
            buf.visit(base + (size_t) ((uint64_t) (t_lo - p * ps) * row),
                      (size_t) ((uint64_t) ((p + 1) * ps - t_lo) * row),
                      [&](uint8_t* q, size_t m, size_t) { std::memset(q, 0, m); return true; });
        }
    }
}
}  // namespace

// Everything that wrote the solo session (rsp) before a copy reads it, waited for.  Replaces the copy paths' leading
// cudaDeviceSynchronize, which stopped card 0's round streams too: each producer's own stream or event is enough.
bool QfnRuntime::rsp_settled(const ReadCard& rc, std::string& e) {
    // The first token's verifier window and its commit: the commit graph waits for the window's compute stream
    // (ev_commit_go_ on it, verify/commit.cpp), writes the state on its own stream and the lazy GDN layers on it
    // too (apply_lazy re-records the event), so the commit's event covers the window's writes to rsp as well as the
    // commit's - no separate sync of the verifier's compute stream. The pipelined chain's same commit.
    // gpu-mode pool: under its card's lock: the commit being waited for may be one of that card's worker rounds
    // still queued, so these waits may wait for that round to end (the round holds the lock; the wait is on its
    // commit event).
    {
        const basalt::program::serve::CardHold hold(*this, rc.card, "rsp_settled");
        if (!rc.ver->wait_commit(e)) return false;
        // ver_b is card 0's second chain: pipe_on needs a layer split, and a layer split has no read card but
        // card 0 (init_read_card refuses one), so rc.card is 0 whenever this runs
        if (pipe_on && !ver_b.wait_commit(e)) return false;
    }
    // The drafter: the prompt's draft-K/V rows (the prompt path syncs its stream, prefill/draft_kv.cpp) and
    // admit_draft's prefill (prefill.cpp syncs the drafter's stream at its end, with the last window's draft chain
    // queued behind it).  None of it writes rsp, but the draft store's save and copy_store read the state it wrote,
    // so wait for its stream here too (a no-op when it is empty).
    if (batch_spec && !rc.mtp->idle(e)) return false;
    // The prompt read's prefill streams: nothing to wait for - Prefill::run's finish synchronizes its compute
    // stream and its expert copy stream (prefill/run.cpp), so every write to rsp has landed when the read returns.
    // The checkpoint copies: nothing to wait for either - checkpoint_at device-syncs before it snapshots
    // (serve/conversation.cpp), a save still on its way to the host was finished by ckd_finish() before the
    // admission (program/serve/request_finish.cpp), and a save only ever reads rsp.
    // Legacy-stream work the command thread itself queued that writes rsp: a plain cudaMemcpy/device_copy H2D from
    // pageable memory can return before the bytes land, and a nullptr-stream kernel (settle_resident's) runs there
    // too.  A non-blocking copy stream is not ordered after the legacy stream, so wait for it here.  This syncs ONLY
    // the legacy stream; every round stream (verifier, drafter, the penalty upload since its own step) is
    // non-blocking, so it waits for no card's round.
    const cudaError_t ce = cudaStreamSynchronize(cudaStreamLegacy);
    if (ce != cudaSuccess) {
        e = std::string("batch admission: the legacy stream failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

// a view of the solo session carrying slot b's state: what the request path and the solo verifier work on for a
// request that runs in that slot
void QfnRuntime::make_view(basalt::core::SessionState& v, int b) {
    const basalt::core::SessionState& t = *bslot_ss[0][(size_t) b];
    v = ss;
    v.gdn_state = t.gdn_state;
    v.qsa_states = t.qsa_states;
    v.ple_hist = t.ple_hist;
    v.ple.hist = t.ple_hist;
    v.ple_prev[0] = t.ple_prev[0];
    v.ple_prev[1] = t.ple_prev[1];
    v.ple_token = t.ple_token;
    v.ple.token = &v.ple_token;
    v.ple.prev = v.ple_prev;
}

// gpu-mode pool: slot b's own session, on its card (card 0's: the same object as *bslot_ss[0][b])
basalt::core::SessionState& QfnRuntime::slot_state(int b) {
    SlotCard& c = card_of(b);
    return *c.states[(size_t) (b - c.first)];
}

// the session a request just left behind (its prompt) -> slot b's sessions, on every stage
bool QfnRuntime::copy_to_slot(int b, const std::vector<int32_t>& ids, int64_t tail_id, std::string& e,
                              std::optional<basalt::program::serve::CardHold>* keep, int* refused_card) {
    const int64_t upto = (int64_t) ids.size();
    // The hold the function takes for its LAST phase is handed out through `keep` when one is given, so it outlives
    // the call: BADM keeps the target card's lock from the copy's last phase on that card through activation and the
    // BADM line, with no gap for a round of that card to run between the drafter rebind (begin_request) and the
    // activation. Without `keep` it is a local that goes when the function returns, exactly as before. A false
    // return after the last phase took its hold leaves `*keep` held (BADM resets it on the failure path); a false
    // return before it leaves `*keep` empty.
    std::optional<basalt::program::serve::CardHold> local_hold;
    std::optional<basalt::program::serve::CardHold>& last = keep != nullptr ? *keep : local_hold;
    const ReadCard& rc = read_cards[(size_t) book_card];   // the request's card: the read session it copies from
    const SlotCopy plan = slot_copy_plan(rc.card, slot_card(b), true);
    if (plan == SlotCopy::refuse) {
        // a refusal returns before the last phase, so `*keep` stays empty, as the comment above requires
        e = "batch admission: a prompt read on card " + std::to_string(rc.card) + " cannot be copied into slot " +
            std::to_string(b) + " on card " + std::to_string(slot_card(b));
        return false;
    }
    if (plan == SlotCopy::staged) {
        // gpu-mode pool: the slot is not card 0's (today: always another card than the read's; later also a read
        // on the slot's own card): the state copies through host memory, and (C2) below backs the target's cells
        // first (EK3).
        // Save from the request's session on the reading card, then restore on the slot's card.
        SlotCard& c = card_of(b);
        const int j = b - c.first;
        basalt::core::ConversationCheckpoint ck;
        std::vector<basalt::core::ConversationKv> imgs;
        basalt::core::ConversationKv img_draft;
        {
            // (A) the reading card's side, unlocked: rsp is the command thread's and the target slot stays inactive
            // until BADM, so no round touches either. The copies issue on this thread's own stream and sync only it:
            // a device sync here would wait for the reading card's round streams too, with or without a lock.
            const basalt::core::OnDevice on0(rc.dev);
            if (!rsp_settled(rc, e)) return false;   // the one wait for everything that wrote rsp
            ck.ids = ids;
            const cudaStream_t cs = basalt::core::thread_copy_stream();
            const basalt::core::ConversationCopyStream cscope(cs);
            if (!basalt::core::conversation_checkpoint_save(ck, **rc.rsp, g, e)) return false;
            imgs.resize((size_t) (*rc.rsp)->qsa_alloc);
            for (int64_t l = 0; l < (*rc.rsp)->qsa_alloc; ++l)
                if (!basalt::core::conversation_kv_save(imgs[(size_t) l],
                                                        (*rc.rsp)->qsa_states[(*rc.rsp)->qsa_ord0 + l], g, upto,
                                                        true, e))
                    return false;
            // the stream's own sync in place of the per-layer device syncs: the host images are whole before
            // anything reads them - phase (C) restores them on card 1
            if (!sync_stream("batch admission: copy stream failed", cs, e)) return false;
        }   // the copy-stream scope is closed before the drafter phase and before any device switch
        // (A) -> (B) invariant: nothing may advance rsp or the reading card's drafter main store between them. The
        // command thread owns rsp and runs (A) and (B) back to back, and no round (its worker's included) touches
        // either, so card 1's drafter store is at the same position as its K/V - otherwise it would be from another
        // position.
        // (B) the reading card's drafter: the draft layer's K/V out of its main store - `rc.mtp` is its drafter, so
        // under its lock, and on the legacy copy path (no scope open), which is fine while the hold keeps the round
        // off
        if (batch_spec) {
            const basalt::core::OnDevice on0(rc.dev);
            const basalt::program::serve::CardHold hold(*this, rc.card, "copy_to_slot_draft");
            // the (A) -> (B) check: the main store's end is `upto`, the same position phase (A) saved the K/V to.
            // A solo-path admission got it from admit_draft's last cell (for the prompt's last token, the one
            // pairing the first generated token); a first_in_batch admission's read ran to that token itself and
            // its windows' draft rows end there (request_finish.cpp skips admit_draft for it).
            // A different number means the drafter advanced between them, so img_draft would be from another position.
            const int64_t written = rc.mtp->store_cells(rc.mtp->main_store());
            if (written != upto)
                basalt::log::warn("basalt serve", "batch admission: CUDA%d's drafter main store holds %lld cells, "
                                  "the slot copies %lld (slot %d: its draft K/V would be from another position)",
                                  rc.dev, (long long) written, (long long) upto, b);
            if (!rc.mtp->use_main(e)) return false;
            if (!rc.mtp->idle(e)) return false;
            if (!rc.mtp->save_store(rc.mtp->main_store(), upto, img_draft, e)) return false;
        }
        if (basalt::core::exp_flag("draft_copy_exact", 0) == 1) {   // diagnostic: card 1's draft copy becomes exact:
            // its cells [upto, the page-rounded end) are zeros by the time (C3) restores img_draft into store j,
            // whatever the main store's last page held before the prompt's last cell. The checksum line's draft
            // hashes below reflect the zeroed image, so they verify the change itself.
            for (basalt::core::ConversationBuffer* p :
                 {&img_draft.k, &img_draft.v, &img_draft.k_scale, &img_draft.v_scale, &img_draft.pooled})
                zero_draft_tail(img_draft, *p, upto);
        }
        if (basalt::core::exp_flag("copy_checksums", 0) == 1) {   // diagnostic: are the bytes this copy hands the slot
            // the same between runs? Every image is host-side and final here: (A)'s sync_stream landed ck and imgs,
            // and save_store's D2H copies (device_copy, and its ring's stream sync) are synchronous.
            uint64_t hs = 14695981039346656037ULL, hk = hs, hd = hs, dh = hs, dt = hs;
            for (const basalt::core::CheckpointBytes* s :
                 {&ck.state_a, &ck.state_b, &ck.state_c, &ck.state_d, &ck.state_e})
                if (!s->empty()) hs = fnv1a(hs, *s);
            for (const basalt::core::ConversationKv& img : imgs)
                for (const basalt::core::ConversationBuffer* p :
                     {&img.k, &img.v, &img.k_scale, &img.v_scale, &img.pooled})
                    hk = fnv1a(hk, *p);
            // draft_head / draft_tail split the draft image at `upto` (the last cell the prompt owns): the head is
            // what the slot's conversation needs, the tail is the page-quantized remainder of the last page - the
            // bytes the (B) check warns about.
            for (const basalt::core::ConversationBuffer* p :
                 {&img_draft.k, &img_draft.v, &img_draft.k_scale, &img_draft.v_scale, &img_draft.pooled}) {
                hd = fnv1a(hd, *p);
                fnv1a_draft_split(dh, dt, img_draft, *p, upto);
            }
            basalt::log::info("basalt serve", "copy checksums: slot %d, %lld cells: state %016llx, kv %016llx, "
                              "draft %016llx, draft_head %016llx, draft_tail %016llx", b, (long long) upto,
                              (unsigned long long) hs, (unsigned long long) hk, (unsigned long long) hd,
                              (unsigned long long) dh, (unsigned long long) dt);
        }
        // (C) the slot's card, in three phases the way copy_from_slot's (1a)/(1b)/(3) does it: (C1) the card's
        // lock held short for the producer waits and the inactive check, (C2) the target's cells backed under the
        // card's lock (EK3, as card 0's path below) and the checkpoint and K/V restores unlocked on this thread's
        // copy stream - an inactive slot is none of its worker's, so nothing writes slot_state(b) under them -,
        // (C3) the drafter rebind under the kept hold,
        // held through activation and the BADM line. The card-to-card path stays host-staged in this step:
        // card 0 -> host images -> card 1; peer access is enabled on both ordered pairs, and cudaMemcpyPeerAsync
        // is a later, measured change.
        double c2_ms = 0.0;
        {
            // (C1) the slot's card under its lock, kept short: the producer waits replace the device sync that
            // used to stop card 1's round streams too - the previous conversation's last window and commit (a
            // batch commit lands on its streams before its worker frees the lock), the drafter's own stream
            // (store j is written on it: the rounds that drafted this slot drain it at their end, this wait
            // makes that the phase's own guarantee, and it is a no-op when empty), and the legacy stream; all
            // of card 1's round streams are non-blocking, so these wait for no round.
            const Clock::time_point t0 = Clock::now();
            const basalt::program::serve::CardHold hold(*this, slot_card(b));
            const basalt::core::OnDevice on_c(c.dev);
            if (!c.ver->wait_commit(e)) return false;             // the slot's last window and its commit
            if (batch_spec && !c.mtp->idle(e)) return false;      // the drafter's stream: store j is written on it
            const cudaError_t le = cudaStreamSynchronize(cudaStreamLegacy);
            if (le != cudaSuccess) {
                e = std::string("batch admission: the legacy stream failed: ") + cudaGetErrorString(le);
                return false;
            }
            if (bs[(size_t) b].active) {   // only this thread admits: false here stays false until BADM activates
                e = "batch admission: slot " + std::to_string(b) + " is still active";
                return false;
            }
            last_copy_ms[0] = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }   // the hold and the device close here: card 1's worker may round its OTHER active slots while (C2) moves the bytes
        {
            // (C2) unlocked: the target slot stays inactive until BADM activates it, and its worker rounds
            // active slots only, so no round reads or writes slot_state(b) under these copies; the target's
            // cells are backed first, under the card's own lock (EK3). They issue on this thread's own stream
            // and sync only it: the one sync_stream in place of the old device sync waits for no card's round,
            // and lands the session before (C3) and before the images go out of scope.
            const Clock::time_point t0 = Clock::now();
            const basalt::core::OnDevice on_c(c.dev);
            basalt::core::SessionState& to = slot_state(b);
            {   // (EK3) like card 0's path below at its `copy_to_slot_kv` hold: back the copied cells and the
                // room past them first, under the card's lock: a card-1 grow maps only the card's own free VRAM
                // (kv.cpp's kv_fit_card1 - no shrink, no park, no cache); on false the admission fails here,
                // the same handling that path has.  (EK4) the release is card 0's too: the target's cells past
                // `upto + kKvGrowCells` (a former conversation's surplus) go back to the card's free VRAM -
                // card 1 has no other give-back path (conversation.cpp's idle_list excludes it)
                const basalt::program::serve::CardHold hold(*this, slot_card(b), "copy_to_slot_kv");
                // (EK7) (EK4)+(EK5), moved here from after (C3): the read session (the replica's `st.ss`,
                // ReadCardState::rsp) no longer needs its prompt's cells - (A) saved them to the host images this
                // phase restores (slots.cpp above) - and while it still held them, the C2 fit below had to grow the
                // target to `upto + kKvGrowCells` with the WHOLE prompt still mapped in the read session: a long
                // card-1 prompt needed free VRAM for TWO copies at once.  Given back to the card's free VRAM down
                // to the floor BEFORE the fit, under this same hold (the read ran on the slot's card, else the
                // (C1)-(C3) holds cover another card's lock, not this session's; the session is a replica one), the
                // fit can buy those cells back.  (A) succeeded: every (A)/(B) failure returned before this point.
                // Card 0's equivalent is the request's release_room (qfn_restore.cpp: `rsp` down to the next
                // request's room under CardHold(0) when the next restore mounts) plus kv_give_back and the idle
                // parking, neither of which a card-1 session can use.  A failed give-back costs VRAM, never the
                // admission: the copy restores from the host images either way.
                if (rc.card != 0 && rc.card == slot_card(b) && session_card(**rc.rsp) != 0 && &**rc.rsp != &slot_state(b)) {
                    std::string re;
                    const bool gave_back = kv_release(**rc.rsp, kv_floor, re);
                    if (!gave_back && !re.empty())
                        basalt::log::warn("basalt serve", "batch admission: CUDA%d's read session give-back failed: %s",
                                          rc.card, re.c_str());
                    // (EK5) the book's `live` claimed this session's cells (rc.card == book_card: the loaded members
                    // ARE this read card's book, qfn_state.hpp:637), and the release above gave them back: a later
                    // prompt starting with `live` must not be read live-sourced off unmapped cells.  `live_ok =
                    // false` is the whole invalidation - every reader gates on it (restore()'s search,
                    // pick_read_card's shelf_best and loaded-book check); the vectors stay, the caller activates
                    // the slot from runtime_.live after this returns.  Since EK8 the length test below alone
                    // decides: a give-back that unmapped nothing leaves `live` within the backed cells and the
                    // entry stands; a partial one invalidates only when it left `live` longer than what stayed backed.
                    if (const int64_t backed = basalt::core::session_kv_cells(**rc.rsp);
                        backed >= 0 && (int64_t) live.size() > backed) live_ok = false;   // < 0: no arenas, all backed
                }
                bool fit_ok = kv_fit(to, upto + kKvGrowCells, e);
                if (!fit_ok && session_card(to) != 0 &&
                    kv_short_c[(size_t) slot_card(b)].load()) {   // EK10a: the card's idle conversations go before
                    // the admission is refused (the same park make_room's replica branch does for a read), under
                    // this hold: the TARGET slot is never a candidate (`skip`: the fit
                    // just asked for its room; its old conversation stays mapped) and the read session is not a
                    // listed slot at all (idle_list's card != 0 lists slots only).  Retry once; refuse below
                    // only if it still refuses.
                    const int64_t short_b = kv_card1_short_bytes(to, upto + kKvGrowCells);
                    std::string pe;
                    const int64_t given = park_idle(&to, short_b, true, pe, slot_card(b), b);
                    if (given > 0) {
                        basalt::log::info("basalt batch", "pool CUDA%d: parked %lld MiB of idle conversations "
                                          "for an admission", slot_card(b), (long long) (given >> 20));
                        e.clear();
                        fit_ok = kv_fit(to, upto + kKvGrowCells, e);
                    } else if (!pe.empty())
                        basalt::log::warn("basalt batch", "slot %d's admission: parking CUDA%d's idle "
                                          "conversations: %s", b, slot_card(b), pe.c_str());
                }
                if (!fit_ok || !kv_release(to, upto + kKvGrowCells, e)) {
                    // (EK4) a replica refusal is read from that card's own flag, never card 0's kv_short nor another
                    // card's (the fit ran
                    // on this thread under this hold, so the flag is this fit's answer).  It only names the stop in the
                    // log; the caller ends the admission (request_finish: "batch admission failed"). For this replica
                    // no-VRAM refusal that end is now an `ERR context_no_room_card` (below), so the server re-picks a
                    // card with room (FX5f); any other copy failure still ends BADM done, the engine runs on - as
                    // card 0's refusal's handling always did.
                    if (session_card(to) != 0 && kv_short_c[(size_t) slot_card(b)].load()) {
                        basalt::log::warn("basalt batch", "slot %d's admission refused: %s", b, e.c_str());
                        // (FX5f) this is the replica card's own no-VRAM refusal: name the card to BADM's caller so it
                        // prints `ERR context_no_room_card` (like make_room's read refusal) and the server re-picks a
                        // card with room, instead of ending the request on the empty reply this admission left. The
                        // slot was never written (the restore below never ran), so it can be handed back untouched.
                        if (refused_card != nullptr)
                            *refused_card = slot_card(b);
                    }
                    return false;
                }
            }
            const cudaStream_t cs = basalt::core::thread_copy_stream();
            const basalt::core::ConversationCopyStream cscope(cs);
            if (!basalt::core::conversation_checkpoint_restore(ck, to, g, e)) return false;
            for (int64_t l = 0; l < to.qsa_alloc; ++l)
                if (!basalt::core::conversation_kv_restore(imgs[(size_t) l], to.qsa_states[to.qsa_ord0 + l], g, upto,
                                                           true, e))
                    return false;
            if (!sync_stream("batch admission: copy stream failed", cs, e)) return false;
            c2_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }   // the copy-stream scope and the device close before (C3) takes the card's lock again
        // (C3) the card's lock again, handed out through `keep` as before: the drafter is shared by every card 1
        // slot, so its rebind stays held, and the hold runs through activation and the BADM line - no round of
        // the card starts between `begin_request` and the activation. The worker's own end-of-round waits (its
        // commit settle, and its drain of the drafter's stream at each draft pass) leave the rebind a quiet
        // drafter, exactly what the old device sync under the same hold had left.
        const Clock::time_point t3 = Clock::now();
        const basalt::core::OnDevice on_c(c.dev);
        last.emplace(*this, slot_card(b));   // the (C3) hold: the last phase for a card 1 target, kept alive
                                             // through `keep` so the rebind is covered up to the BADM line
        if (batch_spec) {   // store j: its ended sequence's deferred rows are dropped (they would only be
                            // overwritten), then the working state holds slot j
            c.mtp->drop_pending(j);
            if (!c.mtp->use_store(j, e)) return false;
            if (!basalt::core::conversation_kv_restore(img_draft, c.mtp->kv_state(), g, upto, false, e)) return false;
            c.mtp->wrote(0, upto);   // the working state goes back to store j on its next use_store
            // this card's drafter never saw the request: as card 0's `draft_begin` does at its start, clear the
            // draft head's extra context rows (the previous reply's notes) and queue this conversation's tokens
            // the draft subset lacks; `begin_request` switches to its own device.  A first_in_batch admission's
            // ids end at the prompt's next-to-last token and `tail_id` is its last one (the request's x, which
            // its first window feeds): card 0's drafter noted all n tokens at draft_begin (qfn_restore.cpp),
            // and this one must see the same prompt.  A solo-path admission's live already holds every token
            // and passes -1, so its list is exactly as before.
            std::vector<int64_t> prompt_ids(ids.begin(), ids.end());
            if (tail_id >= 0) prompt_ids.push_back(tail_id);
            c.mtp->begin_request(prompt_ids.data(), (int64_t) prompt_ids.size());
            if (!sync_device("batch admission: device sync failed", e)) return false;
        }
        last_copy_ms[1] = c2_ms;
        last_copy_ms[2] = std::chrono::duration<double, std::milli>(Clock::now() - t3).count();
        return true;   // (EK7) the read session's floor release ran in (C2), before the target's fit
    }
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        basalt::core::SessionState& from = k == 0 ? *rsp : stages[k - 1]->ss;
        basalt::core::SessionState& to = *bslot_ss[k][(size_t) b];
        if (from.gdn_state == to.gdn_state) continue;   // the same state (slot 0, or the request's own slot)
        const basalt::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
        if (k == 0) {   // card 0's own target (pool mode has no stages): the copy below is for a split's stages
            // the elastic KV changes card 0's cache, so it changes under card 0's lock: the slot backs the
            // copied cells and its room past them, and gives back the rest
            {
                const basalt::program::serve::CardHold hold(*this, 0, "copy_to_slot_kv");
                if (!kv_fit(to, upto + kKvGrowCells, e) || !kv_release(to, upto + kKvGrowCells, e)) return false;
            }
            // the copies run unlocked, on this thread's stream and no one else's: the target slot stays inactive
            // until BADM activates it, and rsp belongs to the command thread, so no round is reading either
            if (!rsp_settled(e)) return false;   // the one wait for everything that wrote rsp
            const cudaStream_t cs = basalt::core::thread_copy_stream();
            const basalt::core::ConversationCopyStream cscope(cs);
            basalt::core::ConversationCheckpoint ck;
            ck.ids = ids;
            if (!basalt::core::conversation_checkpoint_save(ck, from, g, e) ||
                !basalt::core::conversation_checkpoint_restore(ck, to, g, e))   // the restore syncs the stream
                return false;
            for (int64_t j = 0; j < from.qsa_alloc; ++j) {
                basalt::core::ConversationKv img;
                // save and restore on the one stream order themselves; its sync in place of the old device
                // sync waits for no round, and lands the image before it goes out of scope
                if (!basalt::core::conversation_kv_save(img, from.qsa_states[from.qsa_ord0 + j], g, upto, true, e) ||
                    !basalt::core::conversation_kv_restore(img, to.qsa_states[to.qsa_ord0 + j], g, upto, true, e))
                    return false;
                if (!sync_stream("batch admission: copy stream failed", cs, e)) return false;
            }
            continue;
        }
        // a stage's part of the state (a layer split, never a pool card): exactly as today
        if (!sync_device("batch admission: device sync failed", e)) return false;
        basalt::core::ConversationCheckpoint ck;
        ck.ids = ids;
        if (!basalt::core::conversation_checkpoint_save(ck, from, g, e) ||
            !basalt::core::conversation_checkpoint_restore(ck, to, g, e))
            return false;
        for (int64_t j = 0; j < from.qsa_alloc; ++j) {
            basalt::core::ConversationKv img;
            if (!basalt::core::conversation_kv_save(img, from.qsa_states[from.qsa_ord0 + j], g, upto, true, e))
                return false;
            if (!sync_device("batch admission: device sync failed", e)) return false;
            if (!basalt::core::conversation_kv_restore(img, to.qsa_states[to.qsa_ord0 + j], g, upto, true, e))
                return false;
        }
        if (!sync_device("batch admission: device sync failed", e)) return false;
    }
    // The last card 0 hold: kept alive through `keep` so BADM holds card 0 from here through activation and the BADM
    // line with no gap (harmless today - card 0 has no worker, so the hold locks and records nothing). Taken even
    // when batch_spec is off and there is no copy_store to cover, so `*keep` always holds the target card's lock on
    // a true return.
    last.emplace(*this, 0, "copy_to_slot_draft");
    if (batch_spec) {   // the draft layer's K/V: card 0's drafter, so under card 0's lock, on the legacy path
        if (!mtp.copy_store(mtp.main_store(), b, upto, e)) return false;
        // The copy checksums diagnostic logs no card 0 line: the drafter's slot stores are device buffers, and the
        // only host image is the draft ring's host pool - it mirrors the WORKING store and is refreshed by a
        // GPU-side kernel, so a host-readable image of slot b's store needs new D2H copies. Card 0 is skipped.
    }
    return true;
}

bool QfnRuntime::hold_slot(int b, const ConvCheckpoint* at, std::string& e) {
    slot_held = SlotHeld{};
    slot_held.ck.resize(bslot_ss.size());
    slot_held.kv.resize(bslot_ss.size());
    if (slot_card(b) != 0) {
        // gpu-mode pool: the slot is another card's: the host images are saved from its session on that card
        // (one entry, k = 0: a pool card holds the whole model, no stages)
        const int64_t upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) bs[(size_t) b].ids.size();
        const basalt::core::OnDevice on_c(card_of(b).dev);
        basalt::core::SessionState& from = slot_state(b);
        if (!sync_device("batch slot hold: device sync failed", e)) return false;
        if (at == nullptr) {
            slot_held.ck[0].ids = bs[(size_t) b].ids;
            if (!basalt::core::conversation_checkpoint_save(slot_held.ck[0], from, g, e)) return false;
        }
        for (int64_t l = 0; l < from.qsa_alloc; ++l) {
            slot_held.kv[0].emplace_back();
            if (!basalt::core::conversation_kv_save(slot_held.kv[0].back(), from.qsa_states[from.qsa_ord0 + l], g,
                                                    upto, true, e))
                return false;
            if (!sync_device("batch slot hold: device sync failed", e)) return false;
        }
        slot_held.b = b;
        return true;
    }
    // card 0's worker parks idle card 0 slots in its round prologue (kv_fit -> park_idle -> park_one): only this
    // hold keeps it from parking this one mid-save, and its device syncs, under the hold, wait for no running round.
    const basalt::program::serve::CardHold hold(*this, 0, "hold_slot");
    const int64_t upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) bs[(size_t) b].ids.size();
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        basalt::core::SessionState& from = *bslot_ss[k][(size_t) b];
        const basalt::core::SessionState& to = k == 0 ? *rsp : stages[k - 1]->ss;
        // In pool this never fires: every bslot_ss[0][b] is its own allocation (load/sessions.cpp:472, every b
        // unless the `&ss` alias at :459 takes slot0_is_solo (sessions.cpp:448), false in pool) and runtime_.rsp is
        // &ss (qfn_finish.cpp:113), so no card-0 slot shares a gdn_state with the read session.  The skip is for
        // one-GPU mode, where slot 0 IS `ss` and an in_slot read runs in a view holding the slot's state.
        if (from.gdn_state == to.gdn_state) continue;   // the same state (slot 0, or the request's own slot)
        const basalt::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
        if (!sync_device("batch slot hold: device sync failed", e)) return false;
        if (at == nullptr) {
            slot_held.ck[k].ids = bs[(size_t) b].ids;
            if (!basalt::core::conversation_checkpoint_save(slot_held.ck[k], from, g, e)) return false;
        }
        for (int64_t j = 0; j < from.qsa_alloc; ++j) {
            slot_held.kv[k].emplace_back();
            if (!basalt::core::conversation_kv_save(slot_held.kv[k].back(), from.qsa_states[from.qsa_ord0 + j], g,
                                                    upto, true, e))
                return false;
            if (!sync_device("batch slot hold: device sync failed", e)) return false;
        }
    }
    slot_held.b = b;
    return true;
}

// slot b's sessions -> the main ones (the reverse of copy_to_slot): a request that continues the
// conversation an idle slot holds reads on from there.  Every stage, the same calls.
// `at`: one of the slot's checkpoints - only the K/V up to it is copied and its state restored instead
bool QfnRuntime::copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) {
    if (at != nullptr && at->stage_parts.size() != stages.size()) { e = "a checkpoint without its stage parts"; return false; }
    bool held = slot_held.b == b;
    const ReadCard& rc = read_cards[(size_t) book_card];   // the request's card: the read session it copies into
    const SlotCopy plan = slot_copy_plan(rc.card, slot_card(b), false);
    if (plan == SlotCopy::refuse) {
        // a refusal returns false; the caller reads the whole prompt instead (request_restore.cpp)
        e = "batch slot restore: slot " + std::to_string(b) + " on card " + std::to_string(slot_card(b)) +
            " cannot be copied into a prompt read on card " + std::to_string(rc.card);
        return false;
    }
    if (plan == SlotCopy::staged) {
        // gpu-mode pool: host-staged across cards.  Three pairs reach here: a card 0 read with another card's
        // slot, a read and a slot on ONE card other than 0, and a card 0 slot taken into a read on another card.
        // Save from the slot's session (a held slot's K/V is already a host image), restore into the request's
        // session on the reading card; the checkpoints are host images and restore as is.
        // The card-to-card path stays host-staged in this step: one card -> host images -> the other; peer access
        // is enabled on both ordered pairs, and cudaMemcpyPeerAsync is a later, measured change.
        // Phases in this order, never nested: (1) the slot's card - for a card 0 slot (1') its capture under card
        // 0's hold, else (1a) under its lock, short, then (1b) its session's saves unlocked while the slot is not
        // active -, (2) rsp unlocked on this thread's copy stream, (3) the reading card's drafter under its lock -
        // the slot's card is free to round between them.
        SlotCard& c = card_of(b);
        const int j = b - c.first;
        basalt::core::ConversationCheckpoint ck;
        std::vector<basalt::core::ConversationKv> imgs;
        basalt::core::ConversationKv img_draft;
        int64_t upto = 0;
        bool src_active = false;
        const Clock::time_point t_save0 = Clock::now();
        const bool src0 = c.card == 0;   // a card 0 slot into a read on another card: its K/V is elastic and its
                                         // worker parks idle card 0 slots, so its saves run under card 0's hold
        if (src0) {
            // (1') one hold of card 0 over the whole capture: `bs[b]` cannot move while `upto` reads its ids, the
            // session is saved by hold_slot's own card 0 path (it takes card 0's hold again: the same thread may),
            // and the drafter's slot store is saved as phase (1a) saves a card 1 slot's
            const basalt::core::OnDevice on_c(c.dev);
            const basalt::program::serve::CardHold hold(*this, c.card, "copy_from_slot_src0");
            upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) bs[(size_t) b].ids.size();
            // the waits before any save: wait_commit queues the last commit's lazy GDN layers, which hold_slot's
            // save must see
            if (!c.ver->wait_commit(e)) return false;
            if (batch_spec && !c.mtp->idle(e)) return false;
            const cudaError_t le = cudaStreamSynchronize(cudaStreamLegacy);
            if (le != cudaSuccess) {
                e = std::string("batch slot restore: the legacy stream failed: ") + cudaGetErrorString(le);
                return false;
            }
            if (!held) {
                if (!hold_slot(b, at, e)) return false;
                held = true;
            }
            if (batch_spec && !c.mtp->save_store(j, upto, img_draft, e)) return false;   // the draft layer's K/V
            if (slot_held.kv.empty() || (int64_t) slot_held.kv[0].size() != (*rc.rsp)->qsa_alloc) {
                e = "batch slot restore: slot " + std::to_string(b) + "'s held image has " +
                    std::to_string(slot_held.kv.empty() ? 0 : slot_held.kv[0].size()) + " K/V layers, the read " +
                    "session " + std::to_string((*rc.rsp)->qsa_alloc);
                return false;
            }
        }
        if (!src0) {
            // (1a) the slot's card under its lock, kept short: `bs[b]` cannot move while `upto` reads its ids, the
            // drafter - shared by every card 1 slot - is saved here, and the producer waits replace the device
            // sync that used to stop card 1's round streams too: the verifier's last window and commit (a batch
            // commit lands on its streams before its worker frees the lock), the drafter's own stream, and the
            // legacy stream - all of card 1's round streams are non-blocking, so these wait for no round.
            const basalt::program::serve::CardHold hold(*this, slot_card(b));
            upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) bs[(size_t) b].ids.size();
            src_active = bs[(size_t) b].active;   // only this thread admits, and it is here: false stays false
            const basalt::core::OnDevice on_c(c.dev);
            if (!c.ver->wait_commit(e)) return false;          // the slot's last window and its commit
            if (batch_spec && !c.mtp->idle(e)) return false;   // the drafter's stream: save_store reads what it wrote
            const cudaError_t le = cudaStreamSynchronize(cudaStreamLegacy);
            if (le != cudaSuccess) {
                e = std::string("batch slot restore: the legacy stream failed: ") + cudaGetErrorString(le);
                return false;
            }
            if (batch_spec && !c.mtp->save_store(j, upto, img_draft, e)) return false;   // the draft layer's K/V
            basalt::core::SessionState& from = slot_state(b);
            if (!held && src_active) {
                // (1b) under the hold after all: a checkpoint source in a slot that is still decoding - the save
                // reads the partial last page and the indexer's moving spare row (conversation_snapshot.cpp:180),
                // cells >= upto its worker writes. Exactly the old saves, the worker kept off.
                if (at == nullptr) {
                    ck.ids = bs[(size_t) b].ids;
                    if (!basalt::core::conversation_checkpoint_save(ck, from, g, e)) return false;
                }
                imgs.resize((size_t) from.qsa_alloc);
                for (int64_t l = 0; l < from.qsa_alloc; ++l) {
                    if (!basalt::core::conversation_kv_save(imgs[(size_t) l], from.qsa_states[from.qsa_ord0 + l], g,
                                                            upto, true, e))
                        return false;
                    if (!sync_device("batch slot restore: device sync failed", e)) return false;
                }
            }
        }   // the hold and the device close here: card 1's worker may round again while (1b) and (2) move the bytes
        const double save_locked_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_save0).count();
        double save_unlocked_ms = 0.0;
        if (!held && !src_active) {
            // (1b) unlocked: an inactive slot is none of its worker's (it rounds active slots only, and only this
            // thread admits), and nothing maps or unmaps slot_state(b) under these saves: the card's prologue
            // grows the ACTIVE slots' K/V (EK3), and an admission of this slot runs on this same thread. The
            // copies issue on this thread's own stream; the one sync_stream in place of the per-layer device syncs
            // waits for no card's round, and lands the host images whole before (2) reads them.
            const Clock::time_point t_unl0 = Clock::now();
            const basalt::core::OnDevice on_c(c.dev);
            const cudaStream_t cs = basalt::core::thread_copy_stream();
            const basalt::core::ConversationCopyStream cscope(cs);
            basalt::core::SessionState& from = slot_state(b);
            if (at == nullptr) {
                ck.ids = bs[(size_t) b].ids;
                if (!basalt::core::conversation_checkpoint_save(ck, from, g, e)) return false;
            }
            imgs.resize((size_t) from.qsa_alloc);
            for (int64_t l = 0; l < from.qsa_alloc; ++l)
                if (!basalt::core::conversation_kv_save(imgs[(size_t) l], from.qsa_states[from.qsa_ord0 + l], g,
                                                        upto, true, e))
                    return false;
            if (!sync_stream("batch slot restore: copy stream failed", cs, e)) return false;
            save_unlocked_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_unl0).count();
        }   // the copy-stream scope and the device close before (2) switches to the reading card
        const double save_ms = save_locked_ms + save_unlocked_ms;
        const Clock::time_point t_rest0 = Clock::now();
        double rest_ms = 0.0;
        {
            // (2) rsp, unlocked: the command thread's own session, and the host images of (1) (and of a held slot)
            // are read here and nobody else's.  A round of the slot's card in the gap above can only grow an active
            // slot past `upto` - the K/V before it and these images never change.  The copies issue on this
            // thread's own stream and sync only it: a device sync here would wait for the reading card's round
            // streams too, with or without a lock.
            const basalt::core::OnDevice on0(rc.dev);
            if (!rsp_settled(rc, e)) return false;   // the one wait for everything that wrote rsp before the restores
            const cudaStream_t cs = basalt::core::thread_copy_stream();
            const basalt::core::ConversationCopyStream cscope(cs);
            if (at != nullptr) {
                if (!basalt::core::conversation_checkpoint_restore(*at, **rc.rsp, g, e)) return false;
            } else if (held) {
                if (!basalt::core::conversation_checkpoint_restore(slot_held.ck[0], **rc.rsp, g, e)) return false;
            } else if (!basalt::core::conversation_checkpoint_restore(ck, **rc.rsp, g, e)) return false;
            for (int64_t l = 0; l < (*rc.rsp)->qsa_alloc; ++l) {
                // the slot's cells into the request's session (a held slot's from its RAM copy)
                if (!basalt::core::conversation_kv_restore(held ? slot_held.kv[0][(size_t) l] : imgs[(size_t) l],
                                                           (*rc.rsp)->qsa_states[(*rc.rsp)->qsa_ord0 + l], g, upto,
                                                           true, e))
                    return false;
            }
            // the stream's own sync in place of the device sync: it waits for no card's round, and lands every
            // restore into rsp - and every image read on it - before the drafter phase and before they go out of
            // scope
            if (!sync_stream("batch slot restore: copy stream failed", cs, e)) return false;
        }   // the copy-stream scope is closed before the drafter phase and before any lock
        rest_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_rest0).count();
        if (held) slot_held = SlotHeld{};
        const Clock::time_point t_draft0 = Clock::now();
        if (batch_spec) {   // (3) the reading card's drafter: the main store takes the slot's draft K/V back, the
                            // way a conversation restore writes it - `rc.mtp` is its drafter, so under its lock,
                            // with no scope open: the legacy copy path is right while the hold keeps its round off
            const basalt::core::OnDevice on0(rc.dev);
            const basalt::program::serve::CardHold hold(*this, rc.card, "copy_from_slot_draft");
            if (!rc.mtp->use_main(e)) return false;
            if (!basalt::core::conversation_kv_restore(img_draft, rc.mtp->kv_state(), g, upto, false, e)) return false;
            rc.mtp->wrote(0, upto);
            if (!sync_device("batch slot restore: device sync failed", e)) return false;
        }
        const double draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_draft0).count();
        basalt::log::info("basalt batch", "slot %d's %lld tokens copied back from CUDA%d in %.1f ms (%.1f A1 locked "
                          "+ %.1f A2 unlocked save on its card, %.1f restore on CUDA%d, %.1f drafter)%s", b,
                          (long long) upto, c.dev, save_ms + rest_ms + draft_ms, save_locked_ms, save_unlocked_ms,
                          rest_ms, rc.dev, draft_ms, held ? ", from its RAM copy" : "");
        return true;
    }
    // card 0's own source: the whole branch under card 0's lock - the slot's sessions, its ids and the drafter's
    // slot store are all card 0's - exactly the coverage the caller's src_hold gave this path before; a later
    // step splits it
    const basalt::program::serve::CardHold hold(*this, 0);
    const int64_t upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) bs[(size_t) b].ids.size();
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        basalt::core::SessionState& from = *bslot_ss[k][(size_t) b];
        basalt::core::SessionState& to = k == 0 ? *rsp : stages[k - 1]->ss;
        if (from.gdn_state == to.gdn_state) continue;   // the same state (slot 0, or the request's own slot)
        const basalt::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
        if (!sync_device("batch slot restore: device sync failed", e)) return false;
        if (at != nullptr) {
            if (!basalt::core::conversation_checkpoint_restore(k == 0 ? *at : at->stage_parts[k - 1], to, g, e))
                return false;
        } else if (held) {
            if (!basalt::core::conversation_checkpoint_restore(slot_held.ck[k], to, g, e)) return false;
        } else {
            basalt::core::ConversationCheckpoint ck;
            ck.ids = bs[(size_t) b].ids;
            if (!basalt::core::conversation_checkpoint_save(ck, from, g, e) ||
                !basalt::core::conversation_checkpoint_restore(ck, to, g, e))
                return false;
        }
        for (int64_t j = 0; j < from.qsa_alloc; ++j) {
            // the slot's cells straight into the request's session (a held slot's from its RAM copy)
            if (held ? !basalt::core::conversation_kv_restore(slot_held.kv[k][(size_t) j],
                                                              to.qsa_states[to.qsa_ord0 + j], g, upto, true, e)
                     : !basalt::core::conversation_kv_copy(from.qsa_states[from.qsa_ord0 + j],
                                                           to.qsa_states[to.qsa_ord0 + j], g, upto, true, e))
                return false;
        }
        if (!sync_device("batch slot restore: device sync failed", e)) return false;
    }
    if (held) slot_held = SlotHeld{};
    if (batch_spec && !mtp.copy_store(b, mtp.main_store(), upto, e)) return false;
    return true;
}

// the solo conversation's draft K/V from slot 0's store back into the main sequence once a request in another slot
// has drafted there; `keep` false: the solo session gave its cells to that request, nothing comes back
void QfnRuntime::solo_draft_back(bool keep) {
    if (!solo_draft_in0) return;
    solo_draft_in0 = false;
    std::string e;
    const basalt::program::serve::CardHold hold(*this, 0);   // card 0's drafter (mtp): slot 0's store back into the main one
    if (keep && live_ok && !live.empty() && !mtp.copy_store(0, mtp.main_store(), (int64_t) live.size(), e))
        basalt::log::warn("basalt serve", "the solo conversation's draft K/V: %s", e.c_str());
}

}  // namespace basalt::models::qwen4exp::serve
