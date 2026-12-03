// src/models/qwen4exp/serve/qfn_restore.cpp - what restoring a conversation does to Flash-Next's sessions.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/core/copy_stream.hpp"
#include "kv_pregrow.hpp"
#include "qfn_request.hpp"
#include "../../../program/serve/admission.hpp"

namespace basalt::models::qwen4exp::serve {

bool QfnRequest::cvec_wanted() const { return basalt::kernels::cvec().loaded() ? req_cvec != 0 : true; }
void QfnRequest::set_cvec() { if (basalt::kernels::cvec().loaded()) basalt::kernels::cvec_set_enabled(want_cvec); }
void QfnRequest::select_view() {
    // rviews holds card 0's solo views: a pool card's slot has none (the view is only used on the solo path)
    const int v = slot_b >= 0 && runtime_.slot_card(slot_b) == 0 ? slot_b : 0;
    rview = &(runtime_.rviews[(size_t) v]);
}
bool QfnRequest::slot_draft_in(int slot) {
    if (runtime_.batch_spec) {
        const basalt::program::serve::CardHold hold(runtime_, 0);   // card 0's drafter (runtime_.mtp): the slot's store into the main one
        if (!runtime_.mtp.copy_store(slot, runtime_.mtp.main_store(), (int64_t) runtime_.live.size(), runtime_.err)) {
            runtime_.err.clear();
            return false;
        }
    }
    return true;
}
void QfnRequest::drop_stale_reuse() { runtime_.conversations->drop_reuse_unless(*rc_->rsp); }
bool QfnRequest::release_room() {
    if (rc_->card != 0) {   // gpu-mode pool (EK3): the replica's read session gives the read's cells back to its
                            // own card's free VRAM (kv.cpp's kv_release_card1: its arenas only, its cache never
                            // lent anything); under its card's lock, as card 0's hold below, so no window of that
                            // card runs on the session while its arenas unmap
        const basalt::program::serve::CardHold hold(runtime_, rc_->card, "release_room_card1");
        if (!runtime_.kv_release(**rc_->rsp, n + runtime_.kKvGrowCells, runtime_.err)) return false;
        // (EK5) the loaded book IS this read card's (`pick_read_card`'s load_read_book): when `live` is
        // longer than the cells the release left backed - only ever a stale entry, a live-sourced `live` is a
        // prefix of this prompt and so <= resume <= n - its cells went back to the card and no later request may
        // read it live-sourced.  Card 0 needs no such guard: its kept figure n + kKvGrowCells >= resume >= the
        // live/checks the same restore kept (request_restore.cpp:158, :404).  Mid-request `live_ok` is already
        // false (request_restore.cpp:407); `complete` swaps in this request's conversation at finish, a cancel
        // leaves the entry dead - clearing the vectors here only drops the ids no reader may use in between.
        if (const int64_t backed = basalt::core::session_kv_cells(**rc_->rsp);
            backed >= 0 && (int64_t) runtime_.live.size() > backed) {   // backed < 0: no arenas (kv_floor off), all backed
            runtime_.live_ok = false;
            runtime_.live.clear();
            runtime_.live_imgs.clear();
        }
        return true;
    }
    const basalt::program::serve::CardHold hold(runtime_, 0);   // card 0's elastic K/V: the cells go back to its expert cache
    return runtime_.kv_release(*runtime_.rsp, n + runtime_.kKvGrowCells, runtime_.err);
}
bool QfnRequest::checkpoint_mount(const ConvCheckpoint& c) {
    {
        // rsp is the command thread's own session, so no lock of the reading card: the one wait for everything
        // that wrote it, then the restore on this thread's own copy stream on that card, which stops no round (a
        // device sync would).
        const basalt::core::OnDevice on0(rc_->dev);
        if (!runtime_.rsp_settled(*rc_, runtime_.err)) return false;
        const cudaStream_t cs = basalt::core::thread_copy_stream();
        const basalt::core::ConversationCopyStream cscope(cs);
        if (!checkpoint_restore(c, **rc_->rsp, runtime_.g) || c.stage_parts.size() != runtime_.stages.size())
            return false;
        if (cs != nullptr) {   // the restored state has landed
            if (const cudaError_t ce = cudaStreamSynchronize(cs); ce != cudaSuccess) {
                runtime_.err = std::string("conversation checkpoint restore: the copy stream failed: ") +
                               cudaGetErrorString(ce);
                return false;
            }
        }
    }   // the scope closes before the stages loop: each later stage switches device, which a scope forbids
    for (size_t i = 0; i < runtime_.stages.size(); ++i) {
        const basalt::core::OnDevice on(runtime_.stages[i]->dev);
        if (!checkpoint_restore(c.stage_parts[i], runtime_.stages[i]->ss, runtime_.g)) return false;
    }
    return true;
}

// the card this request's prompt is read on (read_card.hpp): it runs first in restore_begin because the hooks
// request.cpp runs before it must not touch rc_ - the rule is stated on the rc_ member in qfn_request.hpp
void QfnRequest::pick_read_card() {
    const int slot_cd = runtime_.admit_slot >= 0 ? runtime_.slot_card(runtime_.admit_slot) : -1;
    const bool enabled = runtime_.kCard1ReadsBuilt && basalt::core::exp_flag("card1_reads", 0) == 1;
    const bool card_ready = slot_cd >= 0 && slot_cd < (int) runtime_.read_cards.size();
    // the pool's copy admission: the same predicate restore() computes right after restore_begin returns
    // (request_restore.cpp:76-85; first_in_batch is not set yet here), from the same inputs.  The card picked from
    // this predicate and the first_in_batch restore() computes must agree.
    const int sb = runtime_.solo_slot >= 0 ? runtime_.solo_slot : runtime_.admit_slot;
    const bool slot_session = runtime_.slot0_solo() && sb > 0;
    const bool copy_admission = basalt::program::serve::admits_first_in_batch(runtime_.admit_slot, slot_session,
                                        runtime_.replica_pool(), runtime_.layer_split(), runtime_.admit_max_new);
    bool active_slot = false;   // bs[].active is atomic and only this thread sets it TRUE (card 0's and card 1's
                                // workers clear it, batch_round.cpp:315, batch.cpp:95): no hold needed to read it (a
                                // hold would wait for a card-1 round only to choose card 0)
    if (enabled && card_ready && slot_cd >= 1) active_slot = runtime_.card_slot_active(slot_cd);
    const bool beside_enabled = enabled && basalt::core::exp_flag("card1_beside", 0) == 1;
    bool beside_fits = false;
    if (beside_enabled && card_ready && slot_cd >= 1 && copy_admission && !geni && !runtime_.batch_on_here() &&
        !runtime_.split_ready && active_slot) {   // card_ready already implies slot_cd is a read_cards index
        ReadCard& cand = runtime_.read_cards[(size_t) slot_cd];
        if (cand.parts != nullptr && !cand.parts->empty() && (*cand.parts)[0].first >= 0) {
            // no CardHold: card 1's worker writes nothing the fit reads.  The entry, its `dev` and its parts vector
            // exist only from init_read_card (pool_cards.cpp init_read_card); the part's `first` is set ONCE there
            // (pool_cards.cpp init_read_card): init_prompt and relend touch only card 0's `pf_parts`,
            // never this part.  Its
            // `own_bytes` is written only on this thread (prompt.cpp:325, :117, qfn_commands.cpp:338); g and
            // o.vram_reserve_mib are load-time.  bytes_needed reads qsa_primary()/max_cells (layout.cpp:387) and,
            // through take_stage, kv_mode/n_pages/kv_q4/kv_int8 (layout.cpp:55-65); qsa_primary() is qsa_ord0
            // (session.cpp:88/278).  Session layout at load alone writes them (session.cpp:110/285 ->
            // layer.cpp:485-499/584-585, :730-738/760-761).  Card 0's worker can rewrite `o.prefill_chunk` in
            // relend (memory.cpp:35), but a card >= 1 read follows the cap fixed at
            // pool_cards.cpp init_read_card.  The `cand.card == 0` branch of `card0_cap` is only for the
            // helper's shape: this
            // block runs only for a card >= 1 candidate, and a hold would wait a card-1 round for none of it.
            // the beside figures are priced at the ring depth a beside read lays out with (kRingDecoding), passed as
            // an argument now: there is no depth window to open, and no log line waiting for one to close
            uint64_t need_mib = 0, free_mib = 0, reserve_mib = 0;
            int64_t fit_tokens = 0, biggest = 0;
            const int64_t card0_cap = cand.card == 0 ? runtime_.read_cap() : 0;
            const int64_t cap = read_cap_for(cand.card, card0_cap, cand.read_cap);
            // the chunk worth pricing: read_card.hpp's beside_fit_tokens - `lend`'s figure kBesideChunkFloor,
            // capped by the read cap and by the FULL prompt length rounded up to the 256 grid, never below 256
            // (n is set by parse before restore runs, request.cpp:25,27 / request_parse.cpp:148; how much of
            // it is reused is decided later, so it cannot be subtracted here)
            fit_tokens = beside_fit_tokens(n, runtime_.kBesideChunkFloor, cap);
            beside_fits = own_chunk_fits((*cand.parts)[0], fit_tokens, cand.dev, runtime_.kRingDecoding,
                                         &need_mib, &free_mib, &reserve_mib);
            // the largest chunk of the read's own that fits, as `lend` sizes one (prompt.cpp:255-257) but
            // floored at 0, not at its max(256, ...): 0 in the log means even the smallest chunk finds no
            // room
            biggest = engine_local::biggest_chunk(cap, [&](int64_t t) {
                return own_chunk_fits((*cand.parts)[0], t, cand.dev, runtime_.kRingDecoding);
            });
            basalt::log::info("basalt serve", "card %d beside read: a %lld-token chunk needs %llu MiB, free %llu MiB, "
                                              "reserve+headroom %llu MiB, largest chunk that fits %lld -> %s",
                              cand.card,
                              (long long) fit_tokens, (unsigned long long) need_mib, (unsigned long long) free_mib,
                              (unsigned long long) reserve_mib, (long long) biggest,
                              beside_fits ? ("reads on CUDA" + std::to_string(cand.dev)).c_str()
                                          : "does not fit: reads on CUDA0");
        }
    }
    const int chosen = read_card_for(slot_cd, enabled, card_ready, active_slot, copy_admission, geni,
                                     runtime_.batch_on_here(), runtime_.split_ready, beside_enabled, beside_fits);
    rc_ = &runtime_.read_cards[(size_t) chosen];
    if (chosen != 0) {
        // Sole-writer invariant (g1 N3): the book reads below - the loaded book (live/live_ok/live_imgs/checks/
        // cvec_cached), the shelved read_books entries, and conversations->best() (no internal lock over entries_,
        // conversation_cache.hpp:382) - are safe UNHELD only because the command thread is their sole writer: the
        // book moves only through load_read_book (qfn_commands.cpp:316) and is written only on the command path
        // (for example checkpoint_at, conversation.cpp:262; the cache's put at :234, put_slot's call at :554), and
        // the pick runs on that thread.  A round worker writes no field read here.
        // A conversation read on card 0 lives in CARD 0's book: if only that book holds this prompt's start, the read
        // must run there (rule approved in A7b review S2).  The lengths below use the SAME rules restore()'s search
        // applies right after (request_restore.cpp), but over the UN-respelled ids: respell_prompt() runs only after
        // the pick (request_restore.cpp:150) and may splice byte-equivalent ids - an idle slot's OR the picked card's
        // live conversation (runtime_.live, :39) - into the prompt, and the search then re-runs on the respelled ids
        // from :151 to :202 (book :151-157, slots :168-186, cache :195, disk :201-202).  A stay decided on card 0's
        // book can therefore end in a slot- or live-sourced read beside card 0's decode: that costs placement only,
        // never correctness - the search, not the pick, decides the source.  Nothing is computed for a card 0 pick.
        const auto shelf_best = [&](const auto& bk) {   // one shelved card's book, as request_restore.cpp:151-156 does
            int64_t best = 0;
            if (runtime_.o.prompt_cache > 0 && want_cvec == bk.cvec) {   // :151 (the loaded book's cvec_cached)
                if (bk.live_ok && starts_with(bk.live, bk.live_imgs)) best = (int64_t) bk.live.size();   // :152
                // (EK7 F1) a shelved checkpoint longer than this card's read session holds (its admission copy's
                // EK4/EK5 floor release gave those cells back) is not a source the restore could mount: the load
                // trims it (above the members' load) - counting it here would pull the read to a source that is
                // gone.  `live` needs no gate: a release that leaves `live` longer than the backed cells sets
                // live_ok false (slots.cpp's copy_to_slot).
                const int64_t held = basalt::core::session_kv_cells(**rc_->rsp);     // rc_ is card `chosen`'s entry here
                const int64_t backed = held < 0 ? INT64_MAX : held;   // held < 0: no arenas (kv_floor off), all backed
                for (const ConvCheckpoint& c : bk.checks)   // :153-156
                    if ((int64_t) c.ids.size() > best && (int64_t) c.ids.size() <= backed && starts_with(c.ids, c.imgs))
                        best = (int64_t) c.ids.size();
            }
            return best;
        };
        int64_t card0_book = 0;   // the loaded book, card 0's while no other is loaded (qfn_request.hpp:18)
        if (runtime_.o.prompt_cache > 0 && want_cvec == runtime_.cvec_cached) {   // request_restore.cpp:151
            if (runtime_.live_ok && starts_with(runtime_.live, runtime_.live_imgs))
                card0_book = (int64_t) runtime_.live.size();   // :152
            for (const ConvCheckpoint& c : runtime_.checks)   // :153-156
                if ((int64_t) c.ids.size() > card0_book && starts_with(c.ids, c.imgs))
                    card0_book = (int64_t) c.ids.size();
        }
        // card 1's book on the shelf, read WITHOUT loading it (D1): while book_card is 0 its entry holds it
        // (read_books, qfn_state.hpp:608; load_book, read_card.hpp:151-157, leaves the loaded card's slot empty)
        const int64_t card1_book = shelf_best(runtime_.read_books[(size_t) chosen]);
        // the RAM tier: reachable from either card, so it never keeps the read on card 0; it only competes.  best()
        // is const and scans without side effects (conversation_cache.hpp:382-396), so a second call is safe (D3)
        const int64_t cache_best = runtime_.conversations->best(ids32, runtime_.req_imgs, want_cvec).tokens;   // :195
        // the disk tier competes too, counted exactly as request_restore.cpp:201-202 counts it: its best() is const
        // and scans under its own lock without changing anything (conversation_store.cpp:635-640), and restore
        // calls it unheld there
        const int64_t disk_best = runtime_.disk.enabled()
            ? runtime_.disk.best(ids32.data(), ids32.size(), runtime_.req_imgs, want_cvec).tokens
            : 0;   // :201-202
        // the stay margin (read_card.hpp:77-104, kCard0BookMargin and stays_on_card0): card 0's book must lead
        // every other source by MORE than this (read once like prompt_read.cpp:39's card1_read_chunk)
        static const int64_t margin = (int64_t) basalt::core::exp_flag("card0_book_margin", kCard0BookMargin);
        // A7f (percard-g1 review S1): the margin is the price of reading BESIDE card 0's decode (read_card.hpp's
        // stay_margin): while no card 0 slot is active there is no decode to avoid and the price is 0 - card 0's
        // whole book lead is then worth taking back.  With card 0 idle a lead of even one token over every other
        // source now keeps the read on card 0 while this request's slot is on card 1 - card 0 is then borrowed for
        // the read alone, against placement rule 8 (a request's read and its decode share a card): accepted because
        // card 0 is idle in that case and placement rarely produces it (a continuing conversation's home card is
        // free, so placement keeps the request there).  Computed ONCE here, so the scan gate below and the stay
        // decision use the same value.  No hold for this read: the same rule as `active_slot` above - only this
        // thread ever sets a slot's `active` true, the round threads only clear it (batch_round.cpp:315,
        // batch.cpp:95) - so a false seen here stays false until this pick returns.
        const int64_t margin_now = stay_margin(runtime_.card_slot_active(0), margin);
        // S1 (review A7e r2): the slot scan below runs ONLY while a stay is still possible with slots_best == 0.
        // stays_on_card0 is monotone NON-increasing in slots_best: std::max({card1_book, slots_best, ...}) grows
        // with slots_best, so the lead card0_book - max(...) can only SHRINK as the scan raises slots_best, and a
        // stay that is already false with slots 0 can never turn true. Skipping the scan then decides the same bit
        // without taking other_card_holds at all - that wait is exactly what the rule exists to avoid (Part 0(c)),
        // and a new conversation (card0_book 0) while card 0 decodes used to pay it for a guaranteed false.
        int64_t slots_best = 0;   // EVERY slot's start this read could copy, counted as request_restore.cpp:168-186
        // counts it: the same conditions, the same hold.  Not only the chosen card's: a card-1 read can take a
        // card-0 slot's start by a staged copy - slot_copy_plan(read 1, slot 0, slot -> read) is staged
        // (read_card.hpp:131-144, refusing return :143) and copy_from_slot serves it (slots.cpp:481-490, the plan at
        // :485) - and a DECODING slot's checkpoints count too: the K/V before a checkpoint never changes
        // (request_restore.cpp:166-167), restore captures a decoding slot under its card's hold (:303, ck_local
        // at :312) and copies up to the checkpoint (hold_slot saves the K/V `upto` its ids, slots.cpp:455 and
        // :466-472; an idle slot saves its full end state, :462-465).  restore's `b == own_slot` skip (:172) is
        // vacuous here exactly as before: own_slot is -1 (a card other than 0 is picked only for the copy
        // admission, admission.hpp:22, which means not in_slot and pool mode, where slot0_solo() is false,
        // src/models/qwen4exp/load/sessions.cpp:448), so this skips no slot either.
        if (slot_scan_needed(card0_book, card1_book, cache_best, disk_best, margin_now)   // the S1 gate above
            && runtime_.o.prompt_cache > 0 && runtime_.slots_share_cells()) {   // :168
            auto holds = basalt::program::serve::other_card_holds(runtime_);   // :169: every worker card's
            // CardHold, in ascending card order, released when this scope ends (state.hpp:769-774).  A slot can
            // be mid-ending while this scans: the worker emits BDONE, then clears `active` and writes the plain
            // `cached` under its card lock (batch_round.cpp:312-317; batch.cpp:92-96 the same order at the KV
            // floor), and commands.cpp:297 holds the same slot's card for the same reason.  What each hold
            // waits for: that card's worker keeps its lock from the acquire (pool_cards.cpp card_loop) through the
            // elastic-KV prologue, run under the same lock (pool_cards.cpp card_loop), and the round until the
            // scoped block ends (pool_cards.cpp card_loop), standing aside between rounds only while a CardHold waits
            // (pool_cards.cpp card_loop); and the outermost CardHold gives way once to a worker that just
            // released, bounded by card_fair_ms (state.hpp:705-706, :713-738; skipped for the later cards of one
            // other_card_holds, state.hpp:710-713).  The cost vs restore's own :169 wait: .answersA7e.md
            // Part 0(c).  Leaving a mid-ending slot out could only keep a read on card 0 more often, never lose
            // correctness: restore re-runs the full search under its own holds, so a missed one costs a reuse.
            for (int b = 0; b < (int) runtime_.bs.size(); ++b) {
                const auto& sl = runtime_.bs[(size_t) b];
                if ((!sl.active && !sl.cached) || sl.cvec != want_cvec) continue;   // :172 (own_slot is -1, above)
                if (!sl.active && sl.cached && (int64_t) sl.ids.size() > slots_best && starts_with(sl.ids, sl.imgs))
                    slots_best = (int64_t) sl.ids.size();   // :173-177 (its `!in_slot` holds here: the copy
                                                           // admission implies it, admission.hpp:22)
                for (const ConvCheckpoint& c : sl.checks)   // :179-183, decoding slots included
                    if ((int64_t) c.ids.size() > slots_best && starts_with(c.ids, c.imgs))
                        slots_best = (int64_t) c.ids.size();
            }
        }
        if (stays_on_card0(card0_book, card1_book, slots_best, cache_best, disk_best, margin_now)) {
            rc_ = &runtime_.read_cards[0];
            basalt::log::info("basalt serve", "read on CUDA0, not CUDA%d: card 0's read session holds %lld tokens of "
                              "this prompt (card %d's %lld, slots %lld, cache %lld, disk %lld; margin %lld)", chosen,
                              (long long) card0_book, chosen, (long long) card1_book, (long long) slots_best,
                              (long long) cache_best, (long long) disk_best, (long long) margin_now);
        }
    }
    runtime_.load_read_book(rc_->card);   // its card's conversation bookkeeping is the loaded one from here
    // (EK7 F1) a checkpoint of a READ CARD's book is usable only while its read session still holds the checkpoint's
    // cells: the admission copy's floor release (slots.cpp's EK4/EK5) gave [kv_floor, live) back to the card and
    // `checkpoint_mount` restores the running state only (conversation.cpp:29-37: the cells below it are the
    // caller's to guarantee), while request_restore.cpp:158-163 sets `resume` from `runtime_.checks` with no
    // live_ok gate and make_room's grow remaps the released cells zeroed (kv_arena) - mounting through such a
    // checkpoint would attend over zeros.  Trim them when the book loads; `live` needs no trim (its release
    // invalidates it: slots.cpp's live_ok, the card-1 release_room clears it).  Card 0 needs none of this: its
    // release_room keeps n + kKvGrowCells cells and the restore pruned the kept checkpoints to <= resume <= n
    // right before it (request_restore.cpp:404-406).  NOT trimmed at the release site itself: the request's
    // select_slot_checkpoints (request_finish.cpp:181) runs after copy_to_slot and moves the chain into the slot,
    // whose restored cells DO back it.
    if (rc_->card != 0)
        if (const int64_t backed = basalt::core::session_kv_cells(**rc_->rsp);
            backed >= 0) {   // backed < 0: no arenas (kv_floor off), all backed, nothing to trim
            runtime_.checks.erase(std::remove_if(runtime_.checks.begin(), runtime_.checks.end(),
                                                 [&](const ConvCheckpoint& c) {
                                                     return (int64_t) c.ids.size() > backed;
                                                 }),
                                  runtime_.checks.end());
        }
}

bool QfnRequest::restore_begin() {
    pick_read_card();
    // gpu-mode pool: under the reading card's lock: ver's commit being waited for may be one of the reading
    // card's worker rounds queued, so the wait may wait for that round to end (the round holds the lock; the
    // wait is on its commit event)
    const basalt::program::serve::CardHold hold(runtime_, rc_->card, "restore_begin");
    // counts this request's prompt rows for the usage seed
    if (!rc_->drive->d.usage.empty()) rc_->sp->route_hist_reset();
    // the last request's final commit may still be running on the verifier's stream (set_commit_async):
    // everything below reads, restores or zeroes the session from other streams and the host (the end of the
    // last request waited already; this covers a request that ended on an error path)
    if (!rc_->ver->wait_commit(runtime_.err)) {
        return false;
    }
    return true;
}

void QfnRequest::slot_draft_out() {
        // this request drafts on the main sequence: the solo conversation's draft K/V waits in slot 0's store (the
        // solo session's) until the request ends, unless that store holds slot 0's own cached conversation
        if (runtime_.batch_spec && !runtime_.solo_draft_in0 && runtime_.live_ok && !runtime_.live.empty() &&
            !runtime_.bs[0].cached) {
            const basalt::program::serve::CardHold hold(runtime_, 0);   // card 0's drafter (runtime_.mtp): the main store into slot 0's store
            if (runtime_.mtp.copy_store(runtime_.mtp.main_store(), 0, (int64_t) runtime_.live.size(), runtime_.err))
                runtime_.solo_draft_in0 = true;
            runtime_.err.clear();
        }
}

Flow QfnRequest::slot_bind() {
        // card 0, one hold over the whole rebind: ver's bound session, rsp, sp's session and the drafter's PLE
        // pointer move together, and card 0's round reads ver's bound session - a rebind must never overlap a round
        const basalt::program::serve::CardHold hold(runtime_, 0);
        runtime_.make_view((*rview), slot_b);
        runtime_.rsp = &(*rview);
        if (solo_req && !runtime_.ver.bind_session(&(*rview), runtime_.err)) {
            std::printf("ERR %s\n", runtime_.err.c_str());
            return Flow::error;
        }
        runtime_.sp.set_session((*rview));
        if (runtime_.mtp_on) runtime_.mtp.set_ple_session(&(*rview));
    return Flow::proceed;
}

void QfnRequest::validate_incoming() {
    // Reject the entire image before parking/overwriting the outgoing
    // state. Invalid entries can safely fall back to its existing prefix.
    if (incoming && incoming->stage_images.size() != runtime_.stages.size()) {
        basalt::log::info("basalt serve", "conversation cache: discard snapshot (stage count)");
        incoming.reset();
    }
    if (incoming) for (size_t i = 0; i < runtime_.stages.size(); ++i) {
        const basalt::core::OnDevice on(runtime_.stages[i]->dev);
        if (!basalt::core::conversation_snapshot_validate(incoming->stage_images[i], runtime_.stages[i]->ss, runtime_.g,
                nullptr, runtime_.err)) {
            basalt::log::warn("basalt serve", "conversation cache: discard invalid stage snapshot (%s)",
                         runtime_.err.c_str());
            incoming.reset();
            runtime_.err.clear();
            break;
        }
    }
    if (incoming && !basalt::core::conversation_snapshot_validate(*incoming, **rc_->rsp, runtime_.g,
            *rc_->mtp_kv, runtime_.err)) {
        basalt::log::warn("basalt serve", "conversation cache: discard invalid snapshot (%s)", runtime_.err.c_str());
        incoming.reset();
        runtime_.err.clear();
    }
}

// K8b: a prompt read beside card 0's decoding slots lends the cache's tail, and F2 keeps the elastic-KV shrink off
// while a loan is out, so a slot whose K/V runs out mid-read waits for the read instead of growing.  Back each slot
// with the headroom the read is expected to need, before the loan goes out: one cell per 16 prompt tokens read, on top
// of what the slot's next rounds need, sized and capped by kv_pregrow.hpp.  Under make_room's card 0 hold - the lock
// card 0's worker holds over its round prologue, so the two never resize one slot's K/V at once.  A fit the expert
// cache's floor refuses leaves that slot to wait for the read, as it does without the pre-grow (the request's
// admission was the fit above's); a fit that fails for any other reason is the room gone, and make_room answers it
// the way it answers that fit's own failure: false with `runtime_.err`, which it returns as Flow::error after the ERR
// line - this request ends and the engine with it, every slot it runs, and the server restarts it on the next request
// (serve/service.py:393).  Only the soft one lets the request go on: it is a slot's headroom this fit could not back.
bool QfnRequest::pre_grow_slots() {
    pre_grown.clear();   // a request that died before its read's end left its records here
    // what this request reads: its prompt past what the session holds when the read starts.  make_room runs before
    // the restore raises `resume` for the incoming image or a slot's copy, so both are folded in here; a slot copy
    // that fails reads from 0 instead, and then the headroom is an underestimate - the line at the read's end,
    // which tunes the estimate, is all that costs.
    int64_t held = resume;
    if (slot_source >= 0) held = std::max(held, slot_tokens);
    if (incoming) held = std::max(held, in_tokens);
    const int64_t read = std::max<int64_t>(0, n - held);
    // which reads lend: the tests of the read's own layout (lend, prompt.cpp; read_to, qfn_prompt.cpp) that hold at
    // this point - a read short enough for the windows goes through them and never lends, the layer split reads
    // exclusive, and below the length rule the read goes alone.  Not known here: lend's loan floor (it needs the
    // parts and their RAM-backed slots, which lend lays out) and a slot copy's resumed chunk (request_restore sets
    // it after make_room).  Either can only turn a skip here into a part that lends later; that part's slots then
    // wait for the read, as they do without the pre-grow.
    if (windows_ok(held, n - 1)) return true;
    if (!runtime_.reads_beside_decoding() || !runtime_.stages.empty()) return true;
    if (!(reads_as_worker0() || read > runtime_.kReadAlone || resumed_chunk > 0)) return true;
    const int64_t headroom = kv_pregrow_headroom(read, runtime_.kKvGrowCells);
    if (headroom <= 0 || runtime_.bslot_ss.empty()) return true;
    const bool saved_short = runtime_.kv_short;   // the refusals below are the headroom's, not the request's
    for (size_t b = 0; b < runtime_.bs.size() && b < runtime_.bslot_ss[0].size(); ++b) {
        if (!runtime_.bs[b].active || runtime_.slot_card((int) b) != 0) continue;   // card 0's slots wait on this read
        basalt::core::SessionState& s = *runtime_.bslot_ss[0][b];
        const int64_t at = runtime_.bs[b].p;
        const int64_t target = kv_pregrow_target(at, runtime_.kKvWindowCells, headroom,
                                                 runtime_.slot_context((int) b), s.max_cells);
        const int64_t had = basalt::core::session_kv_cells(s);
        if (target <= had) continue;   // its cap is backed already: nothing to add, nothing to say
        std::string pe;
        const auto t0 = Clock::now();
        // a command-thread fit before the read, like the one above, but `no_park`: it parks no idle conversation and
        // asks for no park (kv.cpp's park policy).  The headroom is an estimate of a read that has not started, and a
        // park is the one refusal that costs somebody else their K/V - the conversation parked here may be the next
        // request.  It still shrinks (the loan is not out yet, and its own fit above shrank too); where a park would
        // have been tried it goes on as if the park had given nothing, to the partial fit and the floor refusal below.
        // `may_park` and `slot` are then moot: no_park wins, and `slot` marks only the ask this fit never makes.
        // `min_cells` is kv_fit's partial-success floor (kv.cpp): as many cells as leave the expert cache at its
        // floor, down to this - the slot's own window plus one grow block, so a slot the headroom cannot reach
        // still gets what its next rounds ask.
        const bool ok = runtime_.kv_fit(s, target, pe, true,
                                        at + runtime_.kKvWindowCells + runtime_.kKvGrowCells, true, -1, true);
        const int64_t now = basalt::core::session_kv_cells(s);
        switch (kv_pregrow_verdict(ok, runtime_.kv_short)) {
            case KvFitVerdict::Soft:
                basalt::log::warn("basalt serve", "elastic KV: slot %d got no headroom for the %lld-token read: %s",
                             (int) b, (long long) read, pe.c_str());
                break;
            case KvFitVerdict::Hard:   // the room is gone, not just the headroom's: make_room ends the engine with this
                runtime_.err = pe.empty() ? "elastic KV: the headroom of a prompt read was refused" : pe;
                runtime_.kv_short = saved_short;
                return false;
            case KvFitVerdict::Fit: break;
        }
        if (now > had) {
            const int64_t mib = (int64_t) (basalt::core::session_kv_bytes_for(s, now) -
                                           basalt::core::session_kv_bytes_for(s, had)) >> 20;
            basalt::log::info("basalt serve", "elastic KV: slot %d backed %lld -> %lld cells ahead of a %lld-token read (+%lld MiB, %.1f ms)",
                         (int) b, (long long) had, (long long) now, (long long) read, (long long) mib,
                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            pre_grown.push_back({(int) b, read, runtime_.bs[b].produced, headroom, at,
                                 runtime_.kv_wait_started[(size_t) b]});
        }
    }
    runtime_.kv_short = saved_short;
    return true;
}

Flow QfnRequest::make_room() {
    // card 0's elastic K/V: the fitting, the other sessions' spare cells, the idle slot's cells - all resize its
    // expert cache while it may be lending to a worker's round.  A read on another card keeps this hold for the
    // setup lines below only: the card-1 branch's fit maps that card's own arenas (kv.cpp's kv_fit_card1) and
    // touches nothing card 0's lock guards, so card 0's hold ends before that card's is taken - card 0's worker
    // round must not wait for a card-1 map.  A card 0 read holds it for everything, as before.
    std::optional<basalt::program::serve::CardHold> hold0;
    hold0.emplace(runtime_, 0, "make_room");
    // the elastic KV: every cell this request writes is backed before anything (a restore, a slot's copy, the
    // read) writes it
    // (a restore writes the snapshot's whole live K/V, which can be longer than this prompt)
    kv_need = std::max<int64_t>(n, incoming ? (int64_t) incoming->live.ids.size() : 0);
    runtime_.park_keep = slot_source;   // the conversation this request continues stays where it is
    keep_routed.emplace(runtime_.kv_keep_routed);
    runtime_.kv_keep_routed = runtime_.reads_beside_decoding();
    runtime_.peer_due.clear();
    runtime_.peer_due_off = runtime_.peer_due_lent_n = 0;
    defer_peer.emplace(runtime_.peer_defer);
    runtime_.peer_defer = !in_slot;
    if (rc_->card != 0) {   // gpu-mode pool (EK3): the replica's read session is elastic too: its cells are mapped
                            // from its own card's free VRAM only (kv.cpp's kv_fit_card1), never out of card 0's
                            // cache - card 0's fit, spare-cells and handoff paths below stay card 0's.  Its card's
                            // lock too: that card's worker may run a pool solo window on this session's arenas now
        hold0.reset();   // the setup lines above needed card 0's lock; the fit below needs only the read card's
                         // (its `err` has no worker writer, its `kv_short_c` entry and arenas are all locked by that
                         // card):
                         // end card 0's hold before this card's starts, so its worker round never waits for a
                         // card-1 map
        const basalt::program::serve::CardHold hold1(runtime_, rc_->card, "make_room_card1");
        kv_ok = runtime_.kv_fit(**rc_->rsp, kv_need + runtime_.kKvGrowCells, runtime_.err, true,
                                kv_need + runtime_.kKvWindowCells);
        pre_grown.clear();   // no slot is pre-grown for this read
        if (!kv_ok && runtime_.kv_short_c[(size_t) rc_->card].load()) {   // EK10a: the card's idle conversations go
            // before the refusal, as card 0's idle parking does in its branch below: this card's slots only,
            // every one (the ask is now, no idle-time rule), under this card's
            // hold above.  The read session is `s`: never its own candidate
            const int64_t short_b = runtime_.kv_card1_short_bytes(**rc_->rsp, kv_need + runtime_.kKvWindowCells);
            std::string pe;
            const int64_t given = runtime_.park_idle(&**rc_->rsp, short_b, true, pe, rc_->card);
            if (given > 0) {   // the retry is the one this branch gets: refuse below only if it still refuses
                basalt::log::info("basalt serve", "pool CUDA%d: parked %lld MiB of idle conversations for a read",
                                  rc_->card, (long long) (given >> 20));
                runtime_.err.clear();
                kv_ok = runtime_.kv_fit(**rc_->rsp, kv_need + runtime_.kKvGrowCells, runtime_.err, true,
                                        kv_need + runtime_.kKvWindowCells);
            } else if (!pe.empty())
                basalt::log::warn("basalt serve", "prompt read on CUDA%d: parking idle conversations: %s",
                                  rc_->card, pe.c_str());
        }
        if (!kv_ok && runtime_.kv_short_c[(size_t) rc_->card].load()) {   // EK4 reads that card's own flag, never
                                             // card 0's kv_short nor another card's: the card's
                                             // free VRAM is the limit; refuse this prompt, engine as is
            basalt::log::warn("basalt serve", "prompt of %lld tokens refused: %s", (long long) n, runtime_.err.c_str());
            const std::string why = runtime_.err.empty() ? "the card has no free VRAM for a prompt of this size"
                                                          : runtime_.err;   // keep a message so split_err's text parses
            std::printf("ERR context_no_room_card prompt=%lld card=%d: %s\n", (long long) n, rc_->card, why.c_str());
            return Flow::next;
        }
        if (!kv_ok) {   // the map itself failed: the room is gone, the way the fits below answer that
            std::printf("ERR %s\n", runtime_.err.c_str());
            return Flow::error;
        }
        return Flow::proceed;
    }
    kv_ok = runtime_.kv_fit(*runtime_.rsp, kv_need + runtime_.kKvGrowCells, runtime_.err, true, kv_need + runtime_.kKvWindowCells);
    if (!kv_ok && runtime_.kv_short) {   // the other sessions' spare cells first
        int64_t given = 0;
        std::string ge;
        if (!runtime_.kv_give_back(in_slot ? (int64_t) solo_book.live.size() : (int64_t) runtime_.live.size(), runtime_.rsp,
                          in_slot ? slot_b : -1, nullptr, given, ge)) {
            runtime_.err = ge;
            runtime_.kv_short = false;
        } else if (given > 0) {
            runtime_.err.clear();
            kv_ok = runtime_.kv_fit(*runtime_.rsp, kv_need + runtime_.kKvGrowCells, runtime_.err, true, kv_need + runtime_.kKvWindowCells);
        }
    }
    // the idle slot this request continues: its conversation waits in RAM and its cells come here, so the two
    // copies never hold VRAM at once
    // (gpu-mode pool: only a card 0 slot's cells come here: freeing them pays for this card 0 read, while a replica
    // slot's cells would free only its own card's VRAM (EK3); its session holds them, and its conversation copies
    // back through host memory)
    if (!kv_ok && runtime_.kv_short && slot_source >= 0 && runtime_.slot_card(slot_source) == 0 &&
        !runtime_.bs[(size_t) slot_source].active &&
        (runtime_.bslot_ss[0][(size_t) slot_source].get() != &runtime_.ss || in_slot) &&
        runtime_.bslot_ss[0][(size_t) slot_source]->gdn_state != runtime_.rsp->gdn_state) {
        basalt::core::SessionState& from = *runtime_.bslot_ss[0][(size_t) slot_source];
        const int64_t had = basalt::core::session_kv_cells(from);
        std::string he;
        if (runtime_.hold_slot(slot_source, slot_ck, he) && runtime_.kv_release(from, 0, he)) {
            runtime_.bs[(size_t) slot_source].cached = false;   // its cells are this request's now
            solo_moved = &from == &runtime_.ss;
            if (solo_moved) runtime_.solo_out = nullptr;
            basalt::log::info("basalt batch", "slot %d's conversation waits in RAM while its %lld KV cells back "
                              "this request", slot_source, (long long) (had - basalt::core::session_kv_cells(from)));
            runtime_.err.clear();
            kv_ok = runtime_.kv_fit(*runtime_.rsp, kv_need + runtime_.kKvGrowCells, runtime_.err, true, kv_need + runtime_.kKvWindowCells);
        } else {
            runtime_.slot_held = SlotHeld{};
            runtime_.err = he;
            runtime_.kv_short = false;
        }
    }
    if (!kv_ok && runtime_.kv_short) {
        // declined: the engine stays up, the solo session and its bookkeeping as they were
        runtime_.slot_held = SlotHeld{};
        basalt::log::warn("basalt serve", "prompt of %lld tokens refused: %s", (long long) n, runtime_.err.c_str());
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::next;
    }
    if (!kv_ok) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    // K8b: the read that follows lends the cache's tail, and F2 keeps the shrink off while a loan is out: give the
    // slots that will decode beside it the K/V it will make them need, while this fit's room is already here.  It
    // knows which reads that is (pre_grow_slots).  A hard refusal there is the room gone, and it goes the way the fit
    // above's failure goes: the ERR line, then Flow::error, run_requests' exit 1 (src/program/serve/runtime.cpp:119) -
    // this request ends and the engine with it, every slot it runs, and the server restarts it on the next request
    // (serve/service.py:393).  A soft one never reaches here: pre_grow_slots logs a warning for that slot and the read
    // goes on - unlike the soft answer above, which refuses this prompt, this one costs only that slot's headroom.
    if (!pre_grow_slots()) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    return Flow::proceed;
}

Flow QfnRequest::restore_image() {
        bool restored;
        const int64_t draft_cells = (int64_t) incoming->live.ids.size();
        {
            // (R1) the reading card's drafter (rc_->mtp): the main store, and the snapshot's draft K/V rows
            // into it.  No copy-stream scope is open: with the hold keeping its card's round off, the legacy copy
            // path is right.
            const basalt::core::OnDevice on(rc_->dev);   // the legacy sync below is the read card's, not device 0's
            const basalt::program::serve::CardHold hold(runtime_, rc_->card, "restore_r1");
            // the draft layer's K/V goes to the main sequence, which then holds it as written
            if (runtime_.mtp_on && !rc_->mtp->use_main(runtime_.err)) {
                std::printf("ERR %s\n", runtime_.err.c_str());
                return Flow::error;
            }
            // a snapshot that cannot be restored is dropped and the prompt read from the start: the validation
            // conversation_snapshot_restore ran here, on the same inputs, before its first CUDA call
            restored = basalt::core::conversation_snapshot_validate(*incoming, **rc_->rsp, runtime_.g,
                    *rc_->mtp_kv, runtime_.err);
            // use_main's store -> ring copies run on the drafter's own (non-blocking) stream, which the legacy stream
            // the rows below are copied on is not ordered after: this wait is what the device sync at the top of
            // conversation_snapshot_restore used to be, that the image's rows are the ones that land last.
            if (restored && *rc_->mtp_kv && !rc_->mtp->idle(runtime_.err)) restored = false;
            // the draft rows, with exactly the arguments conversation_snapshot_restore used for them
            if (restored && *rc_->mtp_kv && !basalt::core::conversation_kv_restore(incoming->kv.back(),
                    **rc_->mtp_kv, runtime_.g, draft_cells, false, runtime_.err))
                restored = false;
            if (restored && *rc_->mtp_kv) {   // the draft rows have landed before the hold ends: a pageable H2D
                                                 // cudaMemcpy can return before its bytes do
                if (const cudaError_t le = cudaStreamSynchronize(cudaStreamLegacy); le != cudaSuccess) {
                    runtime_.err = std::string("conversation restore: the legacy stream failed: ") +
                                   cudaGetErrorString(le);
                    restored = false;
                }
            }
            // safe if R2 later fails: the fallback reads the prompt from the start and rewrites the drafter's main
            // sequence anyway; and it must be under this hold, so no round can swap the restored rows out unmarked.
            if (restored && runtime_.mtp_on) rc_->mtp->wrote(0, draft_cells);
        }   // the hold ends here: a round may run before R2 - it writes its slot's session and its own draft store
        if (restored) {   // an invalid image writes nothing at all, exactly as conversation_snapshot_restore's did
            // (R2) rsp, unlocked: the command thread's own session, and nothing advanced it since R1 (it owns rsp),
            // so the draft rows above are of this conversation at the same position as the K/V restored here.  The
            // copies issue on this thread's own stream on the reading card and sync only it: the restore's device
            // sync would wait for its card's round streams too, with or without a lock.
            const basalt::core::OnDevice on0(rc_->dev);
            if (!runtime_.rsp_settled(*rc_, runtime_.err)) {
                restored = false;
            } else {
                const cudaStream_t cs = basalt::core::thread_copy_stream();
                const basalt::core::ConversationCopyStream cscope(cs);
                restored = basalt::core::conversation_snapshot_restore_main(*incoming, **rc_->rsp, runtime_.g,
                        runtime_.err) == basalt::core::ConversationRestore::restored;
                if (restored && cs != nullptr) {   // the image's bytes are in the session
                    if (const cudaError_t ce = cudaStreamSynchronize(cs); ce != cudaSuccess) {
                        runtime_.err = std::string("conversation restore: the copy stream failed: ") +
                                       cudaGetErrorString(ce);
                        restored = false;
                    }
                }
            }
        }   // the scope closes before the stages loop: each stage switches device
        int failed_stage = -1;
        for (size_t i = 0; restored && i < runtime_.stages.size(); ++i) {   // the later stages' parts
            const basalt::core::OnDevice on(runtime_.stages[i]->dev);
            if (basalt::core::conversation_snapshot_restore(incoming->stage_images[i], runtime_.stages[i]->ss, runtime_.g,
                    nullptr, runtime_.err) !=
                basalt::core::ConversationRestore::restored) {
                restored = false;
                failed_stage = runtime_.stages[i]->dev;
                break;
            }
            if (const cudaError_t se = cudaDeviceSynchronize(); se != cudaSuccess) {
                std::printf("ERR stage sync (%s)\n", cudaGetErrorString(se));
                return Flow::error;
            }
        }
        if (!restored) {
            const basalt::core::OnDevice on(rc_->dev);   // a failed R2's partial copies are on the reading card
            basalt::log::warn("basalt serve", "conversation cache: restoring a parked conversation failed%s "
                         "(%s); reading the prompt from the start",
                         failed_stage >= 0 ? (" on CUDA" + std::to_string(failed_stage)).c_str() : "",
                         runtime_.err.c_str());
            (void) cudaGetLastError();
            if (const cudaError_t se = cudaDeviceSynchronize(); se != cudaSuccess) {
                std::printf("ERR restore sync (%s)\n", cudaGetErrorString(se));
                return Flow::error;
            }
            runtime_.err.clear();
            incoming.reset();
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.checks.clear();
            resume = 0;
            from_live = false;
        }
    return Flow::proceed;
}

void QfnRequest::adopt_checkpoints() {
        if (runtime_.stages.empty()) {
            runtime_.checks = std::move(incoming->checkpoints);
        } else {   // give each checkpoint back its stage parts (moved, not copied); none if they do not line up
            basalt::core::ConversationCheckpointSplit cs;
            cs.stage0 = std::move(incoming->checkpoints);
            for (auto& si : incoming->stage_images) cs.parts.push_back(std::move(si.checkpoints));
            if (!basalt::core::conversation_checkpoints_merge(std::move(cs), runtime_.checks)) runtime_.checks.clear();
        }
}

void QfnRequest::retain_image() {
        std::vector<std::vector<basalt::core::ConversationKv>> stage_kv;   // every stage's, for its next park
        for (auto& si : incoming->stage_images) stage_kv.push_back(std::move(si.kv));
        runtime_.conversations->retain(std::move(incoming->kv), int64_t(runtime_.live.size()),
                                       std::move(stage_kv), *rc_->rsp);
}

bool QfnRequest::session_reset() {
        {   // the reading card current: its memsets and its stream's reset must not issue on another device
            const basalt::core::OnDevice on(rc_->dev);
            basalt::core::session_zero(**rc_->rsp, runtime_.g, nullptr, *rc_->cs);
            cudaStreamSynchronize(*rc_->stream);
        }   // closed before the stages loop: each stage switches device itself
        for (auto& st : runtime_.stages) {
            const basalt::core::OnDevice on(st->dev);
            basalt::core::session_zero(st->ss, runtime_.g, nullptr, (void*) st->stream);
            cudaStreamSynchronize(st->stream);
        }
    return true;
}

void QfnRequest::draft_begin() {
    // KV streaming: the drafter's ring may hold cells past `resume` from a longer turn; the main layers'
    // host copies and slots are always current (every writer writes both), so they need nothing
    if (runtime_.mtp_on) {
        // the card's drafter (rc_->mtp): its main store's ring and request state
        const basalt::program::serve::CardHold hold(runtime_, rc_->card);
        if (resume > 0) rc_->mtp->kv_restore(resume);
        // the main store's end follows this request: `resume` cells are valid (a restore wrote them, or the prompt
        // starts from 0), whatever the request before it left behind.  Only after `kv_restore`: it decides what the
        // ring physically holds from the old end, and a longer previous request's blocks past `resume` took older
        // blocks' ring slots (slot `b % n_slots`) - only the old end's `bh` makes it fetch those from the host copy
        rc_->mtp->reset_store_end(rc_->mtp->main_store(), resume);
        rc_->mtp->set_prompt_len(n);
        rc_->mtp->begin_request(ids.data(), (int64_t) ids.size());
    }
}

void QfnRequest::prompt_parts_reset() {
    runtime_.pp_next_check = resume + runtime_.o.prompt_cache_every;
    {
        basalt::core::LockGuard<basalt::core::Mutex> lk(runtime_.part_mu);
        runtime_.part_at.clear();
        std::fill(runtime_.part_next.begin(), runtime_.part_next.end(), runtime_.pp_next_check);
    }
}

}  // namespace basalt::models::qwen4exp::serve
