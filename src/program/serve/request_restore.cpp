// src/program/serve/request_restore.cpp - request restore operations.
#include "admission.hpp"
#include "prefix_anchor.hpp"
#include "prompt_parts.hpp"
#include "request.hpp"

namespace basalt::program::serve {

// ---- where this request starts reading: the live session, or a checkpoint, whose tokens and pictures are
// exactly the start of this prompt - at most n - 1 of them, the last token is always the first window
bool Request::starts_with(const std::vector<int32_t>& pre, const std::vector<ImgKey>& pre_imgs) {
    const int64_t L = (int64_t) pre.size();
    if (L < 1 || L > n - 1) return false;
    if (!basalt::core::conversation_ids_equal(pre.data(), pre.size(), ids32.data())) return false;
    return runtime_.imgs_below(runtime_.req_imgs, L) == pre_imgs;
}

// ---- a reply the model wrote in other pieces than the tokenizer cuts it into: the client sends it back unchanged,
// the prompt is tokenized canonically, and the ids stop matching inside the reply. Where a conversation this request
// can continue (the live one, or an idle slot's) holds ids that spell exactly the bytes of the prompt's next tokens,
// ending on a prompt token boundary, the held ids stand for those tokens: the request continues them instead of
// reading the reply again from a checkpoint (and leaving a copy of the conversation behind in another slot).
// Not with pictures, when a token has no bytes, or when the longer prompt would leave no room for max_new.
void Request::respell_prompt() {
    if (geni || !runtime_.req_imgs.empty() || !runtime_.text_tokenizer_note.empty()) return;
    const auto bytes = [this](int32_t id) { return runtime_.token_bytes(id); };
    const std::vector<int32_t>* best = nullptr;
    HeldMeet meet;
    int from_slot = -1;
    const auto offer = [&](const std::vector<int32_t>& held, int slot) {
        if ((int64_t) held.size() <= meet.held) return;
        const HeldMeet m = meet_held(ids32.data(), n, held.data(), (int64_t) held.size(), true, bytes);
        if (m.held > 0) {
            best = &held;
            meet = m;
            from_slot = slot;
        }
    };
    if (runtime_.live_ok && runtime_.live_imgs.empty()) offer(runtime_.live, own_slot);
    if (!in_slot && runtime_.slots_share_cells()) {
        auto holds = other_card_holds(runtime_);   // card 1's worker grows a decoding slot's ids and flips active/cached
        for (int b = 0; b < (int) runtime_.bs.size(); ++b) {
            const BSlot& sl = runtime_.bs[(size_t) b];
            if (b != own_slot && !sl.active && sl.cached && sl.cvec == want_cvec && sl.imgs.empty()) offer(sl.ids, b);
        }
    }   // the reads above were a quiescent snapshot; the holds go right after the loop
    if (best == nullptr || !meet.respelled()) return;
    const int64_t grown = meet.held + n - meet.resume;
    const int64_t ctx = runtime_.admit_slot >= 0 ? runtime_.slot_context(runtime_.admit_slot) : runtime_.o.max_context;
    if (!respell_fits(grown, n, runtime_.admit_slot >= 0 ? runtime_.admit_max_new : (long long) max_new, ctx)) return;
    const int64_t from = std::mismatch(best->begin(), best->begin() + std::min<int64_t>((int64_t) best->size(), n), ids32.begin()).first - best->begin();
    splice_held(best->data(), meet, ids32.data(), n, ids);
    ids32 = std::vector<int32_t>(ids.begin(), ids.end());
    runtime_.cur = ids;
    basalt::log::info("basalt serve", "prompt kept the ids of %s from token %lld on: the same bytes in other pieces "
                      "(%+lld tokens)", from_slot < 0 ? "the live conversation" : ("slot " + std::to_string(from_slot)).c_str(),
                      (long long) from, (long long) (grown - n));
    n = grown;
}

Flow Request::restore() {
    runtime_.ckd_finish();   // a save that a request left behind (an error, a cancel) lands before anything moves
    runtime_.cur = ids;
    // The conversation cache's keys are int32: one narrow view per request, so a parked entry or a checkpoint
    // is matched by one bulk compare over the slice instead of a per-token scan.
    ids32 = std::vector<int32_t>(ids.begin(), ids.end());
    r0 = Clock::now();
    want_cvec = cvec_wanted();
    if (!restore_begin()) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    // A request for a slot other than 0 reads its prompt in that slot: the request path works on a view of the
    // solo session that carries the slot's state, with the slot's own conversation bookkeeping swapped in
    // for the request (the solo one is put back after it)
    slot_b = runtime_.solo_slot >= 0 ? runtime_.solo_slot : runtime_.admit_slot;
    in_slot = runtime_.slot0_solo() && slot_b > 0;
    solo_req = in_slot && runtime_.solo_slot > 0;   // decoded here, solo-style, on the slot's own state
    // gpu-mode pool (admission.hpp admits_first_in_batch): the same for a slot admission read on the solo
    // session here and copied into the slot at its end: its first token comes from the slot's first batch
    // window.  False for a plain GEN (no admit_slot), for every request whose read runs in a slot session
    // (in_slot, the SGEN solo_req included), where there is no replica pool (a layer split decodes solo)
    // and for a max_new of 1 (its solo window makes the one token and BADM says 0: no copy).
    first_in_batch = admits_first_in_batch(runtime_.admit_slot, in_slot, runtime_.replica_pool(),
                                           runtime_.layer_split(), runtime_.admit_max_new);
    // pick_read_card (first in restore_begin) computed the same predicate to pick the card: the two must agree.
    // This check cannot fire: `pick_read_card` runs at qfn_restore.cpp:235, the first statement of the
    // restore_begin() called at :69, and reads its inputs (solo_slot, admit_slot, replica_pool, layer_split,
    // admit_max_new) as locals - :76-78 derive slot_b, in_slot, solo_req for the call below from the SAME fields.
    // No write to those fields happens in restore_begin after the pick, nor between :69 and this check
    // (grep-verified over both ranges), so it is a CONSISTENCY check against future drift between the two copies
    // of the predicate, not a safety net for a race.
    if (read_card() != 0 && !first_in_batch) {
        runtime_.err = "a prompt read on card " + std::to_string(read_card()) + " is not a pool copy admission";
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    if (runtime_.stats.on) {   // the slot's console figures are this request's from here
        runtime_.stats.start(slot_b);
        runtime_.stats_tick(true);
    }
    runtime_.gaps.request_begin(slot_b < 0 ? 0 : slot_b);   // and so is the gap warning tally of its decode gaps
    select_view();

    solo_moved = false;   // the solo session gave its cells to this request (hold_slot): it holds nothing after
    own_partial = false;
    own_partial_from0 = false;   // the slot holds a read that gave way (BYIELD)
    own_partial_chunk = 0;
    if (in_slot) {
        slot_draft_out();
        solo_book = {std::move(runtime_.live), std::move(runtime_.live_imgs), runtime_.live_ok, runtime_.cvec_cached, std::move(runtime_.checks)};
        runtime_.solo_out = &solo_book;   // idle while this request works in its slot
        slot_swapped = true;
        BSlot& sb = runtime_.bs[(size_t) slot_b];
        runtime_.live.clear();
        runtime_.live_imgs.clear();
        runtime_.checks.clear();
        runtime_.live_ok = false;
        runtime_.cvec_cached = sb.cvec;
        if (sb.cached) {
            runtime_.live = sb.ids;
            runtime_.live_imgs = sb.imgs;
            runtime_.live_ok = runtime_.o.prompt_cache > 0;
            runtime_.checks = std::move(sb.checks);
            if (!slot_draft_in(slot_b)) runtime_.live_ok = false;
            own_partial = sb.partial;
            own_partial_from0 = sb.partial_from0;
            own_partial_chunk = sb.partial_chunk;
        }
        sb.cached = false;
        sb.partial = false;
        sb.checks.clear();
        if (const Flow flow = slot_bind(); flow != Flow::proceed) return flow;
        slot_bound = true;
    }
    if (!in_slot) runtime_.solo_draft_back(true);   // when a request in another slot ended before it gave them back
    runtime_.solo_busy = !in_slot;
    // slot 0 is the solo session: what an idle slot 0 holds is the live conversation, in place
    if (runtime_.slot0_solo() && !in_slot && !runtime_.bs.empty() && runtime_.bs[0].cached && !runtime_.bs[0].active) {
        BSlot& s0 = runtime_.bs[0];
        runtime_.live = std::move(s0.ids);
        runtime_.live_imgs = std::move(s0.imgs);
        runtime_.live_ok = runtime_.o.prompt_cache > 0;
        runtime_.cvec_cached = s0.cvec;
        merge_slot_checkpoints(s0.checks, runtime_.checks,
                               [](const int32_t* a, size_t n_ids, const int32_t* b) {
                                   return basalt::core::conversation_ids_equal(a, n_ids, b);
                               });
        s0.cached = false;
        if (!slot_draft_in(0)) runtime_.live_ok = false;   // the draft K/V with it
    }
    resume = 0;
    from_live = false;
    // the slot this request reads into: its own conversation is `live` already
    own_slot = in_slot ? slot_b : runtime_.slot0_solo() ? 0 : -1;
    if (runtime_.o.prompt_cache > 0 && want_cvec == runtime_.cvec_cached) respell_prompt();
    if (runtime_.o.prompt_cache > 0 && want_cvec == runtime_.cvec_cached) {
        if (runtime_.live_ok && starts_with(runtime_.live, runtime_.live_imgs)) { resume = (int64_t) runtime_.live.size(); from_live = true; }
        for (const ConvCheckpoint& c : runtime_.checks)
            if ((int64_t) c.ids.size() > resume && starts_with(c.ids, c.imgs)) {
                resume = (int64_t) c.ids.size();
                from_live = false;
            }
    }
    // --batch: an idle slot that holds the start of this prompt (the conversation it served last) is a
    // source too - its sessions are copied back below, so only the new part is read
    slot_source = -1;
    slot_tokens = 0;
    resumed_from0 = false;   // a prompt read parked in a slot (BYIELD) that had started at token 0
    resumed_chunk = 0;    // its chunk, if it was read beside decoding slots: its first part's plan
    slot_ck = nullptr;   // the slot's checkpoint the prompt continues from (else its end)
    // A decoding slot's checkpoints are sources too: the K/V before a checkpoint never changes, so requests that
    // share a start (a system prompt) read it once, whichever slot holds it.
    if (runtime_.o.prompt_cache > 0 && runtime_.slots_share_cells()) {
        auto holds = other_card_holds(runtime_);   // a decoding card 1 slot's ids grow and its active/cached/checks move as it ends
        for (int b = 0; b < (int) runtime_.bs.size(); ++b) {
            const BSlot& sl = runtime_.bs[(size_t) b];
            if (b == own_slot || (!sl.active && !sl.cached) || sl.cvec != want_cvec) continue;
            if (!in_slot && !sl.active && (int64_t) sl.ids.size() > std::max(resume, slot_tokens) &&
                starts_with(sl.ids, sl.imgs)) {
                slot_source = b;
                slot_tokens = (int64_t) sl.ids.size();
                slot_ck = nullptr;
            }
            for (const ConvCheckpoint& c : sl.checks)
                if ((int64_t) c.ids.size() > std::max(resume, slot_tokens) && starts_with(c.ids, c.imgs)) {
                    slot_source = b;
                    slot_tokens = (int64_t) c.ids.size();
                    slot_ck = &c;
                }
        }
    }   // slot_ck points into a slot's checks: copied out under the slot's card hold where the copy happens below
    // a request in another slot: the solo session's chain is slot 0's conversation, a source like the rest
    if (runtime_.o.prompt_cache > 0 && runtime_.slots_share_cells() && in_slot && runtime_.slot0_solo() && solo_book.cvec == want_cvec)
        for (const ConvCheckpoint& c : solo_book.checks)
            if ((int64_t) c.ids.size() > std::max(resume, slot_tokens) && starts_with(c.ids, c.imgs)) {
                slot_source = 0;
                slot_tokens = (int64_t) c.ids.size();
                slot_ck = &c;
            }
    parked = runtime_.conversations->best(ids32, runtime_.req_imgs, want_cvec);

    in_tokens = parked.tokens;   // where the incoming image continues: the RAM tier's match or the disk's
    in_live = parked.live;
    // the disk tier, when it holds a longer start than every other source: read back cut at its match, after the
    // RAM guard's wait below (the read takes RAM)
    on_disk = runtime_.disk.enabled() ? runtime_.disk.best(ids32.data(), ids32.size(), runtime_.req_imgs, want_cvec)
                       : basalt::core::ConversationStore::Match{};
    from_disk = on_disk.tokens > std::max({resume, slot_tokens, parked.tokens});
    if (!from_disk && parked.tokens > std::max(resume, slot_tokens)) incoming.emplace(runtime_.conversations->take(parked.index));
    // RAM below the guard's floor (another program's peak): shed (after the conversation this request
    // continues is taken out of the cache), then let it come back before the request starts; a STOP ends the
    // wait, and the request then ends as cancelled.  A request that only continues the live conversation by a
    // few tokens (the server's wrap-up after a thinking budget) is part of a reply already streaming: no wait.
    if (!runtime_.batch_on() && basalt::platform::ram_guard_level() != basalt::platform::RamLevel::Ok) {
        runtime_.shed_if_low();
        if (!basalt::platform::ram_continues_live(from_live && !incoming && !from_disk && slot_source < 0,
                                                   n - resume)) {
            uint64_t avail = 0, floor = 0;
            (void) basalt::platform::ram_guard_level(&avail, &floor);
            basalt::log::info("basalt serve", "RAM low (%llu MiB free < %llu MiB guard): the request waits up "
                              "to %llu s", (unsigned long long) (avail >> 20), (unsigned long long) (floor >> 20),
                              (unsigned long long) (basalt::platform::kRamAdmitWaitMs / 1000));
            basalt::core::progress_at("RAM wait");
            const auto w0 = Clock::now();
            auto waited = [&] {
                return (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - w0).count();
            };
            while (!runtime_.stop_req.load() && !runtime_.stdin_lost.load() &&
                   basalt::platform::ram_admit_waits(basalt::platform::ram_guard_level(), waited())) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                basalt::core::progress_beat();
            }
            // a STOP during the wait ends the request here, before anything moves for it: the conversation it
            // would continue goes back to the cache, the live one stays as it is (a batch slot's request ends
            // in its prompt read, which hands the slot back)
            if ((runtime_.stop_req.load() || runtime_.stdin_lost.load()) && !in_slot && runtime_.admit_slot < 0) {
                if (incoming && incoming->from_slot) runtime_.conversations->put_slot(std::move(*incoming), runtime_.bs.size());
                else if (incoming) (void) runtime_.conversations->put(std::move(*incoming));
                basalt::log::info("basalt serve", "RAM wait: the request was stopped after %.1f s",
                                  waited() / 1000.0);
                basalt::log::info("basalt serve", "prompt %lld tokens = 0 reused + 0 of %lld read in 0 ms "
                                  "(0.0 tok/s), 0 generated in 0 ms (0.0 tok/s), drafts accepted 0 of 0, %zu "
                                  "checkpoints (cancelled)", (long long) n, (long long) n, runtime_.checks.size());
                std::printf("DONE 0 %lld 0.0 0.0 cancel 0 0 0 0 0 0 0 0.0 0 0 0 -1\n", (long long) n);
                std::fflush(stdout);
                return Flow::next;
            }
            const basalt::platform::RamLevel level = basalt::platform::ram_guard_level(&avail, &floor);
            if (level == basalt::platform::RamLevel::Ok)
                basalt::log::info("basalt serve", "RAM back after %.1f s (%llu MiB free): the request starts",
                                  waited() / 1000.0, (unsigned long long) (avail >> 20));
            else if (!runtime_.stop_req.load() && !runtime_.stdin_lost.load())
                basalt::log::warn("basalt serve", "RAM still low after %.1f s (%llu MiB free < %llu MiB guard): "
                                  "the request starts", waited() / 1000.0, (unsigned long long) (avail >> 20),
                                  (unsigned long long) (floor >> 20));
            basalt::core::progress_at("request");
        }
    }
    if (from_disk) {
        const uint64_t need = runtime_.disk.load_bytes(on_disk);
        const uint64_t floor = std::max<uint64_t>((uint64_t) runtime_.o.conversation_cache_min_free_mib << 20, runtime_.disk_floor);
        const auto t0 = Clock::now();
        basalt::core::SavedConversation image;
        std::string de;
        if (basalt::core::Admission why; !runtime_.capture_admit(need, floor, &why)) {
            basalt::log::warn("basalt serve", "conversation cache: %lld tokens on disk not read: %s",
                              (long long) on_disk.tokens, basalt::core::conversation_refusal(why).c_str());
        } else if (!runtime_.disk.load(on_disk, image, de)) {
            basalt::log::warn("basalt serve", "conversation cache: reading from disk failed (%s); the file is "
                              "dropped", de.c_str());
        } else {
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            basalt::log::info("basalt serve", "conversation cache: read %lld tokens from disk in %.1f ms "
                              "(%.2f GB of state)", (long long) on_disk.tokens, ms, (double) image.bytes() / 1e9);
            incoming.emplace(std::move(image));
            in_tokens = on_disk.tokens;
            in_live = true;
        }
        if (!incoming) {   // not read: the RAM tier's match, when the shed left one
            const auto again = runtime_.conversations->best(ids32, runtime_.req_imgs, want_cvec);
            if (again.tokens > std::max(resume, slot_tokens)) {
                incoming.emplace(runtime_.conversations->take(again.index));
                in_tokens = again.tokens;
                in_live = again.live;
            }
        }
    }
    if (incoming) slot_source = -1;
    // a read that gave way in this slot, the same request again: on with it as if it had not stopped
    if (own_partial && from_live && !incoming && slot_source < 0) {
        resumed_from0 = own_partial_from0;
        resumed_chunk = own_partial_chunk;
    }
    // Reject the entire image before parking/overwriting the outgoing
    // state. Invalid entries can safely fall back to its existing prefix.
    validate_incoming();
    // Preserve the outgoing branch before any checkpoint rewind, reset,
    // or incoming restore overwrites the positional state it requires.
    if (const Flow flow = make_room(); flow != Flow::proceed) return flow;
    if ((!from_live || incoming || slot_source >= 0) &&
        !runtime_.park_current(incoming ? incoming->bytes() : 0, incoming || slot_source >= 0 ? 0 : resume)) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    if (slot_source >= 0) {
        const auto t0 = Clock::now();
        std::optional<CardHold> src_hold;
        src_hold.emplace(runtime_, runtime_.slot_card(slot_source));   // its card must not round while its slot is
                                                                       // captured below
        // Everything this branch reads from the source slot is captured here, under its card's hold: once the hold
        // is gone card 1's worker grows a decoding slot's ids and moves its checks and partial flags as it ends.
        // copy_from_slot now takes its own holds (the source card's for the save, card 0's for the drafter), so
        // only this capture runs inside this one and card 1 is free for the copies.
        ConvCheckpoint ck_local;
        std::vector<int32_t> slot_ids;
        std::vector<ImgKey> slot_imgs;
        if (slot_ck != nullptr) ck_local = *slot_ck;   // *slot_ck points into the slot's checks: it may move
        else {
            slot_ids = runtime_.bs[(size_t) slot_source].ids;
            slot_imgs = runtime_.bs[(size_t) slot_source].imgs;
        }
        // a read that gave way, the same request again (into its own slot): on with it - its segments and
        // checkpoints as if it had not stopped
        const bool slot_partial = slot_ck == nullptr && runtime_.bs[(size_t) slot_source].partial &&
                                  runtime_.admit_slot == slot_source;
        bool slot_partial_from0 = false;
        int64_t slot_partial_chunk = 0;
        std::vector<ConvCheckpoint> slot_checks;
        if (slot_partial) {
            slot_partial_from0 = runtime_.bs[(size_t) slot_source].partial_from0;
            slot_partial_chunk = runtime_.bs[(size_t) slot_source].partial_chunk;
            slot_checks = runtime_.bs[(size_t) slot_source].checks;
        }
        src_hold.reset();   // the slot is captured: card 1 may round again while copy_from_slot moves its bytes
        const bool copied = runtime_.copy_from_slot(slot_source, slot_ck != nullptr ? &ck_local : nullptr,
                                                    runtime_.err);
        if (!copied) {
            // the main session may be half written: read this prompt from the start
            basalt::log::warn("basalt batch", "restoring slot %d failed (%s); reading the prompt",
                         slot_source, runtime_.err.c_str());
            runtime_.err.clear();
            runtime_.slot_held = SlotHeld{};
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.checks.clear();
            resume = 0;
            from_live = false;
        } else {
            runtime_.checks.clear();   // the main session's checkpoints were of the conversation it held before
            runtime_.conversations->limit_reuse(0);   // its cells now hold the slot's conversation, not the retained buffers'
            if (slot_partial) {
                resumed_from0 = slot_partial_from0;
                resumed_chunk = slot_partial_chunk;
                for (const ConvCheckpoint& c : slot_checks) runtime_.checks.push_back(c);
                const CardHold partial_hold(runtime_, runtime_.slot_card(slot_source));   // the branch's one write
                runtime_.bs[(size_t) slot_source].partial = false;                        // to the source slot
            }
            if (slot_ck != nullptr) {
                runtime_.live = ck_local.ids;
                runtime_.checks.push_back(ck_local);   // the main session's chain has it now
                runtime_.checks.back().used = ++runtime_.check_clock;
            } else {
                runtime_.live = slot_ids;
            }
            runtime_.live_imgs = slot_ck != nullptr ? ck_local.imgs : slot_imgs;
            resume = slot_tokens;
            from_live = true;
            basalt::log::info("basalt batch", "slot %d gave back %lld tokens of this conversation (%s) in "
                         "%.1f ms", slot_source, (long long) slot_tokens,
                         slot_ck != nullptr ? "its turn checkpoint" : "all it holds",
                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
    }
    runtime_.park_keep = -1;
    restore_t0 = Clock::now();
    if (incoming) {
        if (const Flow flow = restore_image(); flow != Flow::proceed) return flow;
    }
    if (incoming) {
        runtime_.live = std::move(incoming->live.ids);
        runtime_.live_imgs = std::move(incoming->live.imgs);
        adopt_checkpoints();
        runtime_.cvec_cached = incoming->cvec;
        resume = in_tokens;
        from_live = in_live;
        retain_image();
        incoming.reset();   // its running state and checkpoints are in the session now
        const double restore_ms = std::chrono::duration<double, std::milli>(Clock::now() - restore_t0).count();
        basalt::log::info("basalt serve", "conversation cache: restored %lld tokens (%s) in %.1f ms; parked=%zu bytes=%zu",
                     (long long) resume, from_live ? "live" : "checkpoint", restore_ms,
                     runtime_.conversations->size(), runtime_.conversations->bytes());
        runtime_.report_conversations((long long) resume, restore_ms);
    }
    runtime_.ckd_finish();
    if (want_cvec != runtime_.cvec_cached) {
        runtime_.live_ok = false;
        runtime_.checks.clear();
        runtime_.cvec_cached = want_cvec;
    }
    set_cvec();
    // this request rewrites every cell from `resume` on, so a checkpoint past it (or not on this prompt's
    // path) no longer has its cells; the ones kept are prefixes of both the old tokens and the new
    runtime_.checks.erase(std::remove_if(runtime_.checks.begin(), runtime_.checks.end(), [&](const ConvCheckpoint& c) {
                     return (int64_t) c.ids.size() > resume || !starts_with(c.ids, c.imgs);
                 }), runtime_.checks.end());
    runtime_.live_ok = false;   // until this request has finished, the session is in between
    if (resume == 0) {
        if (!session_reset()) return Flow::error;
        runtime_.checks.clear();
    } else if (!from_live) {
        ConvCheckpoint* c = nullptr;
        for (ConvCheckpoint& k : runtime_.checks) if ((int64_t) k.ids.size() == resume) c = &k;
        if (c != nullptr) c->used = ++runtime_.check_clock;   // mounting through it is the use LRU counts
        if (c == nullptr || !checkpoint_mount(*c)) {
            std::printf("ERR restoring a conversation checkpoint failed\n");
            return Flow::error;
        }
    }
    draft_begin();
    read_from = resume;
    drop_stale_reuse();   // another session may have overwritten the cells since
    runtime_.conversations->limit_reuse(read_from);
    runtime_.pp_total = n;
    runtime_.pp_from = read_from;
    runtime_.pp_reached = read_from;
    runtime_.pp_t0 = r0;
    prompt_parts_reset();
    // the cells past this request's room hold nothing it reads (the outgoing conversation is parked by now):
    // a longer one before it gives them back to the expert cache
    if (!release_room()) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    std::printf("RESUME %lld\n", (long long) resume);   // before reading: this many prompt tokens are reused
    basalt::core::progress_at("reading the prompt, from token", read_from);
    std::fflush(stdout);

    return Flow::proceed;
}

}  // namespace basalt::program::serve
