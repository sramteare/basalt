// src/program/serve/request_finish.cpp - request complete operations.
#include "admission.hpp"
#include "prompt_parts.hpp"
#include "read_done.hpp"
#include "request.hpp"

namespace basalt::program::serve {

// the VRAM share of the experts looked up while decoding; experts a bus copy or another GPU served are in neither
// count, so that share is said beside it
void Request::report_expert_counts(const DoneCounts& dc) const {
    if (dc.lookups <= 0) return;
    char off[160] = "";
    if (dc.offloaded > 0)
        std::snprintf(off, sizeof off, "; %lld more read by the GPU over PCIe or from another GPU (%.1f%% of "
                      "all %lld routed)", (long long) dc.offloaded,
                      100.0 * (double) dc.offloaded / (double) (dc.lookups + dc.offloaded),
                      (long long) (dc.lookups + dc.offloaded));
    basalt::log::info("basalt serve", "decode expert cache hit rate: %.1f%% (%lld hits / %lld lookups)%s",
                      100.0 * (double) dc.hits / (double) dc.lookups, (long long) dc.hits, (long long) dc.lookups, off);
}

bool Request::leave_in_slot() {
    if (!slot_swapped && !slot_bound) return true;
    bool ok = true;
    if (slot_bound) {
        slot_bound = false;
        ok = slot_leave();
    }
    if (slot_swapped) {
        slot_swapped = false;
        runtime_.solo_out = nullptr;
        runtime_.live = std::move(solo_book.live);
        runtime_.live_imgs = std::move(solo_book.live_imgs);
        runtime_.live_ok = solo_book.live_ok;
        runtime_.cvec_cached = solo_book.cvec;
        runtime_.checks = std::move(solo_book.checks);
        if (solo_moved) {   // its cells went to this request (hold_slot)
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.live_ok = false;
            runtime_.checks.clear();
        }
        runtime_.solo_draft_back(!solo_moved);
    }
    return ok;
}

Flow Request::complete() {
    decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
    if (const Flow flow = complete_begin(); flow != Flow::proceed) return flow;
    if (!cancelled) {
        // a prompt stopped halfway leaves the session somewhere between two chunks: nothing to continue from
        // (the checkpoints taken while reading it are still good)
        runtime_.live.swap(consumed);
        runtime_.live_imgs = runtime_.imgs_below(runtime_.req_imgs, (int64_t) runtime_.live.size());
        runtime_.live_ok = runtime_.o.prompt_cache > 0;
    }
    runtime_.ckd_finish();
    const DoneCounts dc = done_counts();
    // the prompt tokens this request read - all the fresh ones, or as far as the prompt pass got when a cancel
    // stopped it part-way
    fresh = n - resume;
    read_n = cancelled ? std::clamp<int64_t>(runtime_.pp_reached - resume, 0, fresh) : fresh;
    // DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafts offered> <reused> [hits] [lookups]
    //      [RAM blobs] [file blobs] [file MB]   (file tiers; appended, so an older server reads the rest)
    //      [prompt tokens read]   (fewer than <prompt> - <reused> when a cancel stopped the read)
    //      [offloaded]   (the decode's routed experts the GPU read over PCIe or another GPU computed;
    //                    not in [lookups])
    //      [windows]   (the decode windows of this run; a window's tokens are the server's tokens per window)
    //      [read card]   (the card that owns this request's prompt read: its ReadCard, and the main card for a
    //                    layer split's read across cards; -1: it read none; -2 is reserved and never emitted)
    ram_out = runtime_.ram_stop.load() || !kv_stop.empty();
    if (!kv_stop.empty()) {
        basalt::log::warn("basalt serve", "request stopped after %lld tokens: %s", (long long) produced_n,
                          kv_stop.c_str());
        std::printf("ERR %s\n", kv_stop.c_str());
    } else if (ram_out) {
        // the client gets the reason as the request's error; the engine stays up for the next request
        uint64_t avail = 0, floor = 0;
        basalt::platform::MemoryStalls stalls;
        (void) basalt::platform::ram_guard_level(&avail, &floor, &stalls);
        // what the engine grew by since it was ready, and what the rest of the drop in free RAM went to
        const uint64_t rss = (uint64_t) basalt::platform::process_memory().rss_mib << 20;
        const uint64_t own = rss > runtime_.ready_rss ? rss - runtime_.ready_rss : 0;
        const uint64_t drop = runtime_.ready_avail > avail ? runtime_.ready_avail - avail : 0;
        const std::string msg = basalt::platform::ram_stop_message(avail, floor, basalt::platform::kRamHardFloor,
                                                                   stalls, drop > own ? drop - own : 0, own);
        basalt::log::error("basalt", "%s", msg.c_str());
        std::printf("ERR %s\n", msg.c_str());
    }
    runtime_.stats_tick(true);   // the request's last counts, ahead of its end
    for (const std::string& l : runtime_.gaps.take_lines()) basalt::log::raw_text(l);   // the last gap warning lines first
    // a request that yields or goes on in a batch slot: its slot prints the summary when the slot ends
    if (yielded_at < 0 && runtime_.admit_slot < 0)
        if (const std::string sum = runtime_.gaps.take_request_summary(slot_b < 0 ? 0 : slot_b); !sum.empty()) basalt::log::raw_text(sum);
    if (!ram_out && yielded_at >= 0) std::printf("YIELDED %d %lld\n", yielded_slot, (long long) yielded_at);
    if (!ram_out) std::printf("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld %lld %lld %.1f %lld %lld %lld %d\n",
                (long long) produced_n,
                (long long) n, prompt_ms, decode_ms, finish, (long long) draft_accepted, (long long) draft_offered,
                (long long) resume, (long long) dc.hits, (long long) dc.lookups,
                (long long) dc.ram_blobs, (long long) dc.file_blobs, dc.file_mb, (long long) read_n,
                (long long) dc.offloaded, (long long) windows, done_read_card((long long) read_n, read_card()));
    std::fflush(stdout);
    // no swap stays in flight between requests: the last round's copies land once the reply is out
    if (!tiers_settle()) {
        std::printf("ERR an adaptive refill failed\n");
        return Flow::error;
    }
    if (runtime_.admit_slot >= 0) {   // --batch: BADM <slot> <1 = continues in the batch windows | 0 = done>
        // admission.hpp: in_slot continues on the slot already holding the prompt alone; first_in_batch after the
        // copy, the slot's first window making token 1; the solo path only after its GEN 1 token, with more wanted.
        bool cont = !ram_out && admission_cont(first_in_batch, in_slot, cancelled, (long long) produced_n,
                                               (long long) runtime_.admit_max_new, finish,
                                               (int64_t) runtime_.live.size() == p);
        const auto tc0 = Clock::now();
        // the draft layer's cell for the prompt's last token (it pairs with the first generated one), then its K/V.
        // Not for first_in_batch: its read ran to the prompt's last token and the slot's first batch round's
        // draft_seq writes that cell from the last window's pick (slot_session.cpp).
        if (cont && !in_slot && !first_in_batch && !admit_draft()) {
            basalt::log::error("basalt serve", "batch admission failed: %s", runtime_.err.c_str());
            cont = false;
        }
        // gpu-mode pool: the hold covers the activation below through the BADM line, so the slot's card cannot see
        // the slot active (or write a BT line for it) before BADM is out. For the copy branch it now runs without a
        // gap from copy_to_slot's last phase on the target card through the BADM line (copy_to_slot hands that
        // phase's card hold straight into card_hold), so no round of that card runs between the drafter rebind
        // (begin_request) and the activation; the earlier copy phases, the prompt read and admit_draft() stay
        // unlocked, so the card keeps decoding through them.
        std::optional<CardHold> card_hold;
        int refused_card = -1;   // (FX5f) a replica card != 0 that refused the admission copy for lack of its free
                                 // VRAM; copy_to_slot names it, and the BADM line below becomes an ERR so the server
                                 // re-picks another card instead of ending the request on the empty reply
        if (cont && in_slot) {   // the slot holds the prompt already; only its draft K/V is staged
            card_hold.emplace(runtime_, runtime_.slot_card(runtime_.admit_slot), "badm");   // its card must not round over the rebind and the staging
            slot_state_back(runtime_.admit_slot);
            if (!slot_draft_keep(runtime_.admit_slot)) {
                basalt::log::error("basalt serve", "batch admission failed: %s", runtime_.err.c_str());
                cont = false;
            }
        } else if (cont) {   // cont && !in_slot: the prompt's state copies into the slot on its card
            // copy_to_slot hands its last phase's card hold straight into card_hold, so the card's lock runs from
            // the copy's last phase through the BADM line with no gap.
            // a first_in_batch's live stops at the prompt's next-to-last token: its x (the last one, which the
            // slot's first window feeds) goes along so the target card's drafter notes the whole prompt (slots.cpp)
            if (!runtime_.copy_to_slot(runtime_.admit_slot, runtime_.live,
                                       first_in_batch ? (int64_t) x : (int64_t) -1, runtime_.err, &card_hold,
                                       &refused_card)) {
                basalt::log::error("basalt serve", "batch admission failed: %s", runtime_.err.c_str());
                runtime_.bs[(size_t) runtime_.admit_slot].cached = false;   // its sessions may be half written
                card_hold.reset();   // a failed copy may have left the card's lock held: drop it at once
                cont = false;
            }
            // safety net: a true copy always left the target card's hold in card_hold; take it here if it ever did
            // not, so the activation below is covered the same way.
            if (cont && !card_hold) card_hold.emplace(runtime_, runtime_.slot_card(runtime_.admit_slot), "badm");
        }
        if (cont) {
            if (runtime_.slot0_solo() && runtime_.admit_slot == 0) runtime_.live_ok = false;   // the batch windows move the state on
            slot_set_sampling(runtime_.admit_slot);   // the request's own sampling, row by row
            BSlot& sl = runtime_.bs[(size_t) runtime_.admit_slot];
            auto sfx = std::move(sl.sfx);
            sl = BSlot{};
            sl.sfx = std::move(sfx);
            if (runtime_.slot_card(runtime_.admit_slot) == 0 && runtime_.card0_win_read) {   // (qfn_prompt.cpp read_to)
                basalt::log::error("basalt serve", "a card 0 slot was activated during a windows read under card 0's hold");
                std::abort();
            }
            runtime_.slot_activating(runtime_.admit_slot);   // under this card's hold: its round marks start clean (6g)
            sl.active = true;
            sl.pen_n = req_sp.penalty_last_n;
            slot_init(sl);
            sl.x = x;
            sl.p = p;
            sl.produced = (in_slot || first_in_batch) ? 0 : 1;   // (first_in_batch: token 1 comes from its first window)
            sl.max_new = runtime_.admit_max_new;
            sl.t0 = Clock::now();
            sl.ids = runtime_.live;
            sl.cvec = runtime_.cvec_cached;
            sl.imgs = runtime_.live_imgs;
            sl.lp_top = req_logprobs;
                            sl.guard = std::move(gguard);   // the request's grammar, already past the tokens the request decoded here
            // the slot keeps its conversation's longest checkpoint (its next turn) and its shortest (the
            // system prompt, which other requests may share)
            select_slot_checkpoints(runtime_.checks, runtime_.live,
                                    [](const int32_t* a, size_t n_ids, const int32_t* b) {
                                        return basalt::core::conversation_ids_equal(a, n_ids, b);
                                    },
                                    sl.checks);
            // gpu-mode pool: a card 1 target's copy ran phase C in three parts (slots.cpp): the short locked
            // waits, the unlocked restores on the card's own copy stream and the kept drafter hold; only the
            // first and the last hold the card.
            char split[80] = "";
            if (!in_slot && runtime_.slot_card(runtime_.admit_slot) != 0)
                std::snprintf(split, sizeof split, " (C1 %.1f + C2 %.1f unlocked + C3 %.1f ms)",
                              runtime_.last_copy_ms[0], runtime_.last_copy_ms[1], runtime_.last_copy_ms[2]);
            basalt::log::info("basalt batch", "slot %d takes %lld tokens (copied in %.1f ms)%s", runtime_.admit_slot,
                         (long long) runtime_.live.size(), std::chrono::duration<double, std::milli>(Clock::now() - tc0).count(),
                         split);
        }
        if (!cont) {   // the request ends here, not in the batch: its summary now (slot_b == admit_slot for an admitted request)
            if (const std::string sum = runtime_.gaps.take_request_summary(runtime_.admit_slot); !sum.empty()) basalt::log::raw_text(sum);
        }
        if (!ram_out) {   // (after ERR the server reads no BADM)
            if (refused_card >= 0) {   // (FX5f) a replica card refused the admission copy for lack of its free VRAM:
                // the copy failed before it wrote the slot (nothing to hand back), so answer the way make_room's read
                // refusal does and let the server's BGEN loop re-pick a card with room - a BADM 0 would instead end the
                // request on the empty reply its read produced (the gap seen on the GPU). Card 0 never reaches here.
                const std::string why = runtime_.err.empty() ? "the card has no free VRAM for a prompt of this size"
                                                             : runtime_.err;
                std::printf("ERR context_no_room_card prompt=%lld card=%d: %s\n",
                            (long long) runtime_.live.size(), refused_card, why.c_str());
            } else {
                std::printf("BADM %d %d\n", runtime_.admit_slot, admission_badm(first_in_batch, in_slot, cont));   // 2: no token yet
            }
        }
        std::fflush(stdout);
        card_hold.reset();   // the slot's card's worker can take its rounds back now BADM is out
        if (cont) runtime_.slot_admitted(runtime_.admit_slot);   // wake the thread running the slot's rounds
        runtime_.admit_slot = -1;
    }
    if (solo_req) {   // the conversation stays in the slot it ran in
        slot_state_back(slot_b);
        if (yielded_at < 0) {   // (a read that gave way was parked in the slot already)
            BSlot& sb = runtime_.bs[(size_t) slot_b];
            auto sfx = std::move(sb.sfx);
            sb = BSlot{};
            sb.sfx = std::move(sfx);
            sb.ids = runtime_.live;
            sb.cvec = runtime_.cvec_cached;
            sb.imgs = runtime_.live_imgs;
            sb.cached = runtime_.live_ok && runtime_.o.prompt_cache > 0;
            sb.idle_busy = runtime_.busy_now();
            if (sb.cached) sb.checks = std::move(runtime_.checks);
            if (sb.cached && !slot_draft_keep(slot_b)) {
                runtime_.err.clear();
                sb.cached = false;
            }
        }
    }
    if (in_slot) {   // the solo session and its bookkeeping again
        if (!leave_in_slot()) {
            std::printf("ERR %s\n", runtime_.err.c_str());
            return Flow::error;
        }
    } else {
        // a card-1 read did not touch card 0's read session, so it must not restart its idle clock
        if (read_card() == 0) runtime_.solo_idle_busy = runtime_.busy_now();
    }
    if (cancelled)
        std::snprintf(read_txt, sizeof(read_txt), "%lld of %lld", (long long) read_n, (long long) fresh);
    else
        std::snprintf(read_txt, sizeof(read_txt), "%lld", (long long) fresh);
    // the card the read ran on, named only when the request read something: with read_n == 0 the buffer holds the
    // old "read in <ms> ms" part verbatim, so the line is byte-for-byte what it was before the field existed
    char read_ms[64];
    if (read_n > 0)
        std::snprintf(read_ms, sizeof(read_ms), "read on card %d in %.0f ms", read_card(), prompt_ms);
    else
        std::snprintf(read_ms, sizeof(read_ms), "read in %.0f ms", prompt_ms);
    basalt::log::info("basalt serve", "prompt %lld tokens = %lld reused + %s %s (%.1f tok/s), "
                         "%lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld, %zu checkpoints%s",
                 (long long) n, (long long) resume, read_txt, read_ms,
                 prompt_ms > 0 ? 1000.0 * read_n / prompt_ms : 0.0, (long long) produced_n, decode_ms,
                 decode_ms > 0 ? 1000.0 * produced_n / decode_ms : 0.0, (long long) draft_accepted,
                 (long long) draft_offered, runtime_.checks.size(), cancelled ? " (cancelled)" : "");
    report_request(dc);

    return Flow::next;
}

}  // namespace basalt::program::serve
