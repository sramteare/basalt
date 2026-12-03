// src/models/qwen4exp/serve/batch.cpp - the batch slots' rounds on Flash-Next: the shared rounds (batch_round.cpp) over
// the slots' sessions (slot_session.cpp), with the elastic KV and the adaptive tier between rounds.
#include "basalt/core/copy_stream.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/protocol.hpp"
#include "qfn_state.hpp"

namespace basalt::models::qwen4exp::serve {

uint64_t QfnRuntime::row_hash(const basalt::core::Verifier& v, int t) {
    // a card's slot rows are hashed on its worker, card 0's solo rows on the command thread: a thread_local buffer
    // means two card workers never share one (in gpu-mode pool they read their own card's verifier; card 0's pool solo
    // rows run on card 0's worker, decode_lone - the command-thread solo path is the non-pool QfnRequest decode)
    thread_local std::vector<float> buf{};
    buf.resize((size_t) n_vocab);
    if (!v.copy_logits(t, buf.data())) return 0;
    uint64_t h = 1469598103934665603ull;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(buf.data());
    for (size_t i = 0; i < buf.size(); ++i) { h ^= w[i]; h *= 1099511628211ull; }
    return h;
}

// the round's elastic K/V prologue: each active slot of `card` gets its next cells backed ahead of its windows; beside
// a prompt read only from free VRAM, and a slot that needs more than that waits for the read to end.  Card 0 pays for
// its cells with its expert cache's tail; a gpu-mode pool card's slots (EK3) are elastic too, but their grow maps only
// that card's free VRAM (kv.cpp's kv_fit_card1): no shrink and no cache floor - its real refusal is the floor one,
// and the slot's reply ends "length" at the stop block below.  EK10b: on its round worker a shortfall first asks
// the command thread for a park (the slot's park_need1 entry, EK10c: per slot, cleared where the wait ends) and
// the slot waits like card 0's.  The wait marks (kv_wait,
// park_ask_served) are per slot, each card's own slots under its own lock; the rest of card 0's wait machinery
// (wait_log, the ba join, the (L)/(P) marks and the fit's flags) lives under card 0's lock and runs for card 0 only.
// kv_wait takes each active slot's fresh mark for this round (0 or 1); the caller clears its card's other entries.
// A card worker will run this too: the BDONE goes through the protocol writer, under the caller's round lock.
bool QfnRuntime::round_prologue(int card, std::string& e) {
    constexpr int MR = basalt::kernels::kVerifyMaxT;
    if (kv_floor > 0) {
        const bool c0 = card == 0;   // card 0's machinery: the shrink, the park, the prompt read's wait and its flags
        const int64_t wnow = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 Clock::now().time_since_epoch()).count();   // the prologue's timestamp
        // one prologue visit of slot b's wait log (kv_wait_stat.hpp): attribute the time since its previous visit to
        // the reason seen there, and log what the verdict asks: the reason line when the wait starts or turns, the
        // loan/park/other split when it ends.  park_asked/loan_short_b are QfnRuntime members under card 0's lock
        // (the worker's w.mu, the activation/round CardHold on the command thread), read right after kv_fit under
        // it.  A refusal with neither set is (O): no kv_fit path returns false with `e` empty and neither value set
        // (the (L) refusal sets loan_short_b, the ask sets park_asked, everything else sets `e`), so (O) is a guard
        // against a future path being labelled as a prompt read's doing.
        auto wait_log = [this, wnow](int b, bool waiting, bool ends) {
            KvWaitStat& st = kv_wait_log[(size_t) b];
            const KvWaitStat::Reason r = park_asked > 0   ? KvWaitStat::Park
                                        : loan_short_b > 0 ? KvWaitStat::Loan
                                                           : KvWaitStat::Other;
            const KvWaitStat::Verdict v = st.visit(wnow, waiting, r, ends);
            if (v == KvWaitStat::Start) ++kv_wait_started[(size_t) b];   // K8b: a wait begun, counted for good
            switch (v) {                                                 // (make_room's pre-grow log reads the growth)
                case KvWaitStat::Start:
                case KvWaitStat::Turn:
                    if (r == KvWaitStat::Other)
                        basalt::log::info("basalt batch", "slot %d waits for K/V: the grow was refused (other)", b);
                    else
                        basalt::log::info("basalt batch", "slot %d waits for K/V: %s (%lld MiB short)", b,
                                          r == KvWaitStat::Park ? "the command thread is asked to park"
                                                                : "a prompt read beside the slot blocks the shrink",
                                          (long long) ((r == KvWaitStat::Park ? park_asked : loan_short_b) >> 20));
                    break;
                case KvWaitStat::End:
                    basalt::log::info("basalt batch",
                                      "slot %d waited %.1f ms for K/V (loan %.1f + park %.1f + other %.1f)", b,
                                      st.loan_ms + st.park_ms + st.other_ms, st.loan_ms, st.park_ms, st.other_ms);
                    st.reset();
                    break;
                default: break;
            }
        };
        for (int b = 0; b < (int) bs.size(); ++b) {
            if (!bs[(size_t) b].active) continue;
            if (slot_card(b) != card) continue;
            // EK10b: every card's slots get their wait marks fresh for this round (the replica cards' park wait:
            // kv.cpp)
            const bool was_waiting = kv_wait[(size_t) b] != 0;   // waiting already last round: the wait is one
            kv_wait[(size_t) b] = 0;   // fresh for this round: a slot that no longer must wait clears its mark
            if (!was_waiting) park_ask_served[(size_t) b] = -1;   // a fresh wait asks fresh (kv.cpp)
            basalt::core::SessionState& u = c0 ? *bslot_ss[0][(size_t) b] : slot_state(b);
            const int64_t backed = basalt::core::session_kv_cells(u), at = bs[(size_t) b].p;
            if (at + 2 * MR + 64 <= backed) { if (c0) wait_log(b, false, true); continue; }   // enough cells: no wait
                                                                                              // (an old one ended there)
            std::string ke;
            if (c0 && !ov_active && ba_job) { ba_thr.join(); ba_job = false; }   // its copies land before the drain
            // on a card's round worker (6d8) nothing parks: the fit asks the command thread instead (park_want)
            // F2: no shrink while a prompt or encoder loan holds the cache's tail either: the drain would take those slots
            // (a card-1 fit ignores the shrink and park arguments and honours `min_cells` as its partial-fit floor
            // (EK4): kv.cpp routes it to kv_fit_card1 at once)
            const bool fit_ok = kv_fit(u, at + kKvGrowCells, ke, c0 && !ov_active && !card0_loan_out, at + 2 * MR + 64, !on_round_worker, b);
            if (c0 && park_futile && park_asked == 0)   // once per wait: its park was asked, the service gave nothing, going on
                basalt::log::info("basalt batch", "slot %d: the command thread's park gave nothing back; going on without it",
                                  b);
            if (fit_ok) {   // the wait ended: the grow went through
                // EK10c: a replica slot's ask is paid now: its entry clears with the successful fit.  EK10c3: always,
                // not only when kv_wait said "waiting": kv_fit_card1 also asks in the band below
                // (at + 2*MR <= backed < at + 2*MR + 64), where this branch sees no wait - the ask must not be left
                // behind the fit for the next card1_park_service to park for nobody
                if (!c0) park_need1[(size_t) b].store(0, std::memory_order_release);
                if (c0) wait_log(b, false, true);
                continue;
            }
            if (!ke.empty() && (c0 ? kv_short : kv_short_c[(size_t) card].load())) {   // card 0's cache floor, the
                                                                                       // card's own free-VRAM wall
                                                                                       // (its own flag, EK4 + EK11):
                                                                                       // this slot's reply ends
                                                                                       // here
                BSlot& sl = bs[(size_t) b];
                basalt::log::warn("basalt batch", "slot %d stopped at %lld cells: %s", b, (long long) at, ke.c_str());
                for (const std::string& l : gaps.take_lines()) basalt::log::raw_text(l);   // the last gap warning lines first
                if (const std::string sum = gaps.take_request_summary(b); !sum.empty()) basalt::log::raw_text(sum);
                gap_wait_end(b);   // the request ends in a KV wait and judges nothing (its summary is already taken):
                                   // close the wait and drop its times; admission's `sl = BSlot{}` resets them too
                sl.kv_ms = 0; sl.kv_work = 0; sl.kv_idle = 0; sl.kv_between = 0; sl.kv_lock = 0; sl.kv_lent = false;
                basalt::protocol::emit("BDONE %d %lld length %.1f %lld %lld %lld\n", b, (long long) sl.produced,
                                       std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count(),
                                       (long long) sl.drafts_accepted, (long long) sl.drafts_offered, (long long) sl.windows);
                sl.active = false;
                sl.cached = o.prompt_cache > 0;   // its sessions hold sl.ids
                sl.idle_busy = busy_now();
                sl.guard.reset();
                kv_wait[(size_t) b] = 1;   // EK10b: both cards' stops close the wait marks the same way
                park_ask_served[(size_t) b] = -1;   // its wait ended here: the next conversation's asks fresh
                if (!c0) park_need1[(size_t) b].store(0, std::memory_order_release);   // EK10c: its ask ends with it
                if (c0) wait_log(b, false, true);   // its wait ends at the floor: log the split line (card 0's log)
                continue;
            }
            if (!ke.empty()) { e = ke; return false; }   // the caller prints its ERR line, as today
            if (at + 2 * MR > backed) {
                // the silent refusal (= wait): card 0's (L)/(P)/(O), and since EK10b a replica card's park ask too
                // (its
                // real refusals still carry `e` and never come here)
                kv_wait[(size_t) b] = 1;
                // (L), (P) or (O), once per reason per wait (kv_wait_stat.hpp).  Replica cards do not log it: the
                // reason comes from park_asked/loan_short_b, card 0's own-thread fit state (kv.cpp), unsafe to
                // read on this worker, and its wait is only ever the park ask
                if (c0) wait_log(b, true, false);
            } else {
                // the 2 windows are backed although the last grow failed.  A waiting slot decodes nothing, so its
                // `at` stays put and `backed` only grows when a fit succeeds: this branch sees only slots that are
                // not waiting, and the visit can only return Stay.  The call stays so every prologue round visits.
                if (c0) wait_log(b, false, true);
            }
        }
    }
    return true;
}

// card 0's round-end summary: the line next_batch_window prints when this thread ran the windows, or card 0's worker
// prints when it goes idle.  It reads and resets the adaptive tier's counters, but leaves `bt` for the caller.
void QfnRuntime::print_card0_round_summary() {
    if (bt.bt_windows == 0) return;
    const double w = (double) bt.bt_windows, wall = std::chrono::duration<double, std::milli>(Clock::now() - bt_start).count();
    const double L = (double) g.n_layers;
    // card 0's ver.ms_* read here: on the pool path this runs on card 0's worker thread with its w.mu held
    // (the idle summary, pool_cards.cpp card_loop); otherwise on the command thread, safe because solo decoding
    // and the slot rounds never overlap on card 0 (solo holds it over the whole generation, qfn_decode.cpp:481-490)
    basalt::log::info("basalt batch", "%lld windows, avg %.2f rows, run %.2f ms/window (CUDA0 GPU-reach wait %.2f + "
                         "CPU experts %.2f) + commit %.2f + draft %.2f; per layer-window: CPU experts %.2f, VRAM hits "
                         "%.2f, PCIe %.2f; %.1f rows/s over %.0f ms of wall time (admissions included)",
                 (long long) bt.bt_windows, bt.bt_rows / w, bt.bt_run / w, (ver.ms_wait - bt_wait0) / w,
                 (ver.ms_pool - bt_pool0) / w, bt.bt_commit / w, bt.bt_draft / w, (drive.d.multi_misses - bt_miss0) / (w * L),
                 (drive.d.cache_hits - bt_hits0) / (w * L), (drive.d.pcie_experts - bt_pcie0) / (w * L),
                 1000.0 * bt.bt_rows / std::max(wall, 1e-9), wall);
    if (batch_adapt) {
        basalt::log::info("basalt batch adapt", "%lld rounds, %lld swaps queued (%.1f per round), %lld deferred "
                             "(no free RAM place), %.3f ms/window of host time, peer swaps total %lld",
                     (long long) ba_rounds, (long long) ba_swaps,
                     ba_rounds > 0 ? (double) ba_swaps / (double) ba_rounds : 0.0,
                     (long long) ba_noplace, ba_ms / w,
                     (long long) (peer.valid() ? peer.swaps() : 0));
        ba_swaps = ba_rounds = ba_swaps_l = ba_rounds_l = ba_noplace = 0;
        ba_ms = 0;
    }
    if (bt.bt_slotwin > 0)
        basalt::log::info("basalt batch spec", "%.2f tokens/window/slot (%.2f slots/window, %.2f rows/window), "
                             "drafts %lld accepted of %lld, draft %.2f ms/window (%.2f ms/slot-window), %.1f "
                             "tokens/s", (double) bt.bt_tokens / (double) bt.bt_slotwin, (double) bt.bt_slotwin / w,
                     bt.bt_rows / w, (long long) bt.bt_dr_acc, (long long) bt.bt_dr_off, bt.bt_draft / w,
                     bt.bt_draft / (double) bt.bt_slotwin, 1000.0 * (double) bt.bt_tokens / std::max(wall, 1e-9));
    for (size_t k = 0; k <= stages.size(); ++k) {
        // card 0's ver profile read here: under card 0's worker lock on the pool path (print_card0_round_summary,
        // pool_cards.cpp card_loop), otherwise safe because solo decoding and the slot rounds never overlap on
        // card 0 (qfn_decode.cpp:481-490)
        const std::string pr = (k == 0 ? ver : stages[k - 1]->ver).profile_report();
        if (!pr.empty()) basalt::log::raw("basalt batch GPU stages, stage %zu (ms/window):%s\n", k + 1, pr.c_str());
    }
}

// one round of the active slots (the shared rounds): an idle slot is not touched, so it keeps the conversation it holds
bool QfnRuntime::next_batch_window() {
    // every card whose rounds run on this thread takes its elastic K/V prologue here (a worker card's own thread runs
    // its own); the card's slots' wait marks clear first, so every entry this round and the admission paths read is
    // fresh, as the whole-vector reset was
    for (const SlotCard& c : cards)
        if (!card_on_worker(c.card)) {
            for (int b = c.first; b < c.first + c.n; ++b) kv_wait[(size_t) b] = 0;
            std::string pe;
            if (!round_prologue(c.card, pe)) { std::printf("ERR %s\n", pe.c_str()); return false; }
        }
    bool any = false;
    for (int b = 0; b < (int) bs.size(); ++b) any = any || (bs[(size_t) b].active && !slot_on_worker(b) && !kv_wait[(size_t) b]);
    if (!any) return true;
    const bool was_busy = basalt::core::progress().busy.load();
    basalt::core::progress().busy.store(true);
    if (!ov_active) apply_pending(false);
    if (batch_adapt && !ov_active) {
        // the tier follows what all the slots' rows route: a round every --adapt-every windows.  Its steps
        // are taken once their copies are done; the copies out of the RAM tier (which may read the experts
        // file) are queued from a worker thread beside the windows, so no window waits for one.
        const Clock::time_point ta = Clock::now();
        bool ok = true, acted = false;
        ++ba_win;
        if (ba_job && ba_thr.finished()) { ba_thr.join(); ba_job = false; }
        if (!ba_job) {
            if (xq_stage != 0) {
                if (cudaEventQuery(adapt_ev) == cudaSuccess) {
                    const int was = xq_stage;
                    ok = xq_advance(true);
                    if (ok && was == 1 && xq_stage == 2) {
                        ba_thr.run([&] { ver.flush_post_launch(); });
                        ba_job = true;
                    }
                    acted = true;
                }
            } else if (ba_win % o.adapt_every == 0) {
                const int64_t np0 = xq_noplace;
                ok = xq_round();
                ba_swaps += (int64_t) xq.size();
                ba_noplace += xq_noplace - np0;
                ++ba_rounds;
                acted = true;
            }
        }
        std::string perr;
        if (ok && acted && !ver.dm_presync(perr)) basalt::log::warn("basalt serve", "%s", perr.c_str());
        if (!ok) { std::printf("ERR an adaptive refill failed\n"); return false; }
        ba_ms += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
        if (ba_win % 2000 == 0 && ba_win > 0) {   // the swap rate and the hit rate over the last 2000 windows
            const int64_t h = drive.d.cache_hits, m = drive.d.multi_misses;
            basalt::log::info("basalt batch adapt", "window %lld: %lld swaps in %lld rounds, VRAM hits %.2f and CPU "
                                 "experts %.2f per layer-window", (long long) ba_win, (long long) (ba_swaps - ba_swaps_l),
                         (long long) (ba_rounds - ba_rounds_l), (double) (h - ba_h_l) / (2000.0 * g.n_layers),
                         (double) (m - ba_m_l) / (2000.0 * g.n_layers));
            ba_swaps_l = ba_swaps; ba_rounds_l = ba_rounds; ba_h_l = h; ba_m_l = m;
        }
    }
    if (bt.bt_windows == 0) {
        bt_start = Clock::now();
        // card 0's ver.ms_* read without a lock: safe because solo decoding and the slot rounds never overlap on card 0 (qfn_decode.cpp:481-490)
        bt_wait0 = ver.ms_wait; bt_pool0 = ver.ms_pool;
        bt_miss0 = drive.d.multi_misses; bt_hits0 = drive.d.cache_hits; bt_pcie0 = drive.d.pcie_experts;
    }
    bool ok = batch_round();
    std::string ce;
    // a window whose slots all ended leaves its commit to here; a worker card's commit settles on its own thread
    if (ok)
        for (SlotCard& c : cards) {
            if (card_on_worker(c.card)) continue;
            if (!commit_settle(c, ce)) { std::printf("ERR %s\n", ce.c_str()); ok = false; break; }
        }
    basalt::core::progress().busy.store(was_busy);
    if (!ok) return false;
    stats_tick();   // also when a prompt read runs these windows beside it, outside the command loop
    if (!batch_on_here() && !card_on_worker(0) && bt.bt_windows > 0) {
        print_card0_round_summary();
        // gpu-mode pool: one more line per replica card, from its own counters (card 0's is the line above; a worker
        // card's own thread prints its line)
        for (size_t ci = 1; ci < cards.size() && !card_on_worker((int) ci); ++ci) {
            const SlotCard& pc = cards[ci];
            const BatchTimes& t = *pc.times;
            if (t.bt_windows == 0) continue;
            print_pool_replica_summary(pc.dev, t);
        }
        for (int c = 1; c < card_count(); ++c) {   // gpu-mode pool: how long this thread held each replica card's worker lock
            const std::string hr = card_hold_report(c);
            if (!hr.empty()) basalt::log::info("basalt batch", "%s", hr.c_str());
        }
        bt.reset();
        // a worker card writes its counters on its own thread: its idle summary is what resets them
        for (size_t k = 0; k < pool_cards.size(); ++k)
            if (!card_on_worker((int) k + 1)) pool_cards[k]->times.reset();   // pool_cards[k] is card k + 1's state
    }
    return true;
}

// One window of the slots' segments on the verifier: segment i is reqs[i] in slot ss[i]'s state.  The last window's
// commit lands first; each row's pick goes to win_out.
bool QfnRuntime::slot_windows(QfnSlotSession* const* ss, const basalt::model::DecodeRequest* reqs, int n, std::string& e) {
    constexpr int MR = basalt::kernels::kVerifyMaxT;
    int slots[MR] = {}, lens[MR] = {};
    int64_t pos[MR] = {};
    int32_t tok[MR] = {};
    int R = 0, pen_h = 0;
    if (n < 1 || n > MR) { e = "a batch window of " + std::to_string(n) + " segments"; return false; }
    SlotCard& c = ss[0]->card();   // the window's card: one call at a time per card, its segments are its slots
    if (!commit_settle(c, e)) return false;   // its own card's last commit: a window's segments are all one card's
    for (int i = 0; i < n; ++i) {
        if (ss[i]->c_ != ss[0]->c_) { e = "a batch window of slots of two cards"; return false; }
        const basalt::model::DecodeRequest& r = reqs[i];
        if (r.n_tokens < 1 || R + r.n_tokens > MR) { e = "a batch window of more than " + std::to_string(MR) + " rows"; return false; }
        QfnSlotSession& s = *ss[i];
        slots[i] = s.j_;
        lens[i] = r.n_tokens;
        pos[i] = r.pos;
        s.r0_ = R;
        s.rows_ = r.n_tokens;
        s.pos0_ = r.pos;
        s.own_ = r.drawn_drafts;
        if (s.solo_last_) ++c.times->bt_to_batch;   // this segment's last window was its solo one: a solo->batch switch
        s.solo_last_ = false;   // a batch window clears its segments' solo marker: the next commit and resample are batch ones
        std::copy(r.tokens, r.tokens + r.n_tokens, tok + R);
        R += r.n_tokens;
        if (r.history != nullptr) pen_h = std::max(pen_h, r.history_len);
    }
    if (pen_h > 0 && !stage_penalties(c, ss, reqs, n, pen_h, e)) return false;
    c.ver->set_batch_history(pen_h > 0 ? *c.d_hist : nullptr, pen_h);
    c.drive->d.layers = 0;
    c.drive->d.experts = 0;
    c.drive->d.failed = false;
    const Clock::time_point w0 = Clock::now();
    if (!c.ver->run_slot_segs(slots, lens, n, tok, pos, *c.pool_fn, *c.pool_user, c.win_out, e) || c.drive->d.failed) {
        if (c.drive->d.failed && c.drive->d.fail) e = c.drive->d.fail;
        return false;
    }
    *c.win_rows = R;
    *c.win_segs = n;
    c.times->bt_run += std::chrono::duration<double, std::milli>(Clock::now() - w0).count();
    ++c.times->bt_windows;
    c.times->bt_rows += R;
    return true;
}

// The penalty histories of the window's segments, one row of pen_h per window row: a segment's rows as its window gave
// them, -1 in front (the sampler reads only a row's last penalty_last_n); a window without penalties never calls this.
// Segment i sits at its session's r0_ (set before the call), its history (if any) right-aligned in the row.  One call
// per card per window; the solo path calls it for its one segment with the same row layout.
bool QfnRuntime::stage_penalties(SlotCard& c, QfnSlotSession* const* ss, const basalt::model::DecodeRequest* reqs, int n,
                                 int pen_h, std::string& e) {
    for (int i = 0; i < n; ++i) {
        const basalt::model::DecodeRequest& r = reqs[i];
        const int hl = r.history != nullptr ? r.history_len : 0;
        for (int j = 0; j < r.n_tokens; ++j) {
            int32_t* row = c.hist_stage->data() + (size_t) (ss[i]->r0_ + j) * (size_t) pen_h;
            std::fill(row, row + (pen_h - hl), -1);
            if (hl > 0) std::copy(r.history + (size_t) j * hl, r.history + (size_t) (j + 1) * hl, row + (pen_h - hl));
        }
    }
    int rows = 0;
    for (int i = 0; i < n; ++i) rows += reqs[i].n_tokens;
    const basalt::core::OnDevice on_h(*c.hist_dev);
    const size_t bytes = (size_t) rows * (size_t) pen_h * sizeof(int32_t);
    const cudaStream_t hs = basalt::core::thread_copy_stream();
    cudaError_t up = cudaSuccess;
    if (hs != nullptr) {
        // hist_stage is a pageable std::vector: the async copy is staged through the runtime's pinned buffer
        up = cudaMemcpyAsync(*c.d_hist, c.hist_stage->data(), bytes, cudaMemcpyHostToDevice, hs);
        if (up == cudaSuccess) up = cudaStreamSynchronize(hs);   // the windows read *c.d_hist on other streams: the host wait lands the bytes
    } else {
        up = basalt::core::device_copy(*c.d_hist, c.hist_stage->data(), bytes, cudaMemcpyHostToDevice);
    }
    if (up != cudaSuccess) {
        e = "batch: the penalty histories could not be staged";
        return false;
    }
    return true;
}

// One card's last window's commit, when it ran beside the drafts, lands (once).
bool QfnRuntime::commit_settle(SlotCard& c, std::string& e) {
    if (!*c.commit_open) return true;
    *c.commit_open = false;
    const Clock::time_point c0 = Clock::now();
    const bool ok = c.ver->commit_slots_end(e);
    c.times->bt_commit += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    return ok;
}

// Every card's last window's commit lands, in cards order.
bool QfnRuntime::commit_settle(std::string& e) {
    for (SlotCard& c : cards)
        if (!commit_settle(c, e)) return false;
    return true;
}

int QfnRuntime::init_batch() {
    // gpu-mode pool: every card's slots (o.batch stays the slots per card)
    bs = std::vector<BSlot>((size_t) std::max(o.batch, 0) * (pool_mode ? replicas.size() + 1 : 1));
    slot_sampling.assign(bs.size(), basalt::kernels::SamplerParams{});
    // card 0's slot side: the runtime's own verifier, drafter and dispatch, its last window's state and the slots'
    // sessions.  Runs after init_verify (init_after_input follows init_before_input), so these objects exist and sit at
    // their final addresses; d_hist is a pointer member, so the card holds its address, not its value.
    cards.clear();
    cards.push_back(SlotCard{});
    SlotCard& c0 = cards.back();
    c0.card = 0;
    c0.dev = 0;
    c0.first = 0;
    c0.n = pool_mode ? o.batch : (int) bs.size();   // gpu-mode pool: card 0 holds its own o.batch slots
    c0.ver = &ver;
    c0.shared = &slot_shared;
    c0.mtp = &mtp;
    c0.drive = &drive;
    c0.pool_fn = &win_pool_fn;
    c0.pool_user = &win_pool_user;
    c0.states.resize((size_t) c0.n);
    for (size_t j = 0; j < (size_t) c0.n; ++j) c0.states[j] = bslot_ss[0][j].get();
    c0.win_out = win_out;
    c0.win_rows = &win_rows;
    c0.win_segs = &win_segs;
    c0.commit_open = &commit_open;
    c0.d_hist = &d_hist;
    c0.hist_stage = &hist_stage;
    c0.hist_dev = &hist_dev;
    c0.times = &bt;
    c0.home = &ss;   // card 0's home; pool_solo=1 may bind its windows to `c0_views`
    c0.views = c0_views.empty() ? nullptr : c0_views.data();
    c0.solo_ready = !c0_views.empty();
    // gpu-mode pool: each replica's slot side: its verifier, drafter and dispatch, its last window's state (held in
    // `pool_cards`, whose elements never move) and its own slot sessions.  Runs after init_pool_cards.
    if (pool_mode && o.batch > 0)
        for (size_t ci = 0; ci < replicas.size(); ++ci) {
            engine_local::Replica& r = *replicas[ci];
            const int c = (int) ci + 1;
            PoolCardState& ps = *pool_cards[ci];
            cards.push_back(SlotCard{});
            SlotCard& cc = cards.back();
            cc.card = c;
            cc.dev = r.st.dev;
            cc.first = c * o.batch;
            cc.n = o.batch;
            cc.ver = &r.st.ver;
            cc.shared = &r.shared;
            cc.mtp = &r.mtp;
            cc.drive = &r.drive;
            cc.main_ss = &r.st.ss;
            cc.pool_fn = &ps.pool_fn;
            cc.pool_user = &ps.pool_user;
            cc.states.resize(r.slot_ss.size());
            for (size_t j = 0; j < r.slot_ss.size(); ++j) cc.states[j] = r.slot_ss[j].get();
            cc.win_out = ps.win_out;
            cc.win_rows = &ps.win_rows;
            cc.win_segs = &ps.win_segs;
            cc.commit_open = &ps.commit_open;
            cc.d_hist = &ps.d_hist;
            cc.hist_stage = &ps.hist_stage;
            cc.hist_dev = &ps.hist_dev;
            cc.times = &ps.times;
            cc.home = &r.st.ss;
            cc.views = ps.views.empty() ? nullptr : ps.views.data();   // pool_solo: filled by init_pool_cards, which runs before init_batch
            cc.solo_ready = !ps.views.empty();
        }
    slot_card_of.assign(bs.size(), 0);
    slot_ss.clear();
    // gpu-mode pool: engine slot b is card b / o.batch's local slot b % o.batch
    for (int b = 0; b < (int) bs.size(); ++b) {
        if (pool_mode) slot_card_of[(size_t) b] = b / o.batch;
        slot_ss.push_back(std::make_unique<QfnSlotSession>(*this, b, slot_card_of[(size_t) b], pool_mode ? b % o.batch : b));
    }
    kv_wait.assign(bs.size(), 0);
    park_ask_served.assign(bs.size(), -1);
    park_ask_at1.assign(bs.size(), 0);   // EK10b3: the card-1 wait's first-ask time, same per-slot sizing
    // EK10c: the replica cards' per-slot park asks (kv_fit_card1 raises its slot's entry, card1_park_service serves
    // the served card's max over its slots): atomics - the slot's card worker writes its own, the command thread
    // reads them all
    park_need1 = std::make_unique<std::atomic<int64_t>[]>(bs.size());
    for (size_t b = 0; b < bs.size(); ++b) park_need1[b].store(0, std::memory_order_relaxed);
    // EK11: the K/V refusal flag and each card's park service result/count are per card (indexed by card, entry 0
    // unused: card 0 has kv_short and park_last_given/park_served): a card's worker and the service that serves it
    // use that card's entries only, so two replica cards never share a flag or a counter under different locks
    kv_short_c = std::make_unique<std::atomic<bool>[]>(replicas.size() + 1);
    park_last_given_c = std::make_unique<std::atomic<int64_t>[]>(replicas.size() + 1);
    park_served_c = std::make_unique<std::atomic<int64_t>[]>(replicas.size() + 1);
    for (size_t c = 0; c <= replicas.size(); ++c) {
        kv_short_c[c].store(false, std::memory_order_relaxed);
        park_last_given_c[c].store(0, std::memory_order_relaxed);
        park_served_c[c].store(0, std::memory_order_relaxed);
    }
    kv_wait_log.assign(bs.size(), KvWaitStat{});
    kv_wait_started.assign(bs.size(), 0);
    commit_open = false;
    // the real MTP drafts in the batch windows (a draft K/V per slot); the scripted test drive keeps its own
    batch_spec = mtp_on && mtp.main_store() > 0 && o.batch > 0;
    S_all = S;
    bpolicy.emplace(S, 0.03, false);   // the lookup-or-MTP choice, costs per row
    // gpu-mode pool: each card its own draft policy (its rounds write it); card 0's is the runtime's `bpolicy`
    cards[0].policy = &*bpolicy;
    for (size_t ci = 0; ci < pool_cards.size(); ++ci) {
        pool_cards[ci]->policy.emplace(S, 0.03, false);
        cards[ci + 1].policy = &*pool_cards[ci]->policy;
    }
    bt.reset();
    // concur9_logit_hash: a hash of the head logits of every accepted row, on stderr (solo and batch alike); row_hash
    // reads the verifier of the row's own card, so gpu-mode pool is correct too (each card worker hashes its own card)
    logit_hash = basalt::core::exp_flag("concur9_logit_hash", 0) != 0;

    // adaptive tier rounds in the batch windows (routing counts from every row of every slot)
    batch_adapt = adapt_fast && !drive.d.usage.empty();
    ba_win = 0;
    ba_swaps = 0;
    ba_rounds = 0;
    ba_swaps_l = 0;
    ba_rounds_l = 0;
    ba_h_l = 0;
    ba_m_l = 0;
    ba_noplace = 0;
    ba_ms = 0;
    ba_job = false;
    // timing of the batch windows since the slots were last all idle (one stderr line then)
    for (std::unique_ptr<PoolCardState>& pc : pool_cards) pc->times.reset();
    bt_wait0 = 0;
    bt_pool0 = 0;
    bt_miss0 = 0;
    bt_hits0 = 0;
    bt_pcie0 = 0;
    bt_start = Clock::now();
    admit_slot = -1;               ///< the slot the request being read will continue in (BGEN)
    solo_slot = -1;                ///< SGEN: the slot a solo request runs in, on that slot's own state
    admit_max_new = 0;

    // a prompt read on its own thread beside the slots' windows: the tier stays as it is meanwhile
    ov_active = false;
    ov_post_done = false;
    // gpu-mode pool: may each replica card's worker run?  When all of them may, both hazards are closed here: the
    // adaptive tier stops (with every expert resident it has nothing to move) and each replica's verifier loses its
    // CPU warm-up (it would otherwise drive the one shared pool while idle).  Nothing starts a thread yet.
    // pool_worker_gate still answers for the pool as a whole (its one-replica limit is a separate feature), so all
    // replica cards pass or none does; card 0's worker runs only when every replica card's does, as before.
    if (pool_mode) {
        bool workers_ok = !replicas.empty();
        for (size_t ci = 0; ci < replicas.size(); ++ci) {
            std::string why;
            workers[ci + 1].ok = pool_worker_gate(why);
            workers_ok = workers_ok && workers[ci + 1].ok;
            if (workers[ci + 1].ok) {
                replicas[ci]->st.ver.set_cpu_warm(nullptr, nullptr);
                basalt::log::info("basalt serve", "pool: CUDA%d worker on (every expert resident on CUDA0 and CUDA%d; "
                                     "adaptive tier and CUDA%d CPU warm-up off)",
                                     replicas[ci]->st.dev, replicas[ci]->st.dev, replicas[ci]->st.dev);
            } else
                basalt::log::info("basalt serve", "pool: CUDA%d worker off: %s", replicas[ci]->st.dev, why.c_str());
        }
        if (workers_ok) batch_adapt = false;
        if (workers_ok && basalt::core::exp_flag("pool_worker0", 1) != 0) {
            workers[0].ok = true;
            ver.set_cpu_warm(nullptr, nullptr);
            basalt::log::info("basalt serve", "pool: card 0 worker on (CUDA0 CPU warm-up off)");
        } else {
            workers[0].ok = false;
            const char* why0 = workers_ok ? "turned off (--exp pool_worker0=0)" : "a replica card's worker is off";
            basalt::log::info("basalt serve", "pool: card 0 worker off: %s", why0);
        }
    }
    // pool_solo=1: name once at start-up the card conditions lone_solo (serve/slot_session.cpp:73) would miss;
    // card 0's skipped capture is already logged where it happens (serve/verify.cpp:222-226). Nothing on when all hold.
    if (pool_mode && basalt::core::exp_flag("pool_solo", 0) >= 1)
        for (const SlotCard& c : cards) {
            const char* why = c.views == nullptr || !c.solo_ready ? "views not captured"
                              : !batch_spec ? "batch_spec off" : nullptr;
            if (why != nullptr)
                basalt::log::info("basalt serve", "pool: CUDA%d: pool_solo: the solo path cannot run on this card (%s)",
                                  c.dev, why);
        }
    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
