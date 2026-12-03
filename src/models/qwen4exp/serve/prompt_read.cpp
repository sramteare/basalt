// src/models/qwen4exp/serve/prompt_read.cpp - request prompt_read operations.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/prefill/chunk_plan.hpp"
#include "qfn_request.hpp"
#include "read_card.hpp"

#include <algorithm>
#include <vector>

namespace basalt::models::qwen4exp::serve {

namespace {
/// EK11b (review F7): the steady-clock ms a prompt-read run stamps into `read_run_started_ms` when its `sp->run`
/// starts (0 while none is in progress marks the end): the same clock form as kv.cpp's park-wait bound
int64_t run_started_ms() {
    return (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
}
}  // namespace

// Card 0 or not: a raw `BSTOP <target>` that lands while its slot's admission read is running sets bs[target].stop
// here, and nothing ends the slot on it: when the read finishes, BADM's admission takes a fresh slot (`sl = BSlot{}`,
// request_finish.cpp:159) and the flag is gone.  The server never sends one mid-read: its consumer only sends BSTOP
// in the slot phase, after BADM is consumed - the admit-phase finally drains to BADM first (process.py:1804-1805).
int QfnRequest::drain_stops_and_yield(int* stops) {
    int ys = -1;
    int n_stop = 0;   // the BSTOP lines this drain took
    std::lock_guard<std::mutex> lk(runtime_.in_mu);
    for (auto it = runtime_.in_lines.begin(); it != runtime_.in_lines.end();) {
        if (it->rfind("BSTOP ", 0) == 0) {
            ++n_stop;
            const int b = std::atoi(it->c_str() + 6);
            if (b >= 0 && b < (int) runtime_.bs.size()) runtime_.bs[(size_t) b].stop = true;
            it = runtime_.in_lines.erase(it);
        } else if (it->rfind("BYIELD ", 0) == 0) {
            ys = std::atoi(it->c_str() + 7);
            it = runtime_.in_lines.erase(it);
        } else {
            ++it;
        }
    }
    if (stops != nullptr) *stops = n_stop;
    return ys;
}

// FX6: the run loop shared by the two prompt reads that run while another card's slots decode.  The part is read in
// whole Prefill chunks of the grid lend() set (the same grid one run would use, so the results stay bit-identical):
// the runs go over chunk_list/group_runs, the head lend() set is restored after the loop and never re-applied
// inside it, the CPU pool is lent per run as lend_cpu_pool allows (for a read on card 0 that is the base condition,
// what the single-run branch does today), and read_run_started_ms marks every run (EK11b, kv.cpp: the replica
// slots' park waits continue while a run is in progress and end at the boundaries, where the service runs).
// `other_active()` is re-checked before every run: once the other card has no active slot the rest is read in one
// run.  `boundary(run, run_q, q, run_ms, last)` runs after every run: after the last one (last: the boundary only
// logs) and at each boundary between runs (the park service).
bool QfnRequest::read_runs(int64_t a0, int64_t b0, std::string& e, int64_t step, bool base_lend_pool,
                           const std::function<bool()>& other_active,
                           const std::function<void(int, int64_t, int64_t, double, bool)>& boundary) {
    const int64_t grid_chunk = std::max<int64_t>(rc_->sp->chunk(), 1);
    const std::vector<int64_t> chunks = basalt::prefill::chunk_list(b0 - a0, grid_chunk, read_head_);
    const std::vector<int64_t> runs = group_runs(chunks, step);
    // The Prefill restarts its chunk grid at every run: the first run keeps the head lend() set; every later run
    // starts on a boundary of the original grid and must not re-apply it.
    struct HeadRestore {
        basalt::prefill::Prefill* sp;
        int64_t head;
        HeadRestore(basalt::prefill::Prefill* s, int64_t h) : sp(s), head(h) {}
        ~HeadRestore() { sp->set_head_chunk(head); }
    } head_restore(rc_->sp, read_head_);
    size_t run_i = 0;
    int run_no = 0;   // the run index of the boundary log lines, from 0
    bool first_run = true;
    for (int64_t q = a0; q < b0;) {
        const bool other = other_active();
        const int64_t r = run_i >= runs.size() || !other ? b0 : q + runs[run_i++];
        if (!first_run) rc_->sp->set_head_chunk(0);
        first_run = false;
        const bool lend_pool = lend_cpu_pool(base_lend_pool, rc_->card, other);
        if (lend_pool) {
            rc_->sp->set_cpu_pool(&runtime_.pool);
            rc_->sp->set_cpu_share(runtime_.o.prefill_cpu_share);
        }
        rc_->sp->set_ple_warm(ids.data(), q, r, n - 1);
        const int this_run = run_no++;
        const auto t_run = Clock::now();   // steady_clock (state.hpp:66), the form of the ty/jm timings below
        runtime_.read_run_started_ms.store(run_started_ms(), std::memory_order_relaxed);   // EK11b (kv.cpp)
        const bool ok = rc_->sp->run(ids.data() + q, r - q, q, e);
        const double run_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_run).count();
        runtime_.read_run_started_ms.store(0, std::memory_order_relaxed);   // EK11b: the run is over
        if (lend_pool) rc_->sp->set_cpu_pool(nullptr);
        if (!ok) return false;
        const int64_t run_q = q;
        q = r;
        boundary(this_run, run_q, q, run_ms, q >= b0);
        if (q >= b0) break;
    }
    return true;
}

bool QfnRequest::read_part(int64_t a0, int64_t b0, std::string& e) {
    // A7c: card 0 decodes on its worker while this thread reads another card, so this branch serves card 0's queued
    // BSTOP and BYIELD lines and its park asks at whole-chunk boundaries.  It is taken for every read on another
    // card; when card 0 is idle the rest is read in one run.  The pool is lent per run only while no card-0 slot
    // decodes.  A reader thread per card (a later phase) is the real fix; this is the interim.  A stop or park that
    // is queued when a run has begun waits up to one run: whole Prefill chunks totalling at least `card1_read_chunk`
    // (group_runs takes the fewest whole chunks reaching it), so with the grid chunk at 16384 and the 8192 default
    // every run is one chunk (16-20k tokens, 2.0-2.4 s measured).
    if (rc_->card != 0 && runtime_.o.batch > 0 && runtime_.stages.empty() && !beside_) {
        static const int64_t step = (int64_t) basalt::core::exp_flag("card1_read_chunk", 8192);
        const bool base_lend_pool = runtime_.o.batch > 0 && !runtime_.multi_gpu && !runtime_.o.no_pool;
        return read_runs(a0, b0, e, step, base_lend_pool,
                         // Card 0 slots cannot become active during the read: only this thread admits them, at BADM
                         // (request_finish.cpp:166 sets bs[b].active; slots.cpp:307 and :549 say a false active
                         // stays false).
                         [&] { return runtime_.card_slot_active(0); },
                         [&](int this_run, int64_t run_q, int64_t q, double run_ms, bool last) {
                             if (last) {
                                 basalt::log::info("basalt batch",
                                                   "card1 read run %d: tokens %lld..%lld in %.1f ms (last)", this_run,
                                                   (long long) run_q, (long long) q, run_ms);
                                 return;
                             }
                             int stops = 0;
                             const int ys = drain_stops_and_yield(&stops);
                             if (ys >= 0) {
                                 basalt::log::info("basalt batch", "BYIELD %d not taken at %lld of %lld (a read on "
                                                   "CUDA%d does not give way)", ys, (long long) q, (long long) n,
                                                   rc_->card);
                             }
                             // Only this thread runs card0_park_service (conversation.cpp:446-450), and a service
                             // that ran wrote park_last_given before the release bump of park_served
                             // (conversation.cpp:472-473): an advanced park_served means this call's service gave
                             // park_last_given back, else nothing ran and it gave 0.  "park gave" is in BYTES, as
                             // park_idle counts them (given += the unmapped bytes, conversation.cpp:428; the
                             // service's own line converts, `given >> 20` MiB, :478-479), and NEGATIVE on a park
                             // error (park_idle's error return -1, conversation.cpp:425, stored as `given` at :472).
                             const int64_t served0 = runtime_.park_served.load(std::memory_order_acquire);
                             runtime_.card0_park_service();
                             const int64_t gave = runtime_.park_served.load(std::memory_order_acquire) > served0
                                                      ? runtime_.park_last_given.load(std::memory_order_acquire) : 0;
                             basalt::log::info("basalt batch",
                                               "card1 read run %d: tokens %lld..%lld in %.1f ms; stops served %d, "
                                               "park gave %lld",
                                               this_run, (long long) run_q, (long long) q, run_ms, stops,
                                               (long long) gave);
                         });
    }
    // (a layer split reads its stages as a pipeline over one run's chunks, and always exclusively: a read beside
    // decoding slots evicts experts at every boundary, so on a split a read owns the cards and the windows wait)
    // lend() decides whether the part is read beside the decoding slots; one it does not share the card with reads
    // alone, with the CPU pool free
    if (runtime_.o.batch <= 0 || !runtime_.stages.empty() || !beside_) {
        // FX6: while only a replica card's slots decode (on that card's worker) a read on card 0 is not "beside",
        // and this single run served nothing for the replica cards' park asks: a slot short of VRAM waited the
        // whole read past card1_park_wait_ms and its reply ended "length" (kv.cpp).  Then the part goes through
        // the run loop the read on a replica card uses - the same chunk grid, whole grid chunks per run, the same
        // head and CPU pool handling - and the replica cards' asks are served at the boundaries between the runs.
        // Only card1_park_service, which serves every replica card (conversation.cpp:510), never
        // card0_park_service: the read's thread runs card 0's windows whose prologue parks card 0's own asks where
        // it stands (EK10b2's rule, the overlapped read below).  No card hold is held here: this runs on the command
        // thread between commands (prompt_begin's CardHold is long out of scope), and card1_park_service takes each
        // replica card's hold itself (conversation.cpp:510).
        const auto replica_decoding = [&] {
            for (int c = 1; c < runtime_.card_count(); ++c)
                if (runtime_.card_on_worker(c) && runtime_.card_slot_active(c)) return true;
            return false;
        };
        if (rc_->card == 0 && runtime_.o.batch > 0 && runtime_.stages.empty() && replica_decoding()) {
            static const int64_t step = (int64_t) basalt::core::exp_flag("card1_read_chunk", 8192);
            const bool base_lend_pool = runtime_.o.batch > 0 && !runtime_.multi_gpu && !runtime_.o.no_pool;
            return read_runs(a0, b0, e, step, base_lend_pool, replica_decoding,
                             [&](int this_run, int64_t run_q, int64_t q, double run_ms, bool last) {
                                 if (!last) runtime_.card1_park_service();
                                 basalt::log::info("basalt batch",
                                                   "card0 read run %d: tokens %lld..%lld in %.1f ms%s", this_run,
                                                   (long long) run_q, (long long) q, run_ms, last ? " (last)" : "");
                             });
        }
        // no window runs meanwhile, so the CPU pool is free: it takes its share of the streamed experts
        const bool lend_pool = runtime_.o.batch > 0 && !runtime_.multi_gpu && !runtime_.o.no_pool;
        if (lend_pool) { rc_->sp->set_cpu_pool(&runtime_.pool); rc_->sp->set_cpu_share(runtime_.o.prefill_cpu_share); }
        runtime_.read_run_started_ms.store(run_started_ms(), std::memory_order_relaxed);   // EK11b (kv.cpp)
        const bool ok = rc_->sp->run(ids.data() + a0, b0 - a0, a0, e);
        runtime_.read_run_started_ms.store(0, std::memory_order_relaxed);   // EK11b: the run is over
        if (lend_pool) rc_->sp->set_cpu_pool(nullptr);
        return ok;
    }
    if (runtime_.read_beside(*rc_) && runtime_.stages.empty()) {
        // the whole range is read on a side thread, in the prompt path's own chunks, while this thread keeps
        // running the slots' windows; the work that touches the draft layer or the output runs here, between
        // two windows, when the prompt path asks for it
        if (beside_predrain(rc_->card)) {
            // card 0's cache and residency: the drains before the overlapped read take the loan's slots away and
            // upload the table; the scope ends before the side thread and the windows loop.  A read on another card
            // skips them (read_card.hpp): that card's worker runs only with every expert resident on both cards
            // (pool_cards.cpp pool_worker_gate), so there is no tier to drain,
            // and these drains would take card 0's lock for
            // nothing while its slots decode (A8b).
            const basalt::program::serve::CardHold hold(runtime_, 0);
            if (!runtime_.xq_drain()) { e = "an adaptive refill failed"; return false; }
            runtime_.apply_pending(true);
        }
        struct Mail {
            std::mutex mu;
            std::condition_variable cv;
            std::function<void()> job;
            bool job_done = false, fin = false;
        } mail;
        std::atomic<bool> abort_read{false};
        bool ok = false;
        std::string terr;
        int yield_req = -1;                 // a BYIELD <slot> not acted on yet
        int64_t yield_q = -1;               // the chunk boundary the read stopped at, to give way
        int yield_slot = -1;
        auto orig_chunk = rc_->sp->on_chunk;
        auto orig_stop = rc_->sp->should_stop;
        static const bool round_trace = basalt::core::exp_flag("round_trace", 0) == 1;   // the round trace (off by default)
        static const bool round_trace_all = basalt::core::exp_flag("round_trace_all", 0) == 1;   // the line for every round (on by itself)
        static const bool rt_on = round_trace || round_trace_all;   // rtrace: the read's place goes to card 0's rounds with either flag on
        rc_->sp->on_chunk = [&](const float* R_rows, int64_t T, int64_t p0, std::string& ce) -> bool {
            if (rt_on) {   // this thread runs sp.run: tell card 0's rounds where the read has got to
                runtime_.ov_read_pos.store(p0 + T, std::memory_order_relaxed);
                runtime_.ov_read_chunk.store(rc_->sp->chunk(), std::memory_order_relaxed);
            }
            bool r = false;
            std::unique_lock<std::mutex> lk(mail.mu);
            mail.job = [&] {
                r = orig_chunk ? orig_chunk(R_rows, T, p0, ce) : true;
                if (!r || yield_req < 0) return;
                // a shorter request waits: the read stops after this chunk (the draft layer has it) when the
                // slot can take what was read, or goes on
                const int ys = yield_req;
                yield_req = -1;
                if (!beside_take_byield(rc_->card)) {   // A7c's rule, kept by A8b: the park below runs through paths
                                                        // written for card 0's K/V (refill, the own free, park_read
                                                        // with its copy_to_slot and bslot_ss[0]) - a read on another
                                                        // card does not stop here: yield_q and abort_read stay unset
                    basalt::log::info("basalt batch", "BYIELD %d not taken at %lld of %lld (a read on CUDA%d does not "
                                      "give way)", ys, (long long) (p0 + T), (long long) n, rc_->card);
                    return;
                }
                if (can_yield(p0 + T, b0, ys, true)) {
                    yield_q = p0 + T;
                    yield_slot = ys;
                    abort_read.store(true);
                } else {
                    basalt::log::info("basalt batch", "BYIELD %d not taken at %lld of %lld", ys,
                                 (long long) (p0 + T), (long long) n);
                }
            };
            mail.job_done = false;
            mail.cv.wait(lk, [&] { return mail.job_done; });
            return r;
        };
        rc_->sp->should_stop = [&] { return abort_read.load() || (orig_stop && orig_stop()); };
        if (rt_on) {   // rtrace: fresh place for this read (off: nothing written)
            runtime_.ov_read_pos.store(-1, std::memory_order_relaxed);
            runtime_.ov_read_chunk.store(0, std::memory_order_relaxed);
        }
        *rc_->ov_active = true;
        runtime_.ov_ckpts_skipped = 0;   // this read counts its own skips (the on_chunk lambda, conversation.cpp)
        std::thread th([&] {
            const basalt::core::OnDevice on(rc_->dev);
            runtime_.read_run_started_ms.store(run_started_ms(), std::memory_order_relaxed);   // EK11b (kv.cpp)
            ok = rc_->sp->run(ids.data() + a0, b0 - a0, a0, terr);
            runtime_.read_run_started_ms.store(0, std::memory_order_relaxed);   // EK11b: the run is over
            if (ok && runtime_.ov_post) {   // (the checkpoint's copy to the host beside the windows)
                ok = runtime_.ov_post();
                runtime_.ov_post_done = ok;
                if (!ok) terr = "saving a conversation checkpoint failed" + runtime_.ckpt_why;
            }
            std::lock_guard<std::mutex> lk(mail.mu);
            mail.fin = true;
            mail.cv.notify_all();
        });
        bool fatal = false;
        int64_t ov_jobs = 0, ov_wins = 0;
        double ov_job_ms = 0, ov_job_max = 0, ov_win_ms = 0, ov_win_max = 0;
        int ov_parks = 0;        // A8b: the card 0 park services this read ran that gave VRAM back
        int64_t ov_park_bytes = 0;
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(mail.mu);
                if (mail.job && !mail.job_done) job = mail.job;
                else if (mail.fin) break;
            }
            if (job) {
                // the reading card's lock is taken inside orig_chunk: chunk_draft around the drafter call and
                // chunk_ckpt around checkpoint_at (install_read_hooks holds rc->card, conversation.cpp:605, :612);
                // the side thread's sp.run stays unlocked, as it ran beside the windows before
                const auto tj = Clock::now();
                job();
                const double jm = std::chrono::duration<double, std::milli>(Clock::now() - tj).count();
                ++ov_jobs; ov_job_ms += jm; ov_job_max = std::max(ov_job_max, jm);
                std::lock_guard<std::mutex> lk(mail.mu);
                mail.job = nullptr;
                mail.job_done = true;
                mail.cv.notify_all();
                continue;
            }
            {   // a BSTOP that came meanwhile ends its slot at its next window; a BYIELD is for this read
                std::lock_guard<std::mutex> lk(runtime_.in_mu);
                for (auto it = runtime_.in_lines.begin(); it != runtime_.in_lines.end();) {
                    if (it->rfind("BSTOP ", 0) == 0) {
                        const int b = std::atoi(it->c_str() + 6);
                        if (b >= 0 && b < (int) runtime_.bs.size()) runtime_.bs[(size_t) b].stop = true;
                        it = runtime_.in_lines.erase(it);
                    } else if (it->rfind("BYIELD ", 0) == 0) {
                        yield_req = std::atoi(it->c_str() + 7);
                        it = runtime_.in_lines.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            if (beside_park_service(rc_->card)) {
                // A8b: a read on another card never returns to dispatch (commands.cpp:160-162, :208), the only other
                // place that serves card 0's park asks (conversation.cpp:451-484), so its slots would wait for the
                // whole read.  No card hold is held here: the chunk job above took the reading card's lock inside
                // orig_chunk and gave it back before the continue.  A service that ran wrote park_last_given before
                // the release bump of park_served (conversation.cpp:472-473), so an advanced count means this call
                // gave that many bytes back - NEGATIVE on a park error (park_idle's -1, :425, stored at :472), which
                // does not count as a park given.
                const int64_t served0 = runtime_.park_served.load(std::memory_order_acquire);
                runtime_.card0_park_service();
                const int64_t gave = runtime_.park_served.load(std::memory_order_acquire) > served0
                                         ? runtime_.park_last_given.load(std::memory_order_acquire) : 0;
                if (gave > 0) { ++ov_parks; ov_park_bytes += gave; }
            } else if (rc_->card == 0) {   // EK10b2: a read on card 0 never returns to dispatch either, and no card
                                           // hold is held here (the chunk job above gave the reading card's lock
                                           // back): the replica cards' waiting slots are served at this boundary
                                           // too.  Card
                                           // 0's own asks keep their prologue - the window below parks where it
                                           // stands - so only card1_park_service runs here, never card0_park_service.
                runtime_.card1_park_service();
            }
            if (!fatal && runtime_.batch_on_here()) {
                const auto tw = Clock::now();
                if (!runtime_.next_batch_window()) { fatal = true; abort_read.store(true); }
                const double wm = std::chrono::duration<double, std::milli>(Clock::now() - tw).count();
                ++ov_wins; ov_win_ms += wm; ov_win_max = std::max(ov_win_max, wm);
            } else {
                std::unique_lock<std::mutex> lk(mail.mu);
                mail.cv.wait_for(lk, std::chrono::milliseconds(2), [&] { return mail.fin || (mail.job && !mail.job_done); });
            }
        }
        th.join();
        *rc_->ov_active = false;
        // 6g: the read is over: a slot waiting on the reading card's worker shrinks now
        runtime_.workers[(size_t) rc_->card].cv.notify_one();
        if (beside_park_service(rc_->card)) {   // A8b: a read on another card says which card read and what its
                                                // services gave card 0's waiting slots
            basalt::log::info("basalt batch", "overlapped prompt read on CUDA%d: %lld windows (%.1f ms avg, %.0f ms "
                                 "max) beside %lld chunk jobs run between windows (%.1f ms avg, %.0f ms max); card 0 "
                                 "parks served %d (gave %lld bytes)",
                         rc_->card, (long long) ov_wins, ov_wins ? ov_win_ms / (double) ov_wins : 0.0, ov_win_max,
                         (long long) ov_jobs, ov_jobs ? ov_job_ms / (double) ov_jobs : 0.0, ov_job_max,
                         ov_parks, (long long) ov_park_bytes);
        } else {
            basalt::log::info("basalt batch", "overlapped prompt read: %lld windows (%.1f ms avg, %.0f ms max) beside "
                                 "%lld chunk jobs run between windows (%.1f ms avg, %.0f ms max)",
                         (long long) ov_wins, ov_wins ? ov_win_ms / (double) ov_wins : 0.0, ov_win_max,
                         (long long) ov_jobs, ov_jobs ? ov_job_ms / (double) ov_jobs : 0.0, ov_job_max);
        }
        if (runtime_.ov_ckpts_skipped > 0)   // (the mid-read checkpoints the on_chunk lambda left out)
            basalt::log::info("basalt batch", "prompt read beside decoding slots: %d mid-read checkpoints skipped%s "
                                 "(--exp beside_checkpoints=1 keeps them)", runtime_.ov_ckpts_skipped,
                             runtime_.ov_post_done && !part_checkpoint(b0) ? ", one taken at the read's end" : "");
        rc_->sp->on_chunk = std::move(orig_chunk);
        rc_->sp->should_stop = std::move(orig_stop);
        if (yield_q >= 0 && !fatal) {   // the read stopped at a chunk boundary to give way (BYIELD)
            std::string ye;
            const auto ty = Clock::now();
            if (yield_q >= 2) {   // a run that ends early leaves the token window of the PLE hash where it began
                (*rc_->rsp)->ple_prev[0] = (int32_t) ids[(size_t) yield_q - 2];
                (*rc_->rsp)->ple_prev[1] = (int32_t) ids[(size_t) yield_q - 1];
            }
            // parking shrinks card 0's K/V, and kv_drain (kv.cpp) refuses while the read's loan is out: the
            // loan goes back first, its slots refilled from the RAM copies (lend() lent only RAM-backed ones)
            if (!refill(ye)) {
                e = "BYIELD: refilling the prompt path's loan before parking failed: " + ye;
                return false;
            }
            // the park backs the slot's cells out of free VRAM, so the read's own buffers go back first: the side
            // thread has been joined above, and `free_own` leaves the chunk alone (taken here all the same)
            const int64_t park_chunk = rc_->sp->chunk();
            bool any_own = false;
            for (const PfPart& p : (*rc_->parts))
                if (p.own != nullptr) any_own = true;
            if (any_own) {
                // card 0's worker thread runs windows and captures graphs here: the device-wide wait of the free
                // below is only safe between its rounds, which is what the hold gives; `park_read` and the copy
                // into the slot take their own holds after this scope
                const basalt::program::serve::CardHold hold(runtime_, rc_->card, "own free");
                for (PfPart& p : (*rc_->parts)) free_own(p);
                loan_out_recompute();   // F2: the layouts left their regions: the shrink block lifts before the park
            }
            if (!park_read(yield_q, yield_slot, ye, park_chunk)) {
                e = "BYIELD: parking the prompt read failed: " + ye;
                return false;
            }
            basalt::log::info("basalt batch", "the prompt read gives way at %lld of %lld tokens; slot %d "
                                 "holds it (copied in %.1f ms)", (long long) yield_q, (long long) n, yield_slot,
                         std::chrono::duration<double, std::milli>(Clock::now() - ty).count());
            e = "yield";
            return false;
        }
        if (fatal) { batch_fatal = true; e = "a batch window failed"; return false; }
        if (!ok) e = terr;
        return ok;
    }
    const int64_t C = std::max<int64_t>(rc_->sp->chunk(), 1);
    // while slots are decoding the prompt goes in chunks of a fixed small size, so a long prompt holds the
    // slots' windows back for one short chunk at a time
    constexpr int64_t live_chunk = 1024;
    for (int64_t q = a0; q < b0;) {
        const int64_t r = std::min(b0, q + (runtime_.read_beside(*rc_) ? std::min(C, live_chunk) : C));
        const auto tq = Clock::now();
        // each chunk runs as a prefill of its own here, so the next chunk's n-gram rows would wait for it: once
        // this chunk has its rows, the rows that follow it are read into the row cache beside it
        rc_->sp->set_ple_warm(ids.data(), q, r, n - 1);
        runtime_.read_run_started_ms.store(run_started_ms(), std::memory_order_relaxed);   // EK11b (kv.cpp)
        const bool run_ok = rc_->sp->run(ids.data() + q, r - q, q, e);
        runtime_.read_run_started_ms.store(0, std::memory_order_relaxed);   // EK11b: the chunk's run is over
        if (!run_ok) return false;
        q = r;
        if (q >= b0) continue;
        // a BSTOP that came meanwhile ends its slot at its next window; a BYIELD is for this read
        const int ys = drain_stops_and_yield();
        if (ys >= 0) {
            std::string ye;
            const auto ty = Clock::now();
            const bool take = can_yield(q, b0, ys);
            // what makes going on after a failed park unsafe is the read's buffers lying in the cache:
            // `first_now >= 0` means the prompt path is laid out at device_slot(first_now) (lend()'s
            // relayout, prompt.cpp) - and that holds even with `lent` empty: a beside part 0 with nothing
            // to mark still moved the routed experts below `first` (move_routed_below, prompt.cpp) and
            // laid its buffers out there.  The test is "buffers in the cache", not K12a2's "a loan is
            // out": the park's kv_drain (kv.cpp) passes with `lent` empty, may shrink the tail these
            // buffers live in (relend() relays out only for the next loan), and going on would read and
            // write VRAM that is gone or handed back to the cache
            const bool in_cache = take && !rc_->parts->empty() && (*rc_->parts)[0].first_now >= 0;
            // the same order as the overlapped read: the park's kv_drain refuses while a loan is out, so
            // it goes back first - and only when one really is out: refill() recomputes the card's loan flag
            // from the (now empty) lent lists, and running it with nothing lent would clear the flag a
            // moved-but-unmarked part set and open the round prologue's shrink to this tail mid-read
            if (take && QfnRuntime::any_loan_out(*rc_->parts) && !refill(ye)) {
                e = "BYIELD: refilling the prompt path's loan before parking failed: " + ye;
                return false;
            }
            if (take && park_read(q, ys, ye)) {
                basalt::log::info("basalt batch", "the prompt read gives way at %lld of %lld tokens; slot %d "
                                     "holds it (copied in %.1f ms)", (long long) q, (long long) n, ys,
                             std::chrono::duration<double, std::milli>(Clock::now() - ty).count());
                e = "yield";
                return false;
            }
            if (in_cache) {
                // the two declines differ: this read's buffers lie in cache slots the failed park may
                // already have shrunk away - the read ends.  A read on its own buffers (no pf_parts, or
                // part 0 planned as its own) is untouched by the park and goes on as before
                e = "BYIELD: parking the prompt read failed: " + ye;
                return false;
            }
            // the park was only declined on this boundary and the read goes on: its buffers are on its own
            // device memory, so the failed copy cannot hurt the read and the BYIELD is simply not taken
            park_failed = false;   // (park_read set it; a later failure here is not the request's own)
            basalt::log::info("basalt batch", "BYIELD %d not taken at %lld of %lld%s%s", ys, (long long) q,
                         (long long) n, ye.empty() ? "" : ": ", ye.c_str());
        }
        if (decode_share <= 0.0 || !runtime_.batch_on_here()) continue;
        const double budget = decode_share * std::chrono::duration<double, std::milli>(Clock::now() - tq).count();
        const auto td = Clock::now();
        do {
            if (!runtime_.next_batch_window()) { batch_fatal = true; e = "a batch window failed"; return false; }
        } while (runtime_.batch_on_here() && std::chrono::duration<double, std::milli>(Clock::now() - td).count() < budget);
        ++il_parts;
        il_ms += std::chrono::duration<double, std::milli>(Clock::now() - td).count();
    }
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
