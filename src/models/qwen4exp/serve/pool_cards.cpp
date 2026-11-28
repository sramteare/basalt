// src/models/qwen4exp/serve/pool_cards.cpp - gpu-mode pool: each replica card's serving side: its verifier over its own
// weights, cache and slot sessions, its drafter bound and warmed, and the window state its SlotCard points into.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/protocol.hpp"
#include "qfn_state.hpp"

namespace basalt::models::qwen4exp::serve {

int QfnRuntime::init_pool_cards() {
    if (!pool_mode || o.batch <= 0) return 0;
    for (size_t ci = 0; ci < replicas.size(); ++ci) {
        engine_local::Replica& r = *replicas[ci];
        const int c = (int) ci + 1;
        const int n = (int) r.slot_ss.size();
        const basalt::core::OnDevice on(r.st.dev);
        // its verifier over its own weights, cache and residency, the same way a split stage's is set up
        basalt::core::VerifyHits vs;
        vs.d_res = r.st.d_res;
        vs.h_res = r.host_res.empty() ? nullptr : r.host_res.data();
        vs.cache_base = r.st.cache.device_slot(0);
        vs.blob = thits.blob;
        vs.slot_off = r.st.cache.slot_offsets();
        vs.n_slots = r.st.cache.slots();
        if (!fixed_experts(vs, r.st.dev)) return 1;
        r.st.ver.set_route_tail_skip(o.route.tail_skip);
        r.st.ver.set_route_prior(o.route.prior);
        r.st.ver.set_main_priority(true);
        r.st.ver.set_cpu_warm(r.drive.d.pool, r.drive.d.src);
        if (!r.st.ver.init(r.st.wt, g, r.st.ss, vs, &r.st.head, std::max({o.spec, o.batch, 2}), err)) {
            basalt::log::error("basalt serve", "pool, CUDA%d verifier: %s", r.st.dev, err.c_str());
            return 1;
        }
        // its drafter: bound to its verifier's rows, card 0's draft-length cap (no pipelining in pool), warmed
        if (mtp_on) {
            if (!r.mtp.bind(r.st.wt, &r.st.head, r.st.ver.final_R_all(), err)) {
                basalt::log::error("basalt serve", "pool, CUDA%d drafter: %s", r.st.dev, err.c_str());
                return 1;
            }
            if (S_mtp < S) r.mtp.set_max_drafts(S_mtp - 1);
            if (!r.mtp.prewarm(err)) {
                basalt::log::error("basalt serve", "pool, CUDA%d drafter: %s", r.st.dev, err.c_str());
                return 1;
            }
        }
        // its slots: its verifier runs their windows in the slot sessions carved at the load
        std::vector<basalt::core::SessionState*> ptrs;
        for (auto& u : r.slot_ss) ptrs.push_back(u.get());
        if (!r.st.ver.init_slots(ptrs, err)) {
            basalt::log::error("basalt serve", "pool, CUDA%d slots: %s", r.st.dev, err.c_str());
            return 1;
        }
        // every window width's graph is captured before READY, as card 0's is in capture_windows
        if (!r.st.ver.warm_graphs(err)) {
            basalt::log::error("basalt serve", "pool, CUDA%d: capturing the verify windows failed: %s", r.st.dev, err.c_str());
            return 1;
        }
        // its Drive's per-window settings, like card 0's
        r.drive.d.plan = r.st.ver.plan_sink();
        r.drive.d.pcie_num = pcie_num_of(r.st.pcie_frac);
        // its last-window state and penalty history, which init_batch's SlotCard points into
        pool_cards.push_back(std::make_unique<PoolCardState>());
        PoolCardState& ps = *pool_cards.back();
        ps.pool_fn = &drive_pool_multi;
        ps.pool_user = &r.drive;
        ps.hist_stage.assign(kHistSlots, -1);
        ps.hist_dev = r.st.dev;
        if (cudaMalloc((void**) &ps.d_hist, kHistSlots * sizeof(int32_t)) != cudaSuccess) {
            basalt::log::error("basalt serve", "pool, CUDA%d: the penalty-history allocation failed", r.st.dev);
            return 1;
        }
        size_t free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        basalt::log::info("basalt serve", "pool: CUDA%d serves slots %d-%d (verifier, drafter and %d slot sessions "
                             "ready); %.2f GiB free",
                          r.st.dev, c * o.batch, c * o.batch + n - 1, n, (double) free_b / 1073741824.0);
    }
    return 0;
}

// gpu-mode pool: may the card 1 worker run?  Only when every expert is resident on both cards: then no card's rounds
// need the one shared CPU pool for routed experts, and card 0's adaptive tier has nothing to move.  False with the
// first reason that fails in `why`.
bool QfnRuntime::pool_worker_gate(std::string& why) {
    if (!pool_mode) { why = "not gpu-mode pool"; return false; }
    if (o.batch <= 0) { why = "no batch slots"; return false; }
    if (replicas.size() != 1) {
        char b[64];
        std::snprintf(b, sizeof b, "%zu replicas (one supported)", replicas.size());
        why = b;
        return false;
    }
    if (basalt::core::exp_flag("pool_worker", 1) == 0) { why = "turned off (--exp pool_worker=0)"; return false; }
    const auto all_resident = [&](int dev, const std::vector<int32_t>& res) {
        const long long held = (long long) std::count_if(res.begin(), res.end(), [](int32_t s) { return s >= 0; });
        if (held > 0 && held == (long long) res.size()) return true;
        char b[96];
        std::snprintf(b, sizeof b, "CUDA%d holds %lld of %lld experts", dev, held, (long long) res.size());
        why = b;
        return false;
    };
    engine_local::Replica& r = *replicas[0];
    if (!all_resident(0, host_res)) return false;
    if (!all_resident(r.st.dev, r.host_res)) return false;
    return true;
}

// ---- gpu-mode pool: a card's round thread: its slots' windows run here while the command thread runs card 0's and
// reads stdin.  workers[ci].mu is its lock for one round: the command thread holds it at the sites that touch that
// card (admission through BADM, the slot-source search, copy_from_slot, PMATCH, the M-RoPE upload).  Lock order:
// workers[ci].mu before stdout, ConsoleStats, busy_mu and card_holds_mu_, never the other way; the worker holds it
// while no other lock but those, and never while waiting for anything but workers[ci].cv.  The CPU pool's run_mu_
// (pool.hpp) is taken under a card's workers[ci].mu and under CardHold, never the other way, and held for one pool
// batch only.

QfnRuntime::~QfnRuntime() {
    for (int ci = 1; ci >= 0; --ci) card_stop(ci);   // the error path never calls at_exit; a joinable thread would abort
}

// the idle summary of one replica card: the same line next_batch_window prints per replica at a round end
void QfnRuntime::print_pool_replica_summary(int dev, const BatchTimes& t) {
    const double w2 = (double) t.bt_windows;
    basalt::log::info("basalt batch", "pool: CUDA%d: %lld windows, avg %.2f rows, run %.2f ms/window + commit "
                         "%.2f + draft %.2f; %.2f tokens/window/slot, drafts %lld accepted of %lld",
                      dev, (long long) t.bt_windows, t.bt_rows / w2, t.bt_run / w2, t.bt_commit / w2, t.bt_draft / w2,
                      t.bt_slotwin > 0 ? (double) t.bt_tokens / (double) t.bt_slotwin : 0.0,
                      (long long) t.bt_dr_acc, (long long) t.bt_dr_off);
}

void QfnRuntime::card_start(int ci) {
    CardWorker& w = workers[(size_t) ci];
    if (!w.ok) return;
    w.on = true;
    w.thr = std::thread([this, ci] { card_loop(ci); });
    basalt::log::info("basalt serve", "pool: card %d worker started (slots %d-%d on CUDA%d)", ci,
                      cards[(size_t) ci].first, cards[(size_t) ci].first + cards[(size_t) ci].n - 1, cards[(size_t) ci].dev);
}

void QfnRuntime::card_stop(int ci) {
    CardWorker& w = workers[(size_t) ci];
    if (!w.thr.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(w.mu);
        w.quit = true;
    }
    w.cv.notify_all();
    w.thr.join();
}

namespace {
/// The card worker's own prologue samples (this thread only, no lock): the sorted report, then they are cleared
void report_pro_ms(int ci, std::vector<float>& pro_ms) {
    std::vector<float> pv = std::move(pro_ms);
    pro_ms.clear();
    std::sort(pv.begin(), pv.end());
    const size_t pn = pv.size();
    char pb[192];
    std::snprintf(pb, sizeof pb, "card %d round prologue (elastic K/V, under the card's lock): "
                  "%zu rounds, max %.2f ms, p95 %.2f ms",
                  ci, pn, (double) pv.back(), (double) pv[(size_t) ((double) (pn - 1) * 0.95)]);
    basalt::log::info("basalt batch", "%s", pb);
}
}  // namespace

void QfnRuntime::card_loop(int ci) {
    CardWorker& w = workers[(size_t) ci];
    Runtime::on_round_worker = true;   // a failed round logs here instead of writing ERR to stdout
    if (cudaSetDevice(cards[(size_t) ci].dev) != cudaSuccess) {
        basalt::log::error("basalt batch", "card %d worker: CUDA%d could not be set: the worker stopped",
                           ci, cards[(size_t) ci].dev);
        w.failed = true;
        return;
    }
    SlotCard& c = cards[(size_t) ci];
    const int last = c.first + c.n - 1;
    for (;;) {
        std::string round_err;
        {
            std::unique_lock<std::mutex> lk(w.mu);
            if (w.quit) break;
            // a stopped request ends before another window feeds a token, as the command thread's rounds do
            for (int b = c.first; b <= last; ++b)
                if (bs[(size_t) b].active && bs[(size_t) b].stop) end_slot(b, "cancel");
            std::vector<int> act;
            for (int b = c.first; b <= last; ++b)
                if (bs[(size_t) b].active) act.push_back(b);
            if (act.empty()) {   // idle: the round summary, then sleep until a slot is admitted or the quit comes
                BatchTimes& t = *c.times;
                if (t.bt_windows > 0) {   // card 0's own round-end summary is the line next_batch_window would print
                    if (ci == 0) print_card0_round_summary();
                    else print_pool_replica_summary(c.dev, t);
                    const std::string hr = card_hold_report(ci);
                    if (!hr.empty()) basalt::log::info("basalt batch", "%s", hr.c_str());
                    t.reset();
                }
                if (!w.pro_ms.empty()) report_pro_ms(ci, w.pro_ms);   // this thread's own prologue samples
                w.cv.wait_for(lk, std::chrono::milliseconds(100), [this, &c, &w, last] {
                    if (w.quit) return true;
                    for (int b = c.first; b <= last; ++b)
                        if (bs[(size_t) b].active) return true;
                    return false;
                });
            } else {
                // the elastic K/V prologue for this card's slots, under the same lock as the round: it ends the slots
                // the expert cache's floor stops (BDONE) and marks the ones that must wait; today's replica cards have
                // fixed K/V, so it returns true at once and drops nothing
                const Clock::time_point tp = Clock::now();
                bool ok = round_prologue(ci, round_err);
                w.pro_ms.push_back((float) std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
                if (w.pro_ms.size() >= 4096) {   // F4: a card that never goes idle still reports its samples, and the command thread's holds, as it goes
                    report_pro_ms(ci, w.pro_ms);
                    const std::string hr = card_hold_report(ci);
                    if (!hr.empty()) basalt::log::info("basalt batch", "%s", hr.c_str());
                }
                if (ok) {
                    act.erase(std::remove_if(act.begin(), act.end(),
                                             [this](int b) { return !bs[(size_t) b].active || kv_wait[(size_t) b] != 0; }),
                              act.end());
                    if (!act.empty()) {   // all of them ended or wait: skip the round this time
                        if (ci == 0 && bt.bt_windows == 0) {
                            bt_start = Clock::now();
                            bt_wait0 = ver.ms_wait; bt_pool0 = ver.ms_pool;
                            bt_miss0 = drive.d.multi_misses; bt_hits0 = drive.d.cache_hits; bt_pcie0 = drive.d.pcie_experts;
                        }
                        ok = batch_round_part(act);
                        if (ok) ok = commit_settle(c, round_err);
                    } else {   // 6g: every active slot waits (the prologue marked them kv_wait): a round is
                               // pointless, and taking the lock again at once would spin the thread and starve the
                               // command thread's CardHolds.  Nap on the card's cv instead: the wait is released, so
                               // a hold takes the lock whenever it wants.  At most 2 ms; the command thread's
                               // notifies (loan back, read ended, park service) shorten it when the block clears.
                        bool any_waiting = false;
                        for (int b = c.first; b <= last; ++b)
                            if (bs[(size_t) b].active && kv_wait[(size_t) b] != 0) any_waiting = true;
                        if (any_waiting) {
                            const bool blocked = card0_loan_out.load() || ov_active.load();
                            const int64_t served = park_served.load(std::memory_order_acquire);
                            w.cv.wait_for(lk, std::chrono::milliseconds(2), [this, &w, blocked, served] {
                                return w.quit ||
                                       (blocked && !card0_loan_out.load() && !ov_active.load()) ||
                                       park_served.load(std::memory_order_acquire) > served;
                            });
                        }
                    }
                }
                if (!ok) {
                    const std::string what = round_err.empty()
                                                 ? "a card " + std::to_string(ci) + " batch round failed" : round_err;
                    basalt::log::error("basalt batch", "card %d worker: %s", ci, what.c_str());
                    w.failed = true;
                    break;
                }
            }
        }
        // fair hand-off: a worker that unlocks and relocks at once starves the command thread (std::mutex is not
        // fair); stand aside while a CardHold of this card waits for the lock
        while (w.waiting.load() > 0) std::this_thread::yield();
    }
}

}  // namespace basalt::models::qwen4exp::serve
