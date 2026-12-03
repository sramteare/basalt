// src/models/qwen4exp/serve/pool_cards.cpp - gpu-mode pool: each replica card's serving side: its verifier over its own
// weights, cache and slot sessions, its drafter bound and warmed, and the window state its SlotCard points into.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/protocol.hpp"
#include "qfn_state.hpp"
#include "solo_view.hpp"

namespace basalt::models::qwen4exp::serve {

// the pool card trace ids and their naming call: extension sites 32..34, the card threads' NVTX category base,
// defined in shared code beside CardHold (src/program/serve/card_trace.hpp, reached through qfn_state.hpp -> state.hpp)
using basalt::program::serve::card_lock_wait;
using basalt::program::serve::card_lock_hold;
using basalt::program::serve::card_round;
using basalt::program::serve::kCardCategory0;
using basalt::program::serve::name_card_sites;

// the ring depth this file's prompt-buffer sizings price: the full ring of a card that is not decoding - this
// file-local `kFullRing` IS `Prefill::kRingFullDepth` (prefill.hpp:103; common.hpp's `kPrefillRingFull` equals it)
constexpr int kFullRing = basalt::prefill::Prefill::kRingFullDepth;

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
        // pool_solo: the solo windows of this card's slot views, so a lone request in one of its slots runs the solo
        // path in place.  Each view is the card's own session carrying that slot's state (solo_view.hpp), and
        // warm_session binds the view, captures its commit and window graphs, and binds the verifier back to home.
        // Sized once here and never resized, so the pointers init_batch hands the SlotCard stay valid.  A capture
        // failure stops the start as card 0's solo capture does (serve/verify.cpp:206-211): a view captured before
        // the failed one keeps its graph set in the verifier keyed by the vector's address, and a failed re-bind
        // would leave the verifier bound INTO the vector, so neither the views nor the card may go on half-built.
        if (basalt::core::exp_flag("pool_solo", 0) >= 1) {
            const auto tw = Clock::now();
            size_t free0 = 0, total0 = 0;
            basalt::core::gpu_mem_info(&free0, &total0);
            ps.views.resize((size_t) n);
            for (int j = 0; j < n; ++j) {
                make_card_view(r.st.ss, *r.slot_ss[(size_t) j], ps.views[(size_t) j]);
                if (!r.st.ver.warm_session(&ps.views[(size_t) j], err)) {
                    basalt::log::error("basalt serve", "pool, CUDA%d: capturing slot %d's solo windows failed: %s",
                                       r.st.dev, c * o.batch + j, err.c_str());
                    return 1;
                }
            }
            size_t free1 = 0;
            basalt::core::gpu_mem_info(&free1, &total0);
            basalt::log::info("basalt serve", "pool: CUDA%d: solo windows of %d slot views captured (%.1f MiB, %.0f ms)",
                              r.st.dev, n, (double) ((int64_t) free0 - (int64_t) free1) / 1048576.0,
                              std::chrono::duration<double, std::milli>(Clock::now() - tw).count());
        }
        if (const int code = init_read_card(ci)) return code;
        size_t free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        basalt::log::info("basalt serve", "pool: CUDA%d serves slots %d-%d (verifier, drafter and %d slot sessions "
                             "ready); %.2f GiB free",
                          r.st.dev, c * o.batch, c * o.batch + n - 1, n, (double) free_b / 1073741824.0);
    }
    return 0;
}

// gpu-mode pool: card 1's (replica ci's) read side: its prompt path over the tail of ITS own expert cache, with the
// chunk card 0 chose, and the ReadCard entry a later step will read a card-1 slot's prompt through.  No request uses
// the entry yet (the pick ignores --exp card1_reads until the slot copies a card-1 read needs exist).  Returns 0 on
// every path except the table guard, which stops the start; a card that cannot build a read side only logs a warning
// and runs on with its slots' prompts read on card 0, exactly as today.  Never stops the start otherwise.
int QfnRuntime::init_read_card(size_t ci) {
    engine_local::Replica& r = *replicas[ci];
    const int c = (int) ci + 1;
    PoolCardState& ps = *pool_cards[ci];
    const basalt::core::OnDevice on(r.st.dev);
    // one local Skip so no path can forget the warning and the INFO line; `code` is the one word the server reads
    auto skip = [&](const char* code, const std::string& reason) {
        basalt::log::warn("basalt serve", "pool: CUDA%d has no prompt path of its own (%s): its slots' prompts are "
                             "read on CUDA0", r.st.dev, reason.c_str());
        std::printf("INFO read_card%d=absent:%s\n", c, code);
        return 0;
    };
    // (b) a layer split is not gpu-mode pool; and with no loan on card 0 there is nothing to mirror here
    if (!stages.empty()) return skip("layer_split", "a layer split is on");
    if (pf_parts.empty() || pf_parts[0].first < 0)
        return skip("card0_no_loan", "CUDA0's prompt path has its own buffers");
    // (f) the table guard: the hooks keep pointers to entries (never realloc) and the pick indexes by card number
    if (read_cards.size() >= read_cards.capacity() || (size_t) c != read_cards.size()) {
        basalt::log::error("basalt serve", "pool: read card table: card %d does not fit (size %zu, capacity %zu)",
                           c, read_cards.size(), read_cards.capacity());
        return 1;
    }
    // (c) the plan, from card 1's OWN cache and its own field order (compare prompt.cpp:506): its cache holds every
    // layer, so lb 0 .. g.n_layers; first/first_now stay -1 until a loan is planned
    PfPart p{&r.st.cache, &r.st.ss, &r.st.sp, r.st.dev, 0, g.n_layers, -1, -1, 0, {}};
    const int64_t need = part_slots(p, o.prefill_chunk, kFullRing);
    const int32_t first = read_loan_first(r.st.cache.slots(), need);
    if (first < 0) {
        char b[160];
        std::snprintf(b, sizeof b, "its cache of %lld slots cannot lend the %lld a %lld-token chunk needs",
                      (long long) r.st.cache.slots(), (long long) need, (long long) o.prefill_chunk);
        return skip("cache_too_small", b);
    }
    p.first = first;
    p.first_now = first;
    // (d) its own memory before and after the layout, so the log says what the path took
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const size_t free_before = free_b;
    // its OWN residency table (r.host_res.data(), not card 0's host_res), its OWN session and cache, its OWN stream;
    // the borrowed region is the cache tail from `first` (compare the stage form prompt.cpp:41-42)
    if (!r.st.sp.init(r.st.wt, g, r.st.ss, srcp, &r.st.cache, r.host_res.data(), o.prefill_chunk,
                      (void*) r.st.stream, err, r.st.cache.device_slot(first), part_bytes(p, first))) {
        const std::string why = err;
        r.st.sp.reset();
        (void) cudaGetLastError();
        err.clear();
        return skip("init_failed", why);
    }
    size_t free_after = 0;
    basalt::core::gpu_mem_info(&free_after, &total_b);
    // (e) the state its ReadCard points into (heap: the entry holds these addresses for the process's life)
    read_states.push_back(std::make_unique<ReadCardState>());
    ReadCardState& rs = *read_states.back();
    rs.parts.push_back(p);
    rs.rsp = &r.st.ss;
    rs.cs = (void*) r.st.stream;
    rs.mtp_kv = mtp_on ? &r.mtp.kv_state() : nullptr;   // as load/sessions.cpp:639 does for card 0
    // (g) every field of the entry; the fields pointing AT a pointer variable take the address of a variable that
    // outlives the start (rs.*, ps.*, r.st.*), never a local
    ReadCard r1{};
    r1.card = c;
    r1.dev = r.st.dev;
    r1.sp = &r.st.sp;
    r1.ver = &r.st.ver;
    r1.mtp = &r.mtp;
    r1.drive = &r.drive;
    r1.pool_fn = &ps.pool_fn;
    r1.pool_user = &ps.pool_user;
    r1.d_hist = &ps.d_hist;
    r1.parts = &rs.parts;
    r1.loan_out = &rs.loan_out;
    r1.ov_active = &rs.ov_active;
    r1.host_res = &r.host_res;
    // puts its residency table on its device: the same two calls res_put makes (token_path.cpp:278-281).  `r` is
    // held by unique_ptr in `replicas`, so it stays valid for as long as the entry (the runtime) lives
    r1.upload_res = [&r] {
        const basalt::core::OnDevice rd(r.st.dev);
        (void) basalt::core::device_copy(r.st.d_res, r.host_res.data(),
                                         r.host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        (void) cudaStreamSynchronize(cudaStreamLegacy);
    };
    r1.loan_fallback = false;   // its read beside a decode never lends
    r1.read_cap = read_cap();   // fixed here: a card-1 read must not follow card 0's later `relend()` writes
    r1.rsp = &rs.rsp;
    r1.cs = &rs.cs;
    r1.stream = &r.st.stream;
    r1.mtp_kv = &rs.mtp_kv;
    r1.ckd = nullptr;   // card 1 never defers a checkpoint save (defers_checkpoint, read_card.hpp): ckd_finish()
                        // knows only card 0's
    // (h) add it and put its progress/chunk hooks on it; after_input_start (which sets should_stop for card 0) ran
    // in init_protocol, before init_after_input reached init_pool_cards -> this, so set it here too
    read_cards.push_back(r1);
    install_read_hooks(&read_cards.back());
    read_cards.back().sp->should_stop = [this] { return halted(); };
    // (i) the start lines
    basalt::log::info("basalt serve", "pool: CUDA%d prompt path ready: %lld-token chunk, borrows %lld of its %lld "
                         "cache slots from slot %d (%.2f GiB); CUDA0 borrows %lld of %lld from slot %d (%.2f GiB)",
                      r.st.dev, (long long) o.prefill_chunk, (long long) (r.st.cache.slots() - first),
                      (long long) r.st.cache.slots(), first, (double) part_bytes(p, first) / 1073741824.0,
                      (long long) (xcache.slots() - pf_parts[0].first), (long long) xcache.slots(),
                      pf_parts[0].first, (double) part_bytes(pf_parts[0], pf_parts[0].first) / 1073741824.0);
    basalt::log::info("basalt serve", "pool: CUDA%d prompt path took %.0f MiB of its own memory; %.2f GiB free",
                      r.st.dev, (double) ((int64_t) free_before - (int64_t) free_after) / 1048576.0,
                      (double) free_after / 1073741824.0);
    // the two loans' experts: do a card-1 read and a card-0 read take the same experts out of VRAM?
    const auto t0 = tail_experts(host_res, pf_parts[0].first);
    const auto t1 = tail_experts(r.host_res, first);
    const TailOverlap ov = tail_overlap(t0, t1);
    if (ov.a == ov.b && ov.b == ov.both)
        basalt::log::info("basalt serve", "pool: a read's loan takes %lld experts out of CUDA0's cache and %lld out "
                             "of CUDA%d's; %lld are the same (the two cards lend the same experts)",
                           (long long) ov.a, (long long) ov.b, r.st.dev, (long long) ov.both);
    else
        basalt::log::warn("basalt serve", "pool: a read's loan takes %lld experts out of CUDA0's cache and %lld out "
                             "of CUDA%d's; %lld are the same (DIFFERENT sets: a prompt read on CUDA%d streams other "
                             "experts than one read on CUDA0)",
                           (long long) ov.a, (long long) ov.b, r.st.dev, (long long) ov.both, r.st.dev);
    // the prompt buffers each card needs per chunk: card 0 / card 1, GiB
    std::string bys;
    for (const int ch : {1024, 4096, 8192, 16384, 32768}) {
        if ((int64_t) ch > o.prefill_chunk) continue;
        char cb[80];
        std::snprintf(cb, sizeof cb, "%s%d: %.2f/%.2f", bys.empty() ? "" : ", ", ch,
                      (double) basalt::prefill::Prefill::bytes_needed(g, ss, ch, kFullRing) / 1073741824.0,
                      (double) basalt::prefill::Prefill::bytes_needed(g, r.st.ss, ch, kFullRing) / 1073741824.0);
        bys += cb;
    }
    if (o.prefill_chunk != 1024 && o.prefill_chunk != 4096 && o.prefill_chunk != 8192 &&
        o.prefill_chunk != 16384 && o.prefill_chunk != 32768) {
        char cb[96];
        std::snprintf(cb, sizeof cb, "%s%lld: %.2f/%.2f", bys.empty() ? "" : ", ", (long long) o.prefill_chunk,
                      (double) basalt::prefill::Prefill::bytes_needed(g, ss, o.prefill_chunk, kFullRing) / 1073741824.0,
                      (double) basalt::prefill::Prefill::bytes_needed(g, r.st.ss, o.prefill_chunk,
                                                                      kFullRing) / 1073741824.0);
        bys += cb;
    }
    basalt::log::info("basalt serve", "pool: prompt buffers by chunk, CUDA0 / CUDA%d GiB: %s", r.st.dev, bys.c_str());
    std::printf("INFO read_card%d=ready\n", c);
    if (basalt::core::exp_flag("card1_reads", 0) == 1)
        basalt::log::info("basalt serve", "pool: --exp card1_reads=1: a card %d slot's prompt is read on CUDA%d while "
                             "none of that card's slots decodes; prompts with images, 1-token requests and peer-split "
                             "reads stay on CUDA0", c, r.st.dev);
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
// batch only.  The gap warnings' mutex (decode_gaps.hpp) is a leaf: taken under workers[ci].mu or alone; nothing is
// taken and nothing is written under it.

QfnRuntime::~QfnRuntime() {
    stop_round_threads();   // the error path never calls at_exit; a joinable thread would abort
}

// Safe to call more than once (an error dump, then the destructor): card_stop returns at once when the worker
// thread is not joinable, and the quit flag it leaves set is read by no thread that is still running once the
// join returned.
void QfnRuntime::stop_round_threads() {
    for (int ci = worker_count() - 1; ci >= 0; --ci) card_stop(ci);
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

// pool_solo (K17f): the idle solo summary of a card WITH solo views (card_loop prints it only for those): how many of
// the windows that idle stretch ran on the verifier's solo path, and the per-window run ms split solo / batch
void QfnRuntime::print_pool_solo_summary(int dev, const BatchTimes& t) {
    double solo_ms = 0, batch_ms = 0;
    solo_batch_ms(t, solo_ms, batch_ms);
    basalt::log::info("basalt batch", "pool solo: CUDA%d: %lld of %lld windows solo, run %.2f ms/window solo, %.2f "
                         "batch; %lld fell back (ar off), %lld solo->batch switches",
                      dev, (long long) t.bt_solo, (long long) t.bt_windows, solo_ms, batch_ms,
                      (long long) t.bt_solo_fb, (long long) t.bt_to_batch);
}

void QfnRuntime::card_start(int ci) {
    CardWorker& w = workers[(size_t) ci];
    if (!w.ok) return;
    name_card_sites();   // trace: name the pool's trace sites on the command thread, before any card worker is
                         // started and can use them (name_site is first-wins, so a repeat call is a no-op)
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
    basalt::core::trace::bind_lane(1 + ci);   // trace: ring lane 1+ci (lane 0 is the command thread; 1..15 are the
                                              // reserved worker lanes).  This thread pushes into that lane's ring from
                                              // here on, so it must be joined before the recorder frees the rings:
                                              // Runtime::trace_error_dump calls stop_round_threads() before rec.stop()
                                              // (runtime.cpp:91-92), and ~QfnRuntime calls stop_round_threads() before
                                              // ~Runtime stops the recorder (state.hpp:138-141)
    // trace: this thread's NVTX category name: workers is sized at run time (replicas + 1), so the table covers
    // every card category id the trace layout has (kCardCategory0..kReserved-1; the assert ties it to that space).
    // A new card's worker names itself here too, or this assert fires
    static constexpr const char* const kCardNames[] = {"card 0",  "card 1",  "card 2",  "card 3",  "card 4",
                                                       "card 5",  "card 6",  "card 7",  "card 8",  "card 9",
                                                       "card 10", "card 11", "card 12"};
    static_assert(sizeof kCardNames / sizeof kCardNames[0] ==
                      (size_t) ((uint32_t) basalt::core::trace::Category::kReserved - kCardCategory0),
                  "pool card trace: one NVTX category name per card category");
    basalt::core::trace::bind_category(kCardCategory0 + (uint32_t) ci, kCardNames[(size_t) ci]);
    basalt::core::trace::Recorder::get().name_lane(
        1 + ci, "card " + std::to_string(ci));   // trace: the lane name in the ring dumps (a no-op string-wise if the
                                                 // recorder never runs; the name is kept under the recorder's mutex)
    if (cudaSetDevice(cards[(size_t) ci].dev) != cudaSuccess) {
        basalt::log::error("basalt batch", "card %d worker: CUDA%d could not be set: the worker stopped",
                           ci, cards[(size_t) ci].dev);
        w.failed = true;
        return;
    }
    SlotCard& c = cards[(size_t) ci];
    const int last = c.first + c.n - 1;
    static const bool round_trace = basalt::core::exp_flag("round_trace", 0) == 1;   // the round trace (off by default)
    static const bool round_trace_all = basalt::core::exp_flag("round_trace_all", 0) == 1;   // the line for every card 0
                                                                                             // round that ran windows (on by itself)
    static const double rt_limit = basalt::core::exp_flag("round_trace_ms", 40);     // the rtrace line's ms bar
    static const bool card_fair = basalt::core::exp_flag("card_fair", 1) == 1;   // the fair hand-off: say when this worker wants w.mu (on by default; --exp card_fair=0 turns it off)
    const bool rt = (round_trace || round_trace_all) && ci == 0;   // card 0's worker rounds: where the client's BT gaps spend their time
    Clock::time_point rt_prev_end{};          // rtrace: the end of the previous round that ran; naps and skipped
                                              // rounds do not reset it - the gap is meant to span them
    bool rt_have_prev = false;                // rtrace: an idle card (no active slot) clears the baseline
    int rt_naps = 0;                          // rtrace: the kv_wait naps since the last round that ran
    double rt_nap_ms = 0;                     // rtrace: their total time
    std::vector<int> rt_nap_slots;            // rtrace: the slots that waited in kv_wait across those naps
    std::vector<Clock::time_point> rt_slot_end{};   // rtrace: each of card 0's slots' last round that ran, indexed
                                                    // b - c.first; epoch = the slot has not had one on this card yet
    std::vector<int> rt_slot_kv{};        // rtrace: per slot, the loop iterations it sat active in kv_wait since its
                                          //        own last round: the naps and the rounds that ran without it
    if (rt) { rt_slot_end.resize((size_t) c.n); rt_slot_kv.assign((size_t) c.n, 0); }
    for (;;) {
        std::string round_err;
        const Clock::time_point rt_t0 = rt ? Clock::now() : Clock::time_point{};   // rtrace: before taking the lock
        const Clock::time_point lk_t0 = Clock::now();   // decode gaps: this worker's own wait for w.mu, timed from here (two clock reads a round, ~20 ns each)
        std::string rt_line;
        if (card_fair) w.wants.fetch_add(1, std::memory_order_relaxed);   // card_fair: this worker now wants w.mu (a giving-way CardHold reads it)
        {
            // trace: try first, so an uncontended acquire records no card_lock_wait range (CardHold's rule: a Span
            // only over a real wait).  Equivalent for std::mutex: try_lock either takes it (what the plain
            // constructor did at once) or fails, and the lock() below then waits for it exactly as before
            std::unique_lock<std::mutex> lk(w.mu, std::try_to_lock);
            if (!lk.owns_lock()) {   // this round really waits for w.mu: its card_lock_wait Span covers that wait and
                                     // the scoped block ends it right after the lock is held (Span's dtor ends it once
                                     // on any path out of the block)
                const basalt::core::trace::Span wait(card_lock_wait, ci);
                lk.lock();
            }
            // decode gaps (decode_gaps.hpp): the acquire wait counts when the between-rounds span gap_between_ms counts
            // too (round_end_ set); the exception is the iteration that goes idle: it resets round_end_ below, reaching no judged gap
            if (round_end_.time_since_epoch().count() != 0)
                gap_lock_ms += std::chrono::duration<double, std::milli>(Clock::now() - lk_t0).count();
            if (card_fair) {   // card_fair: w.mu held - stop wanting it and tell a yielding hold this round took it
                w.wants.fetch_sub(1, std::memory_order_relaxed);
                w.taken.fetch_add(1, std::memory_order_relaxed);
            }
            const Clock::time_point rt_tl = rt ? Clock::now() : Clock::time_point{};   // rtrace: the lock is held
            const char* rt_site = nullptr;
            double rt_held = 0;
            Clock::time_point rt_end{};
            const bool rt_had = rt && last_card_hold(0, rt_site, rt_held, rt_end);   // rtrace: under card_holds_mu_, worker mutex first
            if (w.quit) break;
            // a stopped request ends before another window feeds a token, as the command thread's rounds do.
            // EK10c3: a cancelled card-1 slot's park ask ends with it too: end_slot (generic code) does not clear
            // park_need1 and the slot's next slot_activating is too late - card1_park_service would park the card's
            // idle conversations for nobody in between
            for (int b = c.first; b <= last; ++b)
                if (bs[(size_t) b].active && bs[(size_t) b].stop) {
                    end_slot(b, "cancel");
                    if (park_need1 && ci != 0) park_need1[(size_t) b].store(0, std::memory_order_release);
                }
            std::vector<int> act;
            for (int b = c.first; b <= last; ++b)
                if (bs[(size_t) b].active) act.push_back(b);
            if (rt) {   // rtrace: a slot that is not active owes no gap.  Clear its baseline here, at the round's
                        // start, so a new request that took the slot measures slot_gap from its own first round, not
                        // from the old conversation's last one; an idle card (act.empty()) clears every slot's.
                for (int b = c.first; b <= last; ++b)
                    if (!bs[(size_t) b].active) {
                        rt_slot_end[(size_t) (b - c.first)] = Clock::time_point{};
                        rt_slot_kv[(size_t) (b - c.first)] = 0;
                    }
            }
            if (act.empty()) {   // idle: the round summary, then sleep until a slot is admitted or the quit comes
                if (rt) rt_have_prev = false;   // rtrace: no BT lines were owed across an idle stretch: no gap
                BatchTimes& t = *c.times;
                if (t.bt_windows > 0) {   // card 0's own round-end summary is the line next_batch_window would print
                    if (ci == 0) print_card0_round_summary();
                    else print_pool_replica_summary(c.dev, t);
                    if (c.views != nullptr) print_pool_solo_summary(c.dev, t);   // pool_solo: only cards with solo views
                    const std::string hr = card_hold_report(ci);
                    if (!hr.empty()) basalt::log::info("basalt batch", "%s", hr.c_str());
                    t.reset();
                }
                if (!w.pro_ms.empty()) report_pro_ms(ci, w.pro_ms);   // this thread's own prologue samples
                round_end_ = {};   // idle from here: a later first round is not a between-rounds gap
                const Clock::time_point idle_t0 = Clock::now();
                w.cv.wait_for(lk, std::chrono::milliseconds(100), [this, &c, &w, last] {
                    if (w.quit) return true;
                    for (int b = c.first; b <= last; ++b)
                        if (bs[(size_t) b].active) return true;
                    return false;
                });
                gap_idle_ms += std::chrono::duration<double, std::milli>(Clock::now() - idle_t0).count();
            } else {
                // the elastic K/V prologue for this card's slots, under the same lock as the round: it ends the slots
                // whose grow is refused (BDONE "length"): card 0's at the expert cache's floor, this card's at its
                // free VRAM above the reserve (kv.cpp's kv_fit_card1, which never gives up an expert).  EK10b: a
                // shortfall on this worker instead asks the command thread's park service and marks kv_wait
                const Clock::time_point tp = Clock::now();
                bool ok = round_prologue(ci, round_err);
                const double rt_pro = std::chrono::duration<double, std::milli>(Clock::now() - tp).count();   // the existing sample
                w.pro_ms.push_back((float) rt_pro);
                if (w.pro_ms.size() >= 4096) {   // F4: a card that never goes idle still reports its samples, and the command thread's holds, as it goes
                    report_pro_ms(ci, w.pro_ms);
                    const std::string hr = card_hold_report(ci);
                    if (!hr.empty()) basalt::log::info("basalt batch", "%s", hr.c_str());
                }
                if (ok) {
                    act.erase(std::remove_if(act.begin(), act.end(),
                                             [this](int b) { return !bs[(size_t) b].active || kv_wait[(size_t) b] != 0; }),
                              act.end());
                    // a wait for KV room is judged as part of the slot's gap (decode_gaps.hpp): begin it here, on
                    // this thread and in this round, for every slot the prologue above marked; the loop runs every
                    // 2 ms nap, and a repeat call for a wait already begun only ORs the lent flag
                    for (int b = c.first; b <= last; ++b)
                        if (bs[(size_t) b].active && kv_wait[(size_t) b] != 0) gap_wait_begin(b);
                    if (!act.empty()) {   // all of them ended or wait: skip the round this time
                        if (ci == 0 && bt.bt_windows == 0) {
                            bt_start = Clock::now();
                            bt_wait0 = ver.ms_wait; bt_pool0 = ver.ms_pool;
                            bt_miss0 = drive.d.multi_misses; bt_hits0 = drive.d.cache_hits; bt_pcie0 = drive.d.pcie_experts;
                        }
                        double rt_run0 = 0, rt_com0 = 0, rt_dra0 = 0, rt_w0 = 0;   // rtrace: counters before the round
                        double rt_pool0 = 0, rt_host0 = 0, rt_lau0 = 0;            // rtrace: the verifier's host ms before it
                        int64_t rt_mm0 = 0, rt_ch0 = 0, rt_pe0 = 0;                 // rtrace: the dispatch counters before it
                        Clock::time_point rt_ts{};                                  // rtrace: commit_settle's start
                        if (rt) {
                            // rtrace: the erase above dropped the active kv_wait slots: this round ran without them
                            for (int b = c.first; b <= last; ++b)
                                if (bs[(size_t) b].active && kv_wait[(size_t) b] != 0) ++rt_slot_kv[(size_t) (b - c.first)];
                            rt_run0 = c.times->bt_run; rt_com0 = c.times->bt_commit; rt_dra0 = c.times->bt_draft;
                            rt_w0 = ver.ms_wait;
                            rt_pool0 = ver.ms_pool; rt_host0 = ver.ms_host; rt_lau0 = ver.ms_launch;
                            rt_mm0 = drive.d.multi_misses; rt_ch0 = drive.d.cache_hits; rt_pe0 = drive.d.pcie_experts;
                            rt_bt_out_max = 0; rt_emit_max = 0;   // this thread's own BT-write samples, afresh
                            rt_parts = RoundParts{};   // rtrace: the round's batch_round_part step totals, afresh
                        }
                        if (round_end_.time_since_epoch().count() != 0)
                            gap_between_ms += std::chrono::duration<double, std::milli>(Clock::now() - round_end_).count();
                        {   // trace: one card round as a nesting Scope: batch_round_part and its commit settle both
                            // end inside the block, on the one thread that opened it, so the NVTX push/pop nests
                            const basalt::core::trace::Scope round(card_round, nullptr, (int64_t) act.size());
                            ok = batch_round_part(act);
                            round_end_ = Clock::now();   // the round ends on the way out, at every return path
                            if (ok) {
                                if (rt) rt_ts = Clock::now();
                                ok = commit_settle(c, round_err);
                                // The card's verifier sits on its home session whenever this worker releases the card's
                                // lock (pool_solo windows bind it to a slot view; a prompt read on the card runs its
                                // run/commit on whatever is bound between iterations - prompt_windows.cpp).  In pool,
                                // only the worker's own view is ever unbound here.
                                if (ok && c.home != nullptr && view_bound(c))
                                    ok = c.ver->bind_session(c.home, round_err);
                            }
                            if (!ok && c.home != nullptr && view_bound(c)) {
                                // the round or its settle failed: the verifier may sit on a slot view - put it home
                                // best-effort before this worker releases the lock, its error in a string of its own
                                // (the round's own error stays the reported one; a left view would only make a later
                                // prompt read fail loud at prompt_windows.cpp)
                                std::string rebind_err;
                                c.ver->bind_session(c.home, rebind_err);
                            }
                        }
                        // EK10c3: a card-1 reply that ended inside this round (Runtime::end_slot's normal fin, or
                        // its mid-round "cancel" - generic code, it clears no park_need1, and the slot's next
                        // slot_activating is too late: card1_park_service would park for the dead ask) takes its
                        // ask with it.  A slot the prologue ended above is already out of `act`
                        if (park_need1 && ci != 0)
                            for (const int b : act)
                                if (!bs[(size_t) b].active) park_need1[(size_t) b].store(0, std::memory_order_release);
                        if (rt && ok) {   // rtrace: the round's parts, and the line when round, gap or slot_gap crosses the bar
                            const Clock::time_point te = Clock::now();
                            const double round_ms = std::chrono::duration<double, std::milli>(te - rt_tl).count();
                            const double gap = rt_have_prev
                                ? std::chrono::duration<double, std::milli>(rt_tl - rt_prev_end).count() : -1.0;
                            double rt_slot_gap = -1;   // rtrace: the longest time since one of this round's slots' own
                            int rt_slot = -1;          //        last round that ran - what that client measures
                            for (const int b : act) {
                                const Clock::time_point se = rt_slot_end[(size_t) (b - c.first)];
                                if (se == Clock::time_point{}) continue;   // the slot's first round: no previous value
                                const double g = std::chrono::duration<double, std::milli>(rt_tl - se).count();
                                if (g > rt_slot_gap) { rt_slot_gap = g; rt_slot = b; }
                            }
                            if (round_ms > rt_limit || gap > rt_limit || rt_slot_gap > rt_limit || round_trace_all) {
                                std::string kws = "-";   // rtrace: the slots that waited in kv_wait across the naps
                                for (size_t i = 0; i < rt_nap_slots.size(); ++i) {
                                    if (i == 0) kws.clear();
                                    else kws += ",";
                                    kws += std::to_string(rt_nap_slots[i]);
                                }
                                char gb[32], sb[32], ib[16], wb[16], hb[32], ab[32], pb[32], kb[32], rb[896];   // rb: the whole line before slots (room for the new fields)
                                if (gap >= 0) std::snprintf(gb, sizeof gb, "%.2f", gap);
                                else std::snprintf(gb, sizeof gb, "-");
                                if (rt_slot_gap >= 0) {
                                    std::snprintf(sb, sizeof sb, "%.2f", rt_slot_gap);
                                    std::snprintf(ib, sizeof ib, "%d", rt_slot);
                                    std::snprintf(wb, sizeof wb, "%d", rt_slot_kv[(size_t) (rt_slot - c.first)]);
                                } else {
                                    std::snprintf(sb, sizeof sb, "-");
                                    std::snprintf(ib, sizeof ib, "-");
                                    std::snprintf(wb, sizeof wb, "-");
                                }
                                if (rt_had) {   // rtrace: ago shows a stale record: the ms from the hold's end to now
                                    std::snprintf(hb, sizeof hb, "%.2f", rt_held);
                                    std::snprintf(ab, sizeof ab, "%.2f",
                                                  std::chrono::duration<double, std::milli>(rt_tl - rt_end).count());
                                } else {
                                    std::snprintf(hb, sizeof hb, "-");
                                    std::snprintf(ab, sizeof ab, "-");
                                }
                                const bool on_read = ov_active.load();
                                const int64_t pos = ov_read_pos.load();
                                if (on_read && pos >= 0) std::snprintf(pb, sizeof pb, "%lld", (long long) pos);
                                else std::snprintf(pb, sizeof pb, "-");
                                if (on_read) std::snprintf(kb, sizeof kb, "%lld", (long long) ov_read_chunk.load());
                                else std::snprintf(kb, sizeof kb, "-");
                                std::snprintf(rb, sizeof rb,
                                    "card 0 round gap %s slot_gap %s slot %s slot_kv_waits %s naps %d nap_ms %.2f kv_wait %s "
                                    "lock_wait %.2f after %s held %s ago %s prologue %.2f run %.2f "
                                    "commit %.2f draft %.2f wait %.2f settle %.2f round %.2f bt_out %.2f emit %.2f "
                                    "read_pos %s chunk %s pool %.2f host %.2f launch %.2f misses %lld hits %lld pcie %lld "
                                    "doorbell %d loan %d parts begin %.2f decode %.2f accept %.2f drafts %.2f end %.2f "
                                    "end_slot %.2f/%d rest %.2f slots ",
                                    gb, sb, ib, wb, rt_naps, rt_nap_ms, kws.c_str(),
                                    std::chrono::duration<double, std::milli>(rt_tl - rt_t0).count(),
                                    rt_had ? (rt_site != nullptr ? rt_site : "other") : "-", hb, ab, rt_pro,
                                    c.times->bt_run - rt_run0, c.times->bt_commit - rt_com0,
                                    c.times->bt_draft - rt_dra0, ver.ms_wait - rt_w0,
                                    std::chrono::duration<double, std::milli>(te - rt_ts).count(), round_ms,
                                    rt_bt_out_max, rt_emit_max, pb, kb,
                                    ver.ms_pool - rt_pool0, ver.ms_host - rt_host0, ver.ms_launch - rt_lau0,
                                    (long long) (drive.d.multi_misses - rt_mm0),
                                    (long long) (drive.d.cache_hits - rt_ch0),
                                    (long long) (drive.d.pcie_experts - rt_pe0),
                                    ver.doorbell_mode() ? 1 : 0, card0_loan_out.load() ? 1 : 0,
                                    rt_parts.begin, rt_parts.decode, rt_parts.accept, rt_parts.drafts,
                                    rt_parts.end, rt_parts.end_slot, rt_parts.end_slot_n, rt_parts.rest);
                                rt_line = rb;
                                for (size_t i = 0; i < act.size(); ++i) {
                                    if (i != 0) rt_line += ",";
                                    rt_line += std::to_string(act[i]);
                                }
                            }
                            // rtrace: a round ran: it is the gap's and the slots' baseline, and the nap tally ends here
                            rt_prev_end = te;
                            rt_have_prev = true;
                            for (const int b : act) {
                                rt_slot_end[(size_t) (b - c.first)] = te;
                                rt_slot_kv[(size_t) (b - c.first)] = 0;   // rtrace: it ran: its kv_wait count restarts
                            }
                            rt_naps = 0; rt_nap_ms = 0; rt_nap_slots.clear();
                        }
                    } else {   // 6g: every active slot waits (the prologue marked them kv_wait): a round is
                               // pointless, and taking the lock again at once would spin the thread and starve the
                               // command thread's CardHolds.  Nap on the card's cv instead: the wait is released, so
                               // a hold takes the lock whenever it wants.  At most 2 ms; the command thread's
                               // notifies (loan back, read ended, park service) shorten it when the block clears.
                        bool any_waiting = false;
                        for (int b = c.first; b <= last; ++b)
                            if (bs[(size_t) b].active && kv_wait[(size_t) b] != 0) any_waiting = true;
                        if (any_waiting) {
                            // EK10c (review F6): the loan/read block is card 0's condition: a replica card's nap
                            // must not wake on card 0's loan/read changes (its own served counter and the 2 ms bound
                            // wake it)
                            const bool blocked =
                                ci == 0 && (card0_loan_out.load() || ov_active.load());
                            // EK10b/EK11: the nap's OWN card's served counter wakes it early (card 0: park_served,
                            // a replica card c: park_served_c[c] - a worker runs only in pool mode, where
                            // init_batch sized the arrays over the cards): a replica card never wakes on another
                            // card's service
                            const int64_t served = served_of_card(ci);
                            w.cv.wait_for(lk, std::chrono::milliseconds(2), [this, &w, blocked, served, ci] {
                                return w.quit ||
                                       (blocked && !card0_loan_out.load() && !ov_active.load()) ||
                                       served_of_card(ci) > served;
                            });
                            if (rt) {   // rtrace: the round was skipped with slots in kv_wait: this iteration is
                                        // part of the client's gap - count it and remember who waited
                                ++rt_naps;
                                rt_nap_ms += std::chrono::duration<double, std::milli>(Clock::now() - rt_tl).count();
                                for (int b = c.first; b <= last; ++b)
                                    if (bs[(size_t) b].active && kv_wait[(size_t) b] != 0) {
                                        ++rt_slot_kv[(size_t) (b - c.first)];   // rtrace: this nap waited on slot b
                                        if (std::find(rt_nap_slots.begin(), rt_nap_slots.end(), b) == rt_nap_slots.end())
                                            rt_nap_slots.push_back(b);
                                    }
                            }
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
        if (!rt_line.empty()) basalt::log::info("rtrace", "%s", rt_line.c_str());   // stderr, outside the card lock
        // fair hand-off: a worker that unlocks and relocks at once starves the command thread (std::mutex is not
        // fair); stand aside while a CardHold of this card waits for the lock
        const Clock::time_point y_t0 = Clock::now();   // decode gaps: standing aside is part of this worker's wait for w.mu (two clock reads a round, ~20 ns each)
        if (w.waiting.load() > 0) {   // trace: standing aside for a waiting CardHold is part of this worker's wait
                                      // for the next round's lock, so it is a card_lock_wait Span too - only when the
                                      // loop really waits (CardHold's rule: a Span only over a real wait)
            const basalt::core::trace::Span aside(card_lock_wait, ci);
            while (w.waiting.load() > 0) std::this_thread::yield();
        }
        // decode gaps (decode_gaps.hpp): the yield counts when the between-rounds span gap_between_ms counts too
        // (round_end_ set); the exception is the iteration that goes idle: it resets round_end_ above, reaching no judged gap
        if (round_end_.time_since_epoch().count() != 0)
            gap_lock_ms += std::chrono::duration<double, std::milli>(Clock::now() - y_t0).count();
    }
}

}  // namespace basalt::models::qwen4exp::serve
