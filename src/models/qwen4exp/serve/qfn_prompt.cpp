// src/models/qwen4exp/serve/qfn_prompt.cpp - how Flash-Next reads a prompt's parts: sampling setup, windows, loans, the split.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_request.hpp"
#include "park_fatal.hpp"
#include "../../../program/serve/admission.hpp"

namespace basalt::models::qwen4exp::serve {

bool QfnRequest::prompt_begin() {
    ov_copied = false;

    batch_fatal = false;
    park_failed = false;
    il_parts = 0;   // the slots' windows run between this prompt's chunks
    il_ms = 0;
    rc_->mtp->draft_batches = rc_->mtp->draft_batch_rows = rc_->mtp->draft_chunks = 0;   // prompt_end reports
    const basalt::program::serve::CardHold hold(runtime_, 0);   // card 0's cache and residency: the swaps in flight land and the pending queue uploads
    runtime_.apply_pending(true);
    return runtime_.xq_drain();
}

Flow QfnRequest::set_sampling() {
    if (!rc_->ver->set_logit_bias(req_bias, runtime_.err)) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::next;
    }
    rc_->ver->set_sampling(req_sp);
    // a list longer than the top_k kernels keep is sampled through sorted rows: their buffers before the first window
    if (!req_sp.greedy &&
        basalt::kernels::sampler_list_len(req_sp.top_k, (int) runtime_.n_vocab) > basalt::kernels::kSamplerNarrowMax &&
        (!rc_->ver->reserve_wide_sampler(runtime_.err) ||
         (runtime_.pipe_on && !runtime_.ver_b.reserve_wide_sampler(runtime_.err)))) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::next;
    }
    // relaxed acceptance: sampled text requests without a logit_bias; never the quality gate
    relax_on = req_relax > 0.0f && !req_sp.greedy && !req_bias_present && ppl == nullptr && gguard == nullptr;
    rc_->ver->set_draft_probe(relax_on);
    in_call = false;   // inside a tool call (its tags seen last in the prompt or the output): exact
    for (size_t i = ids.size(); i-- > 0;)
        if (ids[i] == runtime_.o.relax_call_open || ids[i] == runtime_.o.relax_call_close) { in_call = ids[i] == runtime_.o.relax_call_open; break; }
    relaxed_kept = 0;
    rc_->drive->d.pcie_num = std::max(0, std::min(256, (int) (runtime_.o.pcie_frac * 256.0 + 0.5)));
    // a layer split: CUDA0's share; a later GPU keeps its own (its link)
    for (int st = 0; st < runtime_.split_drive.n; ++st)
        runtime_.split_drive.pcie_num[st] = (st == 0 || runtime_.split_same)
                                       ? runtime_.drive.d.pcie_num : runtime_.pcie_num_of(runtime_.stages[(size_t) st - 1]->pcie_frac);
    hist_n = req_sp.penalty_last_n;
    rc_->ver->set_history(hist_n > 0 ? *rc_->d_hist : nullptr, hist_n);
    if (runtime_.pipe_on) {   // the second chain draws the same way
        if (!runtime_.ver_b.set_logit_bias(req_bias, runtime_.err)) {
            std::printf("ERR %s\n", runtime_.err.c_str());
            return Flow::next;
        }
        runtime_.ver_b.set_sampling(req_sp);
        runtime_.ver_b.set_draft_probe(relax_on);
        runtime_.ver_b.set_history(hist_n > 0 ? runtime_.d_hist : nullptr, hist_n);
        for (int st = 0; st < runtime_.split_drive_b.n; ++st) runtime_.split_drive_b.pcie_num[st] = runtime_.split_drive.pcie_num[st];
    }
    return Flow::proceed;
}

void QfnRequest::limit_parts() {
    // A short read into a slot beside decoding slots is not split: each part pays the lend, refill and
    // side-thread costs again, and a checkpoint stalls the windows.  One that runs alone stops at its root,
    // and at its turn boundary only past --prompt-cache-root tokens since the root: a short history is
    // cheaper to read again than the extra part costs.  The rest of a read that gave way keeps its parts.
    if (in_slot && runtime_.read_beside(*rc_) && resumed_chunk <= 0 &&
        n - 1 - read_from <= std::max<int64_t>(rc_->sp->chunk(), 1)) {
        if (n - 1 - read_from > runtime_.kReadAlone) {
            turn_at = -1;
            root_at = -1;
            media_at = -1;
        } else {
            if (turn_at - std::max(read_from, root_at) < runtime_.o.prompt_cache_root) turn_at = -1;
            if (media_at - std::max(read_from, root_at) < runtime_.o.prompt_cache_root) media_at = -1;
        }
    }
    // the parts after the first read their n-gram rows from memory: once the first part has its own, the rest
    // are read into the row cache beside it
    {
        int64_t first_to = 0;
        for (const int64_t to : {root_at, media_at, turn_at, n - 1})
            if (to > read_from) { first_to = to; break; }
        rc_->sp->set_ple_warm(ids.data(), read_from, first_to, n - 1);
    }
}

Flow QfnRequest::read_to(int64_t to) {
    const auto source_at = [&](int64_t t) {
        return t == root_at ? ConvCheckpoint::kRoot : ConvCheckpoint::kTurnEnd;
    };
    runtime_.err.clear();
    const bool win = windows_ok(at, to);
    // card 0 is not held for the whole read any more: read_windows holds it per window (run → commit → prefill), so
    // worker 0's rounds fit between the windows.  The flag stays for a windowed read with a card 0 worker: this
    // thread admits nowhere during the read, so a card 0 slot turning active mid-read is a bug BADM aborts on.
    struct WinReadFlag {
        int& on;
        explicit WinReadFlag(int& x) : on(x) {}
        ~WinReadFlag() { on = 0; }
    };
    std::optional<WinReadFlag> win_read_flag;
    if (win && runtime_.slot_on_worker(0)) {
        runtime_.card0_win_read = 1;
        win_read_flag.emplace(runtime_.card0_win_read);
    }
    int64_t rto = to;
    if (win && to == n - 1 && !part_checkpoint(to) && ppl == nullptr && gguard == nullptr) {
        const int64_t p0 = at + (int64_t) runtime_.S * ((to - at) / runtime_.S);
        // admission.hpp: a first_in_batch read does not fold: fold_p0 = n - 1, so its last window commits the
        // prompt's last token and the slot's first batch round (which folds no prompt rows) feeds the draft with it.
        const int64_t f0 = read_fold_p0(first_in_batch, n, p0);
        if (!runtime_.mtp_on || n - f0 <= runtime_.S_mtp) { rto = f0; fold_p0 = f0; }
    }
    if (win && !refill(runtime_.err)) {
        std::printf("ERR refilling a lent slot failed: %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    const SplitPlan split = split_plan(at, to, win ? "a windowed read" : resumed_chunk > 0 ? "a resumed chunked read" : nullptr);
    const int64_t split_c = split.chunk;
    if (!win && !lend(to - at, runtime_.err, split_c, split.head)) {
        // A card whose reads never lend and has no room for the buffers (own_no_room, prompt.cpp): nothing
        // was taken and no CUDA state moved, so - as for a failed BYIELD park below, with its pending-CUDA-error
        // check - only this request ends: prompt_end frees what the read holds, `complete()` prints this ERR and
        // no DONE, and the engine and the decoding slots go on
        if (own_no_room && cudaPeekAtLastError() == cudaSuccess) {
            basalt::log::warn("basalt serve", "%s", runtime_.err.c_str());
            kv_stop = runtime_.err;
            runtime_.err.clear();
            cancelled = true;   // prompt_end refills the lent slots and frees any own region, as a stopped read
            return Flow::quit;
        }
        std::printf("ERR lending the prompt path its slots failed: %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    // beside slots: a window between the serial steps of a short read keeps them from stopping
    auto ov_window = [&]() -> bool {
        if (!runtime_.batch_on_here()) return true;
        if (!runtime_.next_batch_window()) { batch_fatal = true; runtime_.err = "a batch window failed"; return false; }
        if (runtime_.mtp_on && !rc_->mtp->use_main(runtime_.err)) return false;
        return true;
    };
    if (win && !ov_window()) { std::printf("ERR %s\n", runtime_.err.c_str()); return Flow::error; }
    runtime_.ov_post_done = false;
    runtime_.ov_post = [&, to]() -> bool {
        // the part's own checkpoint at `to`; or, when `to` is not a part boundary but the read left out mid-read
        // checkpoints beside the slots, the one end checkpoint standing in for them: only the read's thread runs
        // this, only after its sp.run returned true, so the read reached `to` and its K/V is exactly there when
        // the copy is taken. kPeriodic, like the checkpoints it replaces (`ov_ckpts_skipped`: every chunk job
        // that counted one finished before sp.run returned - the mail handshake, prompt_read.cpp)
        if (part_checkpoint(to) || runtime_.ov_ckpts_skipped > 0) {
            const ConvCheckpoint::Source src = part_checkpoint(to) ? source_at(to) : ConvCheckpoint::kPeriodic;
            if (!runtime_.checkpoint_at(*rc_, to, nullptr, false, src)) return false;
        }
        // the lent slots get their experts back here, beside the windows; the table follows on the main thread
        bool copied = false;   // a read that lent nothing must not tell a later refill to skip copying the rows back
        for (PfPart& p : (*rc_->parts)) {
            if (p.lent.empty()) continue;
            std::string re;
            const basalt::core::OnDevice on(p.dev);
            if (!refill_issue(p, re, false) || !p.cache->sync_queued(re)) { runtime_.ckpt_why = ": " + re; return false; }
            copied = true;
        }
        if (copied) ov_copied = true;
        return true;
    };
    runtime_.pp_part_ckpt = part_checkpoint(to) ? to : -1;
    bool split_ran = true;
    if (to - at <= runtime_.o.short_read)   // the path a short read takes: windows, beside the decoding slots, or alone
        basalt::log::info("basalt serve", "prompt read path: %s, %lld tokens", win ? "windows" : beside_ ? "beside" : "alone", (long long) (to - at));
    bool sp_ok = win ? (rto <= at || read_windows(at, rto, runtime_.err))
               : split_c > 0 ? read_split(at, to, split, split_ran, runtime_.err)
                             : read_part(at, to, runtime_.err);
    if (!sp_ok && !split_ran) {   // the split could not start: the main card reads the part
        basalt::log::warn("basalt serve", "%s; read on CUDA0", runtime_.err.c_str());
        runtime_.err.clear();
        sp_ok = read_part(at, to, runtime_.err);
    }
    runtime_.pp_part_ckpt = -1;
    if (sp_ok && win && !ov_window()) { std::printf("ERR %s\n", runtime_.err.c_str()); return Flow::error; }
    if (!sp_ok) {
        if (yielded_at < 0 && (batch_fatal || !(runtime_.stop_req.load() || runtime_.stdin_lost.load() || runtime_.ram_stop.load()))) {
            // a BYIELD whose park failed hurt nothing the slots share: no CUDA state, no batch window
            // (park_fatal.hpp).  The request ends with the reason - prompt_end unwinds the read, then complete()
            // prints it as this request's single ERR and no DONE - while the engine and the decoding slots go on;
            // every other failure here ends the process as before.  cudaPeekAtLastError sees only an error still
            // pending: a non-sticky one already read by cudaGetLastError on the park's path (kv.cpp) leaves the
            // context usable, so ending only the request stays safe
            if (!park_failure_fatal(park_failed, batch_fatal, cudaPeekAtLastError() != cudaSuccess)) {
                basalt::log::warn("basalt serve", "%s", runtime_.err.c_str());
                kv_stop = runtime_.err;
                runtime_.err.clear();
                cancelled = true;   // prompt_end refills the lent slots and logs the pre-grow, as a stopped read
                return Flow::quit;
            }
            basalt::log::error("basalt serve", "%s", runtime_.err.c_str());
            std::printf("ERR %s\n", runtime_.err.c_str());
            // a CUDA fault (an illegal address) poisons the context for the whole process, and unwinding
            // the destructors on it could hang until the watchdog: leave at once
            if (cudaPeekAtLastError() != cudaSuccess) {
                std::fflush(stdout);
                std::_Exit(1);
            }
            return Flow::error;
        }
        cancelled = true;   // stopped while reading the prompt: refill the lent slots below, then DONE cancel
        return Flow::quit;
    }
    at = to;
    resumed_chunk = 0;   // the later parts are planned as the read they continue planned them
    runtime_.ov_post = nullptr;
    // the windows are done and no hold spans here: checkpoint_at names only command-thread state a round never
    // touches, so it needs no card lock (as `ov_post`).
    if (part_checkpoint(to) && !runtime_.ov_post_done &&
        !runtime_.checkpoint_at(*rc_, to, nullptr, !in_slot && !runtime_.read_beside(*rc_), source_at(to))) {
        std::printf("ERR saving a conversation checkpoint failed%s\n", runtime_.ckpt_why.c_str());
        return Flow::error;
    }
    return Flow::proceed;
}

Flow QfnRequest::prompt_end() {
    if (!refill(runtime_.err)) {
        std::printf("ERR refilling a lent slot failed: %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    {
        bool any_own = false;
        for (const PfPart& p : (*rc_->parts))
            if (p.own != nullptr) any_own = true;
        // card 0's worker thread runs windows and captures graphs here: the device-wide wait below is only safe
        // between its rounds, which is what the hold gives
        if (any_own) {
            const basalt::program::serve::CardHold hold(runtime_, rc_->card, "own free");
            // A read beside the decoding slots gives its own memory back here: the elastic KV prices its
            // ceiling on the free VRAM (`kv_ceiling`), so between requests the region must not hold any.  The
            // prompt path uses its buffers up to here and no more (its route history is an allocation of its own).
            for (PfPart& p : (*rc_->parts)) free_own(p);
            // F2: the layouts left their own regions: the shrink block lifts with them and the worker wakes
            loan_out_recompute();
        }
    }
    // K8b: the read is over, its loans back (the refill above) and F2's shrink block lifted with them: what make_room
    // backed ahead of it (kv_pregrow.hpp) has settled.  The tokens and the K/V cells the slot reached while the read
    // ran (one cell per token) are what its headroom was sizing for, and `kv_wait_started` says whether
    // round_prologue had to wait it for K/V while the loan held the shrink off.  Under card 0's hold: between its
    // worker's rounds, exactly as the wait marks and the slots' own counts are its worker's.  A BYIELD or a cancel
    // reaches here too: read_to returns Flow::quit (above) and request_prefill.cpp:82 breaks into prompt_end below
    // it, so the line covers the part of the read that happened while `read` prints the length it was planned with,
    // and a request the server sends again pre-grows again.  No card 0 slot is admitted in between: admission is
    // the command thread's and runs after the read (src/program/serve/request_finish.cpp:143-168, and it aborts if a
    // card 0 slot is activated during a windows read), and a slot whose request ends mid-read keeps its `p` and
    // `produced` until its next admission, so the max(0, ...) below is a guard, not a case that happens.
    if (!pre_grown.empty()) {
        const basalt::program::serve::CardHold hold(runtime_, 0, "pregrow end");
        for (const PreGrow& pg : pre_grown) {
            const auto& sl = runtime_.bs[(size_t) pg.slot];
            basalt::log::info("basalt serve", "elastic KV: slot %d made %lld tokens and %lld cells during the "
                                 "%lld-token read (headroom was %lld cells, %s)", pg.slot,
                              (long long) std::max<int64_t>(0, sl.produced - pg.produced),
                              (long long) std::max<int64_t>(0, sl.p - pg.pos), (long long) pg.read,
                              (long long) pg.headroom,
                              runtime_.kv_wait_started[(size_t) pg.slot] > pg.waits ? "it waited for K/V"
                                                                                     : "no K/V wait");
        }
        pre_grown.clear();
    }
    if (il_parts > 0)
        basalt::log::info("basalt batch", "the prompt was read in %lld parts, the slots decoding %.0f ms between "
                             "them", (long long) il_parts + 1, il_ms);
    if (runtime_.mtp_on && rc_->mtp->draft_chunks > 0)
        basalt::log::info("basalt batch", "drafter K/V beside the read: %lld batches of up to %lld rows over "
                             "%lld chunks", (long long) rc_->mtp->draft_batches,
                          (long long) rc_->mtp->draft_batch_rows, (long long) rc_->mtp->draft_chunks);
    return Flow::proceed;
}

}  // namespace basalt::models::qwen4exp::serve
