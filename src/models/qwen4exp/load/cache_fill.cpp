#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/platform/process.hpp"
#include "context.hpp"

#include <cstdlib>

namespace basalt::models::qwen4exp::generate {

int cache_fill(Context& context) {
    auto& o = *context.o;
    auto& split_at = *context.split_at;
    auto& multi_gpu = *context.multi_gpu;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& profile = *context.profile;
    auto& stage_room = context.stage_room;
    auto& model_bytes = *context.model_bytes;
    auto& expert_total_bytes = *context.expert_total_bytes;
    auto& cuda0_fixed_bytes = *context.cuda0_fixed_bytes;
    auto& wt = *context.wt;
    auto& stages = *context.stages;
    auto& n_vocab = *context.n_vocab;
    auto& native_head = *context.native_head;
    auto& srcp = *context.srcp;
    auto& peer_prompt_bytes = context.peer_prompt_bytes;
    auto& xcache = *context.xcache;

    // ---- fill the tier from the profile.  This is the only place the plan is applied, and it runs
    // ONCE: with `slots` pairs and `slots` slots the cache is full when this returns, so the decode-time
    // admission finds no room and every non-profiled expert stays a CPU miss.  That is what makes the profile
    // the policy rather than a hint.
    int64_t prefilled = 0;
    uint64_t cache_fill_bytes = 0;   // what the GPU cache took from the profile (counted by its load phase)
    // The model's bytes against what the tiers will hold, from the same quantities the loader uses: the primary card
    // keeps its weights and the cache just sized, the peer card its free memory less its buffers and reserve, and the
    // RAM copy the room past the headroom.  With the file-backed modes the rest is read from the SSD (the default
    // arena mode was checked against the RAM above).
    // what the verify window's splits (the head by vocabulary, the GDN mixer by key head) load on the peer after its
    // expert tier is filled, when the GDN mixer split is taken; without it the head's peer rows fit in what the tier
    // leaves free
    auto peer_split_bytes = [&](int dev0) -> int64_t {
        const int64_t gs = basalt::core::Verifier::gs_peer_bytes(wt, g, dev0, o.peer_device);
        if (gs == 0) return 0;
        const int64_t hs = native_head.loaded()
            ? basalt::core::Verifier::hs_peer_bytes(native_head.row_bytes(), native_head.type(), n_vocab, g.n_embd,
                                                    std::max({o.spec, o.batch, 2}), dev0, o.peer_device) : 0;
        return hs + gs;
    };
    // what one peer card can hold of experts: its free memory less its tier's buffers and reserve
    auto card_room = [&](int dev, int cur) -> uint64_t {
        size_t pfree = 0, ptotal = 0;
        if (cudaSetDevice(dev) != cudaSuccess || basalt::core::gpu_mem_info(&pfree, &ptotal) != cudaSuccess) return 0;
        const uint64_t reserve = ((uint64_t) std::max(o.peer_reserve_mib, 128) << 20) +
                                 (dev == o.peer_device ? peer_prompt_bytes() : 0) +
                                 basalt::core::PeerExperts::device_overhead_bytes(g.n_embd, g.n_ff) +
                                 (dev == o.peer_device ? (uint64_t) peer_split_bytes(cur) : 0);
        return (uint64_t) pfree > reserve ? (uint64_t) pfree - reserve : 0;
    };
    auto peer_expert_room = [&]() -> uint64_t {
        uint64_t room = 0;
        if (o.peer_device < 1) return 0;
        int cur = 0, count = 0;
        if (cudaGetDevice(&cur) != cudaSuccess || cudaGetDeviceCount(&count) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
        for (int dev : o.peer_devices)   // (each card once: gpu names a card once)
            if (dev < count) room += card_room(dev, cur);
        (void) cudaSetDevice(cur);
        (void) cudaGetLastError();
        return room;
    };
    if (model_bytes > 0 && o.mmap_experts) {
        const auto free_ram = basalt::core::conversation_available_memory();
        if (free_ram) {
            uint64_t cache_bytes_now = 0;
            if (!profile.empty() && srcp != nullptr) {
                const int64_t n = xcache.per_layer_admission()
                                      ? (int64_t) profile.size()
                                      : std::min<int64_t>((int64_t) profile.size(), xcache.slots());
                for (int64_t i = 0; i < n; ++i)
                    cache_bytes_now += basalt::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first);
            }
            cache_bytes_now = std::min(cache_bytes_now, expert_total_bytes);
            const uint64_t vram = cuda0_fixed_bytes + cache_bytes_now;
            uint64_t outside = expert_total_bytes - cache_bytes_now;   // the experts no cache on the primary holds
            uint64_t ram = basalt::core::ram_tier_room(
                *free_ram, std::max(o.resident_headroom, basalt::core::plan_reserve(basalt::platform::ram_reserve())), o.resident_pin);
            if (o.resident_cpu_experts && (o.resident_budget > 0 || o.resident_soft)) {
                const uint64_t margin = 256ull << 20;
                ram = ram > margin ? ram - margin : 0;
                if (o.resident_budget > 0) ram = std::min(ram, o.resident_budget);
            }
            // the peer tier holds experts too: what its card has free beyond its buffers and the reserve it leaves
            uint64_t peer_vram = peer_expert_room();
            peer_vram = std::min(peer_vram, outside);
            outside -= peer_vram;
            if (model_bytes > vram + peer_vram + ram) {
                ram = std::min(ram, outside);
                if (model_bytes > vram + peer_vram + ram)
                    basalt::log::warn("basalt", "model %.1f GiB, free VRAM + RAM %.1f GiB: the rest is read from "
                                         "the SSD while generating (slow)",
                                 (double) model_bytes / 1073741824.0,
                                 (double) (vram + peer_vram + ram) / 1073741824.0);
            }
        }
    }
    if (!profile.empty() && srcp != nullptr) {
        // per layer, a full layer skips only its own pairs - each layer takes its hottest experts until its range is
        // full
        const bool per_layer = xcache.per_layer_admission();
        const int64_t want = per_layer ? (int64_t) profile.size()
                                       : std::min<int64_t>((int64_t) profile.size(), xcache.slots());
        uint64_t fill_bytes = 0;
        uint64_t fill_total = 0;
        for (int64_t i = 0; i < want; ++i)
            fill_total += basalt::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first);
        cache_fill_bytes = fill_total;
        // the slots are handed out in profile order, then the blobs are read and copied together
        std::vector<std::pair<int32_t, int32_t>> fill_pairs;
        std::vector<int32_t> fill_slots;
        for (int64_t i = 0; i < want; ++i) {
            const int32_t slot = xcache.admit(profile[(size_t) i].first, profile[(size_t) i].second);
            if (slot == basalt::core::kNotResident) {
                if (per_layer) continue;
                break;
            }
            fill_pairs.push_back(profile[(size_t) i]);
            fill_slots.push_back(slot);
            fill_bytes += basalt::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first);
        }
        if (!basalt::core::plan_cache_slots(*context.reads, *srcp, xcache, 0, fill_pairs.data(), fill_slots.data(),
                                            (int64_t) fill_pairs.size(), err)) {
            basalt::log::error("basalt generate", "the profile fill failed: %s", err.c_str());
            return 1;
        }
        prefilled += (int64_t) fill_pairs.size();
        // **AND ONE SLOT IS READ BACK AND COMPARED** once the pass has filled it.  A residency table that is right about
        // indices and wrong about bytes produces a plausible token, which is this project's most expensive failure mode;
        // the cache's own `verify_slot` is the check and it costs one blob-sized D2H at startup.
        if (prefilled > 0)
            context.after->push_back([&xcache, &profile, srcp](std::string& e) {
                const basalt::core::OnDevice on(0);
                return xcache.verify_slot(xcache.slot_of(profile[0].first, profile[0].second),
                                          srcp->blob(profile[0].first, profile[0].second), e,
                                          (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(profile[0].first));
            });
        basalt::log::info("basalt generate", "pre-filled %lld of %lld slots from the profile (%.0f MB, read in the start's "
                             "pass; slot 0 verified after it)",
                     (long long) prefilled, (long long) (per_layer ? xcache.slots() : want), (double) fill_bytes / 1e6);
    }

    for (auto& stp : stages) {
        GpuStage& st = *stp;
        const auto& lay = basalt::kernels::cpu::expert_layout();
        // the drafter and the head are already allocated by now (they load above, before this), so what is left
        // to hold back is the windows - and `free_b` has already lost the drafter.
        const int64_t room = stage_room(st.dev, true, 0);
        const basalt::core::OnDevice on(st.dev);
        {
            size_t fb = 0, tb = 0;
            basalt::core::gpu_mem_info(&fb, &tb);
            basalt::log::info("basalt generate", "layer split, CUDA%d: %.2f GiB free of %.2f, room for experts %.2f GiB",
                         st.dev, (double) fb / 1073741824.0, (double) tb / 1073741824.0, (double) room / 1073741824.0);
        }
        std::vector<int64_t> sized;
        int64_t used = 0;
        for (const auto& pr : st.profile) {
            const int64_t b = ((int64_t) lay.blob_bytes(pr.first) + 255) / 256 * 256;
            if (used + b > room) break;
            used += b;
            sized.push_back((int64_t) lay.blob_bytes(pr.first));
        }
        if (sized.empty() ||
            !st.cache.open_sized(sized, g.n_layers, g.n_expert, err)) {
            basalt::log::error("basalt generate", "layer split, CUDA%d expert cache: %s", st.dev,
                         sized.empty() ? "no room" : err.c_str());
            return 1;
        }
        int64_t filled = 0;
        std::vector<std::pair<int32_t, int32_t>> stage_pairs;
        std::vector<int32_t> stage_slots;
        for (const auto& pr : st.profile) {
            if (filled >= st.cache.slots()) break;
            const int32_t slot = st.cache.admit(pr.first, pr.second);
            if (slot == basalt::core::kNotResident) break;
            stage_pairs.push_back(pr);
            stage_slots.push_back(slot);
            ++filled;
        }
        if (!basalt::core::plan_cache_slots(*context.reads, *srcp, st.cache, st.dev, stage_pairs.data(), stage_slots.data(),
                                            (int64_t) stage_pairs.size(), err)) {
            basalt::log::error("basalt generate", "layer split, CUDA%d profile fill failed: %s", st.dev, err.c_str());
            return 1;
        }
        if (filled == 0) {
            basalt::log::error("basalt generate", "layer split, CUDA%d expert cache: nothing filled", st.dev);
            return 1;
        }
        context.after->push_back([&st, srcp](std::string& e) {
            const basalt::core::OnDevice on(st.dev);
            if (st.cache.verify_slot(st.cache.slot_of(st.profile[0].first, st.profile[0].second),
                                     srcp->blob(st.profile[0].first, st.profile[0].second), e,
                                     (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(st.profile[0].first)))
                return true;
            e = "layer split, CUDA" + std::to_string(st.dev) + " expert cache: " + e;
            return false;
        });
        basalt::log::info("basalt generate", "layer split: CUDA%d runs layers %lld-%lld, expert cache %lld slots "
                             "(%.2f GiB), %lld of its %zu profiled pairs; slot 0 verified",
                     st.dev, (long long) st.lb, (long long) (st.le - 1), (long long) st.cache.slots(), st.cache.gib(),
                     (long long) filled, st.profile.size());
    }
    // gpu-mode pool: the replica's own expert cache on its card, filled from the WHOLE profile (Flash-Next's experts
    // all fit one card).  In pool mode `multi_gpu` is false, so the `profile` above is the whole ranking: sessions.cpp
    // only splits it into `profile_all` (whole) + `profile` (CUDA0's share) when multi_gpu, never for the pool.
    // The replica's experts are NOT added to `cache_fill_bytes`: card 0's CPU path still needs every expert card 0
    // does not hold in RAM.
    // gpu-mode pool: the card workers run only when every expert is resident on BOTH cards (pool_worker_gate,
    // serve/pool_cards.cpp).  When the gate would fail the cards take turns, several times slower than gpu-mode
    // peer - warn and hand the start to the mode that fits (brief FB2).  `held1` is the UNIQUE pairs resident on
    // the replica's card: the pairs its cache admitted once it is filled, 0 on the paths where it opened no cache
    // or admitted nothing.  Card 0's residency is `slot_of`, exactly what token_path mirrors into host_res
    // (load/token_path.cpp:285-286: the device hit path needs `!o.no_pool`, `!o.no_capture` and a PROFILE-filled
    // cache; token_path.cpp:48 additionally `o.expert_cache > 0`), and a profile may repeat a pair, so both cards
    // are counted UNIQUE over 0..all-1.  The decision itself is the pure, CPU-tested platform::pool_fallback_decide.
    const auto pool_fallback_try = [&](int64_t held1) {
        const int64_t all = g.n_layers * g.n_expert;
        const auto& lay = basalt::kernels::cpu::expert_layout();
        std::vector<uint8_t> seen0((size_t) all, 0);
        int64_t held0 = 0;
        for (const auto& pr : profile)
            if (xcache.slot_of(pr.first, pr.second) >= 0) {
                const size_t idx = (size_t) pr.first * (size_t) g.n_expert + (size_t) pr.second;
                if (!seen0[idx]) { seen0[idx] = 1; ++held0; }
            }
        // the bytes CUDA0 does not hold: every (layer, expert), not only the profiled ones - a pair it never
        // profiled was never admitted, so it counts as missing
        int64_t missing0_bytes = 0;
        for (int64_t i = 0; i < all; ++i)
            if (!seen0[(size_t) i]) missing0_bytes += (int64_t) lay.blob_bytes(i / g.n_expert);
        // the card-0 room pool reserves that peer would not (cache_size.cpp:105-106, the pool_solo view room)
        const int64_t pool_only0_bytes = o.serve && basalt::core::exp_flag("pool_solo", 0) >= 1 && o.batch >= 1
            ? ((int64_t) o.batch * 24) << 20 : 0;
        basalt::platform::PoolFit fit;
        fit.all = all;
        fit.held0 = held0;
        fit.held1 = held1;
        fit.missing0_bytes = missing0_bytes;
        fit.pool_only0_bytes = pool_only0_bytes;
        // a fallback cannot fix these: without a batch slot, an expert cache, the pool or the captures there are
        // no card workers to gate at all, and pool_worker=0 says so outright (pool_cards.cpp:277,284)
        fit.eligible = o.batch >= 1 && o.expert_cache > 0 && !o.no_pool && !o.no_capture &&
                       basalt::core::exp_flag("pool_worker", 1) != 0;
        const char* target = basalt::platform::pool_fallback_decide(fit);
        if (target == nullptr) return;   // the gate passes, or a fallback cannot help: stay in pool, say nothing
        const std::vector<std::string> saved = basalt::platform::start_argv();
        const std::vector<std::string> next_argv = basalt::platform::replace_arg_value(saved, "--gpu-mode",
                                                                                        std::string(target));
        const bool can_restart = next_argv != saved;   // --gpu-mode was there to rewrite
        // "Restarting" only when the branch below will actually re-exec: the platform can, pool_fallback is on,
        // and no guard is set yet
        const bool will_restart = can_restart && basalt::platform::can_reexec() &&
                                  basalt::core::exp_flag("pool_fallback", 1) != 0 &&
                                  std::getenv("BASALT_POOL_FALLBACK") == nullptr;
        const std::string again = will_restart ? std::string("Restarting as gpu-mode ") + target + "."
                                               : std::string("Start with --gpu-mode ") + target + ".";
        basalt::log::warn("basalt generate", "pool: CUDA0 holds %lld and CUDA1 %lld of %lld experts; pool's "
                             "card workers need every expert on both cards, so its cards would take turns "
                             "(several times slower). %s A shorter --max-context, fewer --parallel slots or a "
                             "smaller quant keeps pool; --exp pool_fallback=0 keeps pool as it is.",
                     (long long) held0, (long long) held1, (long long) all, again.c_str());
        if (basalt::core::exp_flag("pool_fallback", 1) == 0) {
            basalt::log::warn("basalt generate", "pool: --exp pool_fallback=0: staying in gpu-mode pool");
        } else if (const char* guard = std::getenv("BASALT_POOL_FALLBACK")) {
            basalt::log::warn("basalt generate", "pool: BASALT_POOL_FALLBACK=%s is already set: staying in "
                                 "gpu-mode pool", guard);
        } else if (can_restart && basalt::platform::can_reexec()) {
            // the guard travels in the environment, not in argv, so a start that lands in pool again from
            // elsewhere cannot re-exec twice, and the new image can say what it replaced.  It goes in right
            // before the call that can exec, and comes back out when exec did not happen: either way the
            // process is exactly as it was before the attempt
            basalt::platform::set_env("BASALT_POOL_FALLBACK", target);
            std::string rerr;
            if (!basalt::platform::reexec_self(next_argv, rerr)) {
                basalt::platform::unset_env("BASALT_POOL_FALLBACK");
                basalt::log::warn("basalt generate", "pool: could not restart as gpu-mode %s: %s; staying in "
                                     "gpu-mode pool", target, rerr.c_str());
            }
        }
        // else (--gpu-mode not in argv, or this platform cannot re-exec): the warning above said "Start with
        // --gpu-mode X.", nothing was set or exec'd; every branch ends here and the load continues as
        // gpu-mode pool exactly as it does today
    };
    int64_t pool_held1 = -1;   // the least any replica holds UNIQUE profile pairs (-1: no replica)
    if (*context.pool_mode)
        for (auto& rp : *context.replicas) {
            engine_local::Replica& r = *rp;
            // what the replica holds back beside its cache: its drafter's bind (the draft head and window buffers,
            // priced like cache_size.cpp's `mtp_bind` but on its own head and drafter, MiB rounded up), the 96 MiB
            // for kernels that load lazily after the cache is sized, and the slots' windows when batching
            const int64_t mtp_bind_mib = (!o.mtp.empty() && r.st.head.loaded())
                ? (int64_t) ((r.mtp.bind_bytes(r.st.head.row_bytes(), r.st.head.type(), n_vocab) + (1ull << 20) - 1) >> 20)
                : 0;
            const int64_t lazy_mib = 96;                                  // lazily loaded kernels
            const int64_t windows_mib = o.batch >= 2 ? (int64_t) o.batch * 24 : 0;   // the slots' solo/batch windows
            const int64_t room = stage_room(r.st.dev, true, mtp_bind_mib + lazy_mib + windows_mib);
            const basalt::core::OnDevice on(r.st.dev);
            {
                size_t fb = 0, tb = 0;
                basalt::core::gpu_mem_info(&fb, &tb);
                basalt::log::info("basalt generate", "pool, CUDA1: %.2f GiB free of %.2f, room for experts %.2f GiB",
                             (double) fb / 1073741824.0, (double) tb / 1073741824.0, (double) room / 1073741824.0);
            }
            const auto& lay = basalt::kernels::cpu::expert_layout();
            std::vector<int64_t> sized;
            int64_t used = 0;
            for (const auto& pr : profile) {
                const int64_t b = ((int64_t) lay.blob_bytes(pr.first) + 255) / 256 * 256;
                if (used + b > room) break;
                used += b;
                sized.push_back((int64_t) lay.blob_bytes(pr.first));
            }
            if (sized.empty() ||
                !r.st.cache.open_sized(sized, g.n_layers, g.n_expert, err)) {
                // no room at all for the replica's cache (not an open_sized failure, which stays as today): the
                // card workers cannot run, so try the same fallback the filled-caches path tries, with the
                // replica holding nothing; if it does not re-exec, the error and return 1 below are today's
                if (sized.empty()) pool_fallback_try(0);
                basalt::log::error("basalt generate", "pool, CUDA1 expert cache: %s",
                             sized.empty() ? "no room" : err.c_str());
                return 1;
            }
            int64_t filled = 0;
            std::vector<std::pair<int32_t, int32_t>> pool_pairs;
            std::vector<int32_t> pool_slots;
            for (const auto& pr : profile) {
                if (filled >= r.st.cache.slots()) break;
                const int32_t slot = r.st.cache.admit(pr.first, pr.second);
                if (slot == basalt::core::kNotResident) break;
                pool_pairs.push_back(pr);
                pool_slots.push_back(slot);
                ++filled;
            }
            if (!basalt::core::plan_cache_slots(*context.reads, *srcp, r.st.cache, r.st.dev, pool_pairs.data(), pool_slots.data(),
                                                (int64_t) pool_pairs.size(), err)) {
                basalt::log::error("basalt generate", "pool, CUDA1 profile fill failed: %s", err.c_str());
                return 1;
            }
            if (filled == 0) {
                // the replica admitted nothing: same fallback attempt with held1 = 0 as the "no room" path;
                // without a re-exec the error and return 1 below are today's
                pool_fallback_try(0);
                basalt::log::error("basalt generate", "pool, CUDA1 expert cache: nothing filled");
                return 1;
            }
            context.after->push_back([&r, &profile, srcp](std::string& e) {
                const basalt::core::OnDevice on(r.st.dev);
                if (r.st.cache.verify_slot(r.st.cache.slot_of(profile[0].first, profile[0].second),
                                           srcp->blob(profile[0].first, profile[0].second), e,
                                           (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(profile[0].first)))
                    return true;
                e = "pool, CUDA1 expert cache: " + e;
                return false;
            });
            basalt::log::info("basalt generate", "pool: CUDA1 expert cache %lld slots (%.2f GiB), %lld of %zu profiled "
                                 "pairs; slot 0 verified",
                         (long long) r.st.cache.slots(), r.st.cache.gib(), (long long) filled, profile.size());
            // EK4: what this card keeps for the elastic K/V its sessions grow on demand (kv.cpp's kv_fit_card1
            // maps only free VRAM above `o.vram_reserve_mib`, after everything above is taken): the card's free
            // bytes minus the reserve, in cells in all.  The cell size is the session's own MARGINAL cost over a
            // large span: the difference of its `session_kv_bytes_for` at `max_cells` and at `kv_floor` over that
            // span, as cache_size.cpp's kv_tail_bytes does (over a small n the per-arena fixed costs and page
            // rounding skew it).  No arenas (elastic off) means no grows: 0.
            {
                size_t fb = 0, tb = 0;
                basalt::core::gpu_mem_info(&fb, &tb);
                // EK10a: the room kv_fit_card1 may use: above the reserve AND above this card's replica-card K/V
                // margin (sessions.cpp set it at load: the display margin when the card drives a display, 0 when it
                // does not, the --exp card1_kv_margin_mib value when given)
                const int64_t kv_room = std::max<int64_t>(0, (int64_t) fb - ((int64_t) o.vram_reserve_mib << 20) -
                                             (r.kv_margin_mib << 20));
                const int64_t kv_floor = *context.kv_floor;
                const int64_t cell_b = r.st.ss.max_cells > kv_floor
                    ? (int64_t) (basalt::core::session_kv_bytes_for(r.st.ss, r.st.ss.max_cells) -
                                 basalt::core::session_kv_bytes_for(r.st.ss, kv_floor)) /
                          (r.st.ss.max_cells - kv_floor)
                    : 0;
                if (cell_b > 0)
                    basalt::log::info("basalt generate", "pool: CUDA%d free for elastic K/V: %.2f GiB above the "
                                         "reserve and the %lld MiB K/V margin (about %lld cells in all)",
                                 r.st.dev, (double) kv_room / 1073741824.0, (long long) r.kv_margin_mib,
                                 (long long) (kv_room / cell_b));
            }
            // the UNIQUE pairs this replica holds: the profile may repeat a pair, and `admit` of a repeated pair
            // returns its slot again, so `filled` can count one pair more than once
            int64_t held1 = 0;
            {
                std::vector<uint8_t> seen1((size_t) g.n_layers * (size_t) g.n_expert, 0);
                for (const auto& pr : pool_pairs) {
                    const size_t idx = (size_t) pr.first * (size_t) g.n_expert + (size_t) pr.second;
                    if (!seen1[idx]) { seen1[idx] = 1; ++held1; }
                }
            }
            pool_held1 = pool_held1 < 0 ? held1 : std::min(pool_held1, held1);
        }
    // both caches are filled here, so the gate's condition is decidable now (answers-fb1 Q1); a profile that does
    // not cover every expert leaves that many pairs missing from both UNIQUE counts, so the decision below sees it
    if (*context.pool_mode) pool_fallback_try(pool_held1 < 0 ? 0 : pool_held1);
    if (multi_gpu)
        basalt::log::info("basalt generate", "layer split: CUDA0 runs layers 0-%lld", (long long) (split_at[0] - 1));
    // the experts the stages' caches hold are on a GPU, so the RAM copy leaves them out
    for (const auto& stp : stages)
        for (const auto& pr : stp->profile)
            if (stp->cache.slot_of(pr.first, pr.second) >= 0)
                cache_fill_bytes += basalt::kernels::cpu::expert_layout().blob_bytes(pr.first);

    context.cache_fill_bytes = &cache_fill_bytes;
    context.peer_split_bytes = peer_split_bytes;
    context.peer_expert_room = peer_expert_room;
    return token_path(context);
}

}
