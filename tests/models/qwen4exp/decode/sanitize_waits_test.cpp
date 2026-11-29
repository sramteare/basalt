// tests/models/qwen4exp/decode/sanitize_waits_test.cpp - the pure decisions of --exp sanitize_waits=1 (host
// only): the flag defaults off; commit_async_wanted (sync commit under the flag, the old !multi_gpu off);
// handoff_before_launch (the hand-off only moves before the launch with the flag on AND a zero-doorbell window);
// hc_fused_allowed (the fused hyper-connection read off under the flag, the pure half of hc_fused_supported);
// and shrink_loses_experts, the scan the flagged KV/VRAM shrinks refuse on.  The mid_ok and PDL decisions sit
// inside Verifier::capture/record_layer and the doorbell ones inside Verifier::init, which need device state,
// so only their shared gate is reachable here.
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/core/expert_cache.hpp"
#include "models/qwen4exp/serve/kv_shrink_guard.hpp"

#include <cstdio>
#include <cstdint>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    using basalt::core::commit_async_wanted;
    using basalt::core::sanitize_waits;
    check(!sanitize_waits(), "sanitize_waits defaults off with no --exp");
    // off: the commit stays async on a single GPU and sync on more than one, exactly as before
    check(commit_async_wanted(/*multi_gpu=*/false, /*sanitize=*/false), "flag off: single GPU commits async");
    check(!commit_async_wanted(/*multi_gpu=*/true, /*sanitize=*/false), "flag off: multi GPU commits sync");
    // on: the commit is sync everywhere (the finisher would wait on a concurrent commit graph)
    check(!commit_async_wanted(/*multi_gpu=*/false, /*sanitize=*/true), "flag on: single GPU commits sync");
    check(!commit_async_wanted(/*multi_gpu=*/true, /*sanitize=*/true), "flag on: multi GPU commits sync");
    // the cached one-argument form (what the engine calls) equals today's !multi_gpu while the flag is off
    check(commit_async_wanted(false) == !false && commit_async_wanted(true) == !true,
          "flag off: the engine's decision is the old !multi_gpu");
    // the hand-off order both windows use (run_begin and run_slot_segs): off, the order is today's — the
    // after-launch call in zero-doorbell mode, and in doorbell mode there is no hand-off call at all; on, it
    // moves before the launch only for a zero-doorbell window, whose graph's layer-1 wait reads the hand-off flag
    using basalt::core::handoff_before_launch;
    check(!handoff_before_launch(/*sanitize=*/false, /*ar=*/false) && !handoff_before_launch(false, true),
          "flag off: the hand-off stays after the launch in both modes");
    check(!handoff_before_launch(true, false) && handoff_before_launch(true, true),
          "flag on: the hand-off moves before the launch, and only for a zero-doorbell window");
    // the fused read's gate (hc_fused_supported's pure half): off, today's device answer passes through; under the
    // flag the read is off whatever the device is, and dec_hc, dec_draft_hcf and mid_chain_supported take the
    // per-kernel hyper-connection path
    using basalt::kernels::hc_fused_allowed;
    check(hc_fused_allowed(/*device_ok=*/true, /*sanitize=*/false), "flag off: a covered device still runs the fused read");
    check(!hc_fused_allowed(false, false), "flag off: an uncovered device still does not run it");
    check(!hc_fused_allowed(true, true), "flag on: even a covered device does not run it");
    check(!hc_fused_allowed(false, true), "flag on: no device runs it");
    // the mid_ok, PDL and doorbell gates are `!sanitize_waits() && <today's condition>`: while the flag is off
    // each gate reduces to today's condition, and sanitize_waits() is the only part these tests can reach.
    // the shrink guard the elastic-KV fit and the VRAM command run under the flag: a table with an expert in a
    // slot the shrink unmaps is a loss, and the kNotResident marker never reads as one
    using basalt::models::qwen4exp::serve::shrink_loses_experts;
    const int32_t nr = basalt::core::kNotResident;
    check(!shrink_loses_experts({0, 3, 5, 7}, 8), "shrink to 8 live slots loses nothing");
    check(shrink_loses_experts({0, 3, 5, 7}, 7), "an expert in the slot 7 the shrink unmaps is a loss");
    check(!shrink_loses_experts({nr, nr, nr}, 0), "away experts are not a loss");
    check(shrink_loses_experts({nr, 0}, 0), "a resident expert in the slot 0 unmapped by a full shrink is a loss");
    check(!shrink_loses_experts({}, 0), "an empty table loses nothing");
    if (failures != 0) std::printf("sanitize_waits_test: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
