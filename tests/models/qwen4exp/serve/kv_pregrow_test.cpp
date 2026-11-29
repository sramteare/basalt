// tests/models/qwen4exp/serve/kv_pregrow_test.cpp - the elastic-KV pre-grow's arithmetic (kv_pregrow.hpp): the
// headroom estimate (tokens/16 rounded up, then up to the grow block, then capped per slot, nothing for no tokens or
// no grid), the target and its two caps (the slot's context and the session's max_cells, and a slot already at its
// cap asking for just the cap), the verdict of one headroom fit (a refusal of the expert cache's floor is soft: the
// slot waits for the read; any other refusal is the room gone on the request), and the park policy that headroom's
// fit chooses (kv_park_policy.hpp): it never parks, while every other fit parks or asks as it did before.  Host only:
// make_room drives the sessions' K/V.
#include "models/qwen4exp/serve/kv_park_policy.hpp"
#include "models/qwen4exp/serve/kv_pregrow.hpp"

#include <cstdint>
#include <cstdio>

using basalt::models::qwen4exp::serve::KvFitVerdict;
using basalt::models::qwen4exp::serve::KvPark;
using basalt::models::qwen4exp::serve::kPreGrowCapCells;
using basalt::models::qwen4exp::serve::kv_park_policy;
using basalt::models::qwen4exp::serve::kv_parks;
using basalt::models::qwen4exp::serve::kv_pregrow_headroom;
using basalt::models::qwen4exp::serve::kv_pregrow_target;
using basalt::models::qwen4exp::serve::kv_pregrow_verdict;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

constexpr int64_t grow = 256;
constexpr int64_t window = 320;   // a decoding slot's next window, the prologue's `min_cells` slack

void headroom() {
    check(kv_pregrow_headroom(0, grow) == 0, "headroom: no tokens, no headroom");
    check(kv_pregrow_headroom(-5, grow) == 0, "headroom: nothing read, no headroom");
    check(kv_pregrow_headroom(1000, 0) == 0, "headroom: no grow grid, no headroom");
    check(kv_pregrow_headroom(1, grow) == grow, "headroom: one token still costs a grow block");
    check(kv_pregrow_headroom(16, grow) == grow, "headroom: the 1/16 estimate: 16 tokens are one cell, under a block");
    check(kv_pregrow_headroom(17, grow) == grow, "headroom: 17 tokens are two cells, still one block");
    check(kv_pregrow_headroom(4096, grow) == 256, "headroom: 4096 tokens are 256 cells, exactly one block");
    check(kv_pregrow_headroom(4097, grow) == 2 * grow, "headroom: one token over a block's tokens rounds up to two");
    check(kv_pregrow_headroom(95063, grow) == 6144, "headroom: the measured 95063-token read costs 6144 cells (1/16, rounded to 256)");
    check(kv_pregrow_headroom(95063, 4096) == 8192, "headroom: the same read on the pool's 4096-cell grid is two blocks");
    check(kv_pregrow_headroom(131072, grow) == 8192, "headroom: 131072 tokens are exactly the cap, and a whole number of blocks");
    check(kv_pregrow_headroom(131073, grow) == 8192, "headroom: one token over the cap: the cap wins over the next block");
    check(kv_pregrow_headroom(260000, grow) == kPreGrowCapCells, "headroom: a 260000-token read is capped at 8192");
    check(kv_pregrow_headroom(260000, 4096) == kPreGrowCapCells, "headroom: the cap holds on the 4096-cell grid too");
    check(kv_pregrow_headroom(260000, 16384) == kPreGrowCapCells,
          "headroom: on a grid that does not divide the cap (16384) the cap is the ask: a per-slot cell ceiling, not a grid step");
    check(kv_pregrow_headroom((int64_t) 1 << 40, grow) == kPreGrowCapCells, "headroom: no read, however huge, buys past the cap");
}

void park_policy() {
    check(kv_park_policy(true, false) == KvPark::Here, "park: a command-thread fit parks them here, as it always did");
    check(kv_park_policy(false, false) == KvPark::Ask, "park: card 0's round worker asks the command thread, as it always did");
    check(kv_park_policy(true, true) == KvPark::None, "park: no_park wins over may_park: the pre-grow parks nothing");
    check(kv_park_policy(false, true) == KvPark::None, "park: no_park skips the ask too: a park waited for is still a park");
    check(kv_parks(KvPark::Here) && kv_parks(KvPark::Ask), "park: Here and Ask both park, as before");
    check(!kv_parks(KvPark::None), "park: None parks at neither shortfall: neither the one before the shrink nor the one at the floor");
}

void target() {
    check(kv_pregrow_target(1000, window, 12032, 1 << 20, 1 << 20) == 1000 + window + 12032,
          "target: the slot's window plus the headroom");
    check(kv_pregrow_target(1000, window, 12032, 5000, 1 << 20) == 5000, "target: capped at the slot's context");
    check(kv_pregrow_target(1000, window, 12032, 1 << 20, 4000) == 4000, "target: capped at the session's max_cells");
    check(kv_pregrow_target(1000, window, 12032, 5000, 4000) == 4000, "target: both caps: the smaller of the two");
    check(kv_pregrow_target(4900, window, 12032, 5000, 1 << 20) == 5000,
          "target: a slot near its context limit is asked for the cap, never past it");
    check(kv_pregrow_target(5000, window, 12032, 5000, 1 << 20) == 5000,
          "target: a slot already at its cap asks for the cap (nothing to grow)");
    check(kv_pregrow_target(1000, window, 0, 1 << 20, 1 << 20) == 1000 + window,
          "target: no headroom leaves the plain window ask");
}

void verdict() {
    check(kv_pregrow_verdict(true, false) == KvFitVerdict::Fit, "verdict: a fit that grew the cells is a fit");
    check(kv_pregrow_verdict(true, true) == KvFitVerdict::Fit,
          "verdict: a fit that reached its target after the cache was short is still a fit");
    check(kv_pregrow_verdict(false, true) == KvFitVerdict::Soft,
          "verdict: the expert cache's floor refusing the headroom is soft: the slot waits for the read");
    check(kv_pregrow_verdict(false, false) == KvFitVerdict::Hard,
          "verdict: any other refusal is the room gone on the request: hard");
}
}  // namespace

int main() {
    headroom();
    target();
    verdict();
    park_policy();
    return failures == 0 ? 0 : 1;
}
