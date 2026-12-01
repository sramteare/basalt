// prefill_layout_test - the prompt path's buffer layout against its sizing, without allocating device memory.
// `Prefill::bytes_needed` counts every buffer `init` carves, and the attention half's, the MoE half's and the
// hyper-connection rows' scratch share one region sized as the largest of them; `Prefill::layout_fits` carves the
// same sequence over a region of exactly that count and fails when a buffer or an aliased set overruns it.  Swept over
// chunk sizes around every threshold (the FP4 minimum, the streamed walk, the largest chunk), with and without an
// expert source, a resident and a streamed KV, and the ring depths.  The expert layout is process-wide, so the layout
// is the argument: nvfp4 (every layer NVFP4 with a tail: the FP4 path), mixed (NVFP4 and K-quant layers),
// kquant (Q4_K / Q5_1) and q2 (no native layout, as in the IQ and Q2_0 packs).  Needs a CUDA device for the MMQ plan (exit 77 without).
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::prefill::detail { bool fused_ring(); }   // the deep-ring switch, defined layout.cpp:37: declared
                                                           // only in the internal prefill/common.hpp:46, never in
                                                           // the public prefill/prefill.hpp the test includes

namespace {
namespace cpu = basalt::kernels::cpu;
using basalt::prefill::Prefill;

constexpr int kNvfp4 = 40, kQ4K = 12, kQ51 = 7;

bool load_layout(const std::string& mode, int64_t layers, std::string& err) {
    if (mode == "q2") return true;   // no layout: the IQ and Q2_0 packs'
    std::ostringstream t;
    t << "# experts v6: test\n";
    uint64_t off = 0;
    for (int64_t l = 0; l < layers; ++l) {
        int gt = kNvfp4, dt = kNvfp4;
        if (mode == "kquant") { gt = kQ4K; dt = kQ51; }
        if (mode == "mixed" && l % 2 == 1) { gt = kQ4K; dt = kQ51; }
        cpu::NativeFmt f;
        if (!cpu::native_fmt(gt, dt, 2560, 640, f, err)) return false;
        t << l << ' ' << gt << ' ' << dt << ' ' << off << ' ' << f.bytes << '\n';
        off += f.bytes * 512;
    }
    return cpu::expert_layout_load_text(t.str(), layers, 512, err, 2560, 640);
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const std::string mode = argc > 1 ? argv[1] : "nvfp4";
    basalt::core::ModelGeometry g;
    std::string err;
    if (!load_layout(mode, g.n_layers, err)) {
        std::printf("layout %s: %s\n", mode.c_str(), err.c_str());
        return 1;
    }
    int fails = 0, cases = 0;
    uint64_t worst_headroom = ~0ull;
    for (int kv_mode : {0, 1}) {
        basalt::core::SessionState ss;
        basalt::core::QsaState qs;
        qs.max_cells = 300000;
        qs.kv_mode = kv_mode;
        qs.kv_int8 = true;
        qs.n_pages = 1024;
        ss.qsa_states = &qs;
        for (int64_t stream_min : {int64_t{1024}, int64_t{6144}}) {
            Prefill::set_stream_all_min(stream_min);
            // the depth is the argument now (RD): the sweep passes it where the setter used to store it; 9 clamps
            // to STAGE + 1 exactly as the old setter clamped its store
            for (int ring : {9, 40, 256, 384}) {
                for (int64_t T : {1, 63, 256, 1023, 1024, 1025, 2048, 4096, 6143, 6144, 8192, 16384, 16385, 32768}) {
                    for (bool src : {true, false}) {
                        uint64_t used = 0, cap = 0;
                        const bool ok = Prefill::layout_fits(g, ss, T, src, &used, &cap, ring);
                        ++cases;
                        if (cap >= used) worst_headroom = std::min<uint64_t>(worst_headroom, cap - used);
                        if (!ok) {
                            ++fails;
                            std::printf("  FAIL layout=%s kv_mode=%d stream_min=%lld ring=%d T=%lld src=%d: used %llu of %llu\n",
                                        mode.c_str(), kv_mode, (long long) stream_min, ring, (long long) T, (int) src,
                                        (unsigned long long) used, (unsigned long long) cap);
                        }
                    }
                }
            }
            // two depths at once give two sizes, no setter: what used to race on the global is priced apart now.
            // T >= 16384 so the ring is capped by the depth, not the chunk: the wide depth's ring is
            // kPrefillRingDeep's 384, or kPrefillRing's 256 while fused_ring() turns the deep ring off (common.hpp:52);
            // either way it is above the narrow 64.  Either order, stable.
            const int64_t T = 32768;
            const int wide = Prefill::kRingFullDepth, narrow = 64;   // alone (full) and beside (kRingDecoding)
            const uint64_t wide_a = Prefill::bytes_needed(g, ss, T, wide);
            const uint64_t narrow_a = Prefill::bytes_needed(g, ss, T, narrow);
            const uint64_t narrow_b = Prefill::bytes_needed(g, ss, T, narrow);
            const uint64_t wide_b = Prefill::bytes_needed(g, ss, T, wide);
            const int64_t apart = Prefill::ring_slots_for(T, wide) - Prefill::ring_slots_for(T, narrow);
            const uint64_t slot = (cpu::expert_layout().max_blob + 511) & ~255ull;   // one ring slot's sized take
            ++cases;
            if (apart <= 0 || wide_a != wide_b || narrow_a != narrow_b || wide_a <= narrow_a ||
                wide_a - narrow_a != (uint64_t) apart * slot) {
                ++fails;
                std::printf("  FAIL two-depths layout=%s kv_mode=%d stream_min=%lld: %llu (full) vs %llu (%d),"
                            " %lld slots apart\n",
                            mode.c_str(), kv_mode, (long long) stream_min, (unsigned long long) wide_a,
                            (unsigned long long) narrow_a, narrow, (long long) apart);
            }
            // pinned rows: an ABSOLUTE ring-slot count at each call-site family's depth-now against the count the
            // old code gave; the previous equality leg could never fail (it passed the same depth twice, or 1 << 20
            // against 384, which the clamp makes equal).  Derived from src/models/qwen4exp/prefill/common.hpp:
            // 22,25,49-54: STAGE 32, kAheadSlots 64, kPrefillRing 256, kPrefillRingDeep 384, floor STAGE + 1 = 33,
            // and the deep ring needs T >= 16384 && !fused_ring(): at 1024 the full depth rings
            // STAGE + 2 * ahead_slots(1024) = 32 + 2 * min(64, 32) = 96 under stream_min 6144 and kPrefillRing's
            // 256 under 1024 (too small to be deep); at 32768 it is 384, or 256 while fused_ring() (common.hpp:52)
            // turns the deep ring off - not in the public header, but defined at layout.cpp:37 in the linked
            // library, so the re-declaration above observes it.  64 clamps below all of them.
            auto pin = [&](const char* site, int64_t t, int depth_now, int64_t want_slots) {
                ++cases;
                const int64_t got = Prefill::ring_slots_for(t, depth_now);
                if (got != want_slots) {
                    ++fails;
                    std::printf("  FAIL pin layout=%s %s T=%lld: depth %d rings %lld slots, not %lld\n",
                                mode.c_str(), site, (long long) t, depth_now, (long long) got, (long long) want_slots);
                }
                ++cases;   // sensitivity kept from before: a size that ignores depth fails here even where slots match
                const int other = depth_now == narrow ? wide : narrow;
                if (Prefill::bytes_needed(g, ss, t, depth_now) == Prefill::bytes_needed(g, ss, t, other)) {
                    ++fails;
                    std::printf("  FAIL pin layout=%s %s T=%lld: depth %d does not size off %d\n",
                                mode.c_str(), site, (long long) t, depth_now, other);
                }
            };
            const int64_t want_full_1024 = stream_min > 1024 ? 96 : 256;
            const int64_t want_full_deep = basalt::prefill::detail::fused_ring() ? 256 : 384;
            // QfnRuntime::kRingDecoding (the serve constant, 64) is not reachable: this test links only the prefill
            // library, so the beside/pick rows pin 64, the number the old setter had stored there.
            pin("lend alone (prompt.cpp:210)", 1024, wide, want_full_1024);
            pin("lend beside (prompt.cpp:210)", 1024, narrow, 64);
            pin("start-up/init (lifecycle.cpp:176)", 32768, wide, want_full_deep);
            pin("the pick (qfn_restore.cpp:114)", 1024, narrow, 64);
            pin("loan plan/floor/ceiling (memory.cpp:15)", 1024, wide, want_full_1024);
            // the old setter clamped its stored value into [STAGE + 1, kPrefillRingDeep]: the argument clamp must
            // reproduce both ends.  The floor row fails if the lower bound goes (9 would ring 9, not STAGE + 1):
            ++cases;
            if (Prefill::ring_slots_for(6144, 9) != 33) {     // 6144 is >= both stream_mins
                ++fails;
                std::printf("  FAIL clamp floor layout=%s: depth 9 at 6144 does not ring 33 slots\n", mode.c_str());
            }
            // and the top row fails if the upper clamp used kPrefillRing (256) rather than kPrefillRingDeep: the
            // old default's 1 << 20 store keeps 384 while the deep ring is on (both 256 under fused_ring(), where
            // this row and the two 32768 pins cannot tell the two clamps apart).
            ++cases;
            if (Prefill::ring_slots_for(32768, 1 << 20) != want_full_deep) {
                ++fails;
                std::printf("  FAIL clamp top layout=%s: 1 << 20 at 32768 does not ring %lld slots\n",
                            mode.c_str(), (long long) want_full_deep);
            }
            ++cases;   // the racing rows of the equivalence table: the pick always sees 64 now, the plan always full
            if (Prefill::bytes_needed(g, ss, T, wide) == Prefill::bytes_needed(g, ss, T, narrow)) {
                ++fails;
                std::printf("  FAIL racing rows layout=%s: full and kRingDecoding price the same\n", mode.c_str());
            }
        }
        ss.qsa_states = nullptr;
    }
    std::printf("layout %s: %d cases, %d failed, least headroom %llu B\n", mode.c_str(), cases, fails,
                (unsigned long long) (worst_headroom == ~0ull ? 0 : worst_headroom));
    return fails ? 1 : 0;
}
