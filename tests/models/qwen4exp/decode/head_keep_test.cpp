// tests/models/qwen4exp/decode/head_keep_test.cpp - the pure head_keep_for decision (host only): the kept list
// length of the two-stage verify head per sampling (extracted from Verifier::head_keep for run_solo's
// caller-supplied sampling, K17b).  A greedy pick nothing rewrites keeps the recorded argmax (1); a logit bias or an
// active penalty over a history reads the exact head (0); a sampled request keeps its own list while the head can
// keep it whole, and a wider one (top_k off or above kQ80pKeepMax) falls back to exact (0).
#include "basalt/models/qwen4exp/decode/head_keep.hpp"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

basalt::kernels::SamplerParams greedy_off() {   // greedy, penalties off, no bias
    basalt::kernels::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    return sp;
}

}  // namespace

int main() {
    using basalt::core::head_keep_for;
    using basalt::kernels::sampler_list_len;
    using basalt::kernels::SamplerParams;
    constexpr int nv = 151936;   // the qwen4exp vocabulary
    check(head_keep_for(greedy_off(), false, true, nv) == 1, "greedy, unpenalized: 1 (the recorded pick)");
    SamplerParams pen = greedy_off();
    pen.penalty_last_n = 64;
    pen.penalty_repeat = 1.1f;
    check(head_keep_for(pen, true, true, nv) == 0, "penalized greedy with a history: 0 (exact head)");
    check(head_keep_for(pen, false, true, nv) == 1, "penalized greedy without a history: 1");
    check(head_keep_for(greedy_off(), true, true, nv) == 1, "a history with penalties off: 1");
    const float bias_row[1] = {0.0f};   // head_keep_for only asks whether the pointer is set
    SamplerParams biased = greedy_off();
    biased.logit_bias = bias_row;
    check(head_keep_for(biased, false, true, nv) == 0, "logit bias: 0 (exact head)");
    SamplerParams sam;   // the default: sampled, top_k 20
    check(head_keep_for(sam, false, true, nv) == sampler_list_len(sam.top_k, nv), "sampled top_k 20: the list");
    sam.top_k = 64;
    check(head_keep_for(sam, false, true, nv) == sampler_list_len(sam.top_k, nv), "sampled top_k 64: the list");
    sam.top_k = 0;
    check(head_keep_for(sam, false, true, nv) == 0, "sampled wide list (top_k off): 0 (exact head)");
    sam.top_k = 100;
    check(head_keep_for(sam, false, true, nv) == 0, "sampled top_k 100 (> kQ80pKeepMax): 0 (exact head)");
    sam.top_k = 20;
    check(head_keep_for(sam, true, false, nv) == 1, "head sampling off: 1 whatever the sampling");
    if (failures != 0) std::printf("head_keep_test: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
