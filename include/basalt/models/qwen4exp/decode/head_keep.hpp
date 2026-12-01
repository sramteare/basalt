// include/basalt/models/qwen4exp/decode/head_keep.hpp - the two-stage head's kept list length, as a pure decision.
//
// Verifier::head_keep()'s decision (see sampling.cpp) with every input turned into a parameter, so a run_solo window
// can decide from the caller's SamplerParams instead of the verifier's sampling members (K17b), and a CPU test can
// pin the table.  The header includes only the kernel constants the decision reads: SamplerParams and
// sampler_list_len from sampler.hpp, kQ80pKeepMax from q80_vhead.hpp.
#pragma once

#include "basalt/kernels/sampler.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"

namespace basalt::core {

/// The kept list length for the window about to launch.  `has_hist`: the window has penalty-history rows;
/// `head_sampling`: the window runs the request's head sampling.  A greedy pick with nothing rewriting its logits is
/// the recorded argmax (1); a logit bias or active penalties over a history read every row (0); a sampled request
/// keeps its own list while the two-stage head can keep it whole, and falls back to exact (0) when wider.
inline int head_keep_for(const basalt::kernels::SamplerParams& sp, bool has_hist, bool head_sampling, int n_vocab) {
    using namespace basalt::kernels;
    if (!head_sampling) return 1;   // the recorded greedy pick only
    if (sp.logit_bias != nullptr) return 0;
    if (has_hist && sp.penalty_last_n > 0 &&
        (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f))
        return 0;
    if (sp.greedy || sp.temperature <= 0.0f) return 1;
    const int n = sampler_list_len(sp.top_k, n_vocab);
    return n <= kQ80pKeepMax ? n : 0;
}

}  // namespace basalt::core
