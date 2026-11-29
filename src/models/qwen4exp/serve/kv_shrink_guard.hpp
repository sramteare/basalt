// src/models/qwen4exp/serve/kv_shrink_guard.hpp - whether an expert-cache shrink takes experts out of VRAM:
// the host residency table lists one in a slot at or past the shrink's live count (the kNotResident marker is
// below every live count, so it never reads as a loss).  Pure: no cache, no clock, no logging - the elastic-KV
// fit (serve/kv.cpp) and the VRAM command (serve/memory.cpp) scan their own tables with it before shrinking;
// under --exp sanitize_waits=1 a loss is refused (the doorbell window needs the host mid-graph).
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::models::qwen4exp::serve {

inline bool shrink_loses_experts(const std::vector<int32_t>& host_res, int64_t live) {
    for (const int32_t r : host_res)
        if ((int64_t) r >= live) return true;
    return false;
}

}  // namespace basalt::models::qwen4exp::serve
