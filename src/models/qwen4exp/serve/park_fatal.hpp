// src/models/qwen4exp/serve/park_fatal.hpp - whether a prompt read that failed on a BYIELD park kills the engine or
// only its own request.  Pure: serve/qfn_prompt.cpp hands it what it knows about the failure - that park_read's
// copy into the slot (serve/prompt.cpp) is what failed, whether a batch window failed, whether the CUDA context
// has an error still pending - and takes its branch from the answer.  A failed park poisons no CUDA state and
// stopped no slot: copy_to_slot's refusal leaves the read on command-thread state that the request's own end
// unwinds (prompt_end refills the loan, then complete() prints one ERR from kv_stop and no DONE), while the
// decoding slots never saw the read's buffers.  A batch window failure (batch_fatal) and a pending CUDA error stay
// fatal exactly as before, and so is every other failure - the loan refill that runs before the park among them:
// it fails on a cause as deterministic as the room the park missed, so prompt_end's own refill fails on it too and
// ends the engine; pretending otherwise would only delay that with a request that cannot be answered.
#pragma once

namespace basalt::models::qwen4exp::serve {

/// Whether this prompt read's failure ends the engine.  Only a failed BYIELD park spares it: nothing CUDA-poisoned
/// and no batch window was lost, so the request ends with the reason (Request::kv_stop) and the slots go on.
/// `cuda_error_pending` is `cudaPeekAtLastError() != cudaSuccess`: it sees only an error still pending (a sticky
/// one, or one no earlier call has read out with `cudaGetLastError()`).  A non-sticky error already read on the
/// park's path (kv.cpp's move_routed_below and kv_drain use `cudaGetLastError()`) leaves the context usable, so
/// such a failure ending only the request is safe.
inline bool park_failure_fatal(bool park_failed, bool batch_fatal, bool cuda_error_pending) {
    return batch_fatal || cuda_error_pending || !park_failed;
}

}  // namespace basalt::models::qwen4exp::serve
