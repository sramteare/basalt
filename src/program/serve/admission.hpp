// src/program/serve/admission.hpp - the pure part of a --batch admission's decisions: which request gets its
// first token from the slot's first batch window, the continuation test at request_finish.cpp, and the BADM code
// that tells the server.  Header-only and side-effect free, so tests/program/admission_test.cpp runs it on the CPU.
#pragma once

#include <cstdint>
#include <cstring>

namespace basalt::program::serve {

/// True for a request whose first token the slot's first batch window will make, read to the prompt's last
/// token on card 0's solo session and copied into the slot (BADM 2): gpu-mode pool's BGEN admission.  One GPU
/// without pool does the same thing with the read running in the slot itself (in_slot, request_restore.cpp), so
/// this is only the pool copy: no slot (a plain GEN), the slot's own session (in_slot, a SGEN solo_req
/// included), a layer split (stages: no replica pool, and the request decodes solo anyway) or a max_new of 1
/// is false here.  A 1-token BGEN stays on the solo path: its solo window makes the one token, the request
/// answers it itself and BADM says 0 with no copy - the batch would make exactly one token in one round and
/// the copy would replace the reply the request could just as well finish.
inline bool admits_first_in_batch(int admit_slot, bool in_slot, bool pool_mode, bool stages,
                                  long long admit_max_new) {
    return admit_slot >= 0 && !in_slot && pool_mode && !stages && admit_max_new > 1;
}

/// Whether the admitted request continues in its slot (request_finish.cpp `cont`).  in_slot: the slot holds the
/// prompt and its first window makes token 1, so nothing about this request's decode matters - only that it was
/// not cancelled and the session stands at the prompt end.  first_in_batch: the same after the copy, with the
/// predicate's own precondition restated (admits_first_in_batch only holds with admit_max_new > 1: a 1-token
/// BGEN stays solo).  The solo path's rule (today's pool admission, unchanged): the solo window made exactly
/// token 1 and max_new wants more.
inline bool admission_cont(bool first_in_batch, bool in_slot, bool cancelled, long long produced_n,
                           long long admit_max_new, const char* finish, bool live_at_p) {
    if (cancelled || !live_at_p) return false;
    if (in_slot) return true;
    if (first_in_batch) return admit_max_new > 1;
    return produced_n == 1 && admit_max_new > 1 && std::strcmp(finish, "length") == 0;
}

/// The BADM <slot> <code> line: 1 = the request made token 1 and the slot continues from it; 2 = the request
/// produced nothing and the slot's first window will make token 1; 0 = the request ends here.
inline int admission_badm(bool first_in_batch, bool in_slot, bool cont) {
    return cont ? (in_slot || first_in_batch ? 2 : 1) : 0;
}

/// The fold start of the windowed last part of a prompt read (qfn_prompt.cpp read_to): a solo read stops at the
/// chunk edge p0 and folds the rest into its first decode window, which forces those prompt rows; a batch
/// window cannot force prompt rows, so a first_in_batch read passes this and gets n - 1: fold_p0 = n - 1, the
/// window forces no prompt row (0 folded) and the read runs to the prompt's last token.
inline int64_t read_fold_p0(bool first_in_batch, int64_t n, int64_t p0) {
    return first_in_batch ? n - 1 : p0;
}

}  // namespace basalt::program::serve
