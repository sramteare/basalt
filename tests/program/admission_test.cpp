// tests/program/admission_test.cpp - the --batch admission's pure decisions (program/serve/admission.hpp):
// who gets its first token from the slot's first batch window, the continuation test, BADM, the no-fold rule.
#include "program/serve/admission.hpp"

#include <cstdio>

using basalt::program::serve::admission_badm;
using basalt::program::serve::admission_cont;
using basalt::program::serve::admits_first_in_batch;
using basalt::program::serve::read_fold_p0;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    // --- admits_first_in_batch(admit_slot, in_slot, pool, stages, admit_max_new)
    check(admits_first_in_batch(3, false, true, false, 4), "a pool BGEN admission takes its first token in the batch window");
    check(!admits_first_in_batch(-1, false, true, false, 4), "a plain GEN (no admit_slot) never does");
    check(!admits_first_in_batch(-1, false, false, false, 4), "a plain GEN without pool never does");
    check(!admits_first_in_batch(2, true, true, false, 4), "SGEN / solo_req / one-GPU in_slot keep their own path");
    check(!admits_first_in_batch(2, false, false, false, 4), "an admission without pool (first_in_batch off) is today's solo path");
    check(!admits_first_in_batch(2, false, true, true, 4), "a layer split has no replica pool and decodes solo");
    check(!admits_first_in_batch(2, false, true, false, 1), "a 1-token BGEN stays on the solo path: GEN 1, BADM 0, no copy");
    check(!admits_first_in_batch(2, false, true, false, 0), "max_new 0 never takes the batch window");
    check(admits_first_in_batch(2, false, true, false, 2), "a 2-token pool BGEN takes its first token in the batch window");

    // --- admission_cont: the one-GPU in_slot path, today's rule unchanged
    check(admission_cont(false, true, false, 0, 1, "stop", true), "in_slot continues: nothing produced, max_new 1, finish stop");
    check(!admission_cont(false, true, true, 5, 8, "length", true), "in_slot: a cancelled request does not continue");
    check(!admission_cont(false, true, false, 0, 8, "length", false), "in_slot: no continuation when the session is not at the prompt end");

    // --- admission_cont: the pool first_in_batch path
    check(admission_cont(true, false, false, 0, 4, "stop", true), "first_in_batch continues with nothing produced");
    check(!admission_cont(true, false, false, 0, 1, "stop", true), "first_in_batch restates the predicate: it only holds with max_new > 1");
    check(!admission_cont(true, false, false, 0, 0, "length", true), "first_in_batch with max_new 0 does not continue");
    check(!admission_cont(true, false, true, 0, 4, "length", true), "first_in_batch: cancelled does not continue");
    check(!admission_cont(true, false, false, 0, 4, "length", false), "first_in_batch: no continuation without the whole prompt live");
    check(admission_cont(true, false, false, 1, 4, "length", true), "first_in_batch ignores produced_n");

    // --- admission_cont: today's solo admission path, unchanged
    check(admission_cont(false, false, false, 1, 4, "length", true), "solo: token 1 made, more wanted, stopped at max_new");
    check(!admission_cont(false, false, false, 1, 1, "length", true), "solo: max_new 1 ends the request (no max_new > 1)");
    check(!admission_cont(false, false, false, 2, 4, "length", true), "solo: two tokens means it did not run the solo GEN 1");
    check(!admission_cont(false, false, false, 0, 4, "length", true), "solo: nothing produced does not continue");
    check(!admission_cont(false, false, false, 1, 4, "stop", true), "solo: an end-of-turn finish ends the request");
    check(!admission_cont(false, false, true, 1, 4, "length", true), "solo: cancelled does not continue");
    check(!admission_cont(false, false, false, 1, 4, "length", false), "solo: no continuation without the whole prompt live");
    check(admission_cont(false, false, false, 1, 4, "lengthextra", true) == false, "only the exact finish length continues");
    // a 1-token BGEN on the solo path (first_in_batch false by the predicate): the request answers its token itself
    check(!admission_cont(false, false, false, 1, 1, "length", true), "the 1-token solo admission does not continue");
    check(admission_badm(false, false, admission_cont(false, false, false, 1, 1, "length", true)) == 0,
          "the 1-token solo admission answers BADM 0 and the slot is not activated");

    // --- admission_badm
    check(admission_badm(false, true, true) == 2, "in_slot activation is BADM 2 (nothing produced yet)");
    check(admission_badm(true, false, true) == 2, "first_in_batch activation is BADM 2");
    check(admission_badm(false, false, true) == 1, "the solo path activates with BADM 1 (token 1 made)");
    check(admission_badm(true, false, false) == 0, "no continuation is BADM 0, first_in_batch or not");
    check(admission_badm(false, true, false) == 0, "in_slot without continuation is BADM 0");

    // --- read_fold_p0: the no-fold rule
    check(read_fold_p0(false, 1000, 768) == 768, "a solo read folds the prompt tail into its first window from the chunk edge");
    check(read_fold_p0(true, 1000, 768) == 999, "a first_in_batch read passes the fold: fold_p0 = n - 1");
    check(read_fold_p0(true, 1000, 768) - 768 >= 0 && 1000 - 1 - read_fold_p0(true, 1000, 768) == 0,
          "with fold_p0 = n - 1 the read forces 0 prompt rows into the first batch window");
    check(1000 - 1 - read_fold_p0(false, 1000, 768) == 231, "a solo read folds 231 prompt rows into its first window");
    check(read_fold_p0(true, 5, 4) == 4, "a prompt that would not fold anyway reads the same");

    std::printf("%d failures\n", failures);
    return failures != 0;
}
