// tests/models/qwen4exp/serve/kv_wait_stat_test.cpp - the card 0 K/V wait's reason log (kv_wait_stat.hpp): the
// verdicts and the loan/park/other ms split for a wait that is (L) only, (P) only, (O) only, (L) then (P) then
// (L), (P) then (L)
// then (P), (L) then (O) then (P), one that ends
// at the expert cache's floor, a stop that never waited (no End line), a cancelled wait (reset: silent, the
// next wait starts fresh) and a second wait after an End (fresh totals).  Host only: round_prologue itself runs
// only on the engine's card threads.
#include "models/qwen4exp/serve/kv_wait_stat.hpp"

#include <cstdint>
#include <cstdio>

using basalt::models::qwen4exp::serve::KvWaitStat;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// ns for the visit timestamps: 1 ms = 1e6 ns
constexpr int64_t ms(int64_t m) { return m * 1000000; }

void loan_only() {
    KvWaitStat st;
    check(st.visit(ms(0), true, KvWaitStat::Loan, false) == KvWaitStat::Start, "L: first round starts");
    check(st.visit(ms(2), true, KvWaitStat::Loan, false) == KvWaitStat::Stay, "L: same reason stays");
    check(st.loan_ms == 2.0 && st.park_ms == 0.0, "L: two ms of loan so far");
    check(st.visit(ms(5), false, KvWaitStat::Loan, true) == KvWaitStat::End, "L: fit_ok ends it");
    check(st.loan_ms == 5.0 && st.park_ms == 0.0, "L: the whole wait was loan");
}

void park_only() {
    KvWaitStat st;
    check(st.visit(ms(0), true, KvWaitStat::Park, false) == KvWaitStat::Start, "P: first round starts");
    check(st.visit(ms(1), true, KvWaitStat::Park, false) == KvWaitStat::Stay, "P: same reason stays");
    check(st.visit(ms(1), false, KvWaitStat::Park, true) == KvWaitStat::End, "P: the floor stop ends it");
    check(st.loan_ms == 0.0 && st.park_ms == 1.0, "P: the whole wait was park");
}

void loan_then_park() {
    KvWaitStat st;
    check(st.visit(ms(0), true, KvWaitStat::Loan, false) == KvWaitStat::Start, "L-P: the (L) line goes once");
    check(st.visit(ms(4), true, KvWaitStat::Park, false) == KvWaitStat::Turn, "L-P: the (P) line goes too");
    check(st.loan_ms == 4.0 && st.park_ms == 0.0, "L-P: four ms of loan attributed");
    check(st.visit(ms(9), true, KvWaitStat::Loan, false) == KvWaitStat::Stay, "L-P: back to (L), no second line");
    check(st.loan_ms == 4.0 && st.park_ms == 5.0, "L-P: five ms of park attributed");
    check(st.visit(ms(12), false, KvWaitStat::Loan, true) == KvWaitStat::End, "L-P: the fit ends it");
    check(st.loan_ms == 7.0 && st.park_ms == 5.0, "L-P: the split adds up to the 12 ms");
}

void park_loan_park() {
    KvWaitStat st;
    check(st.visit(ms(0), true, KvWaitStat::Park, false) == KvWaitStat::Start, "P-L-P: the (P) line goes once");
    check(st.visit(ms(3), true, KvWaitStat::Loan, false) == KvWaitStat::Turn, "P-L-P: the (L) line goes too");
    check(st.loan_ms == 0.0 && st.park_ms == 3.0, "P-L-P: three ms of park attributed");
    check(st.visit(ms(7), true, KvWaitStat::Park, false) == KvWaitStat::Stay, "P-L-P: back to (P), no second line");
    check(st.loan_ms == 4.0 && st.park_ms == 3.0, "P-L-P: four ms of loan attributed");
    check(st.visit(ms(10), false, KvWaitStat::Park, true) == KvWaitStat::End, "P-L-P: the fit ends it");
    check(st.loan_ms == 4.0 && st.park_ms == 6.0, "P-L-P: the split adds up to the 10 ms");
}

void end_then_fresh() {
    KvWaitStat st;
    check(st.visit(ms(0), true, KvWaitStat::Loan, false) == KvWaitStat::Start, "fresh: the first wait starts");
    check(st.visit(ms(6), false, KvWaitStat::Loan, true) == KvWaitStat::End, "fresh: it ends");
    st.reset();   // the caller's reset after logging the split line
    check(st.visit(ms(10), true, KvWaitStat::Loan, false) == KvWaitStat::Start, "fresh: the second wait starts");
    check(st.loan_ms == 0.0 && st.park_ms == 0.0, "fresh: the second wait starts with fresh totals");
    check(st.visit(ms(13), false, KvWaitStat::Loan, true) == KvWaitStat::End, "fresh: the second wait ends");
    check(st.loan_ms == 3.0 && st.park_ms == 0.0, "fresh: its total is its own 3 ms only");
}

void other_only() {
    KvWaitStat st;
    check(st.visit(ms(0), true, KvWaitStat::Other, false) == KvWaitStat::Start, "O: first round starts");
    check(st.visit(ms(3), true, KvWaitStat::Other, false) == KvWaitStat::Stay, "O: same reason stays");
    check(st.visit(ms(4), false, KvWaitStat::Other, true) == KvWaitStat::End, "O: the fit ends it");
    check(st.loan_ms == 0.0 && st.park_ms == 0.0 && st.other_ms == 4.0, "O: the whole wait was the guard reason");
}

void loan_other_park() {
    KvWaitStat st;
    check(st.visit(ms(0), true, KvWaitStat::Loan, false) == KvWaitStat::Start, "L-O-P: the (L) line goes once");
    check(st.visit(ms(2), true, KvWaitStat::Other, false) == KvWaitStat::Turn, "L-O-P: the (O) line goes too");
    check(st.visit(ms(5), true, KvWaitStat::Park, false) == KvWaitStat::Turn, "L-O-P: the (P) line goes too");
    check(st.loan_ms == 2.0 && st.other_ms == 3.0 && st.park_ms == 0.0, "L-O-P: 2 ms of loan, 3 ms of guard");
    check(st.visit(ms(9), false, KvWaitStat::Park, true) == KvWaitStat::End, "L-O-P: the fit ends it");
    check(st.loan_ms == 2.0 && st.other_ms == 3.0 && st.park_ms == 4.0, "L-O-P: the split adds up to the 9 ms");
}

void stop_without_waiting() {
    KvWaitStat st;
    check(st.visit(ms(0), false, KvWaitStat::Loan, true) == KvWaitStat::Stay, "floor: a stop with no wait ends nothing");
}

void cancelled_then_fresh() {
    KvWaitStat st;
    check(st.visit(ms(0), true, KvWaitStat::Loan, false) == KvWaitStat::Start, "cancel: a wait is running");
    st.reset();   // slot_activating's reset: the wait died with the slot, no line went out
    check(st.visit(ms(3), false, KvWaitStat::Loan, false) == KvWaitStat::Stay, "cancel: a quiet round stays");
    check(st.loan_ms == 0.0 && st.park_ms == 0.0, "cancel: the totals were dropped in silence");
    check(st.visit(ms(5), true, KvWaitStat::Park, false) == KvWaitStat::Start, "cancel: the next wait starts fresh");
    check(st.park_ms == 0.0, "cancel: fresh totals, no time of the dead wait in them");
}
}  // namespace

int main() {
    loan_only();
    park_only();
    other_only();
    loan_then_park();
    park_loan_park();
    loan_other_park();
    stop_without_waiting();
    cancelled_then_fresh();
    end_then_fresh();
    return failures == 0 ? 0 : 1;
}
