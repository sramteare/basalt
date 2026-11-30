// tests/program/read_done_test.cpp - DONE's read-card field (program/serve/read_done.hpp): the card index when
// the request read prompt tokens, -1 when it read none, -2 reserved and never produced.
#include "program/serve/read_done.hpp"

#include <cstdio>

using basalt::program::serve::done_read_card;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    // --- nothing read (read_n 0 or negative): -1 whatever the card
    check(done_read_card(0, 0) == -1, "read_n 0 on card 0 read none: -1");
    check(done_read_card(0, 1) == -1, "read_n 0 on card 1 read none: -1");
    check(done_read_card(-1, 0) == -1, "a negative read_n on card 0 is -1");
    check(done_read_card(-1, 1) == -1, "a negative read_n on card 1 is -1");

    // --- read at least one token: the card index
    check(done_read_card(1, 0) == 0, "read_n 1 on card 0 gives 0");
    check(done_read_card(1, 1) == 1, "read_n 1 on card 1 gives 1");
    check(done_read_card(1, 3) == 3, "read_n 1 on card 3 gives 3");
    check(done_read_card(1000000000000LL, 0) == 0, "a large read_n on card 0 gives 0");
    check(done_read_card(1000000000000LL, 1) == 1, "a large read_n on card 1 gives 1");
    check(done_read_card(1000000000000LL, 3) == 3, "a large read_n on card 3 gives 3");

    // --- -2 is reserved for a read on more than one card: never produced here
    check(done_read_card(1, 0) != -2, "a read on one card never gives -2");
    check(done_read_card(0, 0) != -2, "a request that read none gives -1, not the reserved -2");

    std::printf("%d failures\n", failures);
    return failures != 0;
}
