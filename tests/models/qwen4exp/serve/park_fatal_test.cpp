// tests/models/qwen4exp/serve/park_fatal_test.cpp - the fatal verdict of a failed BYIELD park (park_fatal.hpp): a
// park failure ends only its own request when nothing poisoned the CUDA context and no batch window was lost,
// while a lost batch window, a pending CUDA error, or a failure that was no park keeps the old fatal path.
// Host only.
#include "models/qwen4exp/serve/park_fatal.hpp"

#include <cstdio>

using basalt::models::qwen4exp::serve::park_failure_fatal;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    check(!park_failure_fatal(true, false, false),
          "a failed park with no CUDA error pending and no lost batch window is the request's own");
    check(park_failure_fatal(true, true, false),
          "a batch window failure is fatal even when a park failed too");
    check(park_failure_fatal(true, false, true),
          "a pending CUDA error is fatal even when a park failed too");
    check(park_failure_fatal(false, false, false),
          "a failure that was no park stays fatal as before");
    check(park_failure_fatal(false, true, true), "a plain failure keeps the fatal verdict on both other grounds");
    return failures == 0 ? 0 : 1;
}
