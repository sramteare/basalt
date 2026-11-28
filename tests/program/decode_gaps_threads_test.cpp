// tests/program/decode_gaps_threads_test.cpp - the decode-gap warnings (decode_gaps.hpp) driven from several threads at
// once: two writers, each on its own slot (on_window over the bar, add_busy / add_tokens, request_begin and
// take_request_summary), and one reader (take_lines, xgap_due and xgap_line).  Every thread runs until every one has
// made real progress (its shared progress counter reached the target) or a 10 s deadline passes - never a fixed,
// per-thread iteration count.  At the end the totals the engine reports (counts(...), the decode busy seconds and the
// token count in the XGAP line) equal exactly what the writers added.
#include "decode_gaps.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::program::serve;

static std::atomic<int> g_fail{0};   // the reader thread can fail too: atomic, so the end reads it without a race
#define CHECK(c)                                                                          \
    do {                                                                                  \
        if (!(c)) {                                                                       \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                      \
            ++g_fail;                                                                     \
        }                                                                                 \
    } while (0)

namespace {

GapClock::time_point tp(int64_t ms) { return GapClock::time_point(std::chrono::milliseconds(ms)); }

GapWarnings gaps;   // one instance, shared by every thread, each under its own leaf mutex

constexpr int kTarget = 5000;   // every thread's progress counter must reach it (or the deadline pass)
std::atomic<int> prog[3]{};     // [0] writer 0, [1] writer 1, [2] reader

std::atomic<long long> win_gpu_added{0};   // on_window calls that counted a window_gpu gap over the bar
std::atomic<long long> tokens_added{0};    // the tokens the writers added with add_tokens
std::atomic<long long> busy_tenths{0};     // the busy seconds added with add_busy, in exact tenths of a second

// A writer: an over-bar window_gpu gap into `slot`, its busy and token totals, and a request summary it takes back.  It
// runs until every thread has made progress or the deadline.  `busy_s` and `tokens` go to the engine and to the
// bookkeeping, so the run's end can compare them.
void writer(int id, int slot, double busy_s, long long tokens) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    int64_t t = 0;   // this slot's own emitted clock, always advancing
    for (;;) {
        gaps.request_begin(slot);
        WindowRecord r;
        r.slot = slot;
        r.site = "batch_window";
        r.emitted = tp(t += 5);   // a record every 5 ms of slot time
        r.gap_ms = 120;           // over the 5 ms bar; window_gpu is the cause (window_ms the only large part)
        r.window_ms = 100;
        if (gaps.on_window(r)) win_gpu_added.fetch_add(1, std::memory_order_relaxed);
        gaps.add_busy(busy_s);
        gaps.add_tokens(tokens);
        busy_tenths.fetch_add((long long)(busy_s * 10.0), std::memory_order_relaxed);
        tokens_added.fetch_add(tokens, std::memory_order_relaxed);
        (void) gaps.take_request_summary(slot);   // the request summary line, dropped here
        prog[id].fetch_add(1, std::memory_order_relaxed);
        bool all_moved = true;
        for (int i = 0; i < 3; ++i)
            if (prog[i].load(std::memory_order_relaxed) < kTarget) all_moved = false;
        if (all_moved || std::chrono::steady_clock::now() >= deadline) break;
    }
}

// A reader: drains the warning lines and reads the XGAP gauge; it adds nothing to the totals the end checks.
void reader(int id) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;;) {
        const std::vector<std::string> lines = gaps.take_lines();
        (void) lines;
        const GapClock::time_point now = GapClock::now();
        if (gaps.xgap_due(now)) {
            const std::string line = gaps.xgap_line(now, tp(0));
            if (line.empty()) ++g_fail;   // a due XGAP line is never empty
        }
        prog[id].fetch_add(1, std::memory_order_relaxed);
        bool all_moved = true;
        for (int i = 0; i < 3; ++i)
            if (prog[i].load(std::memory_order_relaxed) < kTarget) all_moved = false;
        if (all_moved || std::chrono::steady_clock::now() >= deadline) break;
    }
}

void two_threads() {
    gaps.configure(true, 5);   // enabled, a 5 ms bar: every writer record (gap 120) is over it
    std::thread w0(writer, 0, 0, 0.5, 2);
    std::thread w1(writer, 1, 1, 0.5, 2);
    std::thread rd(reader, 2);
    w0.join();
    w1.join();
    rd.join();

    // Every thread made real progress: the run ended on the counters or the deadline, not on a fixed count.
    for (int i = 0; i < 3; ++i) CHECK(prog[i].load() > 0);

    // The engine's over-bar cause count equals what the writers added.
    CHECK(gaps.counts(GapCause::window_gpu) == win_gpu_added.load());

    // The XGAP line's decode busy seconds and token count equal what the writers added.
    const std::string line = gaps.xgap_line(tp(1), tp(0));
    char busy_exp[64], tok_exp[64];
    std::snprintf(busy_exp, sizeof busy_exp, "decode_busy_s=%.3f", busy_tenths.load() / 10.0);
    std::snprintf(tok_exp, sizeof tok_exp, "decode_tokens=%lld", (long long) tokens_added.load());
    CHECK(line.find(busy_exp) != std::string::npos);
    CHECK(line.find(tok_exp) != std::string::npos);
}

}  // namespace

int main() {
    two_threads();
    if (g_fail) return 1;
    std::printf("decode_gaps_threads_test: all passed\n");
    return 0;
}
