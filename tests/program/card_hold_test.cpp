// tests/program/card_hold_test.cpp - a CPU-only stress test of the command thread's card lock: the inline `CardHold`
// (state.hpp ~596-670) against a fake of the card worker's lock dance (pool_cards.cpp ~197-202, 405, 409) on two
// fake workers. The round's real work is not here (no model, no GPU): only the lock, the give-way, the depth, the
// waiting hand-off, the hold records read from a third thread, ConsoleStats' own mutex and, in case (g), the
// card_lock_wait/card_lock_hold ring events (card_trace.hpp sites 32/33, drained from this thread's lane). Built twice (CMakeLists,
// next to console_stats_test): once plain, once under ThreadSanitizer as card_hold_tsan_test; any TSan report there
// (or a run past the 60 s watchdog here) is a failure of the lock code under test.
#include "state.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace basalt::program::serve;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

// The card's shared data: touched only under that card's worker mutex on both sides - the worker under its
// `unique_lock` (pool_cards.cpp card_loop), the command thread inside a CardHold of the same mutex.
struct CardData {
    int64_t rounds = 0;
    std::vector<int> touched;   // worker pushes card (>=0), the command thread -card-1 (<0)
};

// The pool's per-card worker state (QfnRuntime's CardWorker): the mutex a round holds, the give-way signals.
struct FakeWorker {
    std::atomic<bool> on{false};   // false: no worker runs this card (card_mutex answers null, qfn_state.hpp:281)
    std::mutex mu;
    std::atomic<int> waiting{0};
    std::atomic<int> wants{0};
    std::atomic<uint64_t> taken{0};
};

// The runtime under test, minus the model: every pure virtual aborts (a wrong path must be loud), and the card
// lock calls answer from plain fake workers (the same overrides qfn_state.hpp:280-295 makes).
class FakeRuntime final : public Runtime {
public:
    static constexpr int kCards = 3;   // the usual two, plus a third that case (d) parks a stuck wants on
    FakeRuntime(basalt::program::CommonOptions& options, basalt::core::ModelFile& file, std::string& error,
                const int64_t& vocab, std::optional<basalt::program::grammar::PackVocab>& vocab_tables)
        : Runtime(options, file, error, vocab, vocab_tables) {}

    // mutable: card_waiting updates an atomic through the const card-lock interface, as qfn_state.hpp:282 does
    // over its (mutable-via-atomics) workers; every field is atomic or a mutex, only `cards` could move and only
    // this (command) thread writes it, before any test thread that reads it starts.
    mutable std::atomic<int> cards{2};
    mutable std::array<FakeWorker, kCards> fw{};

    // ---- the card lock (state.hpp:363-386), as the qfn runtime answers it (qfn_state.hpp:280-295, 306)
    std::mutex* card_mutex(int card) const override {
        if (card < 0 || card >= cards.load() || !fw[(size_t) card].on.load()) return nullptr;
        return &fw[(size_t) card].mu;
    }
    void card_waiting(int card, int delta) const override {
        if (card >= 0 && card < cards.load()) fw[(size_t) card].waiting += delta;
    }
    bool card_worker_wants(int card, uint64_t& taken) const override {
        if (card < 0 || card >= cards.load() || fw[(size_t) card].wants.load(std::memory_order_relaxed) <= 0)
            return false;
        taken = fw[(size_t) card].taken.load(std::memory_order_relaxed);
        return true;
    }
    int card_count() const override { return cards.load(); }

    // ---- everything else a model answers: never called by this test
    int init_before_input() override { std::abort(); }
    int init_after_input() override { std::abort(); }
    void print_info() override { std::abort(); }
    bool next_batch_window() override { std::abort(); }
    void probe_command(const std::string&, std::string&) override { std::abort(); }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { std::abort(); }
    void sleep_command(bool, std::string&) override { std::abort(); }
    void between_requests(const std::string&) override { std::abort(); }
    Flow run_request() override { std::abort(); }
    bool park_current(size_t, int64_t) override { std::abort(); }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { std::abort(); }
    int64_t slot_context(int) const override { std::abort(); }
    bool copy_to_slot(int, const std::vector<int32_t>&, int64_t, std::string&, std::optional<CardHold>*,
                      int* = nullptr) override {
        std::abort();
    }
    bool slot0_solo() const override { std::abort(); }
    void enc_command(const std::string&) override { std::abort(); }
    size_t spill_to_disk(bool, size_t) override { std::abort(); }
    bool park_idle_engine(std::string&) override { std::abort(); }
    int64_t disk_min_tokens() const override { std::abort(); }
    basalt::model::ModelSession& slot_session(int) override { std::abort(); }
};

// The fake card worker: the real card_loop's lock dance (pool_cards.cpp card_loop) and nothing else -
// its "round" only touches the card's shared data under the lock it just took. Stops on the flag; `waiting`'s
// author is the CardHold that set it (state.hpp:650-652), never this thread's own value to clear.
void fake_card_worker(const FakeRuntime& rt, int card, CardData& d, const std::atomic<bool>& stop) {
    Runtime::on_round_worker = true;   // as card_loop marks its thread (pool_cards.cpp card_loop): a CardHold
                                       // here aborts
    FakeWorker& w = rt.fw[(size_t) card];
    while (!stop.load(std::memory_order_relaxed)) {
        w.wants.fetch_add(1, std::memory_order_relaxed);            // pool_cards.cpp card_loop (card_fair on
                                                                    // by default)
        {
            const std::unique_lock<std::mutex> lk(w.mu);            // pool_cards.cpp card_loop
            w.wants.fetch_sub(1, std::memory_order_relaxed);        // pool_cards.cpp card_loop
            w.taken.fetch_add(1, std::memory_order_relaxed);        // pool_cards.cpp card_loop
            ++d.rounds;                                             // the round's only "work", under the lock
            d.touched.push_back(card);
            if (d.touched.size() >= 256) d.touched.clear();         // bounded, still under the lock
        }                                                           // unlocks (pool_cards.cpp card_loop)
        while (w.waiting.load(std::memory_order_relaxed) > 0)       // pool_cards.cpp card_loop: hand the lock
                                                                    // to a holder
            std::this_thread::yield();
    }
}

// One outermost hold of `card` with a nested hold inside (the nested one must not lock, state.hpp:619-621),
// touching the card's shared data under the lock like the read sites do. `held` counts the holds actually made.
void command_hold(const FakeRuntime& rt, int card, const char* site, CardData& d, int64_t& held) {
    const CardHold outer(rt, card, site);
    const CardHold inner(rt, card);   // nested on this thread: moves the depth only, its site ignored
    (void) inner;
    ++d.rounds;
    d.touched.push_back(-card - 1);
    if (d.touched.size() >= 256) d.touched.clear();
    ++held;
}

// The liveness preconditions of the contended cases: a fixed hold count proves nothing when the machine is loaded,
// because the holds can finish before the worker or the reader thread is ever scheduled. So the cases hold until
// BOTH at least n holds were made AND each involved card's worker took the lock at least kWorkerTakes times since
// the case began (`taken` is an atomic, read relaxed), bounded by a 10 s deadline; at the deadline the case FAILs
// naming the condition that stayed unmet. The lost-increment checks are unchanged and run on the real hold count.
constexpr int kWorkerTakes = 50;
inline bool worker_took_enough(const FakeRuntime& rt, int card, uint64_t taken0) {
    return rt.fw[(size_t) card].taken.load(std::memory_order_relaxed) - taken0 >= (uint64_t) kWorkerTakes;
}

// A locked view of one card's counters: both only move under the card mutex (the worker holds it for both of its
// increments, the command side is inside a CardHold of it), so a snapshot taken holding that mutex is consistent.
struct CardSnapshot {
    int64_t rounds;
    uint64_t taken;
};
CardSnapshot card_snapshot(const FakeRuntime& rt, int card, CardData& d) {
    const std::lock_guard<std::mutex> lk(rt.fw[(size_t) card].mu);
    return {d.rounds, rt.fw[(size_t) card].taken.load(std::memory_order_relaxed)};
}
void check_no_lost_increments(const char* what, int card, const CardSnapshot& b, const CardSnapshot& a,
                              int64_t command_holds) {
    const long long d_rounds = (long long) (a.rounds - b.rounds);
    const long long d_taken = (long long) (a.taken - b.taken);
    if (d_taken == 0) {   // an equal total with no worker round would prove nothing
        std::printf("FAIL %s: card %d: its worker never got the lock during the case\n", what, card);
        ++g_fail;
    }
    if (d_rounds != d_taken + (long long) command_holds) {
        std::printf("FAIL %s: card %d lost an increment: rounds +%lld != worker +%lld + holds +%lld\n", what, card,
                    d_rounds, d_taken, (long long) command_holds);
        ++g_fail;
    }
}

// depth_of_ (state.hpp:116) is a private thread_local of CardHold, so the probe is behavioural: run only after the
// workers stopped, this thread takes an outermost hold of `card`, and a fresh thread tries `mu.try_lock()`. An
// outermost hold locks (try_lock fails); a hold that thinks it is nested - a depth left behind - locks nothing, so
// the try_lock succeeds. (A spurious try_lock failure could only ever hide a failure here, not invent one.)
bool depth_probe(const FakeRuntime& rt, int card) {
    bool other_got = false;
    {
        const CardHold h(rt, card, "probe");
        std::thread other([&rt, card, &other_got] {
            other_got = rt.fw[(size_t) card].mu.try_lock();
            if (other_got) rt.fw[(size_t) card].mu.unlock();
        });
        other.join();
    }
    return !other_got;
}

// The TSan build's self-check (CARD_HOLD_TEST_RACE=1, by hand, never a ctest case): one unsynchronized shared int
// is exactly the bug class the rest of this file must not contain; ThreadSanitizer must report this and quit.
void race_selfcheck() {
    std::printf("race_selfcheck: two threads bump one plain int with no lock; the TSan build must report this race "
                "and exit non-zero (a check of the checker; the plain build just prints the lost total)\n");
    static int unsynced = 0;
    std::thread a([] { for (int i = 0; i < 100000; ++i) unsynced += 1; });
    std::thread b([] { for (int i = 0; i < 100000; ++i) unsynced += 1; });
    a.join();
    b.join();
    std::printf("race_selfcheck: total %d of 200000 (only the plain build prints this far)\n", unsynced);
}

}  // namespace

int main() {
    // note_card_hold reads the flag once into a static on its first call (state.hpp:393), so it goes in before any
    // CardHold is ever taken: the last-hold record case (c) reads stays written.
    basalt::core::diagnostics().exp["round_trace"] = 1;

    // A deadlock in the lock code must fail the run, not hang ctest.
    std::thread([] {
        std::this_thread::sleep_for(std::chrono::seconds(60));
        std::fprintf(stderr, "card_hold_test: WATCHDOG: still running after 60 s - a case deadlocked, aborting\n");
        std::fflush(stderr);
        std::abort();
    }).detach();

    basalt::program::CommonOptions opts;
    basalt::core::ModelFile file;
    std::string err;
    const int64_t vocab = 8;
    std::optional<basalt::program::grammar::PackVocab> tables;
    FakeRuntime rt(opts, file, err, vocab, tables);   // on this thread: the command thread
    std::array<CardData, 2> d{};
    rt.fw[0].on = rt.fw[1].on = true;
    std::atomic<bool> stop{false};
    std::thread wk[2];
    for (int c = 0; c < 2; ++c) wk[c] = std::thread([&, c] { fake_card_worker(rt, c, d[c], stop); });

    const auto run_case = [](const char* name, const auto& fn) {
        const int fails0 = g_fail;
        const auto t0 = Clock::now();
        fn();
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::printf("%s %s (%.0f ms)\n", g_fail == fails0 ? "PASS" : "FAIL", name, ms);
    };

    // (a) outermost holds with a nested hold inside, while the worker of the same card takes the same lock; the
    //     holds only stop once the worker has taken the lock too (liveness precondition, see kWorkerTakes)
    run_case("a_nested_holds", [&rt, &d] {
        constexpr int n = 2000;
        const auto deadline = Clock::now() + std::chrono::seconds(10);
        for (int card = 0; card < 2; ++card) {
            const CardSnapshot b = card_snapshot(rt, card, d[card]);
            const uint64_t taken0 = rt.fw[(size_t) card].taken.load(std::memory_order_relaxed);
            const char* site = card == 0 ? "a0" : "a1";
            int64_t held = 0;
            bool holds_ok = false, worker_ok = false;
            do {
                command_hold(rt, card, site, d[card], held);
                holds_ok = held >= n;
                worker_ok = worker_took_enough(rt, card, taken0);
            } while ((!holds_ok || !worker_ok) && Clock::now() < deadline);
            if (!holds_ok || !worker_ok) {
                std::printf("FAIL a: card %d after 10 s: %lld of %d holds, worker took the lock %llu of %d times\n",
                            card, (long long) held, n,
                            (unsigned long long) (rt.fw[(size_t) card].taken.load(std::memory_order_relaxed) - taken0),
                            kWorkerTakes);
                ++g_fail;
            }
            const CardSnapshot a = card_snapshot(rt, card, d[card]);
            CHECK(held >= n);
            check_no_lost_increments("a", card, b, a, held);
        }
    });

    // (b) both cards held in card order in a loop: the second hold skips the give-way (state.hpp:633-636)
    run_case("b_other_card_holds", [&rt, &d] {
        constexpr int m = 1500;
        const CardSnapshot b0 = card_snapshot(rt, 0, d[0]);
        const CardSnapshot b1 = card_snapshot(rt, 1, d[1]);
        const uint64_t taken00 = rt.fw[0].taken.load(std::memory_order_relaxed);
        const uint64_t taken01 = rt.fw[1].taken.load(std::memory_order_relaxed);
        const auto deadline = Clock::now() + std::chrono::seconds(10);
        int64_t held = 0;
        bool holds_ok = false, w0_ok = false, w1_ok = false;
        do {
            const std::vector<std::unique_ptr<CardHold>> holds = other_card_holds(rt);
            CHECK(holds.size() == 2);
            ++d[0].rounds;
            d[0].touched.push_back(-1);
            ++d[1].rounds;
            d[1].touched.push_back(-2);
            ++held;
            holds_ok = held >= m;
            w0_ok = worker_took_enough(rt, 0, taken00);
            w1_ok = worker_took_enough(rt, 1, taken01);
        } while ((!holds_ok || !w0_ok || !w1_ok) && Clock::now() < deadline);
        if (!holds_ok || !w0_ok || !w1_ok) {
            std::printf("FAIL b after 10 s: %lld of %d holds, worker 0 took the lock %llu of %d, worker 1 %llu of %d\n",
                        (long long) held, m,
                        (unsigned long long) (rt.fw[0].taken.load(std::memory_order_relaxed) - taken00), kWorkerTakes,
                        (unsigned long long) (rt.fw[1].taken.load(std::memory_order_relaxed) - taken01), kWorkerTakes);
            ++g_fail;
        }
        const CardSnapshot a0 = card_snapshot(rt, 0, d[0]);
        const CardSnapshot a1 = card_snapshot(rt, 1, d[1]);
        check_no_lost_increments("b", 0, b0, a0, held);
        check_no_lost_increments("b", 1, b1, a1, held);
    });

    // (c) a third thread reads the hold records (card_holds_mu_) while the command thread writes them from the
    //     CardHold destructors (note_card_hold runs after the unlock, state.hpp:668). The reader's counters are
    //     atomics: the main loop reads them while the reader still runs, to know when the precondition is met.
    run_case("c_hold_reports", [&rt, &d] {
        constexpr int n = 2000;
        std::atomic<bool> stop_rep{false};
        std::atomic<int64_t> reports{0}, last_hits{0};
        std::thread reader([&rt, &stop_rep, &reports, &last_hits] {
            while (!stop_rep.load(std::memory_order_relaxed)) {
                (void) rt.card_hold_report(0);   // takes card_holds_mu_, returns and clears that card's samples
                (void) rt.card_hold_report(1);
                const char* site = nullptr;
                double ms = 0;
                Clock::time_point end{};
                if (rt.last_card_hold(0, site, ms, end) && site != nullptr)
                    last_hits.fetch_add(1, std::memory_order_relaxed);
                reports.fetch_add(1, std::memory_order_relaxed);
            }
        });
        const CardSnapshot b = card_snapshot(rt, 0, d[0]);
        const uint64_t taken0 = rt.fw[0].taken.load(std::memory_order_relaxed);
        const auto deadline = Clock::now() + std::chrono::seconds(10);
        int64_t held = 0;
        bool holds_ok = false, worker_ok = false, reader_ok = false;
        do {
            command_hold(rt, 0, "c", d[0], held);
            holds_ok = held >= n;
            worker_ok = worker_took_enough(rt, 0, taken0);
            reader_ok = reports.load(std::memory_order_relaxed) >= 50 && last_hits.load(std::memory_order_relaxed) >= 1;
        } while ((!holds_ok || !worker_ok || !reader_ok) && Clock::now() < deadline);
        if (!holds_ok || !worker_ok || !reader_ok) {
            std::printf("FAIL c after 10 s: %lld of %d holds, worker 0 took the lock %llu of %d, reader made %lld of "
                        "50 reports and %lld last_hold hits\n",
                        (long long) held, n,
                        (unsigned long long) (rt.fw[0].taken.load(std::memory_order_relaxed) - taken0), kWorkerTakes,
                        (long long) reports.load(std::memory_order_relaxed),
                        (long long) last_hits.load(std::memory_order_relaxed));
            ++g_fail;
        }
        stop_rep.store(true);
        reader.join();   // joins publish the reader's final counts to this thread; the checks below read them there
        const CardSnapshot a = card_snapshot(rt, 0, d[0]);
        CHECK(held >= n);
        check_no_lost_increments("c", 0, b, a, held);
        CHECK(reports.load() > 0);
        CHECK(last_hits.load() > 0);   // with round_trace on, a hold's site is recorded and readable (state.hpp:396-399)
    });

    // (d) the give-way's bound: a "worker" that wants card 0 and never takes the lock (a third fake card with its
    //     own runtime, so the running workers of cards 0-1 keep going); one hold must give way for ~card_fair_ms
    //     (2 ms by default, state.hpp:623) and then proceed, timed_out counted once.
    run_case("d_fair_bound", [&opts, &file, &err, &vocab, &tables] {
        constexpr double fair_ms = 2.0;   // CardHold's default card_fair_ms (state.hpp:623)
        FakeRuntime stuck(opts, file, err, vocab, tables);
        stuck.cards = 1;
        stuck.fw[0].on = true;                                       // a card with a worker...
        stuck.fw[0].wants.fetch_add(1, std::memory_order_relaxed);   // ...that wants the lock forever, holds none
        const uint64_t gw0 = stuck.card_fair_gave_way_.load();       // public relaxed counters (state.hpp:550-551)
        const uint64_t to0 = stuck.card_fair_timed_out_.load();
        const auto t0 = Clock::now();
        {
            const CardHold h(stuck, 0, "d");
            bool held_locked = true;
            std::thread probe([&stuck, &held_locked] {   // this thread holds it: another one must not get it
                held_locked = !stuck.fw[0].mu.try_lock();
                if (!held_locked) stuck.fw[0].mu.unlock();
            });
            probe.join();
            CHECK(held_locked);
        }
        const double gave_way_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        CHECK(gave_way_ms <= fair_ms + 50.0);
        CHECK(stuck.card_fair_gave_way_.load() == gw0 + 1);
        CHECK(stuck.card_fair_timed_out_.load() == to0 + 1);   // note_card_fair(timed_out=true) (state.hpp:648,404)
    });

    // (e) ConsoleStats' own recursive mutex from a writer and a printer thread (console_stats.hpp:52-101,131-137)
    run_case("e_console_stats", [] {
        constexpr int m = 2000;
        ConsoleStats st;
        st.on = true;   // the STATS flag is read on the printer thread too
        std::atomic<bool> stop_e{false};
        std::thread writer([&st, &stop_e] {
            for (int i = 0; i < m && !stop_e.load(std::memory_order_relaxed); ++i) {
                st.lookups_begin(0, {i, 2 * i, 0, 0});
                st.window(0, 0, i % 3, i % 2, 1);
                st.window(0, 1, 1, 1, 1);
                st.lookups_end(0, {i + 3, 2 * i + 5, 1, 0});
            }
        });
        std::thread printer([&st, &stop_e] {
            for (int i = 0; i < m && !stop_e.load(std::memory_order_relaxed); ++i) {
                if (st.due(Clock::now(), i % 64 == 0)) (void) st.slot_lines();
            }
        });
        writer.join();   // joins publish every tally write to this thread; nothing grows tally_ after them
        stop_e.store(true);
        printer.join();
        CHECK(st.slot(0) && st.slot(0)->windows == m);
        CHECK(st.slot(1) && st.slot(1)->windows == m);
    });

    stop.store(true);
    for (std::thread& t : wk) t.join();   // joins publish the workers' data writes; depth_of_ is per-thread, and
                                          // the holds below run on this thread, the only one that ever held cards

    // (f) the nested case's promise: depth_of_ came back to 0 (see depth_probe for how a private is probed)
    run_case("f_depth_of_clean", [&rt] {
        CHECK(depth_probe(rt, 0));
        CHECK(depth_probe(rt, 1));
    });

    // (g) the card trace sites (card_trace.hpp) with the rings on: an outermost CardHold pushes its card_lock_hold
    //     range when it ends, a blocked lock also pushes a card_lock_wait range, an uncontended lock and a nested
    //     hold push no wait range.  Events land on this thread's lane 0 ring (the command lane); the fake worker
    //     here only holds the mutex - it binds no lane and pushes nothing - so every drained event is this thread's.
    run_case("g_card_trace_sites", [&opts, &file, &err, &vocab, &tables] {
        FakeRuntime tr(opts, file, err, vocab, tables);
        tr.cards = 3;
        tr.fw[2].on = true;   // its own card with a mutex answer, no worker thread; card 2, so a payload of 2 proves
                              // "the card" rather than a default 0
        basalt::core::trace::enable_rings();
        basalt::core::trace::bind_lane(0);
        const auto drain_sites = [](int& holds, int& waits) {
            holds = waits = 0;
            std::array<basalt::core::trace::Event, 16> ev{};
            const size_t n = basalt::core::trace::lane_ring(0)->drain(ev.data(), ev.size());
            for (size_t i = 0; i < n; ++i) {
                CHECK(ev[i].kind == 0);      // both sites are ranges (Spans push kind 0)
                CHECK(ev[i].payload == 2);   // every event here is this fake runtime's card 2
                if (ev[i].site == (uint8_t) card_lock_hold) ++holds;
                else if (ev[i].site == (uint8_t) card_lock_wait) ++waits;
                else ++g_fail;               // nothing else runs on this lane in this case
            }
        };
        int holds = 0, waits = 0;
        // an outermost hold of a free lock: nothing on the ring while it holds (the range event is pushed at its
        // end), then exactly one hold event and no wait event
        {
            const CardHold h(tr, 2, "g_free");
            drain_sites(holds, waits);
            CHECK(holds == 0 && waits == 0);
        }
        drain_sites(holds, waits);
        CHECK(holds == 1 && waits == 0);
        // a nested hold locks nothing, so it opens no range either: still just the outer hold's one event
        {
            const CardHold outer(tr, 2, "g_outer");
            const CardHold inner(tr, 2);
            (void) inner;
        }
        drain_sites(holds, waits);
        CHECK(holds == 1 && waits == 0);
        // a thread holding the mutex: the hold's try_lock fails and its lock blocks - one wait event and one hold
        // event.  On a machine so loaded that the hold is always made while the lock is free, a cycle is uncontended
        // (no wait event) and repeats; like the other cases the case ends on progress counts bounded by 10 s.
        const auto deadline = Clock::now() + std::chrono::seconds(10);
        int total_holds = 0, total_waits = 0, cycles = 0;
        do {
            std::atomic<bool> locked{false};
            std::thread holder([&tr, &locked] {
                const std::lock_guard<std::mutex> lk(tr.fw[2].mu);
                locked.store(true);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));   // hold it just long enough
            });
            while (!locked.load()) std::this_thread::yield();
            { const CardHold h(tr, 2, "g_contended"); }
            holder.join();
            drain_sites(holds, waits);
            ++cycles;
            total_holds += holds;
            total_waits += waits;
            CHECK(holds == 1);                 // its hold range ended: its event is in the ring, contended or not
            CHECK(waits == 0 || waits == 1);   // only a blocked lock adds a wait range
        } while (total_waits < 1 && Clock::now() < deadline);
        CHECK(total_waits >= 1);
        CHECK(total_holds == cycles);
        if (total_waits < 1)
            std::printf("FAIL g: no CardHold blocked on the held mutex within 10 s (%d uncontended cycles)\n", cycles);
        // disable_rings frees the rings and may only run after every producer has stopped (trace_ring.hpp:103): the
        // last holder is joined above, and lane 0 is this thread, which pushes nothing from here on
        basalt::core::trace::disable_rings();
    });

    if (std::getenv("CARD_HOLD_TEST_RACE") != nullptr) race_selfcheck();

    std::printf("card_hold_test: %s (%d failures)\n", g_fail == 0 ? "done" : "FAILED", g_fail);
    std::fflush(stdout);
    return g_fail != 0 ? 1 : 0;
}
