// src/program/serve/commands.cpp - scheduling and protocol command dispatch.
#include "state.hpp"
#include "trace_reply.hpp"
#include "../cli/tokens.hpp"

namespace basalt::program::serve {

namespace {
// the busy clock runs while a request or a batch window does
struct BusyClock {
    double& total;
    bool& on;
    Clock::time_point t0;
    basalt::core::Mutex& mu;   // guards `total` and `on` (busy_now reads them from another thread), taken around the writes only
    // not analysed: call sites bind `total`/`on` by reference before the lock is taken (it is taken here),
    // which -Wthread-safety flags although the analysis cannot follow the writes through the references
    BASALT_NO_THREAD_SAFETY_ANALYSIS
    BusyClock(double& total_, bool& on_, Clock::time_point& from, basalt::core::Mutex& mu_)
        : total(total_), on(on_), t0(Clock::now()), mu(mu_) {
        basalt::core::LockGuard<basalt::core::Mutex> lk(mu);
        from = t0;
        on = true;
    }
    ~BusyClock() BASALT_NO_THREAD_SAFETY_ANALYSIS {
        basalt::core::LockGuard<basalt::core::Mutex> lk(mu);
        total += std::chrono::duration<double>(Clock::now() - t0).count();
        on = false;
    }
};
}  // namespace

uint64_t fnv1a(const void* data, size_t n, uint64_t h) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

std::vector<ImgKey> Runtime::imgs_below(const std::vector<ImgKey>& all, int64_t L) {
    std::vector<ImgKey> v;
    for (const ImgKey& k : all) if (k.start < L) v.push_back(k);
    return v;
}

bool Runtime::batch_on() { for (const BSlot& b : bs) if (b.active) return true; return false; }

bool Runtime::batch_on_here() {
    for (int b = 0; b < (int) bs.size(); ++b)
        if (bs[(size_t) b].active && !slot_on_worker(b)) return true;
    return false;
}

bool Runtime::reads_beside_decoding() {
    for (int b = 0; b < (int) bs.size(); ++b)
        if (bs[(size_t) b].active && !(slot_on_worker(b) && slot_card(b) != 0)) return true;
    return false;
}

bool Runtime::card_slot_active(int card) const {
    for (int b = 0; b < (int) bs.size(); ++b)
        if (slot_card(b) == card && bs[(size_t) b].active) return true;
    return false;
}

void Runtime::gaps_flush() {
    trace_reply(false);   // a TRACE whose dump ended between the windows is answered here
    for (const std::string& l : gaps.take_lines()) basalt::log::raw_text(l);
    const Clock::time_point now = Clock::now();
    if (stats.on && gaps.xgap_due(now)) {
        std::fputs(gaps.xgap_line(now, gap_start).c_str(), stdout);
        std::fflush(stdout);
    }
}

void Runtime::trace_reply(bool wait) {
    auto& rec = basalt::core::trace::Recorder::get();
    using basalt::core::trace::DumpState;
    if (const uint64_t g = trace_gap_ticket_.load()) {   // a finished gap dump is said in the log, never as a TRACE
        std::string gpath, gerr;
        const DumpState gs = rec.take_result(g, gpath, gerr);
        if (gs != DumpState::pending) {   // a result dropped from the recorder's kept ones cannot come either
            trace_gap_ticket_.store(0);
            if (gs == DumpState::done) {
                if (gerr.empty()) basalt::log::warn("basalt trace", "dump %s", gpath.c_str());
                else basalt::log::warn("basalt trace", "dump failed: %s", gerr.c_str());
            } else basalt::log::warn("basalt trace", "dump failed: the result is gone");
        }
    }
    const int st = trace_state_.load();
    std::string path, e;
    bool have = false, timed_out = false, gone = false;
    if (st == 1) {
        const uint64_t t = trace_ticket_.load();
        DumpState ds = rec.take_result(t, path, e);
        if (wait) {   // the command waits for its dump: 20 ms polls, 10 s at most
            for (int i = 0; ds == DumpState::pending && i < 500; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                ds = rec.take_result(t, path, e);
            }
        }
        have = ds == DumpState::done;
        gone = ds == DumpState::gone;
        timed_out = wait && ds == DumpState::pending;
    }
    const std::string out = trace_reply_line(st, have, path, e, timed_out, gone);
    if (out.empty()) return;   // nothing outstanding, or the dump is still being written: a later call answers
    std::printf("%s\n", out.c_str());
    std::fflush(stdout);
    trace_state_.store(0);
    trace_ticket_.store(0);   // this TRACE is over; a timed-out dump's late result ages out in the recorder's 8
}

void Runtime::trace_on_gap(const WindowRecord& rec) {
    const double bar = basalt::core::diagnostics().trace_gap_ms;
    if (rec.excluded || !(bar > 0) || !(rec.gap_ms >= bar)) return;   // cold windows (expert loads) never dump
    auto& r = basalt::core::trace::Recorder::get();
    if (!r.running() || trace_state_.load() != 0 || trace_gap_ticket_.load() != 0) return;
    // the once-a-minute limit: the loser of this race skips
    const int64_t now_ms = (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
                               Clock::now().time_since_epoch()).count();
    int64_t last = trace_gap_ms_at_.load();
    if (last != INT64_MIN && now_ms - last < 60000) return;
    if (!trace_gap_ms_at_.compare_exchange_strong(last, now_ms)) return;
    if (const uint64_t t = r.request_dump("gap")) trace_gap_ticket_.store(t);   // trace_reply says it in the log
}

void Runtime::stats_tick(bool force) {
    gaps_flush();   // after every solo window and every batch round, never inside one
    if (!stats.due(Clock::now(), force)) return;
    std::string out = stats.slot_lines();
    int64_t total = 0;
    std::vector<uint8_t> homes;
    std::vector<uint32_t> routed;
    std::vector<CardFacts> facts;
    bool mapped;
    {   // expert_map reads and mutates drive's map and reads residency and card 0's cache state, and card_facts reads
        // its cache and every card 0 session's backed K/V cells, which card 0's round worker grows: hold its lock across
        // both. The PCI bus id below is a device call, so it stays outside.
        const CardHold hold(*this, 0, "stats");
        mapped = expert_map(total, homes, routed);
        facts = card_facts();
    }
    if (mapped) out += ConsoleStats::map_line(total, homes, routed);
    std::string cards;
    for (const CardFacts& c : facts) {
        char bus[32] = {}, gbps[32] = "-";
        if (cudaDeviceGetPCIBusId(bus, sizeof bus, c.device) != cudaSuccess) continue;
        if (c.h2d_gbps > 0) std::snprintf(gbps, sizeof gbps, "%.1f", c.h2d_gbps);
        cards += (cards.empty() ? "" : ";") + std::string(bus) + "/" + std::to_string(c.expert_slots) + "/" + gbps + "/" +
                 std::to_string(c.expert_bytes >> 20) + "/" + (c.kv_bytes >= 0 ? std::to_string(c.kv_bytes >> 20) : "-");
    }
    if (!cards.empty() && cards != cards_sent_) {
        cards_sent_ = cards;
        out += "INFO cards=" + cards + "\n";
    }
    if (out.empty()) return;
    std::fputs(out.c_str(), stdout);
    std::fflush(stdout);
}

Flow Runtime::dispatch() {
    // a park card 0's round worker asked for (6d8): every pass, busy or idle - between commands, never inside a copy
    card0_park_service();
    if (worker_failed()) return Flow::error;   // a card's worker thread died: the run ends rather than serving without it
    if (batch_on_here()) {
        if (!try_next_line(line)) {
            const BusyClock busy(busy_s, busy_on, busy_from, busy_mu);
            // a worker slot ended its request in another thread's window, not this one's
            const auto here = [this](const BSlot& b) { return b.active && !slot_on_worker((int) (&b - bs.data())); };
            const size_t active = (size_t) std::count_if(bs.begin(), bs.end(), here);
            if (!next_batch_window()) return Flow::error;
            // a slot that ended its request has its last figures out with its BDONE
            stats_tick(active != (size_t) std::count_if(bs.begin(), bs.end(), here));
            return Flow::next;
        }
    } else {
        if (trace_state_.load() != 0) trace_reply(true);   // a TRACE taken while slots decoded, its dump not
                                                           // finished then: idle now, so wait for it here
        round_end_ = {};   // idle: the gap from here to a later first round is not command work
        {   // it reads card 0's sessions' backed cells, and card 0's round grows them: hold its lock across the read
            const CardHold hold(*this, 0);
            kv_ceiling_note();   // between requests too: the free VRAM also moves without the KV
        }
        // idle: once no line has come for a second (a client's next turn usually comes sooner), what a crash would
        // lose goes to disk, then the idle conversations whose time is up leave VRAM, one at a time while no line
        // waits
        bool got = false, parking = true;
        std::string pe;
        const bool housekeeping = !reads_beside_decoding();   // card 0's drafter, KV and cache: its round thread owns them while a card 0 slot decodes
        const Clock::time_point idle_start = Clock::now();   // no line since here: the idle 1 s is the total across passes, not one pass (EK10c4)
        while (!got && housekeeping && (disk.enabled() || parking)) {
            // EK10c4: only card-1 slots decode, so housekeeping is true, but a card-1 slot can still wait on a park ask (kv.cpp
            // park_need1) that only this loop can serve.  No-op virtual for other engines (state.hpp); it takes its own CardHolds
            // (conversation.cpp card0/card1_park_service) and none is held here (the CardHold above is out of scope), so no lock needed.
            card0_park_service();
            // a card worker decodes: slice the wait to 200 ms so its ask is served within ~0.2 s; the idle 1 s (spill/park) is idle_start's
            const int r = next_line_within(line, worker_running() ? 200 : 1000);
            if (r < 0) { basalt::log::info("basalt serve", "input pipe closed"); return Flow::quit; }
            got = r == 1;
            const bool idle_1s =   // only spill/park once >= 1000 ms has gone by without a line in total, as the old single 1000 ms pass meant
                std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - idle_start).count() >= 1000;
            if (idle_1s)
                while (!got && !(got = try_next_line(line)) && disk.enabled() && spill_to_disk(false, 1) > 0) {}
            if (got) break;
            if (idle_1s) parking = parking && park_idle_engine(pe);
            if (!pe.empty()) { std::printf("ERR %s\n", pe.c_str()); return Flow::error; }
            if (!parking) break;
        }
        if (!got && worker_running()) {
            // a worker card decodes on its own thread: wait in slices (no CardHold held), so its failure ends the run and its slots' XSLOT figures keep moving
            for (;;) {
                const int r = next_line_within(line, 500);
                if (r < 0) { basalt::log::info("basalt serve", "input pipe closed"); return Flow::quit; }
                if (r == 1) break;
                if (worker_failed()) return Flow::error;
                // a slot of card 0 may wait on this slice for a park its worker may not do (6d8): park here, still
                // between commands and outside any copy; the worker yields its lock to the CardHold this takes
                card0_park_service();
                stats_tick();
            }
        } else if (!got && !next_line(line)) { basalt::log::info("basalt serve", "input pipe closed"); return Flow::quit; }
    }
    // --batch: BSTOP <slot> ends that slot at its next batch window; BGEN <slot> <max_new> ... reads the
    // request's prompt, then continues it in that slot: one-GPU and split read the first token too, as a GEN 1,
    // and BADM says 1; gpu-mode pool with max_new > 1 (admission.hpp first_in_batch) reads to the prompt's last
    // token and the slot's first window makes the first token, so BADM says 2.  A 1-token pool BGEN keeps the
    // GEN 1 path: the request answers its token itself and BADM says 0
    if (line.rfind("BSTOP ", 0) == 0) {
        const int b = std::atoi(line.c_str() + 6);
        if (b >= 0 && b < (int) bs.size()) bs[(size_t) b].stop = true;
        return Flow::next;
    }
    if (line.rfind("BYIELD", 0) == 0) return Flow::next;   // for a prompt read that has ended meanwhile
    if (line.rfind("ENC ", 0) == 0 || line.rfind("ENCV ", 0) == 0) {   // the in-engine encoder, between requests and windows
        enc_command(line);
        return Flow::next;
    }
    if (line.rfind("PROBE", 0) == 0) {   // between requests, not a request (basalt-probe's commands)
        std::string perr;
        if (batch_on()) perr = "PROBE: not while batch slots are decoding";
        else probe_command(line, perr);
        if (!perr.empty()) std::printf("ERR %s\n", perr.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    if (line.rfind("VRAM", 0) == 0) {   // between requests, not a request
        std::string verr;
        if (batch_on()) verr = "VRAM: not while batch slots are decoding";
        else vram_command(line, verr, false);
        if (!verr.empty()) std::printf("ERR %s\n", verr.c_str());
        std::fflush(stdout);
        stats_tick(true);   // the cards' expert slots moved
        return Flow::next;
    }
    if (line == "TRACE") {   // a flight-recorder dump on request, at any time (the reader thread set the state)
        // only an idle engine waits here: a wait while slots decode would make every active slot's gap as long
        // as the dump write, and its rounds run on this thread; gaps_flush after a later window answers instead.
        // No-op when a gaps_flush answered it already.
        trace_reply(!batch_on());
        return Flow::next;
    }
    // SLEEP / WAKE, between requests: the expert cache gives its VRAM back down to its smallest size (every
    // expert keeps a RAM copy and the slot it held is remembered), so the process can be suspended with little
    // VRAM left to save; WAKE maps the cache again and puts each expert back in its slot.  Reply: a VRAM line.
    if (line == "SLEEP" || line == "WAKE") {
        std::string verr;
        const bool down = line == "SLEEP";
        if (batch_on()) {
            verr = line + ": not while batch slots are decoding";
        } else {
            sleep_command(down, verr);
        }
        // asleep, the driver holds the engine's GPU state in RAM until the wake: the RAM guard judges no reading
        // then (no shed, no admission wait from it), and judges a fresh one at the wake
        if (down && verr.empty()) basalt::platform::ram_guard_pause(true);
        if (!down) basalt::platform::ram_guard_pause(false);
        if (!verr.empty()) std::printf("ERR %s\n", verr.c_str());
        std::fflush(stdout);
        stats_tick(true);
        return Flow::next;
    }
    if (line == "STATS") {   // the server's console: XSLOT and XMAP lines from now on (console_stats.hpp)
        stats.on = true;
        stats_tick(true);
        return Flow::next;
    }
    if (line.rfind("PMATCH ", 0) == 0 || line.rfind("PFREE ", 0) == 0) {   // a prompt held by handle, between requests and windows
        prompt_command(line);
        return Flow::next;
    }
    if (line.rfind("ERR_GENT ", 0) == 0) {
        std::printf("ERR %s\n", line.c_str() + 9);
        std::fflush(stdout);
        return Flow::next;
    }
    basalt::platform::ram_guard_pause(false);   // a request without a WAKE first: the guard judges again
    admit_slot = -1;
    solo_slot = -1;
    if (line.rfind("SGEN ", 0) == 0 || line.rfind("SGENI ", 0) == 0) {   // SGEN <slot> <max_new> ...: a GEN in that slot
        const bool simg = line.rfind("SGENI ", 0) == 0;
        char* e1 = nullptr;
        const long b = std::strtol(line.c_str() + (simg ? 6 : 5), &e1, 10);
        const bool bad_slot = !slot0_solo() || bs.empty() || b < 0 || b >= (long) bs.size() || e1 == line.c_str() + (simg ? 6 : 5);
        // the worker's end_slot clears `active` after its BDONE, both under its lock: read it under the same lock, or a just-freed slot could be refused
        bool busy = false;
        if (!bad_slot) {
            const CardHold hold(*this, slot_card((int) b));
            busy = bs[(size_t) b].active;
        }
        if (bad_slot || busy) {
            std::printf("ERR SGEN: no such free slot or slot 0 is not the solo session\n");
            std::fflush(stdout);
            return Flow::next;
        }
        solo_slot = (int) b;
        line = std::string(simg ? "GENI" : "GEN") + e1;
    }
    if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
        const bool bimg = line.rfind("BGENI ", 0) == 0;
        char* e1 = nullptr;
        const long b = std::strtol(line.c_str() + (bimg ? 6 : 5), &e1, 10);
        char* e2 = nullptr;
        const long long mn = std::strtoll(e1, &e2, 10);
        const bool bad_slot = bs.empty() || b < 0 || b >= (long) bs.size() || mn < 1 || e2 == e1;
        // the worker's end_slot clears `active` after its BDONE, both under its lock: read it under the same lock, or a just-freed slot could be refused
        bool busy = false;
        if (!bad_slot) {
            const CardHold hold(*this, slot_card((int) b));
            busy = bs[(size_t) b].active;
        }
        if (bad_slot || busy) {
            std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", o.batch);
            std::fflush(stdout);
            return Flow::next;
        }
        admit_slot = (int) b;
        admit_max_new = mn;   // >= 1 by the check above; a pool BGEN is first_in_batch only for > 1 (admission.hpp)
        line = std::string(bimg ? "GENI 1" : "GEN 1") + e2;   // a first_in_batch request runs no solo window of it
    }
    between_requests(line);
    if (line == "QUIT") return Flow::quit;
    // the watchdog watches a request from here until this iteration ends, whichever way it ends
    struct BusyScope {
        BusyScope() { basalt::core::progress().busy.store(true); basalt::core::progress_at("request"); }
        ~BusyScope() { basalt::core::progress().busy.store(false); basalt::core::progress_at("idle"); }
    } busy_scope;
    const BusyClock busy(busy_s, busy_on, busy_from, busy_mu);
    return run_request();
}

}  // namespace basalt::program::serve
