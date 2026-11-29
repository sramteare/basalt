// include/basalt/core/trace_recorder.hpp - the flight recorder over the per-lane trace rings (trace_ring.hpp):
// one thread drains every lane's ring into its own fixed history every 20 ms; on a dump request it copies the
// events of the last window from that history, merges the lanes by start time and writes the file itself, so no
// producer and no command thread ever waits on disk.  The history is a fixed-capacity overwrite-oldest array the
// recorder thread alone touches: no lock.  The recorder takes no other lock of the engine and never writes
// stdout or stderr; only one dump runs at a time.  Header of the dump format: chrome_json().
#pragma once

#include "basalt/core/trace_ring.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core::trace {

/// The events as Chrome trace JSON ({"traceEvents":[...]}, opens in ui.perfetto.dev): an "M" process_name and one
/// thread_name per lane that has events (a name_lane name when lane_names gives that lane a non-empty one, JSON
/// escaped; else lane 0 "command", others "lane N"), "X" for ranges (ts and dur in us with 3 decimals, from
/// steady ns), "i" with "s":"t" for marks; name = site_name(site); args {"slot":..,"payload":..}; pid as given,
/// tid = lane; the events in start-time order whatever order they arrive in.  A trailing "otherData":
/// {"reason":..,"window_s":..,"dropped":..,"events":..}.
std::string chrome_json(const Event* ev, size_t n, int pid, const char* reason, double window_s, uint64_t dropped,
                        const std::array<std::string, kLanes>* lane_names = nullptr);

/// What a requested dump is, seen through its ticket (Recorder::take_result).
enum class DumpState { pending, done, gone };

class Recorder {
public:
    static Recorder& get();
    Recorder(const Recorder&) = delete;
    Recorder& operator=(const Recorder&) = delete;
    /// enable_rings(), size the history (window_s * 8192 events, at least 65536, at most 2Mi), start the thread.
    bool start(double window_s, const std::string& dir, std::string& err);
    /// stop the thread (join), then disable_rings().  Call only after every producer thread has stopped.
    void stop();
    bool running() const;
    /// Ask the thread for a dump of the last window.  Returns its ticket (1, 2, 3, ... from a counter under mx_),
    /// 0 when refused: not running, or a dump is already pending or being written.
    uint64_t request_dump(const char* reason);   // reason: short word, copied (e.g. "command", "gap", "exit")
    /// What that ticket's dump is: `done` once it has finished - its path or its error, taken once; `pending`
    /// while that ticket is the one waiting or being written; `gone` for anything else (never issued, already
    /// taken, or dropped from the kept results), so a caller never waits for a result that cannot come.
    DumpState take_result(uint64_t ticket, std::string& path, std::string& err);
    /// Dump synchronously on the calling thread (for exit, after the producers stopped); the thread must be stopped.
    bool dump_now(const char* reason, std::string& path, std::string& err);
    /// sum of every lane's ring dropped counter (its last value once the rings are disabled)
    uint64_t dropped() const;
    /// names a lane for the thread_name metadata of the dumps written afterwards (thread-safe; out of
    /// [0, kLanes) is ignored; an empty name means the default).  A thread typically names its own lane once.
    /// The names persist across stop() and start() (they are not cleared by either), so naming a lane before
    /// start() is fine and it still shows in the dumps of the next run; name_lane again on a lane replaces its name.
    void name_lane(int lane, std::string name);

private:
    Recorder() = default;
    ~Recorder() = default;
    void thread_main();   // the 20 ms drain loop; a pending request dumps on this thread
    void drain_all();     // every lane's ring into the history (consumer side only; never holds mx_)
    void write_dump(const std::string& reason, std::string& path, std::string& err);   // window, JSON, file, pruning
    static std::string clean_reason(const char* reason);   // short, safe in a file name and in JSON

    std::thread thread_;
    mutable std::mutex mx_;   // the request, tickets and finished results only; never held over a drain or a write
    std::condition_variable cv_;
    std::atomic<bool> running_{false};
    bool stop_ = false;
    struct Finished { uint64_t ticket; std::string path, err; };   // one finished dump's result
    bool request_ = false;   // a dump pending or being written; its reason and ticket below
    std::string pending_reason_;
    uint64_t pending_ticket_ = 0;   // that dump's ticket, 0 while none is
    uint64_t ticket_seq_ = 0;       // the ticket counter: 1, 2, 3, ... (under mx_ like everything here)
    std::vector<Finished> finished_;   // finished results, oldest first, at most kKeptResults
    static constexpr size_t kKeptResults = 8;   // the oldest untaken one is dropped when a 9th finishes
    std::string dir_;
    double window_s_ = 0;
    std::array<std::string, kLanes> lane_names_;   // under mx_: name_lane writes it, write_dump copies it
    std::vector<Event> hist_;   // the overwrite-oldest history: the recorder thread, or a stopped Recorder's
    size_t hist_cap_ = 0, hist_pos_ = 0, hist_count_ = 0;   // dump_now caller, is its only user: no lock
    std::vector<Event> scratch_;   // one drain's worth, the same single user as hist_
    std::atomic<uint64_t> dropped_saved_{0};   // the rings' dropped sum, for the dumps after disable_rings()
    std::atomic<uint64_t> dump_seq_{0};   // the per-process dump counter: two dumps never share a name
};

}  // namespace basalt::core::trace
