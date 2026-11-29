// include/basalt/core/trace.hpp - NVTX ranges and marks in the "basalt" domain for profiling tools.  A Scope opens a
// nesting range around a span of host code (NVTX push/pop); a Span opens the same kind of range without nesting (NVTX
// start/end by id), so Spans can end out of order or across other ranges; mark drops a point event.  Everything is
// built only when BASALT_NVTX is on, which then requires <nvtx3/nvToolsExt.h> (a missing header is a build error);
// otherwise every call below compiles to nothing, except a Scope given an out_ms or a Scope/Span/mark with the trace
// rings on, which still reads the clock (a Span reads it at its start only when the rings are on, since only its ring
// event uses it; its NVTX range is stamped by NVTX itself).  Hot-path rules: no strings, allocation, locks, syscalls or
// formatting per call (the one-time domain creation and string/category registration happen inside a function-local
// static).  Never open a Scope inside a CUDA graph capture.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

#include "basalt/core/trace_ring.hpp"

#if defined(BASALT_NVTX) && BASALT_NVTX
#include <nvtx3/nvToolsExt.h>
#define BASALT_TRACE_NVTX 1
#else
#define BASALT_TRACE_NVTX 0
#endif

namespace basalt::core::trace {

using Clock = std::chrono::steady_clock;

enum class Site : uint8_t { decode_window = 0, batch_window, prefill_chunk, emit, gap_over_bar, kGeneric,
                            kModel = 16,     // 16..31: a model's own sites
                            kReserved = 32,  // 32..47: reserved for extensions, named with name_site
                            kCount = 48 };

/// The extension sites are [kReserved, kCount) and their names live in this static table: name_site writes a slot
/// once at start-up (release), site_name and attrs() read slots on any thread (acquire), hence atomics.
constexpr int kExtSites = (int) Site::kCount - (int) Site::kReserved;
inline std::atomic<const char*> site_names[kExtSites] = {};

inline const char* site_name(Site s) {
    switch (s) {
        case Site::decode_window: return "decode_window";
        case Site::batch_window: return "batch_window";
        case Site::prefill_chunk: return "prefill_chunk";
        case Site::emit: return "emit";
        case Site::gap_over_bar: return "gap_over_bar";
        default: break;
    }
    if (const int i = (int) s - (int) Site::kReserved; i >= 0 && i < kExtSites)
        if (const char* const n = site_names[i].load(std::memory_order_acquire); n != nullptr) return n;
    return "other";
}

/// The NVTX categories of trace events.  command is the engine's command thread; 2..kReserved-1 are free for
/// extensions (they name themselves with bind_category; this header gives them no names of its own).
enum class Category : uint32_t { command = 1, kReserved = 16 };

/// the calling thread's category (set by bind_category, Category::command until bound): thread_local, so only the
/// owning thread reads and writes it and attrs() needs no synchronization
inline thread_local uint32_t thread_category = (uint32_t) Category::command;

#if BASALT_TRACE_NVTX
inline nvtxStringHandle_t* site_strings() {
    static nvtxStringHandle_t strings[(int) Site::kGeneric + 1] = {};
    return strings;
}

/// which NVTX category ids already have a name, shared by domain() (which names command) and bind_category (which
/// names the extension ids): the first namer of an id wins, so bind_category never renames a domain-named id.
/// A function-local static so both callers reach the same table; each slot is a relaxed atomic, so it stays lock-free
inline std::atomic<bool>* category_named() {
    static std::atomic<bool> named[(int) Category::kReserved] = {};
    return named;
}

inline nvtxDomainHandle_t domain() {
    static nvtxDomainHandle_t d = [] {
        const nvtxDomainHandle_t h = nvtxDomainCreateA("basalt");
        for (int i = 0; i <= (int) Site::kGeneric; ++i) site_strings()[i] = nvtxDomainRegisterStringA(h, site_name((Site) i));
        nvtxDomainNameCategoryA(h, (uint32_t) Category::command, "command");
        category_named()[(uint32_t) Category::command].store(true, std::memory_order_relaxed);   // domain-named: bind_category must not rename it
        return h;
    }();
    return d;
}

/// the NVTX string handles registered for the extension names: stored (release) by the one name_site call that
/// won its site's slot, loaded (acquire) by attrs(); null until registered, and attrs() then uses the kGeneric
/// handle
inline std::atomic<nvtxStringHandle_t> site_handles[kExtSites] = {};
#endif

/// names extension site s (s in [kReserved, kCount)); every other site is ignored.  `name` must outlive the
/// process: a string literal or another static string the caller keeps alive.  Called once per site at start-up,
/// but it may race with readers on producer threads, hence the atomics (release store, acquire load).  A second
/// call for the same site keeps the first name.  With NVTX on the string handle is registered here too, under the
/// same once-per-site CAS, so attrs() only loads atomics and stays lock-free.
inline void name_site(Site s, const char* name) {
    const int i = (int) s - (int) Site::kReserved;
    if (i < 0 || i >= kExtSites || name == nullptr) return;
    const char* first = nullptr;
    if (!site_names[i].compare_exchange_strong(first, name, std::memory_order_release, std::memory_order_relaxed))
        return;   // the site already has a name: the first one stays
#if BASALT_TRACE_NVTX
    site_handles[i].store(nvtxDomainRegisterStringA(domain(), name), std::memory_order_release);
#endif
}

/// sets the calling thread's NVTX category (thread_category, used by every later attrs() on this thread; does not
/// touch trace_ring's thread_lane).  With NVTX on, name also names the category in the domain, registered once
/// per id (the first name wins, so calling it twice with the same id is harmless); a null name or an id >=
/// kReserved gets no NVTX name, but thread_category is set either way.  The ids domain() names itself (command)
/// are pre-marked in category_named(), so bind_category never renames them.
inline void bind_category(uint32_t id, const char* name) {
    thread_category = id;
#if BASALT_TRACE_NVTX
    if (name != nullptr && id < (uint32_t) Category::kReserved) {
        domain();   // run its init first: it marks the domain-named ids in category_named() before the check below
        std::atomic<bool>* const named = category_named();   // the first binder per id registers; a relaxed atomic, no lock
        if (!named[id].exchange(true, std::memory_order_relaxed)) nvtxDomainNameCategoryA(domain(), id, name);
    }
#else
    (void) name;   // without NVTX there is no domain to name; the category id is still set
#endif
}

#if BASALT_TRACE_NVTX
inline nvtxEventAttributes_t attrs(Site s, int64_t payload) {
    (void) domain();   // registers the site strings before the first handle is read
    nvtxEventAttributes_t a = {};
    a.version = NVTX_VERSION;
    a.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    a.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
    nvtxStringHandle_t h = site_strings()[(int) s <= (int) Site::kGeneric ? (int) s : (int) Site::kGeneric];
    if (const int i = (int) s - (int) Site::kReserved; i >= 0 && i < kExtSites)
        if (const nvtxStringHandle_t ext = site_handles[i].load(std::memory_order_acquire); ext != nullptr) h = ext;
    a.message.registered = h;
    a.category = thread_category;
    a.payloadType = NVTX_PAYLOAD_TYPE_INT64;
    a.payload.llValue = payload;
    return a;
}
#endif

class Scope {
public:
    explicit Scope(Site s, double* out_ms = nullptr, int64_t payload = 0, int32_t slot = -1)
        : site(s), out_ms(out_ms), payload(payload), slot(slot), ring_(ring_on.load(std::memory_order_relaxed)) {
        if (out_ms != nullptr || ring_) t0 = Clock::now();
#if BASALT_TRACE_NVTX
        const nvtxEventAttributes_t a = attrs(s, payload);
        nvtxDomainRangePushEx(domain(), &a);
#endif
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() {
#if BASALT_TRACE_NVTX
        nvtxDomainRangePop(domain());
#endif
        if (out_ms == nullptr && !ring_) return;
        const Clock::time_point t1 = Clock::now();   // the one clock read, used for out_ms and the event alike
        if (out_ms != nullptr) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ring_) push_event(0, ns_of(t0), ns_of(t1), (uint8_t) site, payload, slot);
    }

private:
    static uint64_t ns_of(Clock::time_point tp) {
        return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(tp.time_since_epoch()).count();
    }
    Clock::time_point t0;
    Site site;
    double* out_ms;
    int64_t payload;
    int32_t slot;
    bool ring_;   // the ctor saw the rings on; a range opened before an enable pushes nothing (no unread t0)
};

/// A non-nesting range: for work that may end out of order or across other ranges (Scope is for the nested ones).  With
/// NVTX it uses nvtxDomainRangeStartEx and nvtxDomainRangeEnd with the returned id, never push/pop, so Spans can end in
/// any order.  Its NVTX range is a process-wide start/end range, not part of the thread's push/pop stack, so Nsight
/// shows it in the NVTX ranges row rather than nested under the thread's ranges.  That is what lets it span other
/// ranges.  Its ring event is the same range kind as Scope's, pushed at end().  Its ring event takes the lane of the
/// thread that calls end() (push_event stamps thread_lane at that moment), so a Span must be ended on the thread that
/// made it.  One Span object belongs to one thread (as a Scope does); no allocation, lock or syscall.
class Span {
public:
    explicit Span(Site s, int64_t payload = 0, int32_t slot = -1)
        : site(s), payload(payload), slot(slot), ring_(ring_on.load(std::memory_order_relaxed)) {
        if (ring_) t0 = Clock::now();   // read the clock only when end()'s ring event will use it (as Scope does); NVTX stamps its own range, so t0 is dead when the rings are off
#if BASALT_TRACE_NVTX
        const nvtxEventAttributes_t a = attrs(s, payload);
        id_ = nvtxDomainRangeStartEx(domain(), &a);
#endif
    }
    Span(const Span&) = delete;
    Span& operator=(const Span&) = delete;
    Span(Span&&) = delete;
    Span& operator=(Span&&) = delete;
    ~Span() { end(); }
    /// closes the range: ends the NVTX range and pushes the ring event, each at most once.  Idempotent, and the
    /// destructor calls it, so calling end() by hand only closes the range early
    void end() {
        if (ended_) return;   // the one latch: zero, one or two calls run the body exactly once
        ended_ = true;
#if BASALT_TRACE_NVTX
        nvtxDomainRangeEnd(domain(), id_);
#endif
        if (!ring_) return;   // rings off at start: t0 was never read and push_event would drop anyway
        push_event(0, ns_of(t0), ns_of(Clock::now()), (uint8_t) site, payload, slot);
    }

private:
    static uint64_t ns_of(Clock::time_point tp) {
        return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(tp.time_since_epoch()).count();
    }
    Clock::time_point t0;
    Site site;
    int64_t payload;
    int32_t slot;
    bool ring_;   // the ctor saw the rings on (as Scope's ring_): a range opened before an enable pushes nothing
    bool ended_ = false;
#if BASALT_TRACE_NVTX
    nvtxRangeId_t id_ = 0;
#endif
};

inline void mark(Site s, int64_t payload = 0, int32_t slot = -1) {
#if BASALT_TRACE_NVTX
    const nvtxEventAttributes_t a = attrs(s, payload);
    nvtxDomainMarkEx(domain(), &a);
#endif
    if (ring_on.load(std::memory_order_relaxed)) {
        const uint64_t t = now_ns();
        push_event(1, t, t, (uint8_t) s, payload, slot);
    }
}

}  // namespace basalt::core::trace
