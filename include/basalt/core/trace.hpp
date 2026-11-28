// include/basalt/core/trace.hpp - NVTX ranges and marks in the "basalt" domain for profiling tools.
// A Scope opens a range around a span of host code, mark drops a point event.  Everything is built only when
// BASALT_NVTX is on, which then requires <nvtx3/nvToolsExt.h> (a missing header is a build error); otherwise
// every call below compiles to nothing, except a Scope given an out_ms, which still reads the clock.  Hot-path rules: no strings, allocation, locks, syscalls or formatting per call (the one-time
// domain creation and string/category registration happen inside a function-local static).  Never open a Scope
// inside a CUDA graph capture.
#pragma once

#include <chrono>
#include <cstdint>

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
                            kReserved = 32,  // 32..47: reserved for extensions, unused here
                            kCount = 48 };

inline const char* site_name(Site s) {
    switch (s) {
        case Site::decode_window: return "decode_window";
        case Site::batch_window: return "batch_window";
        case Site::prefill_chunk: return "prefill_chunk";
        case Site::emit: return "emit";
        case Site::gap_over_bar: return "gap_over_bar";
        default: return "other";
    }
}

enum class Category : uint32_t { command = 1, read_side = 2, kReserved = 16 };
inline thread_local Category thread_category = Category::command;

#if BASALT_TRACE_NVTX
inline nvtxStringHandle_t* site_strings() {
    static nvtxStringHandle_t strings[(int) Site::kGeneric + 1] = {};
    return strings;
}

inline nvtxDomainHandle_t domain() {
    static nvtxDomainHandle_t d = [] {
        const nvtxDomainHandle_t h = nvtxDomainCreateA("basalt");
        for (int i = 0; i <= (int) Site::kGeneric; ++i) site_strings()[i] = nvtxDomainRegisterStringA(h, site_name((Site) i));
        nvtxDomainNameCategoryA(h, (uint32_t) Category::command, "command");
        nvtxDomainNameCategoryA(h, (uint32_t) Category::read_side, "read side");
        return h;
    }();
    return d;
}

inline nvtxEventAttributes_t attrs(Site s, int64_t payload) {
    (void) domain();   // registers the site strings before the first handle is read
    nvtxEventAttributes_t a = {};
    a.version = NVTX_VERSION;
    a.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    a.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
    a.message.registered = site_strings()[(int) s <= (int) Site::kGeneric ? (int) s : (int) Site::kGeneric];
    a.category = (uint32_t) thread_category;
    a.payloadType = NVTX_PAYLOAD_TYPE_INT64;
    a.payload.llValue = payload;
    return a;
}
#endif

class Scope {
public:
    explicit Scope(Site s, double* out_ms = nullptr, int64_t payload = 0) : out_ms(out_ms) {
        if (out_ms != nullptr) t0 = Clock::now();
#if BASALT_TRACE_NVTX
        const nvtxEventAttributes_t a = attrs(s, payload);
        nvtxDomainRangePushEx(domain(), &a);
#else
        (void) s;
        (void) payload;
#endif
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() {
#if BASALT_TRACE_NVTX
        nvtxDomainRangePop(domain());
#endif
        if (out_ms != nullptr) *out_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    /// The moment the Scope opened; valid only when it was given an out_ms (the clock is read only then).
    Clock::time_point start() const { return t0; }

private:
    Clock::time_point t0;
    double* out_ms;
};

inline void mark(Site s, int64_t payload = 0) {
#if BASALT_TRACE_NVTX
    const nvtxEventAttributes_t a = attrs(s, payload);
    nvtxDomainMarkEx(domain(), &a);
#else
    (void) s;
    (void) payload;
#endif
}

}  // namespace basalt::core::trace
