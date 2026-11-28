// src/core/copy_stream.cpp - the conversation copy helpers' per-thread copy-stream scope.
#include "basalt/core/copy_stream.hpp"
#include "basalt/log.hpp"

#include <cstdlib>

namespace basalt::core {
namespace {
// The stream in scope on this thread. A single thread_local in one translation unit: the scope (constructed in a
// caller's file) and the helpers (read in the conversation files) both route through the functions below, so they see
// the same value. Null is the legacy path.
thread_local cudaStream_t current_copy_stream = nullptr;
// The device the in-scope stream was opened on; -1 while none is. A scope whose device is not the current one leaked.
thread_local int current_copy_device = -1;
}  // namespace

cudaStream_t conversation_copy_stream() {
    if (!current_copy_stream) return nullptr;   // the legacy path: no device query, exactly as before
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        std::abort();
    }
    if (dev != current_copy_device) {
        basalt::log::error("basalt serve", "conversation copy stream of CUDA%d used on CUDA%d: a scope leaked across a device switch",
                           current_copy_device, dev);
        std::abort();
    }
    return current_copy_stream;
}

ConversationCopyStream::ConversationCopyStream(cudaStream_t s) : previous_(current_copy_stream), previous_device_(current_copy_device) {
    int dev = -1;
    if (s && cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); dev = -1; }
    current_copy_stream = s;
    current_copy_device = s ? dev : -1;   // a null stream is the legacy path inside this scope and records no device
}

ConversationCopyStream::~ConversationCopyStream() { current_copy_stream = previous_; current_copy_device = previous_device_; }

// The same per-(thread, device) table as `kv_map_stream` in decode/session.cpp, kept separate so the two never share a
// stream: a caller may have map work and copy work in flight on one thread at once.
cudaStream_t thread_copy_stream() {
    struct Entry { int dev = -1; cudaStream_t s = nullptr; };
    thread_local Entry table[8];
    thread_local int n = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    for (int i = 0; i < n; ++i)
        if (table[i].dev == dev) return table[i].s;
    if (n >= (int) (sizeof(table) / sizeof(table[0]))) return nullptr;
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    table[n] = {dev, s};
    ++n;
    return s;
}

}  // namespace basalt::core
