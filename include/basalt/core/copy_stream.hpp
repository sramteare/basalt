// include/basalt/core/copy_stream.hpp - the stream the conversation copy helpers issue their work on.
//
// The conversation copy helpers (conversation_snapshot.cpp, conversation_state.cpp) run their copies, kernels and
// waits on the legacy default stream unless a thread opens a `ConversationCopyStream` scope.  A later step runs card
// 0's decode rounds on their own thread and non-blocking streams; a command thread then copies beside them into or out
// of sessions the round does not touch, so those helpers need a stream of the caller's choosing.  No caller opens a
// scope yet: with none, every helper takes the legacy path, byte for byte as before.
#pragma once

#include <cuda_runtime.h>

namespace basalt::core {

/// The stream the conversation copy helpers use on this thread: null (the default) is the legacy path - plain
/// cudaMemcpy, nullptr-stream kernels and cudaDeviceSynchronize, exactly as before. A non-null stream in scope is
/// checked against the current device on every read: a scope still open across a device switch aborts.
cudaStream_t conversation_copy_stream();

/// While alive, this thread's conversation copies are issued on `s` and their syncs wait for `s` only.
/// `s` is bound to the device current at construction. A null `s` selects the legacy path inside the scope and
/// records no device.
/// The caller must make sure whatever produced the source data on OTHER streams has finished first: a stream sync
/// does not wait for them, while the legacy device sync did.
class ConversationCopyStream {
public:
    explicit ConversationCopyStream(cudaStream_t s);
    ~ConversationCopyStream();
    ConversationCopyStream(const ConversationCopyStream&) = delete;
    ConversationCopyStream& operator=(const ConversationCopyStream&) = delete;

private:
    cudaStream_t previous_;   // the stream this scope interrupted: restored on destruction, so scopes nest
    int previous_device_;     // the device its stream belongs to, likewise
};

/// A non-blocking stream of this thread on the current device, created on first use and never destroyed
/// (one per (thread, device)); null if none can be made.
cudaStream_t thread_copy_stream();

}  // namespace basalt::core
