// include/basalt/core/thread_annotations.hpp - clang thread-safety-analysis annotations for the plain locks.
//
// clang's -Wthread-safety checks GUARDED_BY/REQUIRES/ACQUIRE comments at compile time, but libstdc++'s
// std::mutex and std::recursive_mutex carry no capability attributes, so the analysis needs the wrapper
// types below. The macros expand to nothing on any compiler but clang, so the gcc build (the normal one)
// sees exactly the plain forwards: no behaviour change, no attribute, no different code.
#pragma once

#include <mutex>

#if defined(__clang__)
#define BASALT_CAPABILITY(x) __attribute__((capability(x)))
#define BASALT_REENTRANT_CAPABILITY __attribute__((reentrant_capability))
#define BASALT_SCOPED_CAPABILITY __attribute__((scoped_lockable))
#define BASALT_GUARDED_BY(x) __attribute__((guarded_by(x)))
#define BASALT_PT_GUARDED_BY(x) __attribute__((pt_guarded_by(x)))
#define BASALT_REQUIRES(...) __attribute__((requires_capability(__VA_ARGS__)))
#define BASALT_ACQUIRE(...) __attribute__((acquire_capability(__VA_ARGS__)))
#define BASALT_RELEASE(...) __attribute__((release_capability(__VA_ARGS__)))
#define BASALT_TRY_ACQUIRE(...) __attribute__((try_acquire_capability(__VA_ARGS__)))
#define BASALT_EXCLUDES(...) __attribute__((locks_excluded(__VA_ARGS__)))
#define BASALT_RETURN_CAPABILITY(x) __attribute__((lock_returned(x)))
#define BASALT_NO_THREAD_SAFETY_ANALYSIS __attribute__((no_thread_safety_analysis))
#else
#define BASALT_CAPABILITY(x)
#define BASALT_REENTRANT_CAPABILITY
#define BASALT_SCOPED_CAPABILITY
#define BASALT_GUARDED_BY(x)
#define BASALT_PT_GUARDED_BY(x)
#define BASALT_REQUIRES(...)
#define BASALT_ACQUIRE(...)
#define BASALT_RELEASE(...)
#define BASALT_TRY_ACQUIRE(...)
#define BASALT_EXCLUDES(...)
#define BASALT_RETURN_CAPABILITY(x)
#define BASALT_NO_THREAD_SAFETY_ANALYSIS
#endif

namespace basalt::core {

/// A std::mutex the clang thread-safety analysis can see: same operations, same calls, plus capability
/// attributes for -Wthread-safety. native() gives the std::mutex back for std::unique_lock and friends.
/// lock/unlock skip the analysis's end-of-function self-check (their bodies forward to std::mutex,
/// which it cannot see); the check still applies to every caller.
class BASALT_CAPABILITY("mutex") Mutex {
public:
    Mutex() = default;
    Mutex(const Mutex&) = delete;
    Mutex& operator=(const Mutex&) = delete;
    void lock() BASALT_ACQUIRE(*this) BASALT_NO_THREAD_SAFETY_ANALYSIS { mu_.lock(); }
    void unlock() BASALT_RELEASE(*this) BASALT_NO_THREAD_SAFETY_ANALYSIS { mu_.unlock(); }
    bool try_lock() noexcept BASALT_TRY_ACQUIRE(true, *this) { return mu_.try_lock(); }
    std::mutex& native() BASALT_RETURN_CAPABILITY(*this) { return mu_; }
private:
    std::mutex mu_;
};

/// The same over std::recursive_mutex (a holder that re-locks it: ConsoleStats' slot_lines -> slot_line).
class BASALT_CAPABILITY("mutex") BASALT_REENTRANT_CAPABILITY RecursiveMutex {
public:
    RecursiveMutex() = default;
    RecursiveMutex(const RecursiveMutex&) = delete;
    RecursiveMutex& operator=(const RecursiveMutex&) = delete;
    void lock() BASALT_ACQUIRE(*this) BASALT_NO_THREAD_SAFETY_ANALYSIS { mu_.lock(); }
    void unlock() BASALT_RELEASE(*this) BASALT_NO_THREAD_SAFETY_ANALYSIS { mu_.unlock(); }
    bool try_lock() noexcept BASALT_TRY_ACQUIRE(true, *this) { return mu_.try_lock(); }
    std::recursive_mutex& native() BASALT_RETURN_CAPABILITY(*this) { return mu_; }
private:
    std::recursive_mutex mu_;
};

/// The RAII holder of a Mutex or RecursiveMutex, in place of std::lock_guard.
template <class M>
class BASALT_SCOPED_CAPABILITY LockGuard {
public:
    explicit LockGuard(M& m) BASALT_ACQUIRE(m) : m_(m) { m_.lock(); }
    ~LockGuard() BASALT_RELEASE() { m_.unlock(); }
    LockGuard(const LockGuard&) = delete;
    LockGuard& operator=(const LockGuard&) = delete;
private:
    M& m_;
};

}  // namespace basalt::core
