#ifndef TINYLIB_TC_EPOLLER_H_
#define TINYLIB_TC_EPOLLER_H_

// tc_epoller.h — Cross-platform I/O event poller.
//
// On Linux  : backed by epoll(7).
// On macOS  : backed by kqueue(2).
//
// Public interface is identical on both platforms.
// Callers may still use EPOLLIN / EPOLLOUT / EPOLLET macros — shims are
// provided for kqueue builds so existing code compiles unchanged.

#include <cassert>
#include <cstdint>

// ---------------------------------------------------------------------------
// Platform detection
// ---------------------------------------------------------------------------
#if defined(__linux__)
#  include <sys/epoll.h>
#  define TINYLIB_USE_EPOLL 1

#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
#  include <sys/event.h>
#  include <sys/time.h>
#  include <sys/types.h>
#  define TINYLIB_USE_KQUEUE 1

// Provide epoll-compatible macros / types so existing code compiles as-is.
#  ifndef EPOLLIN
#    define EPOLLIN  0x0001u
#  endif
#  ifndef EPOLLOUT
#    define EPOLLOUT 0x0004u
#  endif
#  ifndef EPOLLERR
#    define EPOLLERR 0x0008u
#  endif
#  ifndef EPOLLHUP
#    define EPOLLHUP 0x0010u
#  endif
#  ifndef EPOLLET
#    define EPOLLET  0x80000000u
#  endif
#  ifndef EPOLLRDHUP
#    define EPOLLRDHUP 0x2000u
#  endif

// Minimal epoll_event shim: mirror the layout callers care about.
struct epoll_event {
  uint32_t events;   // EPOLLIN | EPOLLOUT | …
  union {
    int      fd;
    uint64_t u64;
    void*    ptr;
  } data;
};

#else
#  error "tc_epoller: unsupported platform (need Linux epoll or BSD kqueue)"
#endif

namespace tinylib {

/**
 * @brief Cross-platform I/O event poller (epoll on Linux, kqueue on macOS/BSD).
 *
 * Usage:
 *   Epoller ep;
 *   ep.Create(1024);
 *   ep.Add(fd, fd, EPOLLIN);
 *   int n = ep.Wait(100);
 *   for (int i = 0; i < n; ++i) {
 *     auto& ev = ep.GetEvent(i);
 *     // ev.data.u64  — user data
 *     // ev.events    — EPOLLIN / EPOLLOUT / EPOLLERR / EPOLLHUP
 *   }
 *
 * Thread safety: NOT thread-safe.
 */
class Epoller {
 public:
  explicit Epoller(bool enable_et = true);
  ~Epoller();

  Epoller(const Epoller&)            = delete;
  Epoller& operator=(const Epoller&) = delete;

  /** Create the poller, sizing internal buffers for max_connections fds. */
  void Create(int max_connections);

  /** Add fd to the watch set. */
  void Add(int fd, long long data, uint32_t event);

  /** Modify events for an already-watched fd. */
  void Modify(int fd, long long data, uint32_t event);

  /** Remove fd from the watch set. */
  void Delete(int fd, long long data, uint32_t event);

  /**
   * @brief Wait up to timeout_ms milliseconds for events.
   * @return Number of ready events (≥0), or -1 on error.
   */
  int Wait(int timeout_ms);

  /** Return the i-th ready event (0 ≤ i < last Wait() return value). */
  struct epoll_event& GetEvent(int index) {
    assert(events_ != nullptr);
    return events_[index];
  }

  int  GetEpollFd()        const { return poller_fd_; }
  int  GetMaxConnections() const { return max_connections_; }
  bool IsEdgeTriggered()   const { return enable_et_; }

 private:
  void Control(int fd, long long data, uint32_t events, int operation);

  int                  poller_fd_;       // epoll fd or kqueue fd
  int                  max_connections_;
  struct epoll_event*  events_;          // result buffer (epoll_event shim on kqueue)
  bool                 enable_et_;
};

}  // namespace tinylib

#endif  // TINYLIB_TC_EPOLLER_H_
