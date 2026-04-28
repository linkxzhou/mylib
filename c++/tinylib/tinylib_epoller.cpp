#include "tinylib_epoller.h"

#include <cerrno>
#include <cstring>
#include <unistd.h>
#include <vector>

namespace tinylib {

// ---------------------------------------------------------------------------
// Constructor / Destructor
// ---------------------------------------------------------------------------

Epoller::Epoller(bool enable_et)
    : poller_fd_(-1),
      max_connections_(1024),
      events_(nullptr),
      enable_et_(enable_et) {}

Epoller::~Epoller() {
  delete[] events_;
  events_ = nullptr;

  if (poller_fd_ >= 0) {
    ::close(poller_fd_);
    poller_fd_ = -1;
  }
}

// ---------------------------------------------------------------------------
// Create
// ---------------------------------------------------------------------------

void Epoller::Create(int max_connections) {
  max_connections_ = max_connections;

  delete[] events_;
  events_ = new epoll_event[max_connections_ + 1];

#if defined(TINYLIB_USE_EPOLL)
  poller_fd_ = epoll_create(max_connections_ + 1);
#else  // kqueue
  poller_fd_ = kqueue();
#endif
}

// ---------------------------------------------------------------------------
// Control (internal)
// ---------------------------------------------------------------------------

void Epoller::Control(int fd, long long data, uint32_t evmask, int operation) {
#if defined(TINYLIB_USE_EPOLL)
  struct epoll_event ev;
  ev.data.u64 = static_cast<uint64_t>(data);
  ev.events   = evmask;
  if (enable_et_) {
    ev.events |= EPOLLET;
  }
  epoll_ctl(poller_fd_, operation, fd, &ev);

#else  // kqueue
  // operation: EPOLL_CTL_ADD=1, EPOLL_CTL_DEL=2, EPOLL_CTL_MOD=3
  // We map to kqueue ADD/DELETE/MODIFY.

  struct kevent changes[2];
  int nchanges = 0;

  auto push = [&](int filter, uint16_t flags) {
    EV_SET(&changes[nchanges++], fd, filter,
           flags, 0, 0,
           reinterpret_cast<void*>(static_cast<uintptr_t>(data)));
  };

  switch (operation) {
    case 1:  // ADD
    case 3:  // MOD
    {
      // ET in kqueue is the default (oneshot via EV_CLEAR for edge-like behaviour).
      // We use EV_CLEAR for edge-trigger, EV_ADD alone for level-trigger.
      uint16_t flags = EV_ADD | (enable_et_ ? EV_CLEAR : 0);
      if (evmask & EPOLLIN)  push(EVFILT_READ,  flags);
      if (evmask & EPOLLOUT) push(EVFILT_WRITE, flags);
      break;
    }
    case 2:  // DEL
    {
      if (evmask & EPOLLIN)  push(EVFILT_READ,  EV_DELETE);
      if (evmask & EPOLLOUT) push(EVFILT_WRITE, EV_DELETE);
      break;
    }
    default:
      break;
  }

  if (nchanges > 0) {
    kevent(poller_fd_, changes, nchanges, nullptr, 0, nullptr);
  }
#endif
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

void Epoller::Add(int fd, long long data, uint32_t event) {
  Control(fd, data, event, 1 /*EPOLL_CTL_ADD*/);
}

void Epoller::Modify(int fd, long long data, uint32_t event) {
  Control(fd, data, event, 3 /*EPOLL_CTL_MOD*/);
}

void Epoller::Delete(int fd, long long data, uint32_t event) {
  Control(fd, data, event, 2 /*EPOLL_CTL_DEL*/);
}

int Epoller::Wait(int timeout_ms) {
#if defined(TINYLIB_USE_EPOLL)
  return epoll_wait(poller_fd_, events_, max_connections_ + 1, timeout_ms);

#else  // kqueue
  struct timespec ts;
  struct timespec* pts = nullptr;
  if (timeout_ms >= 0) {
    ts.tv_sec  = timeout_ms / 1000;
    ts.tv_nsec = (timeout_ms % 1000) * 1000000L;
    pts = &ts;
  }

  // Collect raw kevent results into a temporary buffer.
  std::vector<struct kevent> kevents(max_connections_ + 1);
  int n = kevent(poller_fd_, nullptr, 0,
                 kevents.data(), max_connections_ + 1, pts);
  if (n <= 0) {
    return n;
  }

  // Translate kevent results into our epoll_event shim.
  for (int i = 0; i < n; ++i) {
    uint32_t evmask = 0;
    if (kevents[i].filter == EVFILT_READ)  evmask |= EPOLLIN;
    if (kevents[i].filter == EVFILT_WRITE) evmask |= EPOLLOUT;
    if (kevents[i].flags  & EV_ERROR)      evmask |= EPOLLERR;
    if (kevents[i].flags  & EV_EOF)        evmask |= (EPOLLHUP | EPOLLRDHUP);

    events_[i].events    = evmask;
    events_[i].data.u64  =
        static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(kevents[i].udata));
  }

  return n;
#endif
}

}  // namespace tinylib
