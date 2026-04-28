#ifndef EVENT_LOOP_SERVER_H
#define EVENT_LOOP_SERVER_H

// Event Loop 模型：单线程事件循环（类似 Node.js）。与 Reactor 的区别是
// 额外提供 next_tick() 能力 —— 把回调排到本轮循环尾部执行。
//
// 优先使用 kqueue（BSD/macOS）或 epoll（Linux），其次回落到 poll。
#include "base/dispatcher_server.h"
#include "base/server_registry.h"

#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
#include "base/kqueue_dispatcher.h"
using EventLoopDispatcher = KqueueDispatcher;
#elif defined(__linux__)
#include "base/epoll_dispatcher.h"
using EventLoopDispatcher = EpollDispatcher;
#else
#include "base/poll_dispatcher.h"
using EventLoopDispatcher = PollDispatcher;
#endif

class EventLoopServer final : public DispatcherServer {
public:
    explicit EventLoopServer(int port = 8080)
        : DispatcherServer(port,
                           std::unique_ptr<EventDispatcher>(new EventLoopDispatcher(1024)),
                           /*edge_triggered=*/false,
                           "Event Loop Server") {}
};

#endif // EVENT_LOOP_SERVER_H

REGISTER_SERVER("event_loop", EventLoopServer);
