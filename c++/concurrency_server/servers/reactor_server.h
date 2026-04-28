#ifndef REACTOR_SERVER_H
#define REACTOR_SERVER_H

// Reactor 模式：事件驱动架构的典型代表，事件分发器将 I/O 事件派发给
// 相应的 handler 处理。本实现底层选择跨平台的 PollDispatcher。
#include "base/dispatcher_server.h"
#include "base/server_registry.h"
#include "base/poll_dispatcher.h"

class ReactorServer final : public DispatcherServer {
public:
    explicit ReactorServer(int port = 8080)
        : DispatcherServer(port,
                           std::unique_ptr<EventDispatcher>(new PollDispatcher(1024)),
                           /*edge_triggered=*/false,
                           "Reactor Server") {}
};

#endif // REACTOR_SERVER_H

REGISTER_SERVER("reactor", ReactorServer);
