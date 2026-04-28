#ifndef POLL_SERVER_H
#define POLL_SERVER_H

// Poll 模型：使用 poll() 进行 I/O 多路复用，没有 fd 数量限制但仍需线性扫描。
#include "base/dispatcher_server.h"
#include "base/server_registry.h"
#include "base/poll_dispatcher.h"

class PollServer final : public DispatcherServer {
public:
    explicit PollServer(int port = 8080)
        : DispatcherServer(port,
                           std::unique_ptr<EventDispatcher>(new PollDispatcher(1024)),
                           /*edge_triggered=*/false,
                           "Poll Server") {}
};

#endif // POLL_SERVER_H

REGISTER_SERVER("poll", PollServer);
