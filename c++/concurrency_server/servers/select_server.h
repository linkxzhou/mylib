#ifndef SELECT_SERVER_H
#define SELECT_SERVER_H

// Select 模型：使用 select() 进行 I/O 多路复用（跨平台但 fd 数量受 FD_SETSIZE 限制）。
#include "base/dispatcher_server.h"
#include "base/server_registry.h"
#include "base/select_dispatcher.h"

class SelectServer final : public DispatcherServer {
public:
    explicit SelectServer(int port = 8080)
        : DispatcherServer(port,
                           std::unique_ptr<EventDispatcher>(new SelectDispatcher(1024)),
                           /*edge_triggered=*/false,
                           "Select Server") {}
};

#endif // SELECT_SERVER_H

REGISTER_SERVER("select", SelectServer);
