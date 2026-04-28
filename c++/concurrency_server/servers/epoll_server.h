#ifndef EPOLL_SERVER_H
#define EPOLL_SERVER_H

// Epoll 模型：Linux 特有，O(1) 事件通知，支持 ET/LT。
#include "base/dispatcher_server.h"
#include "base/server_registry.h"

#ifdef __linux__
#include "base/epoll_dispatcher.h"

class EpollServer final : public DispatcherServer {
public:
    explicit EpollServer(int port = 8080, int max_events = 1024)
        : DispatcherServer(port,
                           std::unique_ptr<EventDispatcher>(new EpollDispatcher(max_events)),
                           /*edge_triggered=*/true,
                           "Epoll Server") {}
};

#else
// 非 Linux 占位
class EpollServer final : public ServerBase {
public:
    explicit EpollServer(int port = 8080, int = 1024) : ServerBase(port) {}
    bool start() override {
        std::cerr << "Epoll is only available on Linux" << std::endl;
        return false;
    }
};
#endif

#endif // EPOLL_SERVER_H

REGISTER_SERVER("epoll", EpollServer);
