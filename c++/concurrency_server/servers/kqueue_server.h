#ifndef KQUEUE_SERVER_H
#define KQUEUE_SERVER_H

// Kqueue 模型：BSD/macOS 特有，O(1) 事件通知，功能类似 epoll 且更强大。
#include "base/dispatcher_server.h"
#include "base/server_registry.h"

#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
#include "base/kqueue_dispatcher.h"

class KqueueServer final : public DispatcherServer {
public:
    explicit KqueueServer(int port = 8080, int max_events = 1024)
        : DispatcherServer(port,
                           std::unique_ptr<EventDispatcher>(new KqueueDispatcher(max_events)),
                           /*edge_triggered=*/true,
                           "Kqueue Server") {}
};

#else
// 非 BSD/macOS 占位
class KqueueServer final : public ServerBase {
public:
    explicit KqueueServer(int port = 8080, int = 1024) : ServerBase(port) {}
    bool start() override {
        std::cerr << "Kqueue is only available on BSD/macOS" << std::endl;
        return false;
    }
};
#endif

#endif // KQUEUE_SERVER_H

REGISTER_SERVER("kqueue", KqueueServer);
