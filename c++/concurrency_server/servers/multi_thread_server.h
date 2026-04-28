#ifndef MULTI_THREAD_SERVER_H
#define MULTI_THREAD_SERVER_H

// 多线程模型：每个连接启动一条 detached 线程。
#include "base/acceptor_server.h"
#include "base/server_registry.h"
#include <thread>

class MultiThreadServer final : public AcceptorServer {
public:
    explicit MultiThreadServer(int port = 8080) : AcceptorServer(port) {}

protected:
    const char* name() const override { return "Multi Thread Server"; }

    void dispatch(int client_fd, const sockaddr_in&) override {
        std::thread([client_fd] { handle_request_once(client_fd); }).detach();
    }
};

#endif // MULTI_THREAD_SERVER_H

REGISTER_SERVER("multi_thread", MultiThreadServer);
