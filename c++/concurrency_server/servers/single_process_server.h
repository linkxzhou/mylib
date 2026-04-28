#ifndef SINGLE_PROCESS_SERVER_H
#define SINGLE_PROCESS_SERVER_H

// 单进程模型：主循环串行处理每个客户端。
#include "base/acceptor_server.h"
#include "base/server_registry.h"

class SingleProcessServer final : public AcceptorServer {
public:
    explicit SingleProcessServer(int port = 8080) : AcceptorServer(port) {}

protected:
    const char* name() const override { return "Single Process Server"; }

    void dispatch(int client_fd, const sockaddr_in&) override {
        handle_request_once(client_fd);
    }
};

#endif // SINGLE_PROCESS_SERVER_H

REGISTER_SERVER("single_process", SingleProcessServer);
