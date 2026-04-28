#ifndef MULTI_PROCESS_SERVER_H
#define MULTI_PROCESS_SERVER_H

// 多进程模型：每个连接 fork 一个子进程。
#include "base/acceptor_server.h"
#include "base/server_registry.h"

class MultiProcessServer final : public AcceptorServer {
public:
    explicit MultiProcessServer(int port = 8080) : AcceptorServer(port) {
        ::signal(SIGCHLD, SIG_IGN);  // 让内核自动回收僵尸子进程
    }

protected:
    const char* name() const override { return "Multi Process Server"; }

    void dispatch(int client_fd, const sockaddr_in&) override {
        pid_t pid = ::fork();
        if (pid == 0) {
            ::close(server_fd_);
            handle_request_once(client_fd);
            ::_exit(0);
        } else if (pid > 0) {
            ::close(client_fd);
        } else {
            perror("fork");
            ::close(client_fd);
        }
    }

    void on_stop() override {
        while (::waitpid(-1, nullptr, WNOHANG) > 0) {}
    }
};

#endif // MULTI_PROCESS_SERVER_H

REGISTER_SERVER("multi_process", MultiProcessServer);
