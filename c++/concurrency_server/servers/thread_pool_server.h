#ifndef THREAD_POOL_SERVER_H
#define THREAD_POOL_SERVER_H

// 线程池模型：预创建固定数量工作线程，通过任务队列消费连接。
#include "base/acceptor_server.h"
#include "base/server_registry.h"
#include "base/thread_pool.h"

class ThreadPoolServer final : public AcceptorServer {
public:
    explicit ThreadPoolServer(int port = 8080,
                              size_t pool_size = std::thread::hardware_concurrency())
        : AcceptorServer(port), pool_(pool_size) {}

protected:
    const char* name() const override { return "Thread Pool Server"; }

    void dispatch(int client_fd, const sockaddr_in&) override {
        pool_.enqueue([client_fd] { handle_request_once(client_fd); });
    }

private:
    ThreadPool pool_;
};

#endif // THREAD_POOL_SERVER_H

REGISTER_SERVER("thread_pool", ThreadPoolServer);
