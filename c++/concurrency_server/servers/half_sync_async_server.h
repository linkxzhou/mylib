#ifndef HALF_SYNC_ASYNC_SERVER_H
#define HALF_SYNC_ASYNC_SERVER_H

// 半同步/半异步模型：主线程（异步层）accept 后立即把读取到的数据交给
// 同步层的 worker 线程处理业务，再把响应回传异步层写回并关闭。
//
// 为保持简洁：异步层 = 主 accept 线程 + 写回线程；同步层 = worker 线程池。
#include "base/acceptor_server.h"
#include "base/server_registry.h"

class HalfSyncAsyncServer final : public AcceptorServer {
public:
    explicit HalfSyncAsyncServer(int port = 8080, int workers = 4)
        : AcceptorServer(port), workers_pool_(workers) {}

protected:
    const char* name() const override { return "Half-Sync/Half-Async Server"; }

    void dispatch(int client_fd, const sockaddr_in&) override {
        // 异步层：非阻塞读取请求
        set_nonblocking(client_fd);
        char buf[kDefaultReadBuffer];
        ssize_t n = ::read(client_fd, buf, sizeof(buf) - 1);
        if (n <= 0) {
            // 若暂时不可读，丢给 worker 同步读取即可
            workers_pool_.enqueue([client_fd] {
                handle_request_once(client_fd);
            });
            return;
        }

        // 同步层：worker 做 "业务" + 回写（模拟中间计算）
        workers_pool_.enqueue([client_fd] {
            // 模拟业务处理耗时
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            ::write(client_fd, kHttpHelloResponse, kHttpHelloResponseLen);
            ::close(client_fd);
        });
    }

private:
    ThreadPool workers_pool_;
};

#endif // HALF_SYNC_ASYNC_SERVER_H

REGISTER_SERVER("half_sync_async", HalfSyncAsyncServer);
