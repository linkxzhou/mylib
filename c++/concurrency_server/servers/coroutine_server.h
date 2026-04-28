// =============================================================================
// coroutine_server.h
//
// 协程模型：基于 base/coroutine.h 的用户态协程。
// 主线程 accept 后为每个连接创建一个协程，协程里阻塞/yield 自动让出。
// =============================================================================

#ifndef COROUTINE_SERVER_H
#define COROUTINE_SERVER_H

#include "base/acceptor_server.h"
#include "base/server_registry.h"
#include "base/coroutine.h"
#include <set>

class CoroutineServer final : public AcceptorServer {
public:
    explicit CoroutineServer(int port = 8080) : AcceptorServer(port) {}

    bool start() override {
        if (!create_listen_socket())      return false;
        if (!set_nonblocking(server_fd_)) return false;
        running_ = true;
        std::cout << name() << " started on port " << port_ << std::endl;

        while (running_) {
            // 接收所有待处理连接
            for (;;) {
                sockaddr_in addr{};
                int client_fd = accept_one(&addr);
                if (client_fd < 0) break;
                set_nonblocking(client_fd);
                spawn_client_coroutine(client_fd);
            }
            // 运行所有活跃协程一轮
            run_once();
            if (active_.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return true;
    }

protected:
    const char* name() const override { return "Coroutine Server"; }
    void dispatch(int, const sockaddr_in&) override {}  // 此模型接管了 start()

private:
    void spawn_client_coroutine(int client_fd) {
        int id = scheduler_.create_coroutine([client_fd, this] {
            client_fiber(client_fd);
        });
        active_.insert(id);
    }

    void run_once() {
        for (auto it = active_.begin(); it != active_.end();) {
            int id = *it;
            if (scheduler_.status(id) == coroutine::Status::DEAD) {
                it = active_.erase(it);
            } else {
                scheduler_.resume(id);
                ++it;
            }
        }
    }

    // 单个客户端协程体
    void client_fiber(int client_fd) {
        char buf[kDefaultReadBuffer];
        for (;;) {
            ssize_t n = ::read(client_fd, buf, sizeof(buf));
            if (n > 0) break;
            if (n == 0)                                     { ::close(client_fd); return; }
            if (errno == EAGAIN || errno == EWOULDBLOCK)    { scheduler_.yield(); continue; }
            ::close(client_fd); return;
        }
        size_t sent = 0;
        while (sent < kHttpHelloResponseLen) {
            ssize_t m = ::write(client_fd,
                                kHttpHelloResponse + sent,
                                kHttpHelloResponseLen - sent);
            if (m > 0) { sent += m; continue; }
            if (errno == EAGAIN || errno == EWOULDBLOCK) { scheduler_.yield(); continue; }
            break;
        }
        ::close(client_fd);
    }

    coroutine::Scheduler scheduler_;
    std::set<int>        active_;
};

#endif // COROUTINE_SERVER_H

REGISTER_SERVER("coroutine", CoroutineServer);
