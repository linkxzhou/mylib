#ifndef HYBRID_SERVER_H
#define HYBRID_SERVER_H

// Hybrid 模型：Reactor (I/O 层) + ThreadPool (业务层) 的组合。
// 主线程 accept 后把连接交给 Reactor 监听读事件；读事件一到，
// 任务被提交进线程池处理业务/回写/关闭。
#include "base/server_base.h"
#include "base/server_registry.h"
#include "base/dispatcher_server.h"
#include "base/server_registry.h"
#include "base/thread_pool.h"

#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
#include "base/kqueue_dispatcher.h"
using HybridDispatcher = KqueueDispatcher;
#elif defined(__linux__)
#include "base/epoll_dispatcher.h"
using HybridDispatcher = EpollDispatcher;
#else
#include "base/poll_dispatcher.h"
using HybridDispatcher = PollDispatcher;
#endif

class HybridServer final : public ServerBase {
public:
    explicit HybridServer(int port = 8080, int threads = 4)
        : ServerBase(port), pool_(threads),
          dispatcher_(new HybridDispatcher(1024)) {}

    bool start() override {
        if (!create_listen_socket())      return false;
        if (!set_nonblocking(server_fd_)) return false;

        dispatcher_->add_event(server_fd_, EventType::READ,
            [this](int, EventType) { handle_accept(); });

        running_ = true;
        std::cout << "Hybrid Server (Reactor + ThreadPool) started on port "
                  << port_ << " with " << pool_.size() << " workers" << std::endl;

        while (running_) {
            int n = dispatcher_->wait_events(1000);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n > 0) dispatcher_->dispatch_events();
        }
        return true;
    }

    void stop() override {
        running_ = false;
        ServerBase::stop();
    }

private:
    void handle_accept() {
        for (;;) {
            sockaddr_in addr{};
            int client_fd = accept_one(&addr);
            if (client_fd < 0) break;

            set_nonblocking(client_fd);
            dispatcher_->add_event(client_fd,
                EventType::READ | EventType::ERROR | EventType::HANGUP,
                [this](int fd, EventType events) {
                    dispatcher_->remove_event(fd);  // 读一次后就解注册
                    if (has_event(events, EventType::READ)) {
                        pool_.enqueue([fd] { handle_request_once(fd); });
                    } else {
                        ::close(fd);
                    }
                });
        }
    }

    ThreadPool                       pool_;
    std::unique_ptr<EventDispatcher> dispatcher_;
};

#endif // HYBRID_SERVER_H

REGISTER_SERVER("hybrid", HybridServer);
