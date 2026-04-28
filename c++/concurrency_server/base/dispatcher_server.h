#ifndef DISPATCHER_SERVER_H
#define DISPATCHER_SERVER_H

// =============================================================================
// DispatcherServer —— "I/O 多路复用 + 事件循环"系列模型的共同骨架
// ---------------------------------------------------------------------------
// 适用模型：select / poll / epoll / kqueue / reactor / event_loop …
//
// 公共行为：
//   1. 创建监听 socket（非阻塞）
//   2. 将监听 fd 注册到 dispatcher，可读事件触发 accept 循环
//   3. 每个新 client 也注册到 dispatcher，可读时读取 -> 回 hello -> 关闭
//   4. 事件循环直到 running_ 置 false
//
// 子类通常只需要在构造函数里传入具体 EventDispatcher（SelectDispatcher/
// PollDispatcher/EpollDispatcher/KqueueDispatcher）以及是否使用 ET 模式。
// =============================================================================

#include "server_base.h"
#include "event_dispatcher.h"

class DispatcherServer : public ServerBase {
public:
    DispatcherServer(int port,
                     std::unique_ptr<EventDispatcher> dispatcher,
                     bool edge_triggered = false,
                     const char* name = "Dispatcher Server")
        : ServerBase(port),
          dispatcher_(std::move(dispatcher)),
          edge_(edge_triggered),
          name_(name) {}

    bool start() override {
        if (!create_listen_socket())     return false;
        if (!set_nonblocking(server_fd_)) { perror("set_nonblocking"); return false; }

        EventType server_events = EventType::READ;
        if (edge_) server_events = server_events | EventType::EDGE;

        if (!dispatcher_->add_event(server_fd_, server_events,
                [this](int, EventType events) {
                    if (has_event(events, EventType::READ)) handle_accept();
                })) {
            std::cerr << "Failed to register listen fd" << std::endl;
            return false;
        }

        running_ = true;
        std::cout << name_ << " started on port " << port_ << std::endl;

        while (running_) {
            int n = dispatcher_->wait_events(1000);
            if (n < 0) {
                if (errno == EINTR) continue;
                perror("wait_events");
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

protected:
    // 子类可覆写 —— 默认：读一次 → 回 hello → 关闭
    virtual void on_client_readable(int client_fd) {
        if (edge_) {
            // ET 模式：必须一次读完；这里我们仍只响应一次请求，足够 demo。
            char buf[kDefaultReadBuffer];
            for (;;) {
                ssize_t n = ::read(client_fd, buf, sizeof(buf));
                if (n > 0) {
                    ::write(client_fd, kHttpHelloResponse, kHttpHelloResponseLen);
                    break;
                }
                if (n == 0) break;                          // 对端关闭
                if (errno == EAGAIN || errno == EWOULDBLOCK) return;
                break;                                      // 其它错误
            }
        } else {
            char buf[kDefaultReadBuffer];
            ssize_t n = ::read(client_fd, buf, sizeof(buf));
            if (n > 0) ::write(client_fd, kHttpHelloResponse, kHttpHelloResponseLen);
        }
        remove_client(client_fd);
    }

    void remove_client(int client_fd) {
        dispatcher_->remove_event(client_fd);
        ::close(client_fd);
    }

private:
    void handle_accept() {
        // ET 模式下需要循环 accept 至 EAGAIN；LT 模式只需一次
        for (;;) {
            sockaddr_in addr{};
            int client_fd = accept_one(&addr);
            if (client_fd < 0) break;

            if (!set_nonblocking(client_fd)) {
                ::close(client_fd);
                continue;
            }

            EventType ev = EventType::READ | EventType::ERROR | EventType::HANGUP;
            if (edge_) ev = ev | EventType::EDGE;

            dispatcher_->add_event(client_fd, ev,
                [this](int fd, EventType events) {
                    if (has_event(events, EventType::READ)) {
                        on_client_readable(fd);
                    } else if (has_event(events, EventType::ERROR) ||
                               has_event(events, EventType::HANGUP)) {
                        remove_client(fd);
                    }
                });

            if (!edge_) break; // LT：单次 accept 足够
        }
    }

protected:
    std::unique_ptr<EventDispatcher> dispatcher_;
    bool        edge_;
    const char* name_;
};

#endif // DISPATCHER_SERVER_H
