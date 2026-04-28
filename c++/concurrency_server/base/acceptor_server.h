#ifndef ACCEPTOR_SERVER_H
#define ACCEPTOR_SERVER_H

// =============================================================================
// AcceptorServer —— "主线程 accept 循环"系列模型的共同骨架
// ---------------------------------------------------------------------------
// 适用模型：single_process / multi_process / multi_thread / thread_pool /
//           actor / fiber / producer_consumer / half_sync_async / pipeline /
//           proactor / hybrid …
// 子类只需要覆写 dispatch(client_fd, addr) —— 表达"拿到一个新连接后怎么办"。
// =============================================================================

#include "server_base.h"

class AcceptorServer : public ServerBase {
public:
    explicit AcceptorServer(int port = 8080) : ServerBase(port) {}

    // 默认 start：创建监听 socket → 主循环 accept → dispatch()
    // 如果子类有额外初始化（线程池启动、子进程 fork 等），可覆写 on_start()。
    bool start() override {
        if (!create_listen_socket()) return false;
        if (!on_start()) return false;

        running_ = true;
        on_started();

        while (running_) {
            sockaddr_in addr{};
            int client_fd = accept_one(&addr);
            if (client_fd < 0) {
                if (!running_) break;
                continue;
            }
            dispatch(client_fd, addr);
        }

        on_stop();
        return true;
    }

protected:
    // 子类唯一必须实现：分发一个新连接
    virtual void dispatch(int client_fd, const sockaddr_in& addr) = 0;

    // 可选钩子：启动前 / 已启动 / 停止时
    virtual bool on_start()   { return true; }
    virtual void on_started() {
        std::cout << name() << " started on port " << port_ << std::endl;
    }
    virtual void on_stop()    {}

    // 模型名（用于日志）
    virtual const char* name() const = 0;
};

#endif // ACCEPTOR_SERVER_H
