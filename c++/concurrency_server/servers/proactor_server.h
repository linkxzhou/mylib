// =============================================================================
// proactor_server.h
//
// Proactor 模型：应用发起异步 I/O → OS 完成后通过完成队列通知。
// Linux/macOS 上没有原生 IOCP，这里用"后台线程模拟异步 I/O + 完成事件队列"
// 来展示 Proactor 的结构（发起、完成事件、完成处理器）。
// =============================================================================

#ifndef PROACTOR_SERVER_H
#define PROACTOR_SERVER_H

#include "base/acceptor_server.h"
#include "base/server_registry.h"

struct CompletionEvent {
    int         fd;
    bool        ok;
    std::string data;   // 读到的请求
};

class AsyncInitiator {
public:
    using Handler = std::function<void(const CompletionEvent&)>;

    void async_read(int fd, Handler handler) {
        std::thread([fd, handler] {
            CompletionEvent ev{fd, false, {}};
            char buf[kDefaultReadBuffer];
            ssize_t n = ::read(fd, buf, sizeof(buf));
            ev.ok = (n > 0);
            if (n > 0) ev.data.assign(buf, n);
            handler(ev);
        }).detach();
    }

    void async_write(int fd, std::string data, Handler handler) {
        std::thread([fd, data, handler] {
            CompletionEvent ev{fd, false, {}};
            ssize_t n = ::write(fd, data.data(), data.size());
            ev.ok = (n >= 0);
            handler(ev);
        }).detach();
    }
};

class ProactorServer final : public AcceptorServer {
public:
    explicit ProactorServer(int port = 8080) : AcceptorServer(port) {}

protected:
    const char* name() const override { return "Proactor Server"; }

    void dispatch(int client_fd, const sockaddr_in&) override {
        // 使用 lambda 捕获 client_fd，handler 内部处理完成后关闭连接
        initiator_.async_read(client_fd,
            [this, client_fd](const CompletionEvent& read_ev) {
                if (!read_ev.ok) { ::close(client_fd); return; }
                initiator_.async_write(client_fd, kHttpHelloResponse,
                    [client_fd](const CompletionEvent&) { ::close(client_fd); });
            });
    }

private:
    AsyncInitiator initiator_;
};

#endif // PROACTOR_SERVER_H

REGISTER_SERVER("proactor", ProactorServer);
