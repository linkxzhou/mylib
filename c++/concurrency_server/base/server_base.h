#ifndef SERVER_BASE_H
#define SERVER_BASE_H

// =============================================================================
// ServerBase — 所有并发服务器的通用基类
// =============================================================================

#include <iostream>
#include <string>
#include <cstring>
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <fcntl.h>
#include <errno.h>
#include <signal.h>
#include <sys/wait.h>
#include <vector>
#include <atomic>
#include <memory>

// -----------------------------------------------------------------------------
// HTTP 响应常量
// -----------------------------------------------------------------------------
constexpr char kHttpHelloResponse[] =
    "HTTP/1.1 200 OK\r\n"
    "Content-Type: text/plain\r\n"
    "Content-Length: 13\r\n"
    "Connection: close\r\n"
    "\r\n"
    "Hello, World!";

constexpr size_t kHttpHelloResponseLen = sizeof(kHttpHelloResponse) - 1;
constexpr size_t kDefaultReadBuffer = 1024;

// -----------------------------------------------------------------------------
// 服务器基类
// -----------------------------------------------------------------------------
class ServerBase {
public:
    explicit ServerBase(int port = 8080) : port_(port), server_fd_(-1), running_(false) {}
    virtual ~ServerBase() { stop(); }

    virtual bool start() = 0;

    virtual void stop() {
        running_ = false;
        if (server_fd_ != -1) {
            ::close(server_fd_);
            server_fd_ = -1;
        }
    }

    bool is_running() const { return running_; }
    int  port()       const { return port_; }
    int  fd()         const { return server_fd_; }

protected:
    bool create_listen_socket(bool reuseport = false, int backlog = 128) {
        server_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (server_fd_ == -1) {
            perror("socket");
            return false;
        }

        int opt = 1;
        ::setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

#ifdef SO_REUSEPORT
        if (reuseport) {
            ::setsockopt(server_fd_, SOL_SOCKET, SO_REUSEPORT, &opt, sizeof(opt));
        }
#endif

        sockaddr_in addr{};
        addr.sin_family      = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port        = htons(port_);

        if (::bind(server_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            perror("bind");
            return false;
        }
        if (::listen(server_fd_, backlog) < 0) {
            perror("listen");
            return false;
        }
        return true;
    }

    static void handle_request_once(int client_fd) {
        char buf[kDefaultReadBuffer];
        ssize_t n = ::read(client_fd, buf, sizeof(buf) - 1);
        if (n > 0) {
#ifdef MSG_NOSIGNAL
            ::send(client_fd, kHttpHelloResponse, kHttpHelloResponseLen, MSG_NOSIGNAL);
#else
            ::write(client_fd, kHttpHelloResponse, kHttpHelloResponseLen);
#endif
        }
        ::close(client_fd);
    }

    static bool set_nonblocking(int fd) {
        int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags == -1) return false;
        return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) != -1;
    }

    int accept_one(sockaddr_in* out_addr = nullptr) {
        sockaddr_in addr{};
        socklen_t len = sizeof(addr);
        for (;;) {
            int fd = ::accept(server_fd_, reinterpret_cast<sockaddr*>(&addr), &len);
            if (fd >= 0) {
                if (out_addr) *out_addr = addr;
                return fd;
            }
            if (errno == EINTR) continue;
            return -1;
        }
    }

protected:
    int port_;
    int server_fd_;
    std::atomic<bool> running_;
};

#endif // SERVER_BASE_H
