#ifndef PROCESS_POOL2_SERVER_H
#define PROCESS_POOL2_SERVER_H

// 进程池模型 2：使用 SO_REUSEPORT，每个子进程独立监听同一端口，由内核做负载均衡。
#include "base/server_base.h"
#include "base/server_registry.h"

class ProcessPool2Server final : public ServerBase {
public:
    explicit ProcessPool2Server(int port = 8080, int pool_size = 4)
        : ServerBase(port), pool_size_(pool_size) {
        ::signal(SIGCHLD, SIG_IGN);
    }

    bool start() override {
        running_ = true;
        std::cout << "Process Pool2 Server (SO_REUSEPORT) started on port " << port_
                  << " with " << pool_size_ << " workers" << std::endl;

        for (int i = 0; i < pool_size_; ++i) {
            pid_t pid = ::fork();
            if (pid == 0) { worker_loop(); ::_exit(0); }
            if (pid < 0)  { perror("fork"); return false; }
            worker_pids_.push_back(pid);
        }
        while (running_) ::sleep(1);
        return true;
    }

    void stop() override {
        running_ = false;
        for (pid_t pid : worker_pids_) ::kill(pid, SIGTERM);
        for (pid_t pid : worker_pids_) ::waitpid(pid, nullptr, 0);
        ServerBase::stop();
    }

private:
    void worker_loop() {
        // 每个 worker 独立 bind/listen，启用 SO_REUSEPORT
        if (!create_listen_socket(/*reuseport=*/true)) {
            std::cerr << "Worker " << ::getpid() << " failed to listen" << std::endl;
            return;
        }
        std::cout << "Worker " << ::getpid() << " listening" << std::endl;
        while (running_) {
            sockaddr_in addr{};
            int client_fd = accept_one(&addr);
            if (client_fd < 0) continue;
            handle_request_once(client_fd);
        }
        ::close(server_fd_);
    }

    int                pool_size_;
    std::vector<pid_t> worker_pids_;
};

#endif // PROCESS_POOL2_SERVER_H

REGISTER_SERVER("process_pool2", ProcessPool2Server);
