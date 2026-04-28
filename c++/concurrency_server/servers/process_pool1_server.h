#ifndef PROCESS_POOL1_SERVER_H
#define PROCESS_POOL1_SERVER_H

// 进程池模型 1：预创建 N 个子进程，共享同一个监听 socket 竞争 accept。
//
// 与 AcceptorServer 的主循环模板不同：这里是"每个子进程自己跑 accept 循环"，
// 因此直接继承 ServerBase 手写循环。
#include "base/server_base.h"
#include "base/server_registry.h"

class ProcessPool1Server final : public ServerBase {
public:
    explicit ProcessPool1Server(int port = 8080, int pool_size = 4)
        : ServerBase(port), pool_size_(pool_size) {
        ::signal(SIGCHLD, SIG_IGN);
    }

    bool start() override {
        if (!create_listen_socket()) return false;
        running_ = true;

        std::cout << "Process Pool1 Server started on port " << port_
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
        // 子进程共享父进程的 server_fd_
        while (running_) {
            sockaddr_in addr{};
            int client_fd = accept_one(&addr);
            if (client_fd < 0) continue;
            handle_request_once(client_fd);
        }
    }

    int                pool_size_;
    std::vector<pid_t> worker_pids_;
};

#endif // PROCESS_POOL1_SERVER_H

REGISTER_SERVER("process_pool1", ProcessPool1Server);
