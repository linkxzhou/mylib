#ifndef LEADER_FOLLOWER_SERVER_H
#define LEADER_FOLLOWER_SERVER_H

// Leader-Follower 模型：固定线程池，每次只有一个线程作为 leader 在 accept，
// 拿到连接后立即"降级"为 worker 处理，再从 follower 中选举新 leader。
#include "base/server_base.h"
#include "base/server_registry.h"

class LeaderFollowerServer final : public ServerBase {
public:
    explicit LeaderFollowerServer(int port = 8080,
                                  size_t pool_size = std::thread::hardware_concurrency())
        : ServerBase(port), pool_size_(pool_size ? pool_size : 4), leader_index_(0) {}

    bool start() override {
        if (!create_listen_socket()) return false;
        running_ = true;
        std::cout << "Leader-Follower Server started on port " << port_
                  << " with " << pool_size_ << " threads" << std::endl;

        for (size_t i = 0; i < pool_size_; ++i) {
            threads_.emplace_back([this, i] { worker(i); });
        }
        for (auto& t : threads_) t.join();
        return true;
    }

    void stop() override {
        running_ = false;
        leader_cv_.notify_all();
        ServerBase::stop();
    }

private:
    void worker(size_t id) {
        while (running_) {
            {
                std::unique_lock<std::mutex> lock(leader_mutex_);
                leader_cv_.wait(lock, [this, id] {
                    return !running_ || leader_index_ == id;
                });
                if (!running_) return;
            }

            sockaddr_in addr{};
            int client_fd = accept_one(&addr);

            // 不论成功与否，立刻推举下一位 leader，然后本线程以 worker 身份处理
            promote_next();
            if (client_fd >= 0) handle_request_once(client_fd);
        }
    }

    void promote_next() {
        std::lock_guard<std::mutex> lock(leader_mutex_);
        leader_index_ = (leader_index_ + 1) % pool_size_;
        leader_cv_.notify_all();
    }

    size_t                    pool_size_;
    std::vector<std::thread>  threads_;
    std::mutex                leader_mutex_;
    std::condition_variable   leader_cv_;
    size_t                    leader_index_;
};

#endif // LEADER_FOLLOWER_SERVER_H

REGISTER_SERVER("leader_follower", LeaderFollowerServer);
