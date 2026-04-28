#ifndef ACTOR_SERVER_H
#define ACTOR_SERVER_H

// Actor 模型：多个 Actor（每个独立线程 + 消息邮箱）；主线程轮询派发消息。
#include "base/acceptor_server.h"
#include "base/server_registry.h"
#include <unordered_map>

// -----------------------------------------------------------------------------
// 一个通用 Actor：拥有独立线程、消息队列（std::function<void()>），无共享状态。
// -----------------------------------------------------------------------------
class Actor {
public:
    explicit Actor(int id) : id_(id) {
        thread_ = std::thread([this] { run(); });
    }

    ~Actor() { stop(); }

    void send(std::function<void()> msg) {
        {
            std::lock_guard<std::mutex> lock(m_);
            mbox_.push(std::move(msg));
        }
        cv_.notify_one();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(m_);
            running_ = false;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    int id() const { return id_; }

private:
    void run() {
        for (;;) {
            std::function<void()> msg;
            {
                std::unique_lock<std::mutex> lock(m_);
                cv_.wait(lock, [this] { return !running_ || !mbox_.empty(); });
                if (!running_ && mbox_.empty()) return;
                msg = std::move(mbox_.front());
                mbox_.pop();
            }
            msg();
        }
    }

    int                                 id_;
    std::thread                         thread_;
    std::queue<std::function<void()>>   mbox_;
    std::mutex                          m_;
    std::condition_variable             cv_;
    bool                                running_ = true;
};

// -----------------------------------------------------------------------------
// Actor 系统 —— 轮询派发
// -----------------------------------------------------------------------------
class ActorSystem {
public:
    explicit ActorSystem(int n = 4) {
        if (n <= 0) n = 1;
        actors_.reserve(n);
        for (int i = 0; i < n; ++i) {
            actors_.emplace_back(std::unique_ptr<Actor>(new Actor(i)));
        }
    }

    void send(std::function<void()> msg) {
        int idx = next_.fetch_add(1) % actors_.size();
        actors_[idx]->send(std::move(msg));
    }

private:
    std::vector<std::unique_ptr<Actor>> actors_;
    std::atomic<int>                    next_{0};
};

// -----------------------------------------------------------------------------
// Actor 服务器
// -----------------------------------------------------------------------------
class ActorServer final : public AcceptorServer {
public:
    explicit ActorServer(int port = 8080, int num_actors = 4)
        : AcceptorServer(port), system_(num_actors) {}

protected:
    const char* name() const override { return "Actor Server"; }

    void dispatch(int client_fd, const sockaddr_in&) override {
        system_.send([client_fd] { handle_request_once(client_fd); });
    }

private:
    ActorSystem system_;
};

#endif // ACTOR_SERVER_H

REGISTER_SERVER("actor", ActorServer);
