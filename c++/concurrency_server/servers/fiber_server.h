#ifndef FIBER_SERVER_H
#define FIBER_SERVER_H

// Fiber / Green Thread 模型：示意性实现 —— 由一个 worker 线程池作为调度器，
// 每个 "fiber" 是一段待执行的任务。这里不实现真正的栈切换，重点是展示
// "轻量用户态任务 + 调度器"这一结构。
#include "base/acceptor_server.h"
#include "base/server_registry.h"

class FiberScheduler {
public:
    explicit FiberScheduler(int workers = 2) : running_(true) {
        if (workers <= 0) workers = 2;
        for (int i = 0; i < workers; ++i) {
            workers_.emplace_back([this] { loop(); });
        }
    }

    ~FiberScheduler() { stop(); }

    void schedule(std::function<void()> fiber) {
        {
            std::lock_guard<std::mutex> lock(m_);
            ready_.push(std::move(fiber));
        }
        cv_.notify_one();
    }

    void stop() {
        running_ = false;
        cv_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
        workers_.clear();
    }

private:
    void loop() {
        for (;;) {
            std::function<void()> fiber;
            {
                std::unique_lock<std::mutex> lock(m_);
                cv_.wait(lock, [this] { return !running_ || !ready_.empty(); });
                if (!running_ && ready_.empty()) return;
                fiber = std::move(ready_.front());
                ready_.pop();
            }
            fiber();
        }
    }

    std::atomic<bool>                   running_;
    std::queue<std::function<void()>>   ready_;
    std::mutex                          m_;
    std::condition_variable             cv_;
    std::vector<std::thread>            workers_;
};

class FiberServer final : public AcceptorServer {
public:
    explicit FiberServer(int port = 8080, int workers = 2)
        : AcceptorServer(port), scheduler_(workers) {}

    void stop() override {
        AcceptorServer::stop();
        scheduler_.stop();
    }

protected:
    const char* name() const override { return "Fiber Server"; }

    void dispatch(int client_fd, const sockaddr_in&) override {
        scheduler_.schedule([client_fd] { handle_request_once(client_fd); });
    }

private:
    FiberScheduler scheduler_;
};

#endif // FIBER_SERVER_H

REGISTER_SERVER("fiber", FiberServer);
