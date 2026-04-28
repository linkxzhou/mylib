#ifndef WORK_STEALING_SERVER_H
#define WORK_STEALING_SERVER_H

// Work Stealing 模型：每个 worker 线程拥有自己的 deque，自己的队列空时
// 从其它 worker 的 deque 尾部"偷"任务。
#include "base/acceptor_server.h"
#include "base/server_registry.h"
#include <deque>
#include <random>

class WorkStealingServer final : public AcceptorServer {
public:
    explicit WorkStealingServer(int port = 8080,
                                int threads = std::thread::hardware_concurrency())
        : AcceptorServer(port), n_(threads > 0 ? threads : 4) {
        for (int i = 0; i < n_; ++i)
            queues_.emplace_back(std::unique_ptr<LocalQueue>(new LocalQueue()));
    }

    bool start() override {
        if (!create_listen_socket()) return false;
        running_ = true;
        std::cout << name() << " started on port " << port_
                  << " with " << n_ << " workers" << std::endl;

        for (int i = 0; i < n_; ++i)
            workers_.emplace_back([this, i] { worker_loop(i); });

        while (running_) {
            sockaddr_in addr{};
            int client_fd = accept_one(&addr);
            if (client_fd < 0) { if (!running_) break; continue; }
            // 轮询派发到某个 worker 的本地队列
            int idx = next_.fetch_add(1) % n_;
            queues_[idx]->push(client_fd);
        }
        return true;
    }

    void stop() override {
        running_ = false;
        ServerBase::stop();
        for (auto& w : workers_) if (w.joinable()) w.join();
        workers_.clear();
    }

protected:
    const char* name() const override { return "Work Stealing Server"; }

    void dispatch(int, const sockaddr_in&) override { /* unused, start() 自己接管 */ }

private:
    struct LocalQueue {
        std::deque<int>    dq;
        mutable std::mutex m;

        void push(int v) { std::lock_guard<std::mutex> lk(m); dq.push_front(v); }
        bool pop(int& v) {
            std::lock_guard<std::mutex> lk(m);
            if (dq.empty()) return false;
            v = dq.front(); dq.pop_front();
            return true;
        }
        bool steal(int& v) {
            std::lock_guard<std::mutex> lk(m);
            if (dq.empty()) return false;
            v = dq.back(); dq.pop_back();
            return true;
        }
    };

    void worker_loop(int id) {
        std::mt19937 gen{std::random_device{}()};
        std::uniform_int_distribution<> dis(0, n_ - 1);
        while (running_) {
            int fd;
            bool got = queues_[id]->pop(fd);
            if (!got) {
                for (int attempts = 0; attempts < n_ && !got; ++attempts) {
                    int victim = dis(gen);
                    if (victim != id && queues_[victim]->steal(fd)) got = true;
                }
            }
            if (got) handle_request_once(fd);
            else std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }

    int                                         n_;
    std::vector<std::unique_ptr<LocalQueue>>    queues_;
    std::vector<std::thread>                    workers_;
    std::atomic<int>                            next_{0};
};

#endif // WORK_STEALING_SERVER_H

REGISTER_SERVER("work_stealing", WorkStealingServer);
