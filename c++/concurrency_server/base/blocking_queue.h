#ifndef BASE_BLOCKING_QUEUE_H
#define BASE_BLOCKING_QUEUE_H

#include <condition_variable>
#include <mutex>
#include <queue>

// 线程安全的有界阻塞队列。
// 支持多生产者多消费者；shutdown() 后所有阻塞调用立即返回 false。
template <typename T>
class BlockingQueue {
public:
    explicit BlockingQueue(size_t capacity = 1024) : capacity_(capacity) {}

    // 入队：队满时阻塞；shutdown 后返回 false
    bool push(T v) {
        std::unique_lock<std::mutex> lock(m_);
        not_full_.wait(lock, [this] { return shutdown_ || q_.size() < capacity_; });
        if (shutdown_) return false;
        q_.push(std::move(v));
        not_empty_.notify_one();
        return true;
    }

    // 出队：队空时阻塞；shutdown 且队空后返回 false
    bool pop(T& out) {
        std::unique_lock<std::mutex> lock(m_);
        not_empty_.wait(lock, [this] { return shutdown_ || !q_.empty(); });
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop();
        not_full_.notify_one();
        return true;
    }

    // 通知所有等待者退出
    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(m_);
            shutdown_ = true;
        }
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(m_);
        return q_.size();
    }

private:
    size_t                  capacity_;
    std::queue<T>           q_;
    mutable std::mutex      m_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
    bool                    shutdown_ = false;
};

#endif // BASE_BLOCKING_QUEUE_H
