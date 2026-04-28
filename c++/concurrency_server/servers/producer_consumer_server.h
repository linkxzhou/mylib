#ifndef PRODUCER_CONSUMER_SERVER_H
#define PRODUCER_CONSUMER_SERVER_H

// Producer-Consumer 模型：主线程（生产者）只负责 accept 并将连接塞进阻塞队列，
// 后台多个 consumer 线程从队列里取连接做业务处理。
#include "base/acceptor_server.h"
#include "base/blocking_queue.h"
#include "base/server_registry.h"

class ProducerConsumerServer final : public AcceptorServer {
public:
    explicit ProducerConsumerServer(int port = 8080,
                                    int num_consumers = 4,
                                    size_t queue_size = 1024)
        : AcceptorServer(port), queue_(queue_size) {
        if (num_consumers <= 0) num_consumers = 2;
        for (int i = 0; i < num_consumers; ++i) {
            consumers_.emplace_back([this] { consume_loop(); });
        }
    }

    void stop() override {
        AcceptorServer::stop();
        queue_.shutdown();
        for (auto& t : consumers_) if (t.joinable()) t.join();
    }

protected:
    const char* name() const override { return "Producer-Consumer Server"; }

    void dispatch(int client_fd, const sockaddr_in&) override {
        if (!queue_.push(client_fd)) ::close(client_fd);
    }

private:
    void consume_loop() {
        int fd;
        while (queue_.pop(fd)) handle_request_once(fd);
    }

    BlockingQueue<int>        queue_;
    std::vector<std::thread>  consumers_;
};

#endif // PRODUCER_CONSUMER_SERVER_H

REGISTER_SERVER("producer_consumer", ProducerConsumerServer);
