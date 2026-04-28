// =============================================================================
// pipeline_server.h
//
// Pipeline 模型：请求按固定阶段依次处理，每阶段自带一个线程池 + 任务队列。
// 结构：Receive → Process → Respond → Send
// =============================================================================

#ifndef PIPELINE_SERVER_H
#define PIPELINE_SERVER_H

#include "base/acceptor_server.h"
#include "base/server_registry.h"

// 流水线数据包
struct PipelineData {
    int         fd;
    std::string raw;       // 阶段 1 读到的请求
    std::string response;  // 阶段 3 生成的响应
    explicit PipelineData(int f) : fd(f) {}
};

// 通用阶段：每阶段 = 线程池 + 输入队列 + processor(data) + 可选下一阶段
class PipelineStage {
public:
    using DataPtr = std::shared_ptr<PipelineData>;
    using Processor = std::function<bool(DataPtr&)>;   // 返回 false 表示终止流水线

    PipelineStage(int workers, Processor proc)
        : processor_(std::move(proc)), running_(true) {
        if (workers <= 0) workers = 1;
        for (int i = 0; i < workers; ++i)
            threads_.emplace_back([this] { loop(); });
    }

    ~PipelineStage() { stop(); }

    void submit(DataPtr data) {
        {
            std::lock_guard<std::mutex> lock(m_);
            q_.push(std::move(data));
        }
        cv_.notify_one();
    }

    void set_next(PipelineStage* next) { next_ = next; }

    void stop() {
        running_ = false;
        cv_.notify_all();
        for (auto& t : threads_) if (t.joinable()) t.join();
        threads_.clear();
    }

private:
    void loop() {
        for (;;) {
            DataPtr data;
            {
                std::unique_lock<std::mutex> lock(m_);
                cv_.wait(lock, [this] { return !running_ || !q_.empty(); });
                if (!running_ && q_.empty()) return;
                data = std::move(q_.front());
                q_.pop();
            }
            if (processor_(data) && next_) next_->submit(std::move(data));
        }
    }

    Processor                   processor_;
    std::atomic<bool>           running_;
    std::queue<DataPtr>         q_;
    std::mutex                  m_;
    std::condition_variable     cv_;
    std::vector<std::thread>    threads_;
    PipelineStage*              next_ = nullptr;
};

// Pipeline 服务器
class PipelineServer final : public AcceptorServer {
public:
    explicit PipelineServer(int port = 8080)
        : AcceptorServer(port),
          receive_(2, [](PipelineStage::DataPtr& d) -> bool {
              char buf[kDefaultReadBuffer];
              ssize_t n = ::read(d->fd, buf, sizeof(buf) - 1);
              if (n <= 0) { ::close(d->fd); return false; }
              d->raw.assign(buf, n);
              return true;
          }),
          process_(4, [](PipelineStage::DataPtr&) -> bool {
              std::this_thread::sleep_for(std::chrono::milliseconds(1));
              return true;
          }),
          respond_(2, [](PipelineStage::DataPtr& d) -> bool {
              d->response = kHttpHelloResponse;
              return true;
          }),
          send_(2, [](PipelineStage::DataPtr& d) -> bool {
              ::write(d->fd, d->response.c_str(), d->response.size());
              ::close(d->fd);
              return false;  // 终点
          }) {
        receive_.set_next(&process_);
        process_.set_next(&respond_);
        respond_.set_next(&send_);
    }

    void stop() override {
        AcceptorServer::stop();
        receive_.stop();
        process_.stop();
        respond_.stop();
        send_.stop();
    }

protected:
    const char* name() const override { return "Pipeline Server"; }

    void dispatch(int client_fd, const sockaddr_in&) override {
        receive_.submit(std::make_shared<PipelineData>(client_fd));
    }

private:
    PipelineStage receive_;
    PipelineStage process_;
    PipelineStage respond_;
    PipelineStage send_;
};

#endif // PIPELINE_SERVER_H

REGISTER_SERVER("pipeline", PipelineServer);
