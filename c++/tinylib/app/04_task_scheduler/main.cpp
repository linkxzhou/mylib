// 异步任务调度示例：基于 tinylib::TimeoutQueue + std::thread
//
// 展示：多生产者 push 任务 -> 多消费者线程 pop 执行；并演示
// TimeoutQueue 的 Timeout 超时清理能力。仅使用 tinylib + 标准库。
//
// 说明：tinylib::ThreadPool 的 Exec 模板参数较严格（需配合 Functor 体系），
// 因此此处用 std::thread 做最小 worker，突出调度队列本身的用法。

#include "tinylib_timeout_queue.h"

#include <atomic>
#include <chrono>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

struct Task {
  int id;
  std::string payload;
  void Run() const {
    std::cout << "[worker] run task id=" << id
              << " payload=" << payload << std::endl;
  }
};

int main() {
  // 超时 5 秒，初始容量 100
  tinylib::TimeoutQueue<Task*> queue(5 * 1000, 100);
  std::atomic<bool> stop{false};

  // 生产者：推入 10 个任务
  std::thread producer([&]() {
    for (int i = 0; i < 10; ++i) {
      Task* t = new Task{i, "payload-" + std::to_string(i)};
      uint32_t id = queue.GenerateId();
      if (!queue.Push(t, id)) {
        std::cerr << "[producer] push failed, id=" << id << "\n";
        delete t;
      } else {
        std::cout << "[producer] pushed id=" << id << "\n";
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  });

  // 2 个消费者：pop 并执行
  auto consume = [&](int wid) {
    Task* t = nullptr;
    while (!stop.load()) {
      if (queue.Pop(t) && t != nullptr) {
        std::cout << "[consumer " << wid << "] ";
        t->Run();
        delete t;
      } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    }
  };
  std::vector<std::thread> workers;
  for (int i = 0; i < 2; ++i) workers.emplace_back(consume, i);

  producer.join();

  // 留点时间让 worker 把剩下的 pop 完
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  stop = true;
  for (auto& t : workers) t.join();

  // 演示超时清理：push 一个不消费的任务，等超时后 Timeout() 会清除
  Task* left = new Task{999, "stale"};
  uint32_t id = queue.GenerateId();
  queue.Push(left, id);
  std::cout << "[main] queue.Size()=" << queue.Size()
            << " before Timeout()\n";
  queue.SetTimeout(0);  // 立即过期
  queue.Timeout();
  std::cout << "[main] queue.Size()=" << queue.Size()
            << " after Timeout()\n";
  // 注意：TimeoutQueue::Timeout() 只从队列里剔除，不会 delete 指针；
  // 这里 left 指针已丢失，真实工程中应配合 DataFunctor 回调释放内存。
  (void)left;
  return 0;
}
