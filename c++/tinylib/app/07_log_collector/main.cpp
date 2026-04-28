// 日志收集 / 聚合示例：基于 tinylib::RollLogger
//
// 演示多线程并发打日志到同一个 RollLogger。默认输出到 stdout；
// 若要写文件滚动，请参见 tinylib_logger.h 中 RollBySize::Init 的签名。
// 仅使用 tinylib + 标准库。

#include "tinylib_logger.h"

#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {
void Producer(tinylib::RollLogger* log, int id, int count) {
  for (int i = 0; i < count; ++i) {
    log->info() << "[producer " << id << "] message " << i << std::endl;
  }
}
}  // namespace

int main() {
  try {
    tinylib::LoggerThreadGroup ltg;
    ltg.Start(1);

    tinylib::RollLogger log;
    // 不调用 init(...)：默认写入 std::cout，便于 demo 直接观察输出。
    // 若需写磁盘滚动日志，可：
    //   log.GetRoll().Init("./logs/app", 1 * 1024 * 1024, 5);
    log.SetupThread(&ltg);

    log.info() << "log collector started" << std::endl;

    std::vector<std::thread> threads;
    for (int i = 0; i < 4; ++i) {
      threads.emplace_back(Producer, &log, i, 20);
    }
    for (auto& t : threads) t.join();

    log.info() << "log collector stopped" << std::endl;

    // 强制把异步缓冲刷出
    ltg.Flush();
  } catch (const std::exception& e) {
    std::cerr << "[log-collector] error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
