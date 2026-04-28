// 实时监控 / 指标采集 Agent 示例：
//   - 使用 tinylib::TimeProvider 周期性采集当前时间戳 + 伪指标
//   - 使用 tinylib::HttpRequest 将指标 POST 到远端收集端
// 仅依赖 tinylib + 标准库。

#include "tinylib_http.h"
#include "tinylib_timeprovider.h"

#include <chrono>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

namespace {

std::string BuildPayload(int seq) {
  struct timeval tv;
  tinylib::TimeProvider::GetInstance()->GetNow(&tv);
  std::ostringstream oss;
  oss << "{"
      << "\"seq\":" << seq << ","
      << "\"ts\":" << tv.tv_sec << ","
      << "\"metric.cpu\":" << (10 + seq % 50) << ","
      << "\"metric.mem\":" << (30 + seq % 20)
      << "}";
  return oss.str();
}

}  // namespace

int main(int argc, char** argv) {
  const std::string endpoint =
      (argc >= 2) ? argv[1] : "http://127.0.0.1:8080/echo";
  const int interval_ms = (argc >= 3) ? std::atoi(argv[2]) : 1000;
  const int max_iter = (argc >= 4) ? std::atoi(argv[3]) : 5;

  std::cout << "[metrics] endpoint=" << endpoint
            << " interval=" << interval_ms
            << "ms iterations=" << max_iter << "\n";

  for (int i = 0; i < max_iter; ++i) {
    const std::string payload = BuildPayload(i);

    tinylib::HttpRequest req;
    req.SetPostRequest(endpoint, payload);
    req.SetContentType("application/json; charset=utf-8");

    tinylib::HttpResponse resp;
    int rc = req.DoRequest(resp, 3000);

    std::cout << "[metrics] seq=" << i << " payload=" << payload
              << " rc=" << rc << " status=" << resp.GetStatus() << "\n";

    std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
  }
  return 0;
}
