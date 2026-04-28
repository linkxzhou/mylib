// 反向代理 / 负载均衡示例（客户端视角）：
//   - 基于 tinylib::ConsistentHash 将请求 key 映射到后端节点
//   - 基于 tinylib::HttpRequest/TcpClient 向选中的后端发起 HTTP 请求
// 仅使用 tinylib + 标准库。
//
// 注意：这里演示"客户端侧负载均衡"（LB 位于客户端，而非独立代理进程），
//       如需独立代理进程，可把这部分逻辑嵌入 app/02_http_api_server 并转发请求。

#include "tinylib_consistent_hash.h"
#include "tinylib_http.h"

#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  // 后端节点池（host:port）
  std::vector<std::string> backends = {
      "127.0.0.1:8081",
      "127.0.0.1:8082",
      "127.0.0.1:8083",
  };

  // 1. 构建一致性哈希环
  tinylib::ConsistentHash ring;
  for (unsigned int i = 0; i < backends.size(); ++i) {
    ring.AddNode(backends[i], i);
  }

  // 2. 根据 key 选中一个后端
  const std::string key = (argc >= 2) ? argv[1] : "user-42";
  unsigned int idx = 0;
  if (ring.GetIndex(key, idx) != 0) {
    std::cerr << "[lb] empty ring\n";
    return 1;
  }
  const std::string target = backends[idx];
  std::cout << "[lb] key=" << key << " -> backend=" << target << "\n";

  // 3. 组装 HTTP 请求并发往该后端
  tinylib::HttpRequest req;
  req.SetGetRequest("http://" + target + "/hello?from=lb&key=" + key);

  tinylib::HttpResponse resp;
  int rc = req.DoRequest(resp, 3000);
  if (rc != 0) {
    std::cerr << "[lb] upstream error, rc=" << rc << "\n";
    return 2;
  }

  std::cout << "[lb] status=" << resp.GetStatus() << " body=" << resp.GetContent()
            << "\n";
  return 0;
}
