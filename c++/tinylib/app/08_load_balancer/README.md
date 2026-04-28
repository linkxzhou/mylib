# HTTP 反向代理 / 负载均衡（客户端侧 LB 示例）

> 基于 tinylib 的 `ConsistentHash` + `HttpRequest/TcpClient`，仅使用 tinylib。

## 1. 场景简介
演示"客户端侧负载均衡"：根据 key 通过一致性哈希选择后端节点，并向它发起 HTTP 请求。

## 2. 依赖模块
| 头文件 | 说明 |
|---|---|
| `tinylib_consistent_hash.h` | 一致性哈希环 |
| `tinylib_http.h` | HTTP 请求（内部使用 `TcpClient`） |

## 3. 构建与运行
```bash
g++ -std=c++11 -I../.. main.cpp ../../libtinylib.a -o lb_demo
./lb_demo user-42
```

需要至少一个后端 HTTP 服务（可用 `app/02_http_api_server`）监听在 `backends` 列表中配置的地址上。

## 4. 已知限制（TODO）
- 当前为客户端侧 LB。独立"反向代理进程"形态（接收下游请求 → 转发给上游）未实现；可在 `app/02_http_api_server` 基础上叠加本示例的选路逻辑完成。
- 尚未实现健康检查、熔断、重试等高级特性。
