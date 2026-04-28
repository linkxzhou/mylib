# Architecture

本项目通过 `common/` 提供框架无关的 HTTP 协议层与运行时工具，各网络框架仅保留自身连接管理、事件循环或异步模型。

## common 模块

- `http_parser.h`：轻量 HTTP 请求解析，支持请求行、headers 与 `Content-Length` body。
- `http_response.h`：统一 HTTP 响应构造与序列化。
- `server_config.h`：从环境变量读取 host、port、backlog 等配置。
- `logging.h`：统一日志宏。
- `signal_handler.h`：SIGINT/SIGTERM 处理辅助。
- `socket_utils.h`：常用 socket 选项工具。

## 框架层

每个 `<framework>/<framework>_echo_server.cpp` 负责：

1. 初始化框架运行时。
2. 接收连接和读取请求。
3. 调用 `http::parse_request()`。
4. 调用 `http::Response::ok()` 或 `bad_request()` 生成响应。
5. 通过框架 API 写回响应。
