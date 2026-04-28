# 高性能 HTTP API 服务器（最小示例）

> 基于 tinylib 的应用示例，仅使用 `tinylib_socket` + `tinylib_http`，不引入外部库。

## 1. 场景简介
演示一个最小可运行的 HTTP API 服务器：
- `GET /hello?name=xxx` 返回 JSON
- `POST /echo`          回显请求体
- 其他路径返回 404 JSON

## 2. 依赖模块
| 头文件 | 说明 |
|---|---|
| `tinylib_socket.h` | TCP socket 封装 |
| `tinylib_http.h`   | HTTP 请求/响应解析与构造 |
| `tinylib_exception.h` | 异常基类 |

## 3. 构建与运行
```bash
# 使用已构建好的 libtinylib.a（推荐）
g++ -std=c++11 -I../.. main.cpp ../../libtinylib.a -o http_api_server
./http_api_server 127.0.0.1 8080
curl http://127.0.0.1:8080/hello?name=tinylib
curl -X POST -d '{"msg":"hi"}' http://127.0.0.1:8080/echo
```

## 4. 已知限制（TODO）
- 单线程阻塞式处理，尚未接入 `tinylib::ThreadPool`；高并发场景需改造为 epoll + 线程池或接入 `tinylib_epoll_server`。
- 未做 keep-alive 连接复用，每个请求处理完成后直接关闭。
- 未实现 chunked 请求体、大文件流式处理。
