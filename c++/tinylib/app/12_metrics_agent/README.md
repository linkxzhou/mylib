# 实时监控 / 指标采集 Agent（最小示例）

> 基于 tinylib 的 `TimeProvider` + `HttpRequest`，仅使用 tinylib。

## 1. 场景简介
周期性采集指标（伪造 CPU/MEM 值）并以 JSON POST 到远端收集端。

## 2. 依赖模块
| 头文件 | 说明 |
|---|---|
| `tinylib_timeprovider.h` | 高精度时间戳 |
| `tinylib_http.h` | HTTP 请求（内部使用 TcpClient） |

## 3. 构建与运行
```bash
g++ -std=c++11 -pthread -I../.. main.cpp ../../libtinylib.a -o metrics_agent

# 先启动 app/02_http_api_server 作为接收端
./metrics_agent http://127.0.0.1:8080/echo 1000 5
```

## 4. 已知限制（TODO）
- 指标为伪造值，未接入真实采集源（procfs / 系统 API）。
- 串行发送，没有异步 / 批量 / 失败重试逻辑。
