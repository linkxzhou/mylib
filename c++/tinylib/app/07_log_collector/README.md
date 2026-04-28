# 日志收集与聚合服务（最小示例）

> 基于 tinylib 的日志模块，仅使用标准库 + tinylib。

## 1. 场景简介
多线程生产日志 → `tinylib::RollLogger` 异步写入本地滚动日志文件。

## 2. 依赖模块
| 头文件 | 说明 |
|---|---|
| `tinylib_logger.h` | 异步滚动日志 |

## 3. 构建与运行
```bash
g++ -std=c++11 -pthread -I../.. main.cpp ../../libtinylib.a -o log_collector
./log_collector ./logs
ls ./logs
```

## 4. 已知限制（TODO）
- 当前仅演示本地聚合。跨进程/跨机聚合可用 `tinylib::TcpClient` 把日志行发送到中心收集端（属于工程扩展，未在 demo 中实现）。
