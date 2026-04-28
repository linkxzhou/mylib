# 异步任务调度系统

> 基于 tinylib 的应用示例骨架。

## 1. 场景简介
利用 `tinylib::TimeoutQueue` 和 `tinylib::ThreadPool` 实现一个带超时机制的异步任务调度器，模拟定时任务入队、处理和超时清理。

## 2. 依赖模块
| 头文件 | 说明 |
|---|---|
| `tinylib_thread_pool.h` | 异步任务处理线程池 |
| `tinylib_timeout_queue.h` | 任务超时队列管理 |
| `tinylib_logger.h` | 日志记录 |

## 3. 构建与运行
```bash
g++ -std=c++11 -I.. -I. main.cpp ../../tinylib_thread_pool.cpp ../../tinylib_logger.cpp -o task_scheduler
```
