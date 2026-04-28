# 共享内存 IPC 消息总线（最小示例）

> 基于 `tinylib::Shm + tinylib::MemQueue`，仅使用 tinylib。

## 1. 场景简介
在 System V 共享内存上构造一个 FIFO 消息队列，演示 push/pop。
本示例单进程同时做 producer+consumer；真实跨进程只需让另一个进程用同样
的 `shm_key` 打开同一块 shm 即可。

## 2. 依赖模块
| 头文件 | 说明 |
|---|---|
| `tinylib_shm.h` | System V 共享内存封装 |
| `tinylib_mem_queue.h` | 基于共享内存的循环队列 |

## 3. 构建与运行
```bash
g++ -std=c++11 -I../.. main.cpp ../../libtinylib.a -o ipc_bus

./ipc_bus          # 默认 key = 0x5AFE
./ipc_bus 23456    # 指定 key
```

运行结束会自动 `shm.del()` 清理，避免残留。

## 4. 已知限制（TODO）
- 没有演示跨进程同步（信号量、`tinylib_sem_mutex`），多进程并发 push/pop 需要自行加锁。
- 没有接入 `tinylib_mmap` 的持久化消息总线形态。
