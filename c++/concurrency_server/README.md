# Concurrency Server

**C++11 / POSIX / 零第三方依赖** — 23 种经典服务器并发模型的横向对比教学项目。

---

## 快速上手

```bash
make clean && make          # 编译
./server thread_pool 8080   # 启动任意模型
./server                    # 列出所有可用模型
```

---

## 架构总览

```mermaid
classDiagram
    ServerBase <|-- AcceptorServer
    ServerBase <|-- DispatcherServer

    AcceptorServer <|-- SingleProcessServer
    AcceptorServer <|-- MultiProcessServer
    AcceptorServer <|-- MultiThreadServer
    AcceptorServer <|-- ThreadPoolServer
    AcceptorServer <|-- LeaderFollowerServer
    AcceptorServer <|-- WorkStealingServer
    AcceptorServer <|-- ActorServer
    AcceptorServer <|-- FiberServer
    AcceptorServer <|-- ProducerConsumerServer
    AcceptorServer <|-- HalfSyncAsyncServer
    AcceptorServer <|-- ProactorServer
    AcceptorServer <|-- PipelineServer
    AcceptorServer <|-- HybridServer
    AcceptorServer <|-- CoroutineServer
    AcceptorServer <|-- ProcessPool1Server
    AcceptorServer <|-- ProcessPool2Server

    DispatcherServer <|-- SelectServer
    DispatcherServer <|-- PollServer
    DispatcherServer <|-- EpollServer
    DispatcherServer <|-- KqueueServer
    DispatcherServer <|-- ReactorServer
    DispatcherServer <|-- EventLoopServer
    DispatcherServer <|-- KqueueServer
```

---

## 23 种并发模型对照表

| # | 模型名 | 注册 key | 基类 | 源文件 | 平台 | 核心要点 |
|---|--------|----------|------|--------|------|----------|
| 1 | 单进程 | `single_process` | AcceptorServer | `single_process_server.h` | 全平台 | 串行处理，最简单 |
| 2 | 多进程 | `multi_process` | AcceptorServer | `multi_process_server.h` | POSIX | fork 每连接一子进程 |
| 3 | 多线程 | `multi_thread` | AcceptorServer | `multi_thread_server.h` | 全平台 | detached 线程每连接 |
| 4 | 进程池1 | `process_pool1` | ServerBase | `process_pool1_server.h` | POSIX | 子进程竞争 accept |
| 5 | 进程池2 | `process_pool2` | ServerBase | `process_pool2_server.h` | Linux+ | SO_REUSEPORT 内核均衡 |
| 6 | 线程池 | `thread_pool` | AcceptorServer | `thread_pool_server.h` | 全平台 | 固定线程池 + 任务队列 |
| 7 | Leader-Follower | `leader_follower` | ServerBase | `leader_follower_server.h` | 全平台 | 一线程 accept，完成后选新 leader |
| 8 | Select | `select` | DispatcherServer | `select_server.h` | 全平台 | fd 数受 FD_SETSIZE 限制 |
| 9 | Poll | `poll` | DispatcherServer | `poll_server.h` | 全平台 | 无 fd 限制，线性扫描 |
| 10 | Epoll | `epoll` | DispatcherServer | `epoll_server.h` | Linux | O(1) 事件通知，支持 ET |
| 11 | Kqueue | `kqueue` | DispatcherServer | `kqueue_server.h` | BSD/macOS | O(1) 事件通知，功能超 epoll |
| 12 | Reactor | `reactor` | DispatcherServer | `reactor_server.h` | 全平台 | 事件驱动经典范式 |
| 13 | Event Loop | `event_loop` | DispatcherServer | `event_loop_server.h` | 全平台 | 单线程事件循环 + next_tick |
| 14 | 协程 | `coroutine` | AcceptorServer | `coroutine_server.h` | POSIX | ucontext 用户态协程 |
| 15 | Fiber | `fiber` | AcceptorServer | `fiber_server.h` | 全平台 | 轻量任务 + 调度器示意 |
| 16 | Actor | `actor` | AcceptorServer | `actor_server.h` | 全平台 | 每 Actor 独立线程 + 消息邮箱 |
| 17 | 生产者-消费者 | `producer_consumer` | AcceptorServer | `producer_consumer_server.h` | 全平台 | 阻塞队列解耦生产/消费 |
| 18 | 半同步/半异步 | `half_sync_async` | AcceptorServer | `half_sync_async_server.h` | 全平台 | 异步层 accept + 同步层处理 |
| 19 | Proactor | `proactor` | AcceptorServer | `proactor_server.h` | 全平台 | 模拟异步 I/O + 完成事件队列 |
| 20 | Pipeline | `pipeline` | AcceptorServer | `pipeline_server.h` | 全平台 | 多阶段流水线（Recv→Process→Send） |
| 21 | Work Stealing | `work_stealing` | AcceptorServer | `work_stealing_server.h` | 全平台 | 每线程 deque，空时偷邻居任务 |
| 22 | Hybrid | `hybrid` | AcceptorServer | `hybrid_server.h` | 全平台 | Reactor I/O + ThreadPool 业务 |
| 23 | （epoll/kqueue 已含在 10/11）| — | — | — | — | — |

> **平台说明**：epoll 仅 Linux；kqueue 仅 BSD/macOS；其余模型全平台可用（macOS/Linux/BSD）。

---

## 目录结构

```
concurrency_server/
├── README.md              # 本文件
├── CONTRIBUTING.md        # 新增模型指南
├── Makefile               # 构建、测试、基准
├── CMakeLists.txt         # IDE 集成（CLion/VSCode）
├── .gitignore
├── .clang-format          # Google 风格，4空格，100列
├── plan.md                # 重构计划与决策记录
├── main.cpp               # 统一入口，ServerRegistry 动态分发
├── base/                  # 通用基础设施
│   ├── server_base.h      # ServerBase（socket/listen/HTTP 回包）
│   ├── acceptor_server.h  # AcceptorServer（accept 循环骨架）
│   ├── dispatcher_server.h# DispatcherServer（I/O 多路复用骨架）
│   ├── thread_pool.h      # ThreadPool（固定线程池）
│   ├── blocking_queue.h   # BlockingQueue（多生产者多消费者）
│   ├── server_registry.h  # ServerRegistry + REGISTER_SERVER 宏
│   ├── event_dispatcher.h # EventDispatcher 抽象 + 工厂
│   ├── select/poll/epoll/kqueue_dispatcher.h
│   └── coroutine.{h,cpp}  # 用户态协程
├── servers/               # 23 种模型实现
│   └── *_server.h
├── tests/
│   ├── smoke_test.sh      # 集成冒烟测试（全 23 模型 HTTP 200）
│   └── concurrency_test.cpp # 单元测试（ThreadPool/BlockingQueue/Coroutine）
├── benchmark/
│   └── run_benchmark.sh
└── docker/
    ├── Dockerfile         # 多阶段构建（gcc:12-alpine → alpine）
    └── docker-compose.yml
```

---

## 构建与测试

```bash
# 普通构建
make

# 调试构建（ASan + UBSan）
DEBUG=1 make

# 单元测试
make unit-test

# 全模型冒烟测试
bash tests/smoke_test.sh

# 基准测试（需要 ab）
make bench
```

---

## 参与贡献

参考 [CONTRIBUTING.md](CONTRIBUTING.md) 新增并发模型。
