# Concurrency Server

**C++11 / POSIX / 零第三方依赖** — 23 种经典服务器并发模型的横向对比教学项目。

每种模型均以最精简的方式实现同一个功能：监听 TCP 端口，返回 `Hello, World!`；通过对比同一任务的不同解法，直观理解各并发范式的结构、优缺点和适用场景。

---

## 快速上手

```bash
# 编译
make clean && make

# 启动任意模型（默认端口 8080）
./server thread_pool
./server thread_pool 9090    # 自定义端口

# 列出所有可用模型
./server
```

---

## 架构总览

所有模型共享同一套基础设施，沿两条继承线扩展：

```
ServerBase
├── AcceptorServer      ← 主线程 accept 循环骨架（16 个模型）
│   ├── single_process, multi_process, multi_thread
│   ├── process_pool1/2, thread_pool, leader_follower
│   ├── work_stealing, actor, fiber, coroutine
│   ├── producer_consumer, half_sync_async
│   ├── proactor, pipeline, hybrid
└── DispatcherServer    ← I/O 多路复用骨架（6 个模型）
    ├── select, poll
    ├── epoll (Linux), kqueue (BSD/macOS)
    └── reactor, event_loop
```

```mermaid
classDiagram
    ServerBase <|-- AcceptorServer
    ServerBase <|-- DispatcherServer

    AcceptorServer <|-- SingleProcessServer
    AcceptorServer <|-- MultiProcessServer
    AcceptorServer <|-- MultiThreadServer
    AcceptorServer <|-- ProcessPool1Server
    AcceptorServer <|-- ProcessPool2Server
    AcceptorServer <|-- ThreadPoolServer
    AcceptorServer <|-- LeaderFollowerServer
    AcceptorServer <|-- WorkStealingServer
    AcceptorServer <|-- ActorServer
    AcceptorServer <|-- FiberServer
    AcceptorServer <|-- CoroutineServer
    AcceptorServer <|-- ProducerConsumerServer
    AcceptorServer <|-- HalfSyncAsyncServer
    AcceptorServer <|-- ProactorServer
    AcceptorServer <|-- PipelineServer
    AcceptorServer <|-- HybridServer

    DispatcherServer <|-- SelectServer
    DispatcherServer <|-- PollServer
    DispatcherServer <|-- EpollServer
    DispatcherServer <|-- KqueueServer
    DispatcherServer <|-- ReactorServer
    DispatcherServer <|-- EventLoopServer
```

---

## 23 种并发模型对照表

| # | 模型名 | 启动 key | 基类 | 源文件 | 平台 | 行数 | 适用场景 |
|---|--------|----------|------|--------|------|------|----------|
| 1 | 单进程 | `single_process` | AcceptorServer | `single_process_server.h` | 全平台 | 22 | 极低并发、调试、学习基线 |
| 2 | 多进程 | `multi_process` | AcceptorServer | `multi_process_server.h` | POSIX | 38 | 进程隔离要求强、CGI 类场景 |
| 3 | 多线程 | `multi_thread` | AcceptorServer | `multi_thread_server.h` | 全平台 | 23 | 连接数少、快速原型 |
| 4 | 进程池1 | `process_pool1` | ServerBase | `process_pool1_server.h` | POSIX | 60 | 预 fork、多核 CPU 利用 |
| 5 | 进程池2 | `process_pool2` | ServerBase | `process_pool2_server.h` | Linux | 60 | SO_REUSEPORT 内核负载均衡 |
| 6 | 线程池 | `thread_pool` | AcceptorServer | `thread_pool_server.h` | 全平台 | 28 | 通用高并发首选，资源可控 |
| 7 | Leader-Follower | `leader_follower` | ServerBase | `leader_follower_server.h` | 全平台 | 69 | 无队列开销，低延迟场景 |
| 8 | Select | `select` | DispatcherServer | `select_server.h` | 全平台 | 20 | 教学、跨平台 I/O 多路复用 |
| 9 | Poll | `poll` | DispatcherServer | `poll_server.h` | 全平台 | 20 | 突破 select fd 数量限制 |
| 10 | Epoll | `epoll` | DispatcherServer | `epoll_server.h` | Linux | 34 | Linux 高并发生产标准 |
| 11 | Kqueue | `kqueue` | DispatcherServer | `kqueue_server.h` | BSD/macOS | 34 | macOS/BSD 高并发生产标准 |
| 12 | Reactor | `reactor` | DispatcherServer | `reactor_server.h` | 全平台 | 21 | 事件驱动架构的教学范本 |
| 13 | Event Loop | `event_loop` | DispatcherServer | `event_loop_server.h` | 全平台 | 33 | 单线程异步，Node.js 同款结构 |
| 14 | 协程 | `coroutine` | AcceptorServer | `coroutine_server.h` | POSIX | 94 | 同步写法异步执行，高可读性 |
| 15 | Fiber | `fiber` | AcceptorServer | `fiber_server.h` | 全平台 | 81 | 轻量用户态任务调度示意 |
| 16 | Actor | `actor` | AcceptorServer | `actor_server.h` | 全平台 | 106 | 无共享状态，消息传递并发 |
| 17 | 生产者-消费者 | `producer_consumer` | AcceptorServer | `producer_consumer_server.h` | 全平台 | 47 | 解耦 I/O 与业务，经典队列模型 |
| 18 | 半同步/半异步 | `half_sync_async` | AcceptorServer | `half_sync_async_server.h` | 全平台 | 47 | 分离异步 I/O 与同步业务层 |
| 19 | Proactor | `proactor` | AcceptorServer | `proactor_server.h` | 全平台 | 69 | 模拟异步 I/O 完成通知（IOCP 范式） |
| 20 | Pipeline | `pipeline` | AcceptorServer | `pipeline_server.h` | 全平台 | 132 | 多阶段流水线，吞吐量最大化 |
| 21 | Work Stealing | `work_stealing` | AcceptorServer | `work_stealing_server.h` | 全平台 | 97 | 负载自均衡，减少线程空闲 |
| 22 | Hybrid | `hybrid` | AcceptorServer | `hybrid_server.h` | 全平台 | 84 | Reactor + ThreadPool 工业级组合 |

> **平台说明**：`epoll` 仅 Linux；`kqueue` 仅 BSD/macOS；`process_pool2`（SO_REUSEPORT）需 Linux ≥ 3.9；其余全平台可用。

---

## 模型详解

### 一、进程 / 线程派生类

| 模型 | 核心思想 | 缺点 |
|------|----------|------|
| **单进程** | accept → handle → next，串行不并发 | 一个慢请求阻塞所有 |
| **多进程** | 每连接 `fork()`，进程隔离 | fork 开销大，内存重复 |
| **多线程** | 每连接 `std::thread`，共享内存 | 线程创建开销，栈内存消耗 |
| **进程池1** | 预 fork N 个子进程竞争同一 `accept` | accept 惊群（Linux ≥ 3.9 已内核解决） |
| **进程池2** | SO_REUSEPORT，内核分发到各子进程 | 需要 Linux ≥ 3.9 |
| **线程池** | 固定线程数 + 任务队列，连接入队消费 | 队列成为单点争用 |
| **Leader-Follower** | 只有 leader 线程 accept，处理完后从 follower 选新 leader | 实现复杂，负载不均时退化 |

### 二、I/O 多路复用类

| 模型 | 底层调用 | 特点 |
|------|----------|------|
| **Select** | `select()` | 跨平台；fd 上限 `FD_SETSIZE`（通常 1024） |
| **Poll** | `poll()` | 无 fd 上限；仍需线性扫描就绪事件 |
| **Epoll** | `epoll_wait()` | O(1) 就绪通知；支持 ET（边缘触发）；Linux 专属 |
| **Kqueue** | `kevent()` | macOS/BSD 版 epoll，功能更丰富（文件、进程、信号事件） |
| **Reactor** | Poll（跨平台） | 标准 Reactor 模式：事件分发 → 注册 Handler |
| **Event Loop** | Poll（跨平台） | 单线程事件循环；`next_tick()` 将回调推迟到本轮末尾 |

### 三、用户态并发类

| 模型 | 核心机制 | 说明 |
|------|----------|------|
| **协程** | `ucontext_t` 栈切换 | 同步写法，遇 I/O 自动 yield；macOS 上需 `-O0` 编译 |
| **Fiber** | ThreadPool 调度器 | 展示"轻量任务 + 调度器"结构；非真正栈切换 |
| **Actor** | 每 Actor 独立线程 + `BlockingQueue` 邮箱 | 无共享状态，消息传递，Erlang/Akka 范式 |

### 四、组合模式类

| 模型 | 结构 | 优势 |
|------|------|------|
| **生产者-消费者** | 主线程入队 → worker 线程出队处理 | 解耦 I/O accept 与业务处理 |
| **半同步/半异步** | 异步层（accept + 读取）→ 同步层（业务 worker） | 清晰分层，异步 I/O + 同步业务 |
| **Proactor** | 发起异步操作 → 完成事件队列 → 完成处理器 | IOCP 范式（Linux 上模拟实现） |
| **Pipeline** | Receive → Process → Respond → Send 四阶段流水线 | 各阶段独立线程池，吞吐量最大 |
| **Work Stealing** | 每线程持有 deque；空闲时偷其他线程队尾任务 | 自动负载均衡，减少线程空闲率 |
| **Hybrid** | Reactor 监听读事件 + ThreadPool 处理业务 | 工业界最常见组合（Netty/Nginx 结构） |

---

## 基础设施

```
base/
├── server_base.h        ServerBase：socket/bind/listen/HTTP 回包，所有模型的根
├── acceptor_server.h    AcceptorServer：accept 循环骨架，子类重写 dispatch()
├── dispatcher_server.h  DispatcherServer：I/O 多路复用骨架，子类重写事件处理
├── thread_pool.h        ThreadPool：固定大小线程池，任务队列 + condition_variable
├── blocking_queue.h     BlockingQueue<T>：有界阻塞队列，多生产者多消费者安全
├── server_registry.h    ServerRegistry + REGISTER_SERVER 宏：静态自注册工厂
├── event_dispatcher.h   EventDispatcher 抽象接口 + 平台自动选择工厂
├── select_dispatcher.h  Select 实现
├── poll_dispatcher.h    Poll 实现
├── epoll_dispatcher.h   Epoll 实现（#ifdef __linux__，非 Linux 提供空 stub）
├── kqueue_dispatcher.h  Kqueue 实现（#if __APPLE__ || __FreeBSD__）
└── coroutine.{h,cpp}    用户态协程：Scheduler + Coroutine，基于 ucontext
```

---

## 目录结构

```
concurrency_server/
├── README.md
├── CONTRIBUTING.md        新增模型指南
├── Makefile               构建 / 测试 / 基准
├── CMakeLists.txt         CLion / VSCode 集成
├── .gitignore
├── .clang-format          Google 风格，4 空格，100 列
├── plan.md                重构计划与决策记录
├── main.cpp               统一入口，ServerRegistry 动态分发
├── base/                  通用基础设施（见上方）
├── servers/               22 个 *_server.h
├── tests/
│   ├── smoke_test.sh      集成冒烟测试（全模型 HTTP 200 验证）
│   └── concurrency_test.cpp  单元测试（ThreadPool / BlockingQueue / Coroutine）
├── benchmark/
│   └── run_benchmark.sh
└── docker/
    ├── Dockerfile         多阶段构建（gcc:12-alpine → alpine，镜像 < 30 MB）
    └── docker-compose.yml
```

---

## 构建与测试

```bash
# 普通构建（-Wall -Wextra -Wpedantic，零 warning）
make

# 调试构建（AddressSanitizer + UndefinedBehaviorSanitizer）
DEBUG=1 make

# 单元测试（ThreadPool / BlockingQueue / Coroutine，7 个用例）
make unit-test

# 全模型集成冒烟测试（逐一启动 + curl 验证 HTTP 200）
bash tests/smoke_test.sh

# 基准测试（需要 ab，默认 -n 100000 -c 1000）
make bench

# Docker 运行
docker build -f docker/Dockerfile -t concurrency_server .
docker run -p 8080:8080 concurrency_server thread_pool
```

---

## 设计约束

| 约束 | 说明 |
|------|------|
| C++11 | 不使用 C++14/17/20 特性 |
| 零第三方依赖 | 仅 POSIX / C++ 标准库 |
| 每模型 ≤ 150 行 | 保持可读性，聚焦并发结构本身 |
| `-Wall -Wextra -Wpedantic` 零 warning | 在 macOS / Linux 均可编译 |
| 不含生产级特性 | 无 TLS、无 HTTP/2、无 WebSocket，聚焦并发模型教学 |

---

## 参与贡献

参考 [CONTRIBUTING.md](CONTRIBUTING.md) 新增并发模型。
