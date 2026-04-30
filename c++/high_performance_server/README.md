# High Performance Server

这是一个高性能网络服务器实现集合，展示了多种现代 C++ 网络编程框架的使用方法。每个实现都是一个简单的 HTTP Echo 服务器，用于演示不同框架的特性和性能特点。

所有框架共享 `common/` 公共模块，统一了 HTTP 协议解析、响应构建、日志、配置和 socket 工具层，使每个框架实现仅需关注自身的连接管理和事件模型。

## 项目概览

本项目包含以下 10 种网络框架的实现：

| 框架 | 类型 | C++ 标准 | 特点 | 代表的开源项目 |
|------|------|----------|------|----------------|
| **libevent** | 事件驱动 | C++17 | 跨平台、轻量级、广泛使用 | Memcached, Tor, Chromium, tmux |
| **libev** | 事件驱动 | C++17 | 高性能、Linux 优化 | Node.js (早期版本), PowerDNS, Varnish |
| **libuv** | 事件驱动 | C++17 | Node.js 底层、跨平台 | Node.js, Julia, Luvit, pyuv |
| **Boost.Asio** | 异步 I/O | C++17 | 功能丰富、标准化 | Beast (HTTP/WebSocket), cpp-netlib, Riak |
| **ACE** | 面向对象 | C++17 | 企业级、模式丰富 | TAO (CORBA), OpenDDS, JAWS Web Server |
| **Seastar** | 无共享 | C++17 | 极高性能、现代设计 | ScyllaDB, Redpanda, Seastar HTTP Server |
| **Wangle** | 异步 | C++17 | Facebook 开源、Pipeline 架构 | Proxygen, McRouter, Facebook Services |
| **Proxygen** | HTTP 专用 | C++17 | Facebook HTTP 库 | Facebook Web Services, Instagram API |
| **Mongoose** | 嵌入式 | C++17 | 轻量级、易集成 | ESP32 项目, IoT 设备, 嵌入式 Web 服务器 |
| **libco** | 协程 | C++17 | 腾讯开源协程库（Linux x86-64） | WeChat 后台服务、协程网络服务 |

> **平台说明**：libco 仅支持 Linux x86-64，macOS 构建默认跳过；Seastar 在 macOS 默认禁用，可通过 `--config=with_seastar` 启用。

---

## 项目结构

```
high_performance_server/
├── common/                     # 公共模块（header-only，C++17 兼容）
│   ├── http_parser.h           # HTTP 请求解析
│   ├── http_response.h         # HTTP 响应构建
│   ├── server_config.h         # 服务器配置（端口、backlog 等）
│   ├── logging.h               # 日志宏（LOG_INFO / LOG_ERROR / LOG_DEBUG）
│   ├── signal_handler.h        # 优雅关闭（SIGINT/SIGTERM）
│   ├── socket_utils.h          # SO_REUSEPORT / TCP_NODELAY / KEEPALIVE
│   ├── BUILD
│   └── tests/                  # common 单元测试
│       ├── http_parser_test.cpp
│       ├── http_response_test.cpp
│       └── BUILD
├── libevent/ libev/ libuv/
├── boost_asio/ ace/ seastar/
├── wangle/ proxygen/ mongoose/
├── libco/
├── third_party/                # 外部依赖 BUILD 文件
│   ├── libco.BUILD             # libco 源码编译（Linux only）
│   ├── mongoose.BUILD          # mongoose 源码编译
│   ├── system_libevent.BUILD   # 系统 libevent 包装
│   ├── system_libev.BUILD
│   ├── system_libuv.BUILD
│   ├── system_boost.BUILD
│   ├── system_ace.BUILD
│   ├── system_facebook_cpp.BUILD  # wangle + proxygen + folly 共享仓库
│   └── system_seastar.BUILD
├── benchmark/
│   └── scripts/
│       ├── run_all.sh          # wrk 压测脚本
│       └── smoke_test.sh       # 功能冒烟测试
├── docs/
│   ├── architecture.md         # 公共模块架构说明
│   ├── contributing.md         # 贡献指南
│   └── framework_comparison.md # 框架选型决策树
├── .bazelrc                    # Bazel 配置（C++17、sanitizer、macos_minimum_os）
├── .clang-format               # 代码风格（Google style，列宽 100）
├── .editorconfig               # 跨编辑器缩进规则
├── .gitignore
├── .github/workflows/
│   ├── build.yml               # CI（Ubuntu + macOS 矩阵构建）
│   └── sanitizer.yml           # 夜间 ASan/UBSan 构建
├── CMakeLists.txt              # CMake 备选构建
├── MODULE.bazel                # Bzlmod 依赖声明
├── Dockerfile                  # Ubuntu 22.04 多阶段构建
├── docker-compose.yml          # 10 个框架全覆盖
└── build_all_bazel.sh          # 统一构建脚本
```

---

## common 公共模块

所有框架均依赖 `//common:common`，通过统一接口消除重复逻辑。

### `http_parser.h` — HTTP 请求解析

```cpp
namespace http {
struct Request {
    std::string method, path, version;
    std::map<std::string, std::string> headers;
    std::string body;
};
// 返回值：1=解析成功  0=数据不完整  -1=格式错误
int parse_request(const char* data, size_t len, Request& req);
}
```

- 正确处理请求行、多个 header、`Content-Length` body
- 数据不完整时返回 0，调用方继续积累缓冲区

### `http_response.h` — HTTP 响应构建

```cpp
namespace http {
struct Response {
    static Response ok(const std::string& body);
    static Response bad_request();
    std::string serialize() const;   // 序列化为完整 HTTP 响应字符串
};
}
```

### `server_config.h` — 配置

```cpp
namespace server {
struct Config {
    std::string host = "0.0.0.0";
    int port = 8080;
    int backlog = 128;
    static Config from_env();   // 读取 SERVER_HOST / SERVER_PORT / SERVER_BACKLOG
};
}
```

### 其他头文件

| 头文件 | 功能 |
|--------|------|
| `logging.h` | `LOG_INFO / LOG_ERROR / LOG_DEBUG` 带级别日志宏 |
| `signal_handler.h` | `setup_signal_handler(flag)` 注册 SIGINT/SIGTERM |
| `socket_utils.h` | `set_nonblocking / set_reuseport / set_tcp_nodelay / set_keepalive` |

---

## 各框架详细架构

### 1. libevent — 事件驱动架构

**特点**:
- **跨平台兼容性**: 支持 Linux (epoll)、macOS (kqueue)、Windows (IOCP) 等多种平台
- **多种 I/O 多路复用**: 自动选择最优的 I/O 机制 (epoll/kqueue/select)
- **缓冲事件处理**: 内置缓冲区管理，简化网络编程
- **HTTP 支持**: 内置 HTTP 服务器和客户端功能

```mermaid
flowchart TD
    A[Client Socket] --> B[event_base 事件循环]
    B --> C{I/O 多路复用}
    C -->|Linux| D[epoll]
    C -->|macOS| E[kqueue]
    C -->|Windows| F[IOCP]
    C -->|通用| G[select/poll]

    D --> H[evconnlistener 监听器]
    E --> H
    F --> H
    G --> H

    H --> I[bufferevent 缓冲事件]
    I --> J[echo_read_cb 读回调]
    J --> K[http::parse_request]
    K --> L[http::Response::ok]
    L --> M[bufferevent_write]
    M --> N[Client Response]
```

**核心组件**: `event_base` / `evconnlistener` / `bufferevent` / `echo_read_cb`

---

### 2. libev — 高性能事件循环

**特点**:
- **极致性能**: 专为高性能设计，最小化系统调用开销
- **轻量级设计**: 代码简洁，内存占用极小
- **多种事件类型**: 支持 I/O、定时器、信号、子进程等事件

```mermaid
flowchart TD
    A[Client Connection] --> B[ev_loop 主事件循环]
    B --> C[ev_io accept_watcher]
    C --> D[accept_cb]
    D --> E[ev_io client_watcher]
    E --> F[client_cb]
    F --> G[http::parse_request]
    G --> H[http::Response::ok]
    H --> I[send / write]
    I --> J[Client Response]
```

**核心组件**: `ev_loop` / `ev_io` / `accept_cb` / `client_cb`

---

### 3. libuv — 跨平台异步 I/O

**特点**:
- **Node.js 底层**: Node.js 核心依赖，经过大规模生产验证
- **跨平台统一**: 统一 API 抽象不同平台的异步 I/O
- **线程池**: 内置线程池处理文件 I/O 和 CPU 密集任务

```mermaid
flowchart TD
    A[Client Connection] --> B[uv_loop_t 事件循环]
    B --> C[uv_tcp_t server]
    C --> D[uv_listen]
    D --> E[on_new_connection]
    E --> F[uv_tcp_t client]
    F --> G[uv_read_start]
    G --> H[echo_read 读回调]
    H --> I[http::parse_request]
    I --> J[http::Response::ok]
    J --> K[uv_write]
    K --> L[Client Response]
```

**核心组件**: `uv_loop_t` / `uv_tcp_t` / `uv_read_start` / `uv_write`

---

### 4. Boost.Asio — 异步网络编程

**特点**:
- **C++ 标准候选**: 设计现代，可能成为 C++ 标准库的一部分
- **类型安全**: 强类型系统，编译时错误检查
- **协程支持**: 支持 C++20 协程，简化异步编程

```mermaid
flowchart TD
    A[Client Connection] --> B[io_context]
    B --> C[tcp::acceptor]
    C --> D[async_accept]
    D --> E[session 对象]
    E --> F[async_read_some]
    F --> G[read_handler]
    G --> H[http::parse_request]
    H --> I[http::Response::ok]
    I --> J[async_write]
    J --> K[Client Response]
```

**核心组件**: `io_context` / `tcp::acceptor` / `session` / `async_read_some` / `async_write`

---

### 5. ACE — 自适应通信环境

**特点**:
- **企业级框架**: 经过大型企业系统验证的成熟框架
- **设计模式丰富**: 实现了 Reactor、Proactor、Acceptor-Connector 等模式
- **跨平台**: 支持 40+ 种操作系统和编译器

```mermaid
flowchart TD
    A[Client Connection] --> B[ACE_Reactor]
    B --> C[Accept_Handler]
    C --> D[ACE_SOCK_Acceptor]
    D --> E[Echo_Handler]
    E --> F[ACE_SOCK_Stream recv]
    F --> G[http::parse_request]
    G --> H[http::Response::ok]
    H --> I[ACE_SOCK_Stream send]
    I --> J[Client Response]
```

**核心组件**: `ACE_Reactor` / `ACE_Event_Handler` / `ACE_SOCK_Acceptor` / `ACE_SOCK_Stream`

---

### 6. Seastar — 无共享架构

**特点**:
- **无共享设计**: 每个 CPU 核心独立运行，避免锁竞争
- **用户态网络栈**: 绕过内核，直接操作网络硬件 (DPDK)
- **Future/Promise**: 基于 future/promise 的协程模型

> macOS 默认禁用；通过 `--config=with_seastar` 启用真实构建（需 `brew install seastar`）。  
> 默认构建会产出 stub 二进制，打印提示后退出。

```mermaid
flowchart TD
    A[Client Connection] --> B[seastar::listen]
    B --> C[server_socket accept]
    C --> D[connected_socket]
    D --> E[input_stream read]
    E --> F[http::parse_request]
    F --> G[http::Response::ok]
    G --> H[output_stream write/flush]
    H --> I[Client Response]

    subgraph "Future/Promise 链"
        J[do_with]
        K[repeat]
        L[make_ready_future]
    end
```

**核心组件**: `app_template` / `server_socket` / `connected_socket` / `future<>`

---

### 7. Wangle — Pipeline 架构

**特点**:
- **Pipeline 设计**: 模块化的请求处理管道
- **Facebook 生产**: Facebook 内部大规模使用
- **类型安全**: 强类型的 Pipeline 组件

```mermaid
flowchart TD
    A[Client Connection] --> B[ServerBootstrap]
    B --> C[DefaultPipeline]
    C --> D[AsyncSocketHandler]
    D --> E[ByteToMessageDecoder]
    E --> F[HttpDecoder]
    F --> G[http::parse_request]
    G --> H[HttpHandler]
    H --> I[http::Response::ok]
    I --> J[IOBuf writeChain]
    J --> K[Client Response]
```

**核心组件**: `ServerBootstrap` / `DefaultPipeline` / `ByteToMessageDecoder` / `IOBuf`

---

### 8. Proxygen — HTTP 专用库

**特点**:
- **HTTP 专用**: 专为 HTTP/1.1 和 HTTP/2 优化
- **Facebook 开源**: Facebook 内部 HTTP 服务的基础
- **完整 HTTP/2**: 流复用、服务器推送、头部压缩

```mermaid
flowchart TD
    A[HTTP Request] --> B[HTTPServer]
    B --> C[HTTPSessionAcceptor]
    C --> D[HTTPSession]
    D --> E[HTTPTransaction]
    E --> F[EchoHandler]
    F --> G[onRequest / onHeaders / onBody / onEOM]
    G --> H[http::Response::ok body 组装]
    H --> I[ResponseBuilder sendWithEOM]
    I --> J[HTTP Response]
```

**核心组件**: `HTTPServer` / `RequestHandler` / `RequestHandlerFactory` / `ResponseBuilder`

---

### 9. Mongoose — 嵌入式 Web 服务器

**特点**:
- **轻量级**: 单文件实现，零外部依赖
- **嵌入式友好**: 适合资源受限环境（ESP32、RTOS）
- **多协议**: HTTP、WebSocket、MQTT、CoAP 统一接口

```mermaid
flowchart TD
    A[HTTP Request] --> B[mg_mgr 连接管理器]
    B --> C[mg_http_listen]
    C --> D[mg_connection]
    D --> E{事件类型}
    E -->|MG_EV_HTTP_MSG| F[mg_http_message]
    F --> G[URI 解析]
    G --> H[业务逻辑]
    H --> I[mg_http_reply]
    I --> J[Client Response]
```

**核心组件**: `mg_mgr` / `mg_connection` / `mg_http_listen` / `mg_http_reply`

---

### 10. libco — 协程网络库

**特点**:
- **协程并发**: 基于 ucontext 的共享栈协程，每连接一个协程
- **透明 hook**: `co_enable_hook_sys()` 将系统调用（read/write/connect）透明化为协程切换
- **腾讯生产**: 广泛用于 WeChat 后台服务
- **平台限制**: 仅支持 Linux x86-64，macOS/ARM 不支持（内联汇编 rdtscp 约束）

> **macOS 构建自动跳过**：`bazel build //...` 在 macOS 上会忽略 `//libco:libco_echo_server`。  
> Linux x86-64 上可正常构建。

```mermaid
flowchart TD
    A[main] --> B[socket + listen]
    B --> C[co_create accept_routine]
    C --> D[co_resume / co_eventloop]

    D --> E[accept_routine]
    E --> F[accept 阻塞→协程切换]
    F --> G[co_create client_routine]
    G --> H[co_resume]

    H --> I[client_routine]
    I --> J[co_enable_hook_sys]
    J --> K[read 阻塞→协程切换]
    K --> L[http::parse_request]
    L --> M{解析结果}
    M -->|成功| N[http::Response::ok]
    M -->|失败| O[http::Response::bad_request]
    N --> P[write 回写]
    O --> P
    P --> Q[close fd + free task]

    subgraph "协程调度器"
        D
        co_resume
        co_yield_ct
    end

    subgraph "Hook 系统调用"
        J
        K
        P
    end
```

**核心组件**:
- `co_create` / `co_resume` / `co_yield_ct`: 协程生命周期管理
- `co_enable_hook_sys()`: 启用系统调用 hook，read/write 自动触发协程切换
- `co_eventloop`: 事件循环，驱动所有协程调度
- `task_t`: 每连接的协程上下文，持有 fd 和协程指针

**实现关键点**:
```cpp
// 每个客户端连接创建一个协程
struct task_t { stCoRoutine_t* co; int fd; };

void* client_routine(void* arg) {
    co_enable_hook_sys();           // 启用 hook，让 read/write 触发协程切换
    task_t* task = (task_t*)arg;
    // ... read/parse/write 逻辑 ...
    free(task);                     // 连接结束释放 task
    return NULL;
}
```

---

## 性能对比

> 说明：以下图表为示例参考数据，用于展示不同框架的典型性能区间，不代表本机实测结果。实际性能取决于 OS、CPU、内存、编译选项、依赖版本和并发参数。请使用 `benchmark/scripts/run_all.sh` 在目标环境中生成真实数据。

```mermaid
xychart-beta
    title "Performance Comparison (Requests/sec, Reference Only)"
    x-axis ["libevent", "libev", "libuv", "Boost.Asio", "ACE", "Seastar", "Wangle", "Proxygen", "Mongoose", "libco"]
    y-axis "Requests per Second" 0 --> 100000
    bar [25000, 30000, 28000, 22000, 18000, 80000, 35000, 40000, 15000, 26000]
```

---

## 快速开始

### 环境要求

- **macOS**: Xcode Command Line Tools + Homebrew
- **Linux**: GCC 9+ 或 Clang 10+，glibc 2.17+
- **Bazel**: 9.x（推荐通过 Bazelisk 安装）
- **C++ 标准**: C++17

### 安装 Bazel

```bash
# 推荐方式（自动跟随版本）
brew install bazelisk          # macOS
npm install -g @bazel/bazelisk # 其他平台

# 或直接安装固定版本
brew install bazel             # macOS
sudo apt install bazel         # Ubuntu/Debian
```

### 安装系统依赖

```bash
# macOS（Homebrew）
brew install libevent libev libuv boost ace
brew install folly wangle proxygen          # wangle / proxygen 可选

# Ubuntu / Debian
sudo apt-get install -y \
    libevent-dev libev-dev libuv1-dev \
    libboost-all-dev libace-dev

# CentOS / RHEL
sudo yum install libevent-devel libev-devel libuv-devel boost-devel
```

### 构建

```bash
# 构建全部（libco 在 macOS 上自动跳过）
bazel build //...

# 使用封装脚本（支持 --config 选项）
./build_all_bazel.sh
./build_all_bazel.sh --config=release
./build_all_bazel.sh --config=debug

# 构建单个目标
bazel build //libevent:libevent_echo_server
bazel build //wangle:wangle_echo_server
bazel build //proxygen:proxygen_echo_server

# Seastar 可选构建（需本机已安装 seastar）
bazel build --config=with_seastar //seastar:seastar_echo_server
```

### 运行测试

```bash
# 运行 common 模块单元测试
bazel test //common/tests:all

# 运行全部测试套件
bazel test //:all_tests

# 冒烟测试（需先启动目标服务器）
./benchmark/scripts/smoke_test.sh http://localhost:8080/
```

### 运行服务器

```bash
# 直接运行（监听 0.0.0.0:8080）
bazel run //libevent:libevent_echo_server
bazel run //libev:libev_echo_server
bazel run //libuv:libuv_echo_server
bazel run //boost_asio:boost_asio_echo_server
bazel run //ace:ace_echo_server
bazel run //wangle:wangle_echo_server
bazel run //proxygen:proxygen_echo_server
bazel run //mongoose:mongoose_echo_server

# 自定义端口（通过环境变量）
SERVER_PORT=9090 bazel run //libevent:libevent_echo_server

# 测试
curl http://localhost:8080/hello
curl -X POST -d 'body content' http://localhost:8080/echo
```

### 性能压测

```bash
# 需要安装 wrk
brew install wrk               # macOS
sudo apt install wrk           # Ubuntu

# 一键压测所有框架（每个 30 秒，64 并发）
DURATION=30s CONNECTIONS=64 ./benchmark/scripts/run_all.sh

# 结果保存在 benchmark/results/
```

---

## Sanitizer 调试构建

```bash
# AddressSanitizer（检测内存错误）
bazel build --config=asan //libevent:libevent_echo_server

# UndefinedBehaviorSanitizer
bazel build --config=ubsan //...

# ThreadSanitizer（检测数据竞争）
bazel build --config=tsan //boost_asio:boost_asio_echo_server
```

---

## Docker 支持

```bash
# 构建镜像（多阶段，Ubuntu 22.04）
docker build -t high-performance-server .

# 运行单个框架容器
docker run -p 8080:8080 high-performance-server

# 使用 docker-compose 启动全部 10 个框架（各占不同端口）
docker-compose up

# 端口分配
# 8080 libevent  8081 libuv     8082 libev
# 8083 boost-asio 8084 ace      8085 seastar
# 8086 wangle    8087 proxygen  8088 mongoose  8089 libco
```

---

## 框架选择指南

| 场景 | 推荐框架 | 理由 |
|------|----------|------|
| **高并发 Web 服务** | Seastar, Proxygen | 极高性能，现代架构 |
| **跨平台应用** | Boost.Asio, libuv | 标准化，跨平台支持好 |
| **嵌入式系统** | Mongoose, libevent | 轻量级，资源占用少 |
| **企业级应用** | ACE, Boost.Asio | 功能丰富，稳定可靠 |
| **微服务架构** | Wangle, Proxygen | Pipeline 设计，易扩展 |
| **协程模型学习** | libco | 共享栈协程，透明 hook |
| **学习事件循环** | libevent, libev | 代码简洁，易理解 |

```mermaid
quadrantChart
    title Framework Complexity vs Performance
    x-axis LowComplexity --> HighComplexity
    y-axis LowPerformance --> HighPerformance
    quadrant-1 高性能高复杂
    quadrant-2 高性能低复杂
    quadrant-3 低性能低复杂
    quadrant-4 低性能高复杂

    Seastar: [0.8, 0.9]
    Proxygen: [0.7, 0.8]
    Wangle: [0.6, 0.7]
    libco: [0.4, 0.68]
    libev: [0.3, 0.7]
    libuv: [0.4, 0.6]
    Boost.Asio: [0.6, 0.55]
    libevent: [0.3, 0.5]
    ACE: [0.8, 0.4]
    Mongoose: [0.2, 0.3]
```

---

## 相关资源

### 框架官方文档

- [libevent 官方文档](https://libevent.org/)
- [libev 官方文档](http://software.schmorp.de/pkg/libev.html)
- [libuv 官方文档](https://libuv.org/)
- [Boost.Asio 文档](https://www.boost.org/doc/libs/release/libs/asio/)
- [ACE 官方网站](http://www.dre.vanderbilt.edu/~schmidt/ACE.html)
- [Seastar 官方文档](https://seastar.io/) / [Seastar Tutorial](https://docs.seastar.io/master/tutorial.html)
- [Wangle GitHub](https://github.com/facebook/wangle)
- [Proxygen GitHub](https://github.com/facebook/proxygen)
- [Mongoose 官方文档](https://mongoose.ws/)
- [libco GitHub](https://github.com/Tencent/libco)

### 扩展阅读

- [Seastar 无共享架构介绍](https://zhuanlan.zhihu.com/p/30738569)
- [Memory Barriers: a Hardware View for Software Hackers](https://www.puppetmastertrading.com/images/hwViewForSwHackers.pdf)
- [高性能网络框架对比分析](https://www.cnblogs.com/ahfuzhang/p/15824213.html)
