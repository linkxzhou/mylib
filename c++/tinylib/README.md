# tinylib

C++ 工具库（C++11），提供线程/同步、网络、容器、日志、配置解析等常用基础模块。

- **零外部依赖**，仅依赖 C++11 标准库 + POSIX
- **namespace 统一**为 `tinylib`，文件名前缀 `tinylib_`
- 测试基线：**309 tests / 679 assertions，全部通过** ✅

---

## 快速开始

```bash
cd c++/tinylib
make              # 构建静态库 libtinylib.a
make test         # 构建并运行单元测试（doctest）
make smoke        # 运行遗留 smoke 测试
make asan         # AddressSanitizer 构建
make tsan         # ThreadSanitizer 构建 + 运行
make format       # clang-format 所有源文件
make clean        # 清理构建产物
```

> **编译要求**：g++ / clang++ 支持 C++11（`-std=c++11`），无其他依赖。

### 在自己的项目中使用

```bash
# 编译你的程序，链接 libtinylib.a
g++ -std=c++11 -pthread -I/path/to/tinylib \
    your_main.cpp /path/to/tinylib/libtinylib.a -o your_app
```

---

## 代码结构

```
tinylib/
├── tinylib_*.h / tinylib_*.cpp   # 核心模块（见下方模块列表）
├── atomic.h / atomic_asm.h       # 原子操作（遗留，待 M2.5 迁移）
├── libtinylib.a                  # 预编译静态库
├── makefile                      # 构建系统
├── .clang-format                 # 格式化配置
├── .clang-tidy                   # 静态检查配置
├── tests/
│   ├── unit/                     # doctest 单元测试（36 个 test_*.cpp）
│   ├── smoke/                    # 遗留 smoke 测试（编译+功能两个二进制）
│   └── third_party/              # doctest.h 单头文件
├── app/                          # 应用场景示例（12 个，见下方）
├── plan.md                       # 当前重构计划
├── REFACTORING_PLAN.md           # C++11 现代化长期计划
└── progress.md                   # 里程碑进度追踪
```

---

## 模块概览

### 有实现文件的模块（编译进 libtinylib.a）

| 模块 | 头文件 | 说明 |
|---|---|---|
| 通用工具 | `tinylib_common.h` | 字符串、时间、编解码等工具函数 |
| 配置解析 | `tinylib_config.h` | INI 风格配置文件解析，支持 domain/key 层次 |
| 日志系统 | `tinylib_logger.h` | 多策略滚动日志，支持按大小/日期滚动，异步写入 |
| 线程池 | `tinylib_thread_pool.h` | 基于 Functor 的线程池 |
| 时间提供 | `tinylib_timeprovider.h` | 高精度时间（TSC 加速），单例 |
| 文件互斥 | `tinylib_file_mutex.h` | 文件锁（进程间互斥） |
| 共享内存 | `tinylib_shm.h` | System V 共享内存封装（推荐默认构造 + `init()`） |
| 内存队列 | `tinylib_mem_queue.h` | 共享内存上的持久环形队列 |
| 内存块 | `tinylib_mem_chunk.h` | 固定大小内存块管理 |
| malloc 块 | `tinylib_malloc_chunk.h` | 大页分配器 |
| 哈希表 | `tinylib_hashmap.h` | 高性能哈希表 |
| 紧凑哈希表 | `tinylib_hashmap_compact.h` | 内存紧凑型哈希表 |
| 多值哈希表 | `tinylib_multi_hashmap.h` | 支持多值的哈希表 |
| 红黑树 | `tinylib_rbtree.h` | 红黑树容器 |
| MD5 | `tinylib_md5.h` | MD5 摘要 |
| DES 加密 | `tinylib_des.h` | DES / 3DES 对称加密 |
| FIFO | `tinylib_fifo.h` | 命名管道封装 |
| 参数解析 | `tinylib_parsepara.h` | CGI/URL 参数解析 |
| 动态对象 | `tinylib_dyn_object.h` | 可反射对象基类 |
| HTTP | `tinylib_http.h` | HTTP 请求/响应解析与构造 |
| CGI | `tinylib_cgi.h` | CGI 应用框架 |

### Linux 专有模块（仅 Linux 编译）

| 模块 | 头文件 | 说明 |
|---|---|---|
| epoll 封装 | `tinylib_epoller.h` | Linux epoll 封装 |
| epoll 服务器 | `tinylib_epoll_server.h` | 高性能 epoll TCP 服务器框架 |
| 异步 HTTP | `tinylib_http_async.h` | 基于 epoll 的异步 HTTP 客户端 |
| Socket | `tinylib_socket.h` | TCP/UDP socket（含 `gethostbyname_r`） |
| 客户端 Socket | `tinylib_clientsocket.h` | 同步 HTTP 客户端 socket |

### Header-only 模块（仅头文件，始终可用）

| 模块 | 头文件 | 说明 |
|---|---|---|
| 线程基类 | `tinylib_thread.h` | Thread + ThreadControl |
| 互斥锁 | `tinylib_thread_mutex.h` | ThreadMutex / ThreadRecMutex |
| 条件变量 | `tinylib_thread_cond.h` | ThreadCond |
| 线程监视器 | `tinylib_monitor.h` | 线程锁 + 条件变量封装 |
| 读写锁 | `tinylib_thread_rwlock.h` | 读写锁 |
| 信号量互斥 | `tinylib_sem_mutex.h` | 信号量互斥 |
| 锁 RAII | `tinylib_lock.h` | LockT / TryLockT |
| 线程安全队列 | `tinylib_thread_queue.h` | ThreadQueue\<T\> |
| 顺序队列 | `tinylib_squeue.h` | SQueue（线程安全） |
| 超时队列 | `tinylib_timeout_queue.h` | TimeoutQueue（任务调度） |
| 智能指针 | `tinylib_autoptr.h` | AutoPtr（引用计数） |
| 单例 | `tinylib_singleton.h` | Singleton\<T\> |
| 异常 | `tinylib_exception.h` | Exception 基类（`GetErrorCode()`） |
| 函数对象 | `tinylib_functor.h` | Functor / FunctorWrapper |
| Base64 | `tinylib_base64.h` | Base64 编解码 |
| JSON | `tinylib_json.h` | 轻量 JSON 解析 |
| 位图 | `tinylib_bitmap.h` | Bitmap |
| 一致性哈希 | `tinylib_consistent_hash.h` | 一致性哈希环 |
| 哈希函数 | `tinylib_hash_fun.h` | 常用哈希函数集合 |
| Loki 工具 | `tinylib_loki.h` | TypeList 等元编程工具 |
| 内存向量 | `tinylib_mem_vector.h` | 共享内存上的 vector |
| mmap | `tinylib_mmap.h` | mmap 文件映射封装 |
| TLV 打包 | `tinylib_pack.h` | TLV 序列化/反序列化 |
| 命令行参数 | `tinylib_option.h` | 命令行解析 |
| 原子操作 | `atomic.h` | Atomic 封装（遗留，待 M2.5 迁移） |

---

## 应用示例（app/）

`app/` 目录包含 12 个基于 tinylib 的**完整可编译应用场景**，每个场景对应一个独立的 `main.cpp`，附带 `README.md` 说明使用的 tinylib 组件与扩展思路。

| 目录 | 场景 | 核心模块 |
|---|---|---|
| `01_tcp_server/` | 多线程 TCP 服务器 | Socket + Thread |
| `02_http_api_server/` | HTTP API 服务器 | Socket + HttpRequest/HttpResponse |
| `03_config_center/` | 配置中心客户端（支持热更新） | tinylib_config |
| `04_task_scheduler/` | 异步任务调度系统 | TimeoutQueue + std::thread |
| `05_ipc_message_bus/` | 进程间消息总线 | Shm + MemQueue |
| `06_memory_cache/` | 进程内高性能内存缓存 | HashMapCompact |
| `07_log_collector/` | 多路日志收集器 | Logger + LoggerThreadGroup |
| `08_load_balancer/` | 一致性哈希负载均衡 | ConsistentHash + TcpClient |
| `09_rpc_framework/` | 轻量 RPC 框架（TLV 协议） | tinylib_pack |
| `10_file_sync/` | 文件同步 Agent | tinylib_mmap |
| `11_cgi_webapp/` | CGI Web 应用 | tinylib_cgi |
| `12_metrics_agent/` | 指标采集 Agent（HTTP 上报） | HttpRequest + TimeProvider |

**编译任意示例**：

```bash
# 在 tinylib/ 目录下执行
g++ -std=c++11 -pthread -I. app/01_tcp_server/main.cpp libtinylib.a -o build_01
g++ -std=c++11 -pthread -I. app/06_memory_cache/main.cpp libtinylib.a -o build_06
# ...以此类推
```

> 示例仅演示如何组合 tinylib 模块构建上层应用，不包含完整生产业务逻辑。

---

## 测试

```
tests/
├── unit/           # 单元测试（doctest），36 个 test_*.cpp
│                   # 覆盖：autoptr, base64, bitmap, common, config,
│                   #       consistent_hash, des, exception, file, functor,
│                   #       hash_fun, hashmap, json, lock, logger, md5,
│                   #       mem_vector, mmap, monitor, option, pack,
│                   #       sem_mutex, singleton, squeue, thread, thread_cond,
│                   #       thread_mutex, thread_pool, thread_queue,
│                   #       thread_rwlock, timeout_queue, timeprovider
└── smoke/          # 遗留 smoke 测试（编译检查 + 功能冒烟）
```

```bash
make test    # 运行单元测试（309 tests / 679 assertions）
make smoke   # 运行 smoke 测试
```

---

## 命名约定

| 元素 | 约定 |
|---|---|
| 文件名 | `tinylib_<module>.h` / `tinylib_<module>.cpp` |
| namespace | `tinylib` |
| 类名 | PascalCase（如 `ThreadPool`、`HashMapCompact`） |
| 方法名 | PascalCase（如 `GetErrorCode()`、`RollBySize`） |

---

## 已知注意事项

- **`Shm` 三参构造函数**有未初始化成员 bug，推荐改用默认构造 + `init(key, size, create)` 两步方式
- **`HttpRequest::CheckRequest`** 对不完整请求会抛异常，不可用于判断请求完整性；应以 `\r\n\r\n` + `Content-Length` 自行判断
- **`ThreadPool::Exec`** 要求 `FunctorWrapper<ParentFunctor>`，不能直接传函数指针；如需传任意 callable，用 `std::thread` 替代
- **`Exception::GetErrorCode()`** 为大写，不是 `getErrCode()`
- `atomic.h` / `atomic_asm.h` 暂未迁移至 `tinylib_` 前缀（计划在 M2.5 处理）

---

## 平台支持

| 平台 | 支持情况 |
|---|---|
| macOS | 全量头文件可用；epoll 系列模块（`tinylib_epoller`、`tinylib_epoll_server`、`tinylib_http_async`、`tinylib_socket`、`tinylib_clientsocket`）在 macOS 下排除编译 |
| Linux | 全量可编译 |

---

## 重构计划

| 里程碑 | 状态 | 说明 |
|---|---|---|
| M2.2 — Q_ 命名清除 | ✅ 完成 | 所有 `Q_XXX` 已迁移至 `tinylib::` |
| M2.3 — 单元测试骨架 | 🚧 进行中 | ~67% |
| M2.4 — 跨平台 Epoll | ✅ 完成 | kqueue 适配 |
| M2.5 — C++11 现代化 | 🚧 进行中 | ~80% |
| M2.6 — 文件名重命名 | ✅ 完成 | `tinylib_` 前缀，namespace 统一 |
| M2.7 — 应用场景示例 | ✅ 完成 | 12 个 app/ 场景全部可编译 |
| M3.1 — API 文档 | ✅ 完成 | Doxygen |
| M3.2 — Benchmark | ✅ 完成 | |
| M3.3 — CI + Sanitizer | ✅ 完成 | ASan / TSan |

详见 [`plan.md`](plan.md)、[`REFACTORING_PLAN.md`](REFACTORING_PLAN.md)、[`progress.md`](progress.md)。
