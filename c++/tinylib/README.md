# tinylib

C++ 工具库，提供线程/同步、网络、容器、日志、配置解析等常用基础模块。

---

## 快速开始

```bash
cd c++/tinylib
make          # 构建静态库 libtinylib.a
make test     # 构建并运行功能测试
make clean    # 清理产物
```

> 要求：g++ / clang++ 支持 C++11（`-std=c++11`）

---

## 模块概览

### 已稳定可编译（macOS & Linux）

| 模块 | 主文件 | 说明 |
|---|---|---|
| 通用工具 | `tc_common.h/.cpp` | 字符串、时间、编解码等工具函数 |
| 配置解析 | `tc_config.h/.cpp` | INI 风格配置文件解析 |
| 日志系统 | `tc_logger.h/.cpp` | 多策略滚动日志，支持异步写入 |
| 线程池 | `tc_thread_pool.h/.cpp` | 基于 ThreadLock + Functor 的线程池 |
| 时间提供 | `tc_timeprovider.h/.cpp` | 高精度时间（TSC 加速），单例 |
| 文件互斥 | `tc_file_mutex.h/.cpp` | 文件锁（进程间） |
| 共享内存 | `tc_shm.h/.cpp` | System V 共享内存封装 |
| 内存队列 | `tc_mem_queue.h/.cpp` | 共享内存上的持久队列 |
| 内存块 | `tc_mem_chunk.h/.cpp` | 固定大小内存块管理 |
| malloc 块 | `tc_malloc_chunk.h/.cpp` | 大页分配器 |
| MD5 | `tc_md5.h/.cpp` | MD5 摘要 |
| DES 加密 | `tc_des.h/.cpp` | DES / 3DES |
| FIFO | `tc_fifo.h/.cpp` | 命名管道封装 |
| 参数解析 | `tc_parsepara.h/.cpp` | CGI 参数解析 |
| 动态对象 | `tc_dyn_object.h/.cpp` | 可反射对象基类 |

### Header-only 模块（仅头文件，始终可用）

| 模块 | 文件 | 说明 |
|---|---|---|
| 线程/监视器 | `tc_monitor.h` | 线程锁 + 条件变量封装 |
| 互斥锁 | `tc_thread_mutex.h` | ThreadMutex / ThreadRecMutex |
| 条件变量 | `tc_thread_cond.h` | ThreadCond |
| 线程基类 | `tc_thread.h` | Thread + ThreadControl |
| 线程安全队列 | `tc_thread_queue.h` | ThreadQueue<T> |
| 超时队列 | `tc_timeout_queue.h` | TimeoutQueue |
| 读写锁 | `tc_thread_rwlock.h` | 读写锁 |
| 信号量 | `tc_sem_mutex.h` | 信号量互斥 |
| 锁封装 | `tc_lock.h` | LockT / TryLockT / RAII 锁 |
| 智能指针 | `tc_autoptr.h` | AutoPtr（引用计数） |
| 单例 | `tc_singleton.h` | Singleton<T> |
| 异常 | `tc_exception.h` | Exception 基类 |
| 函数对象 | `tc_functor.h` | Q_Functor / Q_FunctorWrapper |
| Base64 | `tc_base64.h` | Base64 编解码 |
| JSON | `tc_json.h` | 轻量 JSON 解析 |
| 位图 | `tc_bitmap.h` | Bitmap |
| 一致性哈希 | `tc_consistent_hash.h` | 一致性哈希环 |
| 哈希函数 | `tc_hash_fun.h` | 常用哈希函数 |
| Loki 工具 | `tc_loki.h` | TypeList 等元编程工具 |
| 内存向量 | `tc_mem_vector.h` | 共享内存上的 vector |
| mmap | `tc_mmap.h` | mmap 封装 |
| 命令行参数 | `tc_option.h` | 命令行解析 |
| 原子操作 | `atomic.h` | Atomic 封装（基于 std::atomic） |

### Linux 专有模块（仅 Linux 编译）

| 模块 | 文件 | 说明 |
|---|---|---|
| epoll 封装 | `tc_epoller.h/.cpp` | Linux epoll 封装 |
| epoll 服务器 | `tc_epoll_server.h/.cpp` | 高性能 epoll TCP 服务器 |
| 异步 HTTP | `tc_http_async.h/.cpp` | 基于 epoll 的异步 HTTP |
| Socket 封装 | `tc_socket.h/.cpp` | TCP/UDP socket（含 `gethostbyname_r`） |
| 客户端 Socket | `tc_clientsocket.h/.cpp` | 同步 HTTP 客户端 socket |

### 待完成迁移（编译暂排除）

以下文件的 `.h` 已重构（PascalCase + std::）但 `.cpp` 仍为旧接口，需进一步对齐：

| 文件 | 主要问题 |
|---|---|
| `tc_file.cpp` | 大量旧方法名、部分方法在 `.h` 中已删除 |
| `tc_http.cpp` | 依赖 `tc_clientsocket.h` 的旧类名 |
| `tc_cgi.cpp` | 依赖 `environ`（平台差异）及旧类名 |
| `tc_hashmap.cpp/.h` | 依赖已删除的 `Q_PackIn/Q_PackOut` |
| `tc_hashmap_compact.cpp/.h` | 同上 |
| `tc_multi_hashmap.cpp/.h` | 同上 |
| `tc_rbtree.cpp` | 依赖 `Q_PackIn/Q_PackOut` |

完整迁移计划见 [`plan.md`](plan.md) 和 [`REFACTORING_PLAN.md`](REFACTORING_PLAN.md)。

---

## 代码结构

```
c++/tinylib/
├── tinylib_*.h       # 所有核心模块（Header-only + 有 .cpp 实现的）
├── tinylib_*.cpp     # 实现模块（日志/网络/配置/加密等）
├── atomic.h          # 原子操作（遗留，待 M2.5 迁移）
├── atomic_asm.h      # 原子操作汇编实现（遗留）
├── makefile          # 构建系统（libtinylib.a + tests + smoke）
├── plan.md           # 当前重构计划（含 §11 应用场景）
├── REFACTORING_PLAN.md  # C++11 现代化长期计划
├── tests/            # 单元测试 / benchmark / integration 测试
└── app/              # 基于 tinylib 的应用示例骨架（对应 plan.md §11）
```

---

## 应用示例（app/）

`app/` 目录下包含若干基于 tinylib 的**应用场景骨架**，与 `plan.md` 中的 §11 应用场景规划一一对应，例如：

- `app/01_tcp_server/`：多线程 TCP 服务器（Thread-per-Connection / Thread-Pool）
- `app/02_http_api_server/`：HTTP API 服务器（Linux epoll）
- `app/03_config_center/`：配置中心客户端（本地+远端，支持热更新）
- `app/04_task_scheduler/`：异步任务调度系统
- ……详见 `plan.md` §11.14

> 目前 `app/` 中的示例仅包含 README + main.cpp 的**规划级 skeleton**，用于演示如何组合 tinylib 模块构建上层应用，**不包含完整业务逻辑**，不建议直接用于生产。

---

## 命名约定

| 前缀 | 含义 |
|---|---|
| `tc_` | 模块统一前缀（Header-only 与有实现的模块均已迁移到 `tc_` 命名） |
| `Q_XXX` | 旧名向后兼容别名（`using Q_Common = Common;` 等） |

---

## 编译要求

- C++11 或以上（`-std=c++11`）
- macOS：排除 `tc_epoller`、`tc_epoll_server`、`tc_http_async`、`tc_socket`、`tc_clientsocket`
- Linux：全量可编译（除待迁移文件）
- 无外部依赖
