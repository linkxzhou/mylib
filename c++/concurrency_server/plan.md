# 并发服务器项目重构计划（C++11）

> 目标：在 **C++11 + 无第三方依赖** 约束下，把当前"教学骨架 + 未接线的生产框架"两条并行代码路径，收敛为一条清晰、一致、可维护的主线，强化「23 种并发模型横向对比」这一核心定位。

---

## 1. 现状盘点

### 1.1 代码库实际包含两条互不相关的分支

| 分支 | 入口 | 覆盖文件 | 编译状态 | 规模 |
|---|---|---|---|---|
| **A. 教学骨架（主线）** | `main.cpp` + 23 个 `*_server.h` | `base/server_base.h`、`base/acceptor_server.h`、`base/dispatcher_server.h`、4 个 `*_dispatcher.h`、`base/event_dispatcher.{h,cpp}`、`base/coroutine.{h,cpp}` | ✅ 被 `Makefile` 实际构建 | 每个 server 实现 ≈ 20–130 行，简洁可读 |
| **B. 重框架（未接线）** | `example_unified_server.cpp` | `base/enhanced_event_loop.{h,cpp}`、`base/connection_manager.{h,cpp}`、`base/protocol_handler.{h,cpp}`（含 HTTP/WebSocket 解析）、`base/server_factory.{h,cpp}`（ServerBuilder、集群）、`base/monitoring.{h,cpp}`（多级日志、Prometheus） | ❌ **不在 `Makefile` 中**，无任何 server 引用 | ~80KB 源代码，宣称 C++17 + OpenSSL |

**核心问题**：分支 B 与主线无任何连接、官方构建不产出它、README 与 `README_OPTIMIZED.md` 的技术栈自相矛盾（C++11 ↔ C++17）。

### 1.2 已发现的小 Bug / 代码瑕疵

1. `coroutine_server.h` 第 8 行和第 87 行各 `#include <set>` 一次（末尾那次位于 `#endif` 之前，形式不规范）。
2. `base/event_dispatcher.h` 定义了 `EventHandler` / `SimpleEventLoop` / `ClientEventHandler` 三个接口，整条主线**无处使用**；`EventType` 运算符中 `operator&&` 语义误用（重载逻辑与操作符，阅读混淆）。
3. `base/dispatcher_server.h` 的 ET 路径在一次 `read > 0` 后 `break`，等同 LT 语义 —— 对于 demo 没问题，但注释宣称"必须一次读完"与实现不符。
4. `hybrid_server.h` 的回调里 `dispatcher_->remove_event(fd)` 在 lambda 外部捕获 `this`，在 worker 线程中又 `close(fd)`，对 dispatcher 的移除时机是安全的，但 `pool_.enqueue([fd]{ handle_request_once(fd); })` 与读事件同线程串行，注释里提的"读一次后就解注册"没问题；需要补测试说明。
5. `Makefile` 的 `CXXFLAGS` 含 `-Ibase`，但各 `*_server.h` 用 `#include "base/xxx.h"` 方式，`-Ibase` 属于冗余（保留无害，文档应说明）。
6. `base/server_base.h` 硬编码 `kHttpHelloResponseLen = 104`，易与响应体不一致（`sizeof(kHttpHelloResponse) - 1` 可编译期自动取到）。
7. `base/connection_manager.h` 里 `ConnectionManager::connections_` 是 `unordered_map`，多线程写入**无锁保护**（如果真要用会出问题，但目前未用）。

### 1.3 仓库卫生问题

- `benchmark/benchmark_results/` 下包含 **700MB+** 的 `.log`/`.txt` 运行产物（如 `select_result.txt` 280MB、`actor_server.log` 75MB 等），不应纳入版本库。
- `.gitignore` 缺失（至少未看到），导致 `*.o`、`.srv.pid`、`benchmark_results/` 易被误提交。

### 1.4 文档问题

- `README_OPTIMIZED.md` 描述的是分支 B（WebSocket / OpenSSL / C++17 / ServerBuilder），与主线严重错配、会误导读者。
- `README.md` 对 23 种模型讲解充分，但未覆盖"事件分发器（select/poll/epoll/kqueue）→ DispatcherServer"的分层关系，也没有统一一张模型对照表（主线 / 编译宏 / 适用平台 / 关键行数）。

---

## 2. 重构原则

1. **单一主线**：保留分支 A 的"教学骨架"定位，删除或彻底隔离分支 B。
2. **C++11 最小集**：不使用 C++14/17/20 特性、不引入第三方依赖（OpenSSL、Boost 等）。
3. **一处定义、处处复用**：socket/accept/HTTP 回包/线程池/事件分发器统一在 `base/` 抽出，禁止跨 server 重复实现。
4. **一目了然**：每个 `*_server.h` 控制在 ~100 行内，保持与 README 模型介绍 1:1 对应。
5. **零警告构建**：`-Wall -Wextra -Wpedantic` 下无 warning。
6. **可测可验**：每个模型能 `make test-<model>` 启动并用 `curl` 得到 `Hello, World!`。

---

## 3. 目标目录结构

```
concurrency_server/
├── README.md                      # 唯一的项目说明（统一 C++11 基调）
├── plan.md                        # 本文件
├── Makefile                       # 简洁版：server + bench + test-<model> + clean
├── .gitignore                     # *.o、server、.srv.pid、benchmark/results/ 等
├── .clang-format                  # 统一代码风格
│
├── main.cpp                       # 23 模型统一入口（factory 注册表）
│
├── base/                          # ★ 通用基础设施（精简后）
│   ├── server_base.h              # ServerBase + ThreadPool
│   ├── acceptor_server.h          # AcceptorServer（主线程 accept 循环骨架）
│   ├── dispatcher_server.h        # DispatcherServer（I/O 多路复用骨架）
│   ├── event_dispatcher.h         # EventDispatcher 抽象 + 工厂 + EventType
│   ├── event_dispatcher.cpp       # 工厂实现 + 平台探测
│   ├── select_dispatcher.h
│   ├── poll_dispatcher.h
│   ├── epoll_dispatcher.h         # #ifdef __linux__ 守护
│   ├── kqueue_dispatcher.h        # #if defined(__APPLE__)... 守护
│   ├── coroutine.h
│   └── coroutine.cpp
│
├── servers/                       # ★ 23 种模型实现（从根目录下沉到这里）
│   ├── single_process_server.h
│   ├── multi_process_server.h
│   ├── multi_thread_server.h
│   ├── thread_pool_server.h
│   ├── process_pool1_server.h
│   ├── process_pool2_server.h
│   ├── leader_follower_server.h
│   ├── select_server.h
│   ├── poll_server.h
│   ├── epoll_server.h
│   ├── kqueue_server.h
│   ├── reactor_server.h
│   ├── event_loop_server.h
│   ├── coroutine_server.h
│   ├── fiber_server.h
│   ├── actor_server.h
│   ├── producer_consumer_server.h
│   ├── half_sync_async_server.h
│   ├── proactor_server.h
│   ├── pipeline_server.h
│   ├── work_stealing_server.h
│   └── hybrid_server.h
│
├── benchmark/
│   └── run_benchmark.sh           # 保留；结果目录通过 .gitignore 排除
│
└── docker/                        # Dockerfile + docker-compose.yml 统一到这里
    ├── Dockerfile
    ├── docker-compose.yml
    └── README.md                  # 原 README_Docker.md
```

**移除（移出仓库 / 删除）：**

| 文件 | 处理方式 | 原因 |
|---|---|---|
| `base/enhanced_event_loop.{h,cpp}` | 删除 | 从未被任何 server 引用 |
| `base/connection_manager.{h,cpp}` | 删除 | 同上；且实现有并发安全缺陷 |
| `base/protocol_handler.{h,cpp}` | 删除 | HTTP/WebSocket 解析超出"并发模型对比"范围 |
| `base/server_factory.{h,cpp}` | 删除 | ServerBuilder 属于分支 B |
| `base/monitoring.{h,cpp}` | 删除 | 多级日志 + Prometheus 与主线无关 |
| `example_unified_server.cpp` | 删除 | 只用到上面这些已删的文件 |
| `README_OPTIMIZED.md` | 删除 | 技术栈与主线矛盾 |
| `benchmark/benchmark_results/**` | **从 Git 中移除**并加入 `.gitignore` | 700MB+ 运行产物不应入库 |
| `base/event_dispatcher.h` 中的 `EventHandler` / `ClientEventHandler` / `SimpleEventLoop` | 删除 | 无任何引用 |

---

## 4. 分阶段实施步骤

### ▶ 阶段 0：备份 & 基线

- [ ] 在 `refactor/` 分支上工作，保留 `main` 为基线。
- [ ] 记录重构前 `make && ./server thread_pool 8080 & curl localhost:8080` 的行为作为回归基准。
- [ ] 截图/记录当前二进制大小、编译时间。

### ▶ 阶段 1：清理（删代码 / 清仓库，不改行为）

- [ ] 删除分支 B 的 5 对 `.h/.cpp`：`enhanced_event_loop`、`connection_manager`、`protocol_handler`、`server_factory`、`monitoring`。
- [ ] 删除 `example_unified_server.cpp`、`README_OPTIMIZED.md`。
- [ ] `base/event_dispatcher.h` 中删除 `EventHandler`、`ClientEventHandler`、`SimpleEventLoop`（保留 `EventType`/`EventDispatcher`/`EventDispatcherFactory`）。
- [ ] 删除 `base/event_dispatcher.h` 中的 `operator&&` 重载（语义误用），保留 `has_event()` 作为判定入口。
- [ ] 创建 `.gitignore`：`*.o`、`server`、`.srv.pid`、`benchmark/benchmark_results/`、`.DS_Store`、`build/`。
- [ ] `git rm --cached -r benchmark/benchmark_results/` 移出历史追踪。
- [ ] 验证：`make clean && make` 成功，所有 23 个 `make test-<model>` 仍正常。

### ▶ 阶段 2：目录下沉（只移动，不改实现）

- [ ] 新建 `servers/`，把 23 个 `*_server.h` 从根目录移入。
- [ ] `main.cpp` 的 `#include` 从 `"xxx_server.h"` 改为 `"servers/xxx_server.h"`。
- [ ] `Makefile` 增加 `-Iservers` 到 `CXXFLAGS`（或让 include 路径保持 `servers/xxx.h`）。
- [ ] 新建 `docker/`，移入 `Dockerfile`、`docker-compose.yml`、`README_Docker.md`（改名 `docker/README.md`）；更新里面的相对路径。
- [ ] 验证全部 23 模型 `make test-<model>` 通过。

### ▶ 阶段 3：base/ 层精细打磨

- [ ] `server_base.h`：
  - [ ] 用 `sizeof(kHttpHelloResponse) - 1` 替换硬编码常量 `104`（`constexpr size_t kHttpHelloResponseLen = sizeof(kHttpHelloResponse) - 1;`）。
  - [ ] 把 `ThreadPool` 拆到独立头文件 `base/thread_pool.h`（单一职责）。
  - [ ] `handle_request_once` 保留；给 `send/write` 加 `MSG_NOSIGNAL`（Linux）避免 SIGPIPE，macOS 走 `SO_NOSIGPIPE`。
- [ ] `event_dispatcher.h/.cpp`：
  - [ ] `EventType` 仅用 `|` 和 `has_event()`，移除其他歧义运算符。
  - [ ] `EventDispatcherFactory::get_best_available()` 返回平台最佳：Linux → EPOLL，BSD/macOS → KQUEUE，其他 → POLL。
  - [ ] `AUTO` 类型走 `get_best_available()`。
- [ ] `dispatcher_server.h`：
  - [ ] 把"ET 路径要循环读到 EAGAIN"的注释与实现对齐（当前注释与行为不一致，改注释或改实现 —— 推荐改实现以示范 ET 正确用法）。
  - [ ] 把 `name_` 字段改为 `virtual const char* name() const` 与 `AcceptorServer` 保持一致。
- [ ] `coroutine_server.h`：
  - [ ] 删除末尾重复的 `#include <set>`。
  - [ ] 统一 `active_` 容器类型（`std::set<int>` → `std::vector<int>` 以降低单次调度开销，便于学习者理解）。
- [ ] `coroutine.h/.cpp`：
  - [ ] 去掉重复包含 `ucontext.h` 的 `#if __APPLE__` 双块（当前出现两次）。
  - [ ] 移除 `_XOPEN_SOURCE` 宏在头文件里的定义（污染翻译单元），转到 `coroutine.cpp` 顶部。
- [ ] `hybrid_server.h`：注释写明「主线程仅做 Reactor I/O，业务走 worker」以免误解。

### ▶ 阶段 4：统一命名与风格

- [ ] 新增 `.clang-format`（基于 Google，4 空格、100 列、指针右靠左）。
- [ ] 成员变量统一 `snake_case_` 加尾下划线（当前基本符合）。
- [ ] 全部类用 `final` 标注不再继承的类（如 23 个 `XxxServer`）。
- [ ] 所有 `#pragma once` ↔ `#ifndef include guard`：保留 `#ifndef` 一致风格，补齐缺失项。
- [ ] `-Wall -Wextra -Wpedantic` 下零 warning。

### ▶ 阶段 5：统一入口 & Factory

- [ ] 在 `base/server_factory.h` **新建一个轻量版** factory（与已删除的那个无关）：
  ```cpp
  // base/server_registry.h
  class ServerRegistry {
  public:
      using Factory = std::function<std::unique_ptr<ServerBase>(int port)>;
      static ServerRegistry& instance();
      void register_model(const std::string& name, Factory f);
      std::unique_ptr<ServerBase> create(const std::string& name, int port) const;
      std::vector<std::string> list() const;
  private:
      std::map<std::string, Factory> map_;
  };
  ```
- [ ] 每个 `*_server.h` 末尾自注册（局部静态 + 宏）：
  ```cpp
  REGISTER_SERVER("thread_pool", ThreadPoolServer);
  ```
- [ ] `main.cpp` 不再维护 23 行 `make<T>()` 列表；改为 `ServerRegistry::instance().list()`。

### ▶ 阶段 6：构建系统升级

- [ ] `Makefile` 改造：
  - [ ] 自动发现 `base/*.cpp` 作为公共目标文件。
  - [ ] `test-all`：循环启动每个模型 5 秒 + 打一条 `curl`，退出码非 0 即失败（回归测试）。
  - [ ] `CXXSTD ?= -std=c++11`（保持）；`CXXFLAGS += -Wpedantic`。
  - [ ] 支持 `DEBUG=1 make`（`-g -O0 -fsanitize=address,undefined`）。
- [ ] 同步提供 **CMakeLists.txt**（可选，便于 CLion/VSCode/IDE）：
  ```cmake
  cmake_minimum_required(VERSION 3.10)
  project(concurrency_server CXX)
  set(CMAKE_CXX_STANDARD 11)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  add_compile_options(-Wall -Wextra -Wpedantic -pthread)
  ...
  ```
- [ ] `Dockerfile`：多阶段构建（builder 用 `gcc:11-alpine`，运行层 `alpine`），镜像 < 30 MB。

### ▶ 阶段 7：测试与基准

- [ ] 新增 `tests/smoke_test.sh`：起服务 → `curl -s -o /dev/null -w "%{http_code}\n"` → 预期 `200`，23 个模型全过。
- [ ] 新增 `tests/concurrency_test.cpp`（gtest-less，纯 C++11）：
  - [ ] `ThreadPool`：并发入队/退出不 hang。
  - [ ] `coroutine::Scheduler`：1000 协程 yield 轮转正确。
  - [ ] `BlockingQueue`（从 `producer_consumer_server.h` 提取到 `base/blocking_queue.h`）：多生产者多消费者。
- [ ] `benchmark/run_benchmark.sh`：
  - [ ] 输出改为 CSV + Markdown 表格（便于 README 引用）。
  - [ ] 结果目录 `benchmark/results/`（被 `.gitignore` 排除）。
  - [ ] 可配置 `wrk` / `ab` / `hey`，默认 `ab -n 100000 -c 1000`。

### ▶ 阶段 8：文档

- [ ] **重写 `README.md`** 顶部：
  - [ ] 明确技术栈：C++11 / POSIX / 零第三方依赖。
  - [ ] 增加一张「23 模型对照表」：模型 ↔ 基类 ↔ 所在文件 ↔ 平台 ↔ 典型实现行数 ↔ 适用场景一句话。
  - [ ] 增加「架构总览」一节：`ServerBase ← {AcceptorServer, DispatcherServer}` 两条继承线的示意图（mermaid）。
- [ ] 删除 `README_OPTIMIZED.md`。
- [ ] 每个 `*_server.h` 顶部保留 3–5 行中文注释说明模型要点（当前已做得不错，校对一次）。
- [ ] 新增 `CONTRIBUTING.md`：新增一个模型的步骤（创建 `servers/xxx.h` → 继承 `AcceptorServer`/`DispatcherServer` → `REGISTER_SERVER` 宏自注册 → 更新 README 对照表）。

### ▶ 阶段 9：收尾

- [ ] 完整跑一次 `make clean && make && bash tests/smoke_test.sh`。
- [ ] `bash benchmark/run_benchmark.sh` 生成新基准表，对比阶段 0 基线确认无回归。
- [ ] 合并 `refactor/` → `main`，打标签 `v2.0.0`。

---

## 5. 重构前后对比（预期）

| 维度 | 重构前 | 重构后 |
|---|---|---|
| 源文件数 | 49（含 5 对未接线 .h/.cpp + 1 个孤立示例） | ~36（全部有路径可达） |
| 根目录 .h 文件 | 23 个 + 其他 | `servers/` 下 23 个，根干净 |
| 仓库体积 | 700MB+（含结果日志） | < 2MB |
| 技术栈声明 | C++11 和 C++17 两套并存 | 仅 C++11 |
| 编译警告 | 未统计 | `-Wall -Wextra -Wpedantic` 零 warning |
| 文档 | `README.md` + `README_OPTIMIZED.md` 矛盾 | 单一 `README.md` |
| 构建 | 仅 `Makefile` | `Makefile` + `CMakeLists.txt` + Docker |
| 冒烟测试 | 手工 | 一键 `bash tests/smoke_test.sh` |
| 新增模型成本 | 改 4 处（新建 + main.cpp + Makefile + README） | 改 2 处（新建 + README），自注册 |

---

## 6. 风险与回退

- **风险 1**：删除分支 B 的文件会丢失"HTTP/WebSocket 解析器"代码。
  - **缓解**：删除前在 `refactor/legacy-framework` 分支保留一份完整备份，README 中注明"如需生产级 HTTP 框架，请参考 branch `legacy-framework` 或使用专门的开源库"。
- **风险 2**：目录下沉会破坏已在使用本项目的人的 include 路径。
  - **缓解**：打 `v2.0.0` 大版本号；在旧路径留一个 stub 头文件（如 `thread_pool_server.h` → `#include "servers/thread_pool_server.h"`）保留一个过渡版本，下版本彻底移除。
- **风险 3**：coroutine `save_stack/restore_stack` 在不同栈地址下的可移植性。
  - **缓解**：重构中不修改其核心算法，仅做头文件整理；本次不承诺在 musl / Android NDK 上可用。
- **回退策略**：每阶段单独 PR；任意阶段失败可只回退该阶段，不影响已合入的清理成果。

---

## 7. 完成标准（Definition of Done）

1. ✅ `git ls-files | wc -l` 较重构前显著下降，且仓库克隆 < 5MB。
2. ✅ `make clean && make` 成功；输出仅一个可执行 `./server`，大小 < 1MB。
3. ✅ `bash tests/smoke_test.sh` 全 23 模型返回 HTTP 200。
4. ✅ `-Wall -Wextra -Wpedantic` 零 warning。
5. ✅ `README.md` 中只有 C++11，且所有示例命令可直接运行。
6. ✅ `git grep -n 'OpenSSL\|C++17\|websocket\|ServerBuilder'` 返回空（确认分支 B 痕迹已清理）。
7. ✅ Docker 镜像 `docker build` 成功且可 `docker run -p 8080:8080 concurrency_server thread_pool` 访问 `Hello, World!`。

---

## 8. 时间估算（仅供参考）

| 阶段 | 工作量（人·天） |
|---|---|
| 0. 基线 | 0.25 |
| 1. 清理 | 0.5 |
| 2. 目录下沉 | 0.5 |
| 3. base/ 打磨 | 1.0 |
| 4. 风格统一 | 0.5 |
| 5. Registry Factory | 0.5 |
| 6. 构建系统 | 1.0 |
| 7. 测试与基准 | 1.0 |
| 8. 文档 | 1.0 |
| 9. 收尾 | 0.25 |
| **合计** | **~6 人·天** |

---

## 附录 A：不在本次重构范围内的事项

- 引入 `io_uring`（Linux 5.1+）作为新的 dispatcher —— 超出 POSIX/C++11 兼容性。
- 支持 HTTP/2、TLS、WebSocket —— 与项目「教学对比并发模型」定位不符，建议另开仓库。
- 引入协程的 C++20 `co_await` 语义 —— 超出 C++11 限制。
- 动态加载 server 实现（插件化）—— 过度设计，23 个模型静态注册足矣。
