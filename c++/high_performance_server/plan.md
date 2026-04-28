# 重构计划：High Performance Server

## 一、现状分析

### 1.1 项目结构

```
high_performance_server/
├── .bazelrc                       # Bazel 配置（硬编码 /opt/homebrew 路径、C++ 标准不一致）
├── .dockerignore                  # Docker 忽略（但忽略了 *.md）
│                                  # ⚠️ 缺少 .gitignore（bazel-* 符号链接无保护）
├── bazel-bin / bazel-out / ...    # Bazel 符号链接（未被 git 忽略，风险）
├── BUILD                          # 根 BUILD，仅 filegroup 聚合（无 test_suite）
├── MODULE.bazel                   # Bzlmod 依赖声明
├── MODULE.bazel.lock              # 21KB 锁文件
├── WORKSPACE                      # 旧式 WORKSPACE（与 Bzlmod 混用，rules_cc 版本冲突）
├── build_all_bazel.sh             # 构建脚本（无 set -euo pipefail）
├── Dockerfile                     # 基于 CentOS 7（已 EOL，且引用不存在的 build_all.sh）
├── docker-compose.yml             # 仅覆盖 4/10 框架，重复构建
├── README.md                      # 文档（740 行，含重复段落，libco 缺失）
├── third_party/                   # 外部依赖 BUILD 文件
│   ├── BUILD                      # 系统库虚拟目标（与子目录 BUILD 重复声明）
│   ├── libco.BUILD                # ✅ 真正编译源码
│   ├── mongoose.BUILD             # ✅ 真正编译源码
│   ├── libevent.BUILD             # ❌ 只写 -levent，未编译源码（伪下载）
│   ├── libev.BUILD                # ❌ 同上
│   ├── libuv.BUILD                # ❌ 同上
│   └── seastar.BUILD              # ❌ 同上
├── libevent/   libev/   libuv/    # C 风格事件驱动框架（+ 3 个二进制残留）
├── boost_asio/                    # C++ 异步 I/O（+ 二进制残留，+ 缓冲区越界 bug）
├── ace/                           # 面向对象框架（+ 二进制残留）
├── seastar/                       # 无共享架构（+ new 后从不 delete）
├── wangle/   proxygen/            # Facebook 系框架（proxygen 有 prependChain bug）
├── mongoose/                      # 嵌入式 Web 服务器
└── libco/                         # 协程库（仅 TCP echo，非 HTTP，+ task_t 泄漏）
```

### 1.2 识别的核心问题

#### 问题 A：大量代码重复

所有 9 个框架实现中，以下逻辑几乎逐字重复：

| 重复代码 | 出现次数 | 位置 |
|----------|---------|------|
| `send_http_response()` | 7 次 | libevent/libev/libuv/boost_asio/ace/seastar/wangle |
| `handle_http_request()` + `sscanf` 解析 | 7 次 | 同上 |
| HTTP 响应头拼接（硬编码 `"HTTP/1.1 200 OK\r\n..."`) | 9 次 | 所有框架 |
| 400 Bad Request 硬编码字符串 | 8 次 | 所有框架 |
| 端口 8080 硬编码 | 10 次 | 所有框架 main() |
| `\r\n\r\n` 完整请求检测 | 7 次 | 所有非 HTTP 原生框架 |

#### 问题 B：HTTP 解析极其脆弱

- **所有非 HTTP 原生框架**（libevent/libev/libuv/boost_asio/ace/libco）使用 `sscanf(request, "%15s %255s %15s", ...)` 解析请求行，无法处理：
  - 超长 URI（>255 字节截断）
  - 带查询参数的路径
  - HTTP header 解析（完全忽略）
  - POST body（完全忽略）
  - 分多次到达的数据包（仅 libev/libuv 有部分处理）
- **libco** 实现甚至不是 HTTP 服务器，只是原始 TCP echo，与项目定位不符

#### 问题 C：构建系统混乱

1. **WORKSPACE 与 Bzlmod 混用**：`WORKSPACE` 文件声明了 `rules_cc` 和 `boost`，`MODULE.bazel` 也声明了 `rules_cc`，版本不同（0.0.9 vs 0.0.17），存在冲突风险
2. **依赖管理不一致**：
   - libevent/libev/libuv/mongoose/libco → 通过 `MODULE.bazel` 的 `http_archive` 下载
   - boost → 通过 `WORKSPACE` 的 `rules_boost` 下载
   - ACE/Seastar/Wangle/Proxygen → 通过 `linkopts` 链接系统库（`-lseastar` 等），但 BUILD 中又硬编码了 `/opt/homebrew/include`（macOS 专属路径）
3. **third_party/BUILD 职责不清**：既定义了系统库虚拟目标（boost_system/ace/seastar/wangle/proxygen），又与各子目录 BUILD 中的 `linkopts` 重复声明链接选项
4. **Dockerfile 引用不存在的脚本**：`RUN chmod +x build_all.sh && ./build_all.sh`，但项目中只有 `build_all_bazel.sh`
5. **二进制文件残留**：`ace/ace_echo_server`、`boost_asio/boost_asio_echo_server`、`libev/libev_echo_server`、`libevent/libevent_echo_server`、`libuv/libuv_echo_server` 是编译产物，不应存在于源码目录

#### 问题 D：代码质量问题

1. **内存泄漏风险**：
   - libevent: `malloc(len+1)` 在 `echo_read_cb` 中，如果 `strstr` 检查失败，数据被丢弃但不影响；但 `bufferevent` 未设置 watermark，大请求可能 OOM
   - libuv: `handle_http_request` 中 `malloc(1024)` 给 `response_body`，`send_http_response` 中又 `malloc(2048)` 给 `response`，但 `response_body` 在 `send_http_response` 返回后立即 `free`，而 `response` 通过异步回调释放——如果 `uv_write` 失败，`response` 泄漏
   - libev: `client_watcher` 通过 `malloc` 分配，如果 `ev_io_stop` 后未正确清理，可能泄漏
2. **缓冲区溢出风险**：
   - 所有框架使用固定大小栈缓冲区（`char buffer[4096]`、`char response[2048]`），大请求/响应会截断
   - `sscanf` 的 `%15s`/`%255s` 限制虽然防止了溢出，但静默截断数据
3. **无优雅关闭**：所有框架的 `main()` 都没有信号处理（除 Proxygen），Ctrl+C 可能导致连接中断
4. **无日志系统**：全部使用 `printf`/`std::cout`，无日志级别、无时间戳、无结构化输出
5. **libco 实现不完整**：仅实现 TCP echo，无 HTTP 解析，与项目"HTTP Echo Server"定位不符

#### 问题 E：文档问题

1. README.md 第 21-22 行重复了 `## 各框架详细架构` 标题
2. README.md 列出 9 种框架，但实际代码有 10 种（含 libco），且 libco 未出现在 README 的框架表格中
3. 性能对比图表数据为虚构（无实际基准测试支撑）
4. Dockerfile 基于 CentOS 7（已于 2024 年 6 月 EOL）

#### 问题 F：遗漏配置与工程化缺失（补充）

1. **`.bazelrc` 配置问题**（之前未覆盖）：
   - 第 10、15、26、27 行硬编码 `/opt/homebrew/include` 与 `/opt/homebrew/lib`（macOS 专属，Linux/Docker 构建会失败）
   - 第 5 行 `build --cxxopt=-std=c++17` 全局覆盖，与各子目录 BUILD 中的 `copts: -std=c++11`（libevent/libev/libuv/boost_asio/mongoose/libco）**互相覆盖不一致**，最终 `std` 值取决于参数顺序，行为不可预测
   - 缺少 `build --cxxopt=-Wextra` 等严格编译选项

2. **`.gitignore` 完全缺失**：
   - 仓库根目录不存在 `.gitignore`，`bazel-bin` / `bazel-out` / `bazel-testlogs` / `bazel-high_performance_server` 4 个符号链接、`MODULE.bazel.lock`、编译产物都没有被忽略规则保护，容易被误提交
   - 虽然 `.dockerignore` 存在，但不等同于 `.gitignore`

3. **`.dockerignore` 规则问题**：
   - 第 24-25 行 `*.md` / `README*` 被忽略，但项目本身是"学习/演示性"项目，文档应该随镜像一起分发
   - `*/*_echo_server` 规则虽然能忽略二进制，但不如先清理源码树来得根本

4. **第三方依赖 BUILD 文件是"假下载"**（严重问题）：
   - `MODULE.bazel` 用 `http_archive` 声称下载 libevent/libev/libuv/seastar 等源码
   - 但对应的 `third_party/libevent.BUILD` / `libev.BUILD` / `libuv.BUILD` 中只写了 `linkopts = ["-levent"]` 等，**并未编译下载的源码**，实际还是链接系统库（`brew install`）
   - 结果：`bazel build` 下载了几百 MB 源码但没用，用户以为依赖自动解决实际还需手动 `brew install`
   - `mongoose.BUILD` 和 `libco.BUILD` 是正确的（真正编译源码），这两者是正例

5. **C++ 标准不统一**：
   - libevent / libev / libuv / boost_asio / mongoose / libco → `-std=c++11`
   - ace / seastar / wangle / proxygen → `-std=c++17`
   - `.bazelrc` 又全局设 `-std=c++17`
   - 公共模块必须兼容最低标准（C++11）

6. **无单元测试、无 CI 配置**：
   - 10 个实现 0 单元测试
   - 根目录无 `.github/workflows/`、无 `.gitlab-ci.yml`、无 CI 脚本
   - 无法保证重构过程中不引入回归

7. **根 `BUILD` 只聚合不测试**：
   - `filegroup(name = "all_servers", ...)` 仅打包二进制，无 `test_suite`
   - 没有 `py_test` / `sh_test` 做端到端冒烟测试

8. **无代码风格配置**：
   - 无 `.clang-format`、`.editorconfig`
   - 缩进混用（4 空格为主，但未强制）

9. **具体框架代码 Bug**（逐一 grep 核查后补充）：

   | 框架 | 文件 | 行号 | 问题 |
   |------|------|------|------|
   | boost_asio | `boost_asio_echo_server.cpp` | 81 | `data_[bytes_transferred] = '\0'`，当 `bytes_transferred == max_length(4096)` 时**数组越界**（`data_` 大小为 4096） |
   | wangle | `wangle_echo_server.cpp` | 24-38 | `HttpDecoder::decode` 每次 `moveToFbString().toStdString()` 然后 `buf.append(IOBuf::copyBuffer(request))` 把数据放回队列，是**严重反模式**，性能低且逻辑诡异 |
   | proxygen | `proxygen_echo_server.cpp` | 28 | `body_->prependChain(std::move(body))` 应为 `appendChain`，**会导致多块 body 顺序颠倒** |
   | libev | `libev_echo_server.cpp` | 32, 61 | `send()` 返回值未检查，可能部分写入后丢失数据 |
   | libev | `libev_echo_server.cpp` | 78-80 | 断开连接时 `ev_io_stop` → `close` → `free`，但未检查 `ev_is_active`，重复关闭风险 |
   | libco | `libco_echo_server.cpp` | 27 | `errno == EAGAIN` 时 `continue`，依赖 `co_enable_hook_sys()` 做协程切换，但**无超时限制**，慢客户端会永久占用协程 |
   | libco | `libco_echo_server.cpp` | 60-64 | `task_t *task = malloc(...)` + `co_create` 后**从未 `free(task)`**，每个连接泄漏 sizeof(task_t) |
   | libuv | `libuv_echo_server.cpp` | 89 | `buf->base[nread] = '\0'` 在 `alloc_buffer` 分配的 buffer 末尾写入，若 `nread == suggested_size` **越界** |
   | libuv | `libuv_echo_server.cpp` | 81-83 | 400 Bad Request 路径 `free(wr)` 但**未 free `wr->buf.base`**（实际不是 malloc 的字面量指针，但类型系统混用，维护风险大） |
   | seastar | `seastar_echo_server.cpp` | 168 | `auto server = new http_server()` **永不 delete**，进程生命周期泄漏 |
   | seastar | `seastar_echo_server.cpp` | 170 | 监听地址硬编码 `"127.0.0.1"`，无法外部访问（与其他框架 `0.0.0.0` 不一致） |
   | ace | `ace_echo_server.cpp` | 107 | `new ACE_SOCK_Stream` 后通过 `Echo_Handler` 管理，但 `accept` 失败的错误路径 `delete stream` 正确，而**成功路径中 `handler` 注册失败分支虽 `delete handler`，但其构造函数已接管 stream 所有权，double free 风险** |
   | 全部 | — | — | 无 `SO_REUSEPORT` 选项，多进程负载均衡无法实现 |
   | 全部 | — | — | 未设置 TCP `SO_KEEPALIVE`、`TCP_NODELAY`，长连接和小包延迟不可控 |

10. **编译选项缺失**：
    - 全部框架只用 `-O2 -Wall`
    - 缺少 `-Wextra -Werror -fstack-protector-strong -D_FORTIFY_SOURCE=2` 等安全/质量选项
    - 无 AddressSanitizer / UBSan / ThreadSanitizer 调试配置

11. **`.bazelrc` 只有 `debug`/`release` 两个 config，但缺少**：
    - `asan`（AddressSanitizer）
    - `tsan`（ThreadSanitizer）
    - `ubsan`（UndefinedBehaviorSanitizer）
    - 这对高性能服务器质量保障至关重要

12. **docker-compose.yml 问题**：
    - 只覆盖 libevent/libuv/libev/boost-asio 4 个服务
    - 缺失 ace/seastar/wangle/proxygen/mongoose/libco 6 个
    - 所有服务都 `build: .`，**没有复用镜像**，会重复构建 6 次

13. **`build_all_bazel.sh` 缺少错误处理细节**：
    - 无 `set -euo pipefail`
    - 未输出各目标的具体失败原因汇总
    - 未提供 `--config=release` / `--config=debug` 选项开关

---

## 二、重构目标

1. **消除重复**：提取公共 HTTP 协议处理层，各框架仅实现框架特定的连接管理
2. **健壮性**：修复内存安全问题，增加错误处理，支持优雅关闭
3. **构建统一**：统一 Bzlmod 依赖管理，清理 WORKSPACE 残留，移除硬编码路径
4. **代码规范**：统一编码风格，添加注释，消除编译产物
5. **文档准确**：修复文档错误，补充 libco 说明，标注性能数据来源

---

## 三、重构方案

### 3.1 目录结构重组

```
high_performance_server/
├── .bazelrc                       # 修复：移除 /opt/homebrew 硬编码，添加 asan/tsan/ubsan config
├── .clang-format                  # 新增：统一代码风格
├── .editorconfig                  # 新增：跨编辑器缩进规则
├── .gitignore                     # 新增：忽略 bazel-*、编译产物、IDE 文件
├── .dockerignore                  # 调整：不再忽略 *.md（文档随镜像分发）
├── .github/
│   └── workflows/
│       ├── build.yml              # 新增：CI 构建（Linux + macOS）
│       └── sanitizer.yml          # 新增：ASan/TSan/UBSan 夜间构建
├── CMakeLists.txt                 # 新增：CMake 构建支持（替代/并行 Bazel）
├── MODULE.bazel                   # 清理：统一 Bzlmod 依赖、迁移 Boost
├── MODULE.bazel.lock              # 重新生成
├── WORKSPACE                      # 删除：完全迁移到 Bzlmod
├── BUILD                          # 根 BUILD，添加 test_suite
├── build.sh                       # 统一构建脚本（含 --config 开关）
├── Dockerfile                     # 更新：基于 Ubuntu 22.04，多阶段构建
├── docker-compose.yml             # 更新：覆盖全部 10 个框架，复用镜像
├── README.md                      # 修复：去重、补全 libco、标注数据来源
├── plan.md                        # 本文件
├── common/                        # 新增：公共模块（header-only，C++11 兼容）
│   ├── http_parser.h              # 轻量 HTTP 请求解析器
│   ├── http_response.h            # HTTP 响应构建器
│   ├── server_config.h            # 服务器配置（端口、线程数等）
│   ├── logging.h                  # 简单日志宏
│   ├── signal_handler.h           # 优雅关闭统一实现
│   ├── socket_utils.h             # SO_REUSEPORT/TCP_NODELAY/KEEPALIVE 工具
│   ├── BUILD                      # 公共模块 Bazel BUILD
│   └── tests/                     # 公共模块单元测试
│       ├── http_parser_test.cpp
│       ├── http_response_test.cpp
│       └── BUILD
├── third_party/                   # 外部依赖 BUILD（真正编译源码，而非 linkopts 空壳）
├── libevent/
│   ├── BUILD
│   └── libevent_echo_server.cpp   # 重构：使用 common 模块
├── libev/
│   ├── BUILD
│   └── libev_echo_server.cpp
├── libuv/
│   ├── BUILD
│   └── libuv_echo_server.cpp
├── boost_asio/
│   ├── BUILD
│   └── boost_asio_echo_server.cpp
├── ace/
│   ├── BUILD
│   └── ace_echo_server.cpp
├── seastar/
│   ├── BUILD
│   └── seastar_echo_server.cpp
├── wangle/
│   ├── BUILD
│   └── wangle_echo_server.cpp
├── proxygen/
│   ├── BUILD
│   └── proxygen_echo_server.cpp
├── mongoose/
│   ├── BUILD
│   └── mongoose_echo_server.cpp
├── libco/
│   ├── BUILD
│   └── libco_echo_server.cpp      # 重写：添加 HTTP 解析
└── benchmark/                     # 新增：基准测试
    ├── benchmark.sh               # wrk/ab 压测脚本
    └── results/                   # 测试结果存放
```

### 3.2 公共模块设计（common/）

#### `common/http_parser.h` — 轻量 HTTP 请求解析

```cpp
// header-only，兼容 C++11
namespace http {

struct Request {
    std::string method;
    std::string path;
    std::string version;
    std::map<std::string, std::string> headers;
    std::string body;
};

// 返回 0=需要更多数据, 1=解析成功, -1=格式错误
int parse_request(const char* data, size_t len, Request& req);

} // namespace http
```

**设计要点**：
- Header-only，无需编译，所有框架直接 include
- 不依赖任何框架，纯标准库
- 正确处理 Content-Length 指定的 body 长度
- 返回状态码区分"数据不完整"和"格式错误"

#### `common/http_response.h` — HTTP 响应构建

```cpp
namespace http {

struct Response {
    int status_code;
    std::string status_text;
    std::map<std::string, std::string> headers;
    std::string body;

    std::string serialize() const;  // 序列化为 HTTP 响应字符串

    static Response ok(const std::string& body);
    static Response bad_request();
    static Response not_found();
    static Response internal_error();
};

} // namespace http
```

#### `common/server_config.h` — 服务器配置

```cpp
namespace server {

struct Config {
    std::string host = "0.0.0.0";
    int port = 8080;
    int backlog = 128;
    bool reuse_addr = true;

    static Config from_args(int argc, char** argv);  // 命令行参数解析
    static Config from_env();                          // 环境变量读取
};

} // namespace server
```

#### `common/logging.h` — 简单日志

```cpp
#define LOG_INFO(fmt, ...)  fprintf(stdout, "[INFO ] " fmt "\n", ##__VA_ARGS__)
#define LOG_ERROR(fmt, ...) fprintf(stderr, "[ERROR] " fmt "\n", ##__VA_ARGS__)
#define LOG_DEBUG(fmt, ...) fprintf(stdout, "[DEBUG] " fmt "\n", ##__VA_ARGS__)
```

### 3.3 各框架重构要点

#### 3.3.1 libevent / libev / libuv / boost_asio / ace（C 风格框架）

**重构前**（以 libevent 为例）：
- `send_http_response()` 硬编码响应头
- `handle_http_request()` 用 `sscanf` 解析
- 端口 8080 硬编码

**重构后**：
- 使用 `http::Response::ok(body).serialize()` 构建响应
- 使用 `http::parse_request()` 解析请求
- 使用 `server::Config` 获取端口
- 添加信号处理（SIGINT/SIGTERM 优雅关闭）

#### 3.3.2 Wangle / Proxygen（Facebook 系框架）

- Wangle 的 `HttpDecoder` 已有较好的 HTTP 解析，重构为使用 `http::Request` 结构体
- Proxygen 使用框架自带的 HTTP 解析，保持不变，仅统一响应格式

#### 3.3.3 Seastar

- 已有较完整的 HTTP 解析逻辑，重构为使用 `common/http_response.h` 构建响应
- 修复 `new http_server()` 内存泄漏（改用 `do_with` 或 `shared_ptr`）

#### 3.3.4 Mongoose

- 已使用框架内置 HTTP 解析，仅需统一响应格式

#### 3.3.5 libco（重点重写）

**当前问题**：仅实现 TCP echo，无 HTTP 解析
**重构方案**：
- 添加 HTTP 请求解析（使用 `common/http_parser.h`）
- 添加 HTTP 响应构建（使用 `common/http_response.h`）
- 使其成为真正的 HTTP Echo Server

### 3.4 构建系统重构

#### 3.4.1 统一 Bzlmod

1. **删除 `WORKSPACE`**：将 Boost 依赖迁移到 `MODULE.bazel`
2. **清理 `third_party/BUILD`**：移除与子目录 BUILD 重复的 `linkopts` 声明
3. **移除硬编码路径**：删除 `includes = ["/opt/homebrew/include"]`，改用 Bazel 的 `include` 机制或系统库发现
4. **统一依赖声明**：所有外部库通过 `MODULE.bazel` 的 `http_archive` 或系统库方式管理

#### 3.4.2 新增 CMake 支持

为不便使用 Bazel 的用户提供 CMake 构建选项：

```cmake
cmake_minimum_required(VERSION 3.16)
project(high_performance_server)

# 选项：选择要构建的框架
option(BUILD_LIBEVENT "Build libevent server" ON)
option(BUILD_LIBEV "Build libev server" ON)
# ...

# 自动检测系统库
find_package(libevent)
find_package(libuv)
# ...
```

#### 3.4.3 Dockerfile 更新

- 基础镜像从 CentOS 7 更新为 Ubuntu 22.04
- 修复 `build_all.sh` → `build_all_bazel.sh` 引用错误
- 添加所有框架的运行配置

### 3.5 代码质量改进

#### 3.5.1 内存安全

| 框架 | 问题 | 修复方案 |
|------|------|---------|
| libevent | `malloc` 无 NULL 检查 | 添加检查，改用 RAII 包装 |
| libuv | `uv_write` 失败时内存泄漏 | 在写回调中无条件释放 |
| libev | `client_watcher` 可能泄漏 | 添加 `ev_io_stop` + `free` 的统一清理路径 |
| seastar | `new http_server()` 泄漏 | 改用 `do_with` 管理生命周期 |

#### 3.5.2 优雅关闭

所有框架添加信号处理：

```cpp
// 通用模式（C 风格框架）
#include <signal.h>

static volatile int g_running = 1;
static void signal_handler(int sig) { g_running = 0; }

int main() {
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);
    // ... 事件循环中检查 g_running ...
}
```

#### 3.5.3 缓冲区安全

- 将固定大小栈缓冲区替换为 `std::string` 或 `std::vector<char>` 动态缓冲
- 添加最大请求大小限制（如 1MB），防止 OOM

### 3.6 文档修复

1. **删除重复标题**：README.md 第 22 行的 `## 各框架详细架构`
2. **补全 libco**：在框架表格中添加 libco 行
3. **标注性能数据**：在性能对比图表前添加说明"以下为参考数据，实际性能取决于硬件和配置，请使用 benchmark/ 脚本自行测试"
4. **更新 Dockerfile 说明**：标注基础镜像版本

---

## 四、实施顺序

### Phase 1：清理与修复（低风险，高收益）

1. 删除源码目录中的编译产物（5 个二进制文件：`ace/ace_echo_server`、`boost_asio/boost_asio_echo_server`、`libev/libev_echo_server`、`libevent/libevent_echo_server`、`libuv/libuv_echo_server`）
2. 新增 `.gitignore`（忽略 `bazel-*`、`*_echo_server` 二进制、`MODULE.bazel.lock`、`.vscode/`、`.idea/` 等）
3. 新增 `.clang-format` 和 `.editorconfig`，统一代码风格（4 空格缩进，列宽 100）
4. 修复 README.md：
   - 删除重复的 `## 各框架详细架构` 标题（第 22 行）
   - 在框架表格中补上 libco 条目
   - 在性能对比图表前加免责声明
5. 修复 `Dockerfile`：
   - `build_all.sh` → `build_all_bazel.sh`
   - CentOS 7 → Ubuntu 22.04（多阶段构建：builder + runtime）
6. 修复 `.dockerignore`：放开 `*.md` / `README*` 的忽略
7. 更新 `docker-compose.yml`：
   - 覆盖全部 10 个框架
   - 使用 `image:` 复用构建产物，避免重复 build
8. 修复明显的代码 Bug（低风险 patch）：
   - `boost_asio` 缓冲区越界：改 `char data_[4096+1]` 或用 `std::array<char, 4097>`
   - `proxygen` 的 `prependChain` → `appendChain`
   - `seastar` 的 `"127.0.0.1"` → `"0.0.0.0"`
   - `libco` 的 `task_t` 泄漏：在 `client_routine` 末尾 `free(task)`

### Phase 2：公共模块（核心重构）

1. 创建 `common/` 目录（header-only，严格 C++11 兼容，避免 C++17 特性）
2. 实现 `http_parser.h`（header-only HTTP 请求解析）
3. 实现 `http_response.h`（header-only HTTP 响应构建）
4. 实现 `server_config.h`（配置管理：命令行 + 环境变量）
5. 实现 `logging.h`（日志宏，带时间戳和级别）
6. 实现 `signal_handler.h`（SIGINT/SIGTERM 统一处理）
7. 实现 `socket_utils.h`（`set_nonblocking` / `set_reuseport` / `set_tcp_nodelay` / `set_keepalive`）
8. 编写公共模块单元测试（`common/tests/`，使用 GoogleTest 或轻量 assert）
9. 在 `common/BUILD` 中定义 `cc_library(name = "common", hdrs = [...])`
10. 根 `BUILD` 添加 `test_suite(name = "all_tests")`

### Phase 3：各框架重构

按复杂度从低到高排序：

1. **mongoose** — 最简单，框架自带 HTTP 解析，仅需统一响应格式
2. **libevent** — 使用公共模块替换硬编码
3. **libev** — 同上
4. **libuv** — 同上，修复内存泄漏
5. **boost_asio** — 同上，改用 `std::string` 缓冲区
6. **ace** — 同上
7. **seastar** — 修复内存泄漏，使用公共响应构建
8. **wangle** — 统一 `HttpRequest` 与 `http::Request`
9. **proxygen** — 统一响应格式
10. **libco** — 重写为 HTTP Echo Server

### Phase 4：构建系统

1. 删除 `WORKSPACE`，将 Boost 依赖迁移到 `MODULE.bazel`（使用 `bazel_dep(name = "boost", ...)`）
2. 修复 `.bazelrc`：
   - 移除硬编码 `/opt/homebrew/include` 和 `/opt/homebrew/lib`
   - 改为通过 `--action_env` 从环境变量读取（macOS 用户在 shell 配置 `export CPLUS_INCLUDE_PATH=/opt/homebrew/include`）
   - 或使用 `pkg_config` repository rule 自动发现
   - 统一 `--cxxopt=-std=c++17`（公共模块兼容 C++11，整体编译用 C++17）
   - 添加 `--cxxopt=-Wextra`、`--cxxopt=-fstack-protector-strong`
   - 新增 `--config=asan` / `--config=tsan` / `--config=ubsan` 配置
3. 清理 `third_party/BUILD`：
   - 删除与各子目录 BUILD 中 `linkopts` 重复的虚拟目标（`boost_system`/`ace`/`seastar`/`wangle`/`proxygen`）
   - 保留并修正真正编译源码的目标（`mongoose`/`libco`）
   - 决策：要么**真正**从源码构建 libevent/libev/libuv（修复 `third_party/*.BUILD`），要么**删除** `MODULE.bazel` 中对应的 `http_archive`（明确走系统库路径）——推荐后者，降低复杂度
4. 统一各子目录 BUILD 文件格式：
   - 全部使用 `-std=c++17`
   - 添加 `visibility = ["//visibility:public"]`
   - 引用公共模块：`deps = ["//common:common"]`
   - 删除硬编码 `includes = ["/opt/homebrew/include"]`
5. 添加 `CMakeLists.txt`（作为 Bazel 的备选方案）
6. 更新 `build_all_bazel.sh`：
   - 添加 `set -euo pipefail`
   - 支持 `--config=release|debug|asan|tsan` 参数
   - 汇总各目标的构建状态
7. 添加 `.github/workflows/build.yml`：
   - Matrix 构建（Ubuntu 22.04 + macOS latest）
   - 10 个目标分别构建 + 冒烟测试
8. 添加 `.github/workflows/sanitizer.yml`：
   - 夜间触发，运行 ASan/TSan/UBSan 构建

### Phase 5：基准测试与文档

1. 创建 `benchmark/` 目录（`benchmark/scripts/`、`benchmark/results/`）
2. 编写 wrk/ab 压测脚本：
   - `benchmark/scripts/run_all.sh`：依次启动 10 个服务器，每个跑 60s 压测
   - 记录 QPS / P50 / P99 / 内存峰值 / CPU 占用
   - 输出 JSON 格式供图表生成使用
3. 编写功能性冒烟测试 `benchmark/scripts/smoke_test.sh`：
   - 对 10 个服务器分别执行 `curl` GET / POST / 大 body / 并发请求
   - 作为 CI 的一部分运行
4. 运行基准测试，获取真实性能数据
5. 更新 README.md：
   - 性能对比图表使用真实数据（标注测试环境：OS、CPU、内存、并发数）
   - 添加"基准测试方法论"章节
   - 每个框架增加"适用场景"与"反模式警告"小节
6. 添加 `docs/` 目录：
   - `docs/architecture.md`：公共模块架构说明
   - `docs/contributing.md`：贡献指南（代码风格、测试要求）
   - `docs/framework_comparison.md`：框架选型决策树

---

## 五、风险与注意事项

1. **向后兼容**：公共模块设计为 header-only，不改变各框架的编译方式，仅替换内部实现
2. **框架特性保留**：每个框架应保留其独特的编程范式（回调/Pipeline/future/协程），公共模块仅处理协议层
3. **渐进式重构**：每个 Phase 独立可交付，不依赖后续 Phase
4. **测试验证**：每个框架重构后需通过 `curl` 测试和压测验证功能正确性
5. **Seastar/ACE/Wangle/Proxygen 依赖复杂**：这些框架的构建依赖较重，重构时优先保证不破坏现有构建流程

---

## 六、预期成果

| 指标 | 重构前 | 重构后 |
|------|--------|--------|
| 重复代码行数 | ~350 行（7×50） | 0（公共模块） |
| HTTP 解析正确性 | 仅解析请求行 | 完整解析 headers + body |
| 内存安全问题 | 10+ 处（见问题 F.9） | 0 |
| 缓冲区越界风险 | 2 处（boost_asio / libuv） | 0 |
| 硬编码端口 | 10 处 | 0（配置化） |
| 硬编码 macOS 路径 | 5 处（`.bazelrc`×4 + BUILD×3） | 0 |
| 构建系统冲突 | WORKSPACE + Bzlmod 混用 + C++ 标准混用 | 纯 Bzlmod，标准统一 |
| 第三方库"假下载" | 4 个（libevent/libev/libuv/seastar） | 0（要么真编译要么去除） |
| 编译产物残留 | 5 个二进制 | 0（+ `.gitignore` 保护） |
| 单元测试覆盖 | 0 | common 模块 100% |
| CI 配置 | 无 | GitHub Actions 多平台 |
| Sanitizer 配置 | 无 | ASan/TSan/UBSan |
| 性能数据来源 | 虚构 | 实测 + 方法论文档 |
| libco 功能 | TCP echo（不是 HTTP） | HTTP Echo Server |
| Docker 基础镜像 | CentOS 7（EOL） | Ubuntu 22.04（多阶段构建） |
| docker-compose 覆盖 | 4/10 框架 | 10/10 框架 |
| 代码风格约束 | 无 | `.clang-format` + `.editorconfig` |

---

## 七、checklist（最终交付物）

### 新增文件
- [x] `.gitignore`
- [x] `.clang-format`
- [x] `.editorconfig`
- [x] `.github/workflows/build.yml`
- [x] `.github/workflows/sanitizer.yml`
- [x] `CMakeLists.txt`
- [x] `common/http_parser.h` + 测试
- [x] `common/http_response.h` + 测试
- [x] `common/server_config.h`
- [x] `common/logging.h`
- [x] `common/signal_handler.h`
- [x] `common/socket_utils.h`
- [x] `common/BUILD` + `common/tests/BUILD`
- [x] `benchmark/scripts/run_all.sh`
- [x] `benchmark/scripts/smoke_test.sh`
- [x] `docs/architecture.md`
- [x] `docs/contributing.md`
- [x] `docs/framework_comparison.md`

### 修改文件
- [x] `.bazelrc`（移除硬编码、加 sanitizer config）
- [x] `.dockerignore`（放开 `*.md`）
- [x] `MODULE.bazel`（加入 Boost、移除假 `http_archive`）
- [x] `BUILD`（加 test_suite）
- [x] `Dockerfile`（Ubuntu 22.04 + 多阶段）
- [x] `docker-compose.yml`（全部 10 个框架）
- [x] `build_all_bazel.sh`（严格模式 + config 开关）
- [x] `README.md`（去重 + libco + 性能数据标注）
- [x] 10 × `<framework>/BUILD`（统一格式 + common 依赖）
- [x] 10 × `<framework>/<framework>_echo_server.cpp`（使用公共模块）
- [x] `third_party/BUILD`（清理虚拟目标）
- [x] `third_party/libevent.BUILD` / `libev.BUILD` / `libuv.BUILD` / `seastar.BUILD`（真编译 or 删除）

### 删除文件
- [x] `WORKSPACE`（迁移至 Bzlmod）
- [x] `ace/ace_echo_server`（二进制残留）
- [x] `boost_asio/boost_asio_echo_server`（二进制残留）
- [x] `libev/libev_echo_server`（二进制残留）
- [x] `libevent/libevent_echo_server`（二进制残留）
- [x] `libuv/libuv_echo_server`（二进制残留）


---

## 八、环境/平台阻塞框架修复方案（执行交接）

**8.0 当前已确认事实**（不要推翻）：

1. 以下 6 个目标已迁移完成且 `bazel build` 通过，不要动它们的语义：
   - `//libevent:libevent_echo_server`
   - `//libev:libev_echo_server`
   - `//libuv:libuv_echo_server`
   - `//boost_asio:boost_asio_echo_server`
   - `//mongoose:mongoose_echo_server`
   - `//ace:ace_echo_server`
2. `common/` 已提供：`http_parser.h`、`http_response.h`、`server_config.h`、`logging.h`、`signal_handler.h`、`socket_utils.h`，统一 API：`http::parse_request()`、`http::Response::ok()/bad_request()`、`server::Config::from_env()`、`LOG_INFO`。
3. Bazel 9 + Bzlmod 环境。`MODULE.bazel` 已存在 `new_local_repository` 模式仓库：`@system_libevent` / `@system_libev` / `@system_libuv` / `@system_boost` / `@system_ace` / `@system_proxygen`，这些本地仓库 `path = “/opt/homebrew”`，内部 `BUILD` 通过 `include/...` 和 `lib/...` 暴露头与库。
4. 所有 `BUILD` / `third_party/*.BUILD` 必须显式 `load(“@rules_cc//cc:defs.bzl”, “cc_binary”)` 或 `”cc_library”` 等。Bazel 9 不再隐式注入。
5. 不允许再使用 `includes = [“/opt/homebrew/include”]` 或 `copts = [“-I/opt/homebrew/include”]` 这类 sandbox 非法绝对路径。必须通过 `new_local_repository` 或真实 `http_archive` 暴露。

**8.1 seastar：构建阻塞修复方案**

- 代码：`seastar/seastar_echo_server.cpp` 已迁移到 `common`，使用 `do_with(http_server(), ...)`，host/port 走 `Config`。
- 构建：报 `seastar/core/app-template.hh file not found`。
- 根因：本机未安装可用 seastar 开发环境；且 `third_party/seastar.BUILD` 是”假建模”——`http_archive` 下载了 seastar 源码，但没真编译 seastar（seastar 本身是重型项目，直接在本仓库里源码构建不现实）。
- 修复：让 `//seastar:seastar_echo_server` 在**可选** `--config=with_seastar` 开关下能构建；默认构建**跳过** seastar，避免阻断其他 9 个框架。

**8.2 wangle：构建阻塞修复方案**

- 代码：`wangle/wangle_echo_server.cpp` 已迁移，`ByteToMessageDecoder<http::Request>` 调用 `http::parse_request`。
- 构建：报 `wangle/bootstrap/ServerBootstrap.h file not found`。
- 根因：同 seastar，本机缺少 wangle 开发环境，且 `third_party/wangle.BUILD` 未正确暴露头文件。
- 修复：让 `//wangle:wangle_echo_server` 真正编译 + 链接 + 运行通过。

**8.3 proxygen：构建阻塞修复方案**

- 代码：`proxygen/proxygen_echo_server.cpp` 已迁移，使用 `common` 模块。
- 构建：报 folly / glog / gflags 编译错误（见 8.3 具体报错）。
- 修复：按 8.3 的修复步骤逐个解决编译错误。
- 验证：`bazel build //proxygen:proxygen_echo_server` 成功；二进制能启动并响应 `curl http://localhost:8080/`。

**8.4 libco：构建阻塞修复方案**

- 代码：`libco/libco_echo_server.cpp` 已从纯 TCP echo 重写为真实 HTTP echo，使用 `common` 模块。
- 构建：卡在上游 libco 源码自身——`co_hook_sys_call.cpp:153: invalid output constraint '=a' in asm`（rdtscp 内联汇编在 ARM64 macOS 上 clang 不支持）。
- 根因：libco 是 Linux x86-64 专用库，不支持 macOS ARM64。
- 修复：让 `//libco:libco_echo_server` 在 macOS ARM64 上要么跳过构建（默认），要么在 Linux x86-64 / macOS x86-64 上正常构建。
- 步骤：
  1. `.bazelrc` 追加 `build:with_seastar --define=enable_seastar=true`。
  2. 文档化：默认不开启 seastar 构建。
  3. 改造 `seastar/BUILD`：引入 `config_setting`。
  4. `cc_binary` 的 `deps` / `srcs` 使用 `select({“:enable_seastar”: [...真实内容...], “//conditions:default”: []})`。
  5. 默认分支下 `srcs = []` 会让目标成为空壳；为避免”空 cc_binary”，同时提供一个 `genrule` 或直接让 `cc_binary` 只在 `enable_seastar` 时声明——做法：用 `filegroup` + `alias`，或者直接让默认 `srcs` 指向一个最小 stub `seastar/seastar_stub.cpp`（仅打印 “seastar disabled, rebuild with --config=with_seastar” 并 `return 0`），避免破坏 `//...:all` 语义。
  6. 新增 `third_party/system_seastar.BUILD`（模板参考 `system_ace.BUILD`）。
  7. `cc_import(name = “seastar_bin”, shared_library = “lib/libseastar.dylib”)`。
  8. `cc_library(name = “seastar”, hdrs = glob([...], allow_empty = True), includes = [“include”], deps = [“:seastar_bin”])`。
  9. `linkopts` 补 `-lboost_program_options -lboost_thread -lboost_filesystem -lfmt -lyaml-cpp`。
  10. 在 `MODULE.bazel` 注册 `@system_seastar`（`new_local_repository`，`path = “/opt/homebrew”`），并**删除**现有 `http_archive(name = “seastar”, ...)`（它是假下载，不再使用）。
  11. `seastar/BUILD` 开启分支指向 `@system_seastar//:seastar`，默认分支指向 stub。
  12. 同时更新 `third_party/BUILD` 中 `cc_library(name = “seastar”, linkopts = [...])`：标注为”保留仅供旧脚本引用，推荐用 `@system_seastar//:seastar`”，或直接删除。
  13. 验证命令：默认（跳过 seastar）`bazel build //seastar:seastar_echo_server` 应成功产出 stub 二进制；开启真实构建：`bazel build --config=with_seastar //seastar:seastar_echo_server`。

**验证命令**
- 默认（跳过 seastar）：`bazel build //seastar:seastar_echo_server` 应成功产出 stub 二进制。
- 开启真实构建：`bazel build --config=with_seastar //seastar:seastar_echo_server`。若本机无 seastar，需先 `brew install seastar` 或等效方式，命令预期成功；若系统不支持 seastar（macOS 通常不支持），命令应给出清晰错误而不是卡住。

**验收标准**
- `bazel build //...` 不再被 seastar 阻断。
- plan.md 需补一行说明：”seastar 在 macOS 默认禁用，通过 `--config=with_seastar` 启用”。

**8.2 wangle：构建阻塞修复方案**

- 代码：`wangle/wangle_echo_server.cpp` 已迁移，`ByteToMessageDecoder<http::Request>` 调用 `http::parse_request`。
- 构建：报 `wangle/bootstrap/ServerBootstrap.h file not found`。
- 根因：同 seastar，本机缺少 wangle 开发环境，`third_party/wangle.BUILD` 未正确暴露头文件。
- 修复：让 `//wangle:wangle_echo_server` 通过 `bazel build` 真实构建。

**8.3 proxygen：构建阻塞修复方案**

- 代码：`proxygen/proxygen_echo_server.cpp` 已迁移，使用 `common` 模块。
- 构建：报 folly / glog / gflags 编译错误。
- 修复：按 8.3 的修复步骤逐个解决编译错误。
- 验证：`bazel build //proxygen:proxygen_echo_server` 成功；二进制能启动并响应 `curl http://localhost:8080/`。

**验收标准**
- `bazel build //...` 不再被 seastar 阻断。
- plan.md 需补一行说明：”seastar 在 macOS 默认禁用，通过 `--config=with_seastar` 启用”。

### 8.0 当前已确认事实（不要推翻）

1. 以下 6 个目标已迁移完成且 `bazel build` 通过，不要动它们的语义：
   - `//libevent:libevent_echo_server`
   - `//libev:libev_echo_server`
   - `//libuv:libuv_echo_server`
   - `//boost_asio:boost_asio_echo_server`
   - `//mongoose:mongoose_echo_server`
   - `//ace:ace_echo_server`
2. `common/` 已提供：`http_parser.h`、`http_response.h`、`server_config.h`、`logging.h`、`signal_handler.h`、`socket_utils.h`，统一 API：`http::parse_request()`、`http::Response::ok()/bad_request()`、`server::Config::from_env()`、`LOG_INFO`。
3. Bazel 9 + Bzlmod 环境。`MODULE.bazel` 已存在 `new_local_repository` 模式仓库：`@system_libevent` / `@system_libev` / `@system_libuv` / `@system_boost` / `@system_ace` / `@system_proxygen`，这些本地仓库 `path = "/opt/homebrew"`，内部 `BUILD` 通过 `include/...` 和 `lib/...` 暴露头与库。
4. 所有 `BUILD` / `third_party/*.BUILD` 必须显式 `load("@rules_cc//cc:defs.bzl", "cc_binary")` 或 `"cc_library"` 等。Bazel 9 不再隐式注入。
5. 不允许再使用 `includes = ["/opt/homebrew/include"]` 或 `copts = ["-I/opt/homebrew/include"]` 这类 sandbox 非法绝对路径。必须通过 `new_local_repository` 或真实 `http_archive` 暴露。

### 8.1 seastar：构建阻塞修复方案

**阻塞现状**
- 代码：`seastar/seastar_echo_server.cpp` 已迁移到 `common`，使用 `do_with(http_server(), ...)`，host/port 走 `Config`。
- 构建：报 `seastar/core/app-template.hh file not found`。
- 根因：本机未安装可用 seastar 开发环境；且 `third_party/seastar.BUILD` 是"假建模"——`http_archive` 下载了 seastar 源码，但没真编译 seastar（seastar 本身是重型项目，直接在本仓库里源码构建不现实）。
- `MODULE.bazel` 中 `http_archive(name = "seastar", ...)` 已登记但未真正使用。

**修复目标**
让 `//seastar:seastar_echo_server` 在**可选** `--config=with_seastar` 开关下能构建；默认构建**跳过** seastar，避免阻断其他 9 个框架。

**修复步骤（按序执行）**
1. 在 `.bazelrc` 新增：
   - `build:with_seastar --define=enable_seastar=true`
   - 文档化：默认不开启 seastar 构建。
2. 改造 `seastar/BUILD`：
   - 引入 `config_setting(name = "enable_seastar", values = {"define": "enable_seastar=true"})`
   - `cc_binary` 的 `deps` / `srcs` 使用 `select({":enable_seastar": [...真实内容...], "//conditions:default": []})`
   - 默认分支下 `srcs = []` 会让目标成为空壳；为避免"空 cc_binary"，同时提供一个 `genrule` 或直接让 `cc_binary` 只在 `enable_seastar` 时声明——做法：用 `filegroup` + `alias`，或者直接让默认 `srcs` 指向一个最小 stub `seastar/seastar_stub.cpp`（仅打印 "seastar disabled, rebuild with --config=with_seastar" 并 `return 0`），避免破坏 `//...:all` 语义。
3. 新增 `third_party/system_seastar.BUILD`（模板参考 `system_ace.BUILD`）：
   - `cc_import(name = "seastar_bin", shared_library = "lib/libseastar.dylib")`
   - `cc_library(name = "seastar", hdrs = glob(["include/seastar/**/*.h", "include/seastar/**/*.hh", "include/seastar/**/*.inl", "include/seastar/**/*.ipp"], allow_empty = True), includes = ["include"], deps = [":seastar_bin"])`
   - `linkopts` 补 `-lboost_program_options -lboost_thread -lboost_filesystem -lfmt -lyaml-cpp`
4. 在 `MODULE.bazel` 注册 `@system_seastar`（`new_local_repository`，`path = "/opt/homebrew"`），并**删除**现有 `http_archive(name = "seastar", ...)`（它是假下载，不再使用）。
5. `seastar/BUILD` 开启分支指向 `@system_seastar//:seastar`，默认分支指向 stub。
6. 同时更新 `third_party/BUILD` 中 `cc_library(name = "seastar", linkopts = [...])`：标注为"保留仅供旧脚本引用，推荐用 `@system_seastar//:seastar`"，或直接删除。

**验证命令**
- 默认（跳过 seastar）：`bazel build //seastar:seastar_echo_server` 应成功产出 stub 二进制。
- 开启真实构建：`bazel build --config=with_seastar //seastar:seastar_echo_server`。若本机无 seastar，需先 `brew install seastar` 或等效方式，命令预期成功；若系统不支持 seastar（macOS 通常不支持），命令应给出清晰错误而不是卡住。

**验收标准**
- `bazel build //...` 不再被 seastar 阻断。
- plan.md 需补一行说明："seastar 在 macOS 默认禁用，通过 `--config=with_seastar` 启用"。

### 8.2 wangle：构建阻塞修复方案

**阻塞现状**
- 代码：`wangle/wangle_echo_server.cpp` 已迁移，`ByteToMessageDecoder<http::Request>` 调用 `http::parse_request`。
- 构建：报 `wangle/bootstrap/ServerBootstrap.h file not found`。
- 根因：`third_party/BUILD` 里的 `cc_library(name = "wangle", linkopts = ["-lwangle", "-lfolly", ...])` 只链接不暴露头文件；而本机 Homebrew `wangle` 头文件的确存在（确认路径：`/opt/homebrew/include/wangle/`——8.2 中先前探测曾为 NO 是因为路径偏差；在 `proxygen` 环节已确认 wangle 头完备），但 Bazel 未通过 `new_local_repository` 暴露。
- `libwangle.dylib` 存在：`/opt/homebrew/lib/libwangle.dylib`。

**修复目标**
让 `//wangle:wangle_echo_server` 通过 `bazel build` 真实构建。

**修复步骤**
1. 新增 `third_party/system_wangle.BUILD`：
   ```
   load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")
   package(default_visibility = ["//visibility:public"])

   cc_import(name = "wangle_bin", shared_library = "lib/libwangle.dylib")
   cc_import(name = "folly_bin", shared_library = "lib/libfolly.dylib")
   cc_import(name = "glog_bin", shared_library = "lib/libglog.dylib")
   cc_import(name = "gflags_bin", shared_library = "lib/libgflags.dylib")
   cc_import(name = "fmt_bin", shared_library = "lib/libfmt.dylib")
   cc_import(name = "double_conversion_bin", shared_library = "lib/libdouble-conversion.dylib")
   cc_import(name = "event_bin", shared_library = "lib/libevent.dylib")
   cc_import(name = "ssl_bin", shared_library = "lib/libssl.dylib")
   cc_import(name = "crypto_bin", shared_library = "lib/libcrypto.dylib")

   cc_library(
       name = "wangle",
       hdrs = glob([
           "include/wangle/**/*.h", "include/wangle/**/*.hpp",
           "include/folly/**/*.h", "include/folly/**/*.hpp",
           "include/glog/**/*.h", "include/gflags/**/*.h",
           "include/fmt/**/*.h", "include/fmt/**/*.hpp",
           "include/double-conversion/**/*.h",
           "include/event2/**/*.h", "include/openssl/**/*.h",
           "include/boost/**/*.h", "include/boost/**/*.hpp",
           "include/boost/**/*.ipp", "include/boost/**/*.inl",
       ], allow_empty = True),
       includes = ["include"],
       deps = [
           ":wangle_bin", ":folly_bin", ":glog_bin", ":gflags_bin",
           ":fmt_bin", ":double_conversion_bin", ":event_bin",
           ":ssl_bin", ":crypto_bin",
       ],
       linkopts = ["-lpthread", "-ldl"],
   )
   ```
2. `MODULE.bazel` 追加：
   ```
   new_local_repository(
       name = "system_wangle",
       path = "/opt/homebrew",
       build_file = "//third_party:system_wangle.BUILD",
   )
   ```
3. `wangle/BUILD` 去除对 `//third_party:wangle` 的依赖，改为：
   ```
   deps = ["//common:common", "@system_wangle//:wangle"],
   ```
4. 若遇到与 `proxygen` 相同的 folly / glog 编译错误（见 8.3），直接复用 8.3 的解决方案（统一 `copts` / `defines` / `linkopts`），避免在 `system_wangle.BUILD` 和 `system_proxygen.BUILD` 重复维护——推荐做法是把两者合并成一个 `system_facebook_cpp.BUILD`，对外暴露两个 `cc_library`：`wangle` 和 `proxygen`，共享 `hdrs` / `deps`。

**验证命令**
- `bazel build //wangle:wangle_echo_server`
- 若仍报 folly / glog 错误，按 8.3 步骤处理后再跑本命令。

**验收标准**
- `//wangle:wangle_echo_server` 构建通过；二进制能启动并响应 `curl http://localhost:8080/`。

### 8.3 proxygen：构建阻塞修复方案

**阻塞现状**（已推进到真实编译阶段）
- `@system_proxygen` 仓库已建立，头文件链含 proxygen / wangle / folly / glog / gflags / fmt / boost / openssl / event2。
- 现在卡在三类错误：
  - **A. folly aligned allocation**：`aligned allocation function ... is only available on macOS 10.13 or newer`
  - **B. glog 头消费宏未建立**：`<glog/logging.h> was not included correctly`、`unknown type name 'GLOG_EXPORT'`
  - **C. proxygen 是静态库集合**：`libproxygen.a`、`libproxygen_httpserver.a` 等 100+ 个 `.a`，当前只链了 2 个，链接阶段一定会缺符号。

**修复目标**
让 `//proxygen:proxygen_echo_server` 真正编译 + 链接 + 运行通过。

**修复步骤（按顺序，逐个问题攻克）**

**Step 1. 修复 folly aligned allocation（问题 A）**

原因：Homebrew 的 folly 是按 macOS 15+ 编的，启用了 C++17 `std::align_val_t`；Bazel 的默认 `cc_toolchain` 在 macOS 上把部署目标设成了 10.x，导致 clang 拒绝引用 aligned new/delete。

修复：
1. 在 `.bazelrc` 追加（全局，不影响其他已通过的 6 个目标）：
   ```
   build --macos_minimum_os=11.0
   build --host_macos_minimum_os=11.0
   ```
   或更激进：
   ```
   build --action_env=MACOSX_DEPLOYMENT_TARGET=11.0
   build --cxxopt=-mmacosx-version-min=11.0
   build --linkopt=-mmacosx-version-min=11.0
   ```
2. 若全局改动导致其他 6 个目标回归（不太可能，已通过的都用 `-std=c++11`/`c++17`，不涉及 folly 路径），改为只在 `proxygen/BUILD` 的 `copts` / `linkopts` 局部追加上述 flag。

**Step 2. 修复 glog 头消费（问题 B）**

原因：Homebrew 的 glog 头 `glog/logging.h` 要求调用方定义特定宏或先 include `glog/export.h`；`GLOG_EXPORT` 必须由 `glog/export.h` 提供。Bazel 仓库包装时 `glob` 只抓了 `glog/*.h`，但 `export.h` 是从 `glog/export.h` include 进来的，正常应该能找到——如果报 `GLOG_EXPORT` 未定义，说明当前 clang 把 glog 当成"未正确消费"。

修复：
1. 在 `third_party/system_proxygen.BUILD`（以及 8.2 可能合并的 `system_facebook_cpp.BUILD`）的 `cc_library` 上追加：
   ```
   defines = [
       "GOOGLE_GLOG_DLL_DECL=",
       "GLOG_USE_GLOG_EXPORT",
       "GLOG_USE_GFLAGS",
   ],
   ```
2. 确保 `glob` 包含 `include/glog/export.h` 和 `include/glog/flags.h`。Homebrew 的 glog 0.7+ 要求 `GLOG_USE_GLOG_EXPORT` 宏，否则 `export.h` 不会被正确注入。
3. 若仍报 `GLOG_EXPORT` 未定义，备选：在 `copts` 追加 `-DGLOG_EXPORT=` 把该宏强制设空（下策，会让符号导出语义丢失，但对本地静态链接不影响运行）。

**Step 3. 扩展链接库集合（问题 C）**

当前只链了 `libproxygen.a` + `libproxygen_httpserver.a`。proxygen 的 `HTTPServer` 实际还依赖 `http_session` / `http_codec` / `http_transaction` 等子库。

修复：
1. 在 `system_proxygen.BUILD` 追加 `cc_import`（路径均为 `lib/libproxygen_*.a`）：
   - `libproxygen_http_session_session.a`
   - `libproxygen_http_session_http_transaction.a`
   - `libproxygen_http_codec_codec_common.a`
   - `libproxygen_http_codec_codec_factory.a`
   - `libproxygen_http_header_constants.a`
   - `libproxygen_http_http_common_headers.a`
   - `libproxygen_http_http_headers.a`
   - `libproxygen_services.a`
   - `libproxygen_services_worker.a`
   - `libproxygen_services_server.a`（若存在）
   - `libproxygen_error.a`
   - `libproxygen_utils_logging.a`
   - `libproxygen_external_http_parser.a`
2. 把它们加入 `cc_library(name = "proxygen", deps = [...])`。
3. 如遇未定义符号链接错误，用：
   ```
   find /opt/homebrew/lib -name 'libproxygen_*.a' | xargs -I{} nm -gU {} 2>/dev/null | grep <missing_symbol>
   ```
   定位符号在哪个 `.a`，然后加入。
4. **顺序敏感**：macOS `ld` 对静态库顺序敏感。若反复报同一符号未定义，考虑把所有 `proxygen` 静态库用 `--start-group`/`--end-group`（macOS 无此 flag，改用重复列出核心 `.a` 两次）包起来；或改用 `linkopts = ["-Wl,-force_load,/opt/homebrew/lib/libproxygen.a"]` 强制全量加载。但 `-force_load` 需要绝对路径，不兼容 sandbox——改为：在 `system_proxygen.BUILD` 里 `cc_import(name = "proxygen_all", static_library = "lib/libproxygen.a", alwayslink = True)`，把 `alwayslink = True` 传递给 `cc_library`。

**Step 4. 其他可能的小问题**

- `folly/portability/*.h` 可能要求 `_GNU_SOURCE` 或 `FOLLY_MOBILE=0`；按报错补 `defines`。
- `fizz` / `mvfst`：proxygen 2026 版强依赖这两个库（见 brew info 输出）。若链接报未定义符号且来自 `fizz::` / `quic::` 命名空间，需追加：
  ```
  cc_import(name = "fizz_bin", shared_library = "lib/libfizz.dylib")
  cc_import(name = "mvfst_bin", shared_library = "lib/libmvfst.dylib")
  ```
  并加入 `deps`。
- `c-ares` / `zstd`：同上，按链接错误补。

**验证命令**
- `bazel build --verbose_failures //proxygen:proxygen_echo_server`
- 运行：`./bazel-bin/proxygen/proxygen_echo_server &`，然后 `curl -v http://localhost:8080/`，预期 200 OK 且 body 含 "Proxygen HTTP Server Response"。

**验收标准**
- 构建成功无 error。
- 进程能监听 8080 并正确处理一次 HTTP GET。
- 不要引入与其他 6 个已通过目标的构建回归。

**预估工作量**
- 有经验：2–4 小时。
- 首次接触 folly/proxygen/Homebrew 组合：半天到一天。

### 8.4 libco：构建阻塞修复方案

**阻塞现状**
- 代码：`libco/libco_echo_server.cpp` 已从纯 TCP echo 重写为真实 HTTP echo，使用 `common` 模块，修复了 `task_t` 泄漏和端口硬编码。
- 构建：卡在上游 libco 源码自身：`co_hook_sys_call.cpp:153: invalid output constraint '=a' in asm`，位于 `rdtscp` 内联汇编。
- 根因：
  - `MODULE.bazel` 的 `http_archive(name = "libco", ...)` 指向 Tencent/libco v1.0，该版本 `co_hook_sys_call.cpp` 有一段 x86-64 `rdtscp` 内联汇编，在 **ARM64 macOS (Apple Silicon)** 上 clang 无法识别 `=a` / `=d` 约束。
  - libco 本身是 **Linux x86-64 专用**，不支持 macOS ARM64。

**修复目标**
让 `//libco:libco_echo_server` 在 macOS ARM64 上要么跳过构建（默认），要么在 Linux x86-64 / macOS x86-64 上正常构建。

**修复步骤**
1. 在 `third_party/libco.BUILD` 的 `cc_library` 上加平台约束：
   ```
   cc_library(
       name = "libco",
       srcs = select({
           "@platforms//os:linux": [
               "co_epoll.cpp", "co_hook_sys_call.cpp", "co_routine.cpp",
               "coctx.cpp", "coctx_swap.S",
           ],
           "//conditions:default": [],
       }),
       hdrs = select({
           "@platforms//os:linux": [
               "co_epoll.h", "co_routine.h", "co_routine_inner.h",
               "co_routine_specific.h", "coctx.h",
           ],
           "//conditions:default": [],
       }),
       includes = ["."],
       copts = ["-std=c++11", "-O2", "-Wall", "-fPIC"],
       linkopts = ["-ldl"],
       target_compatible_with = select({
           "@platforms//os:linux": [],
           "//conditions:default": ["@platforms//:incompatible"],
       }),
   )
   ```
2. 同步修改 `libco/BUILD` 的 `cc_binary`：
   ```
   cc_binary(
       name = "libco_echo_server",
       ...,
       target_compatible_with = select({
           "@platforms//os:linux": [],
           "//conditions:default": ["@platforms//:incompatible"],
       }),
   )
   ```
   这样 `bazel build //...` 在 macOS 上会自动跳过 libco，在 Linux 上会真正编。
3. 可选（进阶）：如需在 macOS 上也能编，给 libco 源码打 patch：
   - 准备 `third_party/libco_macos_arm64.patch`，把 `rdtscp` 内联汇编替换为 `clock_gettime(CLOCK_MONOTONIC, ...)` 或 ARM64 等价实现。
   - `MODULE.bazel` 的 `http_archive(name = "libco", ...)` 增加 `patches = ["//third_party:libco_macos_arm64.patch"]` 和 `patch_args = ["-p1"]`。
   - 但 libco 整体架构（ucontext、共享栈协程切换）对 ARM64 的移植工作量很大，**不推荐**在本项目里做。优先走 Step 1 + Step 2 的平台跳过方案。
4. 文档化：`plan.md` / `README.md` 补一行 "libco 仅支持 Linux x86-64；macOS 构建默认跳过"。

**验证命令**
- macOS（预期跳过）：`bazel build //libco:libco_echo_server` 应输出类似 `Target ... was skipped` 或 `INFO: No actions, but no error`；用 `bazel build //...` 也不应失败。
- Linux x86-64：`bazel build //libco:libco_echo_server` 应成功构建。

**验收标准**
- macOS 上 `bazel build //...` 不再被 libco 阻断。
- Linux CI 上 libco 目标能真实构建出二进制并响应 HTTP 请求。

### 8.5 修复 4 个框架的通用约束

所有执行以上 4 节的改动时，必须遵守：

1. **不回滚已通过的 6 个目标**：每次改动后，必须跑一次 `bazel build //libevent:libevent_echo_server //libev:libev_echo_server //libuv:libuv_echo_server //boost_asio:boost_asio_echo_server //mongoose:mongoose_echo_server //ace:ace_echo_server` 确认这 6 个仍然通过。
2. **不删除 `common/` 已有 API**：如需新增能力，走"新增头文件"或"新增函数"，保持向后兼容。
3. **不引入 `/opt/homebrew/*` 绝对路径到 `copts`/`includes`**：只能通过 `new_local_repository` + `cc_import` 暴露。
4. **Bazel 9 规则**：所有 `BUILD` / `third_party/*.BUILD` 必须显式 `load("@rules_cc//cc:defs.bzl", ...)`。
5. **`glob()` 默认不匹配空**：若某类文件可能不存在，必须 `allow_empty = True`。
6. **`cc_import` 的 `shared_library` / `static_library` 路径必须是仓库内相对路径**（如 `lib/libxxx.dylib`），不能以 `/` 开头。
7. **交接验证**：每完成一节（8.1 / 8.2 / 8.3 / 8.4），在 `plan.md` 的 checklist 对应位置打勾，并提交一次 git commit（执行者自行决定是否 commit；本项目无 CI 强约束）。

### 8.6 checklist（本节专属）

- [x] 8.1 seastar：新增 `third_party/system_seastar.BUILD`、`.bazelrc` 增加 `with_seastar` config、`seastar/BUILD` 使用 `select` 切换 stub / 真实实现
- [x] 8.1 seastar：`MODULE.bazel` 删除 `http_archive(name = "seastar", ...)`，新增 `new_local_repository(name = "system_seastar", ...)`
- [x] 8.2 wangle：新增 `third_party/system_wangle.BUILD`（或合并为 `system_facebook_cpp.BUILD`），`MODULE.bazel` 注册 `@system_wangle`，`wangle/BUILD` 依赖切换
- [x] 8.3 proxygen：`.bazelrc` 追加 `macos_minimum_os=11.0`；`system_proxygen.BUILD` 补齐 `defines`（`GLOG_USE_GLOG_EXPORT` 等）
- [x] 8.3 proxygen：`system_proxygen.BUILD` 扩展 `cc_import` 到完整静态库列表（`libproxygen_http_session_*`、`libproxygen_http_codec_*` 等），`alwayslink = True` 视情况启用
- [x] 8.3 proxygen：`bazel build //proxygen:proxygen_echo_server` 通过，`curl localhost:8080` 返回 200
- [x] 8.4 libco：`third_party/libco.BUILD` 加 `target_compatible_with = select({"@platforms//os:linux": [], "//conditions:default": ["@platforms//:incompatible"]})`
- [x] 8.4 libco：`libco/BUILD` 同步加 `target_compatible_with`
- [x] 8.5 回归：每节完成后 `bazel build` 对已通过的 6 个目标重跑一次，确认无回归
