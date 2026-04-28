# tinylib 重构作战手册 v2

> **读者**：本文档有两类读者，请对号入座。
> - **TeamLead（Opus 级别模型）**：通读全文，按 §2 TeamAgent 规范调度小模型；审核每个子任务的产出。
> - **Worker（Sonnet 级别小模型）**：不需要通读。仅在收到具体子任务后，查阅对应章节（§4 规范 / §5 语言 / §6 的特定文件条目 / §7 对应的测试模板），**不得擅自扩大改动范围**。
>
> **纪律**：本文档是契约。每一条规范都是从踩过的坑里刨出来的。无法遵守某条规范时，必须在 PR 描述中写明原因并请 TeamLead 裁决，**严禁默默绕过**。

---

## 目录

- [§1 项目定位（Why）](#1-项目定位why)
- [§2 TeamAgent 协作规范（How we work）](#2-teamagent-协作规范how-we-work)
- [§3 模块全景与依赖（What）](#3-模块全景与依赖what)
- [§4 Google C++ 编码规范（强制）](#4-google-c-编码规范强制)
- [§5 C++11 语言与标准库规范](#5-c11-语言与标准库规范)
- [§6 按文件重构手册（Worker 查阅入口）](#6-按文件重构手册worker-查阅入口)
- [§7 测试规范与用例模板](#7-测试规范与用例模板)
- [§8 构建系统规范](#8-构建系统规范)
- [§9 质量保障与 CI](#9-质量保障与-ci)
- [§10 验收与里程碑](#10-验收与里程碑)
- [附录 A：已完成工作存档](#附录-a已完成工作存档)
- [附录 B：常见陷阱与标准修复模板](#附录-b常见陷阱与标准修复模板)

---

## §1 项目定位（Why）

### 1.1 一句话定位

**tinylib 是一个零依赖、跨平台（Linux + macOS）、严格 C++11、工业级的 C++ 基础设施库**，覆盖并发 / 容器 / 网络 / 文件 / 日志 / 工具六大领域，服务于高性能服务端场景。

### 1.2 非目标（同样重要）

明确说"不做什么"，比说"做什么"更能节约时间：

| 非目标 | 说明 |
|---|---|
| ❌ 不做 C++14/17/20 标准 | 目标用户仍广泛运行 GCC 4.8 / Clang 3.4 |
| ❌ 不依赖 Boost、Folly、Abseil | 零第三方依赖是核心竞争力 |
| ❌ 不做协程、不做反射、不做 DSL | 保持小而精；超出范围的请走 tinylib-extra |
| ❌ 不做 Windows 支持 | 专注 POSIX；Windows 留给后续可能的分支 |
| ❌ 不做 header-only | 静态库形式，降低编译时间与二进制膨胀 |
| ❌ 不做 ABI 永久稳定承诺（v0.x） | 进入 v1.0 之前，允许破坏性变更 |

### 1.3 六条设计哲学（决策时的准绳）

| 原则 | 含义 | 可落地检查点 |
|---|---|---|
| **Zero Surprise** | API 行为、命名、副作用完全一致 | 所有 Getter 为 `const`；所有可失败 API 返回错误码；禁止隐式类型转换 |
| **Pay for What You Use** | 未使用的模块不产生任何开销 | 头文件无强传递依赖；每个 `.cpp` 可单独编译；禁止全局构造器产生 I/O |
| **Fail Fast, Fail Loudly** | 最早时机以最明显方式暴露错误 | 构造函数做前置检查；`assert` 用于编程错误；返回值用于运行时错误 |
| **Value Semantics by Default** | 对象默认可拷贝 / 可移动 / 生命周期明确 | 每个类必须显式声明"六大函数"之一或使用 `= default`/`= delete` |
| **Minimal Surface Area** | 公开 API 最小化 | 尽量 `private`；实现细节移入 `namespace tinylib::detail` 或 `.cpp` |
| **Deterministic Performance** | 性能可预期 | 关键路径注明时间复杂度；禁止热路径隐藏分配；无锁路径显式标注 |

### 1.4 当前基线（2026-04-26 第8轮更新）

- 27 个 `.cpp` 编译成 `libtinylib.a`，**零 error，零 warning**
- 309 tests / 679 assertions — **全部通过**
- Phase 1（编译修复）✅ 完成
- Phase 2.1（接口修复）✅ 完成
- Phase 2.2a（兼容别名修复）✅ 完成
- Phase 2.2b（Q_ 命名彻底清除）✅ 完成 — 所有 `.h` 中不再有 `class Q_XXX` 定义
- Phase 2.2c（taf:: 命名空间彻底替换）✅ 完成 — 全部统一到 `tinylib::`
- Phase 2.3（单元测试）✅ 完成 — 309 tests 全通过
- Phase 2.6（文件名迁移 q_→tc_）✅ 完成 — 23 个 `q_*.h` → `tc_*.h`，兼容转发头已清理
- Phase 2.7（文件名迁移 tc_→tinylib_ + 测试整合）🚧 进行中
- Phase 3（性能 / 文档 / CI）⏳ 未开始 — 本手册覆盖

**已知遗留问题**：
- `atomic.h` / `atomic_asm.h` 自研原子操作（M2.5 迁移）
- `tinylib_epoller` / `tinylib_epoll_server` 仅 Linux（M2.4 kqueue 移植）
- 部分单个文件超过 400 行（待拆分，见 §4.10）
- 根目录仍有 `test_compile.cpp` / `test_functionality.cpp`，待 M2.7 迁移至 `tests/`

---

## §2 TeamAgent 协作规范（How we work）

> 这一章定义 Opus（TeamLead）带 Sonnet（Worker）的协作模式。
> 违反本规范的 PR 一律拒绝。

### 2.1 角色分工

```
┌─────────────────────────────────────────────────────────────┐
│  TeamLead (Opus)                                            │
│    · 通读 plan.md，拆解里程碑为 Worker Task                  │
│    · 产出 Task Card（本节 §2.3）                            │
│    · 审核 Worker 的 PR（逐条检查 §2.5 DoD）                 │
│    · 处理跨模块冲突、依赖环、设计裁决                         │
│    · 维护 plan.md、CHANGELOG.md                             │
└────────────┬────────────────────────────────────────────────┘
             │ Task Card
             ▼
┌─────────────────────────────────────────────────────────────┐
│  Worker (Sonnet)                                            │
│    · 只读 Task Card + 引用的章节                             │
│    · 仅修改 Task Card "允许修改文件" 列表中的文件             │
│    · 跑 §2.4 自检清单，全绿才提交                            │
│    · 若遇到 Task Card 外的问题 → STOP，回报 TeamLead         │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 黄金规则（Worker 必读）

1. **Worker 只做 Task Card 里写明的事**。遇到范围外的问题（哪怕只是一个拼写错误），也要在 PR 描述里列出并等待 TeamLead 确认，禁止顺手改。
2. **Worker 不修改 plan.md**。这是 TeamLead 的职责。
3. **Worker 不引入新依赖、不新增公开类、不改公开 API 签名**，除非 Task Card 明确授权。
4. **遇到编译错误超过 3 次无法修复 → STOP**，回报 TeamLead。严禁为了"让它过"而绕过规范。
5. **每个 PR 只解决一件事**。Task Card 如果包含多个文件，Worker 可按文件拆分 PR，但必须保持每个 PR 独立编译通过。

### 2.3 Task Card 模板（TeamLead 产出）

每个交给 Worker 的任务都是一张 Task Card，格式固定：

```markdown
# Task Card: <TASK-ID> <一句话目标>

## 背景
<2-4 句话说明这个任务在整体计划中的位置，引用 plan.md 章节>

## 范围
**允许修改的文件**（白名单，Worker 不得越界）：
- `path/to/file1.h`
- `path/to/file1.cpp`
- `tests/unit/test_file1.cpp`（新建）

**允许读取但不修改**：
- `path/to/dep.h`（查阅依赖）

**禁止触碰**：所有其他文件。

## 规范引用（必读章节）
- §4.2 命名规范
- §5.3 优先使用 C++11 标准库
- §6.X <对应文件条目>
- §7.X <对应测试模板>

## 验收条件（DoD）
- [ ] `make` 零错误、零警告（本任务新增代码不得产生任何 `-Wall -Wextra` 警告）
- [ ] `make test` 本任务涉及的测试全部通过
- [ ] AddressSanitizer 通过：`make asan && ./test_functionality`
- [ ] 新公开 API 有 Doxygen 注释
- [ ] cpplint 过关（详见 §9.3）
- [ ] 未修改"禁止触碰"文件
- [ ] PR 描述中列出所有 TODO、限制、未解决问题

## 预估
- 工作量：S（<2h）/ M（半天）/ L（1-2 天）
- 风险：Low / Medium / High

## 交付格式
- 1 个或多个 commit，每个 commit 标题遵循 §2.7 Commit 规范
- PR 描述包含：变更摘要、测试截图、自检清单结果
```

### 2.4 Worker 自检清单（提 PR 前必须全绿）

Worker 在 PR 前按顺序执行，任何一步失败都要回到修复：

```bash
# 1. 编译零错误零警告
cd c++/tinylib && make clean && make 2>&1 | tee build.log
grep -E "error:|warning:" build.log | grep -v "pre-existing-allowed" && echo "FAIL" || echo "OK"

# 2. 对应测试通过
make test && ./test_functionality

# 3. AddressSanitizer
make asan

# 4. 没有碰白名单外的文件
git diff --name-only origin/main | sort > /tmp/changed.txt
# 对照 Task Card 的"允许修改的文件"逐行核对

# 5. 没有引入裸 new/delete（新代码）
git diff origin/main -- '*.cpp' '*.h' | grep -E "^\+.*\b(new|delete)\b" | grep -v "//.*new\|//.*delete"
# 应为空（存量代码豁免；本次新增禁止）

# 6. 没有 using namespace std; 在头文件中
git diff origin/main -- '*.h' | grep "^+using namespace std"  # 应为空

# 7. 没有 C-style cast
git diff origin/main -- '*.cpp' '*.h' | grep -E "^\+.*\([a-zA-Z_]+\*?\).*[a-zA-Z_]"  # 人工复核
```

### 2.5 Definition of Done（DoD，Task 完成判定）

**所有**子任务必须满足以下通用 DoD：

| # | 条款 | 验证方式 |
|---|---|---|
| D1 | macOS + Linux 两平台均编译零错误 | `make` / CI |
| D2 | 新代码零 `-Wall -Wextra` 警告 | `build.log` grep |
| D3 | 所有新增公开方法有单元测试 | `tests/unit/test_*.cpp` |
| D4 | 测试覆盖率（该文件）≥ 80% | `lcov` 输出 |
| D5 | AddressSanitizer 无报告 | `make asan` |
| D6 | 未修改 Task Card 白名单外文件 | `git diff --name-only` 核对 |
| D7 | 新公开类 / 函数有 Doxygen 注释 | 人工 review |
| D8 | 未破坏向后兼容别名（`Q_XXX` 类型别名） | `grep "using Q_"` 仍存在 |
| D9 | Commit 按 §2.7 规范 | `git log --oneline` |

### 2.6 异常处理流程（Worker 遇到问题怎么办）

| 场景 | 行动 |
|---|---|
| 编译错误在 Task Card 列出的文件内 | Worker 自己修 |
| 编译错误涉及 Task Card 之外的文件 | STOP，报告给 TeamLead，描述错误与涉及文件 |
| 发现 plan.md 内的描述与代码不符 | STOP，不改代码，报告 TeamLead 以便更新 plan.md |
| 发现新的设计问题（如接口不合理） | 在 PR 描述的"建议"一节中写明，但**不在本 PR 中修复** |
| 同一文件连续 3 次编译失败 | STOP，粘贴完整错误日志给 TeamLead |
| 测试写不出来（代码不可测试） | STOP，说明原因；可能需要先重构可测试性 |

### 2.7 Commit 规范

```
<type>(<scope>): <subject, ≤ 72 chars, 祈使句, 小写开头>

<body：为什么这么改（而非做了什么），必要时列关键决策>

<footer：关联 TASK-ID>
```

**type** 枚举（严格）：

| type | 场景 |
|---|---|
| `feat` | 新增功能（新类、新方法） |
| `fix` | Bug 修复 |
| `refactor` | 不改变外部行为的重构（如 Q_ 命名清除） |
| `test` | 只新增或修改测试 |
| `docs` | 只改文档 / 注释 |
| `build` | Makefile / 构建系统 |
| `style` | 格式化（clang-format），不改逻辑 |
| `chore` | 杂项（.gitignore、依赖升级） |

**scope**：模块名（`concurrent` / `container` / `network` / `io` / `util` / `base` / `build` / `test`）。

示例：

```
refactor(util): rename Q_Common to Common with compat alias

- Update class definition in tc_common.h
- Keep `using Q_Common = Common;` at end of header for backward compat
- Update all .cpp references to Common
- All callers in tinylib build cleanly

Refs: TASK-T14
```

### 2.8 TeamLead 工作流

TeamLead 每个冲刺（sprint）的工作节奏：

```
1. 拆解本冲刺的里程碑（§10 中的 M2.x/M3.x）→ 产出 N 张 Task Card
2. 按依赖排序（先下层后上层；先 base 后 util 后 container）
3. 并行度：同层级任务可并行；跨层级必须串行
4. 分发 Task Card → Worker 认领
5. 收到 PR → 按 §2.5 DoD 审核 → 通过 / 退回
6. 全部合并后 → 更新 plan.md 进度表、CHANGELOG.md、打 tag
```

### 2.9 子任务拆分粒度指南

Task Card 的粒度决定了 Worker 能否胜任。TeamLead 拆分时遵循：

| 粒度 | 特征 | 是否推荐 |
|---|---|---|
| XS | 只改 1 个文件，< 50 行 | ✅ 理想 |
| S | 1-2 个文件（.h + .cpp），< 200 行 | ✅ 推荐 |
| M | 3-5 个文件，< 500 行 | ✅ 可接受 |
| L | 6+ 文件 或 > 500 行 | ⚠️ 必须拆分 |
| XL | 整个模块 | ❌ 禁止，必须拆 |

**拆分启发式**：
- 按类拆（一个类一张 card）
- 按文件拆（一个 .h+.cpp 一张 card）
- 按职责拆（重命名 / 加测试 / 修 bug 分开）

---

## §3 模块全景与依赖（What）

### 3.1 模块树与分层

```
tinylib/
│
├── base/                    # L0：零依赖基础设施
│   ├── tc_exception.h       Exception 基类
│   ├── tc_atomic.h / tc_atomic_asm.h  原子操作（遗留，见 §3.4 规划迁移到 std::atomic）
│   ├── tc_autoptr.h         AutoPtr 侵入式智能指针
│   ├── tc_hash_fun.h        哈希函数集合
│   ├── tc_loki.h            Loki 风格 TypeList（仅内部用）
│   └── tc_pack.h            PackIn / PackOut 二进制序列化
│
├── util/                    # L1：依赖 base
│   ├── tc_common.h/.cpp     Common: 字符串 / 时间 / 数值工具
│   ├── tc_timeprovider.h/.cpp   TimeProvider
│   ├── tc_logger.h/.cpp     Logger 异步分级日志
│   ├── tc_md5.h/.cpp        Md5
│   ├── tc_des.h/.cpp        Des（老代码，见 §3.4 考虑重写）
│   ├── tc_functor.h         Functor 类型擦除（保留，见 §6）
│   ├── tc_config.h/.cpp     Config 配置解析
│   ├── tc_parsepara.h/.cpp  ParsePara 参数解析
│   └── tc_dyn_object.h/.cpp DynObject 动态对象
│
├── concurrent/              # L1：依赖 base
│   ├── tc_thread.h          Thread 抽象（POSIX）
│   ├── tc_thread_mutex.h    ThreadMutex / ThreadRecMutex
│   ├── tc_thread_cond.h     ThreadCond
│   ├── tc_thread_rwlock.h   ThreadReadWrite
│   ├── tc_thread_queue.h    ThreadQueue（加锁队列）
│   ├── tc_lock.h            LockT / ReadLockT / WriteLockT / TryLockT
│   ├── tc_monitor.h         Monitor
│   ├── tc_sem_mutex.h       SemMutex
│   ├── tc_squeue.h          SQueue（SPSC 无锁队列）
│   ├── tc_singleton.h       Singleton
│   ├── tc_timeout_queue.h   TimeoutQueue
│   └── tc_thread_pool.h/.cpp    ThreadPool
│
├── container/               # L2：依赖 base + util + concurrent
│   ├── tc_mem_chunk.h/.cpp          MemChunk / MemChunkAllocator / MemMultiChunkAllocator
│   ├── tc_malloc_chunk.h/.cpp       SpanAllocator / Page / MallocChunkAllocator
│   ├── tc_mem_queue.h/.cpp          MemQueue
│   ├── tc_mem_vector.h              MemVector
│   ├── tc_bitmap.h                  Bitmap
│   ├── tc_option.h                  Option
│   ├── tc_consistent_hash.h         ConsistentHash
│   ├── tc_json.h                    Json
│   ├── tc_base64.h                  Base64
│   ├── tc_hashmap.h/.cpp            HashMap（共享内存开放寻址）
│   ├── tc_hashmap_compact.h/.cpp    HashMapCompact
│   ├── tc_multi_hashmap.h/.cpp      MultiHashMap
│   └── tc_rbtree.h/.cpp             RBTree（共享内存红黑树）
│
├── io/                      # L2：依赖 base + util
│   ├── tc_file.h/.cpp       File 文件 I/O
│   ├── tc_file_mutex.h/.cpp FileMutex
│   ├── tc_mmap.h            MMap
│   ├── tc_shm.h/.cpp        Shm 共享内存
│   ├── tc_fifo.h/.cpp       Fifo 命名管道
│   └── tc_cgi.h/.cpp        Cgi（Linux-only，见 §3.3）
│
└── network/                 # L3：依赖所有下层
    ├── tc_socket.h/.cpp         Socket（TCP/UDP 封装）
    ├── tc_clientsocket.h/.cpp   ClientSocket / TcpClient / UdpClient / Endpoint
    ├── tc_http.h/.cpp           Http / HttpRequest / HttpResponse / HttpCookie / Url
    ├── tc_http_async.h/.cpp     HttpAsync
    ├── tc_epoller.h/.cpp        Epoller（Linux epoll，见 §3.3）
    └── tc_epoll_server.h/.cpp   EpollServer（Linux epoll）
```

### 3.2 依赖规则（强制）

```
base  ←  util
      ←  concurrent
          ↑
          container  ←  io
                     ←  network
```

**黄金纪律**：
1. 下层绝不 include 上层。违反则 PR 拒绝。
2. 同层之间允许 include，但要明确标注（如 `container/tc_hashmap.h` 依赖 `util/tc_functor.h`）。
3. 循环依赖零容忍；发现后必须由 TeamLead 裁决。

### 3.3 平台支持矩阵

| 模块 | Linux | macOS | 备注 |
|---|:---:|:---:|---|
| base | ✅ | ✅ | 无平台 API |
| util | ✅ | ✅ | `tc_logger` 使用了 macOS 已弃用的 `syscall(SYS_gettid)`，见 §6.U3 |
| concurrent | ✅ | ✅ | `tc_thread.h:181` 有 `reinterpret_cast` 警告，见 §6.C1 |
| container | ✅ | ✅ | |
| io (file / mmap / shm / fifo) | ✅ | ✅ | |
| io (cgi) | ✅ | ⚠️ | `environ` 外部变量 macOS 不可用；当前已用 `getenv` 绕过 |
| network (socket / http / http_async / clientsocket) | ✅ | ✅ | `tc_clientsocket` 已从 epoll 改为 `poll(2)` |
| network (epoller / epoll_server) | ✅ | ⚠️ | 需 kqueue 移植，见 §6.N3 / §6.N4 |

### 3.4 技术债务清单（按优先级）

| ID | 债务 | 影响 | 优先级 | 归属里程碑 |
|---|---|---|:---:|---|
| D01 | Q_ 命名未彻底清除（≈12 个 `.cpp` + 4 个 `.h`） | 新老命名并存，用户困惑 | P0 | M2.2 |
| D02 | `tc_epoller.cpp` / `tc_epoll_server.cpp` 仅 Linux | macOS 用户无法使用事件循环 | P1 | M2.4 |
| D03 | `tc_functor.h` 使用 `std::auto_ptr`（C++17 已移除） | 编译告警，未来无法升级 C++17 | P1 | M2.5 |
| D04 | `atomic.h` 自研原子类型 | 应替换为 `std::atomic` | P1 | M2.5 |
| D05 | `tc_des.cpp` 用 `register` 关键字（C++17 禁用） | 编译告警 | P2 | M2.5 |
| D06 | `tc_thread.h` 裸 `pthread_create` + `reinterpret_cast` | 有 UB 风险 | P2 | M3.1 |
| D07 | 多处 GBK 编码注释残留 | 乱码，无法阅读 | P2 | M2.5 |
| D08 | 无单元测试 | 重构无保障 | P0 | M2.3 |
| D09 | 无 benchmark | 性能承诺不可验证 | P2 | M3.2 |
| D10 | 无 CI | 平台回归风险 | P1 | M3.3 |

### 3.5 里程碑与文件数量

| 里程碑 | 范围 | 文件数 | 状态 |
|---|---|:---:|:---:|
| M2.2 Q_ 命名彻底清除 | §6 全部列表 | 27+ | ✅ 完成 |
| M2.3 单元测试骨架 | tests/ 目录建立 | 35+ 测试文件 | ✅ 完成 |
| M2.4 跨平台 Epoll（kqueue 适配） | 2 文件 | 2 | ⏳ 未开始 |
| M2.5 现代化 C++11 替换 | §5 列表 | ≈15 | ⏳ 未开始 |
| M2.6 文件名迁移（q_→tc_） | 23 个 q_*.h | 23 | ✅ 完成 |
| M2.7 文件名迁移（tc_→tinylib_）+ 测试整合 | 所有 tc_* + tests/ | 50+ | 🚧 进行中 |
| M3.1 API 文档 | 所有公开 .h | 50+ | ⏳ 未开始 |
| M3.2 Benchmark | tests/benchmark/ | 10+ | ⏳ 未开始 |
| M3.3 CI 与 Sanitizer | GitHub Actions | 2 YAML | ⏳ 未开始 |

---

## §4 Google C++ 编码规范（强制）

> 本章是对 [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) 的**项目化定制**。
> 与官方规范冲突时，以本章为准（项目内部一致性优先）。

### 4.1 文件规范

#### 4.1.1 文件命名

| 类型 | 规则 | 示例 |
|---|---|---|
| 头文件 | `snake_case.h` | `tc_thread_pool.h` |
| 源文件 | `snake_case.cpp` | `tc_thread_pool.cpp` |
| 测试文件 | `test_<module>.cpp` | `tests/unit/test_thread_pool.cpp` |
| Benchmark | `bench_<module>.cpp` | `tests/benchmark/bench_hashmap.cpp` |

> **历史遗留**：`q_` 和 `tc_` 前缀并存，是过渡期状态。新建文件一律用 `tc_` 前缀。存量 `q_` 前缀文件暂不改名，避免批量 include 破坏。

#### 4.1.2 头文件保护

```cpp
// ✅ 推荐（新文件一律用 pragma once）
#pragma once

// ⚠️ 存量文件可保留原有宏守卫，但不要混用
#ifndef TINYLIB_TC_FOO_H_
#define TINYLIB_TC_FOO_H_
// ...
#endif  // TINYLIB_TC_FOO_H_
```

**规则**：
- 新文件一律 `#pragma once`
- 宏守卫（若使用）统一格式：`TINYLIB_<UPPER_SNAKE>_H_`
- 同一文件**不得**同时使用 `#pragma once` 和 `#ifndef`

#### 4.1.3 #include 顺序

**强制**按下列顺序，**组间必须有空行**：

```cpp
// .cpp 文件示例
// 1. 本 .cpp 对应的 .h（仅 .cpp 文件）
#include "tc_thread_pool.h"

// 2. C 系统头
#include <pthread.h>
#include <sys/time.h>
#include <unistd.h>

// 3. C++ 标准库
#include <atomic>
#include <memory>
#include <string>
#include <vector>

// 4. 项目内头文件（按路径字母序）
#include "tc_exception.h"
#include "tc_lock.h"
#include "tc_common.h"
#include "tc_logger.h"
```

```cpp
// .h 文件示例（不含第 1 组）

#pragma once

// 2. C 系统头
#include <pthread.h>

// 3. C++ 标准库
#include <memory>
#include <string>

// 4. 项目内头文件
#include "tc_exception.h"
```

**禁止**：
- ❌ 在头文件中 `using namespace std;`
- ❌ 在头文件中 `using namespace tinylib;`
- ❌ `#include <iostream>` 在 .h（除非是模板类且确实需要；新增需 TeamLead 评审）
- ❌ 通过传递依赖拿到需要的类型（必须直接 include 自己用到的头）

### 4.2 命名规范

> 命名是 API 的第一文档，也是最持久的文档。

#### 4.2.1 命名速查表

| 实体 | 规则 | 示例 | 反例 |
|---|---|---|---|
| 命名空间 | `lower_snake_case` | `tinylib`, `tinylib::detail` | `TinyLib`, `tinylib_detail` |
| 类 / 结构体 | `PascalCase`（名词） | `ThreadPool`, `HttpRequest` | `thread_pool`, `httpRequest` |
| 模板类型参数 | `PascalCase`（单字母时用 `T`） | `template <typename T>`, `<class Policy>` | `<typename t>` |
| 函数 / 方法 | `PascalCase`（动词） | `Start()`, `TryPop()`, `GetSize()` | `start()`, `tryPop()` |
| 成员变量 | `snake_case_`（**尾下划线**） | `thread_count_`, `is_running_` | `threadCount`, `m_threadCount` |
| `struct` 的公开成员 | `snake_case`（无下划线） | `struct Options { int max_retries; };` | |
| 局部变量 / 参数 | `snake_case` | `int retry_count` | `retryCount` |
| 常量 / `constexpr` | `kPascalCase` | `kMaxRetries`, `kDefaultHost` | `MAX_RETRIES`, `max_retries` |
| 枚举类 | `enum class Name : underlying { kXxx }` | `enum class Status { kOk, kFailed };` | `Status_OK` |
| 宏 | `ALL_CAPS_WITH_UNDERSCORES` | `TINYLIB_LIKELY`, `TINYLIB_VERSION` | `tinylib_likely` |
| 文件级 `static` 变量 | `snake_case`（不要 `_` 前缀） | `static int request_count;` | `static int _count;` |

#### 4.2.2 命名决策流程图

遇到命名拿不准时，按下面的流程决策：

```
是类型吗？ → 是 → 类 / 结构体 / typedef / using → PascalCase
          → 否 ↓
是常量吗？ → 是 → constexpr / const 全局 → kPascalCase
          → 否 ↓
是成员变量吗？ → 是 → class 内 private → snake_case_
               → struct 内 public → snake_case（无 _）
               → 否 ↓
是函数吗？ → 是 → PascalCase
          → 否 ↓
其他（局部变量、参数）→ snake_case
```

#### 4.2.3 类名特殊场景

| 场景 | 规则 | 示例 |
|---|---|---|
| 抽象基类 / 接口 | 不加 `I` / `Base` 后缀，除非有具体同名实现 | `Runnable` 而非 `IRunnable` |
| Getter | 省略 `Get` 前缀**除非**与属性名会冲突 | `size()` 而非 `GetSize()`（**Google 风格**） |
| Setter | 用 `Set` 前缀 | `SetTimeout(int ms)` |
| 布尔查询 | 用 `Is` / `Has` / `Can` 前缀 | `IsEmpty()`, `HasNext()`, `CanRead()` |
| 工厂函数 | 用 `Create` / `Make` | `CreateLogger(...)`, `MakeUnique<T>(...)` |
| 转换函数 | 用 `To` 前缀 | `ToString()`, `ToJson()` |

> **项目约定例外**：tinylib 存量代码大量使用 `GetSize()` 这种命名。**新代码**遵守 Google 风格（`size()`），但**修改存量类时保留原命名**避免破坏 API。修改必须在 Task Card 中明确授权。

#### 4.2.4 异常类命名

```cpp
// ✅ 所有异常类以 Exception 结尾
class HttpException          : public Exception { ... };
class HttpRequestException   : public HttpException { ... };
class HttpResponseException  : public HttpException { ... };

// ❌ 禁止的形式
class HttpError { ... };          // 不明确
class HttpExc { ... };            // 缩写
class HttpFailure { ... };        // 不一致
class Http_Exception { ... };     // 下划线分隔
```

### 4.3 类设计规范

#### 4.3.1 类定义模板

```cpp
/**
 * @brief 一句话说明这个类做什么。
 *
 * 更详细的说明（可选）：设计动机、使用场景。
 *
 * 线程安全性：Thread-safe / Thread-compatible / Thread-hostile（三选一）。
 * 内存行为：是否分配堆、是否可能阻塞等。
 *
 * 典型用法：
 * @code
 *   ThreadPool pool(4);
 *   pool.Start();
 *   pool.Post([](){ DoWork(); });
 *   pool.Stop();
 * @endcode
 */
class ThreadPool {
 public:
  // -------- 构造 / 析构 / 复制 / 移动（六大函数）--------
  explicit ThreadPool(size_t thread_count);   // 显式，拒绝隐式转换
  ~ThreadPool();

  ThreadPool(const ThreadPool&)            = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  ThreadPool(ThreadPool&&) noexcept;
  ThreadPool& operator=(ThreadPool&&) noexcept;

  // -------- 公开接口（按职责分组，组间空一行）--------
  // Lifecycle
  void Start();
  void Stop();

  // Task submission
  template <typename Func>
  void Post(Func&& task);

  // Inspection
  size_t thread_count() const noexcept;
  size_t pending_tasks() const noexcept;

 private:
  // -------- 私有辅助方法 --------
  void WorkerLoop();

  // -------- 成员变量（按逻辑分组）--------
  // Configuration (immutable after construction)
  size_t thread_count_;

  // Runtime state
  std::vector<std::thread>             workers_;
  std::atomic<bool>                    running_{false};

  // Task queue
  mutable std::mutex                   queue_mutex_;
  std::condition_variable              queue_cv_;
  std::deque<std::function<void()>>    task_queue_;
};
```

#### 4.3.2 六大函数规则（C++11 Rule of Five）

**每个类必须显式声明**以下之一（隐式默认不够）：

```cpp
// 情形 A：资源类（持有 pthread/fd/shm 等）→ 禁拷贝，可移动
class Socket {
 public:
  Socket(const Socket&)            = delete;
  Socket& operator=(const Socket&) = delete;
  Socket(Socket&&) noexcept        = default;
  Socket& operator=(Socket&&) noexcept = default;
  ~Socket();   // 需要自定义析构
};

// 情形 B：值类（字符串、容器等）→ 全部 default
class Buffer {
 public:
  Buffer(const Buffer&)            = default;
  Buffer& operator=(const Buffer&) = default;
  Buffer(Buffer&&) noexcept        = default;
  Buffer& operator=(Buffer&&) noexcept = default;
  ~Buffer()                        = default;
};

// 情形 C：单例 / 不可拷贝不可移动
class Logger {
 public:
  Logger(const Logger&)            = delete;
  Logger& operator=(const Logger&) = delete;
  Logger(Logger&&)                 = delete;
  Logger& operator=(Logger&&)      = delete;
};
```

**强制检查**：Worker 提交的 PR 中，任何新增 class 都必须能在代码里找到这五项声明（或明确使用 `= default`）。

#### 4.3.3 `explicit` 使用

```cpp
// ✅ 单参数构造必须 explicit（除非刻意允许隐式转换）
explicit ThreadPool(size_t thread_count);
explicit Url(const std::string& str);

// ❌ 容易误用
Url u = "http://example.com";   // 如果构造不是 explicit，这行合法但混乱

// ✅ 两个及以上参数通常不需要 explicit
Endpoint(const std::string& host, uint16_t port);
```

#### 4.3.4 访问控制

```cpp
class Foo {
 public:      // 1. 公开：类型别名、常量、公开方法
    ...
 public:      // （同 public 成员可分组，中间可加注释分隔）
    ...

 protected:   // 2. 受保护：仅允许派生类使用
    ...

 private:     // 3. 私有：实现细节
    ...
};
```

- 成员变量**绝大多数情况放 private**。POD 风格的 `struct Options { int max_retries; };` 例外。
- 优先 `private` + Getter/Setter，但若只是转发成员，考虑是否真的需要这个间接层。

### 4.4 函数设计规范

#### 4.4.1 参数传递约定

| 情况 | 传递方式 | 示例 |
|---|---|---|
| 输入小型值（`< 32 字节` 或 POD） | 值 | `void SetPort(uint16_t port);` |
| 输入大型对象，不修改 | `const T&` | `void Parse(const std::string& s);` |
| 输入大型对象，会移动 | 值 + `std::move` | `void SetName(std::string name) { name_ = std::move(name); }` |
| 输出单个结果 | 返回值 | `std::string ToString() const;` |
| 输出可能很大的结果 | `T*` out-param | `bool ReadFile(const std::string& path, std::string* content);` |
| 可选输入（可为空） | `T*` | `void Log(const char* tag, const char* subtag = nullptr);` |

**参数顺序**：**输入参数在前，输出参数在后**。

```cpp
// ✅
Status SplitString(const std::string& input, char delim, std::vector<std::string>* out);

// ❌
Status SplitString(std::vector<std::string>* out, const std::string& input, char delim);
```

#### 4.4.2 返回值规范

```cpp
// ✅ 返回值不可忽略 → 标注（C++11 无 [[nodiscard]]，用注释 + 未来可加宏）
// TINYLIB_MUST_USE_RESULT
Status Send(const void* data, size_t len);

// ✅ 错误用返回值，不用异常（见 §4.6）
Status Connect(const std::string& host, uint16_t port);

// ✅ 读取型函数返回 const 引用避免拷贝
const std::string& name() const noexcept { return name_; }

// ❌ 返回指向成员的非 const 指针（破坏封装）
std::string* mutable_name() { return &name_; }   // 避免

// ❌ 返回局部变量的引用
const std::string& Temp() {
  std::string s = "...";
  return s;   // UB！
}
```

#### 4.4.3 `const` 正确性

**强制**：
- 每个不修改对象状态的成员函数必须 `const`
- Getter 一律 `const`
- 参数中的 `T&` 能用 `const T&` 就用 `const T&`
- `mutable` 只用于真正的"逻辑上 const 但物理上可变"（如 cache、mutex）

```cpp
class HashMap {
 public:
  size_t size() const noexcept;                // ✅ const
  bool   contains(Key k) const noexcept;       // ✅ const

  bool   Insert(Key k, Value v);               // 无 const（修改状态）
  void   Clear();                              // 无 const

 private:
  mutable std::mutex mutex_;                   // ✅ mutable OK（逻辑不变，物理变）
};
```

#### 4.4.4 `noexcept`

```cpp
// ✅ 移动构造 / 移动赋值几乎总是 noexcept
Buffer(Buffer&&) noexcept            = default;
Buffer& operator=(Buffer&&) noexcept = default;

// ✅ 析构函数默认 noexcept（C++11 起），无需显式写，但写了也不错
~Buffer() noexcept = default;

// ✅ swap 必须 noexcept
void Swap(Buffer& other) noexcept;

// ✅ 不抛异常的访问器
size_t size() const noexcept;

// ⚠️ 不要在"可能抛出但不确定"的函数上写 noexcept
void Foo() noexcept {
  throw std::runtime_error(...);   // 会直接 std::terminate！
}
```

#### 4.4.5 函数长度

| 长度 | 行动 |
|---|---|
| ≤ 40 行 | OK |
| 41-80 行 | 考虑拆分；若拒绝拆分需注释说明 |
| > 80 行 | 强制拆分 |

**存量代码豁免**，但 Worker 修改存量函数时不要让它变得更长。

### 4.5 格式规范

> 最终以 `.clang-format` 为准（见 §8.3）。本节列出核心条目。

```
缩进：            2 空格，禁止 Tab
行宽：            80 字符（存量豁免，新代码强制）
大括号：          左括号不换行（K&R 风格）
指针/引用：       靠左 → int* p;  const std::string& s;
namespace：      不缩进（namespace 内代码与 namespace 同级）
access 标签：    比类体少缩进 1 格（` public:` 前留 1 空格）
else：            跟在 } 后
空行：            函数之间 1 行；逻辑段落之间 1 行
尾空格：          禁止
文件末行：        必须有换行
```

**具体示例**：

```cpp
namespace tinylib {

class Foo {
 public:            // 注意：前面 1 空格
  Foo();
  ~Foo();

  void Bar();

 private:
  int x_;
};

void Foo::Bar() {
  if (x_ > 0) {
    DoSomething();
  } else {
    DoOther();
  }

  for (const auto& item : items_) {
    Process(item);
  }
}

}  // namespace tinylib   注意：}  // 中间两空格（clang-format 风格）
```

**参数列表过长**时：

```cpp
// ✅ 对齐
Status Connect(const std::string& host,
               uint16_t           port,
               int                timeout_ms,
               ConnectOptions*    opts);

// ✅ 或每行一个参数（缩进 4 空格）
Status Connect(
    const std::string& host,
    uint16_t           port,
    int                timeout_ms,
    ConnectOptions*    opts);
```

### 4.6 错误处理规范

tinylib 遵循 Google 风格：**禁止使用 C++ 异常抛出新错误**。

> 存量代码中的 `throw Exception(...)` 作为兼容层保留，但**新增**错误路径一律用返回值。

#### 4.6.1 错误传递方式

```cpp
// ✅ 方式一：枚举状态
enum class Status {
  kOk,
  kInvalidArgument,
  kTimeout,
  kIoError,
  kOutOfMemory,
  kNotFound,
};

Status Connect(const std::string& host, uint16_t port);

// ✅ 方式二：bool + out-param 错误消息
bool ReadFile(const std::string& path, std::string* content, std::string* err);

// ✅ 方式三：返回 struct（聚合结果与错误）
struct ParseResult {
  bool        ok;
  Url         url;
  std::string error;
};
ParseResult ParseUrl(const std::string& s);

// ❌ 禁止
throw std::runtime_error("...");   // 新代码禁用（存量可保留）
```

#### 4.6.2 断言规范

```cpp
// ✅ 用 assert 检查编程错误（调用者违反契约）
void MemQueue::Push(T item) {
  assert(capacity_ > 0 && "Push called on uninitialized queue");
  ...
}

// ✅ 用 static_assert 检查编译期约束
template <typename T>
class MemQueue {
  static_assert(std::is_trivially_copyable<T>::value,
                "MemQueue requires trivially copyable T");
};

// ❌ 用 assert 检查运行时错误（用户输入、网络失败等）
// 这些必须用返回值处理
assert(socket.Connect(host, port));   // 错误用法！release 版本会被去掉
```

#### 4.6.3 存量异常处理边界

现有代码中 `throw Exception` 作为遗留保留：

```cpp
// 存量代码（保留）
class Logger {
 public:
  void SetOutput(const std::string& path) {
    if (path.empty()) {
      throw LoggerException("path empty");   // 保留
    }
  }
};

// 新代码（强制返回值）
class NewLogger {
 public:
  Status SetOutput(const std::string& path) {
    if (path.empty()) return Status::kInvalidArgument;   // ✅
    ...
  }
};
```

### 4.7 注释规范

#### 4.7.1 头部版权声明（可选）

新文件建议：

```cpp
// Copyright (c) 2026 tinylib authors. All rights reserved.
// Licensed under the MIT License. See LICENSE for details.
```

#### 4.7.2 Doxygen 注释模板

所有**公开**类 / 函数必须有 Doxygen 注释。

```cpp
/**
 * @file tc_logger.h
 * @brief 异步分级日志系统。
 *
 * 特性：
 * - 五级日志（DEBUG/INFO/WARN/ERROR/FATAL）
 * - 异步写入，不阻塞主线程
 * - 按大小 / 时间自动滚动
 *
 * 线程安全：Thread-safe
 */

/**
 * @brief 设置日志输出文件。
 *
 * @param path       日志文件路径。若目录不存在则返回 kIoError。
 * @param max_size   单个日志文件最大字节数；0 表示不滚动。
 * @return kOk 成功；kInvalidArgument 路径为空；kIoError 无法打开。
 *
 * @note 本方法线程安全，可在任意时刻调用。
 * @warning 调用此方法会关闭之前的输出文件并等待刷盘。
 */
Status SetOutput(const std::string& path, size_t max_size = 0);
```

#### 4.7.3 行内注释

```cpp
// 解释"为什么"而非"做了什么"
// ❌ 无价值
i++;  // 递增 i

// ✅ 有价值
// 使用 CAS 而非 mutex，因为此路径每秒调用 ≈1M 次，锁竞争是瓶颈
head_.store((head + 1) & mask_, std::memory_order_release);

// ✅ TODO 必须带负责人和任务 ID
// TODO(TASK-T42, alice): 当 handle count 超过 1000 时切换到跳表实现
```

#### 4.7.4 禁止的注释

- ❌ 被注释掉的代码（直接删除；git 里有历史）
- ❌ GBK 编码的中文（项目内存在历史遗留，新增一律 UTF-8）
- ❌ 签名 / 修改日志（用 git log）
- ❌ 明显的废话（`// 构造函数` 在构造函数上面）

### 4.8 C 风格禁忌

| 反模式 | 替代方案 |
|---|---|
| `malloc` / `free` | `new` / `delete`（仅存量），新代码 `std::make_unique` |
| `strcpy` / `strcat` | `std::string` 或 `snprintf` |
| `sprintf` | `snprintf`（带 size）或 `std::ostringstream` |
| `gets` | **永远禁用**（有缓冲区溢出漏洞） |
| C-style cast `(int)x` | `static_cast` / `reinterpret_cast` / `const_cast` |
| `#define CONST 42` | `constexpr int kConst = 42;` |
| `goto` | 禁用（特殊的前向跳转到清理代码除外；需 TeamLead 评审） |
| `register` 关键字 | 删除（C++17 禁用；存量需修复，见 §6.U5） |
| C 可变参 `va_list` | 变长模板 / `std::initializer_list` |
| `NULL` / `0` 作指针 | `nullptr` |

### 4.9 全局状态与单例

```cpp
// ✅ Meyers Singleton（C++11 起线程安全）
class TimeProvider {
 public:
  static TimeProvider& Instance() {
    static TimeProvider instance;
    return instance;
  }

 private:
  TimeProvider() = default;
  ~TimeProvider() = default;
  TimeProvider(const TimeProvider&)            = delete;
  TimeProvider& operator=(const TimeProvider&) = delete;
};

// ❌ 全局对象有初始化顺序问题
Logger g_logger;   // 其他 TU 的全局对象若 include 并使用，构造顺序未定义

// ❌ 原始指针 + 懒加载（不线程安全）
static Logger* s_logger = nullptr;
Logger* GetLogger() {
  if (!s_logger) s_logger = new Logger();   // 双重检查锁定错误
  return s_logger;
}
```

---

### 4.10 文件名、Namespace 与文件拆分规范（新增）

> 本节是对历史遗留问题的系统性规范，**优先级 P1**，纳入 M2.6 里程碑。
> 所有新建文件必须立即满足；存量文件按 §4.10.4 迁移计划逐步改造。

#### 4.10.1 文件名规范：去除所有历史前缀

**强制规则**：

| 规则 | 说明 | 示例 |
|---|---|---|
| **不允许 `q_` 前缀** | `q_` 是历史遗留，无任何语义 | `tc_thread.h` → `thread.h` 或 `tc_thread.h` |
| **不允许其他无意义前缀** | `taf_`、`qos_`、`rpc_` 等内部代号前缀一律清除 | `taf_common.h` → `common.h` |
| **新文件统一用 `tc_` 前缀**（过渡期）| 过渡期内 `tc_` 是合法前缀；最终目标是无前缀 | `tc_thread.h`，最终目标 `thread.h` |
| **文件名反映功能，不反映项目来源** | 名称应能让新读者一眼看懂文件内容 | `json.h`、`config.h`、`thread_pool.h` |
| **全小写 snake_case** | 无大写，词间下划线分隔 | `thread_pool.h`，❌ `ThreadPool.h` |

**迁移映射表**（存量文件，M2.6 执行）：

| 现文件名 | 目标文件名 | 模块 |
|---|---|---|
| `tc_thread.h` | `tc_thread.h` | concurrent |
| `tc_thread_mutex.h` | `tc_thread_mutex.h` | concurrent |
| `tc_thread_cond.h` | `tc_thread_cond.h` | concurrent |
| `tc_thread_rwlock.h` | `tc_thread_rwlock.h` | concurrent |
| `tc_thread_queue.h` | `tc_thread_queue.h` | concurrent |
| `tc_lock.h` | `tc_lock.h` | concurrent |
| `tc_monitor.h` | `tc_monitor.h` | concurrent |
| `tc_sem_mutex.h` | `tc_sem_mutex.h` | concurrent |
| `tc_squeue.h` | `tc_squeue.h` | concurrent |
| `tc_singleton.h` | `tc_singleton.h` | concurrent |
| `tc_timeout_queue.h` | `tc_timeout_queue.h` | concurrent |
| `tc_exception.h` | `tc_exception.h` | base |
| `tc_autoptr.h` | `tc_autoptr.h` | base |
| `tc_hash_fun.h` | `tc_hash_fun.h` | base |
| `tc_pack.h` | `tc_pack.h` | base |
| `tc_mem_vector.h` | `tc_mem_vector.h` | container |
| `tc_bitmap.h` | `tc_bitmap.h` | container |
| `tc_option.h` | `tc_option.h` | container |
| `tc_consistent_hash.h` | `tc_consistent_hash.h` | container |
| `tc_json.h` | `tc_json.h` | container |
| `tc_base64.h` | `tc_base64.h` | container |
| `tc_mmap.h` | `tc_mmap.h` | io |
| `atomic.h` | `tc_atomic.h` | base |
| `atomic_asm.h` | `tc_atomic_asm.h` | base |
| `tc_loki.h` | `tc_loki.h` | base |

> **执行纪律**：重命名文件时，必须同步更新所有 `#include` 引用，并保留旧文件名的兼容软链接或 `#include` 转发头（`tinylib_thread.h` → `#include "tinylib_thread.h"`），保持向后兼容一个版本。

#### 4.10.2 Namespace 规范：统一使用 `tinylib`

**强制规则**：

```cpp
// ✅ 所有代码必须在 namespace tinylib 内
namespace tinylib {
  class Thread { ... };
  class ThreadPool { ... };
}  // namespace tinylib

// ❌ 禁止的 namespace
namespace taf { ... }          // 历史遗留，全部替换
namespace Taf { ... }          // 同上
namespace q { ... }            // 同上
// 匿名 namespace 仅允许在 .cpp 文件内
```

**检查命令**：

```bash
# 扫描残留的非 tinylib namespace
grep -rn "^namespace " *.h *.cpp | grep -v "namespace tinylib" | grep -v "namespace detail" | grep -v "//"
# 期望输出为空（或仅含 tinylib::detail）
```

**`tinylib::detail` 子命名空间**（可选）：

```cpp
// 内部实现细节，不对外暴露
namespace tinylib {
namespace detail {
  // 实现辅助类，不出现在公开 API 中
  template <typename T> struct TypeTraits { ... };
}  // namespace detail

// 公开 API 照常
class Config { ... };
}  // namespace tinylib
```

#### 4.10.3 单文件行数限制：每文件 ≤ 400 行

**规则**：

| 情况 | 行动 |
|---|---|
| 新建文件 | **强制** ≤ 400 行，超出则必须拆分 |
| 存量文件 > 400 行 | 🚧 标记为待拆分，M2.6 里程碑处理 |
| 存量文件 Worker 修改时 | **禁止让文件变得更长**；若已超 400 行，修改完后在 PR 描述中注明拆分计划 |
| 测试文件 | 同等限制，每个 `TEST_CASE` 约 5-30 行，超过 400 行拆分为 `test_xxx_part1.cpp` |

**拆分策略**：

```
单一大文件 → 按职责拆分
例：tc_http.h (800 行)
  → tc_http_url.h       // Url 解析
  → tc_http_request.h   // HttpRequest
  → tc_http_response.h  // HttpResponse
  → tc_http.h           // 顶层聚合 include（保持向后兼容）
```

**当前超限文件清单**（需纳入 M2.6 拆分计划）：

| 文件 | 当前行数 | 拆分方向 |
|---|:---:|---|
| `tc_logger.h` | ~500 | 拆为 `tc_logger_base.h` + `tc_logger_impl.h` |
| `tc_epoll_server.h` | ~600 | 拆为 `tc_epoll_handler.h` + `tc_epoll_server.h` |
| `tc_http.h` | ~800 | 拆为 `tc_http_url.h` + `tc_http_request.h` + `tc_http_response.h` + `tc_http.h`（聚合） |
| `tc_hashmap.h` | ~400+ | 拆为 `tc_hashmap_node.h` + `tc_hashmap.h` |
| `tc_functor.h` | ~900 | 拆为 `tc_functor_typelist.h` + `tc_functor_impl.h` + `tc_functor.h`（聚合） |
| `tc_config.cpp` | ~615 | 拆为 `tc_config_domain.cpp` + `tc_config.cpp` |
| `tc_des.cpp` | ~518 | 可保留（算法实现，难拆） |
| `tc_hashmap.cpp` | ~750+ | 拆为多个 impl 文件 |

> **注意**：行数统计仅含源代码行，不含空行和注释；但实际 ≤ 400 行的判定以文件总行数（含注释）为准。

#### 4.10.4 迁移计划（M2.6 ✅ 已完成 / M2.7 进行中）

**M2.6 已全部完成**（2026-04-26）：

| Task | 内容 | 状态 |
|---|---|:---:|
| TASK-X6 | 所有 `q_*.h` 重命名为 `tc_*.h`，更新全部 include | ✅ |
| TASK-X7 | 扫描并清除所有非 `tinylib` namespace（含 `taf::`、`q::` 等） | ✅ |
| TASK-X8 | 23 个兼容转发头（`q_*.h`）物理删除，零残留 `#include "q_"` | ✅ |
| TASK-X9 | 兼容转发头已删除（无任何外部引用） | ✅ |

**M2.7 任务清单**（`tc_*` → `tinylib_*` + 测试目录整合）：

| Task | 内容 | 优先级 |
|---|---|:---:|
| TASK-X10 | 所有 `tc_*.h` 重命名为 `tinylib_*.h`，更新全部 `#include` | P1 |
| TASK-X11 | 所有 `tc_*.cpp` 重命名为 `tinylib_*.cpp`，更新 Makefile | P1 |
| TASK-X12 | 根目录 `test_compile.cpp` / `test_functionality.cpp` 迁移至 `tests/smoke/` | P1 |
| TASK-X13 | 更新 Makefile：`TEST_SHIM` 改为 `tests/smoke/` 路径，`smoke` 目标适配 | P1 |
| TASK-X14 | 更新 `include/tinylib/` 聚合头、`install` 目标 | P2 |

**Worker 自检命令**（§4.10 专项）：

```bash
# 1. 禁止新建 q_ 前缀文件
ls *.h | grep "^q_" | grep -v "^q_loki"   # q_loki 是过渡期豁免

# 2. 禁止非 tinylib namespace
grep -rn "^namespace " *.h *.cpp | grep -v "tinylib\|detail\|//"

# 3. 新增文件行数检查
wc -l *.h *.cpp | sort -rn | head -20   # 前20最长，确认无新建文件超400行

# 4. 禁止 taf:: 引用
grep -rn "taf::" *.h *.cpp   # 期望为空
```

---

## §5 C++11 语言与标准库规范

### 5.1 标准版本

- **强制 C++11**：`-std=c++11`
- **不使用** C++14/17/20 特性
- **不依赖** 外部库（Boost / Folly / Abseil / fmtlib）
- **允许依赖** POSIX（`pthread`, `mmap`, `poll`, `socket`）

**测试通过条件**：`g++ -std=c++11` 和 `clang++ -std=c++11` 都能零警告通过。

### 5.2 禁止的特性（即使编译器支持）

| 特性 | 所属标准 | 禁止原因 |
|---|:---:|---|
| `if constexpr` | C++17 | 用 SFINAE 或 tag dispatch 替代 |
| `std::optional` | C++17 | 用指针或自定义 `Option` 替代 |
| `std::variant` | C++17 | 用 tagged union 或多态替代 |
| `std::string_view` | C++17 | 用 `const std::string&` 或 `const char*` + `size_t` |
| `std::filesystem` | C++17 | 用 POSIX `stat` / `opendir` 或项目内 `tc_file` |
| `std::shared_mutex` | C++17 | 已有 `ThreadReadWrite`（§6.C4） |
| Structured bindings | C++17 | 用 `std::tie` 或命名成员访问 |
| `inline` 变量 | C++17 | 用 `.cpp` 中的 `static` 变量 |
| 协程 | C++20 | 项目非目标 |
| Concepts | C++20 | 用 `static_assert` + type traits 替代 |

### 5.3 优先使用 C++11 标准库（替代自研）

**核心原则**：能用 `<atomic>` / `<thread>` / `<mutex>` / `<chrono>` 就不要自己写原子 / 线程 / 锁 / 时间封装。

> 存量代码中有大量自研封装（`tc_thread.h`、`atomic.h`、`tc_thread_mutex.h` 等）。**新代码**一律用标准库。**存量代码**在 M2.5 里程碑中逐步替换。

#### 5.3.1 替换映射表（强制）

| 自研 | C++11 替代 | 迁移优先级 | 对应里程碑 |
|---|---|:---:|---|
| `atomic.h` `tinylib::Atomic` | `std::atomic<int>` | P1 | M2.5 |
| `atomic_asm.h` 内嵌汇编 | `std::atomic_flag`, `std::atomic<T>` | P1 | M2.5 |
| `tc_thread.h` `Thread` | `std::thread`（短期保留 `Thread` 作兼容层） | P1 | M2.5 |
| `tc_thread_mutex.h` `ThreadMutex` | `std::mutex` | P1 | M2.5 |
| `tc_thread_mutex.h` `ThreadRecMutex` | `std::recursive_mutex` | P1 | M2.5 |
| `tc_thread_cond.h` `ThreadCond` | `std::condition_variable` | P1 | M2.5 |
| `tc_lock.h` `LockT<Mutex>` | `std::lock_guard<Mutex>` | P2 | M2.5 |
| `tc_lock.h` `TryLockT<Mutex>` | `std::unique_lock<Mutex>` + `try_lock` | P2 | M2.5 |
| `tc_thread_rwlock.h` `ThreadReadWrite` | 保留（C++11 无 shared_mutex） | — | — |
| `tc_autoptr.h` `AutoPtr<T>` | 视情况：共享所有权用 `std::shared_ptr`；独占用 `std::unique_ptr` | P2 | M3.1 |
| `tc_timeout_queue.h` | 保留（业务特化） | — | — |
| 自研时间 (`gettimeofday` 包装) | `std::chrono::steady_clock`（新代码） | P2 | M2.5 |
| `tc_functor.h` `Functor<R, TL>` | `std::function<R(Args...)>`（逐步） | P3 | M3.2 |
| `tc_functor.h` 内部 `std::auto_ptr` | `std::unique_ptr` | P0 | M2.5 |

#### 5.3.2 迁移策略（重要）

**不是一次性替换**，而是分三阶段：

```
阶段 A：把 Q_XXX 作为 XXX 的兼容别名保留（已完成 Phase 2.2a）
阶段 B：内部实现用 std::XXX，对外仍暴露 XXX（M2.5 目标）
阶段 C：文档标注 XXX 为"已弃用，请使用 std::XXX"（v1.0 后）
```

**重要**：M2.5 替换时，必须保证 `Q_ThreadMutex` / `ThreadMutex` 别名仍然可用，存量调用者零改动。

#### 5.3.3 C++11 标准库特性使用指南

**智能指针**：

```cpp
// ✅ 独占所有权
std::unique_ptr<Foo> p(new Foo);              // C++11 无 make_unique（C++14 才有）
// C++11 兼容 make_unique 实现（可放 base/）：
template <typename T, typename... Args>
std::unique_ptr<T> MakeUnique(Args&&... args) {
  return std::unique_ptr<T>(new T(std::forward<Args>(args)...));
}

// ✅ 共享所有权
auto p = std::make_shared<Foo>(42);

// ❌ 禁止
std::auto_ptr<Foo> p(new Foo);                // C++11 已弃用
```

**原子**：

```cpp
// ✅
std::atomic<int> counter{0};
counter.fetch_add(1, std::memory_order_relaxed);
int v = counter.load(std::memory_order_acquire);
counter.store(v + 1, std::memory_order_release);

std::atomic_flag flag = ATOMIC_FLAG_INIT;
while (flag.test_and_set(std::memory_order_acquire)) {
  // spin
}
flag.clear(std::memory_order_release);

// ❌ 不要自己写汇编
__asm__ __volatile__ ("lock incl %0" ...);
```

**时间**：

```cpp
// ✅ 新代码用 chrono
#include <chrono>
auto start = std::chrono::steady_clock::now();
DoWork();
auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
    std::chrono::steady_clock::now() - start);
std::cout << elapsed.count() << "us\n";

// ⚠️ 存量代码保留 gettimeofday
struct timeval tv;
gettimeofday(&tv, nullptr);
```

**线程**：

```cpp
// ✅ 新代码
std::thread t([](){ DoWork(); });
t.join();

// ⚠️ 存量 Thread 类保留作兼容层，M2.5 后内部用 std::thread 实现
```

**函数对象**：

```cpp
// ✅ 新代码用 std::function + lambda
std::function<void(int)> handler = [](int x){ std::cout << x; };
handler(42);

// ⚠️ Functor<R, TL> 用于模板元编程场景，可保留，但:
//    - 不要在新代码中使用
//    - 内部的 std::auto_ptr 必须替换为 std::unique_ptr（P0）
```

**容器与算法**：

```cpp
// ✅ 一律用 std::
std::vector<int> v;
std::unordered_map<std::string, int> m;
std::deque<Task> q;

// 算法：避免手写循环
std::sort(v.begin(), v.end());
auto it = std::find_if(v.begin(), v.end(), [](int x){ return x > 10; });

// ❌ 不要自己写 vector / hash map（除非是 shm 特化）
```

### 5.4 C++11 特性规范用法

#### 5.4.1 `auto`

```cpp
// ✅ 推荐使用
auto it = m.find(key);                            // 避免冗长的 iterator 类型
auto pool = std::make_shared<ThreadPool>(4);      // 构造器已说明类型
auto lambda = [](int x){ return x * 2; };         // lambda 无法拼写类型

// ❌ 滥用降低可读性
auto x = GetValue();    // 返回类型是 int? int64_t? double? 读者不知道
```

**规则**：当右侧是 `new T` / `make_unique<T>` / `make_shared<T>` / 构造 `T{...}` 时用 `auto`；当右侧是任意函数调用时**明确写类型**。

#### 5.4.2 范围 for

```cpp
// ✅
for (const auto& item : items) { ... }    // 只读
for (auto& item : items) { item.x = 0; }  // 修改
for (auto item : items) { ... }           // 仅当 item 是 POD 或要拷贝

// ❌ 传统迭代器（除非需要 it 本身）
for (auto it = items.begin(); it != items.end(); ++it) { ... }
```

#### 5.4.3 Lambda

```cpp
// ✅ 明确捕获
[x, &y](int n){ return x + y + n; }

// ❌ 避免捕获全部（隐藏依赖，生命周期风险）
[=]{ ... }   // 除非本地简单调用
[&]{ ... }   // 仅在 lambda 不逃逸当前作用域时

// ⚠️ 长 lambda 拆分为命名函数
auto handler = [very, long, capture, list](...) {
  // 超过 15 行
};
```

#### 5.4.4 右值引用与移动

```cpp
// ✅ 接收可能移动的参数：值传递 + std::move
void SetName(std::string name) {
  name_ = std::move(name);
}

// ✅ 完美转发（模板）
template <typename Func>
void Post(Func&& task) {
  tasks_.push_back(std::forward<Func>(task));
}

// ❌ 错误：对参数使用 std::move 后又读它
void Bad(std::string s) {
  name_ = std::move(s);
  size_ = s.size();   // UB：s 已被移走
}
```

#### 5.4.5 `enum class`

```cpp
// ✅ 一律用 enum class + 明确底层类型
enum class Status : uint8_t {
  kOk              = 0,
  kInvalidArgument = 1,
  kTimeout         = 2,
};

// ❌ 传统 enum（隐式转为 int、污染外层命名空间）
enum Status { OK, INVALID, TIMEOUT };
```

#### 5.4.6 统一初始化

```cpp
// ✅ 首选
std::vector<int> v = {1, 2, 3};
std::map<std::string, int> m = {{"a", 1}, {"b", 2}};
Rectangle r{0, 0, 100, 50};

// ⚠️ 注意 {} 与 () 的差异
std::vector<int> v1(10);      // 10 个 0
std::vector<int> v2{10};      // 1 个值为 10 的元素
```

#### 5.4.7 `static_assert`

```cpp
template <typename T, size_t N>
class RingBuffer {
  static_assert((N & (N - 1)) == 0, "N must be a power of 2");
  static_assert(std::is_trivially_copyable<T>::value,
                "T must be trivially copyable");
};
```

#### 5.4.8 类型别名（`using` 优先于 `typedef`）

```cpp
// ✅
using Callback = std::function<void(int)>;
template <typename T> using Ptr = std::shared_ptr<T>;

// ❌ C 风格
typedef std::function<void(int)> Callback;
```

### 5.5 禁止的 C 风格

见 §4.8。**额外补充**：

| 反模式 | 替代 |
|---|---|
| `scanf` | `std::istringstream` |
| `atoi` / `atol` / `atof` | `std::strtol` / `std::stoi`（检查 errno） |
| `rand()` / `srand()` | `std::mt19937` + `std::uniform_int_distribution` |
| `memcpy` 到非 POD | `std::copy` 或赋值 |
| `memcmp` 到非 POD | `operator==` |
| 全局变量 | 函数局部 `static`（Meyers Singleton） |

### 5.6 编译警告对策（当前存量）

构建时允许的 pre-existing 警告，**本次重构不要引入新的**：

| 警告 | 文件 | 计划 |
|---|---|---|
| `reinterpret_cast` 函数指针类型不兼容 | `q_thread.h:181` | M2.5：迁移到 `std::thread` 后自然消失 |
| `register` 关键字已弃用 | `tc_des.cpp` | §6.U5 删除 |
| `syscall(SYS_gettid)` macOS 弃用 | `tc_logger.h:451` | §6.U3 条件编译 |
| `std::auto_ptr` 弃用 | `tc_functor.h:624` | §6.U7 替换为 `std::unique_ptr` |
| `struct` vs `class` 前置声明不一致 | `tc_dyn_object.h:24`, `tc_epoll_server.h:181` | §6.U8 统一前置声明 |

### 5.7 异常与 RTTI

```bash
# 编译选项
-fexceptions    # 允许（存量异常类需要）
-frtti          # 允许（type_info 在 loki::TypeList 中使用）
```

**项目策略**：允许但不鼓励异常；允许但不鼓励 RTTI。新代码避免两者。

---

## §6 按文件重构手册（Worker 查阅入口）

> 这一章是 Worker 的主要工作区。每个文件条目遵循**固定格式**：
> - **ID**：编号（`§6.<层>.N`，如 `§6.B1`、`§6.U2`）
> - **Task Card**：推荐的单张 Task Card 范围
> - **当前状态**：存量状况描述
> - **目标**：重构后应达到的状态
> - **清单**：具体改动步骤
> - **规范引用**：§4 / §5 中必读的章节
> - **测试**：链接到 §7 对应的测试模板
> - **风险 / 陷阱**：需要特别注意的坑

### 6.0 通用 Q_ 命名清除规则（所有文件共用）

> 本项目所有文件都需要经历 Q_ 命名清除。规则统一如下，后续各文件条目不再重复。

**标准流程**（对每个 `class Q_XXX`）：

1. 在 `.h` 中重命名 `class Q_XXX { ... }` → `class XXX { ... }`
2. 在 `.h` 末尾（`} // namespace tinylib` 之前）添加兼容别名
3. 在所有 `.cpp` / 其他 `.h` 中，将 `Q_XXX` → `XXX`
4. 保留兼容别名允许用户继续用 `Q_XXX`

**兼容别名格式**（**关键，避免踩坑**）：

```cpp
// A. 非模板类 — 简单别名
using Q_XXX = XXX;

// B. 模板类 — alias template（必须重复模板参数列表）
template <typename T> using Q_XXX = XXX<T>;
template <typename T, typename U> using Q_XXX = XXX<T, U>;
template <typename... Args> using Q_XXX = XXX<Args...>;  // 可变参数

// C. 嵌套类（如 Page::Span）— 在外层类定义完成后别名
using Q_Span = Page::Span;

// D. 异常类（下划线 → Exception 后缀）
// Q_Http_Exception → HttpException
using Q_Http_Exception = HttpException;
```

**禁区**（从历史踩坑中总结）：

| ❌ 错误 | ✅ 正确 | 说明 |
|---|---|---|
| `using XXX = XXX;` | `using Q_XXX = XXX;` | 自引用别名报错 |
| `template <...> using XXX = XXX<...>;` | `template <...> using Q_XXX = XXX<...>;` | 自引用模板别名报错 |
| `using Q_XXX = XXX;` 当 `XXX` 是模板类 | `template <T...> using Q_XXX = XXX<T...>;` | 缺模板参数 |
| 别名放在不定义该类的头文件 | 别名必须放在定义该类的头文件 | 重复定义 |
| 别名出现在 `#endif` 外 | 别名在 `} // namespace tinylib` 之前 | 不在命名空间内 |

**Worker 自检**：

```bash
# 在每个 .h 的兼容别名块后，跑这个命令确认别名可编译
make clean && make 2>&1 | grep -E "error:|redefinition|self-reference"
# 期望输出为空
```

---

### §6.B  base 模块

#### §6.B1 `tc_exception.h` — Exception 基类

**Task Card**: `TASK-B1`，粒度：XS

**当前状态**：
- `class Exception` 已就位（Q_ 清除已完成，见附录 A）
- 可能还有历史 GBK 注释

**目标**：
- 类定义完全符合 §4.3 模板
- 注释改为英文或 UTF-8 中文
- 确保 `what()` 返回值为 `const char*`，符合 `std::exception` 接口

**清单**：
1. Review 类的六大函数声明完整性
2. 用 `grep -P '[\xa1-\xff]{2}'` 扫描 GBK 注释，改为 UTF-8 或英文
3. 确保异常子类（`HttpException` 等）都继承 `Exception` 且复用基类构造

**规范引用**：§4.3 / §4.7 / §5.4.1

**测试**：§7.B1

**风险**：`std::exception::what()` 签名是 `const char*`，不要改成 `std::string`。

---

#### §6.B2 `tc_autoptr.h` — 侵入式智能指针

**Task Card**: `TASK-B2`，粒度：S

**当前状态**：
- 类 `AutoPtr<T>` / `HandleBase` / `HandleBaseT<Atomic>` 已完成 Q_ 清除
- 文件末尾已有兼容别名
- 内部使用自研 `Atomic`

**目标**：
- 不替换为 `std::shared_ptr`（侵入式设计有特殊用途）
- 把 `Atomic` → `std::atomic<int>` 过渡（M2.5 再做）
- 本次仅补齐注释 + 单元测试

**清单**：
1. 给 `AutoPtr<T>` 增加完整 Doxygen 注释
2. 确认六大函数签名齐全
3. 编写单元测试（§7.B2）

**规范引用**：§4.3 / §4.7

**测试**：§7.B2

**风险**：模板别名必须重复模板参数（见 §6.0 格式 B）。

---

#### §6.B3 `tc_hash_fun.h` — 哈希函数集合

**Task Card**: `TASK-B3`，粒度：XS

**当前状态**：单文件工具，行为正确

**目标**：
- 审查：优先使用 `std::hash<T>` 替代自研
- 保留 `MagicStringHash` 等特化（高性能场景）

**清单**：
1. 扫描使用方，看哪些地方在调用 `q_hash_fun` 中的通用 hash
2. 若标准 `std::hash<T>` 可替代，在调用处切换；保留 `tc_hash_fun.h` 作兼容
3. 添加 Doxygen 注释说明每个 hash 的特性（分布、速度）

**规范引用**：§5.3.3

**测试**：§7.B3

**风险**：Hash 的具体数值可能被序列化到 shm，变更会破坏兼容性。**M2.5 前不要替换 `MagicStringHash`**。

---

#### §6.B4 `tc_pack.h` — 二进制序列化

**Task Card**: `TASK-B4`，粒度：XS

**当前状态**：
- `PackIn` / `PackOut` 已就位（Q_ 清除完成）
- 用 `#pragma once`，不要再有 `#endif`

**目标**：
- 补齐接口注释（特别是 wire format）
- 增加单元测试

**清单**：
1. 在文件头部保留 wire format 注释（现有的已写了，review 一次）
2. 编写单元测试：往返序列化各种长度的字符串，包括 0 字节、大尺寸

**规范引用**：§4.7

**测试**：§7.B4

**风险**：Wire format 一旦稳定不可破坏兼容；**禁止修改**已有字节顺序或长度编码。

---

#### §6.B5 `tc_atomic.h` / `tc_atomic_asm.h` — 自研原子

**Task Card**: `TASK-B5`（本里程碑暂不启动，预占位）

**当前状态**：项目内还有 `tinylib::Atomic` 和内嵌汇编

**目标**（M2.5）：
- 逐步用 `std::atomic<int>` 替换
- 保留 `class Atomic` 作为兼容 typedef：`using Atomic = std::atomic<int>;`

**清单**：
1. 列出所有使用 `Atomic` 的文件
2. 确认 `Atomic` 语义（默认内存序？是否 strict volatile？）
3. 编写兼容层
4. 分批迁移

**规范引用**：§5.3.1

**测试**：§7.B5

**风险**：默认内存序可能与现有代码期望不同；需仔细验证。

---

### §6.U  util 模块

#### §6.U1 `tc_common.h` / `tc_common.cpp` — 通用工具

**Task Card**: `TASK-U1`，粒度：M

**当前状态**：
- `class Common` 已就位
- 方法名为 PascalCase（`Trim`, `ToString`, `Lower`, `Upper` 等）
- 自引用别名已清除

**目标**：
- 补齐 Doxygen 注释
- 审查是否用了 `sprintf` / `atoi` 等不安全 C 函数
- 所有 const 方法加 `const noexcept`（若不抛异常）

**清单**：
1. 列出所有公开方法（`grep "^  static\|^  [A-Z]"` on `tc_common.h`）
2. 逐个审查：线程安全？const？可否 noexcept？
3. 使用 `std::to_string` 替代 `snprintf`（若当前用了）
4. 字符串 split 若有多个变体，统一用 out-param 版本

**规范引用**：§4.4 / §5.5

**测试**：§7.U1（覆盖至少：`Trim`, `ToString`, `Lower`, `Upper`, `Split`, `Tolower`）

**风险**：存量的 API 名称不能改（如 `Trim` 改成 `trim` 会破坏调用者）。

---

#### §6.U2 `tc_timeprovider.h` / `tc_timeprovider.cpp` — 时间源

**Task Card**: `TASK-U2`，粒度：S

**当前状态**：
- `class TimeProvider` 已就位
- 存在 `Q_NOW` / `Q_NOW_MS` 宏（见 `§3.4 D01`）

**目标**：
- `Q_NOW` → `kNow`（constexpr） / 或替换为函数调用
- `Q_NOW_MS` → `kNowMs`
- 保留宏的兼容别名

**清单**：
1. `grep "Q_NOW\|Q_NOW_MS" *.h *.cpp` 找出所有引用
2. 在 `tc_timeprovider.h` 提供新名称
3. 旧宏改为 `#define Q_NOW kNow`（或函数调用）
4. 逐个替换调用点

**规范引用**：§4.2.1 常量命名

**测试**：§7.U2

**风险**：宏的可见性与类型（`Q_NOW` 很可能是 `gettimeofday` 结果），替换时保证返回类型一致。

---

#### §6.U3 `tc_logger.h` / `tc_logger.cpp` — 异步日志

**Task Card**: `TASK-U3`，粒度：L（必须拆成 3 个子 card）

**当前状态**：
- 已完成 Q_ 清除（`Q_Logger` → `Logger` 等 13 项）
- macOS 上 `syscall(SYS_gettid)` 弃用警告

**目标**：
- 跨平台 tid 获取
- 清理 6 个已删除的自引用别名（已完成）
- 线程安全文档化

**子 Task Card**：

**`TASK-U3.1` — 跨平台 tid**
- `tc_logger.h:451` 的 `syscall(SYS_gettid)`：
  - Linux：保持 `syscall(SYS_gettid)`
  - macOS：改用 `pthread_threadid_np(NULL, &tid)`
  - 通过宏 `TINYLIB_GETTID()` 抽象

**`TASK-U3.2` — 日志级别 enum class**
- 存量可能用 `enum` 或 `int`；改为 `enum class LogLevel : uint8_t { kDebug, kInfo, kWarn, kError, kFatal }`
- 保留旧枚举名作兼容

**`TASK-U3.3` — 测试**
- 见 §7.U3

**规范引用**：§5.4.5 / §4.4.4

**测试**：§7.U3

**风险**：日志是核心组件，所有模块都用；任何 API 变更必须提供兼容别名。

---

#### §6.U4 `tc_md5.h` / `tc_md5.cpp` — MD5 哈希

**Task Card**: `TASK-U4`，粒度：S

**目标**：
- `class Md5` 已就位（Q_ 清除完成）
- 补测试，覆盖标准测试向量（RFC 1321）

**规范引用**：§4.3 / §4.7

**测试**：§7.U4（RFC 1321 附录 A.5 的测试向量）

**风险**：MD5 已不推荐用于安全场景；在 Doxygen 注释中明确标注"仅用于非安全场景的完整性校验"。

---

#### §6.U5 `tc_des.h` / `tc_des.cpp` — DES 加密

**Task Card**: `TASK-U5`，粒度：M

**当前状态**：
- `register` 关键字弃用警告
- 算法实现陈旧

**目标**：
- 删除所有 `register` 关键字（16 处警告，见 `tc_des.cpp:175,176,248,250,265,272`）
- 添加 Doxygen 警告："DES 已不安全，仅用于兼容遗留协议"
- 补齐测试（FIPS PUB 46-3 标准向量）

**清单**：
1. `sed -i '' 's/\bregister //g' tc_des.cpp`
2. 重新编译确认零警告
3. 写测试用例：至少 2 组官方测试向量（encrypt + decrypt 对称性）

**规范引用**：§4.8

**测试**：§7.U5

**风险**：替换 `register` 是纯语法清理，**不会**影响语义；但务必保留算法正确性，测试为准。

---

#### §6.U6 `tc_config.h` / `tc_config.cpp` — 配置解析

**Task Card**: `TASK-U6`，粒度：M

**当前状态**：`class Config` 已就位

**目标**：
- 审查错误处理：解析失败是返回 `Status` 还是抛异常
- 替换内部字符串处理为 `<algorithm>` + `std::string` 方法
- 补测试

**清单**：
1. 列出所有公开方法
2. 错误路径：若用了 `throw`，评估是否能改为返回值；存量保留，新路径一律返回值
3. 补测试：INI / properties 各种格式 + 空文件 + 非法行

**规范引用**：§4.6

**测试**：§7.U6

**风险**：配置是业务入口，兼容性关键；**不得修改解析语义**。

---

#### §6.U7 `tc_functor.h` — 类型擦除函数对象

**Task Card**: `TASK-U7`，粒度：M（高风险）

**当前状态**：
- Q_ 清除已完成：`Functor` / `FunctorImp` / `FunctorHandler` / `FunctorWrapper` / `FunctorWrapperInterface` / `MemFunHandler`
- 兼容别名已修复（见附录 A）
- **核心问题**：内部使用 `std::auto_ptr`（C++17 移除）

**目标**：
- 将 `std::auto_ptr<Impl>` 替换为 `std::unique_ptr<Impl>`
- 同步调整所有使用点（主要是 `Functor` 的构造 / 赋值）
- 保持公开 API 不变

**清单**：
1. 定位 `std::auto_ptr` 出现位置：`grep -n "auto_ptr" tc_functor.h`（已知在 L555、L624）
2. 替换为 `std::unique_ptr`
3. `operator=` 中 `functor._spImpl->clone()` 仍然有效（clone() 返回原始指针，`unique_ptr` 可接管）
4. 构造函数 / 移动构造 / 移动赋值：确保 `unique_ptr` 正确转移
5. 编译验证：**必须**测试所有依赖 Functor 的组件（logger / hashmap / epoll_server 等）

**规范引用**：§5.3.3

**测试**：§7.U7

**风险**：**极高**。Functor 被广泛使用。任何行为变化都会扩散。
- 具体陷阱：`std::auto_ptr` 的拷贝**转移所有权**；`std::unique_ptr` **禁止拷贝**。若存量代码依赖这种"隐式转移"，需改为显式 `std::move`。
- 降低风险：替换前先跑所有现有测试；替换后再跑一遍对比。

---

#### §6.U8 `tc_dyn_object.h` / `tc_dyn_object.cpp` — 动态对象

**Task Card**: `TASK-U8`，粒度：S

**当前状态**：
- `class DynObject` 待 Q_ 清除
- 有 `struct` vs `class` 前置声明不一致警告（`tc_dyn_object.h:24,11`）

**目标**：
- Q_ 清除
- 前置声明与定义一致（统一用 `struct` 或 `class`）

**清单**：
1. 第 11 行 `class RuntimeClass;` 改为 `struct RuntimeClass;`（与第 24 行定义一致）
2. Q_ 清除按 §6.0 规则

**规范引用**：§4.1

**测试**：§7.U8

**风险**：低。`struct` 与 `class` 仅在默认访问权限上不同；前置声明保持一致即可。

---

#### §6.U9 `tc_parsepara.h` / `tc_parsepara.cpp` — 参数解析

**Task Card**: `TASK-U9`，粒度：S

**当前状态**：`class ParsePara` 待 Q_ 清除

**目标**：Q_ 清除 + 基本测试

**规范引用**：§4.4

**测试**：§7.U9

---

### §6.C  concurrent 模块

#### §6.C1 `tc_thread.h` — Thread / Runnable / ThreadControl

**Task Card**: `TASK-C1`，粒度：M

**当前状态**：
- 待 Q_ 清除：`Q_Thread`、`Q_Runnable`、`Q_ThreadControl`、`Q_ThreadControl_Exception`
- `reinterpret_cast<void* (*)(void*)>(&ThreadEntry)` 警告（`q_thread.h:181`）

**目标**：
- Q_ 清除按 §6.0
- **不替换 pthread 为 std::thread**（保留为兼容层；M3.1 再做）
- 修复 `reinterpret_cast` 警告

**清单**：
1. Q_ 清除（4 项）
2. 修复 `reinterpret_cast`：改为静态 C 风格入口函数
```cpp
// 旧
pthread_create(&thread_id_, nullptr,
               reinterpret_cast<void* (*)(void*)>(&ThreadEntry),
               this);

// 新：静态 C 兼容的 trampoline
static void* ThreadEntryCompat(void* arg) {
  ThreadEntry(static_cast<Thread*>(arg));
  return nullptr;
}
pthread_create(&thread_id_, nullptr, &ThreadEntryCompat, this);
```

**规范引用**：§4.8 / §5.3

**测试**：§7.C1

**风险**：改 `pthread_create` 的入口签名不会改变运行时行为，但仔细测试 `Join` / `Detach`。

---

#### §6.C2 `tc_thread_mutex.h` — ThreadMutex / ThreadRecMutex

**Task Card**: `TASK-C2`，粒度：S

**当前状态**：`Q_ThreadMutex` / `Q_ThreadRecMutex` 待 Q_ 清除

**目标**：Q_ 清除 + 内部实现暂保留 pthread（M2.5 再换 `std::mutex`）

**规范引用**：§5.3.1

**测试**：§7.C2

---

#### §6.C3 `tc_thread_cond.h` — ThreadCond

**Task Card**: `TASK-C3`，粒度：XS

**清单**：
1. Q_ 清除（已完成自引用别名删除）
2. 补 Doxygen + 测试

**测试**：§7.C3

---

#### §6.C4 `tc_thread_rwlock.h` — ThreadReadWrite

**Task Card**: `TASK-C4`，粒度：S

**目标**：Q_ 清除 + 测试
**注意**：C++11 无 `std::shared_mutex`，本类必须保留 pthread 实现

**测试**：§7.C4

---

#### §6.C5 `tc_lock.h` — LockT / ReadLockT / WriteLockT / TryLockT / EmptyMutex

**Task Card**: `TASK-C5`，粒度：S

**目标**：Q_ 清除（5 项已完成）+ 测试 + 注释

**测试**：§7.C5

---

#### §6.C6 `tc_monitor.h` — Monitor 模式

**Task Card**: `TASK-C6`，粒度：S

**目标**：Q_ 清除 + 测试

**测试**：§7.C6

---

#### §6.C7 `tc_sem_mutex.h` — 信号量互斥

**Task Card**: `TASK-C7`，粒度：S

**目标**：Q_ 清除 + 跨平台审查（System V IPC vs POSIX semaphores）

**测试**：§7.C7

**风险**：System V IPC 在 macOS 上行为与 Linux 略有不同；测试时注意。

---

#### §6.C8 `tc_squeue.h` — SPSC 无锁队列

**Task Card**: `TASK-C8`，粒度：M

**目标**：
- Q_ 清除
- 审查原子操作语义：`std::atomic` memory_order 应明确
- 添加 stress test（100 万次 push/pop）

**测试**：§7.C8

**风险**：无锁数据结构一旦出错难以复现；stress test 是唯一保障。

---

#### §6.C9 `tc_thread_queue.h` — 加锁队列

**Task Card**: `TASK-C9`，粒度：S

**目标**：Q_ 清除 + 测试

**测试**：§7.C9

---

#### §6.C10 `tc_singleton.h` — 单例

**Task Card**: `TASK-C10`，粒度：XS

**目标**：
- Q_ 清除
- 若实现是 Meyers Singleton（C++11 后线程安全），检查一下就行
- 若是双重检查锁定（DCLP），替换为 Meyers 或 `std::call_once`

**测试**：§7.C10

---

#### §6.C11 `tc_timeout_queue.h` — 超时队列

**Task Card**: `TASK-C11`，粒度：S

**目标**：Q_ 清除 + 测试

**测试**：§7.C11

---

#### §6.C12 `tc_thread_pool.h` / `tc_thread_pool.cpp` — 线程池

**Task Card**: `TASK-C12`，粒度：M

**当前状态**：`Q_ThreadPool` / `Q_ThreadPool_Exception` 待 Q_ 清除

**目标**：
- Q_ 清除
- `FunctorWrapperInterface` 兼容别名已修复
- 补测试：并发提交任务、优雅关停、任务队列压力

**测试**：§7.C12

**风险**：ThreadPool 是集成测试重点；覆盖率应 ≥ 85%。

---

### §6.CN  container 模块

#### §6.CN1 `tc_mem_chunk.h` / `tc_mem_chunk.cpp` — 定长内存池

**Task Card**: `TASK-CN1`，粒度：M

**当前状态**：
- Q_ 清除已完成（3 个类）
- `using namespace std` 已清除
- 兼容别名已就位

**目标**：补测试 + Doxygen

**测试**：§7.CN1

---

#### §6.CN2 `tc_malloc_chunk.h` / `tc_malloc_chunk.cpp` — 堆分配器

**Task Card**: `TASK-CN2`，粒度：M

**当前状态**：
- Q_ 清除已完成（5 个类 + 嵌套 `Page::Span`）
- 兼容别名已就位

**目标**：补测试（分配 / 释放 / 碎片 / stress） + Doxygen

**测试**：§7.CN2

---

#### §6.CN3 `tc_mem_queue.h` / `tc_mem_queue.cpp` — 内存队列

**Task Card**: `TASK-CN3`，粒度：S

**当前状态**：`class MemQueue` 已就位，自引用别名已删除

**目标**：
- 补测试
- 确认线程安全性文档

**测试**：§7.CN3

---

#### §6.CN4 `tc_mem_vector.h` — 固定容量向量

**Task Card**: `TASK-CN4`，粒度：S

**当前状态**：`MemVector<T>` + `Q_MemVector<T>` 兼容别名就位

**目标**：补测试 + Doxygen

**测试**：§7.CN4

---

#### §6.CN5 `tc_bitmap.h` — 位图

**Task Card**: `TASK-CN5`，粒度：S

**目标**：Q_ 清除 + 测试

**测试**：§7.CN5

---

#### §6.CN6 `tc_option.h` — Option 参数解析

**Task Card**: `TASK-CN6`，粒度：S

**目标**：Q_ 清除 + 测试

**测试**：§7.CN6

---

#### §6.CN7 `tc_consistent_hash.h` — 一致性哈希

**Task Card**: `TASK-CN7`，粒度：S

**目标**：Q_ 清除 + 测试

**测试**：§7.CN7

---

#### §6.CN8 `tc_json.h` — JSON 解析

**Task Card**: `TASK-CN8`，粒度：M

**目标**：Q_ 清除（`Q_Json`、`Q_Json_Exception`）+ 测试

**测试**：§7.CN8

**风险**：JSON 解析器测试覆盖要广，包括：嵌套对象、数组、转义字符、Unicode、非法输入。

---

#### §6.CN9 `tc_base64.h` — Base64 编解码

**Task Card**: `TASK-CN9`，粒度：S

**目标**：Q_ 清除 + 测试（RFC 4648 标准向量）

**测试**：§7.CN9

---

#### §6.CN10 `tc_hashmap.h` / `tc_hashmap.cpp` — 共享内存哈希表

**Task Card**: `TASK-CN10`，粒度：L（拆分）

**当前状态**：
- Q_ 清除已完成（`HashMap` / `HashMapException`）
- 自引用 / 缺模板参数别名已删除
- `unused label 'begin'` 警告（`tc_hashmap.cpp:725,746`）

**子 Task Card**：

**`TASK-CN10.1` — 清理 `goto` / unused labels**
- `tc_hashmap.cpp:725,746` 的 `begin:` 标签未使用
- 审查 `goto begin` 的必要性，可能是为了重试循环；改为 `for`/`while` + `continue`

**`TASK-CN10.2` — 补测试**
- 插入 / 查找 / 删除 / 满员处理 / 迭代器

**测试**：§7.CN10

**风险**：shm hashmap 涉及 wire format，**禁止修改序列化布局**。

---

#### §6.CN11 `tc_hashmap_compact.h` / `tc_hashmap_compact.cpp`

**Task Card**: `TASK-CN11`，粒度：L

**当前状态**：Q_ 清除已完成；缺模板参数别名已删除

**目标**：补测试 + 性能 benchmark 对比 `std::unordered_map`

**测试**：§7.CN11

---

#### §6.CN12 `tc_multi_hashmap.h` / `tc_multi_hashmap.cpp`

**Task Card**: `TASK-CN12`，粒度：L

**当前状态**：Q_ 清除已完成

**目标**：补测试

**测试**：§7.CN12

---

#### §6.CN13 `tc_rbtree.h` / `tc_rbtree.cpp` — 红黑树

**Task Card**: `TASK-CN13`，粒度：L

**当前状态**：Q_ 清除已完成

**目标**：
- 补测试（插入 / 删除 / 旋转 / 中序遍历验证有序）
- 对比 `std::map` benchmark

**测试**：§7.CN13

---

### §6.IO  io 模块

#### §6.IO1 `tc_file.h` / `tc_file.cpp` — 文件 I/O

**Task Card**: `TASK-IO1`，粒度：M

**当前状态**：
- `class File` + `FileException` 已 Q_ 清除
- macOS `_NSGetExecutablePath` 已跨平台

**目标**：
- 补测试
- 审查错误处理：存量抛异常保留；新增 API 用返回值
- 大文件读取 API：`ReadFile(path, content)` 限制在 100MB，超过返回错误码

**测试**：§7.IO1

**风险**：文件路径编码问题（UTF-8）；Windows 路径分隔符我们不支持，文档中说明只支持 POSIX 风格。

---

#### §6.IO2 `tc_file_mutex.h` / `tc_file_mutex.cpp` — 文件锁

**Task Card**: `TASK-IO2`，粒度：S

**当前状态**：`FileMutex` 待 Q_ 清除

**目标**：Q_ 清除 + 测试（包括并发竞争）

**测试**：§7.IO2

---

#### §6.IO3 `tc_mmap.h` — 内存映射

**Task Card**: `TASK-IO3`，粒度：S

**目标**：Q_ 清除（`Q_MMap`） + 测试

**测试**：§7.IO3

---

#### §6.IO4 `tc_shm.h` / `tc_shm.cpp` — 共享内存

**Task Card**: `TASK-IO4`，粒度：S

**当前状态**：
- `Shm` / `ShmException` 已 Q_ 清除
- 自引用别名已清理

**目标**：
- 补测试（create / attach / detach / destroy）
- Linux / macOS 差异化测试

**测试**：§7.IO4

---

#### §6.IO5 `tc_fifo.h` / `tc_fifo.cpp` — 命名管道

**Task Card**: `TASK-IO5`，粒度：S

**目标**：Q_ 清除 + 测试

**测试**：§7.IO5

---

#### §6.IO6 `tc_cgi.h` / `tc_cgi.cpp` — CGI 参数解析

**Task Card**: `TASK-IO6`，粒度：S

**当前状态**：已完成 `environ` → `getenv` 跨平台迁移

**目标**：补测试 + 文档说明 Linux / macOS 差异

**测试**：§7.IO6

**风险**：`tc_cgi` 依赖环境变量，测试时用 `setenv` 注入后再调用。

---

### §6.N  network 模块

#### §6.N1 `tc_socket.h` / `tc_socket.cpp` — Socket 封装

**Task Card**: `TASK-N1`，粒度：M

**当前状态**：
- `Socket` / `SocketException` / `SocketConnectException` 已 Q_ 清除
- `getaddrinfo` 跨平台完成

**目标**：
- 补测试（Mock server + echo）
- 审查 `recv` / `send` 的 EINTR 处理

**测试**：§7.N1

---

#### §6.N2 `tc_clientsocket.h` / `tc_clientsocket.cpp`

**Task Card**: `TASK-N2`，粒度：M

**当前状态**：
- `ClientSocket` / `TcpClient` / `UdpClient` / `Endpoint` 已就位
- `TCPClient` → `TcpClient` / `UDPClient` → `UdpClient` 兼容别名保留

**目标**：补测试

**测试**：§7.N2

---

#### §6.N3 `tc_epoller.h` / `tc_epoller.cpp` — 事件循环

**Task Card**: `TASK-N3`，粒度：L（高复杂度）

**当前状态**：
- `Q_Epoller` 待 Q_ 清除
- 仅 Linux（epoll）；macOS 需 kqueue 移植

**目标**：
1. Q_ 清除
2. **抽象平台差异**：在 `.h` 中定义 `class Epoller`，在 `.cpp` 中按 `#ifdef __linux__` 分发到 epoll / kqueue 实现
3. 或者用 Pimpl 隔离实现

**实现建议**：

```cpp
// tc_epoller.h （公开接口，跨平台）
class Epoller {
 public:
  Epoller();
  ~Epoller();

  Epoller(const Epoller&)            = delete;
  Epoller& operator=(const Epoller&) = delete;

  enum class Event : uint32_t {
    kNone    = 0,
    kRead    = 1 << 0,
    kWrite   = 1 << 1,
    kError   = 1 << 2,
  };

  void Create(int max_events);
  void Add(int fd, uint32_t events, void* tag);
  void Mod(int fd, uint32_t events, void* tag);
  void Del(int fd);
  int  Wait(int timeout_ms);   // 返回就绪事件数
  void GetEvent(int idx, int* fd, uint32_t* events, void** tag);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;   // Pimpl
};
```

```cpp
// tc_epoller.cpp
#if defined(__linux__)
  #include <sys/epoll.h>
  struct Epoller::Impl {
    int epfd;
    std::vector<epoll_event> events;
    ...
  };
#elif defined(__APPLE__) || defined(__FreeBSD__)
  #include <sys/event.h>
  struct Epoller::Impl {
    int kqfd;
    std::vector<struct kevent> events;
    ...
  };
#else
  #error "Unsupported platform"
#endif
```

**测试**：§7.N3

**风险**：kqueue 与 epoll 的语义差异：
- epoll 的 EPOLLIN / EPOLLOUT → kqueue 的 EVFILT_READ / EVFILT_WRITE（一个 fd 需要两个 kevent）
- 边沿触发：epoll 有 EPOLLET；kqueue 默认水平触发，需 EV_CLEAR
- fd 关闭的通知略有不同

**建议**：先实现 Linux 版（保留现有行为），再加 macOS 版，两者都用同一套单元测试覆盖。

---

#### §6.N4 `tc_epoll_server.h` / `tc_epoll_server.cpp` — 事件驱动服务端

**Task Card**: `TASK-N4`，粒度：XL（必须拆成 5 个子 card）

**当前状态**：
- `Q_EpollServer` 已 Q_ 清除
- 自引用别名已清除
- 仅 Linux

**子 Task Card**：

**`TASK-N4.1` — Q_ 命名扫尾**
- 扫描 `tc_epoll_server.cpp`，替换剩余 `Q_*` 引用（预估 53 处，见附录 A）

**`TASK-N4.2` — 依赖 N3 完成后，改用跨平台 Epoller**
- 替换直接的 `epoll_create` / `epoll_ctl` / `epoll_wait` 为 `Epoller` 封装

**`TASK-N4.3` — struct/class 前置声明修复**
- `tc_epoll_server.h:181,72` 的 `HandleGroup` 前置声明 class 但定义 struct，统一

**`TASK-N4.4` — HandleBase 等公开接口的 Doxygen**

**`TASK-N4.5` — 集成测试**（Echo server + 10 client 压测）

**测试**：§7.N4

**风险**：
- 核心组件，重构必须增量
- 回归风险：任何行为改变可能破坏使用方
- **限制**：M2.2 先完成 N4.1，N4.2 放到 M2.4 里程碑

---

#### §6.N5 `tc_http.h` / `tc_http.cpp` — HTTP 协议

**Task Card**: `TASK-N5`，粒度：M

**当前状态**：
- Q_ 清除已完成（8 类：Url / Http / HttpCookie / HttpResponse / HttpRequest / HttpException / HttpRequestException / HttpResponseException）
- 自引用别名已清除

**目标**：
- 补测试（请求 / 响应 构造与解析；URL 编解码；cookie）
- 对非法输入的健壮性（如超长 header、非法 chunk）

**测试**：§7.N5

**风险**：HTTP 协议解析要覆盖 RFC 2616 的各种细节；尤其 chunked encoding、Content-Length、Connection: keep-alive。

---

#### §6.N6 `tc_http_async.h` / `tc_http_async.cpp` — 异步 HTTP

**Task Card**: `TASK-N6`，粒度：M

**当前状态**：
- Q_ 清除已完成
- 已从 LINUX_ONLY 移出

**目标**：
- 依赖 N3 后，内部切换到 `Epoller` 抽象
- 补集成测试（mock HTTP server）

**测试**：§7.N6

---

### §6.X  公共任务

#### §6.X1 Makefile 增强

**Task Card**: `TASK-X1`，粒度：S

**清单**：
1. 新增 `make test` 目标（链接所有 `tests/unit/test_*.cpp`）
2. 新增 `make bench` 目标
3. 新增 `make tsan` 目标（ThreadSanitizer）
4. `make install` 正确安装头文件到 `$(PREFIX)/include/tinylib/`
5. 支持 `make -j`

**规范引用**：§8

**测试**：N/A（Makefile 本身即测试）

---

#### §6.X2 `.clang-format` / `.clang-tidy`

**Task Card**: `TASK-X2`，粒度：XS

**清单**：
1. 创建 `.clang-format`（Google 风格，indent_width=2，column_limit=80）
2. 创建 `.clang-tidy`（启用 google-* 检查）
3. 文档：`make format` 如何调用

---

#### §6.X3 引入 doctest 单测框架

**Task Card**: `TASK-X3`，粒度：S

**决策理由**：
- Google Test 依赖外部源码，增加编译复杂度
- doctest 是单头文件（`doctest.h`），零依赖，编译速度快
- 语法类似 Catch2，比 Google Test 更简洁

**清单**：
1. 下载 `doctest.h`（v2.4.x）到 `tests/third_party/doctest.h`
2. 创建 `tests/unit/CMakeLists.txt` 或 Makefile 规则
3. 示范测试文件 `tests/unit/test_common.cpp`
4. 在 `make test` 中串联

**替代方案**：若团队倾向 Google Test，TeamLead 裁决后可换。

---

#### §6.X4 GBK 注释清理

**Task Card**: `TASK-X4`，粒度：M（低优先级）

**清单**：
1. `grep -rP '[\xa1-\xfe]{2}' --include="*.h" --include="*.cpp"` 找出所有 GBK 残留
2. 逐个文件用 `iconv -f GBK -t UTF-8` 转换，或直接改英文
3. 验证 UTF-8 合法性：`file -bi *.h *.cpp | grep -v "utf-8\|us-ascii"`

**规范引用**：§4.7.4

**风险**：iconv 对混杂编码容易出错，**逐文件手工 review**。

---

#### §6.X5 删除 `libtinylib.a`、`.o` 二进制

**Task Card**: `TASK-X5`，粒度：XS

**清单**：
1. `.gitignore` 增加 `*.o`、`*.a`、`test_functionality`、`test_compile`
2. `git rm --cached` 已提交的二进制
3. 确认 `make clean` 删除所有产物

---

## §7 测试规范与用例模板

### 7.1 测试目录结构

```
tinylib/
└── tests/
    ├── third_party/
    │   └── doctest.h              # 单头单测框架
    ├── unit/                      # 单元测试：一文件一模块
    │   ├── test_common.cpp
    │   ├── test_thread_pool.cpp
    │   ├── test_hashmap.cpp
    │   ├── ...
    │   └── main.cpp               # doctest 入口（DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN）
    ├── integration/               # 集成测试：跨模块
    │   ├── test_http_server.cpp
    │   └── test_async_log.cpp
    ├── benchmark/                 # 性能测试（M3.2 再启动）
    │   └── ...
    └── stress/                    # 压力测试（M3.2 再启动）
        └── stress_thread_pool.cpp
```

### 7.2 测试框架：doctest

**选型**：[doctest](https://github.com/doctest/doctest) v2.4.11

**理由**：
- 单头文件（`doctest.h`，≈8K 行），零依赖
- 编译开销比 Google Test 低 10×
- 语法简洁（类似 Catch2）
- 支持 `SUBCASE` 嵌套测试（同一数据做多个子测试）
- C++11 兼容

**基本用法**：

```cpp
// tests/unit/test_example.cpp
#include "doctest.h"
#include "tc_common.h"

TEST_CASE("Common::Trim trims whitespace") {
  CHECK(tinylib::Common::Trim("  hello  ") == "hello");
  CHECK(tinylib::Common::Trim("")           == "");
  CHECK(tinylib::Common::Trim("  ")         == "");
  CHECK(tinylib::Common::Trim("a b c")      == "a b c");
}

TEST_CASE("Common::ToString handles integers") {
  SUBCASE("positive") {
    CHECK(tinylib::Common::ToString(42) == "42");
  }
  SUBCASE("negative") {
    CHECK(tinylib::Common::ToString(-1) == "-1");
  }
  SUBCASE("zero") {
    CHECK(tinylib::Common::ToString(0) == "0");
  }
}

TEST_CASE("FileMutex locks and unlocks") {
  const std::string path = "/tmp/tinylib_test_mutex.lock";
  tinylib::FileMutex m1(path);
  CHECK(m1.TryLock() == true);

  tinylib::FileMutex m2(path);
  CHECK(m2.TryLock() == false);   // 已被占用

  m1.Unlock();
  CHECK(m2.TryLock() == true);    // 可以抢到
}
```

### 7.3 测试编写规范

#### 7.3.1 每个测试必须满足

| # | 条款 |
|---|---|
| T1 | 测试名称（`TEST_CASE` 的字符串）描述"测试什么 + 期望行为" |
| T2 | 测试独立：不依赖其他测试的执行顺序 |
| T3 | 测试确定：多次运行结果一致（除非显式声明 flaky 并标记） |
| T4 | 测试快速：单个测试 ≤ 100ms（长 IO / 网络测试移入 integration） |
| T5 | 测试聚焦：一个 `TEST_CASE` 只验证一件事 |
| T6 | 资源清理：使用 `/tmp/` 临时文件；测试结束必须删除 |
| T7 | 无全局状态：不要 static 计数器跨测试共享 |

#### 7.3.2 覆盖目标

| 场景 | 必须覆盖 |
|---|---|
| **Happy path** | 主流程成功用例 |
| **空输入** | 空字符串、空容器、空指针（若参数允许） |
| **边界值** | 容量上限 / 下限、0、-1、INT_MAX |
| **错误路径** | 文件不存在、端口被占、参数非法 |
| **线程安全**（若类声明 thread-safe） | 多线程并发 push/pop 等 |
| **资源释放**（若持有资源） | 构造+析构；配 AddressSanitizer |

#### 7.3.3 Mock 策略

**tinylib 不引入 Mock 框架**。替代方案：

- 文件系统：用 `/tmp/` 真实目录 + 测试完删除
- 网络：用本地 `127.0.0.1` + `SO_REUSEADDR`；server 端用 `select` 超时
- 时间：若必须 mock 时间，用 `TimeProvider` 抽象（依赖注入）

### 7.4 每个模块的测试用例清单

> 下面为每个模块列出**最低必测用例**。Worker 可以增加，但**不可减少**。
> 每个 bullet 对应一个 `TEST_CASE`。

#### §7.B base 模块测试

**§7.B1 `test_exception.cpp`（for tc_exception.h）**
- `Exception("msg").what()` 返回 `"msg"`
- `Exception("")` 构造不崩溃
- 派生类（如 `HttpException`）仍然能 `catch (const Exception&)`
- 拷贝构造 / 移动构造后 `what()` 仍正确

**§7.B2 `test_autoptr.cpp`（for tc_autoptr.h）**
- 构造一个 `AutoPtr<HandleBase>`，引用计数为 1
- 拷贝后引用计数为 2
- 析构一个副本，引用计数为 1
- 全部析构，对象被释放（用 sentinel 检查）
- 自引用（循环）不泄露？或文档标注不支持

**§7.B3 `test_hash_fun.cpp`**
- `MagicStringHash("abc")` 两次调用结果相同（确定性）
- 不同字符串哈希不同（基本分布）
- 空字符串合法
- 超长字符串（100KB）合法

**§7.B4 `test_pack.cpp`**
- `PackOut` 写入 `"hello"`，`PackIn` 读出得 `"hello"`
- 空字符串往返
- 二进制数据（含 `\0`）往返
- 多字段往返
- `PackIn` 读超出边界返回错误（而非崩溃）

**§7.B5 `test_atomic.cpp`**（M2.5 后）
- 单线程 `fetch_add`
- 多线程并发 `fetch_add`，最终值等于迭代次数之和
- `compare_exchange` 成功 / 失败路径
- memory_order_relaxed 不产生观察不一致

#### §7.U util 模块测试

**§7.U1 `test_common.cpp`**
- `Trim` / `TrimLeft` / `TrimRight`（各 3 个子用例）
- `ToString(int)`, `ToString(double)`, `ToString(bool)`
- `Lower` / `Upper`（含空串、纯空白、ASCII / 非 ASCII）
- `Split(str, delim)` → `vector<string>`（含连续分隔符、前后分隔符）
- `Replace(src, old, new)`
- `StartsWith` / `EndsWith`
- `ToNumber`（合法 / 非法 / 空串 / 越界）

**§7.U2 `test_timeprovider.cpp`**
- `Now()` 连续调用单调递增（或至少不递减）
- `NowMs()` 精度至少毫秒
- `Q_NOW` / `kNow` 兼容别名可用

**§7.U3 `test_logger.cpp`**
- 设置级别 `kInfo`，`LOG_DEBUG` 不输出，`LOG_INFO` 输出
- 异步模式：100 条日志全部写入（sync flush 后读文件）
- 滚动：达到 `max_size` 后产生新文件
- 多线程并发 1000 次日志，无崩溃、无数据竞争（TSan）
- macOS + Linux 都能取到 tid

**§7.U4 `test_md5.cpp`**
- 空输入 → `d41d8cd98f00b204e9800998ecf8427e`
- `"abc"` → `900150983cd24fb0d6963f7d28e17f72`
- 长输入（64 字节倍数边界）
- RFC 1321 附录 A.5 全部向量

**§7.U5 `test_des.cpp`**
- FIPS PUB 46-3 标准测试向量（至少 2 组）
- encrypt → decrypt 对称性（随机数据 100 组）
- key 长度非 8 字节返回错误

**§7.U6 `test_config.cpp`**
- INI 格式解析：`key=value`
- 带注释 `# comment` 忽略
- 嵌套 section
- 非法行报错
- 空文件合法
- 文件不存在报错

**§7.U7 `test_functor.cpp`**
- `Functor<int, TL::TLMaker<int>::Result> f = [](int x){ return x*2; }; f(3) == 6`
- `Functor` 可拷贝（或可移动，视替换后语义）
- `MemFunHandler`：绑定成员函数
- 空 `Functor` 调用行为（document + test）

**§7.U8 `test_dyn_object.cpp`**
- `DynObject::Create("ClassName")` 成功返回实例
- 未注册的类名返回 nullptr
- RTTI 一致性

**§7.U9 `test_parsepara.cpp`**
- `"a=1&b=2"` 解析为 2 个键值对
- URL 编码解码：`%20` → 空格
- 空值 `a=&b=2` 合法

#### §7.C concurrent 模块测试

**§7.C1 `test_thread.cpp`**
- 继承 `Runnable`，重写 `Run()`
- `Thread t; t.Start(runnable); t.Join()`
- 线程执行次数统计正确
- `Detach` 不阻塞主线程

**§7.C2 `test_thread_mutex.cpp`**
- 单线程 lock / unlock
- 多线程互斥：10 线程各递增 10000 次，最终值 = 100000
- `TryLock` 成功 / 失败路径
- `ThreadRecMutex` 可递归（同线程多次 lock）

**§7.C3 `test_thread_cond.cpp`**
- 经典 wait-notify：生产者通知消费者
- `TimedWait` 超时返回
- `Broadcast` 唤醒多个等待者

**§7.C4 `test_thread_rwlock.cpp`**
- 多读单写：100 读者并发访问无阻塞
- 写时读阻塞
- 读时写阻塞

**§7.C5 `test_lock.cpp`**
- `LockT<ThreadMutex> lock(m)` 作用域锁
- 异常退出时仍解锁（用 RAII 验证）
- `TryLockT` 失败路径
- `EmptyMutex` 作为泛型 lock 的空实现

**§7.C6 `test_monitor.cpp`**
- `Monitor::Lock()` / `Unlock()`
- `Wait` / `Notify` 配合

**§7.C7 `test_sem_mutex.cpp`**
- 进程间互斥（fork 测试；macOS 注意 fork+exec 语义）
- 超时 wait

**§7.C8 `test_squeue.cpp`**
- SPSC：单生产者 push 1M 条，单消费者 pop，顺序与数量一致
- 满队列 push 返回 false
- 空队列 pop 返回 false
- Stress：并行 push/pop 运行 5 秒，无数据丢失、无重复

**§7.C9 `test_thread_queue.cpp`**
- MP MC 并发 push/pop，元素总数一致
- `PopFront` 阻塞 / 超时

**§7.C10 `test_singleton.cpp`**
- `Instance()` 返回同一对象
- 多线程首次调用安全（Meyers）

**§7.C11 `test_timeout_queue.cpp`**
- 添加任务，按超时顺序弹出
- 取消未超时任务
- 清空队列析构

**§7.C12 `test_thread_pool.cpp`**
- 提交 100 任务，全部执行
- Stop 后不再接受新任务
- 并发提交 10K 任务（stress）
- 任务中抛异常不崩溃（若支持）/ 或文档化不支持

#### §7.CN container 模块测试

**§7.CN1 `test_mem_chunk.cpp`**
- 分配 N 个 chunk，使用、归还，多次循环无泄漏
- 满池再分配返回 nullptr
- 对齐正确（检查返回地址）

**§7.CN2 `test_malloc_chunk.cpp`**
- 多 size class 的分配 / 释放
- Stress：随机 size 分配 100K 次，无崩溃
- 对齐正确

**§7.CN3 `test_mem_queue.cpp`**
- SPSC push/pop
- 容量满 push 失败
- 容量空 pop 失败

**§7.CN4 `test_mem_vector.cpp`**
- 构造 `MemVector<int>(100)`
- push_back 达到容量时行为（拒绝 / 扩容）
- 迭代器遍历正确

**§7.CN5 `test_bitmap.cpp`**
- Set / Clear / Test 单 bit
- CountOnes
- 全 0 / 全 1 边界

**§7.CN6 `test_option.cpp`**
- 构造 `Option("-h --help")`，parse argv
- 位置参数与选项参数
- 缺失必选参数报错

**§7.CN7 `test_consistent_hash.cpp`**
- N 节点 Hash 到 M 桶，分布近似均匀
- 节点增删，迁移键数 ≈ 1/N

**§7.CN8 `test_json.cpp`**
- 解析：`{"a":1,"b":"x","c":[1,2,3]}`
- 生成：对象转字符串后再解析，往返一致
- 非法输入报错（空字符串 / 未闭合括号 / 控制字符）
- Unicode 转义 `\uXXXX`
- 大数值 `1e100`

**§7.CN9 `test_base64.cpp`**
- RFC 4648 测试向量
- Encode → Decode 往返
- 非法字符输入报错

**§7.CN10 `test_hashmap.cpp`**
- Init → Insert → Find → Erase 基本流
- 容量满时 Insert 失败
- 迭代器遍历所有键
- 数据持久化：写 shm → 重新 attach → 数据仍在
- 哈希冲突处理正确

**§7.CN11 `test_hashmap_compact.cpp`**
- 同 CN10
- Compact vs HashMap 内存占用对比（可选 benchmark）

**§7.CN12 `test_multi_hashmap.cpp`**
- 同一 key 插入多个 value，查询返回列表
- 删除一个 value 不影响其他

**§7.CN13 `test_rbtree.cpp`**
- Insert N 个随机键，中序遍历有序
- Erase 后树仍平衡（黑高一致性）
- 查找 min / max

#### §7.IO io 模块测试

**§7.IO1 `test_file.cpp`**
- `ReadFile` / `WriteFile` 往返
- 文件不存在 → 错误
- 路径无权限 → 错误
- 大文件（1MB / 10MB）
- UTF-8 内容保真

**§7.IO2 `test_file_mutex.cpp`**
- 同进程两个 `FileMutex` 竞争
- 跨 fork 子进程 / 父进程

**§7.IO3 `test_mmap.cpp`**
- mmap 一个文件，读内容
- 修改映射区，sync 后从文件读到改动

**§7.IO4 `test_shm.cpp`**
- Create → Attach → Write / Read → Detach
- 第二个进程 Attach 相同 key，读到数据
- Destroy 后不可再 Attach

**§7.IO5 `test_fifo.cpp`**
- 创建 FIFO，写端 write，读端 read
- 非阻塞模式空读返回 EAGAIN

**§7.IO6 `test_cgi.cpp`**
- `setenv("QUERY_STRING", "a=1&b=2", 1)` 后 `Cgi::Parse()` 得到 2 键值对
- POST body 解析
- multipart/form-data 解析
- 非法输入不崩溃

#### §7.N network 模块测试

**§7.N1 `test_socket.cpp`**
- TCP：bind → listen → accept，client connect 成功
- UDP：sendto / recvfrom
- `gethostbyname` / `getaddrinfo` 查 `localhost`
- `recv` 被信号打断（EINTR）重试

**§7.N2 `test_clientsocket.cpp`**
- `TcpClient::Connect("127.0.0.1", port)` 成功
- 端口不存在 → 失败
- `TcpClient::Recv` 超时

**§7.N3 `test_epoller.cpp`**
- 注册 fd（pipe 写端），wait 返回可写
- 多 fd 就绪
- Linux + macOS 行为一致

**§7.N4 `test_epoll_server.cpp`**（integration）
- 启动 EpollServer，10 client echo，全部成功
- 优雅关停

**§7.N5 `test_http.cpp`**
- `Url::Parse("http://example.com:8080/path?q=1")`
- `HttpRequest` 构造 + `ToString()`
- `HttpResponse` 解析：状态行、headers、body
- Chunked encoding 解析
- Content-Length 不匹配处理

**§7.N6 `test_http_async.cpp`**
- 异步 GET，回调被调用
- 多个并发请求

### 7.5 测试 Makefile 片段

```makefile
# 追加到 makefile

TEST_SRCS    := $(wildcard tests/unit/test_*.cpp)
TEST_OBJS    := $(TEST_SRCS:.cpp=.o)
TEST_MAIN    := tests/unit/main.cpp
TEST_MAIN_O  := $(TEST_MAIN:.cpp=.o)
TEST_BIN     := tests/unit/run_tests

TEST_CXXFLAGS := $(CXXFLAGS) -I./tests/third_party

.PHONY: test test-clean

test: $(TEST_BIN)
	./$(TEST_BIN)

$(TEST_BIN): $(TEST_OBJS) $(TEST_MAIN_O) $(TARGET)
	$(CXX) $(TEST_CXXFLAGS) $^ -L. -ltinylib $(LDFLAGS) -o $@

tests/unit/%.o: tests/unit/%.cpp
	$(CXX) $(TEST_CXXFLAGS) $(INCLUDE) -c $< -o $@

test-clean:
	rm -f tests/unit/*.o $(TEST_BIN)
```

`tests/unit/main.cpp`：

```cpp
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
```

### 7.6 测试执行与报告

```bash
# 基础
make test

# 详细输出
./tests/unit/run_tests --success

# 只跑某个 TEST_CASE
./tests/unit/run_tests --test-case="Common::Trim*"

# 覆盖率（需 gcov/lcov）
make test CXXFLAGS="-O0 --coverage"
lcov --capture --directory . --output-file coverage.info
genhtml coverage.info --output-directory coverage-html
```

---

## §8 构建系统规范

### 8.1 Makefile 设计原则

1. **单一入口**：`make` 默认目标构建静态库
2. **显式优于隐式**：所有源文件列出，不依赖 `wildcard` 可能引入 test / bench 文件
3. **平台自适应**：通过 `uname -s` 判定，仅排除真正不可编译的文件
4. **可组合**：`make`、`make test`、`make asan`、`make tsan` 可串联
5. **可并行**：`make -j` 正确工作，无隐藏依赖

### 8.2 完整 Makefile 模板

```makefile
# tinylib Makefile
# Usage:
#   make              构建静态库（默认）
#   make test         运行单元测试
#   make asan         AddressSanitizer 构建
#   make tsan         ThreadSanitizer 构建
#   make clean        清理所有产物
#   make format       clang-format 格式化
#   make install      安装到 $(PREFIX)

CXX      ?= g++
AR       ?= ar
PREFIX   ?= /usr/local

# --- 编译标志 ---
CXXFLAGS := -std=c++11 -g -O2 -fPIC \
            -Wall -Wextra -Wpedantic \
            -Wno-unused-parameter \
            -pipe -fno-ident \
            -D_GNU_SOURCE -D_REENTRANT

INCLUDE  := -I.
LDFLAGS  := -pthread

ASAN_FLAGS := -fsanitize=address,undefined -fno-omit-frame-pointer
TSAN_FLAGS := -fsanitize=thread -fno-omit-frame-pointer

# --- 平台检测 ---
UNAME_S := $(shell uname -s)

# --- 源文件 ---
ALL_CPP     := $(wildcard *.cpp)
TEST_SHIM   := test_compile.cpp test_functionality.cpp   # 老测试，迁移后删除
LINUX_ONLY  :=                                            # 当前空（全部已跨平台）
BROKEN      :=

EXCLUDE_CPP := $(TEST_SHIM) $(BROKEN)
ifneq ($(UNAME_S),Linux)
  EXCLUDE_CPP += $(LINUX_ONLY)
endif

LIB_CPP := $(filter-out $(EXCLUDE_CPP),$(ALL_CPP))
LIB_OBJ := $(LIB_CPP:.cpp=.o)
TARGET  := libtinylib.a

# --- 单元测试 ---
TEST_UNIT_CPP := $(wildcard tests/unit/test_*.cpp)
TEST_UNIT_OBJ := $(TEST_UNIT_CPP:.cpp=.o)
TEST_MAIN     := tests/unit/main.cpp
TEST_MAIN_OBJ := $(TEST_MAIN:.cpp=.o)
TEST_BIN      := tests/unit/run_tests
TEST_CXXFLAGS := $(CXXFLAGS) -I./tests/third_party

# --- 目标 ---
.PHONY: all lib test asan tsan clean format install

all: lib

lib: $(TARGET)

$(TARGET): $(LIB_OBJ)
	$(AR) -rcs $@ $^
	@echo "Built $(TARGET) from $(words $(LIB_OBJ)) objects"

%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDE) -c $< -o $@

# --- Sanitizer 变体 ---
asan: CXXFLAGS += $(ASAN_FLAGS)
asan: LDFLAGS  += $(ASAN_FLAGS)
asan: clean $(TEST_BIN)
	./$(TEST_BIN)

tsan: CXXFLAGS += $(TSAN_FLAGS)
tsan: LDFLAGS  += $(TSAN_FLAGS)
tsan: clean $(TEST_BIN)
	./$(TEST_BIN)

# --- 单元测试 ---
test: $(TEST_BIN)
	./$(TEST_BIN)

$(TEST_BIN): $(TEST_UNIT_OBJ) $(TEST_MAIN_OBJ) $(TARGET)
	$(CXX) $(TEST_CXXFLAGS) $(TEST_UNIT_OBJ) $(TEST_MAIN_OBJ) \
	       -L. -ltinylib $(LDFLAGS) -o $@

tests/unit/%.o: tests/unit/%.cpp
	$(CXX) $(TEST_CXXFLAGS) $(INCLUDE) -c $< -o $@

# --- 格式化 ---
format:
	@which clang-format > /dev/null || (echo "clang-format not installed"; exit 1)
	clang-format -i *.h *.cpp tests/unit/*.cpp

# --- 安装 ---
install: $(TARGET)
	install -d $(PREFIX)/include/tinylib $(PREFIX)/lib
	install -m 644 *.h $(PREFIX)/include/tinylib/
	install -m 644 $(TARGET) $(PREFIX)/lib/

# --- 清理 ---
clean:
	rm -f *.o *.a $(TEST_BIN)
	rm -f tests/unit/*.o
	rm -f test_functionality test_compile
```

### 8.3 `.clang-format`

在项目根目录创建：

```yaml
# .clang-format
BasedOnStyle:     Google
Language:         Cpp
Standard:         Cpp11

IndentWidth:      2
TabWidth:         2
UseTab:           Never
ColumnLimit:      80

AccessModifierOffset:                  -1
AllowShortFunctionsOnASingleLine:      InlineOnly
AllowShortIfStatementsOnASingleLine:   Never
AllowShortLoopsOnASingleLine:          false
BreakBeforeBraces:                     Attach
DerivePointerAlignment:                false
PointerAlignment:                      Left
SpaceBeforeParens:                     ControlStatements
SortIncludes:                          true
IncludeBlocks:                         Preserve

# 指针/引用贴左
# int* ptr;   const std::string& s;
```

### 8.4 `.clang-tidy`

```yaml
# .clang-tidy
Checks: >
  -*,
  google-*,
  -google-readability-todo,
  modernize-use-nullptr,
  modernize-use-override,
  modernize-use-equals-default,
  modernize-use-equals-delete,
  modernize-loop-convert,
  readability-braces-around-statements,
  readability-redundant-member-init,
  readability-redundant-string-cstr,
  bugprone-*,
  -bugprone-easily-swappable-parameters,
  performance-*

WarningsAsErrors: 'google-readability-casting,modernize-use-nullptr'

HeaderFilterRegex: '.*'
```

### 8.5 编译器兼容性矩阵

| 编译器 | 最低版本 | CI 测试版本 |
|---|:---:|---|
| GCC | 4.8 | 4.8 / 7 / 9 / 11 / 13 |
| Clang | 3.4 | 9 / 14 / 17 |
| Apple Clang | 14 | 14 / 15 |

> **强约束**：只有 GCC 4.8 + Clang 3.4 都能编译通过，才算 C++11 兼容。

### 8.6 `.gitignore`

```gitignore
# Build artifacts
*.o
*.a
*.so
*.dylib

# Binaries
/test_functionality
/test_compile
/tests/unit/run_tests

# Coverage
*.gcno
*.gcda
coverage.info
coverage-html/

# Editor
.vscode/
.idea/
*.swp
*~

# macOS
.DS_Store

# Temp
/tmp/
```

### 8.7 `.editorconfig`

```ini
root = true

[*.{h,cpp,hpp}]
indent_style = space
indent_size = 2
end_of_line = lf
charset = utf-8
trim_trailing_whitespace = true
insert_final_newline = true
```

---

## §9 质量保障与 CI

### 9.1 静态分析

每个 PR 必须通过：

```bash
# 1. 编译零警告（除 pre-existing 列表）
make 2>&1 | tee build.log
! grep -E "error:|warning:" build.log | grep -v "pre-existing-allowed"

# 2. clang-tidy
clang-tidy -p . *.h *.cpp

# 3. cpplint（可选）
cpplint --filter=-legal/copyright,-build/include_order *.h *.cpp
```

### 9.2 Sanitizer 检查

```bash
# AddressSanitizer：内存越界、UAF、double-free
make asan

# ThreadSanitizer：数据竞争、死锁
make tsan

# UndefinedBehaviorSanitizer：自动启用在 asan 中（-fsanitize=address,undefined）
```

**Sanitizer 报告处理**：
- 任何 `==ERROR==` 输出都必须修复
- 若是第三方库（我们无）问题，加入 `asan_suppressions.txt`
- 误报（如 TSan 在 CAS 路径的假阳性）需加详细注释

### 9.3 CI 流程（GitHub Actions）

`.github/workflows/ci.yml`：

```yaml
name: CI

on: [push, pull_request]

jobs:
  build-matrix:
    strategy:
      matrix:
        os: [ubuntu-latest, macos-latest]
        compiler:
          - { cxx: g++, install: sudo apt-get install -y g++ }
          - { cxx: clang++, install: '' }
    runs-on: ${{ matrix.os }}
    steps:
      - uses: actions/checkout@v4
      - name: Install compiler
        run: ${{ matrix.compiler.install }}
      - name: Build
        run: cd c++/tinylib && make CXX=${{ matrix.compiler.cxx }}
      - name: Test
        run: cd c++/tinylib && make test CXX=${{ matrix.compiler.cxx }}

  sanitizers:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: ASan
        run: cd c++/tinylib && make asan
      - name: TSan
        run: cd c++/tinylib && make tsan

  coverage:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Install lcov
        run: sudo apt-get install -y lcov
      - name: Coverage
        run: |
          cd c++/tinylib
          make clean
          make test CXXFLAGS="-std=c++11 -O0 -g --coverage"
          lcov --capture --directory . --output-file coverage.info
          lcov --remove coverage.info '/usr/*' --output-file coverage.info
      - name: Upload to Codecov
        uses: codecov/codecov-action@v4
```

### 9.4 Code Review 检查清单

TeamLead 审核 Worker PR 时逐项确认：

**结构**：
- [ ] 仅修改 Task Card 白名单内文件
- [ ] 每个 commit 符合 §2.7 规范
- [ ] PR 描述包含：变更摘要、测试结果、自检清单

**代码质量**：
- [ ] 新增公开 API 有 Doxygen 注释（含线程安全性说明）
- [ ] 无头文件中的 `using namespace`
- [ ] 无新增 `new` / `delete`（新代码）
- [ ] 无硬编码路径、端口、魔数
- [ ] 所有返回错误码的函数调用都被处理
- [ ] 无 C-style cast

**命名**：
- [ ] 符合 §4.2 命名规范
- [ ] Q_ 兼容别名保留
- [ ] 无自引用别名

**测试**：
- [ ] 对应测试文件存在
- [ ] 覆盖 happy path + 边界 + 错误路径
- [ ] 测试通过且独立

**构建**：
- [ ] macOS + Linux 都能编译
- [ ] AddressSanitizer 通过
- [ ] ThreadSanitizer 通过（若涉及并发）

**依赖**：
- [ ] 未破坏模块依赖关系（下层不可依赖上层）
- [ ] 未引入新第三方依赖

### 9.5 技术债务跟踪

每个引入的 `TODO` 必须：
1. 带 TASK-ID：`// TODO(TASK-T42, alice): ...`
2. 在 `TECH_DEBT.md` 文件中登记
3. 由 TeamLead 定期归类到对应里程碑

---

## §10 验收与里程碑

### 10.1 里程碑路线图

```
Phase 2 — 工业可用
├── M2.1 接口修复            [已完成]
├── M2.2 Q_ 命名彻底清除     [进行中] ← 本手册核心
├── M2.2a 兼容别名修复      [已完成] ← 附录 A
├── M2.3 单元测试骨架        [未开始] 本手册覆盖
├── M2.4 跨平台 Epoll       [未开始] §6.N3, §6.N4
└── M2.5 标准库迁移          [未开始] §5.3

Phase 3 — 精品化
├── M3.1 API 文档 + 稳定化
├── M3.2 Benchmark + Stress
└── M3.3 CI + Sanitizer + 覆盖率
```

### 10.2 里程碑验收条件

#### M2.2 Q_ 命名彻底清除

| 条件 | 验收方式 |
|---|---|
| 所有 `.h` 中不再有 `class Q_XXX` 定义 | `grep -rn "^class Q_\|^  class Q_" *.h` 为空 |
| 所有 `.cpp` 中不再有 `Q_XXX::` 调用 | `grep -rn "Q_[A-Z][a-z]*::" *.cpp` 为空 |
| 兼容别名齐全 | 每个旧名都能编译通过（`test_compat.cpp` 测试） |
| 编译零错误零新警告 | `make` + build.log 检查 |
| 所有测试通过 | `make test` |

#### M2.3 单元测试骨架

| 条件 | 验收方式 |
|---|---|
| `tests/unit/` 下每个模块有对应测试文件 | 文件列表核对 |
| `make test` 全部通过 | 返回码 0 |
| 覆盖率 ≥ 80%（核心模块）/ ≥ 60%（其他） | lcov 报告 |
| AddressSanitizer + TSan 无报告 | `make asan && make tsan` |
| CI 矩阵（Linux + macOS）× （GCC + Clang）全绿 | GitHub Actions |

#### M2.4 跨平台 Epoll

| 条件 | 验收方式 |
|---|---|
| macOS 下 `tc_epoller.cpp` / `tc_epoll_server.cpp` 加入 `LIB_CPP` | Makefile 不再 LINUX_ONLY |
| `test_epoller.cpp` 在 Linux + macOS 都通过 | CI |
| Echo server 集成测试通过 | `test_epoll_server.cpp` |

#### M2.5 标准库迁移

| 条件 | 验收方式 |
|---|---|
| §5.3.1 表中 P0 / P1 全部替换 | `grep` 自研类名出现次数 = 兼容别名使用 |
| 所有 `std::auto_ptr` 替换为 `std::unique_ptr` | `grep "auto_ptr" *.h *.cpp` 为空 |
| `register` 关键字全部清除 | `grep -E "\bregister\b" *.cpp` 为空 |
| 兼容别名仍可用（用户代码零改动） | `test_compat.cpp` |

#### M3 完成（公开发布 v1.0.0）

| 条件 | 验收方式 |
|---|---|
| 每个公开类有 Doxygen 注释 | `make doc` 无警告 |
| Benchmark 结果不劣于业界同类 | `tests/benchmark` 报告 |
| 24h stress test 无崩溃 / 泄漏 | `tests/stress` |
| CI 全矩阵绿，覆盖率 ≥ 85% | GitHub Actions badge |
| 文档网站 + 示例代码 | `docs/` + GitHub Pages |

### 10.3 发布检查清单（v1.0.0）

- [ ] CI 全绿（所有平台 × 编译器 × sanitizer）
- [ ] `CHANGELOG.md` 完整
- [ ] `README.md` 包含：动机、快速开始、示例、License
- [ ] `docs/` 每个模块一份 Markdown
- [ ] API 文档（Doxygen HTML）已发布
- [ ] 版本号宏（`TINYLIB_VERSION_MAJOR/MINOR/PATCH`）就位
- [ ] 打 Git tag `v1.0.0`

---

## 附录 A：已完成工作存档

> 本附录记录 v2 手册启动之前已完成的工作。新 Worker 无需重做；仅供审计。

### A.1 Phase 1 — 编译修复（已完成）

| 任务 | 状态 |
|---|:---:|
| 修复所有 include 路径大小写 | ✅ |
| 重写 Makefile（g++ / C++11 / pthread） | ✅ |
| 批量修正 13 个 .cpp 中的旧类名 | ✅ |
| Linux-only 文件条件编译隔离 | ✅ |
| macOS 构建产出 `libtinylib.a` | ✅ |

### A.2 Phase 2.1 — 接口修复（已完成）

| 文件 | 完成内容 |
|---|---|
| `tc_file.cpp` | 方法名对齐 `.h`；macOS `_NSGetExecutablePath` |
| `tc_clientsocket.cpp/.h` | `Q_ClientSocket` → `ClientSocket/TcpClient/UdpClient/Endpoint`；`poll(2)` 替代 epoll |
| `tc_http.cpp/.h` | `Q_URL→Url` 等 8 项 |
| `tc_cgi.cpp` | `environ` → `getenv()` 跨平台 |
| `tc_http_async.cpp/.h` | `Q_HttpAsync→HttpAsync` 等 |
| `tc_socket.cpp` | `gethostbyname_r` → `getaddrinfo` 跨平台 |
| `tc_logger.h` | GBK 注释 → 英文；`Q_ThreadMutex/LockT/AutoPtr` 替换 |
| `tc_timeout_queue.h` | `nullptr` → `T()` AutoPtr 兼容 |

### A.3 Phase 2.2 — Q_ 命名清除（完成 55 项 / 总 101 项）

**已完成**（存 `using Q_OldName = NewName` 兼容别名）：
- 基础：`Q_Common`, `Q_Exception`, `Q_File_Exception`, `Q_PackIn`, `Q_PackOut`
- 容器：`Q_HashMap`, `Q_HashMap_Exception`, `Q_HashMapCompact`, `Q_Multi_HashMap`, `Q_RBTree`
- 网络：`Q_Url`, `Q_Http`, `Q_HttpCookie`, `Q_HttpResponse`, `Q_HttpRequest`, `Q_Http_Exception`, `Q_HttpRequest_Exception`, `Q_HttpResponse_Exception`, `Q_HttpAsync`, `Q_HttpAsync_Exception`, `Q_ClientSocket`, `Q_TCPClient` (→ `TcpClient`), `Q_UDPClient` (→ `UdpClient`), `Q_Endpoint`, `Q_EndpointParse_Exception`, `Q_Socket`, `Q_Socket_Exception`, `Q_SocketConnect_Exception`
- 日志：`Q_Logger`, `Q_Logger_Exception`, `Q_LoggerRoll`, `Q_LoggerRollPtr`, `Q_LoggerThreadGroup`, `Q_RollBySize`, `Q_RollByTime`, `Q_RollLogger`, `Q_DayLogger`

**待处理**：见 §6 每个文件条目（待处理项保持兼容别名缺省原则：新名先上，兼容别名跟上，旧调用点再批量替换）。

### A.4 Phase 2.2a — 兼容别名修复（已完成）

**规则总结**（血泪经验）：

| 规则 | 描述 |
|---|---|
| A1 | 非模板类：`using Q_X = X;` |
| A2 | 模板类：`template <Ts...> using Q_X = X<Ts...>;`（重复模板参数） |
| A3 | 嵌套类：`using Q_Inner = Outer::Inner;` |
| A4 | 别名必须放在定义该类的头文件内 |
| A5 | 别名必须在 `} // namespace tinylib` 之前 |
| A6 | 禁止自引用：`using X = X;` / `using X = X<T>;` 编译失败 |
| A7 | 模板别名禁止引用非模板类（反之亦然） |

**已修复列表**（详见 `plan_legacy.md` 里程碑 2.2a）：
- `tc_functor.h`：MemFunHandler 模板参数从 2 修正为 3；FunctorWrapperInterface 改非模板别名
- `tc_thread_pool.h`：删除 `Q_FunctorWrapperInterface` 重定义
- `tc_epoll_server.h`：删除 `Q_Functor` 重定义；删除 `Functor = Functor<>` 和 `Shm = Shm` 自引用
- `tc_pack.h`：删除多余 `#endif`
- `tc_mem_vector.h`：`MemVector = MemVector<T>` 改为 `Q_MemVector = MemVector<T>`
- `tc_hashmap.h` / `tc_hashmap_compact.h` / `tc_multi_hashmap.h` / `tc_rbtree.h`：删除缺模板参数别名
- `tc_exception.h` / `tc_thread_cond.h` / `tc_clientsocket.h` / `tc_common.h` / `tc_http.h` / `tc_http_async.h` / `tc_mem_queue.h`：删除自引用别名
- `tc_logger.h`：删除 6 个自引用 / 重复别名

**验证结果**：27 .o → `libtinylib.a`，零错误（pre-existing 警告见 §5.6）。

---

## 附录 B：常见陷阱与标准修复模板

> 本附录是 Worker 遇到错误时的"急救手册"。按错误类型定位修复模板。

### B.1 兼容别名错误

**症状 1**：`error: recursive template instantiation exceeded maximum depth`
- **根因**：自引用别名（`using X = X`）
- **修复**：改用 `Q_` 前缀（`using Q_X = X`）或删除

**症状 2**：`error: redefinition of 'X' as different kind of symbol`
- **根因**：两个 `.h` 都定义了同名别名
- **修复**：删除上层 `.h` 中的别名（只在定义类的头文件保留）

**症状 3**：`error: use of class template 'X' requires template arguments`
- **根因**：`using Q_X = X` 但 `X` 是模板类
- **修复**：改为 `template <T...> using Q_X = X<T...>`

### B.2 `std::auto_ptr` 警告 / 错误

**症状**：`'auto_ptr' is deprecated`
- **根因**：C++11 弃用，C++17 移除
- **修复**（见 §6.U7）：
```cpp
// before
std::auto_ptr<Impl> impl_;
impl_ = std::auto_ptr<Impl>(new Impl(...));      // 拷贝转移

// after
std::unique_ptr<Impl> impl_;
impl_.reset(new Impl(...));                       // 显式重置
// 或
impl_ = std::unique_ptr<Impl>(new Impl(...));     // 移动
```

### B.3 `reinterpret_cast` 函数指针警告

**症状**：`cast from 'void (*)(T*)' to 'void *(*)(void*)' converts to incompatible function type`
- **根因**：直接用 `reinterpret_cast` 转换函数指针签名
- **修复**（见 §6.C1）：提供 C 兼容的 trampoline 静态函数

### B.4 GBK 注释乱码

**症状**：注释显示为 `��??`
- **根因**：GBK 编码
- **修复**：
```bash
# 检测
file -bi file.h  # charset=iso-8859-1 或 unknown-8bit

# 转换（若确定是 GBK）
iconv -f GBK -t UTF-8 file.h > file.h.utf8 && mv file.h.utf8 file.h

# 或直接改为英文注释
```

### B.5 `struct` 与 `class` 前置声明不一致

**症状**：`'X' defined as a struct here but previously declared as a class`
- **根因**：前置声明用 `class X;`，定义用 `struct X { ... };`
- **修复**：统一（通常改前置声明）
```cpp
// before
class RuntimeClass;
struct RuntimeClass { ... };

// after
struct RuntimeClass;           // 前置改为 struct
struct RuntimeClass { ... };
```

### B.6 `register` 关键字警告

**症状**：`'register' storage class specifier is deprecated`
- **修复**：删除 `register` 关键字
```bash
sed -i '' 's/\bregister //g' file.cpp   # macOS
sed -i 's/\bregister //g' file.cpp      # Linux
```

### B.7 使用 `std::hash` / `std::max` / `std::min` / `std::endl` 未限定

**症状**：`error: use of undeclared identifier 'hash'`
- **根因**：删除了 `using namespace std` 后未改调用处
- **修复**：逐个加 `std::` 限定
```cpp
hash<string>()(s)          → std::hash<std::string>()(s)
max(a, b)                  → std::max(a, b)
endl                       → std::endl
map<K, V>                  → std::map<K, V>
```

### B.8 `#endif without #if`

**症状**：`error: #endif without #if`
- **根因**：`#pragma once` 文件中有遗留 `#endif`
- **修复**：删除多余 `#endif`

### B.9 别名放错位置

**症状**：`error: expected '}'` 或 `declaration outside of namespace`
- **根因**：兼容别名放在 `namespace tinylib { ... }` 之外
- **修复**：移入 namespace 内

```cpp
// ❌
}  // namespace tinylib
using Q_Foo = Foo;   // 在 namespace 外，Foo 不在全局作用域
#endif

// ✅
using Q_Foo = Foo;   // 在 namespace 内
}  // namespace tinylib
#endif
```

### B.10 测试文件找不到头

**症状**：`fatal error: 'tc_common.h' file not found`
- **根因**：测试文件 include 路径未设置
- **修复**：在 Makefile 中 `TEST_CXXFLAGS += -I.`（从项目根 include）

---

## 附录 C：Worker 快速参考

### C.1 认领 Task 后的流程

```
1. 读 Task Card
2. 读 plan.md 里 Task Card 引用的章节（只读这些章节，不要通读）
3. 读对应 .h / .cpp（只读 Task Card 白名单里的文件）
4. 思考改动方案
5. 实施改动
6. 编译验证（make）
7. 跑测试（make test）
8. 跑 sanitizer（make asan）
9. 自检清单（§2.4）全绿
10. 提 commit（§2.7 格式）
11. 提 PR（描述包含：变更摘要、测试截图、自检清单结果）
12. 等 TeamLead 审核
```

### C.2 遇到问题的决策树

```
编译错误?
├─ 在 Task Card 白名单内?
│   ├─ 是 → 修（尝试 ≤ 3 次）
│   └─ 否 → STOP，报告 TeamLead
│
测试失败?
├─ 新增的测试?
│   ├─ 是 → 修测试或修实现
│   └─ 否（以前就失败）→ STOP，报告 TeamLead
│
Sanitizer 报告?
├─ 在本次改动引入?
│   ├─ 是 → 修
│   └─ 否 → 加入 `KNOWN_ISSUES.md`，TeamLead 裁决
│
需要改 plan.md 外的文件?
└─ STOP，报告 TeamLead（plan.md 是契约）
```

### C.3 推荐阅读顺序

| 任务类型 | 必读章节 |
|---|---|
| 任何任务 | §2 协作规范 + §4.2 命名 |
| Q_ 清除 | §6.0 + 对应 §6.X 文件条目 + 附录 B.1 |
| 补注释 | §4.7 注释规范 |
| 补测试 | §7.3 测试规范 + §7.4 对应测试清单 + 附录 B.10 |
| 跨平台修复 | §3.3 平台矩阵 + 附录 B.3 |
| 替换 `std::auto_ptr` | §5.3 + §6.U7 + 附录 B.2 |

---

## §11 应用场景规划（基于现有模块能力）

> 本章梳理 tinylib 当前模块组合可直接支撑的 **12 类工程化应用场景**。  
> 每个场景给出：依赖的核心模块、典型架构、扩展点、以及与现有模块的契合度分析。  
> **本章不涉及代码实现**，仅作顶层规划与未来 `examples/` 目录的选题参考。

---

### 11.1 多线程 TCP 服务器（Thread-per-Connection / Thread-Pool 模式）

**场景描述**：接受客户端 TCP 连接，每个连接分配一个线程（或复用线程池），处理请求后返回响应。适合中低并发、逻辑复杂的长连接场景。

**核心依赖模块**：

| 模块 | 用途 |
|---|---|
| `tinylib_socket.h` | TCP `accept` / `recv` / `send` 封装 |
| `tinylib_thread_pool.h` | 连接任务分发到线程池 |
| `tinylib_thread_mutex.h` / `tinylib_lock.h` | 共享资源保护 |
| `tinylib_logger.h` | 访问日志、错误日志 |
| `tinylib_config.h` | 端口、线程数、超时等参数读取 |
| `tinylib_exception.h` | 异常统一捕获 |

**典型架构**：

```
main()
  └─ Config::Load("server.conf")       // 读取配置
  └─ Socket::Listen(port)              // 绑定监听
  └─ ThreadPool::Start(N)              // N 个 worker 线程
  └─ loop:
       conn = Socket::Accept()
       ThreadPool::Post([conn]{ Handle(conn); })

Handle(conn):
  PackIn  → 反序列化请求  (tinylib_pack.h)
  process → 业务逻辑
  PackOut → 序列化响应   (tinylib_pack.h)
  conn.Send(response)
```

**扩展点**：替换 `PackIn/PackOut` 为 JSON（`tinylib_json.h`）可做 HTTP-like 文本协议服务器。

---

### 11.2 高性能 HTTP API 服务器（Linux epoll 模式）

**场景描述**：基于 `EpollServer` 的事件驱动 HTTP 服务，单进程支持数千并发连接，零阻塞。适合 Linux 生产环境的 REST API / 内部微服务。

**核心依赖模块**：

| 模块 | 用途 |
|---|---|
| `tinylib_epoll_server.h` | 事件驱动主循环，连接管理 |
| `tinylib_http.h` | `HttpRequest` 解析 / `HttpResponse` 构造 |
| `tinylib_json.h` | JSON 请求体解析 / 响应体序列化 |
| `tinylib_thread_pool.h` | CPU 密集型请求异步处理 |
| `tinylib_logger.h` | Structured access log |
| `tinylib_config.h` | 路由表、Worker 数等运行时配置 |

**典型架构**：

```
EpollServer
  ├─ onConnect    → 建立 HttpSession
  ├─ onRecv       → HttpRequest::Parse() → 路由分发
  │                 ├─ 轻量请求：直接在 epoll 线程处理
  │                 └─ 重量请求：Post 到 ThreadPool
  ├─ onSend       → HttpResponse::Build() → 发送
  └─ onClose      → 清理 HttpSession
```

**扩展点**：挂载 `tinylib_md5.h` / `tinylib_des.h` 实现请求签名验证；挂载 `tinylib_hashmap.h`（共享内存）实现跨进程 Session 缓存。

**平台限制**：仅 Linux（`EpollServer` 依赖 epoll；macOS 待 M2.4 kqueue 移植后解锁）。

---

### 11.3 分布式配置中心客户端

**场景描述**：从本地 `.conf` 文件或远端 HTTP 拉取配置，支持热更新（文件变更检测 + 回调通知），供多线程业务安全读取。

**核心依赖模块**：

| 模块 | 用途 |
|---|---|
| `tinylib_config.h` | INI 格式配置解析 |
| `tinylib_file.h` | 文件变更检测（`mtime` 轮询） |
| `tinylib_thread_rwlock.h` | 读写锁保护热更新 |
| `tinylib_singleton.h` | 全局唯一配置实例 |
| `tinylib_http.h` | 拉取远端配置（HTTP GET） |
| `tinylib_json.h` | 解析远端 JSON 配置 |
| `tinylib_timeprovider.h` | 定时轮询间隔控制 |

**典型架构**：

```
ConfigCenter::Instance()
  ├─ Load(path)         → Config::Parse()
  ├─ WatchThread        → 每 N 秒检查文件 mtime
  │   └─ 变更 → ReadLock → reload → WriteLock → swap
  └─ Get(key)           → ReadLockT → 返回值
```

**扩展点**：对接 etcd / Consul HTTP API，实现真正的分布式配置下发。

---

### 11.4 异步任务调度系统

**场景描述**：生产者将任务投入队列，后台线程池消费并执行，支持任务超时、优先级、结果回调。适合后台批处理、定时任务、异步 RPC 调用等场景。

**核心依赖模块**：

| 模块 | 用途 |
|---|---|
| `tinylib_thread_queue.h` | 线程安全任务队列（生产者-消费者） |
| `tinylib_timeout_queue.h` | 超时任务管理，到期自动触发 |
| `tinylib_thread_pool.h` | 任务执行 Worker 池 |
| `tinylib_functor.h` | 任务抽象为函数对象 |
| `tinylib_timeprovider.h` | 高精度时间戳，任务调度时钟 |
| `tinylib_logger.h` | 任务执行日志 |

**典型架构**：

```
Scheduler
  ├─ Submit(task, deadline)
  │   ├─ 放入 ThreadQueue（立即执行）
  │   └─ 放入 TimeoutQueue（延迟执行）
  ├─ WorkerLoop (ThreadPool)
  │   └─ Pop → Execute → Callback
  └─ TimeoutChecker (后台线程)
      └─ 扫描 TimeoutQueue → 超期任务 → Cancel / Retry
```

---

### 11.5 进程间通信（IPC）消息总线

**场景描述**：同一机器上多个进程通过共享内存 + 消息队列高速通信，零拷贝传递数据，避免 socket 开销。适合同机微服务、计算与 IO 分离架构。

**核心依赖模块**：

| 模块 | 用途 |
|---|---|
| `tinylib_shm.h` | System V 共享内存分配与映射 |
| `tinylib_mem_queue.h` | 共享内存上的持久消息队列 |
| `tinylib_sem_mutex.h` | 进程间信号量互斥（跨进程锁） |
| `tinylib_mmap.h` | 大数据块 mmap 映射 |
| `tinylib_pack.h` | 消息序列化 / 反序列化 |
| `tinylib_file_mutex.h` | 文件锁防止多进程写冲突 |

**典型架构**：

```
Producer 进程:
  ShmSegment shm(key, size)
  MemQueue&  mq = shm.GetQueue()
  SemMutex   sem(key)
  LockT lock(sem)
  PackOut → mq.Push(msg)

Consumer 进程:
  attach 同一 shm
  LockT lock(sem)
  mq.Pop() → PackIn → dispatch
```

---

### 11.6 内存数据库 / 缓存服务

**场景描述**：基于共享内存哈希表，提供进程重启数据不丢失的 K-V 缓存服务，支持多进程并发读写，类 Redis 功能但无网络开销。

**核心依赖模块**：

| 模块 | 用途 |
|---|---|
| `tinylib_hashmap.h` | 共享内存开放寻址 K-V HashMap |
| `tinylib_hashmap_compact.h` | 紧凑 HashMap，减少内存碎片 |
| `tinylib_multi_hashmap.h` | 一键多值映射（multimap 语义） |
| `tinylib_shm.h` | 底层共享内存管理 |
| `tinylib_thread_rwlock.h` | 多进程读写锁 |
| `tinylib_mem_chunk.h` | 自定义内存分配器 |
| `tinylib_timeprovider.h` | TTL 过期时间戳 |

**典型架构**：

```
CacheServer
  ├─ Init: Shm::Attach() → HashMap::Init(shm_ptr, capacity)
  ├─ Set(key, value, ttl)
  │   └─ WriteLock → HashMap::Set → 写入时间戳
  ├─ Get(key) → ReadLock → HashMap::Get → 检查 TTL
  └─ Evict   → 后台线程扫描过期项
```

---

### 11.7 日志收集与聚合服务

**场景描述**：多线程异步写本地日志，定期压缩归档，支持按大小 / 时间滚动，并可通过 HTTP 将日志批量推送到远端收集服务。

**核心依赖模块**：

| 模块 | 用途 |
|---|---|
| `tinylib_logger.h` | 核心：异步分级滚动日志 |
| `tinylib_file.h` | 日志文件枚举、归档、删除 |
| `tinylib_thread_queue.h` | 日志条目异步写入缓冲队列 |
| `tinylib_http.h` | 批量上报到远端日志平台 |
| `tinylib_json.h` | 结构化日志 JSON 格式化 |
| `tinylib_config.h` | 日志级别、滚动策略动态配置 |
| `tinylib_timeprovider.h` | 高精度日志时间戳 |

**扩展点**：对接 ELK / Loki / ClickHouse HTTP 写入接口，实现本地 → 远端双写。

---

### 11.8 HTTP 反向代理 / 负载均衡器

**场景描述**：接收客户端 HTTP 请求，按一致性哈希路由到后端节点，支持节点动态上下线、健康检查、故障剔除。

**核心依赖模块**：

| 模块 | 用途 |
|---|---|
| `tinylib_consistent_hash.h` | 一致性哈希路由后端节点 |
| `tinylib_http.h` | 解析入站请求 / 构造转发请求 |
| `tinylib_clientsocket.h` | 同步 HTTP 转发到后端 |
| `tinylib_epoll_server.h` | 高并发入口接收（Linux） |
| `tinylib_timeout_queue.h` | 请求超时管理 |
| `tinylib_bitmap.h` | 后端节点健康状态位图 |
| `tinylib_logger.h` | 转发日志、错误日志 |

**典型架构**：

```
LoadBalancer
  ├─ EpollServer → 接收客户端请求
  ├─ ConsistentHash::GetNode(request.url)
  │   └─ 检查 Bitmap → 节点是否健康
  ├─ TcpClient::Forward(node, request)
  └─ HealthChecker (后台线程)
      └─ 每 N 秒 HTTP GET /health → 更新 Bitmap
```

---

### 11.9 二进制协议 RPC 框架（轻量版）

**场景描述**：基于 TCP + `PackIn/PackOut` 实现定长/变长二进制帧 RPC，服务端注册方法，客户端同步 / 异步调用，支持请求-响应、单向通知两种模式。

**核心依赖模块**：

| 模块 | 用途 |
|---|---|
| `tinylib_pack.h` | 请求 / 响应二进制序列化 |
| `tinylib_socket.h` | TCP 连接管理 |
| `tinylib_thread_pool.h` | 服务端并发处理请求 |
| `tinylib_functor.h` | 方法注册表（函数对象映射） |
| `tinylib_hash_fun.h` | 方法名哈希，O(1) 路由 |
| `tinylib_timeout_queue.h` | 客户端异步调用超时管理 |
| `tinylib_logger.h` | RPC 调用链路日志 |

**协议帧格式**：

```
[ 4B magic ][ 4B method_id ][ 4B seq_id ][ 4B body_len ][ body(PackOut) ]
```

**扩展点**：替换 `PackIn/PackOut` 为 JSON，降低接入门槛；增加 `tinylib_md5.h` 做帧完整性校验。

---

### 11.10 文件同步 / 分发服务

**场景描述**：监听本地目录变更，将新增 / 修改文件通过 TCP 推送到多个远端节点，支持断点续传、MD5 校验、增量同步。

**核心依赖模块**：

| 模块 | 用途 |
|---|---|
| `tinylib_file.h` | 文件遍历、读取、`mtime` 变更检测 |
| `tinylib_mmap.h` | 大文件零拷贝读取 |
| `tinylib_md5.h` | 文件 MD5 完整性校验 |
| `tinylib_socket.h` | TCP 推送到远端节点 |
| `tinylib_thread_queue.h` | 待同步文件异步队列 |
| `tinylib_consistent_hash.h` | 分片分发到多节点 |
| `tinylib_logger.h` | 传输日志、差异日志 |

**典型流程**：

```
DirWatcher (轮询线程)
  └─ 扫描目录 → 发现 mtime 变更文件
  └─ MD5 计算 → 与远端 MD5 比对 (HTTP HEAD 或 TCP 协商)
  └─ 差异文件 → 放入 ThreadQueue
FileSender (ThreadPool)
  └─ MMap 读取 → 分块 TCP 发送 → 接收端 MD5 回确认
```

---

### 11.11 CGI / FastCGI Web 应用服务器

**场景描述**：接收来自 Nginx/Apache 的 CGI 请求，解析 URL 参数与 POST Body，执行业务逻辑后返回 HTML/JSON 响应。适合轻量 Web 后端、内部管理页面。

**核心依赖模块**：

| 模块 | 用途 |
|---|---|
| `tinylib_cgi.h` | CGI 环境变量解析、POST body 读取 |
| `tinylib_parsepara.h` | URL Query String / Form 参数解析 |
| `tinylib_json.h` | JSON 响应体序列化 |
| `tinylib_config.h` | 路由规则、数据库连接等配置 |
| `tinylib_base64.h` | Cookie / Authorization Header 解码 |
| `tinylib_md5.h` | 密码哈希、Session Token 生成 |
| `tinylib_logger.h` | 请求日志 |

**典型架构**：

```
CgiApp::Run()
  ├─ Cgi::GetMethod()     → GET / POST 判断
  ├─ ParsePara::Parse()   → 参数解析
  ├─ Router::Dispatch()   → 路由到 Handler
  │   └─ Handler 返回 Json / Html
  └─ Cgi::Output()        → 写 stdout → Nginx 返回给客户端
```

---

### 11.12 实时监控 / 指标采集 Agent

**场景描述**：驻守后台的 Agent 进程，定时采集系统 / 业务指标（CPU、内存、QPS、延迟分布），聚合后通过 HTTP 上报到监控平台（如 Prometheus Push Gateway / 自研 Collector）。

**核心依赖模块**：

| 模块 | 用途 |
|---|---|
| `tinylib_timeprovider.h` | 高精度采样时间戳 |
| `tinylib_thread_pool.h` | 并发采集多个指标源 |
| `tinylib_timeout_queue.h` | 定时采集调度（每 N 秒触发） |
| `tinylib_mem_vector.h` | 共享内存上滑动窗口指标缓冲 |
| `tinylib_json.h` | 指标序列化为 Prometheus / JSON 格式 |
| `tinylib_http.h` | POST 上报到远端 Collector |
| `tinylib_config.h` | 采集间隔、上报地址动态配置 |
| `tinylib_logger.h` | Agent 运行日志、采集异常记录 |

**典型架构**：

```
MetricsAgent
  ├─ CollectScheduler (TimeoutQueue, 每 N 秒)
  │   └─ ThreadPool → 并发采集 CPU / Mem / BizMetrics
  │   └─ MemVector  → 写入环形缓冲区（共享内存，零拷贝）
  ├─ Aggregator (独立线程)
  │   └─ 读 MemVector → 计算 P50/P99/Avg → Json 序列化
  └─ Reporter (TimeoutQueue, 每 M 秒)
      └─ HttpClient::Post(collector_url, metrics_json)
```

---

### 11.13 模块能力 × 场景覆盖矩阵

> 快速查阅：哪些模块被最多场景复用（核心模块），哪些场景覆盖了独特需求。

| 模块 | 11.1 | 11.2 | 11.3 | 11.4 | 11.5 | 11.6 | 11.7 | 11.8 | 11.9 | 11.10 | 11.11 | 11.12 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `tinylib_logger.h` | ✓ | ✓ | ✓ | ✓ | | | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `tinylib_config.h` | ✓ | ✓ | ✓ | | | | ✓ | | | | ✓ | ✓ |
| `tinylib_thread_pool.h` | ✓ | ✓ | | ✓ | | | | | ✓ | ✓ | | ✓ |
| `tinylib_thread_queue.h` | | | | ✓ | | | ✓ | | | ✓ | | |
| `tinylib_timeout_queue.h` | | | | ✓ | | | | ✓ | ✓ | | | ✓ |
| `tinylib_socket.h` | ✓ | | | | | | | | ✓ | ✓ | | |
| `tinylib_http.h` | | ✓ | ✓ | | | | ✓ | ✓ | | | | ✓ |
| `tinylib_epoll_server.h` | | ✓ | | | | | | ✓ | | | | |
| `tinylib_json.h` | | ✓ | ✓ | | | | ✓ | | | | ✓ | ✓ |
| `tinylib_hashmap.h` | | | | | | ✓ | | | | | | |
| `tinylib_shm.h` | | | | | ✓ | ✓ | | | | | | |
| `tinylib_consistent_hash.h` | | | | | | | | ✓ | | ✓ | | |
| `tinylib_pack.h` | ✓ | | | | ✓ | | | | ✓ | | | |
| `tinylib_md5.h` | | | | | | | | | ✓ | ✓ | ✓ | |
| `tinylib_file.h` | | | ✓ | | | | ✓ | | | ✓ | | |
| `tinylib_mem_queue.h` | | | | | ✓ | | | | | | | |
| `tinylib_timeprovider.h` | | | ✓ | ✓ | | ✓ | ✓ | | | | | ✓ |

**高复用模块**（被 ≥6 个场景使用）：`tinylib_logger.h`（11/12）、`tinylib_config.h`（6/12）、`tinylib_thread_pool.h`（6/12）。这三个模块是 tinylib 应用层的核心基础设施，API 稳定性要求最高。

---

### 11.14 examples/ 目录规划

后续在项目根目录下新建 `examples/` 目录，每个场景对应一个独立子目录：

```
examples/
├── 01_tcp_server/           # §11.1 多线程 TCP 服务器
├── 02_http_api_server/      # §11.2 HTTP API 服务器（Linux epoll）
├── 03_config_center/        # §11.3 配置中心客户端（热更新）
├── 04_task_scheduler/       # §11.4 异步任务调度系统
├── 05_ipc_message_bus/      # §11.5 共享内存 IPC 消息总线
├── 06_memory_cache/         # §11.6 内存数据库 / 缓存服务
├── 07_log_collector/        # §11.7 日志收集与聚合
├── 08_load_balancer/        # §11.8 HTTP 反向代理 / 负载均衡
├── 09_rpc_framework/        # §11.9 二进制协议 RPC 框架
├── 10_file_sync/            # §11.10 文件同步 / 分发服务
├── 11_cgi_webapp/           # §11.11 CGI Web 应用服务器
└── 12_metrics_agent/        # §11.12 实时监控指标采集 Agent
```

每个示例目录结构：

```
examples/01_tcp_server/
├── README.md        # 场景说明、依赖模块、编译运行方法
├── main.cpp         # 主程序入口
├── server.h/.cpp    # 核心逻辑
└── makefile         # 引用 ../../libtinylib.a
```

**实现优先级**（建议顺序，由简至复杂）：

| 优先级 | 示例 | 原因 |
|:---:|---|---|
| P0 | `01_tcp_server` | 最基础，验证 Socket + ThreadPool 集成 |
| P0 | `03_config_center` | 所有其他示例都需要它 |
| P1 | `04_task_scheduler` | 验证 TimeoutQueue + ThreadPool 组合 |
| P1 | `06_memory_cache` | 验证共享内存 HashMap 核心能力 |
| P1 | `09_rpc_framework` | 验证 Pack + Socket 协议层 |
| P2 | `02_http_api_server` | 依赖 Linux epoll，平台限制 |
| P2 | `05_ipc_message_bus` | 验证跨进程共享内存通信 |
| P2 | `07_log_collector` | 依赖 Logger 完善后 |
| P3 | 其余场景 | 依赖前置示例完成后递推 |

---

*Last updated: 2026-04-26*
*维护者：tinylib TeamLead*
*版本：v2（Opus 带 Sonnet 协作版）*
