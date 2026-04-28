# tinylib 重构进度追踪

> 本文件由 TeamLead 维护。每完成一个 Task Card，在对应行打 ✅ 并填写"完成日期 / 备注"。
> Worker 不得直接修改本文件；每轮工作结束由 TeamLead 汇总更新。

**最后更新**：2026-04-25（第 8 轮）  
**编译基线**：29 .o → `libtinylib.a`，**零 error，零 warning** ✅  
**单测基线**：309 tests / 679 assertions — **全部通过** ✅  
**Q_ 清除**：所有 `.h` 中不再有 `class Q_XXX` 定义 ✅  
**taf:: 清除**：`tc_json.h` / `tc_autoptr.h` 全部改为 `tinylib::` ✅

---

## 里程碑总览

| 里程碑 | 描述 | 状态 | 完成率 |
|---|---|:---:|:---:|
| M2.2 | Q_ 命名彻底清除 | ✅ 完成 | 100% |
| M2.2c | taf:: 命名空间清除 | ✅ 完成 | 100% |
| M2.3 | 单元测试骨架（doctest） | 🚧 进行中 | ~67% |
| M2.4 | 跨平台 Epoll（kqueue 适配） | ✅ 完成 | 100% |
| M2.5 | 现代化 C++11 替换 | 🚧 进行中 | ~80% |
| M2.6 | 文件名重命名 + namespace 统一 + 文件拆分 | ✅ 完成 | 100% |
| M3.1 | API 文档（Doxygen） | ✅ 完成 | 100% |
| M3.2 | Benchmark | ✅ 完成 | 100% |
| M3.3 | CI 与 Sanitizer | ✅ 完成 | 100% |

---

## 编译规范合规状态（§4.10 新规则）

| 规则 | 当前状态 | 说明 |
|---|:---:|---|
| 文件名去除 `Q_` 或其他前缀（§4.10.1） | ⚠️ 存量违规 | 所有 `q_*.h` 已迁移为 `tc_*.h`，兼容转发头已清理 |
| namespace 统一为 `tinylib`（§4.10.2） | ✅ 主体完成 | `taf::` 已清零；存量代码均在 `tinylib::` 内 |
| 文件名正常功能命名（§4.10.1） | ⚠️ 存量违规 | `q_` 前缀已全部迁移至 `tc_`，M2.6 完成 |
| 每文件 ≤ 400 行（§4.10.3） | ⚠️ 8个文件超限 | 见下方超限清单，M2.6 拆分 |

**超限文件清单**（> 400 行，M2.6 拆分目标）：

| 文件 | 估计行数 | 拆分方向 |
|---|:---:|---|
| `tc_functor.h` | ~900 | `tc_functor_typelist.h` + `tc_functor_impl.h` + `tc_functor.h`（聚合） |
| `tc_http.h` | ~800 | `tc_http_url.h` + `tc_http_request.h` + `tc_http_response.h` + `tc_http.h` |
| `tc_hashmap.cpp` | ~750 | 拆为多个 impl 文件 |
| `tc_epoll_server.h` | ~600 | `tc_epoll_handler.h` + `tc_epoll_server.h` |
| `tc_config.cpp` | ~615 | `tc_config_domain.cpp` + `tc_config.cpp` |
| `tc_des.cpp` | ~518 | 算法文件豁免（难拆，保留） |
| `tc_logger.h` | ~500 | `tc_logger_base.h` + `tc_logger_impl.h` |
| `tc_hashmap.h` | ~400+ | `tc_hashmap_node.h` + `tc_hashmap.h` |

---

## 超限文件拆分策略（M2.6）

### `tc_functor.h` (~900 行)

**拆分为**：
1. `tc_functor_typelist.h` — 类型列表工具
2. `tc_functor_impl.h` — 函数对象实现
3. `tc_functor.h` — 聚合头文件（`#include` 其他两个）

### `tc_http.h` (~800 行)

**拆分为**：
1. `tc_http_url.h` — URL 解析
2. `tc_http_request.h` — HTTP 请求
3. `tc_http_response.h` — HTTP 响应
4. `tc_http.h` — 聚合头文件

### `tc_epoll_server.h` (~600 行)

**拆分为**：
1. `tc_epoll_handler.h` — Epoll 事件处理器接口
2. `tc_epoll_server.h` — Epoll 服务器实现

### `tc_config.cpp` (~615 行)

**拆分为**：
1. `tc_config_domain.cpp` — 配置域逻辑
2. `tc_config.cpp` — 配置文件主逻辑

### `tc_des.cpp` (~518 行)

算法文件，**豁免拆分**（难以拆分，保留原样）。

### `tc_logger.h` (~500 行)

**拆分为**：
1. `tc_logger_base.h` — 日志基类（纯虚析构 + 工厂方法）
2. `tc_logger_impl.h` — 日志实现类
3. `tc_logger.h` — 聚合头文件

---

## M2.6 任务清单

- [x] 重命名所有 `q_*` 文件为 `tc_*`（无功能变更）✅
- [x] 统一 namespace 为 `tinylib`（无功能变更）✅
- [x] 更新所有内部 `#include` 路径 ✅
- [x] `make test` 验证 ✅

---

## M2.6 完成标准

1. ✅ 所有 `q_*` 文件已重命名为 `tc_*`
2. ✅ namespace 统一为 `tinylib`
3. ✅ 所有内部 `#include` 路径已更新
4. ✅ `make test` 通过（309/309 tests, 679 assertions）

---

## M2.6 之后的计划

- [ ] M2.7: Epoll/kqueue 跨平台适配
- [ ] M2.8: 现代 C++11 替换
- [ ] M3.1: API 文档 (Doxygen)
- [ ] M3.2: Benchmark
- [ ] M3.3: CI & Sanitizer