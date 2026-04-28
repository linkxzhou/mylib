# Framework Comparison

| 场景 | 推荐框架 | 说明 |
|------|----------|------|
| 轻量跨平台事件驱动 | libevent | 成熟、可移植、API 稳定 |
| 极简 Linux 事件循环 | libev | 轻量，适合学习事件循环模型 |
| 跨平台异步 I/O | libuv | Node.js 底层模型，跨平台能力强 |
| C++ 异步模型 | Boost.Asio | 泛型异步编程，生态完善 |
| 企业级 Reactor 模式 | ACE | 模式丰富，依赖较重 |
| 嵌入式 Web 服务 | Mongoose | 单文件/轻量，易嵌入 |
| Facebook C++ Pipeline | Wangle | Pipeline 抽象，依赖 Folly |
| HTTP 专用服务器 | Proxygen | HTTP 语义完整，依赖复杂 |
| 无共享架构 | Seastar | 高性能，平台和依赖限制较多 |
| 协程网络库 | libco | Linux x86-64 适用，macOS 默认跳过 |

## 选择建议

- 学习事件驱动：从 `libevent` / `libev` 开始。
- 需要跨平台：优先 `libuv` 或 `Boost.Asio`。
- 需要完整 HTTP 能力：优先 `proxygen` 或 `mongoose`。
- 只在 Linux x86-64 实验协程：选择 `libco`。
