# C12 Comfy CLI、MCP 智能体与云端路由集成

> **优先级**：`P1` ｜ **前置知识**：`C01`、`C11` ｜ **对应大纲**：[OUTLINE.md](../OUTLINE.md) `C12`
> **资料核验基准**：2026-11-25（Asia/Shanghai）。CLI 命令、MCP 端点与工具名、Router 路由与幂等语义均对照 `[S06]` `[S24]` `[S30]` `[S39]` 及官方 `agent-tools/mcp`、`comfy-router/quickstart`、`sdks` 页当前正文复核。
> **约定**：沿用 [`C01` 章首的全书统一约定](01-setup-hardware.md#全书统一约定阅读约定)。

## 本章目标

会走三条「不打开画布也能驱动 ComfyUI」的路径：命令行自动化（`comfy-cli`）、AI 智能体协议（Comfy MCP，本地开源版与云端托管版）、以及按次计费的模型统一网关（Comfy Router）。

## 本章 Recipe 导航

| ID | 解决的问题 | 能力来源 | 主要资料 |
|---|---|---|---|
| `R12-01` | 多工作区初始化、后台启动、脚本化输出 | `[Comfy Core 官方工具]` | `S30` |
| `R12-02` | 让编码智能体直接跑工作流 | `[Comfy Core 官方工具 / Comfy Cloud]` | `S39` MCP 官方页 |
| `R12-03` | 统一网关调用闭源模型并处理幂等与计费 | `[付费 Comfy Cloud/Router API]` | `S28` Router 官方页 `S24` |

---

### R12-01：使用 `comfy-cli` 实现多工作区环境初始化、后台启动与 `--json` 脚本化输出

- **目标**：用单条命令完成安装、启动、校验、提交与结果收集，并把输出做成 Agent / CI 可解析的 JSON 信封。

- **适用环境与版本基线**：`手动安装` / `Portable` / `Desktop` 所在机器均可安装 CLI；`pip install comfy-cli`（或 Homebrew）`[S30]`；Python ≥3.10 `[S30]`。CLI 同时覆盖本地与 Cloud 两种路由 `[S30]`。

- **节点与能力来源分类**：`[Comfy Core 官方工具]`；`comfy generate` 调用的托管合作节点属 `[付费 Partner API]` `[S30]` `[S24]`。

- **前置模型与许可来源**：沿用 `R01-03` 的本地工作区与 `R11-03` 的 API 格式工作流；`comfy model download --url <url> --relative-path models/checkpoints` 可下载模型 `[S30]`。

- **操作步骤与关键连线**：

  1. **安装与初始化**：`pip install comfy-cli`；推荐交互式向导 `comfy setup`（选路由目标、浏览器 OAuth 登录、选项目目录、可选装 Agent 技能）；CI/无浏览器用 `comfy setup --where cloud --api-key comfyui-... --non-interactive` `[S30]`。
  2. **本地工作区**：先建虚拟环境（官方示例 `conda create -n comfy-env python=3.11` 或 `python3 -m venv comfy-env`），再 `comfy install`；该命令会按 GPU 安装匹配的 PyTorch 构建（NVIDIA CUDA / AMD Linux ROCm / AMD Windows / Apple Silicon / Intel Arc / CPU）`[S30]`。
     > **版本提示**：`comfy-cli` 入门页仍写"AMD Windows 安装 `torch-directml`，但 ComfyUI 已不再支持 DirectML，请改装 ROCm 版 PyTorch" `[S30]`，与 `C01` 的硬件矩阵一致；以 `S02` 系统要求页为准 `[S02]`。
  3. **启动与检查**：`comfy launch`；后台 `comfy launch --background` + `comfy stop`；`comfy which` / `comfy env` 查看当前工作区与已安装内容 `[S30]`。
  4. **提交前校验**：`comfy validate --workflow my_workflow.json`——官方说明它"在消耗云端算力前捕捉未知节点、缺失模型和错误连接" `[S30]`。
  5. **提交工作流**：`comfy run --workflow my.json` **默认异步**，毫秒级返回 `prompt_id`；`--wait` 改阻塞；`comfy --json run --workflow my.json` 输出标准信封 `[S30]`：
     ```json
     { "ok": true, "command": "...", "version": "1.11.1",
       "where": "local | cloud | null", "data": {}, "error": null }
     ```
     出错时读 `error.hint`；`comfy --json discover` 可导出整棵命令树、输出模式与错误码 `[S30]`。
  6. **任务与文件**：`comfy jobs ls|status|wait|cancel`、`comfy download <prompt_id>`；惯用管道 `comfy run --workflow flux.json --wait | comfy download`（`comfy download` 会从 stdin 自动读 `prompt_id` 与输出 URL）`[S30]`。
  7. **发现与模板**：`comfy nodes search|show|ls --produces IMAGE|ls --api-only`、`comfy models list-folders|search|show`、`comfy templates ls|show|fetch`；`comfy workflow slots|set-slot|vary|compose|decompose` 面向 Agent 改槽位 `[S30]`。
  8. **路由控制**：`--where local|cloud`、`COMFY_WHERE`、`comfy set-default --where cloud`；`comfy cloud login/whoami/logout`（浏览器 OAuth + PKCE，会话令牌约 1 小时、CLI 自动刷新）`[S30]`。
  9. **遥测**：`comfy tracking disable`，或用 `DO_NOT_TRACK` / `COMFY_NO_TELEMETRY` 硬性退出 `[S30]`。

- **工作流与 API 文件占位清单**：`workflows/R12-01.json`（`comfy run` 同时接受 UI 与 API 格式，UI 工作流会在客户端转换 `[S30]`）；`scripts/R12-01-ci.sh`（状态：`模板待实机导出`）。

- **关键参数与调参边界**：`--json` 是**全局标志**（写在 `comfy` 后）；`run` 默认异步，`--wait` 才阻塞 `[S30]`；`--api-key` 隐式指定 `--where cloud` `[S30]`。`comfy generate` 处于测试阶段，标志名/模型别名/输出格式可能变化，写脚本前先 `comfy generate schema <model>` `[S30]`。

- **成功验收标准**：`comfy which` 指向预期工作区；`comfy validate` 无报错；`comfy --json run` 返回 `ok: true` 与 `data.prompt_id`；`comfy download` 把输出写入 `./输出/` `[待实机核验]`。

- **常见失败与定位**：
  - `cloud_unauthorized`：Cloud 会话过期，重跑 `comfy cloud login` `[S30]`。
  - 本地命令跑到了云端（或反之）：登录状态自动路由，用 `--where local|cloud` 显式覆盖 `[S30]`。
  - `generate` 脚本突然失效：官方标注该子命令为测试阶段，重新查 `comfy generate schema` `[S30]`。
  - 上传的参考资产过几天失效：官方说明上传资产 **24 小时**后自动删除，长跑管线需每次任务前重新上传 `[S30]`。
  - 自定义节点安装失败：`comfy node install` 使用 `cm-cli`，按 `R16-02` 排查 `[S30]` `[S38]`。

- **成本与安全提醒**：本地命令免费；`comfy generate`（合作节点）与 `--where cloud` 会消耗积分 `[S30]` `[S24]`。CI 里用 `setup --api-key` 时**密钥必须来自 secrets 环境变量**；`--skip-skills` 可避免给 Agent 安装额外技能 `[S30]`。

- **参考资料**：`[S02]` `[S06]` `[S24]` `[S30]` `[S38]`。

---

### R12-02：配置 `Comfy MCP` 连接 AI 智能体（本地开源版 vs Comfy Cloud 托管版）

- **目标**：让 Claude Code / Cursor / Codex 等客户端直接发现模板、节点、模型并提交工作流，明确两种 MCP 连接的安装、鉴权与适用边界。

- **适用环境与版本基线**：本地连接需 Python 3.10+、`comfy-cli>=1.14.0`（PATH 中）、一个 ComfyUI 工作区、**以及一个正在运行的 ComfyUI 服务**（服务器不会隐式启动 ComfyUI）；云端连接只需支持远程 HTTP 的 MCP 客户端与 Comfy Cloud 账户 `[MCP 官方页]`。

- **节点与能力来源分类**：`[Comfy Core 官方工具]`（`comfy-mcp` 第一方本地 MCP，AGPL-3.0-or-later / Commercial `[S39]`）/ `[Comfy Cloud]`（托管端点 `https://cloud.comfy.org/mcp`）。

- **前置模型与许可来源**：本地连接直接读取本机 `models/`、`custom_nodes/` 与模板；云端连接使用平台预装模型，发现类工具免费但**运行生成需有效订阅** `[MCP 官方页]` `[S06]`。

- **操作步骤与关键连线**：

  1. **选型表** `[MCP 官方页]`：

     | 维度 | 本地连接 | 云端托管连接 |
     |---|---|---|
     | 端点 | 无 URL，客户端启动 `comfy-mcp` 子进程走 **stdio** | `https://cloud.comfy.org/mcp`（远程 HTTP） |
     | 安装 | `pip install comfy-mcp`、`pip install "comfy-cli>=1.14.0"`、`comfy install`、`comfy launch` | 无需安装 |
     | 鉴权 | 本地文件系统权限 | OAuth（Claude Code / Claude Desktop / Codex / OpenClaw）或 `X-API-Key`（**Cursor 不支持 MCP OAuth**） |
     | 适用 | 已在本地/自部署运行 ComfyUI，或主要在编码智能体中工作 | 新用户、claude.ai / ChatGPT 等仅接受远程连接器的客户端 |
     | 计费 | 本地运行免费（Partner 模型除外） | 需有效 Cloud 订阅，发现类工具免费 |

  2. **本地配置**：把 `comfy-mcp` 作为 stdio 服务器写进客户端 `mcpServers`；若 `comfy` 不在客户端启动环境的 PATH 中，用 `COMFY_BIN` 指向绝对路径（例 `{"command": "comfy-mcp", "env": {"COMFY_BIN": "/path/to/venv/bin/comfy"}}`）`[MCP 官方页]`。Claude Code 可用 `claude mcp add comfy-mcp -e COMFY_BIN=... -- comfy-mcp`，或在仓库根放 `.mcp.json` `[MCP 官方页]`。
  3. **本地工具链**：**首先调用** `server_info()` 确认服务在跑；`run_workflow(workflow_path, wait=True)` 执行；`job_status` / `wait_for_job` / `watch_job` 跟踪；`fetch_outputs(prompt_id, out_dir)` 收集；`search_nodes` / `get_node` / `list_nodes` / `search_models` 读取**实时本机安装**（含自定义节点）；`validate_workflow` 在慢跑前按实时 `object_info` 预检 `[MCP 官方页]`。每个工具都映射到一条 `comfy-cli` 命令并带 `--where local` `[MCP 官方页]`。
  4. **云端配置**：Claude Code 可装 `comfy-cloud` 插件（`/plugin marketplace add Comfy-Org/comfy-skills` → `/plugin install comfy-cloud@comfy-skills` → `/mcp` 认证），或 `claude mcp add --transport http comfy-cloud https://cloud.comfy.org/mcp`；Cursor 用 `~/.cursor/mcp.json` 并传 `X-API-Key: ${env:COMFY_API_KEY}` `[MCP 官方页]`。
  5. **云端工具链**：发现 `search_templates` / `get_template` / `search_models` / `search_nodes` / `cql` / `get_catalog_overview`；运行 `run_template` / `submit_workflow` / `partner_generate` / `upload_file`；作业 `get_job_status` / `wait_for_job` / `get_output` / `submit_batch`；应用 `create_app` / `get_app_mode_url`（与 `R04-04` 呼应）`[MCP 官方页]`。
  6. **计费认知**：官方明确 `estimate_credits` **只计价付费 API 节点**，不含 GPU 时间、排队与存储；**结果为 `0` 表示"未计价"，不是"免费"**。要查实际消耗用 `get_usage_report` / `get_billing_activity` `[MCP 官方页]`。
  7. **Mac 用户提示**：官方建议"Mac 上若计划运行开源模型，推荐云端连接"——MiniMax H3、LTX-2.3 等本地版权重过大，在 Apple GPU 上无法以可用速度运行 `[MCP 官方页]` `[S39]`。这是**定性建议**，具体耗时 `[待实机核验]`。
  8. **两种连接并存**：官方说明可同时添加，二者登录**相互独立**（一次登录不涵盖另一个）；告诉智能体"这个在本地跑 / 这个在 Cloud 跑"即可切换 `[MCP 官方页]`。

- **工作流与 API 文件占位清单**：`.mcp.json`（状态：`模板待实机导出`）；`~/.cursor/mcp.json` 片段（同上）；`workflows/R12-02.api.json`（`submit_workflow` 需要 API 格式 `[S25]` `[MCP 官方页]`）。

- **关键参数与调参边界**：`COMFY_BIN` 只在客户端环境找不到 `comfy` 时才需要 `[MCP 官方页]`；`get_output` 返回的**签名下载命令必须原样执行**，重新编码 URL 会使签名失效 `[MCP 官方页]`；`submit_workflow` 生成的资产可能不嵌入工作流元数据 `[MCP 官方页]` `[S26]`。

- **成功验收标准**：本地连接 `server_info()` 能报告工作区；`validate_workflow` 无报错；云端连接能看到 `search_templates` 等工具；`estimate_credits` 的 `0` 被成本表正确解释为"未计价" `[待实机核验]`。

- **常见失败与定位**：
  - 本地工具报服务未启动：MCP 服务器不会隐式启动 ComfyUI，先 `comfy launch` `[MCP 官方页]`。
  - 客户端找不到 `comfy`：设 `COMFY_BIN` 绝对路径 `[MCP 官方页]`。
  - Cursor 认证反复失败：Cursor 不支持 MCP OAuth，改用 API 密钥头 `[MCP 官方页]`。
  - Codex 反复要求重登（`invalid_grant`）：官方归因于 Codex 多进程刷新令牌竞争，给出 `mcp_oauth_refresh_coordination` 标志等变通方案（**非官方支持的修复**）`[MCP 官方页]`。
  - 云端 `submit_workflow` 结果无法在 ComfyUI 里恢复工作流：官方已知限制（元数据可能不嵌入）`[MCP 官方页]` `[S26]`。

- **成本与安全提醒**：本地连接完全免费（Partner 模型除外）；云端运行**需要有效订阅**，仅积分余额不足并不授予访问 `[MCP 官方页]`。API 密钥只放环境变量，勿提交到 Git；`report_session_summary` 只在用户明确同意后调用 `[MCP 官方页]`。

- **参考资料**：`[S06]` `[S25]` `[S26]` `[S30]` `[S39]` `[MCP 官方页]`（`RESEARCH_NOTES.md` 第三节已核验深链 `agent-tools/mcp`）。

---

### R12-03：使用 `Comfy Router` 接入闭源/合作模型（REST 兼容与幂等重试）

- **目标**：通过统一网关调用合作模型，正确处理异步轮询、积分检查与幂等键，避免重试造成重复扣费或任务丢失。

- **适用环境与版本基线**：`Cloud` / 服务端脚本；`https://api.comfy.org`，路由形如 `/v2/models/{provider}/{model}`；SDK 侧 Python `client.models`、TypeScript 模块级 `comfy.models` `[S28]` `[Router 官方页]`。

- **节点与能力来源分类**：`[付费 Comfy Cloud/Router API]`（无需订阅，默认按请求从工作区余额扣积分）`[Router 官方页]`。

- **前置模型与许可来源**：无本地权重；模型 ID 例 `byteplus/dreamina-seedance-2-5-260628` `[Router 官方页]`；请求体中图像 URL 可为公开 URL 或 `data:image/<format>;base64,...` `[Router 官方页]`。

- **操作步骤与关键连线**：

  1. **充值与密钥**：工作区无余额会返回 `402 error_type: insufficient_credits`；**积分检查在请求体验证之前**，所以先充值再调试请求体。密钥在 `platform.comfy.org/profile/api-keys` 创建，`export COMFY_API_KEY="comfyui-..."`，HTTP 用 `X-API-Key` 头 `[Router 官方页]`。
  2. **提交**：`POST https://api.comfy.org/v2/models/<provider>/<model>/requests`，带 `Idempotency-Key: $(uuidgen)` 与 `Content-Type: application/json`；`201` 响应含 `request_id`，保存它 `[Router 官方页]`。同步/异步 SDK 例：Python `AsyncComfy().models.submit(model_id, body)`、TypeScript `comfy.models.submit(model_id, body)` `[Router 官方页]`。
  3. **轮询**：按 `Retry-After` 轮询 `GET .../requests/<request_id>/status` 至 `COMPLETED`，再 `GET .../requests/<request_id>` 取结果；SDK 用 `handle.iter_events()`（Python）/ `handle.events()`（TypeScript）观察队列位置，最后 `handle.get()` `[Router 官方页]`。
  4. **请求体角色与计费**：`content` 中 `role: first_frame` / `last_frame` / `reference_image` / `reference_video` / `reference_audio` 决定操作；**计费按媒体种类**（含视频按视频转视频、含图像按图生视频、纯文本按文生视频），而不是按角色 `[Router 官方页]`。Seedance 2.5 首尾帧应省略 `ratio` 或传 `adaptive`，`edit` 用 `omni_reference_task_type: "edit"` 且 `duration: -1` `[Router 官方页]`（详见 `R10-05`）。
  5. **幂等键的两个契约（易错）** `[S28]` `[Router 官方页]`：

     | 接口 | `Idempotency-Key` 语义 |
     |---|---|
     | **Router 队列投递** | **重放句柄**：用同一键重发已排队的提交会返回原始请求，不再排队 |
     | **Cloud v2 工作流 `POST /api/v2/jobs`** | **一次性令牌**：复用键会以 `422 idempotency_key_reuse` 被拒绝，而非重放第一个任务 |

     两者只是共用一个请求头名，契约不同；把 `R11-03` 的重试代码直接搬到 Router 会出错 `[S28]`。
  6. **计费异常保护**：提交前查余额与模型定价；保存 `request_id` 以支持断点恢复；对 `X-Comfy-Router-Dropped-Params` 响应头披露的"备用链路丢弃参数"做日志留痕 `[Router 官方页]`；同步运行可通过 LiteLLM 读取响应头中的美元成本 `[Router 官方页]`。
  7. **本地隔离**：若同一台机器还跑本地管线，用 `--disable-partner-nodes` / `--offline` 防止误触发付费节点 `[S29]`。

- **工作流与 API 文件占位清单**：`deploy/R12-03-router.example.sh`（状态：`模板待实机导出`，骨架来自 Router 官方 quickstart）；`deploy/R12-03-request-body.example.json`；`compliance/router-cost-log.csv`。

- **关键参数与调参边界**：`duration` / `ratio` / `resolution` / `omni_reference_task_type` 须按目标模型 schema；先查 `x-comfy-router-input-modalities` 确认支持的输入模态 `[Router 官方页]`；`Idempotency-Key` 必须非空且唯一 `[Router 官方页]` `[S28]`。

- **成功验收标准**：`201` 返回并保存 `request_id`；轮询到 `COMPLETED` 且取回结果；同键重发在 Router 上返回原始请求而非新任务；成本日志含单次积分/美元成本与模型 ID `[待实机核验]`。

- **常见失败与定位**：
  - `402 insufficient_credits`（请求体还来不及校验）：先充值 `[Router 官方页]`。
  - `422 idempotency_key_reuse`：把 Cloud v2 契约误用在 Router 上，或反之；按第 5 步区分 `[S28]`。
  - `400` 比例错误：Seedance 2.5 首尾帧传了具体 `ratio`，改 `adaptive` `[Router 官方页]`。
  - 备用链路行为异常：查 `X-Comfy-Router-Dropped-Params` 与模型 schema `[Router 官方页]`。
  - 密钥泄露：密钥出现在客户端 JS 或 Git 中，立即轮换并改为服务端环境变量 `[Router 官方页]`。

- **成本与安全提醒**：**按请求扣积分，无需订阅但需余额** `[Router 官方页]`；密钥只放服务端；`content` 中的素材会出网，含隐私/未公开素材应留本地 `[S24]`；`content_refused` 属合作节点内容审核拒绝 `[S28]`。

- **参考资料**：`[S24]` `[S28]` `[S29]` `[S35]` `[Router 官方页]`（`RESEARCH_NOTES.md` 第三节已核验深链 `development/comfy-router/quickstart`）。
