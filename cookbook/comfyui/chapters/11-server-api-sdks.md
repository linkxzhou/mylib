# C11 无头服务器、HTTP/WebSocket 与 Comfy SDK

> **优先级**：`P0` ｜ **前置知识**：`C04` ｜ **对应大纲**：[OUTLINE.md](../OUTLINE.md) `C11`
> **资料核验基准**：2026-11-25（Asia/Shanghai）。路由、消息字段、示例代码与 SDK 契约均对照 `[S25]` `[S27]` `[S28]` `[S29]` 及官方 `self-hosting` 页当前正文复核。
> **约定**：沿用 [`C01` 章首的全书统一约定](01-setup-hardware.md#全书统一约定阅读约定)。本书给出的代码骨架均来自官方示例页，**未在真实服务端运行** `[待实机核验]`。

## 本章目标

用脚本或后端服务稳定驱动 ComfyUI：会用经典 v1 HTTP/WS 协议、内存直传模式，以及统一本地与云端的 v2 SDK，并避免在「默认无鉴权」时把服务暴露出去。

![图 11-1　HTTP 与 WebSocket 的最小可靠闭环](../images/c11-http-ws.png)

*图 11-1　`/prompt` + `/ws` + `/history` + `/view` 的最小可靠闭环（本书绘制，依据 `S27` 整理；源文件 `images/src/c11-http-ws.dot`）。`client_id` 必须与提交时一致；判完成只认 `executing` 且 `node` 为空，缓存命中会缩短事件序列。*

## 本章 Recipe 导航

| ID | 解决的问题 | 能力来源 | 主要资料 |
|---|---|---|---|
| `R11-01` | 提交后如何可靠地等结果、取文件 | `[Comfy Core]` | `S25` `S27` |
| `R11-02` | 高频调用不想落盘 | `[Comfy Core]` | `S27` |
| `R11-03` | 一套代码跑本地与云端 | `[Comfy Core]` + `[官方 Proxy/SDK]` | `S28` |
| `R11-04` | 服务暴露到非回环地址的安全边界 | `[运维安全基线]` | `S27` `S29` |

---

### R11-01：Python 原生接入模式一：`/prompt` 提交 + `/ws` 监听 + `/history` & `/view` 下载

- **目标**：实现"提交 → 等待完成 → 下载输出"的最小可靠闭环，理解 `client_id` 与 WebSocket 状态消息。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装` 的自托管服务；默认地址 `127.0.0.1:8188` `[S27]`；需先按 `R04-01` 导出 **API 格式**工作流 `[S25]`。示例依赖 Python 标准库与 `websocket-client`（`pip install websocket-client`）`[S27]`。

- **节点与能力来源分类**：`[Comfy Core]`（经典 v1 协议，语言无关）`[S27]`。

- **前置模型与许可来源**：沿用 `R03-01` 的 SD 1.5 checkpoint；工作流中 `CheckpointLoaderSimple.ckpt_name` 需与本机文件名一致 `[S27]`。

- **操作步骤与关键连线**：

  1. **三种官方模式选一** `[S27]`：

     | 模式 | 做法 | 适用 |
     |---|---|---|
     | 仅 HTTP（提交即忘） | `POST /prompt`，稍后自行查输出 | 不需立即取结果 |
     | **WS + History（官方推荐）** | WS 等完成 + `/history/{prompt_id}` 取输出清单 + `/view` 下载 | 简单性与可靠性最佳平衡 |
     | `SaveImageWebsocket` | 图像经 WS 二进制帧直传，不落盘 | 交互式应用，见 `R11-02` |

  2. **提交**：`POST http://127.0.0.1:8188/prompt`，负载 `{"prompt": <API 格式图>}`；推荐同时带 `client_id` 与 `prompt_id`（官方 WS 示例用 `uuid.uuid4()` 生成两者）`[S27]`。提交前可在内存里改 `prompt["3"]["inputs"]["seed"]`、`prompt["6"]["inputs"]["text"]` 等字段 `[S27]`。
  3. **建立 WS**：`ws://127.0.0.1:8188/ws?clientId={client_id}`；`client_id` 必须与提交时一致，否则收不到该任务的事件 `[S27]`。
  4. **判定完成**：循环 `ws.recv()`，文本帧解析 JSON；当 `message["type"] == "executing"` 且 `data["node"] is None` 且 `data["prompt_id"] == 自己的 prompt_id` 时表示**执行完成**，退出循环 `[S27]`。二进制帧是生成过程预览图，此模式直接跳过 `[S27]`。
  5. **取结果**：`GET /history/{prompt_id}` → 遍历 `history["outputs"]` 各节点的 `images[]`，对每个 `filename` / `subfolder` / `type` 调 `GET /view?filename=...&subfolder=...&type=...` 取字节 `[S27]`。仅 HTTP 模式（用 `SaveImage` 节点）也靠 `/view` 取回写盘的图片 `[S27]`。
  6. **错误定位**：完整端点与消息字段以官方 `comms_routes` / `comms_messages` 页为准 `[S27]`；提交前用 `GET /object_info` 校验所有 `class_type` 与输入名 `[S25]` `[S27]`。

- **工作流与 API 文件占位清单**：`workflows/R11-01.api.json`（来源：`R03-01` 工作流 `文件 → 导出工作流 (API)` `[S25]`）；`scripts/R11-01-ws-history.py`（状态：`模板待实机导出`，骨架来自官方 `websockets_api_example.py` `[S27]`）。

- **关键参数与调参边界**：`client_id` 一致性是 WS 事件路由的关键 `[S27]`；`seed` 与提示词是**提交前在 API JSON 内改写**，不是运行时参数 `[S27]`。缓存命中会跳过已执行节点，`executing` 事件序列会变短，判完成只认 `node is None` `[S27]` `[S29]`。

- **成功验收标准**：提交返回成功；WS 收到对应 `prompt_id` 的完成事件；`/history` 返回至少一个 `images` 条目；`/view` 字节能被 Pillow 正常打开 `[待实机核验]`。

- **常见失败与定位**：
  - WS 收不到事件：`clientId` 与提交时的 `client_id` 不一致，或 WS 建立在提交之后错过消息 `[S27]`。
  - 提交了 UI 工作流 JSON 报结构错误：必须用 `导出工作流 (API)`，见 `R04-01` `[S25]`。
  - `/history` 无输出：任务失败或 `Save Image` 节点未执行，检查服务端日志与节点模式 `[S08]`。
  - 报未知节点/端口：与 `/object_info` 不一致 `[S27]`。

- **成本与安全提醒**：本地 v1 协议免费；**服务默认没有身份验证** `[自托管文档]`，暴露到非回环地址前按 `R11-04` 加固。API JSON 内含提示词，纳入日志/版本库前脱敏 `[S26]`。

- **参考资料**：`[S08]` `[S25]` `[S26]` `[S27]` `[S29]` `[自托管文档]`（`C01` 章首已登记）。

---

### R11-02：内存直传无落盘模式：`SaveImageWebsocket` 获取实时图像流

- **目标**：让生成结果经 WebSocket 二进制帧直接送到调用方内存，避免高频 API 反复写 `output/` 造成磁盘 IO 瓶颈。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装`；工作流必须用内置节点 `SaveImageWebsocket` **代替** `Save Image` `[S27]`。

- **节点与能力来源分类**：`[Comfy Core]`（内置节点，无需自定义插件）。

- **前置模型与许可来源**：沿用 `R11-01` 的 SD 1.5 checkpoint。

- **操作步骤与关键连线**：

  1. **替换输出节点**：在 API 格式图中把输出节点的 `class_type` 改为 `"SaveImageWebsocket"`，`inputs` 只保留 `images`（如 `["8", 0]`）；官方示例给该节点使用的键为 `"save_image_websocket_node"` `[S27]`。
  2. **提交并取 `prompt_id`**：`POST /prompt` 时带 `client_id`，从响应 JSON 读 `prompt_id`（官方示例 `queue_prompt(prompt)["prompt_id"]`）`[S27]`。
  3. **接二进制帧**：循环中若 `ws.recv()` 返回的不是 `str`，则是二进制帧；先依据最近一次 `executing` 消息的 `data["node"]` 判断是否来自 `save_image_websocket_node`，再取 **`out[8:]`**——官方注释说明"前 8 字节是类型/元数据，剩余是图片数据" `[S27]`。
  4. **结束条件**：`executing` 且 `data["node"] is None` 且 `prompt_id` 匹配时退出循环；返回收集到的图片字节 `[S27]`。
  5. **适用场景**：官方把此模式定位为"图片不写磁盘直接送达的交互式应用" `[S27]`；若需要长期归档或复用元数据恢复工作流，仍应走 `R11-01` 的 `Save Image` + `/history` `[S26]`。

- **工作流与 API 文件占位清单**：`workflows/R11-02.api.json`（来源：`R11-01.api.json` 替换输出节点后另存，状态：`待实机导出`）；`scripts/R11-02-ws-images.py`（骨架来自官方 `websockets_api_example_ws_images.py` `[S27]`）。

- **关键参数与调参边界**：`out[8:]` 的 8 字节偏移来自官方示例 `[S27]`，**不要自行猜测其它帧格式**；二进制预览帧与 `SaveImageWebsocket` 图像帧都走同一 WS，需用 `current_node` 区分 `[S27]`。

- **成功验收标准**：`output/` 目录未新增该次结果文件；调用方内存收到可解码图像；完成事件被正确识别且循环退出 `[待实机核验]`。

- **常见失败与定位**：
  - 收到的是预览图而非最终图：未用 `current_node` 过滤，把采样过程预览帧当成输出 `[S27]`。
  - 解码失败：漏掉了 `out[8:]` 偏移，或把二进制帧当 JSON 解析 `[S27]`。
  - 仍有文件写盘：工作流里还留着 `Save Image` 节点 `[S27]`。
  - 输出 PNG 无工作流元数据：内存直传模式不经保存节点，按 `R04-02` 另行归档配方 `[S26]`。

- **成本与安全提醒**：本地免费；大图像经 WS 传输会占用内存与带宽，需自行设上限；WS 服务同样默认无鉴权 `[自托管文档]`。

- **参考资料**：`[S26]` `[S27]` `[S29]` `[自托管文档]`。

---

### R11-03：使用 `comfy-api-proxy` + `comfy-sdk` / `@comfyorg/sdk` 统一本地与云端调用

- **目标**：一套 Python/TypeScript 代码在自托管 ComfyUI 与 Comfy Cloud 之间切换，只改基础 URL。

- **适用环境与版本基线**：`手动安装` / `Portable` / `Desktop`（本地代理）与 `Cloud`；SDK 当前版本 `0.5.0`，Python ≥3.10、Node ≥22 `[S28]`；Comfy API v2 为版本化 HTTP API，`v2` 内只做增量扩展 `[S28]`。

- **节点与能力来源分类**：`[Comfy Core]` + `[官方 Proxy/SDK]`（`comfy-api-proxy` 开源）；Cloud 运行属 `[Comfy Cloud 付费资源]`。

- **前置模型与许可来源**：本地沿用 `R11-01` 的 checkpoint；Cloud 使用平台预装模型 `[S06]`；输入资产句柄按内容哈希惰性上传 `[S28]`。

- **操作步骤与关键连线**：

  1. **安装**：`pip install comfy-sdk` / `npm i @comfyorg/sdk` `[S28]`。自托管 v2 API 由 `comfy-api-proxy` 提供 `[S28]`：
     ```bash
     pip install comfy-api-proxy
     comfy-api-proxy
     export COMFY_BASE_URL="http://127.0.0.1:8189"
     ```
     **`COMFY_BASE_URL` 是环境变量，不是构造函数参数**；未设置或为空即用 `https://cloud.comfy.org` `[S28]`。
  2. **三种基础 URL** `[S28]`：Comfy Cloud `https://cloud.comfy.org`（必填 API 密钥）；Comfy API 部署 `https://<deployment>.run.comfy.app`（必填密钥）；自己的 ComfyUI `http://127.0.0.1:8189`（默认不需要密钥，可选静态 bearer 令牌）。
  3. **最小调用**（官方示例骨架）`[S28]`：
     ```python
     from comfy_sdk import Comfy
     client = Comfy(api_key="comfyui-...")
     wf = client.workflows.from_file("workflow_api.json")
     asset = client.assets.from_file("photo.png")
     wf.set_input("10", "image", asset)
     job = client.run(wf)
     for output in job.get_outputs("9"):
         output.to_file(output.name)
     ```
     `"10"` / `"9"` 是 API JSON 中的节点 ID；资产句柄是**惰性的**，本地哈希后仅当服务器没有这些字节才上传，相同输入重跑不产生额外上传成本 `[S28]`。
  4. **不要混淆两个接口**：`Comfy()` 同时承载 **Cloud v2 工作流客户端**（`client.workflows` / `assets` / `jobs`）与 **Router**（`client.models`，详见 `R12-03`）；TypeScript 中 `comfy`（小写命名空间）是 Router，`Comfy`（类）是 Cloud 客户端且**没有 `.models`** `[S28]`。`run()` 提交并等待终态，`submit()` 只提交 `[S28]`。
  5. **幂等键陷阱**：`submit()` / `run()` 每次生成新的 `Idempotency-Key`；**Cloud v2 对该键是"重复即拒绝，而非重放"**，用同一键第二次请求会得到 `422 idempotency_key_reuse` 而不是返回第一个任务。把 `submit()` 套进天真的重试循环会造成**多次扣费**；正确做法是持久化 `key` 与 `job_id`，遇到 `IdempotencyKeyReuse` 用 `client.jobs.get(job_id)` 找回任务 `[S28]`。键 24 小时后过期 `[S28]`。**Router 的同名请求头契约不同**（见 `R12-03`）`[S28]`。
  6. **事件与结果**：`job.events()` 产出 `Progress` / `Preview` / `OutputReady` / `StatusChange`，断线自动重连并回退轮询；但官方强调"该流用于呈现进度，**轮询任务才是权威来源**" `[S28]`。Cloud 客户端上**没有** `subscribe()` `[S28]`。
  7. **错误类别**：仅 Comfy API 部署的任务带 `error.category`（`invalid_input`、`content_refused`、`out_of_gpu_memory`、`missing_model_or_node`、`workflow_logic`、`other`），**Comfy Cloud 不设置该字段**，任务列表也不含；未知值按 `other` 处理 `[S28]`。

- **工作流与 API 文件占位清单**：`workflows/R11-03.api.json`（来源：`R11-01.api.json`）；`scripts/R11-03-sdk.py` / `R11-03-sdk.ts`（状态：`模板待实机导出`，骨架来自 `[S28]`）。

- **关键参数与调参边界**：`COMFY_BASE_URL` 每次构造客户端时读取；`api_key` 仅限关键字参数（旧版位置参数会抛 `TypeError`）`[S28]`；`getDownloadUrl()` 返回约 6 小时有效的签名 URL，长期展示需重新托管字节或按需重新生成 `[S28]`。

- **成功验收标准**：同一份代码改 `COMFY_BASE_URL` 后分别在本地代理与 Cloud 跑通；重复提交同一 `idempotency_key` 得到 `422` 而非第二个任务；`job.events()` 能收到 `Progress` / `OutputReady` `[待实机核验]`。

- **常见失败与定位**：
  - 重试循环造成双重扣费：未持久化幂等键与 `job_id`，按第 5 步修正 `[S28]`。
  - `error.category` 为空：任务跑在 Comfy Cloud 上，官方明确该字段不设置 `[S28]`。
  - 调用了不存在的 `client.subscribe()`：Cloud 客户端无此方法，`submit()` 的等价等待是 `run()` `[S28]`。
  - 本地 8189 连不上：`comfy-api-proxy` 未启动，或 `COMFY_BASE_URL` 写成了 8188 `[S28]`。
  - 标签/任务列表报 `501 not_implemented`：Cloud 目前不支持，且自托管代理也不保存标签 `[S28]`。

- **成本与安全提醒**：Cloud 的 API 访问**需要付费订阅**，免费层级不含此功能 `[S28]`；密钥只放服务端；签名下载 URL 无需 API 密钥即可读取，勿长期存储或外泄 `[S28]`。

- **参考资料**：`[S06]` `[S25]` `[S27]` `[S28]`。

---

### R11-04：自托管服务鉴权与反代加固（警惕"ComfyUI 默认无内置认证"）

- **目标**：把"能访问端口"与"能提交工作流、读取输出"这两件事隔离开，形成最小反代安全检查单。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装` 的自托管服务；官方 `self-hosting` 页明确 **ComfyUI 服务器默认没有任何身份验证** `[自托管文档]`（`C01` 章首已登记该深链）。

- **节点与能力来源分类**：`[运维安全基线]`（**不是 ComfyUI 内置功能**，反代/鉴权由外部组件提供）。

- **前置模型与许可来源**：不适用（本 Recipe 不涉及模型权重）。

- **操作步骤与关键连线**：

  1. **默认只监听回环**：`--listen` 默认 `127.0.0.1`、`--port` 默认 `8188` `[S29]`；需要局域网访问时才不带值使用 `--listen`（监听 `0.0.0.0,::`）或指定具体 IP `[S29]`。
  2. **明确威胁模型**：绑定非回环地址后，任何能访问该端口的人都能提交工作流、读取 `output/` 结果、触发联网节点，且**无需登录** `[自托管文档]` `[S29]`。局域网暴露的便携版做法见 `R01-02`。
  3. **最小加固检查单**（运维建议，非官方内置能力 `[待实机核验]`）：

     | 项 | 建议 |
     |---|---|
     | 网络 | 服务只监听回环；仅反代对外暴露，端口不直接映射到公网 |
     | 鉴权 | 在 Nginx/Caddy 等反代层加 Bearer Token 或 mTLS，再转发到 8188 |
     | 传输 | 公网访问一律 HTTPS + WSS（`/ws` 也需反代支持 WebSocket 升级） |
     | 隔离 | 服务账户最小权限，`output/` 与 `input/` 目录单独挂载并限权 |
     | 计费 | 用 `--disable-partner-nodes` 或 `--offline` 避免被调用方触发付费节点 `[S29]` |
     | 排障 | 区分 `--disable-partner-nodes`（只禁付费节点）与 `--offline`（追加 CSP、影响前端外部资源）`[S29]` |

  4. **远端登录补充**：官方排障页提示"普通登录仅在从 localhost 访问时有效；局域网/远程访问需在 `platform.comfy.org/login` 生成 API 密钥，在登录对话框中使用或传 `--api-key`" `[S34]`。这是**账户登录**机制，不等于给服务加了鉴权 `[待实机核验]`。
  5. **多租户注意**：若部署中"任务结束即删除输出文件"，官方说明 `--force-output-rerun` 可在命中缓存时仍重写输出文件，且**API 节点被排除以避免重复付费调用** `[S29]`。

- **工作流与 API 文件占位清单**：`deploy/reverse-proxy.conf.example`（状态：`模板待实机导出`）；`deploy/security-checklist.md`（状态：`模板待实机导出`）。

- **关键参数与调参边界**：`--listen` / `--port` 是网络参数、不是性能开关 `[S29]`；`--offline` 会改变前端可加载的外部内容，排障时先检查启动参数 `[S29]`。

- **成功验收标准**：从非回环地址直连 8188 被拒；经反代并带凭据可提交与接收 WS 事件；无凭据请求被反代拒绝；付费节点在隔离参数下不可执行 `[待实机核验]`。

- **常见失败与定位**：
  - 直连仍能提交任务：端口仍对外映射或 `--listen` 未收回 `[S29]`。
  - WS 在反代后断开：反代未开启 WebSocket 升级/超时过短 `[S27]` `[待实机核验]`。
  - 反代后预览图消失：检查是否被 `--offline` 的 CSP 拦截 `[S29]`。
  - 非 localhost 登录失败：按官方提示改用 API 密钥登录 `[S34]`。

- **成本与安全提醒**：这是全书最关键的安全边界；**绝不要把未鉴权的 8188 直接暴露到公网**。付费节点在开放服务中可能被他人触发扣费，用 `--disable-partner-nodes` 隔离 `[S24]` `[S29]`。

- **参考资料**：`[S24]` `[S27]` `[S29]` `[S34]` `[自托管文档]`。
