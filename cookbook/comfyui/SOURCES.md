# ComfyUI Cookbook 核验资料索引（SOURCES）

> **核验日期**：`2026-11-25（Asia/Shanghai）`
> **收录数量**：共 **45** 条高价值一手与生态主来源（`S01`–`S45`），其余已核验次级补充页面与检索过程见 [RESEARCH_NOTES.md](RESEARCH_NOTES.md)。
> **分类比例**：官方来源 **40 条**（88.9%：官方中文文档 34 条 + 官方英文独占索引 1 条 + 官方 GitHub 5 条）；社区生态来源 **5 条**（11.1%，均显式标注 `【社区】`）。
> **验证标准**：每一条均于 `2026-11-25（Asia/Shanghai）` 经真实 `WebFetch`（完整读取页面正文）、`cursor-github`（只读 API 读取仓库元数据/README）或 `curl` HTTP GET 核验，**无 404/失效链接、无反爬冒充正文、无虚构 Star 排名**。

---

## 一、官方中文文档（`S01`–`S34`，34 条）

| ID | 名称 | 来源链接 | 分类 | 用途与映射章节 | 核验方式与状态 | 版本敏感性与重要备注 |
|---|---|---|---|---|---|---|
| `S01` | ComfyUI 官方中文文档首页 | [ComfyUI 中文文档](https://docs.comfy.org/zh) | 官方中文文档 | 全局产品矩阵（ComfyUI / Desktop / Cloud / Registry / CLI / Router）总入口；`README`、`C01` | `WebFetch` 读取正文 (200) | 持续滚动更新；中文站（2,033 页）略少于英文站（2,349 页），缺页见 `S35` 与 `RESEARCH_NOTES.md` |
| `S02` | 系统要求与硬件支持矩阵 | [系统要求](https://docs.comfy.org/zh/installation/system_requirements) | 官方中文文档 | 硬件选型（NVIDIA CUDA 13.0/12.6、AMD ROCm 7.2/10.0、Intel XPU、Apple Silicon MPS、NPU、CPU）与 Python 3.13/3.14 兼容性；`C01`、`C15` | `WebFetch` 读取正文 (200) | 高敏感：明确 PyTorch >= 2.7、Mac 走 MPS 而非 MLX、**无官方 Docker 镜像** |
| `S03` | Comfy Desktop 概览 | [Comfy Desktop 概览](https://docs.comfy.org/zh/installation/desktop/overview) | 官方中文文档 | 桌面端安装架构、平台限制及资源管理；`C01` | `WebFetch` 读取正文 (200) | 高敏感：Windows x64/ARM64 **仅支持 NVIDIA GPU**；代码为 AGPL-3.0-or-later / 商业双许可 |
| `S04` | 手动安装指南 | [手动安装](https://docs.comfy.org/zh/installation/manual_install) | 官方中文文档 | Linux/macOS/Windows 源码手动安装、venv/conda 环境搭建与各 GPU Wheel 安装命令；`C01`、`C16` | `WebFetch` 读取正文 (200) | 中敏感：随上游 PyTorch/CUDA Wheel 版本更新 |
| `S05` | 更新 ComfyUI 与依赖修复 | [更新 ComfyUI](https://docs.comfy.org/zh/installation/update_comfyui) | 官方中文文档 | Stable vs Master 分支策略、便携版 `update/` 脚本风险提醒及 `frontend`/`workflow-templates`/`embedded-docs` 同步；`C01`、`C16` | `WebFetch` 读取正文 (200) | 高敏感：官方明确提醒慎用一键全量升级依赖批处理，避免损坏稳定环境 |
| `S06` | Comfy Cloud 官方云平台 | [Comfy Cloud](https://docs.comfy.org/zh/get_started/cloud) | 官方中文文档 | 云端 RTX 6000 Pro 规格、预装节点限制、并发/单次运行时上限与防火墙白名单；`C01`、`C12` | `WebFetch` 读取正文 (200) | 高敏感：**付费托管服务**；不支持任意未审核第三方自定义节点安装 |
| `S07` | 首次生图：从零搭建 SD 1.5 | [首次生图](https://docs.comfy.org/zh/get_started/first_generation) | 官方中文文档 | 新手最小 7 节点闭环与缺失模型报错恢复；`C03`、`C05` | `WebFetch` 读取正文 (200) | 低敏感：基础节点图经典不变 |
| `S08` | 节点、类型、模式与属性 | [节点基础概念](https://docs.comfy.org/zh/basic-concepts/nodes) | 官方中文文档 | 强类型插槽、连线配色、`Always`/`Never`/`Bypass` 状态与 Nodes 2.0 行为；`C03`、`A2` | `WebFetch` 读取正文 (200) | 中敏感：部分局部预览/画布特性依赖前端版本 |
| `S09` | 模型文件体系与共享路径 | [模型基础概念](https://docs.comfy.org/zh/basic-concepts/models) | 官方中文文档 | `models/` 目录树、`extra_model_paths.yaml`（通用）vs `extra_models_config.yaml`（桌面版）、`.safetensors`；`C02`、`A1` | `WebFetch` 读取正文 (200) | 中敏感：明确标注原生不支持 GGUF 格式 |
| `S10` | 内置模板与工作流加载 | [工作流模板](https://docs.comfy.org/zh/interface/features/template) | 官方中文文档 | 内置模板库、拖拽图像恢复工作流及 `properties.models` 模型下载信息机制；`C02`、`C04` | `WebFetch` 读取正文 (200) | 中敏感：依赖 `comfyui-workflow-templates` 包同步更新 |
| `S11` | 子图（Subgraph）与蓝图复用 | [子图与蓝图](https://docs.comfy.org/zh/interface/features/subgraph) | 官方中文文档 | 多节点封装为可复用子图、端口暴露与蓝图导出；`C04` | `WebFetch` 读取正文 (200) | 高敏感：新版前端核心特性，较老前端不支持蓝图发布 |
| `S12` | 局部重绘与遮罩编辑器 | [局部重绘教程](https://docs.comfy.org/zh/tutorials/basic/inpaint) | 官方中文文档 | Mask Editor、`VAE Encode (for Inpainting)` 及通用 vs 专用重绘模型区别；`C05` | `WebFetch` 读取正文 (200) | 低敏感：工作流逻辑稳定 |
| `S13` | LoRA 安装与链式叠加 | [LoRA 教程](https://docs.comfy.org/zh/tutorials/basic/lora) | 官方中文文档 | `Load LoRA` 模型/CLIP 双权重解耦与多 LoRA 串联；`C06` | `WebFetch` 读取正文 (200) | 低敏感：适用于 SD1.5/SDXL/Flux（需各自匹配基座） |
| `S14` | ControlNet 单条件与多条件混合 | [混合 ControlNet](https://docs.comfy.org/zh/tutorials/controlnet/mixing-controlnets) | 官方中文文档 | `Apply ControlNet` 链式叠加、`start_percent`/`end_percent` 时间分治；`C06` | `WebFetch` 读取正文 (200) | 中敏感：多数预处理需配合 `S42` |
| `S15` | 图像放大与增强选型 | [图像放大指南](https://docs.comfy.org/zh/tutorials/utility/image-upscale) | 官方中文文档 | 开源模型放大（ESRGAN/BSRGAN/SwinIR）、`Z-Image-Turbo 2K` 与闭源 API 放大对照；`C07` | `WebFetch` 读取正文 (200) | 高敏感：页内同时列出开源本地节点与付费 Partner 节点，需严格区分 |
| `S16` | 批处理生成、循环与设置网格 | [批处理指南](https://docs.comfy.org/zh/tutorials/basic/batch-generation) | 官方中文文档 | Queue Batch、`batch_size`、Data List、`Start/End Loop`、XY Grid 与 API 批跑；`C08` | `WebFetch` 读取正文 (200) | 中敏感：`Start/End Loop` 与部分 Grid 节点依赖较新 Core 版本 |
| `S17` | FLUX.2 Dev 多参考编辑 | [FLUX.2 Dev 教程](https://docs.comfy.org/zh/tutorials/flux/flux-2-dev) | 官方中文文档 | 4MP 产出、最多 10 张参考图融合及 `mistral_3_small_flux2_bf16` 配置；`C06`、`C10`、`A1` | `WebFetch` 读取正文 (200) | 高敏感：大模型高显存需求，使用前需确认官方仓库协议与许可 |
| `S18` | Qwen-Image-Edit-2511 多角度编辑 | [Qwen-Image-Edit-2511](https://docs.comfy.org/zh/tutorials/image/qwen/qwen-image-edit-2511) | 官方中文文档 | 角色与多人一致性编辑、3D 相机多角度 LoRA 与 4 步加速 LoRA；`C06`、`C10` | `WebFetch` 读取正文 (200) | 高敏感：短剧角色定妆与多机位重拍关键参考 |
| `S19` | Wan 2.2 视频生成（5B/14B/FLF2V） | [Wan 2.2 视频教程](https://docs.comfy.org/zh/tutorials/video/wan/wan2_2) | 官方中文文档 | 5B TI2V 轻量化与 14B MoE 双专家 T2V/I2V/FLF2V 首尾帧生成；`C09`、`C10`、`A1` | `WebFetch` 读取正文 (200) | 中敏感：Apache-2.0 开源；5B 版支持约 8GB 显存卸载运行（以官方页说明为据） |
| `S20` | Wan 2.1 VACE 统一视频编辑 | [Wan 2.1 VACE](https://docs.comfy.org/zh/tutorials/video/wan/vace) | 官方中文文档 | 1.3B/14B 统一参考生视频/V2V/局部编辑/首尾帧，`length-1` 整除 4 等强约束；`C09`、`C10` | `WebFetch` 读取正文 (200) | 高敏感：参数数学约束严格，写错维度必报错 |
| `S21` | LTX-2.5 音画同步与多镜头流水线 | [LTX-2.5 视频教程](https://docs.comfy.org/zh/tutorials/video/ltx/ltx-2-5) | 官方中文文档 | 原生音画同步、多镜头一致叙事与 Distilled-First Refinement (DFR) 两阶段；`C09`、`C10` | `WebFetch` 读取正文 (200) | 高敏感：依赖 Gemma 4 12B 等文本编码器，Lightricks 部分 HF 权重为 gated 仓库 |
| `S22` | SAM 3.1 视频与图像文本分割 | [SAM 3.1 分割教程](https://docs.comfy.org/zh/tutorials/utility/video-segment-sam3) | 官方中文文档 | 原生 SAM 3.1 Multiplex 节点文本提示视频分割抠像、32 token 上限与 `:N` 目标上限；`C10` | `WebFetch` 读取正文 (200) | 高敏感：需最新 ComfyUI Core (PR #13408+)；模型受 SAM License 约束 |
| `S23` | ACE-Step 1.5 本地 AI 音乐生成 | [ACE-Step 1.5 音频](https://docs.comfy.org/zh/tutorials/audio/ace-step/ace-step-v1-5) | 官方中文文档 | 本地开源配乐与歌曲生成（All-in-One 与拆分加载工作流）；`C10`、`A1` | `WebFetch` 读取正文 (200) | 中敏感：需对应 `text_encoders` 与音频 VAE |
| `S24` | Partner Nodes 付费 API 体系 | [Partner Nodes 总览](https://docs.comfy.org/zh/tutorials/partner-nodes/overview) | 官方中文文档 | 闭源第三方 API 节点机制、积分扣费、离线模式及 `--disable-partner-nodes` 禁用参数；`C07`、`C10`、`C12` | `WebFetch` 读取正文 (200) | 高敏感：**非本地免费节点**，必须联网登录 Comfy 账户并按次扣费 |
| `S25` | 工作流 API 格式规范 | [API 格式文档](https://docs.comfy.org/zh/development/api-development/workflow-api-format) | 官方中文文档 | UI 工作流 JSON 与 `Export (API)` 扁平执行字典的结构差异；`C04`、`C08`、`C11` | `WebFetch` 读取正文 (200) | 低敏感：服务端长期稳定契约 |
| `S26` | 输出文件工作流元数据 | [工作流元数据](https://docs.comfy.org/zh/development/api-development/workflow-metadata) | 官方中文文档 | PNG `tEXt`/EXIF/MP4/safetensors 内嵌机制与 `--disable-metadata` 隐私关闭；`C04`、`C08` | `WebFetch` 读取正文 (200) | 中敏感：商业交付/隐私保护需重点说明元数据擦除 |
| `S27` | ComfyUI Server HTTP/WS API 示例 | [Server API 示例](https://docs.comfy.org/zh/development/comfyui-server/api-examples) | 官方中文文档 | `/prompt` + `/ws` + `/history` + `/view` 与 `SaveImageWebsocket` 三种经典调用模式；`C11`、`A3` | `WebFetch` 读取正文 (200) | 中敏感：可与 `comms_routes`/`comms_messages` 配合 |
| `S28` | Comfy SDKs 与 `comfy-api-proxy` | [Comfy SDKs](https://docs.comfy.org/zh/development/api-development/sdks) | 官方中文文档 | `comfy-sdk` (Python)、`@comfyorg/sdk` (TS) 与自托管 v2 代理连接；`C11` | `WebFetch` 读取正文 (200) | 高敏感：新版 Comfy API v2 客户端体系 |
| `S29` | `main.py` 启动参数全量参考 | [CLI 启动参数](https://docs.comfy.org/zh/development/comfyui-server/startup-flags) | 官方中文文档 | 显存参数（`--lowvram`/`--reserve-vram`/`--async-offload`）、网络与元数据开关；`C11`、`C15`、`A3` | `WebFetch` 读取正文 (200) | 中敏感：按主仓库代码参数同步 |
| `S30` | `comfy-cli` 入门与自动化接口 | [Comfy CLI](https://docs.comfy.org/zh/comfy-cli/getting-started) | 官方中文文档 | 多实例环境安装、依赖检查、后台启动与 `--json` 脚本集成；`C12`、`C14` | `WebFetch` 读取正文 (200) | 中敏感：跨平台节点开发者与自动化工具必备 |
| `S31` | 自定义节点 V3 架构迁移指南 | [V3 迁移指南](https://docs.comfy.org/zh/custom-nodes/v3_migration) | 官方中文文档 | `comfy_api.latest`、`io.ComfyNode`、`define_schema`、`ComfyExtension` 与 `comfy_entrypoint`；`C03`、`C13` | `WebFetch` 读取正文 (200) | 高敏感：新节点开发推荐 V3 异步声明式接口 |
| `S32` | Comfy Registry 安全与发布标准 | [Registry 安全标准](https://docs.comfy.org/zh/registry/standards) | 官方中文文档 | 明确禁令（禁止 `eval`/`exec`、禁止运行时 `subprocess pip install`、禁止代码混淆）；`C14` | `WebFetch` 读取正文 (200) | 高敏感：违反红线会被下架或拒绝发布 |
| `S33` | ComfyUI-Manager 配置与安全级别 | [Manager 配置](https://docs.comfy.org/zh/manager/configuration) | 官方中文文档 | V3.38+ 路径迁移至 `/__manager/`、`config.ini`、`security_level`、`network_mode`、镜像环境变量；`C14`、`C16` | `WebFetch` 读取正文 (200) | 高敏感：生产内网与多人共享实例必配 |
| `S34` | 官方故障排查总览与二分法 | [故障排查总览](https://docs.comfy.org/zh/troubleshooting/overview) | 官方中文文档 | `--disable-all-custom-nodes` 插件冲突二分定位、OOM 排查起点；`C16` | `WebFetch` 读取正文 (200) | 低敏感：通用标准排错流程 |

---

## 二、官方英文独占索引（`S35`，1 条）

| ID | 名称 | 来源链接 | 分类 | 用途与映射章节 | 核验方式与状态 | 版本敏感性与重要备注 |
|---|---|---|---|---|---|---|
| `S35` | ComfyUI 官方模型与产品目录（EN-only） | [Comfy Catalog](https://docs.comfy.org/catalog/index) | 官方英文文档 | 面向 Agent/工程的 306+ 标准化模型与云/本地能力目录索引；`C02` | `WebFetch` 读取正文 (200) | **中文缺页核验**：`https://docs.comfy.org/zh/catalog/index` 实测返回 `404`，故保留英文权威源 |

---

## 三、官方 GitHub 仓库与示例库（`S36`–`S40`，5 条）

| ID | 名称 | 来源链接 | 分类 | 用途与映射章节 | 核验方式与状态 | 版本敏感性与重要备注 |
|---|---|---|---|---|---|---|
| `S36` | ComfyUI 官方主仓库 | [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) | 官方 GitHub | 核心引擎源码、依赖清单及原生量化/性能参数说明（GPL-3.0）；`C01`、`C02`、`C03`、`C13`、`C15` | `cursor-github` API 读取元数据与 README + `curl` 重定向核验 (200) | **组织迁移核验**：`comfyanonymous/ComfyUI` 已正式重定向至 `Comfy-Org/ComfyUI`；README 提示优先原生 `convrot int8` 并警惕伪加速参数 |
| `S37` | 官方工作流模板与蓝图仓库 | [Comfy-Org/workflow_templates](https://github.com/Comfy-Org/workflow_templates) | 官方 GitHub | 随产品分发的官方 JSON 工作流模板与 Subgraph 蓝图包（MIT）；`C04`、`C05`、`C09` | `curl` (200) + `WebSearch` 核验包结构 | 高敏感：通过 PyPI `comfyui-workflow-templates` 随前端同步发布 |
| `S38` | ComfyUI-Manager 官方仓库 | [Comfy-Org/ComfyUI-Manager](https://github.com/Comfy-Org/ComfyUI-Manager) | 官方 GitHub | 扩展安装、`cm-cli` 命令行与快照管理（GPL-3.0）；`C16` | `cursor-github` API 元数据 + `curl` (200) | 高敏感：新版由内置管理与独立配置协同，注意 V3.38+ 安全变更 |
| `S39` | Comfy MCP 官方仓库 | [Comfy-Org/comfy-mcp](https://github.com/Comfy-Org/comfy-mcp) | 官方 GitHub | 开源本地 ComfyUI MCP 服务器，供 Claude Code / Cursor 调用（AGPL-3.0-or-later / Commercial）；`C12` | `cursor-github` API 读取 README + `curl` (200) | 高敏感：原 `Comfy-Org/comfy-cloud-mcp` 已归档，云端 MCP 已统一至托管端点 |
| `S40` | 官方经典工作流示例库 | [comfyanonymous/ComfyUI_examples](https://github.com/comfyanonymous/ComfyUI_examples) | 官方 GitHub | 作者维护的经典核心工作流与含元数据可拖拽 PNG 示例；`C03`、`C05` | `cursor-github` API + `WebFetch` 对应 `github.io` 站点 (200) | 低敏感：不含第三方插件依赖，适合核对纯核心原语连线 |

---

## 四、社区自定义节点与第三方生态【社区】（`S41`–`S45`，5 条）

> **安全与边界声明**：以下均为社区/第三方开源仓库，**不属于 Comfy Core 官方代码**，无法在 Comfy Cloud 上任意安装；在生产环境安装前须自行审计 `requirements.txt`、检查许可证与外部二进制下载行为。

| ID | 名称 | 来源链接 | 分类 | 用途与映射章节 | 核验方式与状态 | 版本敏感性与重要备注 |
|---|---|---|---|---|---|---|
| `S41` | VideoHelperSuite（视频拆帧与封装） | [Kosinkadink/ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | 社区生态【社区】 | 视频加载拆帧、`Video Combine` 与多音轨 MP4/WebM/GIF 合成（GPL-3.0）；`C09`、`C10` | `cursor-github` API 元数据 + `curl` (200) | 活跃维护（截至 2026-11-24）；AI 短剧成片封装事实标准插件 |
| `S42` | comfyui_controlnet_aux（预处理器集） | [Fannovel16/comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux) | 社区生态【社区】 | Canny/Depth/OpenPose/Lineart 等 ControlNet 预处理器（Apache-2.0）；`C06` | `cursor-github` API 元数据 + `curl` (200) | 活跃维护（截至 2026-11-17）；官方 ControlNet 教程明确引用该库 |
| `S43` | ComfyUI-Impact-Pack（检测与精修） | [ltdrdata/ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) | 社区生态【社区】 | FaceDetailer/Ultralytics 检测局部修补与 `example_workflows` 范例（GPL-3.0）；`C07` | `cursor-github` API 元数据 + `curl` (200) | 活跃维护（截至 2026-11-25）；依赖额外检测权重，需单独核对模型来源 |
| `S44` | ComfyUI-GGUF（GGUF 量化加载） | [city96/ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) | 社区生态【社区】 | 为极低显存环境提供 GGUF 量化模型加载（Apache-2.0）；`C02`、`C15` | `cursor-github` API 元数据 + `curl` (200) | **官方提示**：ComfyUI 原生不支持 GGUF [S09]，官方建议优先采用原生量化（如 `fp8`/`convrot int8`）[S36] |
| `S45` | ComfyUI_IPAdapter_plus（参考引导插件） | [cubiq/ComfyUI_IPAdapter_plus](https://github.com/cubiq/ComfyUI_IPAdapter_plus) | 社区生态【社区】 | 经典 SD1.5/SDXL 图像参考引导插件（GPL-3.0）；`C06` | `cursor-github` API 读取 README + `curl` (200) | **维护预警**：仓库 README 明确自 2025-04-14 起处于 **maintenance-only（仅维护）模式**，新项目优先评估原生多参考模型 |
