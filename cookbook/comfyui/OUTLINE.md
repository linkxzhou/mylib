# ComfyUI 实战 Cookbook 详细大纲

> **结构概览**：共 **6 篇、16 章（`C01`–`C16`）、63 个问题导向 Recipe（`R01-01`–`R16-04`）**，另设 **3 个实战附录（`A1`–`A3`）**。
> **当前状态**：大纲与资料映射已完成（2026-11-25 Asia/Shanghai）；所有 Recipe 均标注来源依赖与待实机验证边界，正文将由后续 Agent 按 [WRITING_GUIDE.md](WRITING_GUIDE.md) 分批编写。

---

## 全书总览矩阵

| 篇目 | 章 ID | 章节名称 | 优先级 | 前置章 | 计划 Recipe 数 | 核心资料 ID |
|---|---|---|---|---|---:|---|
| 第一篇：环境与资产底座 | `C01` | 安装选型、硬件后端与云端定位 | `P0` | 无 | 4 | `S02` `S03` `S04` `S05` `S06` `S36` |
| 第一篇：环境与资产底座 | `C02` | 模型文件体系、目录共享与许可边界 | `P0` | `C01` | 4 | `S09` `S10` `S35` `S36` `S44` |
| 第二篇：核心机制与画布工作流 | `C03` | 节点图原语、数据类型与执行控制 | `P0` | `C01` `C02` | 4 | `S07` `S08` `S31` `S36` `S40` |
| 第二篇：核心机制与画布工作流 | `C04` | Workflow JSON、API 格式、元数据与子图封装 | `P0` | `C03` | 4 | `S10` `S11` `S25` `S26` `S37` |
| 第三篇：图像生成与可控编辑实战 | `C05` | 经典扩散流水线：文生图、图生图、重绘与扩图 | `P0` | `C02` `C03` | 4 | `S07` `S12` `S37` `S40` |
| 第三篇：图像生成与可控编辑实战 | `C06` | 风格与结构控制：LoRA、ControlNet 与参考编辑 | `P0` | `C05` | 5 | `S13` `S14` `S17` `S18` `S42` `S45` |
| 第三篇：图像生成与可控编辑实战 | `C07` | 图像放大、细节精修与多阶段管线 | `P1` | `C05` `C06` | 3 | `S15` `S24` `S43` |
| 第四篇：批处理、视频与 AI 短剧 | `C08` | 批处理生成、参数网格与实验复现 | `P1` | `C04` `C05` | 4 | `S16` `S25` `S26` |
| 第四篇：批处理、视频与 AI 短剧 | `C09` | 本地开源视频生成与后期增强管线 | `P0` | `C02` `C05` `C08` | 5 | `S19` `S20` `S21` `S37` `S41` |
| 第四篇：批处理、视频与 AI 短剧 | `C10` | AI 短剧专题：分镜、跨镜一致性与音画合成 | `P0` | `C06` `C08` `C09` | 5 | `S17` `S18` `S19` `S20` `S21` `S22` `S23` `S24` `S41` |
| 第五篇：工程化、API 与扩展开发 | `C11` | 无头服务器、HTTP/WebSocket 与 Comfy SDK | `P0` | `C04` | 4 | `S25` `S27` `S28` `S29` |
| 第五篇：工程化、API 与扩展开发 | `C12` | Comfy CLI、MCP 智能体与云端路由集成 | `P1` | `C01` `C11` | 3 | `S06` `S24` `S30` `S39` |
| 第五篇：工程化、API 与扩展开发 | `C13` | 自定义节点开发：V3 架构与后端张量契约 | `P1` | `C03` `C11` | 4 | `S31` `S36` |
| 第五篇：工程化、API 与扩展开发 | `C14` | 节点打包、安全合规与 Comfy Registry 发布 | `P1` | `C13` | 3 | `S30` `S32` `S33` |
| 第六篇：调优、排错与生产运维 | `C15` | 显存管理、性能调优与量化取舍 | `P0` | `C01` `C09` `C11` | 3 | `S02` `S29` `S36` `S44` |
| 第六篇：调优、排错与生产运维 | `C16` | 故障排查、版本治理与 Manager 安全运维 | `P0` | `C01` `C02` `C15` | 4 | `S04` `S05` `S33` `S34` `S38` |
| 附录 | `A1`–`A3` | 核心速查表（目录/节点模式/API 路由与端口） | `P2` | 全书 | — | `S08` `S09` `S27` `S29` |

---

## 第一篇：环境、安装与资产底座

### `C01` 安装选型、硬件后端与云端定位（优先级：`P0`）
- **章节目标**：帮助读者按硬件平台、技术栈和团队协作需求，在 Desktop、Windows Portable、手动安装与 Comfy Cloud 间做出正确选型，并避开平台已知限制（如 Desktop Windows 仅限 CUDA、macOS 走 MPS 而非 MLX、无官方 Docker 镜像）。
- **前置知识**：基本命令行操作与 Python 虚拟环境概念。
- **拟写 Recipes**：
  - `R01-01`：**跨平台安装决策树与首次启动验证**（对比 Desktop / Windows Portable / Manual / Comfy Cloud 四种形态及硬件后端：`NVIDIA CUDA 13.0/12.6`、`AMD Linux ROCm 7.2`、`AMD Windows ROCm 10.0`、`Intel Arc XPU`、`Apple Silicon MPS`、`CPU --cpu`）`[Comfy Core]`
  - `R01-02`：**Windows Portable 便携版安装与局域网受控暴露**（配置 `python_embeded` 环境变量、解决与系统 Python 冲突、用 `--listen` 与防火墙白名单安全暴露服务）`[Comfy Core]`
  - `R01-03`：**Linux / macOS 手动源码部署与虚拟环境隔离**（`venv` / `conda` 安装 PyTorch>=2.7、Python 3.13 推荐与 3.14 兼容性回退、依赖锁定）`[Comfy Core]`
  - `R01-04`：**Comfy Cloud 云端沙箱与本地环境协同分工**（梳理云端 RTX 6000 Pro 预装节点限制、单次运行/并发上限及大权重 Mac 用户何时切云端）`[Comfy Cloud 付费资源]`
- **可验证产物**：选型矩阵表、对应平台可复用的启动命令模板、局域网/云端端口与防火墙检查清单。
- **映射资料**：`S02` `S03` `S04` `S05` `S06` `S36`

### `C02` 模型文件体系、目录共享与许可边界（优先级：`P0`）
- **章节目标**：建立规范的模型目录结构，掌握多 ComfyUI 实例共享大体积模型权重的方法，理清 `.safetensors`、Gated 仓库与开源/非商用协议边界。
- **前置知识**：`C01`。
- **拟写 Recipes**：
  - `R02-01`：**搭建多版本共享模型库（`extra_model_paths.yaml` vs `extra_models_config.yaml`）**（在手动/便携版与 Desktop 版之间零拷贝复用 `checkpoints`、`diffusion_models`、`text_encoders`、`vae`、`loras`）`[Comfy Core]`
  - `R02-02`：**新版独立权重拆分存放规范（Diffusion / Text Encoder / VAE）**（纠正常见“把 Flux/Wan 主模型放进 `checkpoints/` 导致找不到”的错误，区分单文件 checkpoint 与分离组件模型）`[Comfy Core]`
  - `R02-03`：**模型格式安全与 GGUF 非原生边界处理**（`.safetensors` 抗 pickle 注入机制、内置工作流模型缺失自动补全、何时会触发 `ComfyUI-GGUF` 及官方为何建议优先使用原生量化）`[Comfy Core + 社区自定义节点可选]`
  - `R02-04`：**生产前模型许可与访问权限合规核查**（区分 Apache-2.0 / MIT、Flux.1 Dev 非商用、Hugging Face Gated 登录授权与闭源 Partner API 节点调用边界）`[规范与法务前置]`
- **可验证产物**：标准目录树模板、`extra_model_paths.yaml` 示范配置、模型许可自查表。
- **映射资料**：`S09` `S10` `S35` `S36` `S44`

---

## 第二篇：核心机制与画布工作流

### `C03` 节点图原语、数据类型与执行控制（优先级：`P0`）
- **章节目标**：让读者透彻理解 ComfyUI 有向无环图的执行逻辑、强类型插槽契约以及采样管线拆解，不再把连线当“黑盒”。
- **前置知识**：`C01`、`C02`。
- **拟写 Recipes**：
  - `R03-01`：**从零连线第一张 SD 1.5 文生图与缺失模型修复**（搭建 `Load Checkpoint → CLIP Text Encode → Empty Latent Image → KSampler → VAE Decode → Save Image` 最小闭环）`[Comfy Core]`
  - `R03-02`：**读懂插槽强类型与张量流动（`MODEL` / `CLIP` / `VAE` / `CONDITIONING` / `LATENT` / `IMAGE` / `MASK`）**（排查连线失败、理解为何 `CLIPSetLastLayer` 与 `VAE` 分流重要）`[Comfy Core]`
  - `R03-03`：**从一体化 `KSampler` 拆解到高级采样原语（`NOISE` / `SAMPLER` / `SIGMAS` / `GUIDER`）**（用 `SamplerCustomAdvanced` 与独立调度器实现自定义去噪流程，对接 Flux/Wan 等新架构）`[Comfy Core]`
  - `R03-04`：**使用 `Bypass` / `Never` / 局部执行与 Nodes 2.0 预览调试大图**（理解执行缓存命中规则、屏蔽分支对比效果、控制 >1024px 预览降采样）`[Comfy Core]`
- **可验证产物**：最小 7 节点闭环清单、插槽数据类型对照表、调试状态切换对照表。
- **映射资料**：`S07` `S08` `S31` `S36` `S40`

### `C04` Workflow JSON、API 格式、元数据与子图封装（优先级：`P0`）
- **章节目标**：打通可视化画布与工程化复用的桥梁——分清界面工作流 JSON 与 API Prompt JSON，安全利用图像/视频内嵌元数据，并学会用 Subgraph 和 APP 模式打包团队工作流。
- **前置知识**：`C03`。
- **拟写 Recipes**：
  - `R04-01`：**区分“保存工作流 JSON”与“导出 API 格式（`Export (API)`）”**（对比含 UI 坐标的完整 schema 与后端扁平执行字典，为批处理与 API 调用铺路）`[Comfy Core]`
  - `R04-02`：**从 PNG / WebP / MP4 / `.safetensors` 无损恢复工作流与隐私脱敏**（理解 `tEXt`/EXIF 容器嵌入机制、模板 `properties.models` 自动检索、何时开启 `--disable-metadata` 防止提示词与工作流外泄）`[Comfy Core]`
  - `R04-03`：**用子图（Subgraph）与蓝图（Blueprints）封装可复用模块**（把多节点采样或预处理组合成带自定义暴露端口的单节点，支持跨项目复用）`[Comfy Core]`
  - `R04-04`：**将复杂节点图发布为表单化的 APP 模式（APP Mode）**（四步配置 Inputs / Outputs / Preview / 默认视图，让非技术人员安全使用工作流）`[Comfy Core]`
- **可验证产物**：JSON 格式对比表、元数据开关核验单、Subgraph 封装命名约定。
- **映射资料**：`S10` `S11` `S25` `S26` `S37`

---

## 第三篇：图像生成与可控编辑实战

### `C05` 经典扩散流水线：文生图、图生图、局部重绘与扩图（优先级：`P0`）
- **章节目标**：掌握最常用的四大图像基线任务及其核心机理，理解 `denoise` 步数调度、遮罩边缘羽化与专用 Inpaint 模型的差异。
- **前置知识**：`C02`、`C03`。
- **拟写 Recipes**：
  - `R05-01`：**高可控文生图基线（SDXL / Flux.1 模型选型与提示词权重规范）**（对比传统正负提示词模型与 Flux 等无需负面提示词模型的管线差异）`[Comfy Core]`
  - `R05-02`：**图生图（Img2Img）与 `denoise` 步数重调度实战**（解释 `steps × denoise` 实际采样步数原理，解决“改不动”或“面目全非”问题）`[Comfy Core]`
  - `R05-03`：**局部重绘（Inpaint）与 Mask Editor 精准修图**（对比通用模型+`VAE Encode (for Inpainting)` 与专用 Inpaint 模型在接缝融合与结构保持上的表现）`[Comfy Core]`
  - `R05-04`：**画布外扩（Outpaint）与自然边缘衔接**（利用 `Pad Image for Outpainting` 设置四向扩边像素与 `feathering` 羽化参数）`[Comfy Core]`
- **可验证产物**：四大任务最小节点连接图描述、参数影响方向表、参考模板索引。
- **映射资料**：`S07` `S12` `S37` `S40`

### `C06` 风格与结构控制：LoRA、ControlNet 与参考编辑（优先级：`P0`）
- **章节目标**：掌握风格微调（LoRA）、空间结构约束（ControlNet）与当代原生态多参考图像编辑模型，明确哪些旧插件已进入维护模式、哪些能力已由原生架构接管。
- **前置知识**：`C05`。
- **拟写 Recipes**：
  - `R06-01`：**多 LoRA 链式叠加与权重解耦（`strength_model` vs `strength_clip`）**（控制画风与概念强度，避免权重过拟合导致画面崩坏）`[Comfy Core]`
  - `R06-02`：**ControlNet 结构锁定与多条件时间段混合（`start_percent` / `end_percent`）**（串联 Canny/Depth/OpenPose 预处理器，用前期锁构图、后期放开细节避免冲突）`[Comfy Core + 社区自定义节点 comfyui_controlnet_aux]`
  - `R06-03`：**使用 `FLUX.2 Dev` 实现多参考图融合与产品样机生成**（利用原生多参考图像输入能力对齐材质、主体与场景光影，注意其模型体量与非商用/许可限制）`[Comfy Core]`
  - `R06-04`：**使用 `Qwen-Image-Edit-2511` 做人物一致性编辑与 3D 相机多角度旋转**（借助 3D 相机控制与快速推理 LoRA 完成多视角定妆与材质替换）`[Comfy Core]`
  - `R06-05`：**传统 IP-Adapter Plus 的历史位置与迁移建议**（说明 `ComfyUI_IPAdapter_plus` 已处于 maintenance-only 状态，明确何时用于维护老 SD1.5/SDXL 管线、何时升级到原生参考编辑模型）`[社区自定义节点（仅维护模式）]`
- **可验证产物**：LoRA/ControlNet 参数调优表、新旧参考一致性方案选型对比表。
- **映射资料**：`S13` `S14` `S17` `S18` `S42` `S45`

### `C07` 图像放大、细节精修与多阶段管线（优先级：`P1`）
- **章节目标**：学会在“纯像素保真放大”与“潜空间重绘增细节”之间取舍，合理划分本地开源放大方案与付费商业 API 放大节点的适用场景。
- **前置知识**：`C05`、`C06`。
- **拟写 Recipes**：
  - `R07-01`：**模型放大（`Upscale Image (using Model)` + ESRGAN 系列）极速无幻觉放大**（面向文字、UI、线稿等要求绝对忠实原图的场景）`[Comfy Core]`
  - `R07-02`：**两阶段高分辨率精修与局部面部/手部修补（`Z-Image-Turbo 2K` 与 Impact Pack 生态位）**（先结构定稿再低 `denoise` 重采样补细节，对比核心检测重绘生态）`[Comfy Core / 社区自定义节点 ComfyUI-Impact-Pack 可选]`
  - `R07-03`：**本地放大 vs 付费 Partner 放大节点成本对比与切换开关**（评估商业闭源超分在人像皮肤纹理上的收益与积分消耗，演示 `--disable-partner-nodes` 隔离）`[Comfy Core vs 付费 Partner API]`
- **可验证产物**：放大路线选型决策表（保真优先 vs 细节重建优先）。
- **映射资料**：`S15` `S24` `S43`

---

## 第四篇：批处理、视频生成与 AI 短剧专题

### `C08` 批处理生成、参数网格与实验复现（优先级：`P1`）
- **章节目标**：把单次抽卡升级为可对比、可追溯的批量实验流程，覆盖 GUI 批处理、Loop/Grid 对比以及代码批跑的种子与元数据归档。
- **前置知识**：`C04`、`C05`。
- **拟写 Recipes**：
  - `R08-01`：**UI 队列批次（Queue Batch）与张量 `batch_size` 显存权衡**（区分多单次队列与单次多图并行张量对显存峰值及速度的影响）`[Comfy Core]`
  - `R08-02`：**使用 Data List 与 `Start Loop` / `End Loop` 遍历提示词与输入图目录**（实现画布内批量读图、批改重绘与统一导出）`[Comfy Core]`
  - `R08-03`：**XY 参数设置网格对比不同模型、CFG 与采样器**（固定 Seed 做单变量控制实验，生成带标签的拼图对照表）`[Comfy Core]`
  - `R08-04`：**构建可复现实验归档包（Seed + 环境变量 + `manifest.json`）**（结合输出文件元数据与 Git/模型校验和记录，保证数周后仍可复现结果）`[Comfy Core / 工程规范]`
- **可验证产物**：批处理方式选型矩阵、`manifest.json` 最小字段规范。
- **映射资料**：`S16` `S25` `S26`

### `C09` 本地开源视频生成与后期增强管线（优先级：`P0`）
- **章节目标**：全面掌握当前主流本地开源视频生成架构（Wan 2.2、Wan 2.1 VACE、HunyuanVideo 1.5、LTX-2.5）与视频后处理（VHS 封装、补帧、视频超分），明确帧率/分辨率/步进数学约束。
- **前置知识**：`C02`、`C05`、`C08`。
- **拟写 Recipes**：
  - `R09-01`：**`Wan 2.2`（5B TI2V 轻量化 vs 14B MoE）文生视频与图生视频管线**（根据显存体量选型，配置卸载与双阶段专家模型切换）`[Comfy Core]`
  - `R09-02`：**`Wan 2.1 VACE` 统一视频控制：参考主体生视频、动作迁移与局部重绘**（严格遵守 `length - 1` 被 4 整除、`batch_size = length - 2` 及宽高 16 倍数规则）`[Comfy Core]`
  - `R09-03`：**`HunyuanVideo 1.5` 消费级 24GB 显存 720p→1080p 空间超分管线**（配置基础生成 + Step Distillation / 超分两段式工作流）`[Comfy Core]`
  - `R09-04`：**`LTX-2.5` 音画同步、多镜头提示与 Distilled-First Refinement（DFR）管线**（利用两阶段粗生细修与原生多镜头连贯生成，注意 Hugging Face Gated 授权）`[Comfy Core]`
  - `R09-05`：**视频拆帧、音频混流封装（VHS）、帧插值（FILM/RIFE）与视频放大**（衔接 `ComfyUI-VideoHelperSuite` 的 `Video Combine` 与视频后处理节点）`[Comfy Core + 社区自定义节点 VideoHelperSuite / Frame Interpolation]`
- **可验证产物**：四大开源视频模型能力与约束对照表、视频参数数学校验清单（帧数/分辨率整除约束）。
- **映射资料**：`S19` `S20` `S21` `S37` `S41`

### `C10` AI 短剧专题：分镜、跨镜一致性与音画合成（优先级：`P0`）
> **专题定位**：将“角色定妆 → 多镜头分镜图 → 首尾帧/动作可控动态视频 → 视频抠像合成 → 本地配乐混音 → 粗剪导出”串成一条工业化可执行链，同时单列闭源商业视频 API（如 Seedance 2.5 / Kling 4.0）的客观对照。
- **前置知识**：`C06`、`C08`、`C09`。
- **拟写 Recipes**：
  - `R10-01`：**短剧角色定妆三视图与跨镜头视觉圣经（Visual Bible）生成**（用 `Qwen-Image-Edit-2511` / `FLUX.2 Dev` 从单张主设定图生成正/侧/背及不同服装/表情锚点图）`[Comfy Core]`
  - `R10-02`：**分镜关键帧批量生成与多角度机位重拍（Multi-Angle Reshoot）**（锁定场景风格与角色特征，批量产出各镜号首帧、尾帧关键图并人工筛图）`[Comfy Core]`
  - `R10-03`：**长镜头拼接与平滑转场：`FLF2V` 首尾帧 + `Wan 2.1 VACE` 运镜与替换**（用首尾帧连接前后镜头、用 VACE 完成局部道具替换或口型/动作段重绘）`[Comfy Core]`
  - `R10-04`：**短剧后期合成与配乐：`SAM 3.1` 文本分割抠像 + `ACE-Step 1.5` 本地 BGM + `VHS` 成片封装**（通过文本提示词提取视频前景人物合成场景，叠加 `ACE-Step 1.5` 配乐导出带音频 MP4 与剪辑序列）`[Comfy Core + 社区自定义节点 VideoHelperSuite]`
  - `R10-05`：**短剧制作商业闭源 API 对照（`Seedance 2.5` / `Kling 4.0` vs 本地开源管线）**（客观对比 30s 长镜、多图/视频/音频参考 `@ImageN` 与本地开源方案在隐私、定制性、积分成本与审核上的边界）`[付费 Partner API 对照]`
- **可验证产物**：AI 短剧标准资产目录约定（角色卡/分镜图/动态片段/音轨）、全链路节点接力图、开源 vs 商业 API 成本可控性对照表。
- **映射资料**：`S17` `S18` `S19` `S20` `S21` `S22` `S23` `S24` `S41`

---

## 第五篇：工程化、API 与扩展开发

### `C11` 无头服务器、HTTP/WebSocket 与 Comfy SDK（优先级：`P0`）
- **章节目标**：让工程师能够用脚本或后端服务稳定驱动 ComfyUI，掌握经典原生 v1 HTTP/WS 协议以及统一本地与云端的 v2 SDK (`comfy-api-proxy`)，并严防无鉴权暴露风险。
- **前置知识**：`C04`。
- **拟写 Recipes**：
  - `R11-01`：**Python 原生接入模式一：`/prompt` 提交 + `/ws` 监听 + `/history` & `/view` 下载**（处理 `client_id`、节点缓存命中跳过执行状态、二进制预览帧区分）`[Comfy Core]`
  - `R11-02`：**内存直传无落盘模式：`SaveImageWebsocket` 节点获取实时图像流**（避免高频 API 写入本地 `output/` 目录造成磁盘 IO 瓶颈）`[Comfy Core]`
  - `R11-03`：**使用 `comfy-api-proxy` + `comfy-sdk` / `@comfyorg/sdk` 统一本地与云端调用**（一套 TypeScript/Python 代码无缝在自托管 `127.0.0.1:8189` 与 Comfy Cloud 间切换）`[Comfy Core + 官方 Proxy/SDK]`
  - `R11-04`：**自托管服务鉴权与反代加固（警惕“ComfyUI 默认无内置认证”）**（配置仅监听回环、Nginx/Caddy Bearer Token 或 mTLS 反代及端口隔离）`[运维安全基线]`
- **可验证产物**：API 模式对比表、标准 HTTP/WS 状态机流转图、最小反代安全配置检查单。
- **映射资料**：`S25` `S27` `S28` `S29`

### `C12` Comfy CLI、MCP 智能体与云端路由集成（优先级：`P1`）
- **章节目标**：掌握用 CLI 自动化管理多个 Comfy 实例、通过 MCP 协议让 AI 编码或对话智能体直接驱动工作流，以及使用 Comfy Router 作为模型统一网关。
- **前置知识**：`C01`、`C11`。
- **拟写 Recipes**：
  - `R12-01`：**使用 `comfy-cli` 实现多工作区环境初始化、后台启动与 `--json` 脚本化输出**（无交互安装、检查节点依赖、触发导出）`[Comfy Core 官方工具]`
  - `R12-02`：**配置 `Comfy MCP` 连接 AI 智能体（本地开源版 vs Comfy Cloud 托管版）**（区分 Claude Code/Cursor 本地 MCP 与 `cloud.comfy.org/mcp` OAuth，明确何时建议 Mac 用户切云端）`[Comfy Core 官方工具 / Comfy Cloud]`
  - `R12-03`：**使用 `Comfy Router` 接入闭源/合作模型（REST 兼容与幂等重试 `Idempotency-Key`）**（统一结算积分、处理异步视频任务轮询与计费异常保护）`[付费 Comfy Cloud/Router API]`
- **可验证产物**：`comfy-cli` 常用自动化指令集、MCP 本地与云端连接决策表。
- **映射资料**：`S06` `S24` `S30` `S39`

### `C13` 自定义节点开发：V3 架构与后端张量契约（优先级：`P1`）
- **章节目标**：按照 ComfyUI 官方最新的 V3 节点规范编写高质量自定义节点，准确处理内置张量格式、自定义数据类型及前后端消息交互。
- **前置知识**：`C03`、`C11`、Python 与 PyTorch 基础。
- **拟写 Recipes**：
  - `R13-01`：**用 `comfy node scaffold` 创建最小 V3 节点（`io.ComfyNode` + `define_schema` + `comfy_entrypoint`）**（对比旧 V1 `INPUT_TYPES`/`FUNCTION` 字典模式与 V3 `ComfyExtension` 异步生命周期优势）`[Comfy Core 扩展机制]`
  - `R13-02`：**精准操作核心张量：`IMAGE [B,H,W,C]`、`LATENT [B,C,H,W]`、`MASK` 与 `AUDIO`**（避免通道轴与批次轴写反导致维度崩溃，遵循不修改只读输入张量原则）`[Comfy Core 扩展机制]`
  - `R13-03`：**高级端口属性与控制：`dynamic_prompts`、`lazy` 延迟求值与通配符/动态组合框**（实现按需跳过上游昂贵计算分支的逻辑节点）`[Comfy Core 扩展机制]`
  - `R13-04`：**向前端推送实时进度与兼容 APP 模式 / `Export (API)`**（使用 `PromptServer` 状态推送并避免破坏无头 API 序列化）`[Comfy Core 扩展机制]`
- **可验证产物**：V1→V3 迁移对照表、核心张量 Shape 速查表、最小 V3 节点代码结构模板。
- **映射资料**：`S31` `S36`

### `C14` 节点打包、安全合规与 Comfy Registry 发布（优先级：`P1`）
- **章节目标**：使自研自定义节点符合官方安全与工程化标准，能够随包附带工作流模板，并通过 CLI 或 GitHub Actions 发布到 Comfy Registry。
- **前置知识**：`C13`。
- **拟写 Recipes**：
  - `R14-01`：**配置 `pyproject.toml`、`comfy node init` 与 `.comfyignore` 瘦身发布包**（声明 `PublisherId`、语义化版本、依赖并排除测试素材/PSD/大文件）`[Comfy Registry 标准]`
  - `R14-02`：**随自定义节点包内嵌并自动注册 `example_workflows/` 模板**（让用户装好扩展后即可在模板面板零配置试用）`[Comfy Registry 标准]`
  - `R14-03`：**通过 Registry 安全红线审计与自动化 CI/CD 发布**（严禁 `eval`/`exec`/运行时 `subprocess` `pip install`/代码混淆，配置 `Comfy-Org/publish-node-action`）`[Comfy Registry 标准]`
- **可验证产物**：合规的 `pyproject.toml` + `.comfyignore` 模板、Registry 安全自审清单、CI 工作流模板。
- **映射资料**：`S30` `S32` `S33`

---

## 第六篇：性能调优、排错与生产运维

### `C15` 显存管理、性能调优与量化取舍（优先级：`P0`）
- **章节目标**：理解 ComfyUI 内置智能显存卸载引擎的原理，正确使用有限的调优参数，用官方基准工具实测对比，避免盲目复制网传无效加速参数。
- **前置知识**：`C01`、`C09`、`C11`。
- **拟写 Recipes**：
  - `R15-01`：**读懂 ComfyUI 默认显存策略与 `--lowvram` / `--novram` / `--reserve-vram` / `--async-offload` 边界**（何时让自动管理器接管、何时需显式保留系统显存给桌面/浏览器或开启异步卸载）`[Comfy Core]`
  - `R15-02`：**量化路线抉择：原生 `fp8` / `convrot int8` vs 社区 `GGUF`**（解释官方为何优先建议原生量化，以及低显存设备不得已选用 `ComfyUI-GGUF` 时的速度与兼容代价）`[Comfy Core vs 社区自定义节点]`
  - `R15-03`：**基于真实工作流的标准化性能基准测试（避开网传玄学启动参数）**（依据主仓提示剔除无依据的性能 flag，通过调整 `--cache-lru` 与 `--preview-method none` 在受控条件下观测提升）`[Comfy Core]`
- **可验证产物**：显存启动参数适用边界表、量化格式选型表、基准记录表模板（空数值，待实机填写）。
- **映射资料**：`S02` `S29` `S36` `S44`

### `C16` 故障排查、版本治理与 Manager 安全运维（优先级：`P0`）
- **章节目标**：建立系统化的排错能力（从张量维度报错到节点冲突二分定位），并规范生产级更新、快照回滚与 ComfyUI-Manager 安全配置。
- **前置知识**：`C01`、`C02`、`C15`。
- **拟写 Recipes**：
  - `R16-01`：**模型与架构维度报错速查定位**（快速识别 `4 vs 16` 通道、Flux/SDXL/Wan CLIP 错配、`VAE` 错配与图像分辨率未对齐整除导致的张量崩溃）`[Comfy Core]`
  - `R16-02`：**自定义节点冲突二分排查法与安全隔离启动**（先用 `--disable-all-custom-nodes` 验证内核干净，再通过 Manager 或逐批启停定位故障插件）`[Comfy Core + Manager]`
  - `R16-03`：**`ComfyUI-Manager` V3.38+ 安全加固与内网/离线模式配置**（配置 `config.ini` 的 `security_level`、`network_mode = offline`/`private`、镜像变量 `GITHUB_ENDPOINT`/`HF_ENDPOINT` 及 `/__manager/` 路由权限）`[Comfy Core 官方组件]`
  - `R16-04`：**安全升级与回滚实战（前端/模板包不同步与便携版批处理陷阱）**（区分 Stable 与 Master 分支、`comfyui-frontend-package` / `workflow-templates` / `embedded-docs` 同步更新，以及非官方 Docker 的风险边界）`[Comfy Core / 运维治理]`
- **可验证产物**：常见报错指纹速查表、Manager `config.ini` 安全配置模板、升级回滚 Checklist。
- **映射资料**：`S04` `S05` `S33` `S34` `S38`

---

## 附录（`A1`–`A3`，优先级：`P2`）

- **`A1` 模型目录与文件类型速查表**：完整对照 `ComfyUI/models/` 下各子目录（`checkpoints`、`diffusion_models`、`text_encoders`、`clip_vision`、`vae`、`loras`、`controlnet`、`upscale_models`、`audio_encoders` 等）与常见开源模型家族的对应关系 `[S09][S17][S19][S23]`。
- **`A2` 画布连线颜色、节点执行模式与快捷键速查卡**：汇总 `IMAGE`/`LATENT`/`MODEL`/`CLIP`/`VAE`/`MASK`/`AUDIO` 插槽颜色约定及 `Normal`/`Bypass`/`Never` 行为差异 `[S08]`。
- **`A3` 核心 HTTP / WebSocket API 路由与 `main.py` 高频启动参数索引**：汇总 `/prompt`、`/ws`、`/history`、`/view`、`/queue`、`/object_info` 及高频部署安全参数 `[S27][S29]`。
