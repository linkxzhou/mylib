# ComfyUI 实战 Cookbook

> **当前阶段**：阶段 2 **已完成**（按 [WRITING_GUIDE.md](WRITING_GUIDE.md) 的 `WP1`–`WP5` 分包编写 + `WP6` 收口自检）。全书 **6 篇 / 16 章 / 63 个 Recipe + 附录 `A1`–`A3`** 已落盘于 `chapters/`。下一阶段（阶段 3）为实机核验与可运行资产导出，**尚未启动**。
> **仍然成立的边界**：**未运行本地工作流、未生成可运行 JSON 示例**。正文中所有 `.json` 均为占位路径（获取方式见各 Recipe 的"工作流与 API 文件占位清单"），共 202 处 `[待实机核验]` 标记，均未经真实 GPU / 实例验证。已加入的 10 张插图中，4 张界面截图均引自 ComfyUI 官方文档，**不是本书实机运行结果**（见 [插图说明](#插图说明)）。
> **资料核验基准**：2026-11-25（Asia/Shanghai）。
> **目标仓库位置**：`/Volumes/my/github/mylib/cookbook/comfyui/`。

---

## 本书定位与边界

本书面向希望从“能点开界面跑出图”进阶到“构建可复现、可自动化、可控成本的视觉生成管线”的开发者与创作者，基于 [ComfyUI 官方中文文档](https://docs.comfy.org/zh) [S01]、官方 GitHub 仓库 [S36]–[S39] 与社区主流节点生态 [S41]–[S45] 规划编写。

### 读者对象
1. **视觉创作者 / 短剧工作流搭建者**：需要会做生图控制、局部精修、视频首尾帧/多镜头与跨镜头一致性，并分清本地开源方案与云端付费节点的边界。
2. **AI 应用工程师 / 自动化管线开发者**：需要会用 `Export (API)`、图片/视频内嵌元数据、`comfyui-server` HTTP/WebSocket、Comfy SDK、`comfy-cli` 与无头部署。
3. **自定义节点作者**：需要熟悉 ComfyUI V3 节点架构（`io.ComfyNode`）、核心张量契约与 Comfy Registry 安全及发布规范。

### 必须守住的四条硬边界
1. **运行形态四分法**：严格区分 **Comfy Desktop**（桌面管理端）、**Windows Portable**（内嵌 Python 便携包）、**手动/自部署**（`git clone` + 独立虚拟环境）与 **Comfy Cloud**（官方托管云端 GPU），不把桌面版专属能力（如胶囊菜单 Storage 面板、构建管理与更新通道）外推到全平台 [S02][S03][S04][S06]。**校正**：旧版摘要中"Windows 桌面版仅限 CUDA"与官方当前正文不符，以 `R01-01` 的硬件矩阵为准。
2. **节点与算力成本三分法**：每个 Recipe 必须标注所用能力属于 **Comfy Core 原生开源节点**、**社区自定义节点（需自审代码与依赖）**，还是 **Partner Nodes / Comfy Cloud / Comfy Router（需 Comfy 账户与预付费积分）**，绝不将闭源付费 API 节点混称为本地免费功能 [S24][S06]。
3. **无实测不伪造**：本阶段未在本地 GPU 上执行任何工作流或测试脚本；后续 Agent 凡未亲手跑通的步骤、JSON、显存/耗时数字，不得写成“已实测通过” [WRITING_GUIDE.md](WRITING_GUIDE.md)。
4. **模型与代码许可留痕**：开源≠无限制商业可用（如 `FLUX.1 [dev]` 限非商用、`SAM 3.1` 遵循 SAM License、`Wan 2.2`/`VACE` 为 Apache-2.0、`ComfyUI` 主体为 GPL-3.0、`Comfy-Desktop` 与 `comfy-mcp` 为 AGPL-3.0-or-later 或商业双许可），每个 Recipe 必须单列模型来源与许可核验项 [S19][S20][S22][S36][S39]。

---

## 推荐学习路线

> 下表为全书完成后的完整阅读路径；可按读者目标直接跳读，逐章链接见 [已发布正文](#已发布正文)。

| 读者目标 | 建议阅读路径 | 关键输出物 |
|---|---|---|
| **30 分钟从零跑通** | `C01`（安装选型）→ `C02`（模型目录）→ `C03`（节点与数据类型）→ `C05`（文生图/图生图） | 首张带工作流元数据的本地出图 |
| **可控出图与修图** | `C04`（JSON 与子图）→ `C06`（LoRA/ControlNet/参考编辑）→ `C07`（放大与精修） | 可复用 Subgraph + 分阶段放大管线 |
| **视频与 AI 短剧专题** | `C08`（批处理与固定种子）→ `C09`（开源视频管线）→ `C10`（AI 短剧分镜、跨镜一致性与音画合成） | 分镜关键帧 → FLF2V/VACE → 配乐成片流程 |
| **工程化与 API 自动化** | `C04`（API 格式）→ `C11`（Server/SDK）→ `C12`（CLI/MCP/Router）→ `C15`/`C16`（显存与排错） | Python/TS 批处理脚本与排错手册 |
| **自定义节点开发** | `C03`（原语）→ `C13`（V1/V3 与张量契约）→ `C14`（安全规范与 Registry 发布） | 符合 V3 与安全标准的扩展包骨架 |

---

## 文件导航

| 文件 | 作用 | 状态 |
|---|---|---|
| [README.md](README.md) | 本书范围、读者定位、原则边界、学习路线与正文进度导航 | 持续更新（阶段 2 已加正文导航） |
| [OUTLINE.md](OUTLINE.md) | 全书 6 篇 16 章 63 个 Recipe 的结构化大纲（含优先级、依赖与 `Sxxx` 资料映射） | 已完成（阶段 1） |
| [SOURCES.md](SOURCES.md) | 45 条高价值一手与生态来源证据库（含 URL、分类、核验日期/方式与版本敏感性） | 已完成（阶段 1） |
| [WRITING_GUIDE.md](WRITING_GUIDE.md) | 后续编写 Agent 的统一 Recipe 模板、6 批认领包（`WP1`–`WP6`）、Done 条件与防幻觉规则 | 已完成（阶段 1） |
| [RESEARCH_NOTES.md](RESEARCH_NOTES.md) | 检索过程、组织迁移/重定向验证、`zh/en` 文档覆盖差异及已核验次级参考清单 | 已完成（阶段 1） |
| [chapters/](chapters/) | 正文 `C01`–`C16` 共 16 章 + 附录 `A1`–`A3`，17 个文件 / 3835 行 | **已完成（阶段 2）** |
| [images/](images/) | 插图：`*.png` 为本书原创流程图，`sourced/` 为官方文档引用截图，`src/` 为 Graphviz 源文件 | **已加入（2026-11-26）** |
| [tools/](tools/) | `diagrams.py` 生成流程图，`build_pdf.py` 合订渲染 PDF | **已加入（2026-11-26）** |
| [ComfyUI-Cookbook.pdf](ComfyUI-Cookbook.pdf) | 全书合订 PDF：A4 / 128 页，含封面、可点击目录（带页码）、126 条三级书签与 10 张插图 | **已生成（2026-11-26）** |

---

## 插图说明

本书只保留少量必要插图，共 **10 张**。目录组织参考 `cookbook/Personal-Agent-Cookbook`：原创图放 `images/` 根目录、Graphviz 源文件放 `images/src/`、引用截图放 `images/sourced/`、生成与合订脚本放 `tools/`；章节内用相对路径 `../images/...` 引用，每张图下方用斜体图注写明来源，引用截图另注版权归属。

### 原创流程图（6 张，本书绘制）

| 图号 | 文件 | 所在章节与内容 |
|---|---|---|
| 图 1-1 | `images/c01-form-factors.png` | `C01` 四种运行形态决策路径 |
| 图 3-1 | `images/c03-sampling-primitives.png` | `C03` 高级采样原语的五类输入 |
| 图 4-1 | `images/c04-json-formats.png` | `C04` UI 工作流 JSON 与 API 格式分工 |
| 图 5-1 | `images/c05-inpaint-outpaint.png` | `C05` 局部重绘与扩图的遮罩链路 |
| 图 10-1 | `images/c10-drama-pipeline.png` | `C10` AI 短剧资产流水线 |
| 图 11-1 | `images/c11-http-ws.png` | `C11` `/prompt` + `/ws` + `/history` + `/view` 闭环 |

重生成：`python3 tools/diagrams.py`（依赖 `dot` 与 `Pillow`），同时写出 `images/src/*.dot` 与 `images/*.png`。图采用统一的浅色纸面 + 墨蓝字 + 单一蓝色强调，并按 TB 折行控制宽度，保证 A4 合订时中文标签可读。

### 引用截图（4 张，来自 ComfyUI 官方文档）

| 图号 | 文件 | 官方来源页面 |
|---|---|---|
| 图 1-2 | `images/sourced/s-comfy-cloud-run.png` | [Comfy Cloud](https://docs.comfy.org/zh/get_started/cloud) `S06` |
| 图 2-1 | `images/sourced/s-comfy-missing-models.png` | [工作流模板](https://docs.comfy.org/zh/interface/features/template) `S10` |
| 图 3-2 | `images/sourced/s-comfy-minimal-workflow.png` | [首次生图](https://docs.comfy.org/zh/get_started/first_generation) `S07` |
| 图 5-2 | `images/sourced/s-comfy-inpaint-workflow.png` | [局部重绘教程](https://docs.comfy.org/zh/tutorials/basic/inpaint) `S12` |

> **边界声明**：4 张引用截图取自 ComfyUI 官方文档页面（图片由官方文档 CDN 提供），**版权归原作者所有，仅作说明性引用**，本书未做二次修改。它们**不是本书实机运行截图**：阶段 2 仍未运行本地工作流，全书 202 处 `[待实机核验]` 的结论不因插图而改变。各图图注已标注官方页面与 `Sxx` 编号；CDN 原始地址未编入 [SOURCES.md](SOURCES.md) 主表，故不单独登记为 `Sxx`。

### PDF 合订

`python3 tools/build_pdf.py`（依赖 `pandoc`、`weasyprint` CLI、`pypdf`）把 17 个章节合并为 `ComfyUI-Cookbook.pdf`：自动把章节内的 `../images/` 重写为合订 HTML 可解析的 `images/`，为图片与图注设置不跨页规则，并在渲染后删除临时 HTML。

---

## 正文进度与导航（阶段 2 已完成）

正文按 [WRITING_GUIDE.md](WRITING_GUIDE.md) 的 6 个写作包推进：`WP1` 为公共前置，`WP2`–`WP5` 并行推进，`WP6` 完成调优/排错两章、附录与全书收口自检。

| 写作包 | 覆盖章节 | 落盘文件 | 状态 |
|---|---|---|---|
| `WP1` 环境与核心机制底座 | `C01`–`C04` | `01-setup-hardware.md` ~ `04-json-metadata-subgraphs.md` | **已完成（16 个 Recipe）** |
| `WP2` 图像生成、控制与精修 | `C05`–`C07` | `05-basic-image-pipelines.md` / `06-lora-controlnet-reference.md` / `07-upscale-detailing.md` | **已完成（12 个 Recipe）** |
| `WP3` 批处理与本地开源视频 | `C08`–`C09` | `08-batch-reproducibility.md` / `09-open-video-pipelines.md` | **已完成（9 个 Recipe）** |
| `WP4` AI 短剧专题 | `C10` | `10-ai-short-drama-pipeline.md` | **已完成（5 个 Recipe）** |
| `WP5` 工程化 API、CLI/MCP 与扩展开发 | `C11`–`C14` | `11-server-api-sdks.md` / `12-cli-mcp-router-cloud.md` / `13-custom-nodes-v3.md` / `14-packaging-security-registry.md` | **已完成（14 个 Recipe）** |
| `WP6` 显存性能、排错运维与收口 | `C15`–`C16`、附录 `A1`–`A3` | `15-vram-performance.md` / `16-troubleshooting-ops.md` / `appendix-quick-reference.md` + 本 README | **已完成（7 个 Recipe + 3 个附录）** |

### 已发布正文

| 章节 | 文件 | 覆盖 Recipe |
|---|---|---|
| `C01` 安装选型、硬件后端与云端定位 | [chapters/01-setup-hardware.md](chapters/01-setup-hardware.md) | `R01-01`–`R01-04` |
| `C02` 模型文件体系、目录共享与许可边界 | [chapters/02-models-licenses.md](chapters/02-models-licenses.md) | `R02-01`–`R02-04` |
| `C03` 节点图原语、数据类型与执行控制 | [chapters/03-nodes-datatypes.md](chapters/03-nodes-datatypes.md) | `R03-01`–`R03-04` |
| `C04` Workflow JSON、API 格式、元数据与子图封装 | [chapters/04-json-metadata-subgraphs.md](chapters/04-json-metadata-subgraphs.md) | `R04-01`–`R04-04` |
| `C05` 文生图、图生图、局部重绘与扩图 | [chapters/05-basic-image-pipelines.md](chapters/05-basic-image-pipelines.md) | `R05-01`–`R05-04` |
| `C06` LoRA、ControlNet 与参考编辑 | [chapters/06-lora-controlnet-reference.md](chapters/06-lora-controlnet-reference.md) | `R06-01`–`R06-05` |
| `C07` 放大、细节精修与多阶段管线 | [chapters/07-upscale-detailing.md](chapters/07-upscale-detailing.md) | `R07-01`–`R07-03` |
| `C08` 批处理、参数网格与实验复现 | [chapters/08-batch-reproducibility.md](chapters/08-batch-reproducibility.md) | `R08-01`–`R08-04` |
| `C09` 本地开源视频生成与后期增强 | [chapters/09-open-video-pipelines.md](chapters/09-open-video-pipelines.md) | `R09-01`–`R09-05` |
| `C10` AI 短剧：分镜、跨镜一致性与音画合成 | [chapters/10-ai-short-drama-pipeline.md](chapters/10-ai-short-drama-pipeline.md) | `R10-01`–`R10-05` |
| `C11` 无头服务器、HTTP/WS 与 Comfy SDK | [chapters/11-server-api-sdks.md](chapters/11-server-api-sdks.md) | `R11-01`–`R11-04` |
| `C12` CLI、MCP 智能体与云端路由 | [chapters/12-cli-mcp-router-cloud.md](chapters/12-cli-mcp-router-cloud.md) | `R12-01`–`R12-03` |
| `C13` 自定义节点：V3 架构与张量契约 | [chapters/13-custom-nodes-v3.md](chapters/13-custom-nodes-v3.md) | `R13-01`–`R13-04` |
| `C14` 节点包工程化、安全红线与 Registry | [chapters/14-packaging-security-registry.md](chapters/14-packaging-security-registry.md) | `R14-01`–`R14-03` |
| `C15` 显存分级、量化与性能调优 | [chapters/15-vram-performance.md](chapters/15-vram-performance.md) | `R15-01`–`R15-03` |
| `C16` 排障、插件冲突、安全模式与版本治理 | [chapters/16-troubleshooting-ops.md](chapters/16-troubleshooting-ops.md) | `R16-01`–`R16-04` |
| 附录 `A1`–`A3` 速查表 | [chapters/appendix-quick-reference.md](chapters/appendix-quick-reference.md) | 模型目录 / 节点类型 / 启动参数与路由 |

> **阅读约定**：每个 Recipe 统一含"目标 / 适用环境与版本基线 / 节点与能力来源分类 / 前置模型与许可来源 / 操作步骤与关键连线 / 工作流与 API 文件占位清单 / 关键参数与调参边界 / 成功验收标准 / 常见失败与定位 / 成本与安全提醒 / 参考资料"。四种运行形态（`Desktop` / `Portable` / `手动安装` / `Cloud`）与三类能力来源（`Comfy Core` / 社区自定义节点 / 付费 Partner API）逐 Recipe 显式标注；界面术语首次出现写作 `中文译名（Official Name）`。

> **`WP6` 全书收口自检结果**：
> - **结构**：6 篇 / 16 章 / **63 个 Recipe**，逐章逐 ID 与 [OUTLINE.md](OUTLINE.md) 对齐；17 个 `chapters/*.md` 文件共 **3835 行**。
> - **模板**：11 个必需字段命中 **693 = 63 × 11**，无缺字段；四种运行形态、三类能力来源、模型与许可表在每个 Recipe 内显式列出。
> - **防幻觉**：共 **202 处** `[待实机核验]`；未手写任何冒充可导入工作流的复杂节点图 JSON，所有 `.json` / `.csv` / `.sh` 均为占位路径并注明"由官方模板导出 / 待实机导出"；未编造显存、耗时、一致性成功率或质量倍率；凡引用官方数值均带来源与硬件条件（`S20` 的 RTX 4090、`S23` 的 A100/3090、`S36` 的 GGUF 倍率、`S15` 的云端放大基准）。
> - **插图（阶段 2 补录）**：10 张图 = 6 张原创流程图 + 4 张官方文档引用截图；`images/src/` 保留 6 个 `.dot` 源文件，引用截图均在图注标明官方页面、`Sxx` 编号与版权归属，且明确不是本书实机截图。
> - **链接与术语**：全书互链使用相对路径；界面术语首次出现写作 `中文译名（Official Name）`；Markdown lint 无报错。

> **资料校正与口径冲突记录（全书 8 处，详见对应章节）**：
> ① `SOURCES.md` 的 `S03` 摘要"Windows 仅支持 NVIDIA"与 Desktop 概览页当前正文（推荐 NVIDIA/AMD、ARM64 本地构建需 NVIDIA）不一致，以后者为准（`R01-01`）；但 `troubleshooting/overview` 页仍写"Windows 桌面版仅支持 CUDA/NVIDIA"，属**官方文档内部口径不一致**，实操 `[待实机核验]`。
> ② 大纲"WebP / `.safetensors` 可无损恢复工作流"应限定为**动画 WebP** 与**由包含工作流元数据的节点写入的** `.safetensors`（`R04-02`）。
> ③ Nodes 2.0 大图预览降采样所需前端版本在 `S08`（1.61.3+）与 `S10`（示例 1.24.4）口径不一致（`C03` 章首）。
> ④ `S14` 混合 ControlNet 页只讲链式叠加与强度平衡，**未给出** `start_percent` / `end_percent`；进阶参数按本机 `/object_info` 核对（`R06-02`）。
> ⑤ `S20` VACE 页顶部标注"本篇文档需要更新"，Inpainting / Outpainting / 首尾帧等节仍为 `[待更新]`；正文按模板备注执行并标待核验（`R09-02`）。
> ⑥ `startup-flags` 页写 `--lowvram`"启用动态 VRAM 时无效"，而 `troubleshooting/overview` 仍把它列为 OOM 排障首位；以本机 `--help` 与启动日志为准（`R16-01`）。
> ⑦ Registry `publishing` 页写 `Icon` 最大 800x400px，`specifications` 页写 400x400 正方形，**两页冲突**（`R14-01`）。
> ⑧ 大纲把 `SECURITY.md` 列为发布必填项，官方 `specifications` / `publishing` 页**未列为必填**，只要求许可证合规与安全标准（`C14` 章首）。

> **补充来源标记登记**：`[自托管文档]`、`[APP 模式官方页]`、`[工作流 JSON v1.0 Schema]`、`[MCP 官方页]`、`[Router 官方页]`、`[官方页]`（HunyuanVideo 1.5 教程）均属 [RESEARCH_NOTES.md](RESEARCH_NOTES.md) 第三节已核验的次级深链，未编入 `SOURCES.md` 的 `S01`–`S45` 主表，故不使用 `Sxx` 编号；对应 URL 见各章章首与附录末尾。

---

## 与仓库内相邻目录的关系

- 本仓库另有 `AI短剧/` 与 `thirdparty/` 中的短剧技能资料；本 Cookbook 的 `C10`（AI 短剧专题）聚焦 **ComfyUI 图像/视频/音频节点管线与工程复现**，可作为短剧分镜与动态视频生成阶段的底层执行手册，不重复替代剧本编排技能。
- 各文件均使用相对路径互链，不依赖特定本机路径或私有环境变量。
