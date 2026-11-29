# 资料检索过程、取舍记录与待核验说明（Research Notes）

> **调研基准日期**：2026-11-25（Asia/Shanghai）
> **调研原则**：全部结论均来自对 `docs.comfy.org`（中文站与英文索引）及 GitHub API/公开页面的真实访问；**未克隆任何仓库到本地、未安装 ComfyUI、未运行任何工作流或调用闭源计费 API**。

---

## 一、检索渠道与方法

1. **官方文档全景发现**：
   - 拉取并解析官方全量文档索引 [`https://docs.comfy.org/llms.txt`](https://docs.comfy.org/llms.txt) 以及分类索引 `_llms/en/tutorials.txt`、`_llms/en/developer.txt`（实测 `https://docs.comfy.org/_llms/zh/tutorials.txt` 返回 `404`）。
   - 读取 `Comfy-Org/docs` 仓库根目录 `docs.json` 导航配置，精确统计中英文覆盖规模与导航结构差异。
   - 对所有入选中文官方页面使用 `WebFetch` 读取实际正文，确认非重定向死链或空白页。
2. **GitHub 仓库检索与组织迁移核验**：
   - 使用只读 GitHub 接口（`search_repositories`、`get_repository`、`get_file_contents`）核实 `Comfy-Org` 旗下全部核心仓库与部分社区高频仓库的当前归属、默认分支、许可协议、归档状态、最后提交日期与 README 重要警示。
   - 使用 `curl -sIL` 核验历史链接重定向（如 `comfyanonymous/ComfyUI`、`comfy.org/workflows`）。

---

## 二、关键架构与文档生态实证发现

1. **官方组织迁移与仓库归档**：
   - `https://github.com/comfyanonymous/ComfyUI` 实际 HTTP 跳转并解析为 `https://github.com/Comfy-Org/ComfyUI`。
   - `Comfy-Org/desktop` 已正式归档（`[ARCHIVED]`），桌面客户端当前活跃主仓库为 `Comfy-Org/Comfy-Desktop`。
   - `Comfy-Org/comfy-cloud-mcp` 与 `Comfy-Org/ComfyUI_legacy_frontend` 均已归档；云端 MCP 已统一接入 `https://cloud.comfy.org/mcp`，本地开源 MCP 维护于 `Comfy-Org/comfy-mcp`。
   - `https://comfy.org/workflows` 重定向至 `https://comfy.org/hub/workflows/`（200 OK）。
2. **中英文文档覆盖差异（基于 `docs.json` 与实测）**：
   - 英文导航共收录 **2,349 页**，中文导航共收录 **2,033 页**。
   - **中文缺页但英文存在**：`https://docs.comfy.org/zh/catalog/index` 实测 `404 Not Found`，而英文版 `https://docs.comfy.org/catalog/index`（306 个模型/能力目录）与 `https://docs.comfy.org/rankings/index`（实时模型/硬件速度榜单）均为 `200 OK`。
   - **已发布中文页面但未挂入中文侧栏**：例如 `https://docs.comfy.org/zh/development/deploy/cloud-usage` 实测返回 `200 OK` 且有完整中文正文，后续 Agent 写作时可直接引用但需留意导航路径可能变动。
3. **硬件平台与软件边界官方事实**：
   - **Apple Silicon**：官方明确走 PyTorch `MPS` 后端，**不使用 MLX**；且官方 `Comfy MCP` 文档提醒，诸如 LTX 等大权重本地开源模型在 Apple GPU 上往往难以达到实用速度，建议评估云端连接。
   - **Comfy Desktop**：Windows 版（x64 与 ARM64）**仅支持 NVIDIA GPU**；代码本身为 AGPL-3.0-or-later / 商业双许可。
   - **容器化**：官方文档明确声明 **没有官方维护的 Docker 镜像**。
   - **原生 vs 社区能力分界**：官方明确原生不支持 GGUF，并提示优先使用原生量化（如 `fp8`/`convrot int8`）且不要盲从网传“加速启动参数”；`ComfyUI_IPAdapter_plus` README 已明确自 2025-04-14 起进入仅维护（maintenance-only）状态；而 `SAM 3.1 Multiplex`（PR #13408）和 `Z-Image-Turbo` 等已进入原生支持/官方模板生态。

---

## 三、已核验的次级参考清单（未全部挤入 `SOURCES.md` 45 条主表）

以下 URL 均于 `2026-11-25（Asia/Shanghai）` 经 `WebFetch` / `cursor-github` / `curl` 实测返回 `200 OK` 并读取内容，可供编写对应章节的 Agent 延伸查阅：

### 官方文档补充深链
- 全量文档索引（EN）：`https://docs.comfy.org/llms.txt`
- 教程目录索引（EN）：`https://docs.comfy.org/_llms/en/tutorials.txt`
- 开发者目录索引（EN）：`https://docs.comfy.org/_llms/en/developer.txt`
- 官方模型与硬件性能排行榜（EN-only）：`https://docs.comfy.org/rankings/index`
- Windows 便携版安装指南：`https://docs.comfy.org/zh/installation/comfyui_portable_windows`
- 工作流基础 / 属性：`https://docs.comfy.org/zh/basic-concepts/workflow`、`https://docs.comfy.org/zh/basic-concepts/properties`
- APP 模式详解：`https://docs.comfy.org/zh/interface/app-mode`
- 图生图与扩图教程：`https://docs.comfy.org/zh/tutorials/basic/image-to-image`、`https://docs.comfy.org/zh/tutorials/basic/outpaint`、`https://docs.comfy.org/zh/tutorials/basic/upscale`
- ControlNet 基础：`https://docs.comfy.org/zh/tutorials/controlnet/controlnet`
- Flux.1 文生图与 Kontext 编辑：`https://docs.comfy.org/zh/tutorials/flux/flux-1-text-to-image`、`https://docs.comfy.org/zh/tutorials/flux/flux-1-kontext-dev`
- OmniGen2 多模态生图编辑：`https://docs.comfy.org/zh/tutorials/image/omnigen/omnigen2`
- 视频放大与帧插值：`https://docs.comfy.org/zh/tutorials/utility/video-upscale`、`https://docs.comfy.org/zh/tutorials/utility/frame-interpolation`
- Wan2.1 首尾帧 FLF2V：`https://docs.comfy.org/zh/tutorials/video/wan/wan-flf`
- HunyuanVideo 1.5（24GB 方案）：`https://docs.comfy.org/zh/tutorials/video/hunyuan/hunyuan-video-1-5`
- 商业闭源 Partner 视频 API 示例：`https://docs.comfy.org/zh/tutorials/partner-nodes/bytedance/seedance-2-5`、`https://docs.comfy.org/zh/tutorials/partner-nodes/kling/kling-4-0`
- Comfy Router 与自托管代理：`https://docs.comfy.org/zh/development/comfy-router/quickstart`、`https://docs.comfy.org/zh/development/comfyui-server/api-proxy`
- 服务端通信总览/路由/消息：`https://docs.comfy.org/zh/development/comfyui-server/comms_overview`、`comms_routes`、`comms_messages`
- 自托管安全警告与 Cloud 用法：`https://docs.comfy.org/zh/development/deploy/self-hosting`、`https://docs.comfy.org/zh/development/deploy/cloud-usage`
- Comfy MCP 与 Agent 工具：`https://docs.comfy.org/zh/agent-tools/index`、`https://docs.comfy.org/zh/agent-tools/mcp`
- 工作流 JSON v1.0 Schema：`https://docs.comfy.org/zh/specs/workflow_json`
- 自定义节点完整入门/数据类型/附带模板/发布：`https://docs.comfy.org/zh/custom-nodes/overview`、`walkthrough`、`backend/datatypes`、`workflow_templates`、`https://docs.comfy.org/zh/registry/publishing`
- Manager 总览与排错细分页：`https://docs.comfy.org/zh/manager/overview`、`https://docs.comfy.org/zh/troubleshooting/model-issues`、`https://docs.comfy.org/zh/troubleshooting/custom-node-issues`

### GitHub 官方与生态补充仓库
- 官方前端 / 桌面端 / 文档 / SDK / 代理 / 脚手架：`Comfy-Org/ComfyUI_frontend`、`Comfy-Org/Comfy-Desktop`、`Comfy-Org/docs`、`Comfy-Org/comfy-cli`、`Comfy-Org/comfy-python-sdk`、`Comfy-Org/comfy-typescript-sdk`、`Comfy-Org/comfy-api-proxy`、`Comfy-Org/cookiecutter-comfy-extension`、`Comfy-Org/awesome-comfy`
- 经典官方示例网站：`https://comfyanonymous.github.io/ComfyUI_examples/`
- 社区常用工具与模型适配包装器：`kijai/ComfyUI-KJNodes`（GPL-3.0）、`kijai/ComfyUI-WanVideoWrapper`（Apache-2.0，当原生核心尚未跟进新研究分支时的社区补充）、`Lightricks/ComfyUI-LTXVideo`（模型方辅助节点，NOASSERTION 许可需注意）、`YanWenKun/ComfyUI-Docker`（活跃社区 Docker 镜像，非官方且许可标注为 NOASSERTION）

---

## 四、淘汰或未纳入主清单的来源说明

| 候选来源 | 处理结果 | 原因 |
|---|---|---|
| `https://docs.comfy.org/_llms/zh/tutorials.txt` | 排除 | 实测返回 `404 Not Found` |
| `https://docs.comfy.org/zh/catalog/index` | 排除 | 实测返回 `404 Not Found`，改用英文权威页 `S35` |
| `https://github.com/Comfy-Org/desktop` | 排除主入口 | 仓库已归档（`archived: true`），替换为活跃仓库 `Comfy-Org/Comfy-Desktop` |
| `https://github.com/Comfy-Org/comfy-cloud-mcp` | 排除主入口 | 仓库已归档，云端 MCP 已统一至 `https://cloud.comfy.org/mcp` |
| `https://github.com/Comfy-Org/ComfyUI_legacy_frontend` | 排除 | 已归档的旧版前端 |
| 第三方博客/自媒体“一键加速参数教程” | 排除 | 官方主仓明确警示存在大量无依据甚至有害的 CLI 性能参数传言，只采用官方参数文档与基准工具 |

---

## 五、本阶段客观缺口与后续待解决事项

1. **无真实 GPU 实机执行**：本阶段未安装运行 ComfyUI，所有章节中的工作流 JSON、具体模型在特定显存档位下的真实耗时与峰值显存占用均待后续接入实机后补充或核验。
2. **模型权重的实时哈希与商业许可复核**：部分模型（如 `FLUX.2 Dev`、`LTX-2.5`、`Seedance 2.5` 等）上游托管仓库可能随时更新文件名、量化变体或使用协议，写作 Agent 落笔前应复查当日 `S17`–`S24` 及 Hugging Face 对应模型卡。
3. **中文文档翻译滞后监控**：随着 `Comfy-Org/docs` 持续迭代，部分新节点或英文目录页可能出现中英文参数描述微调，编写时若发现中文页缺漏，应回溯英文原页对照标注。
