# 后续编写 Agent 协作与写作规范（Agent Handoff）

本文档用于指导后续接手编写正文、示例脚本或工作流模板的 Agent。请先完整阅读本规范与 [OUTLINE.md](OUTLINE.md)、[SOURCES.md](SOURCES.md)，再认领具体工作包。

---

## 一、核心写作纪律（不可违背）

1. **先读源文件再下笔**：正文中每一项节点名称、输入端口名、启动参数、HTTP 路由、模型存放子目录，都必须先对照 [SOURCES.md](SOURCES.md) 对应 `Sxxx` 原文（或本地已核验文档）确认，禁止凭旧记忆猜测（例如将 `Comfy-Org/ComfyUI` 写成已迁移的旧组织路径作为唯一入口，或把 `extra_models_config.yaml` 与 `extra_model_paths.yaml` 混用）。
2. **禁止编造实测结果**：
   - 本阶段未安装运行 ComfyUI，也未在真实 GPU 上跑通工作流。
   - 后续 Agent **若无真实本地执行环境**，不得编造可运行保证、捏造截图、伪造输出日志或编造显存/出图耗时数字；涉及耗时/显存参考时，必须明确标明来自哪条官方页面（如 Wan2.1 VACE 文档中给出的测试参考 [S20]），并注明硬件条件，或留空为 `[待实机核验]`。
   - **不得手写复杂节点图 JSON 冒充可导入工作流**；若无实机导出条件，应给出 `占位路径` + `从官方模板导出与修改步骤`。
3. **四类运行形态与三类成本来源必须显式标注**：
   - 运行形态：`Desktop` / `Portable` / `手动安装` / `Comfy Cloud`。
   - 节点与能力来源：`Comfy Core（免费开源）` / `社区自定义节点（需自审依赖与安全）` / `Partner API / Comfy Router / Cloud 付费节点（需账户与积分）`。
4. **中文术语与 UI 英文对照**：
   - 中文文档中界面菜单或节点名常有中英文混用，首次出现建议写成 `中文译名（Official Name）`，如 `Checkpoint加载器（Load Checkpoint）`、`绕过（Bypass）`、`子图（Subgraph）`、`导出工作流 (API)（Export (API)）`。
5. **模型与代码许可提醒**：
   - 涉及模型下载时，必须标明放置目录（如 `models/diffusion_models/`、`models/text_encoders/`、`models/vae/`）、文件格式（优先 `.safetensors`）以及是否属于受控访问（gated，如 Hugging Face 需登录同意协议）或非商用协议。

---

## 二、统一 Recipe 写作模板

每个章节下的每个 Recipe（`Rxx-yy`）建议统一采用如下 Markdown 骨架（可根据章节性质微调字段顺序，但不得缺失关键风险与验收项）：

```markdown
### Rxx-yy：<解决具体问题的动作型标题>

- **目标**：一句话说明完成后能解决什么问题、得到什么可复用产物。
- **适用环境与版本基线**：`Desktop / Portable / 手动安装 / Cloud`；标明对 ComfyUI Core / 前端版本的要求（如 Nodes 2.0、Subgraph 需前端版本等）。
- **节点与能力来源分类**：`[Comfy Core]` / `[社区自定义节点: <Repo>]` / `[付费 Partner API]`。
- **前置模型与许可来源**：
  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | ... | `xxx.safetensors` | `models/.../` | 开源协议 / 是否 gated / 是否仅非商用 |
- **操作步骤与关键连线**：
  1. 节点添加与参数设置（明确 `节点名.端口名`）。
  2. 连线顺序与数据类型校验（如 `MODEL` / `CLIP` / `VAE` / `CONDITIONING` / `LATENT` / `IMAGE` / `MASK`）。
- **工作流与 API 文件占位清单**：
  - UI 工作流：`workflows/Rxx-yy.json`（状态：`待实机导出` 或 `来自官方模板 <模板名>`）
  - API 格式：`workflows/Rxx-yy.api.json`（通过 `文件 → 导出工作流 (API)` 生成）
- **关键参数与调参边界**：给出默认值、敏感参数（如 `denoise`、`cfg`、`strength_model`、`start_percent`）及调整方向。
- **成功验收标准**：可检查的产物、文件位置、元数据（是否含 `workflow`/`prompt`）或 HTTP 状态。
- **常见失败与定位**：列出典型报错（如张量通道数不匹配、缺失模型红框、节点被 Bypass/Never 截断）及对应排查方法。
- **成本与安全提醒**：是否触发联网/扣费积分、是否需注意第三方自定义节点代码权限或 `--disable-partner-nodes` / `--offline`。
- **参考资料**：`[Sxx]`、`[Syy]`
```

---

## 三、分批认领包（Work Packages）与 Done 条件

建议后续 Agent 按依赖顺序分 **6 个独立写作包**认领（`WP1` 为公共前置，建议优先完成；`WP2`、`WP3`、`WP4`、`WP5` 可在 `WP1` 完成后并行推进；`WP6` 负责收口校验）：

| 包 ID | 覆盖章节 | 前置依赖 | 核心交付物（建议落盘路径） | Done 验收条件 |
|---|---|---|---|---|
| **WP1：环境与核心机制底座** | `C01`–`C04` | 无（首发包） | `chapters/01-setup-hardware.md`、`02-models-licenses.md`、`03-nodes-datatypes.md`、`04-json-metadata-subgraphs.md` | 1. 清晰对比 Desktop/Portable/手动/Cloud 与 6 类 GPU 后端限制；<br>2. 覆盖 `extra_model_paths.yaml` 与 `extra_models_config.yaml` 差异；<br>3. 讲清强类型连线、`Always/Never/Bypass`、保存 JSON vs API JSON 与 PNG/MP4 元数据边界。 |
| **WP2：图像生成、控制与精修实战** | `C05`–`C07` | `WP1`（引用 `C02`/`C03` 概念） | `chapters/05-basic-image-pipelines.md`、`06-lora-controlnet-reference.md`、`07-upscale-detailing.md` | 1. 讲透 `denoise` 步数机制与 Mask Editor / Outpaint 节点用法；<br>2. 区分传统 ControlNet+IP-Adapter（含维护状态标注）与原生编辑模型（FLUX.2 Dev、FLUX.1 Kontext、Qwen-Image-Edit-2511）；<br>3. 区分开源放大与付费 Partner 放大节点。 |
| **WP3：批处理与本地开源视频管线** | `C08`–`C09` | `WP1`、`WP2`（部分参考） | `chapters/08-batch-reproducibility.md`、`09-open-video-pipelines.md` | 1. 覆盖 Queue Batch、`batch_size`、Data List/Loop、XY Grid 与 API `manifest.json` 归档；<br>2. 覆盖 Wan 2.2（5B/14B/FLF2V）、Wan 2.1 VACE、HunyuanVideo 1.5、LTX-2.5（含音频/多镜头/DFR）、VHS 拆合帧、FILM/RIFE 插帧。 |
| **WP4：AI 短剧专题工作流** | `C10` | `WP2`（参考图/多角度）+ `WP3`（视频生成） | `chapters/10-ai-short-drama-pipeline.md` | 1. 完整串联“角色定妆→分镜关键帧→多角度重拍→FLF2V/VACE 动态镜头→SAM 3.1 分割→ACE-Step 1.5 配乐→VHS 封装”；<br>2. 明确对比本地开源管线与付费 API（Seedance 2.5 / Kling 4.0）在可控性、隐私与积分成本上的取舍；<br>3. 严禁虚构一致性成功率百分比。 |
| **WP5：工程化 API、CLI/MCP 与扩展开发** | `C11`–`C14` | `WP1`（特别是 `C04` API 格式） | `chapters/11-server-api-sdks.md`、`12-cli-mcp-router-cloud.md`、`13-custom-nodes-v3.md`、`14-packaging-security-registry.md` | 1. 给出 `/prompt`+`/ws`+`/history`+`/view` 与 `SaveImageWebsocket` 模式，以及 `comfy-sdk`+`comfy-api-proxy` 统一接口；<br>2. 明确 `comfy-cli --json`、`Comfy MCP`（本地 vs 云端）、`Comfy Router` 计费机制；<br>3. 覆盖 V3 `io.ComfyNode`、`IMAGE/LATENT/MASK/AUDIO` 张量形状，以及 Registry 安全红线（禁止 `eval`/`exec`/`subprocess pip`/混淆）。 |
| **WP6：显存性能、排错运维与全书收口** | `C15`–`C16` | `WP1`–`WP5` 汇总问题 | `chapters/15-vram-performance.md`、`16-troubleshooting-ops.md`、更新 `README.md` 索引 | 1. 给出显存参数边界（且传递官方“勿盲目堆砌加速 flag”提醒）与原生量化 vs GGUF 取舍；<br>2. 给出模型维度不匹配速查表、`--disable-all-custom-nodes` 二分法、Manager `config.ini` 安全配置与升级修复；<br>3. 完成全书链接、术语和“未实机验证”标记自检。 |

---

## 四、待后续实机环境核验清单（Pre-Flight Verification Backlog）

在接入真实 GPU / ComfyUI 实例后，建议按以下顺序做实机验证并回填状态（由 `[待实机核验]` 改为 `[已实机验证 YYYY-MM-DD]`）：

1. **安装与硬件矩阵核验**：记录实际 OS、GPU 型号、驱动/CUDA/ROCm 版本、Python 3.13 与 PyTorch 版本，以及 `torch.cuda.is_available()` / `torch.backends.mps.is_available()` 输出。
2. **工作流 JSON 导出与回放**：从对应官方模板导出 UI `.json` 与 API `.api.json`，用真实图片/视频校验拖拽元数据恢复是否完整。
3. **显存与耗时基准记录**：使用 Desktop Benchmarks 或 `comfyui-benchmark` 记录 `R05-01`、`R09-01`（Wan 2.2 5B vs 14B）、`R09-04`（LTX-2.5）在具体显存规格下的真实峰值显存与耗时。
4. **API 与 SDK 端到端测试**：对 `C11` 中的 Python/TypeScript 示例和 `comfy-api-proxy` 运行集成测试，确认错误码与 WebSocket 消息字段与当前服务端版本一致。
5. **自定义节点 V3 示例校验**：使用 `comfy node scaffold` 创建最小 V3 节点并在本地加载，验证 `pyproject.toml` 与 `.comfyignore` 打包校验结果。
