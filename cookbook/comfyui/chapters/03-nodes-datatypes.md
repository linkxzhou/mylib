# C03 节点图原语、数据类型与执行控制

> **优先级**：`P0` ｜ **前置知识**：`C01`、`C02` ｜ **对应大纲**：[OUTLINE.md](../OUTLINE.md) `C03`
> **资料核验基准**：2026-11-25（Asia/Shanghai）。节点名、端口名、默认参数与连线顺序对照 `[S07]` `[S08]` `[S29]` `[S36]` 及 ComfyUI 主仓 `comfy_extras/nodes_custom_sampler.py`、`README.md`、`QUANTIZATION.md` 当前源码复核。

## 本章目标

不要只照着截图连线，先弄清有向无环图的执行逻辑：强类型插槽契约、采样管线的可拆解原语、缓存命中与节点模式切换。学完应能独立解释一条连线为什么连不上、一次运行为什么没有重新计算、以及为什么 `Never` 会让下游报错而 `绕过（Bypass）` 不会。

> **版本提示**：Nodes 2.0 相关特性依赖前端版本；`S08` 页面写明大图预览降采样开关需"ComfyUI 前端 1.61.3 或更高版本"，而 `S10` 模板页示例中的 `comfyui-frontend-package` 版本号为 `1.24.4`，两处口径可能来自不同版本线或文档更新滞后。**一律以本机实际界面与 `requirements.txt` 为准** `[待实机核验]`。

![图 3-1　KSampler 拆解后的五类输入](../images/c03-sampling-primitives.png)

*图 3-1　`KSampler` 拆解后的五类输入（本书绘制，依据 ComfyUI 主仓 `comfy_extras/nodes_custom_sampler.py` 整理；源文件 `images/src/c03-sampling-primitives.dot`）。`SplitSigmas` 可把 `SIGMAS` 切成 high / low 两段，用两个执行器接力做两阶段采样；`denoise < 1` 时 `BasicScheduler` 截取 sigma 调度末段。*

![官方首次生图完整工作流](../images/sourced/s-comfy-minimal-workflow.png)

*图 3-2　官方「首次生图」教程给出的完整工作流：`Load Checkpoint` → 两组 `CLIP Text Encode` → `KSampler` → `VAE Decode` → `Save Image`（截图来源：[首次生图官方文档](https://docs.comfy.org/zh/get_started/first_generation) `[S07]`，图片由官方文档 CDN 提供；版权归原作者所有，仅作说明性引用）。本书未在本地实机运行，此图为官方文档截图而非本书实测截图。*

## 本章 Recipe 导航

| ID | 解决的问题 | 能力来源 | 主要资料 |
|---|---|---|---|
| `R03-01` | 从空白画布跑通第一张图、修复缺失模型 | `[Comfy Core]` | `S07` `S09` `S40` |
| `R03-02` | 连线为什么连不上、数据到底在流什么 | `[Comfy Core]` | `S07` `S08` |
| `R03-03` | 拆开 `KSampler` 自定义去噪流程 | `[Comfy Core]`（V3 节点架构） | `S31` `S36` |
| `R03-04` | 用模式切换、缓存与预览调试大图 | `[Comfy Core]` | `S08` `S29` `S36` |

---

### R03-01：从零连线第一张 SD 1.5 文生图与缺失模型修复

- **目标**：在空白画布上手工搭出最小 7 节点闭环并出图，同时会走导入他人工作流时的"缺失模型"标准修复流程。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装`（官方教程明确使用本机 ComfyUI）；`Cloud` 可改用云端 `Z-Image-Turbo` 模板，流程不同 `[S07]`。纯 `Comfy Core` 节点，无需任何第三方插件 `[S40]`。

- **节点与能力来源分类**：`[Comfy Core]`。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 一体化 checkpoint | `v1-5-pruned-emaonly-fp16.safetensors` | `models/checkpoints/` | Hugging Face `Comfy-Org/stable-diffusion-v1-5-archive`；`.safetensors` 安全格式 `[S07]` `[S09]` |

  Desktop 用户请把文件放入 Storage 中标记为 **Downloads** 的共享模型文件夹下的 `checkpoints/`；Portable 放 `ComfyUI_windows_portable\ComfyUI\models\checkpoints`；手动安装放仓库 `models/checkpoints` `[S07]`。

- **操作步骤与关键连线**：

  1. **准备空白画布**：左侧边栏顶部 ComfyUI 标志（菜单） → **新建**；或顶栏已打开标签旁的 `+`。
  2. **按表添加 7 个节点**（`S07` 官方教程给出的节点、功能与菜单路径）：

     | 节点（Official Name） | 中文菜单显示 | 作用 | 添加节点路径 |
     |---|---|---|---|
     | `Load Checkpoint` | Checkpoint加载器（简易） | 输出 `MODEL` / `CLIP` / `VAE` | 模型 > 加载器 |
     | `CLIP Text Encode (Prompt)` ×2 | CLIP文本编码 | 正/负提示词 → `CONDITIONING` | 模型 > 条件 |
     | `Empty Latent Image` | 空Latent图像 | 设定尺寸，输出 `LATENT` | 模型 > Latent |
     | `KSampler` | K采样器 | 逐步去噪，输出 `LATENT` | 模型 > 采样 |
     | `VAE Decode` | VAE解码 | `LATENT` → `IMAGE` | 模型 > Latent |
     | `Save Image` | 保存图像 | 预览并写盘 | 图像 |

     添加节点的三种方式：画布空白处右键 → **添加节点**；按 `N` 打开**节点库**搜索；或从已有节点输出拖到空白画布释放（默认弹搜索框，按住 `Shift` 释放则弹菜单）`[S07]`。
  3. **按表连出 9 条连线**（端口名来自官方教程，类型见 `R03-02`）`[S07]`：

     | # | 从（节点.输出） | 到（节点.输入） | 类型 |
     |---|---|---|---|
     | 1 | `Load Checkpoint.MODEL` | `KSampler.model` | `MODEL` |
     | 2 | `Load Checkpoint.CLIP` | 正向 `CLIP Text Encode.clip` | `CLIP` |
     | 3 | `Load Checkpoint.CLIP` | 负向 `CLIP Text Encode.clip` | `CLIP` |
     | 4 | 正向 `CLIP Text Encode.CONDITIONING` | `KSampler.positive` | `CONDITIONING` |
     | 5 | 负向 `CLIP Text Encode.CONDITIONING` | `KSampler.negative` | `CONDITIONING` |
     | 6 | `Empty Latent Image.LATENT` | `KSampler.latent_image` | `LATENT` |
     | 7 | `KSampler.LATENT` | `VAE Decode.samples` | `LATENT` |
     | 8 | `Load Checkpoint.VAE` | `VAE Decode.vae` | `VAE` |
     | 9 | `VAE Decode.IMAGE` | `Save Image.images` | `IMAGE` |

     连线规则：一个输出可供给多个输入；一个输入只接受一条连线（新连线会替换旧连线）；**ComfyUI 不会在不同类型之间绘制连线** `[S07]`。
  4. **设置参数**：`Load Checkpoint.ckpt_name` 选中上述文件；`Empty Latent Image.width = 512`、`height = 512`、`batch_size = 1`；`KSampler` 保持默认（`steps = 20`、`cfg = 8.0`）`[S07]`；正向提示词例 `beautiful scenery nature glass bottle landscape, purple galaxy bottle`，负向例 `text, watermark` `[S07]`。
  5. **运行**：点击 **运行** 或 `Ctrl + Enter`（macOS `Cmd + Enter`）；未选中节点时按 `.` 让整图适应屏幕 `[S07]`。
  6. **修复缺失模型**（导入他人工作流时）`[S07]`：出现 `<文件名> is missing` → 点击 **查看详情** → 右侧面板 **问题 / 错误** 标签页的 **缺失模型** 列表 → 有 **下载** 按钮则点击（Desktop 写入 Downloads 的 `checkpoints/`；Portable / 手动安装走浏览器下载后手动移入）→ 无按钮则点链接图标 **复制链接 / 复制模型名称** 自行获取 → 放入文件名下方标注的目录 → 点 **刷新** 或按 `R` 重新检查。
     **不显示下载按钮的四种情况**：工作流没有该模型下载链接；链接不是 Hugging Face / Civitai；文件名不以 `.safetensors` `.sft` `.ckpt` `.pth` `.pt` 结尾；工作流未说明应放入哪个模型文件夹 `[S07]`。Comfy Cloud 不显示"下载"而显示"导入" `[S07]` `[S06]`。

- **工作流与 API 文件占位清单**：
  - 官方模板/示例：`workflows/R03-01.json`（状态：`待实机导出`；可从 [ComfyUI_examples](https://github.com/comfyanonymous/ComfyUI_examples) `[S40]` 中纯核心的 SD1.5 示例导出，或按本 Recipe 手工连线后 `文件 → 保存`）。
  - API 格式：`workflows/R03-01.api.json`（`文件 → 导出工作流 (API)` 生成，见 `R04-01`）。

- **关键参数与调参边界**：本章只建立基线，`steps` / `cfg` / `sampler_name` / `scheduler` / `denoise` / `seed` 的取值影响方向见 `C05` 与 `C08`；`seed` 固定是可复现实验的前提 `[S16]`。

- **成功验收标准**：`Save Image` 节点出现图像；`ComfyUI/output` 下产生 `ComfyUI_00001_.png`（编号递增）；把该 PNG 拖回画布能恢复工作流（若出现的是 `Load Image` 节点，说明文件内没有保存工作流）`[S07]` `[S26]`；左侧边栏 **资产 → 已生成** 可见结果 `[待实机核验]`。

- **常见失败与定位**：
  - `KSampler is missing a required input: latent_image`：按报错指明的节点与输入补连线 `[S07]`。
  - `ckpt_name` 列表为空：文件不在 ComfyUI 读取的 `checkpoints/` 目录，移动后按 `R` `[S07]` `[S09]`。
  - 节点呈红色 **Error** 或 **Missing**：前者检查输入数据，后者区分"Core 原生节点缺失（需更新 ComfyUI）"与"自定义节点缺失（需安装扩展）" `[S08]`。
  - 画布拖入 PNG 只出现 `Load Image`：文件被其它软件重新编码导致元数据丢失 `[S26]`。

- **成本与安全提醒**：纯本地 `[Comfy Core]`，不联网、不扣费；默认输出 PNG 会内嵌 `workflow` 与 `prompt`，对外分享前需按 `R04-02` 做隐私脱敏 `[S26]`。模型许可见 `R02-04`。

- **参考资料**：`[S07]` `[S08]` `[S09]` `[S26]` `[S40]`。

---

### R03-02：读懂插槽强类型与张量流动

- **目标**：把"连线颜色"变成可推理的调试工具，理解 `MODEL` / `CLIP` / `VAE` / `CONDITIONING` / `LATENT` / `IMAGE` / `MASK` 各自承载什么，以及为什么采样主链与 CLIP、VAE 分支必须分流。

- **适用环境与版本基线**：全形态通用（画布机制一致）；Nodes 2.0 与旧 LiteGraph 渲染可切换，类型契约不变 `[S08]`。

- **节点与能力来源分类**：`[Comfy Core]`。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 沿用 `R03-01` 的 SD 1.5 checkpoint | `v1-5-pruned-emaonly-fp16.safetensors` | `models/checkpoints/` | `[S07]` |

- **操作步骤与关键连线**：

  1. **记住官方颜色约定**（中文节点文档给出的基础数据类型表）`[S08]`：

     | 数据类型 | 端口名 | 颜色 | 典型生产者 → 消费者 |
     |---|---|---|---|
     | 扩散模型 | `MODEL` | 薰衣草色 | `Load Checkpoint` / LoRA 链 → `KSampler.model` |
     | CLIP 模型 | `CLIP` | 黄色 | `Load Checkpoint` → `CLIP Text Encode.clip` |
     | VAE 模型 | `VAE` | 玫瑰色 | `Load Checkpoint` → `VAE Decode.vae` |
     | 条件化 | `CONDITIONING` | 橙色 | `CLIP Text Encode` → `KSampler.positive` / `negative` |
     | 潜在图像 | `LATENT` | 粉色 | `Empty Latent Image` / `KSampler` → `VAE Decode.samples` |
     | 像素图像 | `IMAGE` | 蓝色 | `VAE Decode` → `Save Image.images` / `Load Image` |
     | 蒙版 | `MASK` | 绿色 | Mask Editor 输出 → Inpaint / 合成节点 |
     | 数字（整数或浮点） | `INT` / `FLOAT` | 灰色 | 各类参数节点 |
     | 网格 Mesh | — | 亮绿色 | 3D 相关节点 |

     ComfyUI 会持续扩展数据类型，颜色只作快速判别，最终以端口声明的类型为准 `[S08]`。
  2. **理解三条互不混淆的支流**（以 `R03-01` 为例）：
     - **模型主链** `MODEL` → 采样器 → `LATENT` → `VAE Decode` → `IMAGE`，是数据真正被"生成"的路径；
     - **文本支流** `CLIP` → `CLIP Text Encode` → `CONDITIONING`，只负责把提示词编码成条件；`CLIPSetLastLayer` 一类调整 CLIP 输出层的节点应插在这条支流上（节点名与端口以本机 `/object_info` 为准 `[待实机核验]`），不会影响模型主链；
     - **解码支流** `VAE` 从 `Load Checkpoint` 直接旁路到 `VAE Decode`，**不经过 `KSampler`**；把 VAE 错接到采样器或换用不匹配架构的 VAE，是 `16 vs 4` 通道类报错的常见来源（见 `R16-01`）。
  3. **连线与取消连线**：从输出圆点拖到同色输入即连接；在输入端点击并拖走、或用连线中点菜单可取消连接 `[S08]`。
  4. **利用端口上下文菜单**：把连线拖到空白画布释放会弹出"按类型建议节点"的菜单，可据此反查某个端口允许接什么，比猜测节点名更快 `[S08]`。
  5. **用 Badges 判断节点来源**：Comfy Core 节点以小狐狸图标标识，自定义节点显示其包名，可快速判断工作流是否引入第三方代码 `[S08]`。

- **工作流与 API 文件占位清单**：沿用 `workflows/R03-01.json` 与 `workflows/R03-01.api.json`；类型对照表建议归档为 `reference/datatypes.md`（状态：`模板待实机导出`）。

- **关键参数与调参边界**：类型不符时**没有可"调"的参数**——ComfyUI 直接拒绝绘制连线 `[S07]`；需要类型转换时只能插入对应类型的节点，不能靠改控件值绕过。

- **成功验收标准**：能对着任意工作流逐条说出"从哪个节点哪种类型到哪个端口"；导入工作流后无红色 Missing 节点；颜色与端口名匹配 `[待实机核验]`。

- **常见失败与定位**：
  - 连线拖过去弹回：类型不同，或该输入已有一条连线（新连线会替换旧的）`[S07]`。
  - 导入后出现 **Missing** 节点：Core 节点缺失 → 更新 ComfyUI；自定义节点缺失 → 用 ComfyUI Manager 或手工安装 `[S08]`。
  - 能连线但报张量维度错误：类型对但**张量内容/架构**不匹配（如 VAE 与模型错配），见 `R16-01` `[S34]`。
  - 自定义节点图标显示为包名：说明引入了第三方代码，按 `R02-04` 补许可与依赖审计 `[S08]`。

- **成本与安全提醒**：纯画布操作不产生费用；判断节点来源是安全审计第一道关口，`[社区自定义节点]` 需自审代码 `[S08]` `[S44]`。

- **参考资料**：`[S07]` `[S08]` `[S34]` `[S40]`。

---

### R03-03：从一体化 `KSampler` 拆解到高级采样原语

- **目标**：把 `KSampler` 内部打包的"噪声、采样器、sigma 调度、引导器"拆成可独立替换的节点，便于在 Flux / Wan 等新架构和分段采样里替换这些组件。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装`；需较新 Core（高级采样原语位于 `comfy_extras/nodes_custom_sampler.py`，当前源码已全面采用 V3 `io.ComfyNode` 架构）`[S31]` `[S36]`。端口名以 2026-11-25 主仓 `master` 源码为准，旧版本可能存在差异 `[待实机核验]`。

- **节点与能力来源分类**：`[Comfy Core]`（全部为内核 `comfy_extras` 提供，非社区节点）。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 沿用 SD 1.5 或改用分离组件模型 | 见 `R02-02` | `models/checkpoints/` 或 `diffusion_models/` 等 | 无 CFG 的蒸馏模型使用 `BasicGuider`，需与模型架构匹配 `[S36]` |

- **操作步骤与关键连线**：

  1. **先看懂一体化节点**：`KSampler` 用一组控件（`seed` / `steps` / `cfg` / `sampler_name` / `scheduler` / `denoise`）+ 四个输入（`model` / `positive` / `negative` / `latent_image`）把四件事打包完成 `[S07]` `[S25]`。
  2. **按源码拆成四类原语**（端口名取自 `comfy_extras/nodes_custom_sampler.py` 的 `define_schema`）`[S36]`：

     | 原语类型 | 代表性节点 | 输入 | 输出 |
     |---|---|---|---|
     | `NOISE` | `RandomNoise` | `noise_seed` | `NOISE` |
     | `NOISE`（空噪声） | `DisableNoise` | 无 | `NOISE` |
     | `SAMPLER` | `KSamplerSelect` | `sampler_name` | `SAMPLER` |
     | `SIGMAS` | `BasicScheduler` | `model`、`scheduler`、`steps`、`denoise` | `SIGMAS` |
     | `SIGMAS`（分段） | `SplitSigmas` | `sigmas`、`step` | `high_sigmas`、`low_sigmas` |
     | `GUIDER`（带 CFG） | `CFGGuider` | `model`、`positive`、`negative`、`cfg` | `GUIDER` |
     | `GUIDER`（无 CFG） | `BasicGuider` | `model`、`conditioning` | `GUIDER` |
     | 执行器 | `SamplerCustomAdvanced` | `noise`、`guider`、`sampler`、`sigmas`、`latent_image` | `output`、`denoised_output`（均为 `LATENT`） |

  3. **最小拆解连线**（把 `R03-01` 的 `KSampler` 换掉）：
     ```text
     RandomNoise.NOISE              → SamplerCustomAdvanced.noise
     CFGGuider.GUIDER               → SamplerCustomAdvanced.guider
     KSamplerSelect.SAMPLER         → SamplerCustomAdvanced.sampler
     BasicScheduler.SIGMAS          → SamplerCustomAdvanced.sigmas
     EmptyLatentImage.LATENT        → SamplerCustomAdvanced.latent_image
     SamplerCustomAdvanced.output   → VAE Decode.samples
     ```
     其中 `CFGGuider.model` 接 `Load Checkpoint.MODEL`，`positive` / `negative` 接两个 `CLIP Text Encode.CONDITIONING`；`BasicScheduler.model` 同样接 `MODEL` `[S36]`。
  4. **理解 `denoise` 的数学**：`BasicScheduler` 源码在 `denoise < 1.0` 时先算 `total_steps = int(steps / denoise)`，再截取 `sigmas[-(steps + 1):]` 返回。这解释了图生图里"降 denoise 等于只走噪声调度的末段"，详见 `R05-02` `[S36]`。
  5. **新架构适配**：Flux / Wan 等无需负面提示词或 `cfg = 1` 的管线用 `BasicGuider`（只接 `model` + `conditioning`），避免把 SD 系正负提示词结构硬套过去 `[S36]`。官方还提供 `SamplerCustom`（`add_noise` / `noise_seed` / `cfg` / `positive` / `negative` / `sampler` / `sigmas` / `latent_image`）作为较简单的自定义采样路径 `[S36]`。
  6. **两阶段分段采样**：用 `SplitSigmas(sigmas, step)` 把调度切成 `high_sigmas` / `low_sigmas`，分别送两个 `SamplerCustomAdvanced`，第二阶段把 `DisableNoise.NOISE`、`latent_image` 接第一阶段的 `output`，即可实现"高噪声定结构 / 低噪声补细节"。具体节点编排与效果 `[待实机核验]`；这是 `C07` 两阶段精修的机制基础。
  7. **顺带认识 V3 架构**：上述节点均以 `class Xxx(io.ComfyNode)` + `define_schema()` 声明，由 `ComfyExtension.get_node_list()` 注册，模块导出 `async def comfy_entrypoint()`；这正是 `C13` 自定义节点开发的官方范式 `[S31]` `[S36]`。

- **工作流与 API 文件占位清单**：
  - UI 工作流：`workflows/R03-03.json`（状态：`待实机导出`；建议从官方模板中搜索 `SamplerCustomAdvanced` 相关模板，或按上表连线后保存）。
  - API 格式：`workflows/R03-03.api.json`（`文件 → 导出工作流 (API)` 生成）。

- **关键参数与调参边界**：`steps`（默认 `20`）、`denoise`（默认 `1.0`，`0.0` 时源码返回空 `SIGMAS`）、`cfg`（`CFGGuider` 默认 `8.0`）、`sampler_name`、`scheduler`；`SplitSigmas.step` 默认 `0` `[S36]`。`SIGMAS` 为空会让采样阶段不产生有效去噪步骤。

- **成功验收标准**：拆解后的工作流输出的 `LATENT` 能被 `VAE Decode` 正常解码；在固定 `noise_seed` 且与一体化 `KSampler` 同参数条件下，能对比两组结果差异 `[待实机核验]`（本书不宣称二者像素一致，采样器实现路径可能不同）。

- **常见失败与定位**：
  - `SamplerCustomAdvanced` 输入端口接不上：五类原语类型不同（`NOISE` / `GUIDER` / `SAMPLER` / `SIGMAS` / `LATENT`），按颜色与端口名逐一核对 `[S08]` `[S36]`。
  - 输出全噪或空图：`SIGMAS` 被切成空张量，或 `DisableNoise` 用在了首阶段 `[S36]`。
  - 无 CFG 模型仍用 `CFGGuider` 造成画面异常：改用 `BasicGuider` `[S36]`。
  - 找不到这些节点：Core 版本过旧，按 `R01-03` 的 `git pull` + `pip install -r requirements.txt` 更新 `[S05]`。

- **成本与安全提醒**：`[Comfy Core]` 本地免费；本 Recipe 不调用任何付费 API 节点。若工作流由 API 格式提交，注意 `class_type` 必须与本机 `/object_info` 一致 `[S25]` `[S27]`。

- **参考资料**：`[S05]` `[S07]` `[S08]` `[S25]` `[S27]` `[S31]` `[S36]` `[S40]`。

---

### R03-04：使用 `Bypass` / `Never` / 局部执行与 Nodes 2.0 预览调试大图

- **目标**：在不删节点的前提下安全做 A/B 对比，理解缓存为何让重复运行变快、何时必须强制重跑，并控制大尺寸图像预览带来的界面负担。

- **适用环境与版本基线**：全形态通用；**Nodes 2.0 大图预览降采样**需较新前端（`S08` 标注 1.61.3+，见本章开头版本提示）`[待实机核验]`；缓存相关参数均为 `main.py` 启动参数，**修改后需重启 ComfyUI 才生效** `[S29]`。

- **节点与能力来源分类**：`[Comfy Core]`。

- **前置模型与许可来源**：沿用 `R03-01` 的 SD 1.5 checkpoint；若用两个 `Load LoRA` 做模式对比，LoRA 权重放 `models/loras/`，许可见 `R02-04` `[S13]`。

- **操作步骤与关键连线**：

  1. **先识别节点状态**（`S08` 官方列举）`[S08]`：

     | 状态 | 含义 | 处理 |
     |---|---|---|
     | 正常（Normal） | 默认 | — |
     | 运行（Running） | 当前正在执行 | 等待或取消 |
     | 错误（Error） | 输入有问题导致执行失败，红色标识出错的输入节点 | 修输入 |
     | 丢失（Missing） | 导入工作流时节点缺失 | Core 节点缺失 → 更新 ComfyUI；自定义节点缺失 → 安装对应扩展 |

  2. **用右键菜单的 模式（Mode） 做 A/B 对比**（官方明确当前有效模式只有 `Always` 与 `Never`，`On Event` / `On Trigger` **尚未完全实现、实际无效**）`[S08]`：

     | 模式 | 是否执行 | 下游能否拿到数据 | 典型用途 |
     |---|---|---|---|
     | `Always` | 首次运行或输入变化后执行 | 能 | 默认 |
     | `Never` | 永不执行 | **不能**，下游因无输入而报错 | 彻底屏蔽整条分支（需同时断开下游） |
     | `绕过（Bypass）` | 不执行 | 能，尝试取未经该节点处理的数据 | 对比"有/无某 LoRA、某预处理"效果 |
     | `On Event` / `On Trigger` | 菜单可见但官方标注无效 | 不适用 | 不要用于生产判断 |

     官方示例：两个串联的 `Load LoRA`，一个设 `Never`（下游拿不到 `MODEL` 报错），另一个设 `Bypass`（后续节点仍取到第一个 LoRA 的输出，工作流正常运行）`[S08]`。
  3. **理解执行缓存**：ComfyUI 会在同一会话中复用已缓存的节点结果，这正是重复运行更快的原因 `[S29]`；主仓 README 将其表述为 partial graph re-execution（局部图重执行）`[S36]`。缓存参数是**互斥组**，一次只能选一个 `[S29]`：

     | 参数 | 默认 | 说明 |
     |---|---|---|
     | `--cache-ram [GB] [GB]` | 启用（默认模式） | RAM 压力缓存；无参数时活跃 = 系统 RAM 10%（最小 2 GB / 最大 10 GB），非活跃 = 系统 RAM 100%（最大 128 GB） |
     | `--cache-classic` | — | 旧版激进缓存策略 |
     | `--high-ram` | 关闭 | 内存充足时略提升性能，同时启用 classic 缓存 |
     | `--cache-lru N` | `0`（关闭） | 最多缓存 N 个节点结果，可能占用更多 RAM/VRAM |
     | `--cache-none` | — | 每次运行重新执行所有节点；**调试工作流、排除缓存复用时用**，代价是更慢 |
     | `--force-output-rerun` | 关闭 | 命中缓存也重写输出文件，输入仍从缓存复用；**API 节点被排除，避免重复付费调用** |

     局部执行/分支执行的**具体前端入口名称**因版本而异 `[待实机核验]`，不要在脚本中硬编码菜单名。
  4. **控制大图预览**：Nodes 2.0 中只输出一张图像的节点会把大于 1024 px 的图像显示为降采样副本；右键菜单可选 **显示完整分辨率** / **显示降采样预览**；该开关仅在 LiteGraph 设置中开启 **缩小大型图像预览**（默认开启）时出现；输出多张图的节点没有此开关 `[S08]`。也可用启动参数 `--preview-method`（默认 `none`，可选 `auto` / `latent2rgb` / `taesd`）与 `--preview-size`（默认 `512`）控制采样预览 `[S29]`。
  5. **常用快捷键**：`R` 刷新节点定义/重新扫描模型、`N` 打开节点库、`Ctrl + Enter`（macOS `Cmd + Enter`）运行、`.` 适应屏幕 `[S07]` `[S09]`。Nodes 2.0 可在菜单中切换回 LiteGraph.js 渲染 `[S08]`。

- **工作流与 API 文件占位清单**：`workflows/R03-04.json`（状态：`待实机导出`；建议在 `R03-01` 工作流上串联两个 `Load LoRA` 并分别保存 `Always` / `Bypass` 两份快照）；API 格式 `workflows/R03-04.api.json`。

- **关键参数与调参边界**：缓存参数是**启动参数**，需重启生效；`--cache-none` 与 `--cache-lru N` 等互斥，不要叠加；`--force-output-rerun` 用于"任务结束即删除输出文件"的多租户服务，但不适用于 API 节点 `[S29]`。

- **成功验收标准**：同一工作流在 `Always` / `Bypass` 两种模式下能产出可对比的两张图且无报错；`Never` 模式按预期出现下游无输入报错；`--cache-none` 下每次运行日志显示节点重新执行 `[待实机核验]`。

- **常见失败与定位**：
  - 改了提示词但输出没变：命中缓存或改到了被 `Bypass` 的分支；必要时用 `--cache-none` 排查 `[S29]` `[S08]`。
  - `Never` 导致整条链报错：符合官方语义，改用 `Bypass` 或同时断开下游 `[S08]`。
  - 预览模糊/缩略图消失：前者是大图降采样预览（右键切完整分辨率），后者检查是否被 `--offline` 的 CSP 拦截 `[S08]` `[S29]`。
  - Nodes 2.0 下自定义节点显示异常：官方说明部分自定义节点需更新才能完全支持，可暂时切回 LiteGraph 渲染 `[S08]`。

- **成本与安全提醒**：`--force-output-rerun` 明确排除 API 节点以防重复扣费，但**其它付费节点调用仍应在成本表中单列** `[S24]` `[S29]`；`--offline` 会改变浏览器可加载的外部内容，排障时先检查启动参数 `[S29]`。

- **参考资料**：`[S07]` `[S08]` `[S09]` `[S13]` `[S24]` `[S29]` `[S34]` `[S36]`。
