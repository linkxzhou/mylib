# C05 经典扩散流水线：文生图、图生图、局部重绘与扩图

> **优先级**：`P0` ｜ **前置知识**：`C02`、`C03` ｜ **对应大纲**：[OUTLINE.md](../OUTLINE.md) `C05`
> **资料核验基准**：2026-11-25（Asia/Shanghai）。节点名、端口名与参数均对照 `[S07]` `[S12]` `[S17]` `[S37]` `[S40]` 及官方 `basic/*` 教程当前正文复核；凡具体出图效果、耗时与显存一律标注 `[待实机核验]`。
> **约定**：沿用 [`C01` 章首的全书统一约定](01-setup-hardware.md#全书统一约定阅读约定)（四种运行形态、三类能力来源、占位路径、`[待实机核验]`、中英术语对照）。

## 本章目标

把 `C03` 的最小 7 节点闭环扩展为四大基线任务：文生图选型、图生图的 `denoise` 重调度、局部重绘的遮罩链路、扩图的填充与羽化。重点不是记节点，而是理解**四条流水线的差别几乎都在 `VAE`/`LATENT` 的条件输入上** `[S12]`。

![图 5-1　局部重绘与扩图的遮罩链路](../images/c05-inpaint-outpaint.png)

*图 5-1　局部重绘与扩图：差别只在遮罩来源（本书绘制，依据 `S12` 整理；源文件 `images/src/c05-inpaint-outpaint.dot`）。官方口径是扩图本质也是一个局部重绘工作流，只是用来构建遮罩的节点不同；专用 Inpaint 模型的过渡更自然。*

![官方局部重绘工作流](../images/sourced/s-comfy-inpaint-workflow.png)

*图 5-2　官方局部重绘教程中的 `sd1.5_inpaint` 工作流：载入图像与 alpha 遮罩、`VAE Encoder (for Inpainting)`、`KSampler`，右侧为重绘结果（截图来源：[局部重绘官方教程](https://docs.comfy.org/zh/tutorials/basic/inpaint) `[S12]`，图片由官方文档 CDN 提供；版权归原作者所有，仅作说明性引用）。本书未在本地实机运行，此图为官方文档截图而非本书实测截图。*

## 本章 Recipe 导航

| ID | 解决的问题 | 能力来源 | 主要资料 |
|---|---|---|---|
| `R05-01` | SD 系与 Flux 系文生图管线怎么选 | `[Comfy Core]` | `S07` `S17` `S36` `S40` |
| `R05-02` | 图生图"改不动 / 面目全非" | `[Comfy Core]` | `S07` `S12` `S36` |
| `R05-03` | 局部重绘接缝生硬、遮罩怎么画 | `[Comfy Core]` | `S12` `S26` |
| `R05-04` | 画布外扩后新区域如何自然衔接 | `[Comfy Core]` | `S12` |

---

### R05-01：高可控文生图基线（SD 系 / Flux 系选型与提示词结构）

- **目标**：建立两条互不混淆的文生图基线，明确"正负提示词 + CFG"与"无 `cfg`/`BasicGuider`"两类管线的结构差异，避免把 SD 系参数硬套到 Flux 系模型上。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装` / `Cloud` 均可；Flux 系需要较新 Core 与模板包（找不到模板时先按 `R01-03` 同步 `comfyui-workflow-templates`）`[S05]` `[S10]`。

- **节点与能力来源分类**：`[Comfy Core]`（含 `comfy_extras` 高级采样原语，非社区节点）。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | SD 1.5 一体化 checkpoint | `v1-5-pruned-emaonly-fp16.safetensors` | `models/checkpoints/` | `Comfy-Org/stable-diffusion-v1-5-archive`，官方首次生图教程示例 `[S07]` |
  | SDXL 一体化 checkpoint | 用户自备 `.safetensors` | `models/checkpoints/` | 具体文件名与许可按上游模型卡核对 `[S35]` `[待实机核验]` |
  | FLUX.2 Dev 扩散主模型 | `flux2_dev_fp8mixed.safetensors` | `models/diffusion_models/` | `Comfy-Org/flux2-dev` 的 `split_files/`，量化权重；**上游协议需当日复核** `[S17]` |
  | FLUX.2 Dev 文本编码器 / VAE | `mistral_3_small_flux2_bf16.safetensors` / `flux2-vae.safetensors` | `models/text_encoders/` / `models/vae/` | 同上 `[S17]` |

- **操作步骤与关键连线**：

  1. **按表选管线**（不要把两列混用）：

     | 维度 | SD 1.5 / SDXL 系 | Flux 系（以 `FLUX.2 Dev` 为例） |
     |---|---|---|
     | 模型形态 | 单文件 checkpoint → `Load Checkpoint` | 分离组件 → `Load Diffusion Model` + 文本编码器加载器 + `Load VAE` `[S17]` |
     | 提示词 | 正/负两个 `CLIP Text Encode` → `KSampler.positive` / `negative` | 无需负面提示词；可用 `BasicGuider(model, conditioning)`（`C03 R03-03`）`[S36]` |
     | `cfg` | 默认 `8.0`（官方首次生图教程）`[S07]` | 蒸馏/无 CFG 路径不要用 SD 系 `cfg` 硬套 `[待实机核验]` |
     | 基线分辨率 | `512 × 512`（SD1.5 官方教程）`[S07]`；SDXL 常用值 `[待实机核验]` | 官方页给出参考图上限与分辨率上限，具体值以模板控件为准 `[待实机核验]` `[S17]` |

  2. **SD 系基线**：复用 `R03-01` 的 7 节点 9 连线，`KSampler.steps = 20`、`cfg = 8.0`、`Empty Latent Image` 为 `512 × 512 / batch_size = 1`，正向 `beautiful scenery nature glass bottle landscape, purple galaxy bottle`、负向 `text, watermark` `[S07]`。
  3. **Flux 系基线**：从 `工作流 → 浏览工作流模板` 加载官方 `FLUX.2 Dev` 模板，按 `R02-02` 的三目录放齐文件；**模板内节点名与端口以本机 `/object_info` 为准** `[待实机核验]`。需要拆解采样时按 `C03 R03-03` 换成 `BasicGuider` + `SamplerCustomAdvanced`。
  4. **提示词权重规范**：本书**不给出未经官方核验的权重语法数值**。可以确认的是提示词经 `CLIP Text Encode` 变成 `CONDITIONING`、再进入采样器/guider `[S07]` `[S36]`；具体括号权重、动态提示词解析行为取决于前端与 CLIP 实现，以本机模板说明为准 `[待实机核验]`。
  5. **对照实验纪律**：固定 `seed`、只改一个变量（`steps` / `cfg` / 模型），并按 `R08-03` 做带标签网格，否则无法归因。

- **工作流与 API 文件占位清单**：`workflows/R05-01.json`（来源：`R03-01` 手工连线保存，或官方 `FLUX.2 Dev` 模板 `[S10]` `[S17]`）；`workflows/R05-01.api.json`（`文件 → 导出工作流 (API)` 生成）。

- **关键参数与调参边界**：已核验默认值仅 `steps = 20`、`cfg = 8.0`、`denoise = 1.0`、`batch_size = 1` `[S07]`；其余调参方向见 `C08`，**本书不编造最佳值**。

- **成功验收标准**：两种管线各自出图且无红色 `Error` 节点；Flux 系模板加载后无 `Setup required → Missing Models`；输出 PNG 含 `workflow`/`prompt` 元数据（除非启用 `--disable-metadata`）`[S26]` `[待实机核验]`。

- **常见失败与定位**：
  - Flux 模板里模型下拉为空：文件放错目录或层级过深，见 `R02-02` `[S10]`。
  - 换了 Flux 模型但仍接两个 `CLIP Text Encode` 且 `cfg=8`：结构错配，按第 1 步重新选管线。
  - 找不到新模板：`comfyui-workflow-templates` 未同步 `[S05]`。
  - 提示词权重语法不生效：以本机前端/CLIP 行为为准，不要套用其它 GUI 的规则 `[待实机核验]`。

- **成本与安全提醒**：本地 `[Comfy Core]` 免费；`FLUX.2 Dev` 商用范围、`FLUX.1 [dev]` 限非商用条款须按 `R02-04` 留痕核查 `[S17]` `[README.md]`。输出文件默认内嵌提示词，分享前按 `R04-02` 脱敏 `[S26]`。

- **参考资料**：`[S05]` `[S07]` `[S10]` `[S17]` `[S26]` `[S35]` `[S36]` `[S40]`。

---

### R05-02：图生图（Img2Img）与 `denoise` 步数重调度实战

- **目标**：把一张已有图作为采样起点，用 `denoise` 在"轻微修饰"与"重新生成"之间连续调节，并能解释"改不动 / 面目全非"的成因。

- **适用环境与版本基线**：全形态通用；`denoise` 语义在 `KSampler` 与 `BasicScheduler` 两条路径一致 `[S36]`。

- **节点与能力来源分类**：`[Comfy Core]`。

- **前置模型与许可来源**：沿用 `R05-01` 的 SD 1.5 checkpoint（或与之匹配的其它 checkpoint）；输入图放 `ComfyUI/input/`，由 `Load Image` 读取 `[S07]` `[S26]`。

- **操作步骤与关键连线**：

  1. **在 `R03-01` 基线上替换 latent 来源**：删掉/绕过 `Empty Latent Image`，新增 `Load Image` + `VAE Encode`：
     ```text
     Load Image.IMAGE          → VAE Encode.pixels        (IMAGE)
     Load Checkpoint.VAE       → VAE Encode.vae           (VAE)
     VAE Encode.LATENT         → KSampler.latent_image    (LATENT)
     ```
     `KSampler.model` / `positive` / `negative` 与 `VAE Decode` 分支保持不变 `[S07]` `[S12]`。
  2. **理解 `denoise` 的两层机制**：
     - 概念层：图生图不是"直接改像素"，而是先把输入图编码到潜空间、按强度往回加噪，再从该噪声水平开始去噪。`denoise` 越低，加噪越少、越贴近原图；越接近 `1.0` 越接近全新文生图 `[S12]`。
     - 实现层：`C03 R03-03` 已核验的 `BasicScheduler` 在 `denoise < 1.0` 时先算 `total_steps = int(steps / denoise)` 生成完整 sigma 调度，再截取 `sigmas[-(steps + 1):]` 返回；即"有效去噪步数随 `denoise` 缩放" `[S36]`。这解释了为何低 `denoise` 下改不动、高 `denoise` 下构图全变。
  3. **调参方向（非官方数值表）**：本书不给出未经核验的"最佳区间"。可引用的官方锚点只有两处：文生图模板默认 `denoise = 1.0` `[S07]`；`Z-Image-Turbo 2K` 放大模板默认 `0.33`，并说明 `0.15–0.25` 贴近原图、`0.25–0.35` 补细节、`>0.35` 可能引入伪影 `[S15]`。这些数字**属于该放大模板**，不可直接当作通用图生图阈值 `[待实机核验]`。
  4. **保持可复现**：固定 `seed`；把输入图、模型文件名、`steps`、`denoise` 一并记入 `R08-04` 的归档包。

- **工作流与 API 文件占位清单**：`workflows/R05-02.json`（来源：官方 `image-to-image` 教程工作流，或按第 1 步在 `R03-01` 上改线后保存 `[S12]`）；`workflows/R05-02.api.json`（导出 API 格式）。

- **关键参数与调参边界**：`denoise` 是**结构改动幅度**的主控参数；`steps` 决定采样预算，二者通过 `total_steps = int(steps / denoise)` 耦合 `[S36]`；`seed` 决定噪声起点。三者同时改会失去可归因性。

- **成功验收标准**：`denoise` 由低到高扫一遍，输出与原图的结构差异单调增大；`VAE Encode` 未报通道错；`LATENT` 类型连线与 `C03` 颜色约定一致 `[待实机核验]`。

- **常见失败与定位**：
  - 输出与原图完全无关：`denoise` 过高或 `latent_image` 仍接在 `Empty Latent Image` 上。
  - 输出几乎不变：`denoise` 过低、或节点被 `绕过（Bypass）` 导致下游取到空 latent `[S08]`。
  - `VAE Encode` 报通道/尺寸错误：输入图与 VAE 不匹配，或把 `MODEL` 错接到 `vae` 端口（见 `R16-01`）。
  - 改了参数但结果不变：命中执行缓存，用 `--cache-none` 排查 `[S29]`。

- **成本与安全提醒**：本地免费；输入图可能含个人信息，输出 PNG 默认内嵌工作流与提示词，按 `R04-02` 脱敏 `[S26]`。

- **参考资料**：`[S07]` `[S08]` `[S12]` `[S15]` `[S26]` `[S29]` `[S36]` `[S40]`。

---

### R05-03：局部重绘（Inpaint）与 Mask Editor 精准修图

- **目标**：只重画指定区域、保留其余像素，并理解通用 checkpoint 与专用 Inpaint 模型在接缝过渡上的差异。

- **适用环境与版本基线**：全形态通用；遮罩编辑器（Mask Editor）属前端能力，较新版本界面入口可能变化 `[待实机核验]` `[S12]`。

- **节点与能力来源分类**：`[Comfy Core]`。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 专用 Inpaint checkpoint（推荐） | `512-inpainting-ema.safetensors` | `models/checkpoints/` | `Comfy-Org/stable_diffusion_2.1_repackaged` `[S12]` |
  | 通用 checkpoint（对照） | `v1-5-pruned-emaonly-fp16.safetensors` | `models/checkpoints/` | `Comfy-Org/stable-diffusion-v1-5-archive` `[S07]` `[S12]` |
  | 输入素材 | 含 `alpha` 透明通道的 PNG | `ComfyUI/input/` | 官方教程示例图自带 alpha，可直接作为遮罩 `[S12]` |

- **操作步骤与关键连线**：

  1. **加载官方工作流**：官方教程提供"含工作流元数据的示例 PNG"，直接拖入画布，或 `工作流 → 打开（Ctrl+O）` 加载 `[S12]` `[S26]`。这正好复用 `R04-02` 的元数据恢复机制。
  2. **确认三条基线连线**：`Load Checkpoint` 选中 `512-inpainting-ema.safetensors`；`Load Image` 上传输入图；`Queue` 或 `Ctrl + Enter` 运行 `[S12]`。
  3. **用遮罩编辑器（Mask Editor）画遮罩**（官方给出的确切路径）`[S12]`：
     - 右键 `Save Image` → `Copy (Clipspace)`；
     - 右键 `Load Image` → `Paste (Clipspace)`；
     - 再右键 `Load Image` → `Open in MaskEditor`；
     - 右侧面板调画笔参数、用橡皮擦修正，完成后点 `Save`。
     
     绘制结果作为 `MASK` 输入送入 Inpaint 编码节点。
  4. **理解专用编码节点**：官方教程正文称其为 **`VAE Encoder (for Inpainting)`**（大纲写作 `VAE Encode (for Inpainting)`，实际 `class_type` 以本机 `/object_info` 为准 `[待实机核验]`）。已核验端口 `[S12]`：

     | 方向 | 端口 | 作用 |
     |---|---|---|
     | 输入 | `pixels` | 需编码到潜空间的输入图像 |
     | 输入 | `vae` | 像素空间 → 潜空间的 VAE |
     | 输入 | `mask` | 指明哪个区域需要修改 |
     | 输入 | `grow_mask_by` | 在原遮罩外扩若干像素，制造过渡区、避免生硬接缝 |
     | 输出 | `latent` | 编码后的潜空间图像，接采样器 `latent_image` |

  5. **模型对照实验**：官方教程明确 `512-inpainting-ema.safetensors` 相比通用 `v1-5` 能"更好地控制生成区域、获得更自然的过渡"，因为它是专为 inpainting 设计的 `[S12]`。若只能用通用模型，则依赖 `grow_mask_by` 与提示词改善融合，效果差异 `[待实机核验]`。
  6. **迭代**：按官方建议改具体提示词、换 `KSampler.seed` 多次运行，或对已生成结果再次 inpainting 直到满意 `[S12]`。

- **工作流与 API 文件占位清单**：`workflows/R05-03.json`（来源：官方 Inpaint 教程示例 PNG 拖入后 `文件 → 保存` `[S12]`）；`workflows/R05-03.api.json`（导出 API 格式）。

- **关键参数与调参边界**：`grow_mask_by` 是接缝质量主控参数（官方定义见上表，但未给推荐数值）`[S12]`；`denoise` 与 `seed` 语义沿用 `R05-02`。本书不编造 `grow_mask_by` 的最佳值 `[待实机核验]`。

- **成功验收标准**：遮罩外像素保持不变；专用模型版本接缝过渡优于通用模型版本；`MASK` 端口颜色与 `C03` 类型表一致 `[待实机核验]`。

- **常见失败与定位**：
  - 整张图被重画：遮罩未保存或接到 `mask` 的不是新绘制的遮罩。
  - 接缝有明显色块：`grow_mask_by` 过小，或用了通用模型。
  - 示例 PNG 拖入只出现 `Load Image`：文件元数据被重新编码破坏，见 `R04-02` `[S26]`。
  - `MASK` 维度报错：遮罩与原图尺寸不一致，见 `R16-01`。

- **成本与安全提醒**：本地免费；输入图与遮罩可能包含人脸等个人信息，输出 PNG 默认内嵌工作流，按 `R04-02` 脱敏 `[S26]`。模型许可按 `R02-04` 核查 `[S12]`。

- **参考资料**：`[S07]` `[S08]` `[S12]` `[S26]` `[S40]`。

---

### R05-04：画布外扩（Outpaint）与自然边缘衔接

- **目标**：向四周扩展画布并让新增区域与原图自然衔接，理解"扩图本质上是换了遮罩来源的局部重绘"。

- **适用环境与版本基线**：全形态通用；节点 `Pad Image for outpainting` 为 Core 原生 `[S12]`。

- **节点与能力来源分类**：`[Comfy Core]`。

- **前置模型与许可来源**：同 `R05-03`，推荐 `512-inpainting-ema.safetensors` 放 `models/checkpoints/` `[S12]`；输入图放 `ComfyUI/input/`。

- **操作步骤与关键连线**：

  1. **加载官方扩图工作流**：教程提供含元数据的工作流 PNG，拖入画布或 `工作流 → 打开（Ctrl+O）` 加载 `[S12]`。
  2. **认清核心节点**：官方明确"这个工作流主要通过 `Pad Image for outpainting` 节点控制扩展方向和范围；**它其实也是一个局部重绘工作流，只是用来构建遮罩的节点不同**" `[S12]`。已核验参数：

     | 方向 | 端口 | 作用 |
     |---|---|---|
     | 输入 | `image` | 输入图片 |
     | 输入 | `left` / `top` / `right` / `bottom` | 四向填充量 |
     | 输入 | `feathering` | 原图与填充内容之间的过渡平滑度，**越大越平滑** `[S12]` |
     | 输出 | `image` | 已填充（扩展后）的图像 |
     | 输出 | `mask` | 标记原图区域与新增填充区域 |

  3. **连线**（基于 `R05-03` 的 Inpaint 链路替换遮罩来源）：
     ```text
     Load Image.IMAGE                       → Pad Image for outpainting.image   (IMAGE)
     Pad Image for outpainting.image        → VAE Encoder (for Inpainting).pixels (IMAGE)
     Pad Image for outpainting.mask         → VAE Encoder (for Inpainting).mask   (MASK)
     Load Checkpoint.VAE                    → VAE Encoder (for Inpainting).vae    (VAE)
     VAE Encoder (for Inpainting).latent    → KSampler.latent_image               (LATENT)
     ```
     节点 `class_type` 以本机 `/object_info` 为准 `[待实机核验]`。
  4. **运行与迭代**：`Load Checkpoint` 载入 Inpaint 模型、`Load Image` 上传原图、`Queue` 运行 `[S12]`；调整四向扩边量与 `feathering`，必要时把输出再次送入 `R05-03` 做局部重绘修复边界。
  5. **分辨率纪律**：扩边后的宽高是否满足模型/VAE 的整除约束，按 `R16-01` 与 `R09-02` 的校验清单处理 `[待实机核验]`。

- **工作流与 API 文件占位清单**：`workflows/R05-04.json`（来源：官方 Outpaint 教程工作流 PNG `[S12]`）；`workflows/R05-04.api.json`（导出 API 格式）。

- **关键参数与调参边界**：`left/top/right/bottom` 决定扩图范围，`feathering` 决定过渡平滑度（官方仅给方向"越大越平滑"，未给推荐值）`[S12]`；`denoise` 沿用 `R05-02` 语义。本书不编造具体像素值 `[待实机核验]`。

- **成功验收标准**：输出尺寸等于原尺寸加四向扩边量；新增区域与原图无明显色块或硬边；`mask` 输出确实只标记扩展区域 `[待实机核验]`。

- **常见失败与定位**：
  - 新增区域是纯色/黑边：`mask` 未接到 Inpaint 编码节点，或 `image` 与 `mask` 接反。
  - 边缘突变：`feathering` 过小；或用了通用 checkpoint 而非专用 Inpaint 模型 `[S12]`。
  - 扩图后整图被重画：`denoise` 过高，把扩图当成了文生图。
  - 尺寸报错：扩边后宽高不满足整除约束，见 `R16-01`。

- **成本与安全提醒**：本地免费；外扩可能把原图边缘的敏感内容一并送入模型并写入输出元数据，按 `R04-02` 脱敏 `[S26]`。

- **参考资料**：`[S07]` `[S12]` `[S26]` `[S40]`。
