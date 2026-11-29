# C06 风格与结构控制：LoRA、ControlNet 与参考编辑

> **优先级**：`P0` ｜ **前置知识**：`C05` ｜ **对应大纲**：[OUTLINE.md](../OUTLINE.md) `C06`
> **资料核验基准**：2026-11-25（Asia/Shanghai）。节点名、端口名、模型文件名与目录均对照 `[S13]` `[S14]` `[S17]` `[S18]` `[S42]` `[S45]` 当前正文复核。
> **约定**：沿用 [`C01` 章首的全书统一约定](01-setup-hardware.md#全书统一约定阅读约定)。

## 本章目标

从只改提示词，转到改模型、改条件、改参考图这三层控制，并明确技术代际边界：传统 ControlNet + IP-Adapter 仍在维护老管线，但原生多参考编辑模型（`FLUX.2 Dev`、`Qwen-Image-Edit-2511`）已接管新一代一致性任务。

## 本章 Recipe 导航

| ID | 解决的问题 | 能力来源 | 主要资料 |
|---|---|---|---|
| `R06-01` | 多风格叠加如何不崩 | `[Comfy Core]` | `S13` |
| `R06-02` | 构图/姿态/深度如何锁定 | `[Comfy Core]` + `[社区自定义节点: comfyui_controlnet_aux]` | `S14` `S42` |
| `R06-03` | 多参考图融合产品样机 | `[Comfy Core]` | `S17` |
| `R06-04` | 人物一致性编辑与多角度重拍 | `[Comfy Core]` | `S18` |
| `R06-05` | 老项目的 IP-Adapter 怎么办 | `[社区自定义节点: ComfyUI_IPAdapter_plus，仅维护模式]` | `S45` |

---

### R06-01：多 LoRA 链式叠加与权重解耦（`strength_model` vs `strength_clip`）

- **目标**：用多个 `Load LoRA` 串联叠加画风与概念，并通过双权重分别控制"模型权重"与"文本嵌入"的影响，避免过拟合崩坏。

- **适用环境与版本基线**：全形态通用；`Load LoRA` 为 Core 原生节点，支持 Lycoris / loha / lokr / locon 等变体 `[S13]`。

- **节点与能力来源分类**：`[Comfy Core]`。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 基座 checkpoint | `dreamshaper_8.safetensors`（官方教程示例） | `models/checkpoints/` | Civitai；具体许可按模型页核对 `[S13]` `[S35]` |
  | 风格 LoRA | `blindbox_V1Mix.safetensors`（官方教程示例） | `models/loras/` | Civitai；**必须与基座架构匹配** `[S13]` |
  | 其它 LoRA | 用户自备 `.safetensors` | `models/loras/` | 逐个核对许可与基座 `[R02-04]` |

- **操作步骤与关键连线**：

  1. **确认目录与下拉**：放在 `ComfyUI/models/loras` 的文件会被 ComfyUI 检测到并在 `Load LoRA.lora_name` 中列出 `[S13]`。
  2. **单 LoRA 连线**（官方教程给出的端口表）`[S13]`：
     ```text
     Load Checkpoint.MODEL → Load LoRA.model   (MODEL)
     Load Checkpoint.CLIP  → Load LoRA.clip    (CLIP)
     Load LoRA.MODEL       → KSampler.model    (MODEL)
     Load LoRA.CLIP        → CLIP Text Encode.clip (CLIP)
     ```
  3. **理解双权重**：`strength_model` 影响 LoRA 对**模型权重**的作用程度（数值越大风格越强）；`strength_clip` 影响 LoRA 对 **CLIP 词嵌入**的作用程度 `[S13]`。二者解耦后，可只压低 `strength_clip` 以减轻提示词被 LoRA 触发词"绑架"的现象，具体效果 `[待实机核验]`。
  4. **链式叠加**：官方明确 `Load LoRA` **支持链式连接**，可串联多个节点应用多个 LoRA；每个节点各自输出 `MODEL` 与 `CLIP`，把上一节点的两个输出接到下一节点的同名输入 `[S13]`。推荐按"先概念/结构、后画风"的顺序排，顺序对结果的影响 `[待实机核验]`。
  5. **A/B 对比**：用 `Bypass` 逐个屏蔽某个 `Load LoRA`（不要用 `Never`，会让下游无输入而报错），方法见 `R03-04` `[S08]`。
  6. **模型匹配**：LoRA 必须与基座模型架构（SD1.5 / SDXL / Flux 等）匹配；不匹配时的报错指纹见 `R16-01` `[待实机核验]`。

- **工作流与 API 文件占位清单**：`workflows/R06-01.json`（来源：官方 `lora` / `multiple-loras` 教程工作流 PNG 拖入后保存 `[S13]`）；`workflows/R06-01.api.json`。

- **关键参数与调参边界**：`strength_model`、`strength_clip` 均为"数值越大影响越强" `[S13]`；官方教程未给推荐区间，本书不编造最佳值 `[待实机核验]`。多 LoRA 同时拉满容易过拟合，需用单变量网格验证（`R08-03`）。

- **成功验收标准**：`lora_name` 下拉可见全部 LoRA；链式串联后 `MODEL` / `CLIP` 类型连线无报错；单独 `Bypass` 每个 LoRA 能产出可对比结果 `[待实机核验]`。

- **常见失败与定位**：
  - 下拉为空：文件不在被扫描的 `loras/` 一级目录，或未按 `R` 刷新 `[S09]` `[S13]`。
  - 画面崩坏/颜色异常：多个 LoRA 权重叠加过高，或 LoRA 与基座架构不匹配。
  - `Never` 导致下游报错：符合官方语义，改用 `Bypass` `[S08]`。
  - 只有风格生效但提示词失灵：`strength_clip` 过低，按第 3 步分别调整。

- **成本与安全提醒**：本地免费；Civitai 等第三方 LoRA 需自审来源与许可，且 `.safetensors` 优先 `[S09]` `[R02-04]`。LoRA 文件名会写入输出元数据 `[S26]`。

- **参考资料**：`[S08]` `[S09]` `[S13]` `[S26]` `[S35]` `[S45]`。

---

### R06-02：ControlNet 结构锁定与多条件混合

- **目标**：用 ControlNet 把构图/姿态/深度锁定下来，并理解"区域分治"与"同一主体多维控制"两种混合方式的差异。

- **适用环境与版本基线**：全形态通用；预处理器（Canny/Depth/OpenPose/Lineart）由 `[社区自定义节点: Fannovel16/comfyui_controlnet_aux]`（Apache-2.0）提供，需自行安装并自审依赖 `[S42]`；ControlNet 权重放 `models/controlnet/` `[S14]`。

- **节点与能力来源分类**：`[Comfy Core]`（`Load ControlNet Model`、`Apply ControlNet`）+ `[社区自定义节点: comfyui_controlnet_aux]`（可选预处理器）`[S42]`。

- **前置模型与许可来源**（官方混合 ControlNet 教程给出的清单）`[S14]`：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 基座 checkpoint | `awpainting_v14.safetensors` | `models/checkpoints/` | Civitai，许可按模型页核对 `[S35]` |
  | OpenPose ControlNet | `control_v11p_sd15_openpose_fp16.safetensors` | `models/controlnet/` | `comfyanonymous/ControlNet-v1-1_fp16_safetensors` `[S14]` |
  | Scribble ControlNet | `control_v11p_sd15_scribble_fp16.safetensors` | `models/controlnet/` | 同上 `[S14]` |
  | 独立 VAE（可选） | `vae-ft-mse-840000-ema-pruned.safetensors` | `models/vae/` | `stabilityai/sd-vae-ft-mse-original` `[S14]` |

- **操作步骤与关键连线**：

  1. **加载官方工作流**：教程提供含元数据的工作流 PNG，拖入画布或 `工作流 → 打开` 加载；系统会自动检测并提示下载所需模型 `[S14]` `[S26]`。
  2. **两组控制分支并行**（官方示例为 Pose 控人物 + Scribble 控猫咪滑板车）`[S14]`：
     ```text
     分支 A: Load Image(pose) → [预处理器] → Apply ControlNet(positive, negative, control_net)
     分支 B: Load Image(scribble) → [预处理器] → Apply ControlNet(接分支 A 的输出)
     最终 conditioning → KSampler.positive / negative
     ```
     官方原文："ComfyUI 通过 `Apply ControlNet` 节点的**链式连接方式**，允许多个 ControlNet 条件按顺序叠加应用" `[S14]`。端口名以本机 `/object_info` 为准 `[待实机核验]`。
  3. **强度平衡**：官方明确"如果一个区域的 ControlNet 强度明显高于另一个，可能导致该区域控制效果过强而抑制另一区域；**推荐为不同区域设置相似的强度值，例如都设为 1.0**" `[S14]`。
  4. **提示词要覆盖所有区域**：官方示例 `"A woman in red dress, a cat riding a scooter, detailed background, high quality"`，同时描述两个受控区域 `[S14]`。
  5. **两种混合方式**：区域分治（不同控制图管不同区域）与同一主体多维控制（Pose + Depth / Pose + Canny / Pose + Reference，参考图应对准同一主体）`[S14]`。
  6. **时间段控制（进阶）**：`start_percent` / `end_percent` 属于 `ControlNetApplyAdvanced` 一类进阶节点，可用于"前期锁构图、后期放开细节"；**官方混合 ControlNet 教程页未给出这两个参数的说明**，节点名与端口以本机 `/object_info` 为准 `[待实机核验]`，不要按旧插件文档照抄。
  7. **预处理器依赖**：Canny/Depth/OpenPose 等预处理器来自 `comfyui_controlnet_aux`，属社区包，需按 `R16-02` 的方法自审并在更新后验证兼容性 `[S42]`。

- **工作流与 API 文件占位清单**：`workflows/R06-02.json`（来源：官方 `mixing-controlnets` 教程工作流 PNG `[S14]`）；`workflows/R06-02.api.json`。

- **关键参数与调参边界**：已核验的官方锚点只有强度平衡建议 `1.0` `[S14]`；`start_percent` / `end_percent` 的取值范围与效果 `[待实机核验]`。本书不编造时间段数值。

- **成功验收标准**：两组控制图各自在对应区域生效；`CONDITIONING` 链式串联无类型报错；提示词同时覆盖两区域时画面不偏向单侧 `[待实机核验]`。

- **常见失败与定位**：
  - 一侧控制失效：强度差异过大，按第 3 步拉平 `[S14]`。
  - 预处理器节点 Missing：未安装 `comfyui_controlnet_aux` 或更新后未同步依赖 `[S42]` `[S08]`。
  - ControlNet 模型下拉为空：文件不在 `models/controlnet/` 或架构与基座不匹配 `[S14]` `[R16-01]`。
  - 导入工作流报未知节点：社区预处理器版本差异，用 `/object_info` 对照 `[S27]`。

- **成本与安全提醒**：本地免费；**社区预处理器为第三方代码，需按 `R02-04` / `R16-02` 审计**。若工作流混入付费 Partner 节点，运行会扣积分，用 `--disable-partner-nodes` 隔离 `[S24]` `[S29]`。

- **参考资料**：`[S08]` `[S14]` `[S24]` `[S26]` `[S27]` `[S29]` `[S35]` `[S42]`。

---

### R06-03：使用 `FLUX.2 Dev` 实现多参考图融合与产品样机生成

- **目标**：用原生多参考图像输入对齐材质、主体与场景光影，产出可用于提案的产品样机图，并避开目录放错与许可误判两个高频坑。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装`（较新 Core）；`Cloud` 由平台预装模型，工作流落在"模板库 → 图像"中 `[S17]` `[S06]`。找不到模板或报节点缺失时先更新 ComfyUI `[S05]`。

- **节点与能力来源分类**：`[Comfy Core]`（`FLUX.2 Pro` 才是 BFL API 版本，属 `[付费 Partner API]`，不要混为一谈）`[S17]`。

- **前置模型与许可来源**（官方 `FLUX.2 Dev` 页给出的三件套）`[S17]`：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 扩散主模型（量化权重） | `flux2_dev_fp8mixed.safetensors` | `models/diffusion_models/` | `Comfy-Org/flux2-dev` 的 `split_files/`；**上游 BFL 协议须当日复核** `[S17]` |
  | 文本编码器 | `mistral_3_small_flux2_bf16.safetensors` | `models/text_encoders/` | 同上 `[S17]` |
  | VAE | `flux2-vae.safetensors` | `models/vae/` | 同上 `[S17]` |

- **操作步骤与关键连线**：

  1. **从官方模板起手**：`工作流 → 浏览工作流模板` 搜索 `FLUX.2 Dev`；模板通过 `properties.models` 的 `name` / `url` / `directory` 自动提示缺失模型，按 `R02-03` 补全 `[S10]`。
  2. **按三目录精确放置**：`diffusion_models/` / `text_encoders/` / `vae/` **必须是一级目录**，否则模板仍判缺失 `[S10]` `[S17]`。
  3. **接入多参考图**：官方页说明该工作流支持原生多参考图像输入（对齐材质、主体、场景光影），参考图数量上限与分辨率上限以模板控件与官方页当日数值为准 `[待实机核验]` `[S17]`；把每张参考图接到模板中对应的 `Load Image` 输入端口 `[待实机核验]`。
  4. **样机提示词结构**：按"主体 + 材质 + 场景光影 + 镜头"分段描述，避免把参考图里已明确呈现的信息与提示词冲突；具体措辞效果 `[待实机核验]`。
  5. **许可与代际边界**：`FLUX.2 Dev` 是本地开源权重模型，`FLUX.2 Pro` 是 BFL API 版本；`FLUX.1 [dev]` 属于限非商用协议 `[README.md]`。商用交付前按 `R02-04` 逐条留痕 `[S17]` `[S35]`。

- **工作流与 API 文件占位清单**：`workflows/R06-03.json`（来源：官方 `FLUX.2 Dev` 模板 `[S10]` `[S17]`）；`workflows/R06-03.api.json`。

- **关键参数与调参边界**：本章只保证**模型目录与模板加载正确**；`steps` / `denoise` / 参考图权重等参数以官方模板默认值为准 `[待实机核验]`，本书不编造最佳值。

- **成功验收标准**：模板无 `Missing Models`；三个加载器各自选中对应文件；多参考图输入后能出图且不报张量维度错；归档包含模型文件名与协议复核日期 `[待实机核验]`。

- **常见失败与定位**：
  - 缺失模型提示但文件已下载：放进了 `checkpoints/` 或二级子目录 `[S10]` `[R02-02]`。
  - 模板节点 Missing：Core 版本过旧或导入失败，按 `S05` 更新 `[S05]` `[S17]`。
  - 报 VAE / CLIP 架构错配：混用了 Flux 与其它架构的组件，见 `R16-01`。
  - 商用合规被否：把 `FLUX.1 [dev]` 的非商用限制或 BFL 协议漏查 `[README.md]` `[S17]`。

- **成本与安全提醒**：本地 `[Comfy Core]` 免费；fp8 量化权重体积较大，磁盘与首载时间 `[待实机核验]`。若改用 `FLUX.2 Pro` API 或 Cloud，会触发账户、积分与素材出网 `[S17]` `[S06]` `[S24]`。

- **参考资料**：`[S05]` `[S06]` `[S10]` `[S17]` `[S24]` `[S35]` `[S36]` `[README.md]`。

---

### R06-04：使用 `Qwen-Image-Edit-2511` 做人物一致性编辑与 3D 相机多角度旋转

- **目标**：从单张人物/产品图出发，做材质替换与多视角重拍，并保持身份与视觉特征一致。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装`（需较新 Core 与模板包）/ `Cloud`；官方反复提示"找不到模板或节点缺失 → 先更新 ComfyUI，稳定版可能尚未包含新核心节点" `[S18]` `[S05]`。

- **节点与能力来源分类**：`[Comfy Core]`（含 3D 相机节点与子图封装）；Lightning / 多角度 LoRA 为可选权重，非自定义节点 `[S18]`。

- **前置模型与许可来源**（官方页给出的两套模板清单）`[S18]`：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 扩散模型（材质替换模板） | `qwen_image_edit_2511_bf16.safetensors` | `models/diffusion_models/` | `Comfy-Org/Qwen-Image-Edit_ComfyUI` `[S18]` |
  | 扩散模型（多角度模板） | `qwen_image_edit_2511_int8_convrot.safetensors` | `models/diffusion_models/` | 同一仓库的原生量化版本 `[S18]` `[S36]` |
  | 文本编码器 | `qwen_2.5_vl_7b_fp8_scaled.safetensors` | `models/text_encoders/` | `Comfy-Org/HunyuanVideo_1.5_repackaged` 的 `split_files/` `[S18]` |
  | VAE | `qwen_image_vae.safetensors` | `models/vae/` | `Comfy-Org/Qwen-Image_ComfyUI` `[S18]` |
  | 多角度 LoRA | `qwen-image-edit-2511-multiple-angles-lora.safetensors` | `models/loras/` | 多角度模板专用 `[S18]` |
  | 4 步加速 LoRA | `Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors` | `models/loras/` | `lightx2v/Qwen-Image-Edit-2511-Lightning`，可选 `[S18]` |

  各上游许可与商用范围按 `R02-04` 当日复核 `[S35]`。

- **操作步骤与关键连线**：

  1. **材质替换模板**：模板库搜索 `Qwen-Image-Edit-2511`；把主体图与材质图分别上传到两个 `Load Image` 节点（官方示例为 `leather_sofa.png` → 节点 41、`texture_fur.png` → 节点 83）`[S18]`。
  2. **多角度模板**：模板库搜索 `Generate Multiple Angles with 3D Camera Node`，把单张图放入 `Load Image`（示例节点 1）`[S18]`。
  3. **使用 3D 相机控件**：官方说明 `Compose Camera Angle Prompt` 节点在角度输入框上方提供 3D 视图，选好视角后会自动把镜头描述（例如 `front view eye-level shot medium shot`）写入提示词 `[S18]`：
     - `Camera / Object`：`Camera` 绕主体移动相机，`Object` 透过镜头转动主体；
     - `Horizontal angle`（水平 8 个位置，`Front` 到 `Front left`）、`Vertical angle`（4 档，`Low angle` 到 `High angle`）、`Shot size`（3 档，`Wide shot` 到 `Close-up`）；
     - `Preview` 画中画显示取景范围；把图像接到可选图像输入，会贴在主体正面，转动时更易分辨左右 `[S18]`。
  4. **Turbo 模式**：子图节点上的 `enable_turbo_mode` 默认开启，对应 **4 步 / CFG 1** 并加载 4 步 Lightning LoRA；关闭后为 **40 步 / CFG 4** 且不加载该 LoRA `[S18]`。这是本章少数有官方明确数值的参数，可直接照抄。
  5. **一致性增强点**：官方列出 2511 相对 2509 的改进包括减少图像漂移、改进角色一致性、多人合照一致性、内置热门社区 LoRA、工业设计与材质替换、几何推理辅助线 `[S18]`；**不提供一致性成功率百分比**，本书也不虚构此类数值。
  6. **许可与合规**：模型与 LoRA 来自多个上游仓库，逐个记录 URL 与协议 `[S18]` `[S35]`。

- **工作流与 API 文件占位清单**：`workflows/R06-04.json`（来源：模板库 `Qwen-Image-Edit-2511` / `Generate Multiple Angles with 3D Camera Node` `[S18]`）；`workflows/R06-04.api.json`。

- **关键参数与调参边界**：`enable_turbo_mode` 开 = `4 steps / CFG 1 + Lightning LoRA`，关 = `40 steps / CFG 4` `[S18]`。相机角度由节点自动生成提示词，**不要**同时手写互相冲突的镜头描述 `[待实机核验]`。

- **成功验收标准**：材质替换后主体形状保持不变；多角度模板在 8 个水平位置均能出图且身份特征连贯；两个 LoRA 均在 `models/loras/` 被识别 `[待实机核验]`。

- **常见失败与定位**：
  - 模板里节点 Missing：稳定版尚未包含新核心节点，按官方提示等待/切新版 `[S18]` `[S05]`。
  - 3D 视图不出现或角度不写入提示词：前端版本过旧，或使用了不含 `Compose Camera Angle Prompt` 的旧模板 `[S18]` `[待实机核验]`。
  - Turbo 关掉后极慢：符合官方 40 步设定，非故障 `[S18]`。
  - 模型架构错配：把 `bf16` 与 `int8_convrot` 两套模板的组件混用，见 `R16-01`。

- **成本与安全提醒**：本地 `[Comfy Core]` 免费；`int8_convrot` 为官方原生量化权重，优先于社区 GGUF `[S36]`。若在 Cloud 运行会消耗积分且素材需上传 `[S06]`。

- **参考资料**：`[S05]` `[S06]` `[S10]` `[S18]` `[S35]` `[S36]`。

---

### R06-05：传统 IP-Adapter Plus 的历史位置与迁移建议

- **目标**：为仍在维护的 SD1.5 / SDXL 老项目给出明确的"保留 / 迁移"判据，避免新项目误选一个已进入 maintenance-only 的插件。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装`（`Cloud` 固定节点集通常无法自行安装）`[S06]`；插件适用于 SD1.5 / SDXL 系管线 `[S45]`。

- **节点与能力来源分类**：`[社区自定义节点: cubiq/ComfyUI_IPAdapter_plus]`（GPL-3.0，**maintenance-only**）`[S45]`；替代方案为 `[Comfy Core]` 原生多参考模型 `[S17]` `[S18]`。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | IP-Adapter 权重与 CLIP Vision 编码器 | 由插件文档指定，随版本变化 | 插件约定的 `models/` 子目录 | 文件名与目录**以插件仓库当日 README 为准** `[待实机核验]` `[S45]` |
  | 替代：原生参考编辑模型 | 见 `R06-03` / `R06-04` | 见对应表格 | `[S17]` `[S18]` |

- **操作步骤与关键连线**：

  1. **先记录维护状态**：仓库 README 明确自 **2025-04-14** 起处于 **maintenance-only（仅维护）模式** `[S45]`。本书据此不把它作为新项目的首选。
  2. **判据表**：

     | 场景 | 建议 | 理由 |
     |---|---|---|
     | 已有 SD1.5/SDXL 工作流强依赖 IP-Adapter、且必须复现旧结果 | 保留，锁定插件版本与依赖快照 | 迁移会改变输出，见 `R16-04` 版本治理 `[S45]` |
     | 新项目需要人物/产品一致性、多参考图、多角度 | 用 `R06-03` / `R06-04` 的原生模板 | 原生架构已接管该能力 `[S17]` `[S18]` |
     | 需要在 Cloud 或 APP 模式交付 | 优先原生 Core 方案 | 云端无法自行安装社区节点 `[S06]` |
     | 生产环境需长期安全维护 | 迁移 | maintenance-only 意味着不新增功能 `[S45]` |

  3. **保留时的工程纪律**：把插件版本、依赖 `requirements.txt`、模型文件哈希写入 `R08-04` 归档包；按 `R16-04` 做快照回滚；按 `R02-04` 记录 GPL-3.0 许可 `[S45]`。
  4. **迁移时的验证**：以同一组输入图与固定 `seed` 做新旧对照，只比较"是否满足业务验收"，**不宣称一致性提升百分比** `[WRITING_GUIDE.md]`。
  5. **卸载与隔离**：迁移完成后用 `--disable-all-custom-nodes` 起一次干净内核，确认工作流不再依赖该插件 `[S34]`。

- **工作流与 API 文件占位清单**：`workflows/R06-05-legacy.json`（状态：`待实机导出`；仅用于老项目留档）；`workflows/R06-05-migrated.json`（来源：`R06-03` / `R06-04` 官方模板）。

- **关键参数与调参边界**：本书**不列举** IP-Adapter 的权重/权重类型参数——插件版本迭代后端口名可能变化，必须以本机 `/object_info` 与插件 README 为准 `[待实机核验]` `[S45]`。

- **成功验收标准**：老工作流在锁定版本下可复现；新工作流在 `--disable-all-custom-nodes` 的干净内核中仍能运行；归档包包含插件版本与哈希 `[待实机核验]`。

- **常见失败与定位**：
  - 更新 Core 后 IP-Adapter 节点失效：maintenance-only 插件与前端/后端版本不同步，按 `R16-02` 二分定位 `[S45]` `[S34]`。
  - 导入旧工作流报 Missing 节点：插件未安装或版本不符 `[S08]`。
  - 云端报"不支持的节点包"：云端固定节点集，见 `R01-04` `[S06]`。
  - 迁移后人物不一致：改用原生多参考模板并固定参考图，勿用旧插件参数硬套 `[S17]` `[S18]`。

- **成本与安全提醒**：本地免费；GPL-3.0 社区代码需按 `R02-04` 审计并在分发时遵守许可 `[S45]`；第三方插件的依赖安装属高风险操作，建议用 Manager `security_level` 管控（见 `R16-03`）`[S33]`。

- **参考资料**：`[S06]` `[S08]` `[S17]` `[S18]` `[S33]` `[S34]` `[S45]` `[WRITING_GUIDE.md]`。
