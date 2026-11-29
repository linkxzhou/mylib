# C09 本地开源视频生成与后期增强管线

> **优先级**：`P0` ｜ **前置知识**：`C02`、`C05`、`C08` ｜ **对应大纲**：[OUTLINE.md](../OUTLINE.md) `C09`
> **资料核验基准**：2026-11-25（Asia/Shanghai）。模型文件名、目录、模板名、参数约束与许可均对照 `[S19]` `[S20]` `[S21]` `[S37]` `[S41]` 及官方 `HunyuanVideo 1.5` 页面当前正文复核。
> **耗时引用规则**：本章唯一引用的耗时数字来自 `[S20]` 的 **RTX 4090** 测试条件，明确保留硬件条件；其它显存/耗时一律 `[待实机核验]`。
> **约定**：沿用 [`C01` 章首的全书统一约定](01-setup-hardware.md#全书统一约定阅读约定)。

## 本章目标

建立四大本地开源视频模型的选型与约束地图：`Wan 2.2`（5B / 14B 双专家）、`Wan 2.1 VACE`（统一控制与帧数数学）、`HunyuanVideo 1.5`（消费级显存两段式超分）、`LTX-2.5`（音画同步与多镜头 DFR），并接上视频拆合帧与后处理封装。

## 本章 Recipe 导航

| ID | 解决的问题 | 能力来源 | 主要资料 |
|---|---|---|---|
| `R09-01` | 按显存选 Wan 2.2 5B 还是 14B | `[Comfy Core]` | `S19` |
| `R09-02` | VACE 帧数/分辨率为什么总报错 | `[Comfy Core]` | `S20` |
| `R09-03` | 24GB 显存跑 720p→1080p | `[Comfy Core]` | HunyuanVideo 1.5 官方页 |
| `R09-04` | 音画同步、多镜头与 DFR | `[Comfy Core]` | `S21` |
| `R09-05` | 拆帧、补帧、超分与成片封装 | `[Comfy Core]` + `[社区自定义节点: VideoHelperSuite / Frame Interpolation]` | `S41` |

---

### R09-01：`Wan 2.2`（5B TI2V 轻量化 vs 14B MoE）文生视频与图生视频管线

- **目标**：按显存与任务类型在 5B 混合模型与 14B 高/低噪双专家之间选型，并正确放置分离组件权重。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装`（较新 Core）/ `Cloud`；官方提示"5B 版本配合 ComfyUI 原生 offloading 应能很好地适配 **8GB 显存**" `[S19]`——这是官方定性判断，具体峰值显存 `[待实机核验]`。找不到模板先更新 ComfyUI `[S05]` `[S19]`。

- **节点与能力来源分类**：`[Comfy Core]`（`Load Diffusion Model`、`Load CLIP`、`Load VAE`、`Wan22ImageToVideoLatent`、`EmptyHunyuanLatentVideo`、`WanFirstLastFrameToVideo` 等）`[S19]`。

- **前置模型与许可来源**：**Wan 2.2 系列基于 Apache-2.0，官方明确支持商业使用，只需保留原始版权声明与许可证文本** `[S19]`；权重取 `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` 的 `split_files/` `[S19]`。

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 5B 混合扩散模型 | `wan2.2_ti2v_5B_fp16.safetensors` | `models/diffusion_models/` | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged`，Apache-2.0 `[S19]` |
  | 5B 用 VAE | `wan2.2_vae.safetensors` | `models/vae/` | 同上 `[S19]` |
  | 14B T2V 高噪专家 | `wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors` | `models/diffusion_models/` | MoE 高噪阶段 `[S19]` |
  | 14B T2V 低噪专家 | `wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors` | `models/diffusion_models/` | MoE 低噪阶段 `[S19]` |
  | 14B I2V 高/低噪专家 | `wan2.2_i2v_high_noise_14B_fp16.safetensors` / `wan2.2_i2v_low_noise_14B_fp16.safetensors` | `models/diffusion_models/` | `[S19]` |
  | 14B 共用 VAE | `wan_2.1_vae.safetensors` | `models/vae/` | Wan2.1 VAE 与 2.2 兼容 `[S19]` |
  | 文本编码器 | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | `models/text_encoders/` | FP8 版本 `[S19]` |

- **操作步骤与关键连线**：

  1. **选型**：`Wan2.2-TI2V-5B`（5B，单一模型同时支持 T2V 与 I2V，官方定位"快速原型与创意探索"）；`Wan2.2-T2V-A14B` / `Wan2.2-I2V-A14B`（14B，MoE 由高噪专家 + 低噪专家按去噪时间步分工）`[S19]`。
  2. **5B 模板**（模板库搜 `Wan2.2 5B`）`[S19]`：
     - `Load Diffusion Model` 载 `wan2.2_ti2v_5B_fp16.safetensors`；`Load CLIP` 载 `umt5_xxl_fp8_e4m3fn_scaled.safetensors`；`Load VAE` 载 `wan2.2_vae.safetensors`；
     - 需要 I2V 时用 `Ctrl+B` 启用 `Load image` 节点上传图片；在 `Wan22ImageToVideoLatent` 调尺寸与总帧数 `length`；在 `CLIP Text Encoder` 改正负提示词；
     - `Ctrl(Cmd) + Enter` 运行。
  3. **14B T2V 模板**（`Wan2.2 14B T2V`）：**两个** `Load Diffusion Model` 分别载 high / low noise 专家，`Load VAE` 载 `wan_2.1_vae.safetensors`，`EmptyHunyuanLatentVideo` 调尺寸与 `length` `[S19]`。
  4. **14B I2V 模板**（`Wan2.2 14B I2V`）：`Load Image` 上传起始帧，其余同上 `[S19]`。
  5. **FLF2V 模板**（`Wan2.2 14B FLF2V`）：两个 `Load Image` 分别上传 `video_wan2_2_14B_flf2v_start_image.png` / `..._end_image.png`，在 `WanFirstLastFrameToVideo` 调尺寸；官方说明**默认尺寸设置得较小以防低显存用户消耗过多资源，显存充足可尝试 720P 左右** `[S19]`。
  6. **卸载与显存**：官方把 8GB 适配归功于"原生 offloading" `[S19]`；显存参数的显式边界见 `C15` `[S29]`，本章不额外堆砌启动 flag `[S36]`。

- **工作流与 API 文件占位清单**：`workflows/R09-01-5b.json` / `R09-01-14b-t2v.json` / `R09-01-14b-flf2v.json`（来源：官方模板库对应模板 `[S10]` `[S19]`，状态：`待实机导出`）；对应 `.api.json` 由 `文件 → 导出工作流 (API)` 生成。

- **关键参数与调参边界**：`length`（总帧数）与分辨率由模板内 `Wan22ImageToVideoLatent` / `EmptyHunyuanLatentVideo` / `WanFirstLastFrameToVideo` 控制 `[S19]`；具体取值与整除约束见 `R09-02` 与 `R16-01`，本书不编造最佳帧数 `[待实机核验]`。

- **成功验收标准**：三个加载器各自选中对应文件；5B/14B 模板无 `Missing Models`；FLF2V 输出确实由首帧过渡到末帧；归档包含 Apache-2.0 许可证文本 `[待实机核验]`。

- **常见失败与定位**：
  - 只放了一个 14B 专家模型：MoE 双阶段缺一，按第 3 步补齐 high + low `[S19]`。
  - 5B 用了 `wan_2.1_vae.safetensors`：5B 应用 `wan2.2_vae.safetensors`（14B 才用 2.1 VAE）`[S19]`。
  - FLF2V 首尾帧不生效：两个 `Load Image` 接反或尺寸不一致，见 `R09-02` 的整除约束。
  - 显存不足：优先依赖原生 offloading，再按 `C15` 调参 `[S19]` `[S29]`。
  - GGUF 社区版本加载失败：官方列出 GGUF 资源但需 `ComfyUI-GGUF`，原生不支持，见 `R02-03` `[S09]` `[S44]`。

- **成本与安全提醒**：本地 `[Comfy Core]` 免费，Apache-2.0 可商用但须保留版权与许可文本 `[S19]`；在 Cloud 运行按 GPU 时间扣积分 `[S06]`。

- **参考资料**：`[S05]` `[S06]` `[S09]` `[S10]` `[S19]` `[S29]` `[S36]` `[S44]`。

---

### R09-02：`Wan 2.1 VACE` 统一视频控制与帧数/分辨率数学校验

- **目标**：用单一 VACE 模型通过 `Bypass` 切换"文生视频 / 参考生视频 / 动作迁移 / 局部重绘 / 外扩 / 首尾帧"，并彻底解决帧数与宽高报错。

- **适用环境与版本基线**：全形态通用；**官方页面顶部明确写着"本篇文档需要更新，还需一定准备时间，在此之前请参考模板中的备注信息使用"，且 Inpainting / Outpainting / 首尾帧等小节仍标 `[待更新]`** `[S20]`。因此本章把模板内备注视为一手依据，所有未定稿操作标 `[待实机核验]`。VACE 基于 **Apache-2.0**，可用于个人或商业用途 `[S20]`。

- **节点与能力来源分类**：`[Comfy Core]`（`Load Diffusion Model`、`Load CLIP`、`Load VAE`、`WanVaceToVideo`）；控制视频预处理可用 `[社区自定义节点: comfyui_controlnet_aux]` `[S20]` `[S42]`。

- **前置模型与许可来源** `[S20]`：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | VACE 14B（支持 720P） | `wan2.1_vace_14B_fp16.safetensors` | `models/diffusion_models/` | `Comfy-Org/Wan_2.1_ComfyUI_repackaged`，Apache-2.0 `[S20]` |
  | VACE 1.3B（仅 480P） | `wan2.1_vace_1.3B_fp16.safetensors` | `models/diffusion_models/` | 同上 `[S20]` |
  | 文本编码器（二选一） | `umt5_xxl_fp16.safetensors` 或 `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | `models/text_encoders/` | 同上 `[S20]` |
  | VAE | `wan_2.1_vae.safetensors` | `models/vae/` | 同上 `[S20]` |

- **操作步骤与关键连线**：

  1. **一套模板，Bypass 切换**：官方说明"几个工作流都使用同一套工作流模板，通过 Bypass 不同节点来启用/禁用不同输入" `[S20]`。取消 Bypass 的三种官方方法：选中节点后点选择工具箱标识箭头；右键 `模式(Mode) → 总是(Always)`；右键 `绕过(Bypass)` 切换 `[S20]`（与 `R03-04` 一致）。
  2. **加载三件套**：`Load Diffusion Model` 载 VACE 权重，`Load CLIP` 载所选 umt5，`Load VAE` 载 `wan_2.1_vae.safetensors` `[S20]`。
  3. **模式对照**（官方列出的模板）`[S20]`：

     | 模板名 | 关键输入 | 状态 |
     |---|---|---|
     | `Wan2.1 VACE 文生视频` | 正负 `CLIP Text Encode` + `WanVaceToVideo` 尺寸/帧数 | 已给运行步骤 |
     | VACE 图生视频 | 取消 `Load reference image` 下 `Load image` 的 Bypass | 已给运行步骤 |
     | `Wan2.1 VACE Control Video` | `Load Image` 参考图 + `Load Video` 控制视频（可用 `comfyui_controlnet_aux` 预处理） | 已给运行步骤 |
     | `Wan2.1 VACE Inpainting` | 输入视频 + 带遮罩首帧 + 参考图 | 官方标 `[待更新]` |
     | `Wan2.1 VACE Outpainting` | 输入视频 | 官方标 `[待更新]` |
     | `Wan2.1 VACE First-Last Frame` | 首帧 + 末帧 | 官方标 `[待更新]`，但给出帧数约束 |

  4. **数学校验清单**（本题核心）`[S20]`：

     | 约束 | 官方原文 | 校验方式 |
     |---|---|---|
     | 首尾帧生效 | "`length` 设置必须满足 `length-1` 能被 4 整除" | `(length - 1) % 4 == 0` |
     | batch 设置 | "`Batch_size` 设置必须满足 `Batch_size = length - 2`" | `batch_size == length - 2` |
     | 宽高 | "由于对应节点有宽度和高度的步长要求，如果图片尺寸无法被 16 整除，可能会出现报错提示" | `width % 16 == 0 and height % 16 == 0` |

     例：`length = 81` → `(81-1)%4 = 0` ✓，`batch_size = 79`；`length = 49` → `48%4 = 0` ✓，`batch_size = 47`。官方示例分辨率 `720x1280` 与 `640x640` 均满足 16 整除 `[S20]`。
  5. **耗时参考（必须带硬件条件）**：官方写明"在测试过程中，使用 **4090 显卡**：`720x1280` 生成 **81 帧约 40 分钟**；`640x640` 生成 **49 帧约 7 分钟**；不过 720P 视频质量会更好" `[S20]`。**这不是本书实测**，其它硬件 `[待实机核验]`，不得据此推算本地耗时。
  6. **输出位置**：生成完成后视频自动保存到 `ComfyUI/output/video`（子文件夹取决于 `save video` 节点设置）`[S20]`。若无法从 mp4 加载工作流，官方提示确认前端版本为 `requirements.txt` 中的最新版 `[S20]` `[S05]`。

- **工作流与 API 文件占位清单**：`workflows/R09-02.json`（来源：官方 `Wan2.1 VACE 文生视频` / `Control Video` 模板 `[S20]`，状态：`待实机导出`）；`workflows/R09-02.api.json`。

- **关键参数与调参边界**：`length` / `batch_size` / `width` / `height` 是**强约束**而非可调口感参数，三条校验必须同时通过 `[S20]`；首次运行官方建议 `640x640` `[S20]`。

- **成功验收标准**：三条数学校验全通过；模板能通过 Bypass 切换模式而不重建图；输出落在 `ComfyUI/output/video`；归档记录 `S20` 的耗时引用及其 4090 硬件条件 `[待实机核验]`。

- **常见失败与定位**：
  - 首尾帧完全不起作用：`length-1` 不能被 4 整除，或 `batch_size ≠ length-2` `[S20]`。
  - 宽高报错：尺寸不能被 16 整除；官方提醒"用获取图片尺寸的节点设分辨率"会因步长要求报错 `[S20]`。
  - 从 mp4 拖入只出现媒体节点而非工作流：前端版本过旧，按 `requirements.txt` 更新 `[S20]` `[S05]`。
  - 局部重绘/外扩跑不通：官方该两节仍标 `[待更新]`，以模板内备注为准 `[S20]` `[待实机核验]`。

- **成本与安全提醒**：本地 `[Comfy Core]` 免费、Apache-2.0 可商用 `[S20]`；长视频任务耗时显著（官方 4090 参考值见上），Cloud 运行会按 GPU 时间扣积分并受单次最长运行时间限制 `[S06]`。

- **参考资料**：`[S05]` `[S06]` `[S08]` `[S20]` `[S42]`。

---

### R09-03：`HunyuanVideo 1.5` 消费级 24GB 显存 720p→1080p 空间超分管线

- **目标**：用 8.3B 轻量模型在消费级显卡上先出 720p，再经蒸馏超分模型升到 1080p，形成两段式工作流。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装` / `Cloud`；官方称该模型"可在消费级 GPU（**24GB 显存**）上提供旗舰级质量"、原生 720p 输出可升级至 1080p，支持 5–10 秒 T2V/I2V `[HunyuanVideo 1.5 官方页]`。该数字是官方定位，具体峰值显存 `[待实机核验]`。

- **节点与能力来源分类**：`[Comfy Core]`（`DualCLIPLoader`、`CLIPVisionLoader`、`Load Diffusion Model`、`Load VAE`，超分为模板内可选节点）`[HunyuanVideo 1.5 官方页]`。

- **前置模型与许可来源**（官方页给出的目录清单）：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | T2V 扩散模型 | `hunyuanvideo1.5_720p_t2v_fp16.safetensors` | `models/diffusion_models/` | `Comfy-Org/HunyuanVideo_1.5_repackaged` 一类仓库；**许可按上游模型卡复核** `[S35]` |
  | I2V 扩散模型 | `hunyuanvideo1.5_720p_i2v_fp16.safetensors` | `models/diffusion_models/` | 同上 |
  | 1080p 蒸馏超分模型 | `hunyuanvideo1.5_1080p_sr_distilled_fp16.safetensors` | `models/diffusion_models/` | 官方称使用蒸馏模型高效输出高分辨率 `[官方页]` |
  | 共用文本编码器 1 | `qwen_2.5_vl_7b_fp8_scaled.safetensors` | `models/text_encoders/` | `DualCLIPLoader.clip_name1` `[官方页]` |
  | 共用文本编码器 2 | `byt5_small_glyphxl_fp16.safetensors` | `models/text_encoders/` | `DualCLIPLoader.clip_name2` `[官方页]` |
  | 共用 VAE | `hunyuanvideo15_vae_fp16.safetensors` | `models/vae/` | `[官方页]` |
  | I2V 用 CLIP Vision | `sigclip_vision_patch14_384.safetensors` | `models/clip_vision/` | `CLIPVisionLoader` `[官方页]` |

- **操作步骤与关键连线**：

  1. **加载官方模板**：模板库搜 `Hunyuan Video 1.5 T2V` 或 `Hunyuan Video 1.5 I2V` `[官方页]` `[S10]`。
  2. **T2V 步骤**（官方给出的确切检查项）`[官方页]`：
     - `DualCLIPLoader` 的 `clip_name1 = qwen_2.5_vl_7b_fp8_scaled.safetensors`、`clip_name2 = byt5_small_glyphxl_fp16.safetensors`；
     - `Load Diffusion Model` 载 `hunyuanvideo1.5_720p_t2v_fp16.safetensors`；
     - `Load VAE` 载 `hunyuanvideo15_vae_fp16.safetensors`；
     - `Queue` / `Ctrl(Cmd) + Enter` 运行。
  3. **I2V 额外步骤**：在上述基础上 `CLIPVisionLoader` 载 `sigclip_vision_patch14_384.safetensors`，`Load Diffusion Model` 换 `..._i2v_fp16.safetensors`，并在 `Load Image` 上传起始帧 `[官方页]`。
  4. **启用两段式超分**：两个模板均含可选超分辨率节点，启用后使用 `hunyuanvideo1.5_1080p_sr_distilled_fp16.safetensors` 把 720p 输出放大到 1080p `[官方页]`。这是**空间超分**，与 `R09-04` 的 DFR 精修不是同一机制。
  5. **Step Distillation 与规模**：官方把 8.3B 参数与 24GB 显存定位为"大幅降低门槛" `[官方页]`；具体蒸馏步数设置由模板控件给出 `[待实机核验]`。

- **工作流与 API 文件占位清单**：`workflows/R09-03-t2v.json` / `R09-03-i2v.json`（来源：官方模板 `[官方页]`，状态：`待实机导出`）；对应 `.api.json`。

- **关键参数与调参边界**：视频时长官方定位 5–10 秒、原生 720p 可升 1080p `[官方页]`；`length` / 分辨率 / 蒸馏步数以模板默认值为准 `[待实机核验]`，本书不编造具体帧数。

- **成功验收标准**：`DualCLIPLoader` 两个 `clip_name` 均正确；关闭超分时输出 720p、开启后为 1080p；I2V 模板能识别 `sigclip` 视觉编码器 `[待实机核验]`。

- **常见失败与定位**：
  - 文本编码器只接了一个：官方明确 T2V/I2V 均需 `DualCLIPLoader` 的两个模型 `[官方页]`。
  - 1080p 超分未生效：超分节点被 `Bypass` 或超分权重未放 `models/diffusion_models/` `[S08]` `[R02-02]`。
  - I2V 报视觉编码器缺失：`sigclip_vision_patch14_384.safetensors` 不在 `models/clip_vision/` `[官方页]`。
  - 显存不足：按 `C15` 处理，勿盲目堆启动 flag `[S29]` `[S36]`。

- **成本与安全提醒**：本地 `[Comfy Core]` 免费；腾讯混元模型的具体商用条款须按 `R02-04` 复核当日模型卡 `[S35]`；Cloud 运行消耗积分 `[S06]`。

- **参考资料**：`[S06]` `[S08]` `[S10]` `[S29]` `[S35]` `[S36]` `[HunyuanVideo 1.5 官方页]`（`RESEARCH_NOTES.md` 第三节已核验深链 `tutorials/video/hunyuan/hunyuan-video-1-5`）。

---

### R09-04：`LTX-2.5` 音画同步、多镜头提示与 DFR 管线

- **目标**：利用蒸馏两阶段（DFR）与原生多镜头能力生成带同步音频的视频，并提前处理 Hugging Face gated 授权。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装`（需较新 Core）/ `Cloud`；官方提示"Cloud 会在稳定版本发布后更新"，因此本地最新版（每夜版）与稳定版可能节点不齐 `[S21]` `[S05]`。

- **节点与能力来源分类**：`[Comfy Core]`；模型权重为 **gated 受控访问** `[S21]`。

- **前置模型与许可来源**：模型托管在 HF 的 `Lightricks/LTX-2.5` 与 `Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler`，**打开仓库页面接受许可协议并等待访问申请获批**，未获权限时下载会失败 `[S21]`；具体许可条款以当日模型卡为准 `[S35]`。

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 蒸馏扩散模型 | `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` | `models/diffusion_models/` | gated `[S21]`；`int8-convrot` 为官方原生量化 `[S36]` |
  | 文本编码器 | `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` | `models/text_encoders/` | 内置定制 Gemma 4 12B `[S21]` |
  | 提示词增强器（可选） | `gemma4_e2b_it_int8_convrot.safetensors` | `models/text_encoders/` | 仅启用 `prompt_enhance` 时需要 `[S21]` |
  | 视频 / 音频 VAE | `ltx-2.5-video-vae-bf16.safetensors` / `ltx-2.5-audio-vae-bf16.safetensors` | `models/vae/` | 音画同步各一路 `[S21]` |
  | 空间放大模型 | `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` | `models/latent_upscale_models/` | T2V/I2V 用；FLF2V 不需 `[S21]` |

- **操作步骤与关键连线**：

  1. **先拿授权**：在两个 gated 仓库接受协议并等待批准，再按模板弹窗下载模型 `[S21]`。
  2. **更新并选择模板**：`模板库 → 视频 → LTX-2.5`；官方内置四个原生工作流 `[S21]`：**T2V**（可选空间放大）、**I2V**（以首帧为起点）、**FLF2V**（首末帧插值）、**DFR**（Diffusion Fidelity Rendering，生成带音频的视频，可从图像或文本出发；`Switch to T2V` 可纯文本运行同一管线）。DFR 现已拆为独立页面 `ltx-2-5-dfr` `[S21]`。
  3. **按目录放文件**：注意 `latent_upscale_models/` 这个易错目录，以及**视频 VAE 与音频 VAE 是两个文件** `[S21]` `[R02-02]`。
  4. **提示词写法**（官方技巧）`[S21]`：T2V 用一段连贯文字描述镜头类型、场景、动作、角色与相机移动，并**描述所需声音与对话**（模型会同步生成音频）；I2V 描述"接下来发生什么"而非重复画面已有内容，并用"将提供的起始图像作为第一帧"锚定；FLF2V 描述两帧之间的过渡并保持相同宽高比。
  5. **提示词增强器**：工作流默认关闭，在 LTX-2.5 节点启用 `prompt_enhance` 可把短提示扩展为电影级指令，但**需要单独约 5 GB 的增强器模型并增加约 1–2 分钟生成时间**（官方给出的定性/定量说明，硬件条件未注明）`[S21]` `[待实机核验]`。
  6. **能力边界记录**：官方称支持原生多镜头（一次生成多个连接式镜头并保持角色/环境/光影/声音一致）、自动时长、原生 4K HDR / 最高 50 FPS、RAW 工作流 `[S21]`——这些是**官方页面宣称的规格**，本书不宣称已实测 `[待实机核验]`。

- **工作流与 API 文件占位清单**：`workflows/R09-04-t2v.json` / `R09-04-dfr.json`（来源：官方 `LTX-2.5 T2V` / `DFR` 模板 `[S21]`，状态：`待实机导出`）；对应 `.api.json`。

- **关键参数与调参边界**：`prompt_enhance` 默认关闭 `[S21]`；`Switch to T2V` 用于 DFR 纯文本模式 `[S21]`；其它 `length` / 分辨率以模板控件为准 `[待实机核验]`。gated 授权是**前置条件**，不是可调参数 `[S21]`。

- **成功验收标准**：gated 授权已获批且模型下载成功；五个目录均放齐对应文件；DFR 模板输出含同步音频；归档记录授权账号归属与复核日期 `[待实机核验]`。

- **常见失败与定位**：
  - 下载返回 401/403：gated 未同意协议或申请未获批 `[S21]` `[R02-04]`。
  - 空间放大模型找不到：误放 `models/upscale_models/`，应为 `models/latent_upscale_models/` `[S21]`。
  - 只有视频没有音频：缺 `ltx-2.5-audio-vae-bf16.safetensors` 或未走 DFR 管线 `[S21]`。
  - 模板节点 Missing：稳定版未含新核心节点，更新 ComfyUI `[S05]` `[S21]`。

- **成本与安全提醒**：本地 `[Comfy Core]` 免费但**必须先获 gated 授权**，授权状态需按 `R02-04` 留痕；启用增强器会增加模型体积与时间 `[S21]`；Cloud 运行消耗积分 `[S06]`。

- **参考资料**：`[S05]` `[S06]` `[S21]` `[S35]` `[S36]` `[S37]`。

---

### R09-05：视频拆帧、音频混流封装（VHS）、帧插值与视频放大

- **目标**：把模型输出的一组 `IMAGE` 帧与音轨封装为可交付的 MP4/WebM，并说明补帧与视频超分的接入位置。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装`（`Cloud` 固定节点集能否安装社区包需以平台为准）`[S06]`；`ComfyUI-VideoHelperSuite` 为社区包 GPL-3.0 `[S41]`。

- **节点与能力来源分类**：`[Comfy Core]`（部分视频加载/保存能力）+ `[社区自定义节点: Kosinkadink/ComfyUI-VideoHelperSuite]`（`Video Combine`）+ `[社区自定义节点: Frame Interpolation 类包]`（FILM/RIFE，可选）`[S41]`。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 上游视频模型权重 | 见 `R09-01`–`R09-04` | 对应 `models/` 子目录 | 按各 Recipe 的许可表核查 `[S19]` `[S20]` `[S21]` |
  | 插帧/视频超分模型 | 由所选社区包文档指定 | 社区包约定目录 | **文件名与目录以插件当日 README 为准** `[待实机核验]` |

- **操作步骤与关键连线**：

  1. **确认生态位**：`VideoHelperSuite` 提供视频加载拆帧、`Video Combine` 合成与多音轨 MP4/WebM/GIF 输出，是 AI 短剧成片封装的常用社区插件 `[S41]`；插件为 GPL-3.0，需按 `R02-04` 审计。
  2. **拆帧 → 处理 → 合帧链路**（端口名以本机 `/object_info` 为准 `[待实机核验]`）：
     ```text
     Load Video / Load Image 序列 → IMAGE 帧批次
       → [可选] 插帧（FILM/RIFE）/ 视频超分 / 逐帧编辑
       → Video Combine(images, audio?, fps, format, ...) → MP4 / WebM / GIF
     ```
     `Video Combine` 的具体输入端口、`fps`、编码参数与音轨接口以插件版本文档为准 `[待实机核验]` `[S41]`。
  3. **接入补帧与超分**：插帧用于把低帧率输出变顺滑，视频超分用于提升成片分辨率；两者应放在**合帧之前**。社区包的节点名、模型下载与依赖差异较大，本书不写死节点名 `[待实机核验]`；`Wan 2.1 VACE` 官方页说明 `ComfyUI/output/video` 为默认视频输出目录 `[S20]`。
  4. **复用元数据机制**：官方 VACE 与 LTX 页面都提到"含工作流元数据的 mp4 可拖入画布恢复工作流"，若无法加载需更新前端到 `requirements.txt` 指定版本 `[S20]` `[S26]` `[S05]`。
  5. **成片归档**：把 `fps`、帧数、音轨来源、编码参数、`manifest.json` 一并写入 `R08-04` 的归档包；`C10` 的短剧链会复用本 Recipe 的封装步骤。

- **工作流与 API 文件占位清单**：`workflows/R09-05.json`（来源：VHS 插件 `example_workflows` 或官方视频模板后接 `Video Combine`，状态：`待实机导出`）；`workflows/R09-05.api.json`。

- **关键参数与调参边界**：`fps` 与帧数决定成片时长（`时长 = 帧数 / fps`，需与上游 `length` 一致）；本书不推荐未经核验的插帧倍率或编码参数 `[待实机核验]`。

- **成功验收标准**：`Video Combine` 输出可播放且有音轨（若接入）；成片时长与"帧数 / fps"一致；输出 mp4 能被拖回画布恢复工作流（未启用 `--disable-metadata` 时）`[S26]` `[待实机核验]`。

- **常见失败与定位**：
  - 成片无声：音轨未接到 `Video Combine` 的音频输入，或上游只生成了视频 VAE 输出 `[S21]`。
  - 时长不对：`fps` 与帧数不匹配，按第 5 步校验。
  - 拖入 mp4 只出现媒体节点：前端版本过旧，按官方提示更新 `[S20]` `[S05]`。
  - 插件报依赖冲突：按 `R16-02` 用 `--disable-all-custom-nodes` 与二分法定位 `[S34]`。

- **成本与安全提醒**：本地免费；VHS 与插帧包均为社区代码（GPL-3.0 等），需自审依赖与许可 `[S41]` `[R02-04]`。成片含工作流元数据，对外交付前按 `R04-02` 脱敏 `[S26]`。

- **参考资料**：`[S05]` `[S06]` `[S19]` `[S20]` `[S21]` `[S26]` `[S34]` `[S41]` `[S42]`。
