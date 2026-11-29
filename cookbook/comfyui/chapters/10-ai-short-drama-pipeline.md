# C10 AI 短剧专题：分镜、跨镜一致性与音画合成

> **优先级**：`P0` ｜ **前置知识**：`C06`、`C08`、`C09` ｜ **对应大纲**：[OUTLINE.md](../OUTLINE.md) `C10`
> **资料核验基准**：2026-11-25（Asia/Shanghai）。模型文件名、目录、模板名、token 上限、Turbo 参数与 Router `content` 角色均对照 `[S17]` `[S18]` `[S19]` `[S20]` `[S21]` `[S22]` `[S23]` `[S24]` `[S41]` 及官方 `Comfy Router` 快速入门当前正文复核。
> **专题纪律**：本书**不虚构一致性成功率、相似度百分比或"一次通过率"**；所有跨镜效果结论一律 `[待实机核验]` `[WRITING_GUIDE.md]`。
> **约定**：沿用 [`C01` 章首的全书统一约定](01-setup-hardware.md#全书统一约定阅读约定)。

## 本章目标

把"角色定妆 → 多镜头分镜图 → 首尾帧/动作可控动态视频 → 视频抠像合成 → 本地配乐混音 → 粗剪导出"串成一条工业化可执行链，并单列闭源商业视频 API 的客观对照：可控性、隐私、积分成本与审核边界。

## 资产目录约定（本书建议，非官方强制）

```text
drama/<project>/
├── 00_bible/            角色卡、正/侧/背三视图、服装与表情锚点图、风格说明
├── 01_keyframes/        按镜号命名的首帧/尾帧：SH010_start.png、SH010_end.png ...
├── 02_clips/            动态片段（mp4/webm）与对应参数 manifest
├── 03_masks/            SAM 3.1 输出的分割遮罩与前景层
├── 04_audio/            ACE-Step 1.5 BGM、对白、音效
├── 05_export/           成片与剪辑序列
└── repro/               seed / 模型哈希 / 环境锚点（见 R08-04）
```

![图 10-1　AI 短剧从视觉圣经到成片的流水线](../images/c10-drama-pipeline.png)

*图 10-1　AI 短剧从视觉圣经到成片的流水线（本书绘制，对应上文资产目录约定；源文件 `images/src/c10-drama-pipeline.dot`）。虚线为可选切换：商业闭源 API 按次扣积分且素材需上传出网，仅作客观对照，本书不承诺任何一致性成功率。*

## 本章 Recipe 导航

| ID | 解决的问题 | 能力来源 | 主要资料 |
|---|---|---|---|
| `R10-01` | 角色跨镜头走形 | `[Comfy Core]` | `S17` `S18` |
| `R10-02` | 分镜关键帧批量产出与多角度重拍 | `[Comfy Core]` | `S18` `S16` |
| `R10-03` | 长镜头拼接与平滑转场 | `[Comfy Core]` | `S19` `S20` |
| `R10-04` | 抠像合成 + 本地 BGM + 成片封装 | `[Comfy Core]` + `[社区自定义节点: VideoHelperSuite]` | `S22` `S23` `S41` |
| `R10-05` | 商业闭源 API 值不值得切 | `[付费 Partner API 对照]` | `S24` Router 官方页 |

---

### R10-01：短剧角色定妆三视图与跨镜头视觉圣经（Visual Bible）生成

- **目标**：从一张主设定图生成正/侧/背三视图与服装、表情锚点图，形成后续所有镜头的唯一参照。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装`（较新 Core 与模板包）/ `Cloud`；`Qwen-Image-Edit-2511` 多角度模板与 `FLUX.2 Dev` 多参考模板均需先更新 ComfyUI `[S18]` `[S17]` `[S05]`。

- **节点与能力来源分类**：`[Comfy Core]`（`Compose Camera Angle Prompt`、3D 相机节点、子图封装、多参考加载器）。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | `Qwen-Image-Edit-2511` 多角度所需权重 | `qwen_image_edit_2511_int8_convrot.safetensors`、`qwen_2.5_vl_7b_fp8_scaled.safetensors`、`qwen_image_vae.safetensors`、`qwen-image-edit-2511-multiple-angles-lora.safetensors`、Lightning 4 步 LoRA | 依次为 `models/diffusion_models/`、`models/text_encoders/`、`models/vae/`、`models/loras/` | 多个上游仓库，**逐个记录 URL 与协议** `[S18]` `[S35]` |
  | `FLUX.2 Dev` 多参考所需权重 | `flux2_dev_fp8mixed.safetensors`、`mistral_3_small_flux2_bf16.safetensors`、`flux2-vae.safetensors` | `models/diffusion_models/`、`models/text_encoders/`、`models/vae/` | 上游 BFL 协议须当日复核 `[S17]` |
  | 主设定图 | 项目自备 PNG | `ComfyUI/input/` 或 `drama/<project>/00_bible/` | 人物肖像素材需按 `R02-04` 记录来源与授权 |

- **操作步骤与关键连线**：

  1. **主图定妆**：用 `R06-04` 的 `Qwen-Image-Edit-2511` 材质替换模板做服装/材质定妆，或用 `R06-03` 的 `FLUX.2 Dev` 多参考模板融合主设定与风格参考 `[S18]` `[S17]`。
  2. **生成三视图**：加载模板 `Generate Multiple Angles with 3D Camera Node`，在 `Compose Camera Angle Prompt` 的 3D 视图中依次选 `Front` / 侧向 / `Front left` 等水平位置，`Vertical angle` 保持同一档、`Shot size` 保持一致；节点会自动把镜头描述写入提示词 `[S18]`。官方给出水平 8 个位置、垂直 4 档、景别 3 档 `[S18]`。
  3. **固定一致性条件**：同一 `seed`、同一组模型文件、同一 `enable_turbo_mode` 设置；把每次的角度与输出文件名写进 `00_bible/manifest.json`。Turbo 开 = `4 步 / CFG 1` 并加载 Lightning LoRA，关 = `40 步 / CFG 4` `[S18]`。
  4. **建立视觉圣经**：从生成结果中**人工筛图**（官方 `R10-02` 也强调人工筛图），把正/侧/背与服装、表情锚点定为唯一参照；后续每个镜头都以这些图为参考输入，而不是每次重新描述角色。
  5. **一致性增强点记录**：官方列出 2511 的改进包括减少图像漂移、改进角色一致性、多人合照一致性 `[S18]`，但**未给成功率数据**；本书不量化，实际跨镜表现 `[待实机核验]`。
  6. **交付前脱敏**：视觉圣经 PNG 默认内嵌提示词与工作流，按 `R04-02` 处理 `[S26]`。

- **工作流与 API 文件占位清单**：`workflows/R10-01.json`（来源：官方多角度模板 `[S18]`，状态：`待实机导出`）；`workflows/R10-01.api.json`；`drama/<project>/00_bible/manifest.json`（状态：`模板待实机导出`）。

- **关键参数与调参边界**：`enable_turbo_mode` 的 4 步 / 40 步对照为官方明确数值 `[S18]`；相机角度由节点自动写提示词，勿同时手写冲突镜头描述 `[待实机核验]`。

- **成功验收标准**：`00_bible/` 内含正/侧/背三视图与至少一组服装/表情锚点；每个文件在 manifest 中可反查角度与 `seed`；后续镜头确实引用了这些锚点图 `[待实机核验]`。

- **常见失败与定位**：
  - 多角度模板节点 Missing：稳定版未含新核心节点，更新 ComfyUI `[S18]` `[S05]`。
  - 三视图身份明显漂移：换模板/固定 `seed` 并检查是否每次都重新加载了不同量化权重；效果改善程度 `[待实机核验]`。
  - 角度提示词互相冲突：手写描述覆盖了节点自动生成的镜头描述 `[S18]`。
  - 混用 `bf16` 与 `int8_convrot` 两套组件造成报错：见 `R16-01`。

- **成本与安全提醒**：本地 `[Comfy Core]` 免费；人像素材与模型许可按 `R02-04` 留痕 `[S35]`；Cloud 运行消耗积分且素材需上传 `[S06]`。

- **参考资料**：`[S05]` `[S06]` `[S17]` `[S18]` `[S26]` `[S35]`。

---

### R10-02：分镜关键帧批量生成与多角度机位重拍（Multi-Angle Reshoot）

- **目标**：按镜号批量产出首帧/尾帧关键图，并在需要改机位时用 3D 相机节点重拍，全程保持角色与场景锚点不变。

- **适用环境与版本基线**：全形态通用；批量能力依赖 `C08` 的 `Create List` / `Start Loop` / `End Loop` / API 脚本 `[S16]`；多角度能力依赖 `C06` 的 3D 相机模板 `[S18]`。

- **节点与能力来源分类**：`[Comfy Core]`；Comfy Hub Grid 在 Cloud 上运行属 `[Comfy Cloud 付费资源]` `[S16]`。

- **前置模型与许可来源**：沿用 `R10-01` 的模型与视觉圣经锚点图；本 Recipe 不新增权重。

- **操作步骤与关键连线**：

  1. **把分镜表变成列表**：每个镜号一条提示词，按 `R08-02` 用 `Text (Multiline)` + `splitlines (from data list)`（关闭 `keepends`）或 `Create List` 接入 `CLIP Text Encode.text`；注意列表**按位置配对、不是笛卡尔积** `[S16]`。
  2. **批量提交**：小规模用 `Start Loop(mode=List)` + `End Loop(accumulate=True)` + `Make Image Grid`；大规模用 `R08-04` 的 `batch.py`，`AXES` 里以 `"6.text"` 之类的 `<节点ID>.<输入名>` 写分镜提示词列表，`"3.seed"` 固定 `[S16]`。
  3. **统一参考输入**：每个镜号都把 `00_bible/` 的锚点图接到模板的参考图输入端口（端口名以本机 `/object_info` 为准 `[待实机核验]`），避免"每镜重新描述角色"造成漂移。
  4. **多角度重拍**：某镜号需要换机位时，把该镜首帧送入 `Generate Multiple Angles with 3D Camera Node` 模板，用 `Camera`（绕主体移动）或 `Object`（转动主体）重选视角，`Preview` 检查取景后运行 `[S18]`。
  5. **人工筛图**：按镜号把选中的首帧/尾帧写入 `01_keyframes/SHxxx_start.png` / `SHxxx_end.png`，并在 `manifest.json` 记录 `seed`、提示词、角度、参考图哈希；未选中的候选图保留在 `01_keyframes/candidates/` 便于回溯。
  6. **归档**：`repro/` 保存基准 API JSON、模型哈希与环境锚点（`R08-04`）`[S05]` `[S26]`。

- **工作流与 API 文件占位清单**：`workflows/R10-02.api.json`（来源：分镜基准工作流 `文件 → 导出工作流 (API)`）；`drama/<project>/01_keyframes/manifest.json`；`batch/manifest.json`（`batch.py` 产出）`[S16]`。

- **关键参数与调参边界**：`seed` 固定才能跨镜对比 `[S16]`；`keepends` 必须关闭、`End Loop.accumulate` 必须开启 `[S16]`；`MAX_IN_FLIGHT` 不超过套餐并发上限（Standard 1 / Creator 3 / Pro 5）`[S16]`。

- **成功验收标准**：每个镜号都有命名的首帧/尾帧且可在 manifest 中反查参数；同一角色锚点被所有镜头引用；批量数量与 `AXES` 组合数一致 `[待实机核验]`。

- **常见失败与定位**：
  - 3 个镜号 + 3 个种子只出 3 张：列表按位置配对，交叉需走脚本 `[S16]`。
  - 只保存最后一张关键帧：`End Loop.accumulate` 未开启 `[S16]`。
  - 跨镜角色不一致：锚点图未接入或每次用了不同模型/量化权重；改善幅度 `[待实机核验]`。
  - 批量提交 `429`：`MAX_IN_FLIGHT` 超套餐上限，按 `Retry-After` 退避 `[S16]`。

- **成本与安全提醒**：本地免费；Cloud 批量运行按 GPU 时间扣积分，Hub Grid 标签页运行前会显示图像数量与费用 `[S16]` `[S06]`。分镜提示词可能含未公开剧情，输出元数据按 `R04-02` 脱敏 `[S26]`。

- **参考资料**：`[S05]` `[S06]` `[S16]` `[S18]` `[S26]`。

---

### R10-03：长镜头拼接与平滑转场：`FLF2V` 首尾帧 + `Wan 2.1 VACE` 运镜与替换

- **目标**：用首尾帧把前后镜头连成一个连续运动段，并用 VACE 做局部道具替换或动作段重绘，同时不触发帧数/分辨率约束报错。

- **适用环境与版本基线**：全形态通用；`Wan2.2 14B FLF2V` 与 `Wan2.1 VACE First-Last Frame` 模板见 `[S19]` `[S20]`；VACE 官方文档当前标注"需要更新"，部分小节为 `[待更新]` `[S20]`。

- **节点与能力来源分类**：`[Comfy Core]`；VACE 控制视频预处理可选 `[社区自定义节点: comfyui_controlnet_aux]` `[S20]` `[S42]`。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | Wan 2.2 14B FLF2V | 与 I2V 同套（`wan2.2_i2v_high/low_noise_14B_fp16.safetensors`、`wan_2.1_vae.safetensors`、`umt5_xxl_fp8_e4m3fn_scaled.safetensors`） | `models/diffusion_models/`、`models/vae/`、`models/text_encoders/` | Wan 2.2 系列 Apache-2.0 `[S19]` |
  | VACE 权重 | `wan2.1_vace_14B_fp16.safetensors` 等，见 `R09-02` | `models/diffusion_models/` 等 | VACE Apache-2.0 `[S20]` |

- **操作步骤与关键连线**：

  1. **取相邻两镜的关键帧**：从 `01_keyframes/` 取 `SHxxx_end.png` 与 `SHxxx+1_start.png`，尺寸与宽高比保持一致 `[S19]` `[S20]`。
  2. **Wan 2.2 FLF2V 过渡**：模板库加载 `Wan2.2 14B FLF2V`，两个 `Load Image` 分别上传首帧与末帧，在 `WanFirstLastFrameToVideo` 调尺寸；官方说明默认尺寸设得较小以防低显存消耗过多资源，显存充足可尝试 720P 左右 `[S19]`。按首尾帧写过渡提示词后运行 `[S19]`。
  3. **VACE 首尾帧（另一条路线）**：官方给出硬约束——`length - 1` 必须能被 4 整除、`batch_size = length - 2`、宽高需能被 16 整除 `[S20]`。校验通过后再运行；该小节官方仍标 `[待更新]` `[S20]`。
  4. **运镜与局部替换**：VACE 的 `Wan2.1 VACE Control Video` 模板支持"参考图 + 已预处理的控制视频"，可用 `comfyui_controlnet_aux` 自行预处理原始视频 `[S20]` `[S42]`；`Wan2.1 VACE Inpainting` 模板用于局部物体替换（输入视频 + 带遮罩首帧 + 参考图），但官方该节标 `[待更新]`，以模板备注为准 `[S20]` `[待实机核验]`。
  5. **模式切换**：VACE 各模式共用一套模板，靠 `Bypass` 不同输入节点启用/禁用；取消 Bypass 的三种方法见 `R09-02` `[S20]` `[S08]`。
  6. **拼接归档**：每段输出写入 `02_clips/`，manifest 记录首末帧哈希、`length`、`batch_size`、`fps`、模板版本与许可；成片粗剪在 `R10-04` 之后完成。

- **工作流与 API 文件占位清单**：`workflows/R10-03-flf2v.json`（来源：官方 `Wan2.2 14B FLF2V` 模板 `[S19]`）；`workflows/R10-03-vace.json`（来源：官方 VACE 模板 `[S20]`）；对应 `.api.json`（状态：`待实机导出`）。

- **关键参数与调参边界**：三条整除/等式约束是**硬条件** `[S20]`；`WanFirstLastFrameToVideo` 的尺寸官方只给"默认较小、显存充足可试 720P"的定性建议 `[S19]`，本书不编造具体像素值 `[待实机核验]`。

- **成功验收标准**：过渡片段首帧/末帧与输入关键帧可对齐；三条数学校验通过；输出片段在 `02_clips/` 可反查参数与许可 `[待实机核验]`。

- **常见失败与定位**：
  - 首尾帧不生效：`length-1` 不能被 4 整除或 `batch_size ≠ length-2` `[S20]`。
  - 宽高报错：不能被 16 整除 `[S20]`。
  - 过渡突兀：两帧宽高比不一致，官方建议 FLF2V 保持相同宽高比（见 `R09-04` 同类技巧）`[S21]`。
  - 局部替换跑不通：VACE 该节标 `[待更新]`，按模板备注执行 `[S20]`。
  - 显存不足：降尺寸/帧数，按 `C15` 处理 `[S29]`。

- **成本与安全提醒**：本地 `[Comfy Core]` 免费、Apache-2.0 可商用但须保留许可文本 `[S19]` `[S20]`；VACE 在 4090 上 720x1280 / 81 帧约 40 分钟（`S20` 官方参考值），Cloud 运行消耗积分且有单次最长运行时间限制 `[S06]`。

- **参考资料**：`[S06]` `[S08]` `[S19]` `[S20]` `[S21]` `[S29]` `[S42]`。

---

### R10-04：短剧后期合成与配乐：`SAM 3.1` 文本分割抠像 + `ACE-Step 1.5` 本地 BGM + `VHS` 成片封装

- **目标**：用文本提示从视频帧中分割前景人物以合成场景，生成可商用的本地配乐，并封装成带音轨的 MP4。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装`（较新 Core）/ `Cloud`；SAM 3.1 与 ACE-Step 1.5 均为 Core 原生支持，官方均提示"确保 ComfyUI 已更新到最新版" `[S22]` `[S23]` `[S05]`；VHS 为社区插件 `[S41]`。

- **节点与能力来源分类**：`[Comfy Core]`（SAM 3.1 分割、ACE-Step 1.5 音乐生成）+ `[社区自定义节点: Kosinkadink/ComfyUI-VideoHelperSuite]`（`Video Combine`，GPL-3.0）`[S41]`。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | SAM 3.1 分割权重 | `sam3.1_multiplex_fp16.safetensors` | `models/checkpoints/` | `Comfy-Org/sam3.1`；**SAM License（非通用宽松协议）** `[S22]` |
  | ACE-Step 1.5 一体化 checkpoint（推荐） | `ace_step_1.5_turbo_aio.safetensors` | `models/checkpoints/` | `Comfy-Org/ace_step_1.5_ComfyUI_files`，许可按模型卡复核 `[S23]` `[S35]` |
  | ACE-Step 1.5 分离组件（可选） | `acestep_v1.5_turbo.safetensors`、`qwen_0.6b_ace15.safetensors`、`qwen_1.7b_ace15.safetensors`、`ace_1.5_vae.safetensors` | `models/diffusion_models/`、`models/text_encoders/`、`models/vae/` | 同上 `[S23]` |
  | VHS 插件 | 无权重 | 插件目录 | GPL-3.0，需自审 `[S41]` |

- **操作步骤与关键连线**：

  1. **SAM 3.1 抠像**：模板库 `Utility` 类目加载 `SAM3: Video Segmentation` 或 `SAM3: Image Segmentation`；图像分割用 `Load Image`，视频分割用 `Load Video`；输出为每帧遮罩与边界框（RGBA 预览）`[S22]`。
  2. **文本提示规范**（官方硬约束）`[S22]`：模型文本提示 **token 上限 32**，保持简短聚焦；多主体用逗号分隔，并用 `:N` 指定每类最大检测数，例 `eye:2, window panels:4`。官方工作流用 `子图（Subgraph）` 实现模块化处理，可按 `R04-03` 自定义 `[S22]`。
  3. **合成场景**：把遮罩输出到修复/背景移除等下游工作流，把前景层与新背景合成；具体合成节点名以本机 `/object_info` 为准 `[待实机核验]`。
  4. **ACE-Step 1.5 配乐**：模板库搜 `ACE-Step 1.5 Music Generation AIO`（一体化）或 `ACE-Step 1.5 Music Generation Workflow`（分离模型）`[S23]`。官方特性：文字描述 + 可选歌词生成 10 秒到 10 分钟完整曲目、50+ 语言、思维链规划 + LM/DiT 混合架构 `[S23]`。**Cover（翻唱）与 Repaint（片段重绘）在模型里可用但 ComfyUI 尚未支持**，不要写进管线 `[S23]`。
  5. **速度引用（带硬件条件）**：官方称"A100 上整首歌不到 2 秒、RTX 3090 上不到 10 秒"、显存占用不到 4 GB 的配置只运行 DiT 而关闭语言模型规划器 `[S23]`。这是**官方页面宣称值**，本书不视为实测 `[待实机核验]`。
  6. **VHS 封装**：按 `R09-05` 把帧序列、合成层与 ACE-Step 音轨接入 `Video Combine`，设定 `fps` 与输出格式（MP4/WebM/GIF），导出到 `05_export/`；`fps`、帧数、音轨来源写入 manifest `[S41]`。
  7. **许可复核**：SAM License、ACE-Step 上游协议、配乐商用范围与 VHS 的 GPL-3.0 分别记录 `[S22]` `[S23]` `[S41]` `[R02-04]`。

- **工作流与 API 文件占位清单**：`workflows/R10-04-sam.json`、`R10-04-audio.json`、`R10-04-composite.json`（来源：官方模板与 VHS `example_workflows`，状态：`待实机导出`）；对应 `.api.json`；`drama/<project>/04_audio/manifest.json`。

- **关键参数与调参边界**：SAM 3.1 提示 **≤32 token**、`逗号分隔 + :N` 是官方硬约束 `[S22]`；ACE-Step 时长 10 秒–10 分钟 `[S23]`；`fps` 与帧数决定成片时长 `[R09-05]`。本书不编造配乐提示词模板的最佳实践数值 `[待实机核验]`。

- **成功验收标准**：遮罩在视频序列中跨帧追踪到目标物体；ACE-Step 输出音频文件可播放且时长在设定范围；成片 MP4 含音轨且时长与"帧数 / fps"一致；四项许可均有归档记录 `[待实机核验]`。

- **常见失败与定位**：
  - 文本提示无效/分割失败：超过 32 token 或描述太泛，按第 2 步改短 `[S22]`。
  - 多主体只检出部分：未用 `:N` 指定每类数量 `[S22]`。
  - 模板节点 Missing：Core 未更新到最新版 `[S22]` `[S23]` `[S05]`。
  - Cover / Repaint 节点找不到：ComfyUI 尚未支持，官方明确列出为"即将推出" `[S23]`。
  - 成片无声：音轨未接 `Video Combine` 或 `fps`/帧数不匹配 `[S41]` `[R09-05]`。

- **成本与安全提醒**：本地 `[Comfy Core]` 免费；**SAM License 不是通用宽松协议**，商用前须复核 `[S22]`；配乐的商用范围按当日模型卡核对 `[S23]` `[S35]`；VHS 为 GPL-3.0 社区代码 `[S41]`。成片含元数据，对外交付前按 `R04-02` 脱敏 `[S26]`。

- **参考资料**：`[S05]` `[S06]` `[S22]` `[S23]` `[S26]` `[S35]` `[S41]`。

---

### R10-05：短剧制作商业闭源 API 对照（`Seedance 2.5` / `Kling 4.0` vs 本地开源管线）

- **目标**：客观列出闭源视频 API 在长镜、多模态参考、隐私与积分成本上的边界，给出"何时切、何时不切"的判据，而不做未经验证的质量承诺。

- **适用环境与版本基线**：`Cloud` / `Comfy Router` / Partner Nodes；需 Comfy 账户、API 密钥与积分余额 `[S24]` `[Router 官方页]`。Router 地址为 `https://api.comfy.org`，路由形如 `/v2/models/{provider}/{model}` `[Router 官方页]`。

- **节点与能力来源分类**：`[付费 Partner API 对照]`（闭源托管模型）；对照另一端为 `[Comfy Core]` 本地开源管线 `C09`。

- **前置模型与许可来源**：闭源 API **无本地权重**，调用的是服务商模型；输入素材需上传至 `content` 中的 URL 或 `data:` base64，存在出网 `[Router 官方页]`；商业使用条款由服务商与 Comfy 计费规则约束，按 `R02-04` 记录 `[S24]` `[S35]`。

- **操作步骤与关键连线**：

  1. **确认计费前置**：Router 按请求扣积分，无余额的工作区返回 `402 insufficient_credits`；**积分检查在请求体验证之前**，所以无效请求也会先返回 402——调试请求体前先充值 `[Router 官方页]`。
  2. **鉴权**：`export COMFY_API_KEY="comfyui-..."`，HTTP 用 `X-API-Key` 头；SDK 从环境变量读取 `[Router 官方页]`。密钥只放服务端，勿写入浏览器 JS 或版本库 `[Router 官方页]`。
  3. **理解 `content` 角色机制**（Router 官方页给出的 Seedance 2.5 示例）`[Router 官方页]`：

     | 操作 | `content` 条目 |
     |---|---|
     | 文生视频 | 一个 `text` 条目 |
     | 图生视频 | `text` + 一个 `role: first_frame` 的 `image_url` |
     | 首尾帧 | 上述 + 一个 `role: last_frame` 的 `image_url` |
     | 参考生视频 | `text` + 若干 `role: reference_image`；Seedance 2.0/2.5 还支持 `reference_video`、`reference_audio` |

     计费依据 `content` 中的**媒体种类**而非角色：含视频按视频转视频、含图像按图生视频、纯文本按文生视频计费 `[Router 官方页]`。
  4. **编辑/延长参考视频**：`omni_reference_task_type` 取 `reference`（以其为引导生成新视频）/ `edit`（修改 `reference_video` 片段）/ `extend`（延续片段）；`edit` 保留源片段长度与宽高比、忽略 `duration` 与 `ratio`，官方示例传 `"duration": -1` 并省略 `ratio`；Seedance 2.5 首尾帧请求应省略 `ratio` 或传 `adaptive`，传具体比例会被 `400` 拒绝 `[Router 官方页]`。请求 schema 可能因模型而异，先查该模型的 `x-comfy-router-input-modalities` 字段 `[Router 官方页]`。
  5. **异步任务与幂等**：提交返回 `201` 与 `request_id`，按 `Retry-After` 轮询状态至 `COMPLETED` 后取结果；cURL 示例用 `Idempotency-Key: $(uuidgen)`，SDK 每次提交自动创建并在重试时复用 `[Router 官方页]`。**注意与 Cloud v2 工作流客户端的幂等契约不同**（见 `R12-03`）`[S28]`。
  6. **填写对照表**（数值留空待实机）：

     | 维度 | 本地开源管线（`C09`） | 闭源 API / Partner Nodes |
     |---|---|---|
     | 长镜头上限 | 受 `length`、显存与单次运行限制约束 `[S20]` `[S06]` | 由服务商 `duration` / 模型规格决定 `[待实机核验]` |
     | 多图/视频/音频参考 | 需自行搭模板 | `content` 原生支持多角色 `[Router 官方页]` |
     | 定制性与可复现 | 高（模型/节点/权重可锁定） | 受服务商版本影响 `[待实机核验]` |
     | 素材是否出网 | 否 | **是** `[S24]` |
     | 计费 | 本地免费 | 积分按次/按 GPU 时间 `[S24]` `[S06]` |
     | 内容审核 | 本地自理 | 服务商审核，`content_refused` 类失败 `[S28]` |
     | 实测耗时 / 单次成本 | `[待实机核验]` | `[待实机核验]` |
     | 适用结论 | `[待实机核验]` | `[待实机核验]` |

  7. **切换判据**：需要多模态参考、长镜、无本地 GPU 或快速提案 → 评估 API；素材含隐私/未公开剧情、要求完全离线与可复现、需长期批量控本 → 留本地。切换前用 `--disable-partner-nodes` 或 `--offline` 隔离本地管线，避免误扣费 `[S29]`。
  8. **不做的断言**：本书**不提供一致性成功率、画质评分或质量倍率**；`Kling 4.0` 等具体模型的可用参数、时长上限与价格以当日官方文档为准 `[待实机核验]` `[WRITING_GUIDE.md]`。

- **工作流与 API 文件占位清单**：`compliance/drama-api-comparison.csv`（状态：`模板待实机导出`）；`workflows/R10-05-local.json`（来源：`C09` 管线）；Router 请求体模板 `deploy/router-request.example.json`（状态：`待实机导出`）。

- **关键参数与调参边界**：`duration`、`ratio`、`resolution`、`omni_reference_task_type` 与 `content[].role` 必须按目标模型 schema 填写 `[Router 官方页]`；`X-Comfy-Router-Dropped-Params` 响应头会披露备用链路丢弃的参数 `[Router 官方页]`。

- **成功验收标准**：成本表每项由实机填写而非估算；提交前能预判计费媒体种类；本地管线在 `--disable-partner-nodes` 下无任何积分变动；对照表不含未经验证的成功率数值 `[待实机核验]`。

- **常见失败与定位**：
  - `402 insufficient_credits` 且请求体还没验证：工作区余额不足，先充值 `[Router 官方页]`。
  - 首尾帧请求 `400`：传了具体 `ratio`，改用 `adaptive` 或省略 `[Router 官方页]`。
  - `edit` 结果与源片段时长不符：传了 `duration`/`ratio`，`edit` 会忽略且官方建议 `duration = -1` `[Router 官方页]`。
  - 角色没生效：查模型 `x-comfy-router-input-modalities`，确认支持 `reference_video` / `reference_audio` `[Router 官方页]`。
  - 误扣费：本地脚本里混入 Partner 节点，用 `--disable-partner-nodes` 隔离 `[S29]`。

- **成本与安全提醒**：**这是本章唯一直接产生费用的路线**。素材会上传至第三方，含未公开剧情、人脸或客户素材时应留本地 `[S24]`；API 密钥只能放服务端环境变量；所用闭源模型的输出受服务商版本与内容审核影响，不宜作为长期可复现基线 `[待实机核验]`。

- **参考资料**：`[S06]` `[S19]` `[S20]` `[S24]` `[S28]` `[S29]` `[S35]` `[Router 官方页]`（`RESEARCH_NOTES.md` 第三节已核验深链 `development/comfy-router/quickstart`）、`[WRITING_GUIDE.md]`。
