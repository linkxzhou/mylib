# C02 模型文件体系、目录共享与许可边界

> **优先级**：`P0` ｜ **前置知识**：`C01` ｜ **对应大纲**：[OUTLINE.md](../OUTLINE.md) `C02`
> **资料核验基准**：2026-11-25（Asia/Shanghai）。目录键名、配置文件路径与模板机制均对照官方页面与仓库文件当前正文 `[S04]` `[S09]` `[S10]` `[S17]` `[S35]` `[S36]` 复核。

## 本章目标

按规范搭好模型目录；多实例共用大体积权重时用零拷贝共享；分清单文件 checkpoint 与分离组件模型、`.safetensors` 与 GGUF 的原生边界；投产前做完模型/代码许可与 gated 访问权限的留痕核查。

> **重要前提**：安装包本身**不附带任何模型权重**；权重需自行下载放入 `ComfyUI/models/` 对应子目录，再在加载器节点中选取 `[S09]`。本章不提供任何模型下载链接的可用性保证，具体文件名与协议以当日上游模型卡为准 `[待实机核验]`。

![官方模板缺失模型界面](../images/sourced/s-comfy-missing-models.png)

*图 2-1　官方模板在缺少模型时列出的 `Missing Models` 清单与 `Download all` 批量补全入口（截图来源：[工作流模板官方文档](https://docs.comfy.org/zh/interface/features/template) `[S10]`，图片由官方文档 CDN 提供；版权归原作者所有，仅作说明性引用）。该界面演示模板驱动的模型检索，不代表本书已验证下载流程 `[待实机核验]`。*

## 本章 Recipe 导航

| ID | 解决的问题 | 能力来源 | 主要资料 |
|---|---|---|---|
| `R02-01` | 多个 Comfy 实例/多个 GUI 共用一套模型 | `[Comfy Core]` | `S09` `S04` `S29` |
| `R02-02` | Flux / Wan / Qwen 类模型放哪个目录才找得到 | `[Comfy Core]` | `S10` `S17` `S36` |
| `R02-03` | 格式安全、模板自动补全模型、GGUF 边界 | `[Comfy Core]` + `[社区自定义节点: city96/ComfyUI-GGUF，可选]` | `S09` `S10` `S36` `S44` |
| `R02-04` | 上线前许可与访问权限核查 | `[规范与法务前置]` | `S17` `S19` `S20` `S21` `S22` `S24` `S35` `S36` |

---

### R02-01：搭建多版本共享模型库（`extra_model_paths.yaml` vs `extra_models_config.yaml`）

- **目标**：让 Desktop、Portable、手动安装等多个实例，甚至其它 GUI（如 A1111 WebUI）共用同一份大体积权重，避免每个实例重复占用数 GB 到数十 GB 磁盘。

- **适用环境与版本基线**：`Portable` / `手动安装` 使用 `extra_model_paths.yaml`；`Desktop` 使用 `extra_models_config.yaml` 或桌面端 Storage 面板；`Cloud` 使用平台预装模型，不适用本地共享配置 `[S09]` `[S04]` `[S06]`。

- **节点与能力来源分类**：`[Comfy Core]`（配置机制，无需任何自定义节点）。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 共享库中的既有权重 | 任意 `.safetensors` / `.ckpt` 等 | 外部 `YOUR_PATH/models/<类型>/` | 共享只改变**搜索路径**，不改变模型许可证；合规核查见 `R02-04` |

- **操作步骤与关键连线**：

  1. **规划共享库目录树**（键名取自官方 `extra_model_paths.yaml.example`；该示例末尾明确"规范键名与扩展名以 `folder_paths.py` 为准"）`[S36]`：
     ```text
     YOUR_PATH/
     └── models/
         ├── checkpoints/          # 单文件一体化 checkpoint
         ├── diffusion_models/     # 分离的扩散主模型（亦兼容 unet/）
         ├── text_encoders/        # 分离的文本编码器（亦兼容 clip/）
         ├── clip_vision/
         ├── vae/
         ├── loras/
         ├── controlnet/          # 亦兼容 t2i_adapter/
         ├── upscale_models/
         ├── audio_encoders/
         ├── embeddings/
         ├── style_models/
         ├── model_patches/
         ├── frame_interpolation/
         └── detection/
     ```
     其余合法键还包括 `configs`、`vae_approx`、`latent_upscale_models`、`gligen`、`diffusers`、`datasets`、`hypernetworks`、`photomaker`、`classifiers`、`background_removal`、`geometry_estimation`、`optical_flow`、`custom_nodes` `[S36]`。
  2. **Portable / 手动安装**：在仓库根目录找到 `extra_model_paths.yaml.example`，复制重命名为 `extra_model_paths.yaml` 并保持在根目录 `[S09]` `[S04]`：
     ```yaml
     comfyui_shared:
         base_path: YOUR_PATH/models/
         checkpoints: checkpoints
         diffusion_models: diffusion_models
         text_encoders: text_encoders
         clip_vision: clip_vision
         vae: vae
         loras: loras
         controlnet: controlnet
         upscale_models: upscale_models
         audio_encoders: audio_encoders
     ```
     官方也允许把 `base_path` 指向上级目录并把值写成 `models/loras/` 形式；同一类型多路径可用 YAML `|` 多行写法；`#is_default: true` 可把该组目录排在列表最前并作为下载默认目录 `[S09]` `[S36]`。
  3. **Desktop**：点击桌面应用顶部**胶囊菜单 → 存储（Storage）**标签页添加模型目录；或直接编辑 `[S09]`：
     - Windows：`C:\Users\YourUsername\AppData\Roaming\ComfyUI\extra_models_config.yaml`
     - macOS：`~/Library/Application Support/ComfyUI/extra_models_config.yaml`
     
     **必须在原有配置后新增，不要覆盖安装程序自动生成的路径配置，修改前先备份**；文件不存在时可自行创建。胶囊菜单仅桌面应用存在，浏览器访问的 Web 版没有此项 `[S09]`。
  4. **多实例批量挂载**：启动参数 `--extra-model-paths-config PATH` 可**多次指定**以加载多个 `extra_model_paths.yaml`，适合用脚本按项目切换模型库 `[S29]`。
  5. **生效与刷新**：保存后**重启 ComfyUI** 才生效；在界面中按快捷键 `r` 可刷新节点定义重新扫描模型 `[S09]`。也可用 `--models-directory` / `--base-directory` 直接改根目录 `[S29]`。
  6. **顺带共享自定义节点路径**（可选，示例来自官方页）`[S09]`：
     ```yaml
     my_custom_nodes:
       custom_nodes: /Users/your_username/Documents/extra_custom_nodes
     ```
     注意这**只增加搜索路径**，依赖仍需在对应 Python 环境中自行安装 `[S09]`。

- **工作流与 API 文件占位清单**：`config/extra_model_paths.yaml.example`（状态：`模板待实机导出`）；不使用工作流 JSON。

- **关键参数与调参边界**：`base_path` 可以是绝对或相对路径；`is_default` 影响列表顺序与默认下载目录；`--extra-model-paths-config` 可叠加；`--models-directory` 优先级高于 `--base-directory` 中的 `models` 文件夹 `[S29]` `[S36]`。

- **成功验收标准**：各实例的加载器节点下拉列表中出现共享库文件；同一文件只占一份磁盘；修改配置并重启后新目录生效 `[待实机核验]`。

- **常见失败与定位**：
  - 下拉列表看不到模型：路径或子目录名与键名不匹配；未重启；或模型被放在了二级子目录（见 `R02-02`）`[S09]` `[S10]`。
  - Desktop 改配置后模型全丢：覆盖了安装生成的原有配置，恢复备份后追加即可 `[S09]`。
  - 浏览器版里找不到 Storage 面板：这是桌面应用专属入口，应改用配置文件或启动参数 `[S09]`。
  - 自定义节点找得到但导入失败：共享路径不会安装依赖，需在对应环境补装 `[S09]`。

- **成本与安全提醒**：本地文件操作不产生费用；共享目录若位于 NAS/网络盘，需注意读取性能与权限，且**不要让不受信任的第三方往共享目录写入权重文件**。模型格式与许可另见 `R02-03` / `R02-04`。

- **参考资料**：`[S04]` `[S09]` `[S29]` `[S36]`。

---

### R02-02：新版独立权重拆分存放规范（Diffusion / Text Encoder / VAE）

- **目标**：纠正"把 Flux / Wan / Qwen 主模型塞进 `checkpoints/` 导致加载器里找不到"这一高频错误，建立单文件 checkpoint 与分离组件模型两套互不混淆的存放规范。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装` 均适用；`Cloud` 使用预装模型，无需手动放文件 `[S06]`。依赖较新 Core 与模板包版本（模板缺失检测行为随前端迭代，以本机为准 `[待实机核验]`）`[S10]` `[S05]`。

- **节点与能力来源分类**：`[Comfy Core]`（各加载器均为内核原生节点）。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | SD 1.5 一体化 checkpoint | `v1-5-pruned-emaonly-fp16.safetensors` | `models/checkpoints/` | 官方首次生图教程示例，Hugging Face `Comfy-Org/stable-diffusion-v1-5-archive` `[S07]` |
  | FLUX.2 Dev 扩散主模型 | `flux2_dev_fp8mixed.safetensors` | `models/diffusion_models/` | `Comfy-Org/flux2-dev` 的 `split_files/`；**量化权重**；上游 BFL 协议需自行核对，商用前复核 `[S17]` |
  | FLUX.2 Dev 文本编码器 | `mistral_3_small_flux2_bf16.safetensors` | `models/text_encoders/` | 同上 `[S17]` |
  | FLUX.2 Dev VAE | `flux2-vae.safetensors` | `models/vae/` | 同上 `[S17]` |
  | Qwen Image 模板四件套 | `qwen_image_fp8_e4m3fn.safetensors` / `qwen_image_vae.safetensors` / `qwen_2.5_vl_7b_fp8_scaled.safetensors` / `Qwen-Image-Lightning-8steps-V1.0.safetensors` | 依次为 `models/diffusion_models/`、`models/vae/`、`models/text_encoders/`、`models/loras/` | 官方模板页给出的目录示例 `[S10]` |

- **操作步骤与关键连线**：

  1. **先判断模型形态**：
     - **单文件 checkpoint**（SD 1.5 / SDXL 等）：一个文件内含扩散模型 + CLIP + VAE → 放 `models/checkpoints/`，用 `Checkpoint加载器（Load Checkpoint）` 一次输出 `MODEL` / `CLIP` / `VAE` 三路 `[S07]`。
     - **分离组件模型**（Flux / Wan / Qwen / LTX 等）：主模型、文本编码器、VAE 各自独立文件 → 分别放 `diffusion_models/` / `text_encoders/` / `vae/`，用各自的加载器节点分别加载后汇合 `[S10]` `[S17]`。
  2. **按官方模板给出的目录树放文件**（FLUX.2 Dev 示例，路径必须精确）`[S17]`：
     ```text
     ComfyUI/
     └── models/
         ├── text_encoders/   → mistral_3_small_flux2_bf16.safetensors
         ├── diffusion_models/ → flux2_dev_fp8mixed.safetensors
         └── vae/             → flux2-vae.safetensors
     ```
  3. **理解模板如何知道该下哪些文件**：官方模板在节点的 `properties` 内嵌 `models` 数组，每项含 `name`（文件名）、`url`（**可直链下载**，非仓库地址）、`directory`（应放入的 `models/` 子目录）`[S10]`。示例片段（结构示意，非可导入工作流）：
     ```json
     "models": [
       { "name": "clip_l.safetensors", "url": "https://huggingface.co/...", "directory": "text_encoders" },
       { "name": "t5xxl_fp16.safetensors", "url": "https://huggingface.co/...", "directory": "text_encoders" }
     ]
     ```
  4. **一级目录规则**：当前模板的缺失检测**只看对应一级目录下有没有同名文件**（例如必须直接在 `models/diffusion_models/`），放在 `models/diffusion_models/wan_video/` 这类子目录会被判为缺失；此时可关掉提示并在加载节点里手动选中该文件 `[S10]`。
  5. **刷新**：放入文件后按 `r` 或重启；Desktop 的模板 Download 会写入对应的 `ComfyUI/models/…` 目录，自托管浏览器版则会走浏览器下载，需手动移动到指定文件夹 `[S09]` `[S10]`。
  6. **同步模板包**：找不到新模板时，先确认 `comfyui-workflow-templates` 是否随 `requirements.txt` 同步更新 `[S05]` `[S10]`。

- **工作流与 API 文件占位清单**：
  - 官方模板：从侧边栏 **Templates** 或菜单 **工作流 → 浏览工作流模板** 加载 `FLUX.2 Dev` / `Qwen Image` 对应模板 `[S10]` `[S17]`。
  - UI 工作流：`workflows/R02-02.json`（状态：`待实机导出`，来源为上述官方模板）。
  - API 格式：`workflows/R02-02.api.json`（通过 `文件 → 导出工作流 (API)` 生成，见 `R04-01`）。

- **关键参数与调参边界**：本章关注**目录与加载器匹配**，不涉及 `denoise` / `cfg` 等采样参数。加载器节点的 `ckpt_name` / `unet_name` / `clip_name` / `vae_name` 等控件名以本机 `/object_info` 为准 `[待实机核验]`。

- **成功验收标准**：模板加载后无 `Setup required → Missing Models` 提示；各加载器下拉能选到对应文件；运行不出现模型架构或 VAE 错配报错 `[待实机核验]`。

- **常见失败与定位**：
  - 加载器下拉为空：文件放错目录（尤其误放 `checkpoints/`）、层级过深、未重启或未按 `r` 刷新 `[S09]` `[S10]`。
  - 模板标红并显示 `N errors found → View details`：右侧面板 **错误 → Setup required → Missing Models** 列出缺失文件，可用 `Download` / `Download all` / `Refresh`，或用定位按钮跳到需要该模型的节点 `[S10]`。
  - 没有下载按钮：链路不是 Hugging Face / Civitai、文件格式不被视为安全格式、或模板未标注应放目录 `[S10]`。
  - 张量通道数报错（如 `4 vs 16`）：往往是 VAE / CLIP 与模型架构错配，排障见 `R16-01`。

- **成本与安全提醒**：下载大模型会占用大量磁盘与带宽，本地免费；**`FLUX.2 Dev` 等模型的具体商用条款必须当日复核上游模型卡**，`FLUX.1 [dev]` 属于限非商用协议 `[README.md]` `[S17]`；部分 HF 仓库为 gated，需登录同意协议 `[S21]`。完整自查见 `R02-04`。

- **参考资料**：`[S05]` `[S07]` `[S09]` `[S10]` `[S17]` `[S35]` `[S36]`。

---

### R02-03：模型格式安全与 GGUF 非原生边界处理

- **目标**：说清为什么模板与官方链路偏好 `.safetensors`、内置工作流的"缺失模型自动补全"如何工作，以及在什么情况下才会（不得已）引入社区 `ComfyUI-GGUF`。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装`；模板自动补全行为依赖较新前端与 `comfyui-workflow-templates` `[S10]`。GGUF 支持**不属于任何安装形态的原生能力**。

- **节点与能力来源分类**：`[Comfy Core]`（安全格式、模板模型信息、原生量化）；`[社区自定义节点: city96/ComfyUI-GGUF]`（Apache-2.0，仅在低显存迫不得已时可选）`[S44]`。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 推荐格式 | `*.safetensors`（亦支持 `.sft`） | 按 `R02-02` 对应子目录 | 官方模板认定 `.safetensors` / `.sft` 为安全格式，允许嵌入下载链接 `[S10]` |
  | 可选 GGUF | `*.gguf` | 由社区节点自行约定 | 原生不支持 `[S09]`；社区节点需自审 `[S44]`；模板会提示"不安全"且不显示链接 `[S10]` |
  | 原生量化权重 | 标准 `.safetensors`（内含 `comfy_quant` 配置张量） | 按模型类型对应子目录 | Comfy 量化 checkpoint 本身就是 safetensors 文件 `[S36 QUANTIZATION.md]` |

- **操作步骤与关键连线**：

  1. **格式安全基线**：相较 `.ckpt` / `.pth` / `.pt` 这类基于 pickle 反序列化的格式，`.safetensors` 只承载张量数据，不执行反序列化代码，因此被官方模板与自动下载链路视为**安全格式**；官方模板页明确"类似 `.gguf` 的不安全格式在嵌入后会提示不安全并不显示链接" `[S09]` `[S10]` `[S36]`。下载来源不明的 pickle 类权重存在任意代码执行风险。
  2. **走通模板自动补全**（不要手工拼 JSON）`[S10]`：
     - 加载模板 → ComfyUI 检查模型是否齐全 → 缺失时**画布标红相关加载节点**，显示 `N errors found` 与 `View details`；
     - 右侧面板 **错误 → Setup required → Missing Models** 列出文件，提供 `Download` / `Download all` / `Refresh` 与定位按钮；
     - Desktop 点 Download 写入对应 `ComfyUI/models/…`；自托管浏览器版走浏览器下载，需手动移动到指定目录；
     - 补完后 `Refresh` / 按 `r` 重新检查。
  3. **理解自动补全的边界**：只检测**一级目录下同名文件**；`url` 必须是 HF / Civitai 可直链；格式必须是 `.safetensors` / `.sft` 等安全格式；模板未提供链接或目录信息时不显示 Download 按钮（此时点击链接图标可"复制链接"或"复制模型名称"）`[S10]`。
  4. **GGUF 的正确定位**：官方模型文档明确"ComfyUI 原生不支持 GGUF，需要社区自定义节点（例如 ComfyUI-GGUF）才能获得支持" `[S09]` `[S44]`。仅当**显存确实不足、且只有 GGUF 量化权重可用**时才考虑安装该社区节点，并自行审计其依赖与二进制行为 `[S44]`。
  5. **优先走原生量化**：官方主仓 README 的排障建议是"移除所有 GGUF 相关节点与模型，改用 ComfyUI 原生格式如 `convrot int8` 或 `w6a8`，会快 2 倍以上" `[S36]`；`QUANTIZATION.md` 列出原生权重格式 `float8_e4m3fn`、`float8_e5m2`、`nvfp4`、`mxfp8`、`int8_tensorwise`（可 `convrot` 旋转）、`convrot_w4a4`、`asym_w4a8_int8`、`w6a8_int8`，其载体仍是标准 safetensors `[S36]`。速度倍率来自官方 README 的定性/定量表述，**具体硬件下的实测值** `[待实机核验]`。
  6. **云端限制**：Comfy Cloud 只运行 Comfy 维护的固定节点集合，无法自行安装 `ComfyUI-GGUF`；依赖该节点的工作流会落入"不支持的节点包" `[S06]`。

- **工作流与 API 文件占位清单**：本 Recipe 不产出工作流；如需模板示例，使用 `R02-02` 的官方模板导出结果。

- **关键参数与调参边界**：原生 FP8 相关启动参数有 `--fp8_e4m3fn-unet` / `--fp8_e5m2-unet` / `--fp8_e8m0fnu-unet` 及文本编码器对应项，且**各组内互斥**；但这些属于权重精度控制，不等同于"加速开关"，详见 `C15` `[S29]`。

- **成功验收标准**：模板加载后缺失模型清单为空；输出目录中不含 `.gguf` 依赖；加载日志无"缺少自定义节点"报错 `[待实机核验]`。

- **常见失败与定位**：
  - 缺失模型行没有 Download 按钮：链接不是 HF / Civitai、非安全格式、或模板未说明目标目录 `[S10]`。
  - 文件已下载但依旧报缺失：放在了子目录或文件名与 `properties.models.name` 不一致 `[S10]`。
  - 装了 GGUF 节点仍加载失败：核对节点版本与 Core 版本匹配、权重与加载器节点是否配套，并优先回退到 Core 干净环境（见 `R16-02`）`[S34]`。
  - 导入旧工作流报"Missing 节点"：可能是社区节点缺失，用 Manager 或手动安装，并自审依赖 `[S08]` `[S09]`。

- **成本与安全提醒**：本地运行免费；社区 GGUF 节点属于第三方代码，需审计 `requirements.txt` 与外部二进制下载行为，且**不能**在 Comfy Cloud 安装 `[S44]` `[S06]`。模板的自动 Download 会触发联网下载，gated 仓库需先登录授权 `[S21]`。

- **参考资料**：`[S06]` `[S08]` `[S09]` `[S10]` `[S21]` `[S29]` `[S34]` `[S36]` `[S44]`。

---

### R02-04：生产前模型许可与访问权限合规核查

- **目标**：把"开源 ≠ 可商用"落成一张可签字、可归档的自查表，覆盖模型许可证、代码许可证、Hugging Face gated 访问与闭源 Partner API 调用边界。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装` / `Cloud` 全部适用；`Cloud` 与 Partner 节点额外涉及账户、积分与数据出网 `[S06]` `[S24]`。

- **节点与能力来源分类**：`[规范与法务前置]`；涉及 `[付费 Partner API]` 时需单独标注。

- **前置模型与许可来源**（以下为 2026-11-25 已核验资料中的记录，**不构成法律意见，落地前须复核当日上游条款**）：

  | 模型 / 组件 | 许可 / 访问属性 | 提醒 |
  |---|---|---|
  | `Wan 2.2` / `Wan 2.1 VACE` | Apache-2.0 | 开源，仍需保留归属与许可证文本 `[S19]` `[S20]` |
  | `FLUX.1 [dev]` | 限非商用 | 商业交付不得直接混入 `[README.md]` |
  | `FLUX.2 Dev` | 开源模型，教程使用量化权重；上游 BFL 仓库 | 商用范围**须当日核对模型卡**，`FLUX.2 Pro` 为 BFL API 版本 `[S17]` |
  | `SAM 3.1` | SAM License | 非通用宽松协议 `[S22]` |
  | `LTX-2.5` 相关权重 | 依赖 Gemma 4 12B 等编码器；Lightricks 部分 HF 权重为 **gated** | 需 HF 登录并同意协议 `[S21]` |
  | `ComfyUI` 主体 | GPL-3.0 | 分发/集成时注意传染性条款 `[S36]` |
  | `Comfy Desktop`、`comfy-mcp` | AGPL-3.0-or-later / 商业双许可 | 桌面端与本地 MCP 属不同仓库 `[S03]` `[S39]` |
  | `workflow_templates` | MIT | 官方模板仓库 `[S37]` |
  | 社区节点（示例） | `VideoHelperSuite` GPL-3.0、`comfyui_controlnet_aux` Apache-2.0、`ComfyUI-Impact-Pack` GPL-3.0、`ComfyUI-GGUF` Apache-2.0、`ComfyUI_IPAdapter_plus` GPL-3.0 | 逐一核对 `LICENSE` 与依赖 `[S41]`–`[S45]` |

- **操作步骤与关键连线**：

  1. **先查官方目录**：`https://docs.comfy.org/catalog/index` 是面向 Agent/工程的模型与产品目录（2026-11-21 生成 **306 个模型页**），每页以纯文本标签行开头：`Product:`、`Model ID:`、`Output:`、**`License:`**；`/catalog/local/models` 汇总可本地运行的开放权重模型及其文件与目录，单模型页说明其运行位置（Router / local / Cloud / Partner Nodes）`[S35]`。
     > **中文缺页提醒**：`https://docs.comfy.org/zh/catalog/index` 实测返回 `404`，须使用英文页 `[S35]` `[RESEARCH_NOTES.md]`。
  2. **逐个模型填自查表**（模板字段建议）：
     | 字段 | 填写要求 |
     |---|---|
     | `model_id` / 文件名 | 与 `properties.models.name` 一致 |
     | `source_url` | HF / Civitai 原始可直链 |
     | `license` + `license_url` | 复制当日模型卡原文，不用二手转述 |
     | `commercial_use` | 允许 / 禁止 / 需授权（三选一） |
     | `gated` | 是否需登录同意协议，记录授权账号归属 |
     | `sha256` | 文件哈希，用于复现与审计 |
     | `target_directory` | 与 `R02-02` 目录规范一致 |
     | `reviewed_at` / `reviewer` | 复核日期与责任人 |
  3. **再查代码许可**：区分 ComfyUI Core、Desktop 客户端、模板包、以及每个社区自定义节点的许可证；GPL / AGPL 组件在二次分发与 SaaS 交付时需单独评估 `[S36]` `[S03]` `[S39]` `[S41]`–`[S45]`。
  4. **标出闭源付费边界**：Partner Nodes / Comfy Router / Comfy Cloud 属于需 Comfy 账户与预付费积分的闭源 API，不是本地免费功能；在成本表与隐私说明中单列，必要时用 `--disable-partner-nodes`（禁用付费节点但保留前端其它联网）或 `--offline`（追加 CSP、同时禁用付费节点）隔离 `[S24]` `[S29]`。
  5. **gated 访问落地**：HF gated 仓库需登录并同意协议后下载；把授权状态、账号归属与到期复核日期写进归档包，避免换机器后出现"文件在但无权再下载"的情况 `[S21]`。

- **工作流与 API 文件占位清单**：`compliance/model-license-checklist.csv`（状态：`模板待实机导出`）；本 Recipe 不产出工作流 JSON。

- **关键参数与调参边界**：`--disable-partner-nodes` 与 `--offline` 的区别是本章唯一需要关注的开关语义；`--disable-api-nodes` 已弃用，不要写入生产脚本 `[S29]`。

- **成功验收标准**：每个进入生产管线的模型都有一行含 `license_url`、`commercial_use`、`gated`、`sha256`、`reviewed_at` 的记录；所有付费 API 节点已被显式标注或被启动参数禁用 `[待实机核验]`。

- **常见失败与定位**：
  - HF 下载返回 401/403：gated 仓库未登录同意协议，或 token 权限不足 `[S21]`。
  - 模型名对得上但无法复现：`sha256` 未记录或权重被上游更新，归档包缺少版本锚点（复现规范见 `R08-04`）。
  - 误把 Partner 节点当免费功能导致账单异常：用 `--disable-partner-nodes` 隔离并复核积分流水 `[S24]`。
  - 中文文档找不到目录页：使用英文 `S35` `[RESEARCH_NOTES.md]`。

- **成本与安全提醒**：本 Recipe 本身不产生费用，但**遗漏核查可能造成合规与账单双重风险**；闭源 API 调用会把提示词与素材送出本地，含隐私/机密素材应留在本地开源管线 `[S24]` `[S06]`。本书不对任何模型授予商用保证。

- **参考资料**：`[S03]` `[S06]` `[S17]` `[S19]` `[S20]` `[S21]` `[S22]` `[S24]` `[S29]` `[S35]` `[S36]` `[S37]` `[S39]` `[S41]` `[S42]` `[S43]` `[S44]` `[S45]` `[README.md]` `[RESEARCH_NOTES.md]`。
