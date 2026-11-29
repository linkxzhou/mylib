# 附录 A：速查表

> **对应大纲**：[OUTLINE.md](../OUTLINE.md) 附录 `A1`–`A3` ｜ **资料核验基准**：2026-11-25
> 本附录是"查表用"的索引，不替代正文 Recipe；每条结论的来源编号见各章。凡涉及本机差异的字段一律标 `[待实机核验]`。

## A1 模型目录速查（`ComfyUI/models/`）

> 键名取自官方 `extra_model_paths.yaml.example`（该文件末尾明确"规范键名与扩展名以 `folder_paths.py` 为准"）`[S36]`，并补入 `[S10]` `[S17]` `[S19]` `[S21]` 用到的一级目录。

| 目录 | 存放内容 | 典型加载节点 | 代表文件 / 来源 |
|---|---|---|---|
| `checkpoints/` | 单文件一体化 checkpoint（含 MODEL + CLIP + VAE） | `Load Checkpoint` | `v1-5-pruned-emaonly-fp16.safetensors` `[S07]`、`512-inpainting-ema.safetensors` `[S12]`、`dreamshaper_8.safetensors` `[S13]`、`sam3.1_multiplex_fp16.safetensors` `[S22]`、`ace_step_1.5_turbo_aio.safetensors` `[S23]` |
| `diffusion_models/` | 分离的扩散主模型 | `Load Diffusion Model` | `flux2_dev_fp8mixed` `[S17]`、`wan2.2_ti2v_5B_fp16` `[S19]`、`qwen_image_edit_2511_int8_convrot` `[S18]`、`ltx-2.5-22b-distilled-...` `[S21]` |
| `text_encoders/` | 分离的文本编码器 | `Load CLIP` / `DualCLIPLoader` | `mistral_3_small_flux2_bf16` `[S17]`、`umt5_xxl_fp8_e4m3fn_scaled` `[S19]`、`qwen_2.5_vl_7b_fp8_scaled` `[S18]`、`gemma4-12b-...` `[S21]` |
| `clip_vision/` | 视觉编码器 | `CLIPVisionLoader` | `sigclip_vision_patch14_384.safetensors`（HunyuanVideo 1.5 I2V）`[官方页]` |
| `vae/` | 独立 VAE（含视频/音频两路） | `Load VAE` | `flux2-vae` `[S17]`、`wan_2.1_vae` `[S19]`、`ltx-2.5-video-vae-bf16` + `ltx-2.5-audio-vae-bf16` `[S21]` |
| `loras/` | LoRA / Lycoris 权重 | `Load LoRA` | `blindbox_V1Mix` `[S13]`、`qwen-image-edit-2511-multiple-angles-lora` `[S18]`、Lightning 4 步 LoRA `[S18]` |
| `controlnet/` | ControlNet 权重 | `Load ControlNet Model` | `control_v11p_sd15_openpose_fp16` / `..._scribble_fp16` `[S14]` |
| `upscale_models/` | ESRGAN 系空间超分模型 | `Load Upscale Model` | `RealESRGAN` / `BSRGAN` / `SwinIR` 对应文件 `[S15]` |
| `latent_upscale_models/` | 潜空间放大模型 | LTX-2.5 模板内节点 | `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` `[S21]` |
| `audio_encoders/` | 音频编码器 | 视模板而定 `[待实机核验]` | `[S36]` 示例文件登记该键 |
| `embeddings/` | Textual Inversion 嵌入 | 由 CLIP 链引用 | `[S36]` |
| `style_models/` / `model_patches/` / `frame_interpolation/` / `detection/` | 风格/模型补丁/插帧/检测资产 | 视模板而定 `[待实机核验]` | `[S36]` |
| `configs/` / `vae_approx/` / `gligen/` / `diffusers/` / `datasets/` / `hypernetworks/` / `photomaker/` / `classifiers/` / `background_removal/` / `geometry_estimation/` / `optical_flow/` | 其它合法键 | 视模板而定 | `[S36]` |
| `custom_nodes/`（不在 `models/` 下） | 自定义节点包 | Manager / `comfy node install` | `[S09]` `[S30]` |

**配置文件形态** `[S09]` `[S29]`：

| 运行形态 | 配置文件 | 位置 |
|---|---|---|
| Portable / 手动安装 | `extra_model_paths.yaml` | 仓库根目录（从 `.example` 复制） |
| Desktop | `extra_models_config.yaml` | `%APPDATA%\ComfyUI\` / `~/Library/Application Support/ComfyUI/`；或用胶囊菜单 Storage 面板 |
| 任意（多实例） | `--extra-model-paths-config PATH` | 启动参数，可多次指定 |

> **一级目录规则**：模板缺失检测只看对应**一级目录下同名文件**，放进子目录会被判为缺失 `[S10]`。

---

## A2 核心节点、数据类型与快捷键速查

### A2.1 强类型插槽与颜色 `[S08]` `[S36]`

| 类型 | 端口名 | 颜色 | Tensor / 结构 |
|---|---|---|---|
| 扩散模型 | `MODEL` | 薰衣草色 | Core 不透明对象 |
| CLIP 模型 | `CLIP` | 黄色 | Core 不透明对象 |
| VAE 模型 | `VAE` | 玫瑰色 | Core 不透明对象 |
| 条件化 | `CONDITIONING` | 橙色 | Core 不透明对象 |
| 潜在图像 | `LATENT` | 粉色 | `dict`，`samples` 为 `[B, C, H, W]` |
| 像素图像 | `IMAGE` | 蓝色 | `torch.Tensor`，`[B, H, W, C]` |
| 蒙版 | `MASK` | 绿色 | `[H, W]` 或 `[B, C, H, W]` |
| 音频 | `AUDIO` | — | `dict`：`waveform` `[B, C, T]` + `sample_rate` |
| 数字 | `INT` / `FLOAT` | 灰色 | 标量 |
| 网格 Mesh | — | 亮绿色 | 3D 相关节点 |

`NOISE` / `SAMPLER` / `SIGMAS` / `GUIDER` 属自定义采样组件，由 Core 拥有，`NODE_CLASS_MAPPINGS` 不可注册同名类型 `[S31]` `[S36]`。

### A2.2 最小文生图 7 节点 9 连线 `[S07]`

| 节点 | 输出 → 输入 |
|---|---|
| `Load Checkpoint` | `MODEL` → `KSampler.model`；`CLIP` → 两个 `CLIP Text Encode.clip`；`VAE` → `VAE Decode.vae` |
| `CLIP Text Encode` ×2 | `CONDITIONING` → `KSampler.positive` / `negative` |
| `Empty Latent Image` | `LATENT` → `KSampler.latent_image` |
| `KSampler` | `LATENT` → `VAE Decode.samples` |
| `VAE Decode` | `IMAGE` → `Save Image.images` |
| `Save Image` | 写盘 + 预览 |

默认值：`steps = 20`、`cfg = 8.0`、`denoise = 1.0`、`512 × 512`、`batch_size = 1` `[S07]`。

### A2.3 高级采样原语 `[S36]`

| 类型 | 节点 | 输入 → 输出 |
|---|---|---|
| `NOISE` | `RandomNoise` / `DisableNoise` | `noise_seed` / 无 → `NOISE` |
| `SAMPLER` | `KSamplerSelect` | `sampler_name` → `SAMPLER` |
| `SIGMAS` | `BasicScheduler` / `SplitSigmas` | `model, scheduler, steps, denoise` → `SIGMAS`；`sigmas, step` → `high_sigmas`/`low_sigmas` |
| `GUIDER` | `CFGGuider` / `BasicGuider` | `model, positive, negative, cfg` / `model, conditioning` → `GUIDER` |
| 执行器 | `SamplerCustomAdvanced` | `noise, guider, sampler, sigmas, latent_image` → `output`, `denoised_output` |

`BasicScheduler` 在 `denoise < 1.0` 时先算 `total_steps = int(steps / denoise)`，再截 `sigmas[-(steps + 1):]` `[S36]`。

### A2.4 节点状态、模式与快捷键 `[S08]` `[S07]` `[S09]`

| 项 | 取值 |
|---|---|
| 状态 | 正常 / 运行 / 错误（Error）/ 丢失（Missing） |
| 模式 | `Always`（默认）、`Never`（下游无输入会报错）、`Bypass`（透传未处理数据）；`On Event` / `On Trigger` 官方标注**当前无效** |
| 快捷键 | `R` 刷新节点定义/重扫模型、`N` 节点库、`Ctrl/Cmd + Enter` 运行、`.` 适应屏幕、`Ctrl/Cmd + S` 保存、`Ctrl/Cmd + O` 打开 |

### A2.5 两种 JSON 格式 `[S25]`

| 维度 | 保存格式 | API 格式 |
|---|---|---|
| 菜单 | `文件 → 保存` | `文件 → 导出工作流 (API)` |
| 节点键 | 标题/标签 | 数字节点 ID |
| 布局/分组 | 含 `x`/`y`/`width`/`groups`/`extra` | 不含 |
| 用途 | 前端重新打开 | `POST /prompt`、批处理、Router |

引用写法：`KSampler.model = ["4", 0]`（上游节点 ID 字符串 + 输出槽位索引）`[S25]`。

---

## A3 启动参数、API 路由与常用命令速查

### A3.1 启动参数分组 `[S29]`（**组内互斥**）

| 组 | 参数 | 默认 |
|---|---|---|
| 网络 | `--listen [IP]`、`--port`、`--tls-keyfile`/`--tls-certfile`、`--enable-cors-header`、`--max-upload-size` | `127.0.0.1` / `8188` |
| 目录 | `--base-directory`、`--models-directory`、`--extra-model-paths-config`、`--output-directory`、`--input-directory`、`--user-directory` | 仓库根目录 |
| 浏览器 | `--auto-launch`、`--disable-auto-launch`、`--windows-standalone-build` | 关闭 |
| VRAM 模式（互斥） | `--gpu-only`、`--highvram`、`--lowvram`、`--novram`、`--cpu` | 动态 VRAM 自动 |
| VRAM 细项 | `--reserve-vram`、`--vram-headroom`、`--async-offload [N]`、`--disable-async-offload`、`--enable-dynamic-vram`、`--disable-dynamic-vram`、`--disable-smart-memory`、`--fast-disk` | 异步卸载在 NVIDIA/AMD 默认启用 |
| 全局精度（互斥） | `--force-fp32`、`--force-fp16` | 自动 |
| UNET 精度（互斥） | `--fp32/--fp64/--bf16/--fp16-unet`、`--fp8_e4m3fn/e5m2/e8m0fnu-unet` | 自动 |
| VAE 精度（互斥） | `--fp16-vae`（可能黑图）、`--fp32-vae`、`--bf16-vae`、`--cpu-vae` | 自动 |
| 文本编码器精度（互斥） | `--fp8_e4m3fn/e5m2-text-enc`、`--fp16/fp32/bf16-text-enc` | 自动 |
| 注意力（互斥） | `--use-pytorch-cross-attention`、`--use-split-cross-attention`、`--use-quad-cross-attention`、`--use-sage-attention`、`--use-flash-attention`、`--use-ck-attention`、`--disable-xformers` | 自动 |
| 缓存（互斥） | `--cache-ram [GB] [GB]`（默认）、`--cache-classic`、`--high-ram`、`--cache-lru N`、`--cache-none` | `--cache-ram` |
| 缓存附加 | `--force-output-rerun`（排除 API 节点） | 关闭 |
| 预览 | `--preview-method`（`none`）、`--preview-size`（`512`） | `none` / `512` |
| 自定义/付费节点 | `--disable-all-custom-nodes`、`--whitelist-custom-nodes`、`--disable-partner-nodes`、`--offline`（含 CSP）、`--disable-metadata` | 关闭 |
| 日志/CI | `--verbose [LEVEL] [FILE]`、`--debug-hang`、`--quick-test-for-ci`、`--deterministic`、`--fast [OPT...]` | `INFO` |

> `--disable-api-nodes` 是 `--offline` 的**已弃用别名**，不要写入生产脚本 `[S29]`。所有参数需**重启**生效；升级后运行 `python main.py --help` 复核 `[S29]`。

### A3.2 HTTP / WebSocket 路由 `[S27]` `[S28]`

| 路由 | 用途 |
|---|---|
| `POST /prompt` | 提交 API 格式工作流（可带 `client_id`） |
| `WS /ws?clientId=<client_id>` | 接收 `executing` 等事件与二进制预览帧；`node is None` 表示完成 |
| `GET /history/{prompt_id}` | 查输出清单（`images[].filename/subfolder/type`） |
| `GET /view?filename=...&subfolder=...&type=...` | 下载输出字节 |
| `GET /object_info` | 核对 `class_type` 与输入端口名 |
| `POST /upload/image` | 上传输入图像 `[S27]` |
| `POST /interrupt` | 中断当前运行 `[S27]` |
| `GET /queue`、`POST /queue` | 查看/管理队列 `[S27]` |
| `http://127.0.0.1:8189` | `comfy-api-proxy` 提供的本地 v2 API（`COMFY_BASE_URL`）`[S28]` |
| `https://cloud.comfy.org` | Comfy Cloud v2 工作流客户端 `[S28]` |
| `https://api.comfy.org/v2/models/{provider}/{model}/requests` | Comfy Router `[Router 官方页]` |

### A3.3 前端菜单与常用命令 `[S10]` `[S11]` `[S25]` `[S30]`

| 场景 | 入口 / 命令 |
|---|---|
| 官方模板 | `工作流 → 浏览工作流模板`；模板库 `Templates` 侧栏 |
| 缺失模型 | 右侧面板 `错误 → Setup required → Missing Models` → `Download` / `Refresh`；按 `R` 重扫 |
| 导出两种 JSON | `文件 → 保存` / `文件 → 导出工作流 (API)` |
| 恢复工作流 | 把含元数据的 PNG/动画 WebP/MP4 拖回画布，或 `文件 → 打开` |
| 子图 / 蓝图 | 选中节点 → 选择工具箱子图图标；发布用书本图标或 `Add Subgraph to Library` |
| APP 模式 | 左上角图标 → `Enter app mode` → `Build app`（Inputs / Outputs / Preview / Set a default view） |
| CLI | `comfy setup` / `install` / `launch --background` / `validate` / `run --wait` / `download` / `jobs` / `node bisect start` |
| 分享链接 | 左侧栏 `Share → Create a link`（**仅 Comfy Cloud**）`[APP 模式官方页]` |

### A3.4 元数据容器 `[S26]`

| 输出格式 | 元数据位置 |
|---|---|
| PNG、动画 PNG | PNG `tEXt` 文本块 |
| 动画 WebP | EXIF 标签（`workflow:{JSON}` / `prompt:{JSON}`） |
| MP4 / WebM | 容器标签 |
| `.latent` / `.safetensors`（由含元数据的节点写入时） | Safetensors 元数据 |

关闭方式：启动参数 `--disable-metadata`，或 Desktop `设置 → 服务器配置 → 禁止将提示词元数据保存到文件中。` `[S26]`。

---

> **来源标记说明**：`[官方页]` 指 HunyuanVideo 1.5 教程页，`[APP 模式官方页]` / `[工作流 JSON v1.0 Schema]` / `[自托管文档]` / `[MCP 官方页]` / `[Router 官方页]` 均为 [RESEARCH_NOTES.md](../RESEARCH_NOTES.md) 第三节已核验深链，未编入 `SOURCES.md` 的 `S01`–`S45` 主表，故不使用 `Sxx` 编号。
