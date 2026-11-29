# C15 显存分级、量化与性能调优

> **优先级**：`P1` ｜ **前置知识**：`C01`、`C03`、`C04` ｜ **对应大纲**：[OUTLINE.md](../OUTLINE.md) `C15`
> **资料核验基准**：2026-11-25（Asia/Shanghai）。全部启动参数名称、默认值与互斥关系均对照 `[S29]` 官方 `startup-flags` 页当前正文；量化格式对照主仓 `QUANTIZATION.md` 与 README `[S36]`；排障顺序对照 `[S34]`。
> **纪律**：官方主仓 README 明确提醒"网上流传能提升性能的启动参数往往适得其反，建议先移除所有启动 flag" `[S36]`。本章把参数当作**排障与硬件适配工具**，不是默认要堆的加速开关；所有耗时/显存收益 `[待实机核验]`。

## 本章目标

建立"默认不动 → 按显存分级 → 按精度/注意力定位 → 按缓存与量化收敛"的调优顺序，明确各组参数的互斥关系与副作用，避免盲加 flag 导致更慢或黑图。

## 本章 Recipe 导航

| ID | 解决的问题 | 能力来源 | 主要资料 |
|---|---|---|---|
| `R15-01` | OOM 或低显存机器怎么起步 | `[Comfy Core]` | `S29` `S34` `S36` |
| `R15-02` | 黑图、精度与注意力后端选择 | `[Comfy Core]` | `S29` `S36` |
| `R15-03` | 缓存命中、原生量化与伪加速参数 | `[Comfy Core]` | `S29` `S36` `S44` |

---

### R15-01：显存分级与动态加载（VRAM 模式、异步卸载、智能内存）

- **目标**：按显存容量给出有依据的分级起点，理解哪些行为已经是默认、哪些参数才需要手动覆盖。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装`；`Cloud` 使用托管 RTX 6000 Pro，本地显存参数不适用 `[S06]`。**官方 `startup-flags` 页当前写明：异步权重卸载在 NVIDIA 与 AMD GPU 上默认启用，动态 VRAM 在支持的系统上自动启用** `[S29]`——这与旧版文档"需手动加 flag"的口径不同，以当前页为准。

- **节点与能力来源分类**：`[Comfy Core]`（启动参数）。

- **前置模型与许可来源**：不适用（本 Recipe 不加载新模型）；模型体积会影响加载策略 `[S36]`。

- **操作步骤与关键连线**：

  1. **先跑默认，别加 flag**：先按 `C01` 的干净启动跑一次，记录日志与峰值显存 `[待实机核验]`；官方主仓 README 建议排障时**先移除所有启动参数** `[S36]`。
  2. **VRAM 模式（互斥组，一次只能选一个）** `[S29]`：

     | 参数 | 官方说明 |
     |---|---|
     | `--gpu-only` | 将所有内容（文本编码器、CLIP 等）存储并运行在 GPU 上 |
     | `--highvram` | 使用后不将模型卸载到 CPU，保留在 GPU 内存中 |
     | `--lowvram` | **启用动态 VRAM 时无效**；否则将文本编码器运行在 CPU 上 |
     | `--novram` | `--lowvram` 仍不足时使用，最小化 VRAM 占用 |
     | `--cpu` | 全部使用 CPU（较慢） |

     官方排障概述另给出显存档位参考：**6–8 GB 用 `--no-vram`（对应 `--novram`）、8–12 GB 用 `--lowvram`** `[S34]`；该档位来自官方排障页，具体机型效果 `[待实机核验]`。
  3. **动态 VRAM / 异步卸载（默认已启用）** `[S29]`：

     | 参数 | 默认值 | 说明 |
     |---|---|---|
     | `--async-offload [NUM_STREAMS]` | NVIDIA/AMD 上启用，默认 2 流 | 异步权重卸载；`--disable-async-offload` 关闭 |
     | `--enable-dynamic-vram` | NVIDIA 自动、ROCm 7.14+ | 在默认未启用的系统上启用 |
     | `--disable-dynamic-vram` | — | 禁用动态 VRAM，改用基于估算的模型加载 |
     | `--vram-headroom GB` | `0` | 动态 VRAM 在默认预留之外额外保持空闲的量 |
     | `--reserve-vram GB` | 依系统而定 | 为操作系统与其它软件预留的 VRAM |
     | `--disable-smart-memory` | 关闭 | 积极卸载到 RAM，而非尽量保留在 VRAM 中 |
     | `--fast-disk` / `--disable-fast-disk` | 自动检测高速存储 | 强制启用/禁用磁盘支持的动态加载，适合高速 NVMe |

  4. **排障顺序**（官方 `troubleshooting/overview` 给出的 OOM 序列）`[S34]`：`--lowvram` → `--cpu --preview-method none` → `--use-pytorch-cross-attention` → `--use-split-cross-attention` → `--disable-all-custom-nodes` → `--disable-smart-memory` → `--cache-none`（详见 `R16-01`）。
  5. **验证**：每次只改一个参数，固定同一工作流与 `seed`，用 `python main.py --help` 确认该参数在本机版本中存在 `[S29]`；改完必须**重启 ComfyUI** 才生效 `[S29]`。

- **工作流与 API 文件占位清单**：`deploy/startup-vram-matrix.md`（状态：`模板待实机导出`）；`deploy/run-<profile>.bat.example`（状态：`模板待实机导出`）。

- **关键参数与调参边界**：VRAM 模式组互斥；`--lowvram` 在动态 VRAM 启用时无效 `[S29]`；所有启动参数需重启生效 `[S29]`；`--reserve-vram` / `--vram-headroom` 会挤占可用显存，不是"越大越好" `[待实机核验]`。

- **成功验收标准**：干净启动成功；分级参数后能在同一工作流上跑通且不 OOM；日志不出现 `Falling back to the default frontend.` 一类依赖错误 `[S05]` `[待实机核验]`。

- **常见失败与定位**：
  - 加了 `--lowvram` 毫无变化：动态 VRAM 已启用，官方明确该参数此时无效 `[S29]`。
  - 加了一堆 flag 反而更慢：符合主仓 README 的排障建议，回到干净启动 `[S36]`。
  - Windows 多卡只用到 GPU 0：官方说明 Windows 默认仅使用 GPU 0，需 `--cuda-device all` `[S29]`。
  - OOM 出现在放大/视频阶段：降低 `batch_size` / `length` / 分辨率，见 `R08-01` 与 `R09-02` `[S16]` `[S20]`。

- **成本与安全提醒**：本地免费；`--cpu` 会让耗时显著增加 `[S29]`；`--disable-all-custom-nodes` 会让依赖社区节点的工作流无法运行，仅用于排障 `[S29]`。

- **参考资料**：`[S05]` `[S06]` `[S16]` `[S20]` `[S29]` `[S34]` `[S36]`。

---

### R15-02：注意力后端、精度组与采样预览的正确选择

- **目标**：在黑图、精度异常或特定架构 GPU 上选对后端与精度，理解三组参数的互斥与副作用。

- **适用环境与版本基线**：全形态通用；交叉注意力方法参数**互斥**，使用 xformers 时 split / quad 会被忽略 `[S29]`；精度组（全局 / UNET / VAE / 文本编码器）**各组内互斥** `[S29]`。

- **节点与能力来源分类**：`[Comfy Core]`。

- **前置模型与许可来源**：不适用；量化权重的使用见 `R15-03`。

- **操作步骤与关键连线**：

  1. **注意力后端（互斥组）** `[S29]`：`--use-pytorch-cross-attention`（PyTorch 2.0 交叉注意力，官方排障页把从 xformers 切到它作为 OOM 排障步骤 `[S34]`）、`--use-split-cross-attention`（官方排障页特别提到 **Blackwell 架构**可用 `[S34]`）、`--use-quad-cross-attention`、`--use-sage-attention`、`--use-flash-attention`、`--use-ck-attention`（需 Comfy Kitchen INT8 内核硬件支持）、`--disable-xformers`、`--force-upcast-attention` / `--dont-upcast-attention`（互斥，后者仅用于调试）。
  2. **精度组（各组内互斥）** `[S29]`：

     | 组 | 参数 |
     |---|---|
     | 全局 | `--force-fp32`、`--force-fp16`（同时设置 `--fp16-unet`） |
     | UNET | `--fp32-unet`、`--fp64-unet`、`--bf16-unet`、`--fp16-unet`、`--fp8_e4m3fn-unet`、`--fp8_e5m2-unet`、`--fp8_e8m0fnu-unet` |
     | VAE | `--fp16-vae`（**官方注明可能导致黑图**）、`--fp32-vae`、`--bf16-vae`；`--cpu-vae` 与精度参数不互斥 |
     | 文本编码器 | `--fp8_e4m3fn-text-enc`、`--fp8_e5m2-text-enc`、`--fp16-text-enc`、`--fp32-text-enc`、`--bf16-text-enc` |

     FP8 后缀含义（官方原文）`[S29]`：`e4m3fn` = 4 位指数 + 3 位尾数，在 NVIDIA Ada Lovelace 及更新 GPU 上精度与动态范围平衡较好；`e5m2` = 5 位指数 + 2 位尾数，动态范围更宽但精度较低；`e8m0fnu` = 8 位指数 + 0 位尾数，无小数精度，通常作块级缩放因子。
  3. **预览参数** `[S29]`：`--preview-method` 默认 `none`，可选 `none` / `auto` / `latent2rgb` / `taesd`；`--preview-size` 默认 `512`。官方排障页把 `--preview-method none` 作为 OOM 序列的一步 `[S34]`。
  4. **实验性优化（谨慎）** `[S29]`：`--fast [OPT...]` 启用可能影响质量或稳定性的实验性优化（选项 `fp16_accumulation`、`fp8_matrix_mult`、`cublas_ops`、`autotune`，单独 `--fast` 启用全部）；`--deterministic` 尽可能使用较慢的确定性算法，**官方明确"不保证所有情况下图像完全一致"** `[S29]`。
  5. **其它推理选项** `[S29]`：`--fp16-intermediates`（实验性）、`--force-channels-last`、`--supports-fp8-compute`、`--enable-triton-backend` / `--disable-triton-backend`、`--force-non-blocking`（可能有助于非 NVIDIA 系统，也可能导致部分工作流异常）。

- **工作流与 API 文件占位清单**：`deploy/startup-precision-matrix.md`（状态：`模板待实机导出`）；`compliance/precision-notes.csv`。

- **关键参数与调参边界**：组内互斥，**不要叠加**；`--fp16-vae` 可能黑图 `[S29]`；`--deterministic` 不等于像素级可复现 `[S29]`；`--fast` 可能影响质量 `[S29]`。具体硬件下的收益 `[待实机核验]`。

- **成功验收标准**：黑图问题通过切换 VAE 精度或注意力后端定位到单一参数；启动日志无互斥参数告警；同一 `seed` 的对照实验只改变了目标参数 `[待实机核验]`。

- **常见失败与定位**：
  - 输出全黑：`--fp16-vae`，改用 `--fp32-vae` 或移除该参数 `[S29]`。
  - 参数"没生效"：同组叠加被覆盖、未重启，或本机版本无该参数，用 `python main.py --help` 核对 `[S29]`。
  - 预览图消失：检查是否被 `--offline` 的 CSP 拦截，或 `--preview-method none` `[S29]`。
  - 启用 `--fast` 后画质变化：官方标注这些是可能影响质量/稳定性的实验性优化 `[S29]`。

- **成本与安全提醒**：本地免费；`--cpu-vae` 会把 VAE 移到 CPU，可能是权宜之计而非通用优化 `[S29]`；精度改动会影响输出，纳入复现归档（`R08-04`）`[S26]`。

- **参考资料**：`[S26]` `[S29]` `[S34]` `[S36]`。

---

### R15-03：缓存策略、原生量化与"伪加速参数"识别

- **目标**：让重复运行变快的原因可解释，优先使用官方原生量化权重而不是社区 GGUF，并识别网传伪加速参数。

- **适用环境与版本基线**：全形态通用；缓存模式参数**互斥** `[S29]`；量化格式来自主仓 `QUANTIZATION.md` `[S36]`。

- **节点与能力来源分类**：`[Comfy Core]`；`[社区自定义节点: city96/ComfyUI-GGUF]` 为对照项（非推荐）`[S44]`。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 原生量化 checkpoint | 标准 `.safetensors`（内含 `comfy_quant` 配置张量） | 按模型类型对应 `models/` 子目录 | Comfy 量化 checkpoint 本身就是 safetensors `[S36]` |
  | 社区 GGUF | `*.gguf` | 由社区节点约定 | 原生不支持，需 `ComfyUI-GGUF`，官方建议移除 `[S09]` `[S36]` `[S44]` |

- **操作步骤与关键连线**：

  1. **理解默认缓存**：ComfyUI 会在同一会话中复用已缓存的节点结果，"这正是重复运行更快的原因" `[S29]`；改了参数结果没变时应先怀疑缓存或 `Bypass`，而不是模型 `[S08]`。
  2. **缓存模式（互斥组）** `[S29]`：

     | 参数 | 默认 | 说明 |
     |---|---|---|
     | `--cache-ram [GB] [GB]` | **启用（默认模式）** | RAM 压力缓存；无参数时活跃 = 系统 RAM 10%（最小 2 GB / 最大 10 GB），非活跃 = 系统 RAM 100%（最大 128 GB），最多接受两个值 |
     | `--cache-classic` | — | 旧版激进缓存策略 |
     | `--high-ram` | 关闭 | 内存充足时略提升性能，同时启用 classic 缓存 |
     | `--cache-lru N` | `0`（关闭） | 最多缓存 N 个节点结果，无硬性上限，受 RAM/VRAM 限制 |
     | `--cache-none` | — | 降低 RAM/VRAM 占用；**每次运行重新执行所有节点**，调试工作流用，代价是更慢 |
     | `--force-output-rerun` | 关闭 | 命中缓存也重写输出文件；输入仍从缓存复用，**API 节点被排除以避免重复付费调用** |

     `--cache-none` 是启动参数，**需重启 ComfyUI 才生效** `[S29]`。
  3. **优先原生量化**：主仓 `QUANTIZATION.md` 列出原生权重格式 `float8_e4m3fn`、`float8_e5m2`、`nvfp4`、`mxfp8`、`int8_tensorwise`（可 `convrot` 旋转）、`convrot_w4a4`、`asym_w4a8_int8`、`w6a8_int8` `[S36]`。主仓 README 的排障建议是"**移除所有 GGUF 相关节点与模型，改用 ComfyUI 原生格式如 `convrot int8` 或 `w6a8`，会快 2 倍以上**" `[S36]`——该倍率是官方 README 的表述，**具体硬件下的实测值** `[待实机核验]`。
  4. **识别伪加速参数**：官方 README 明确"网传能提升性能的命令行参数往往适得其反，建议先移除所有启动 flag" `[S36]`；`R15-01`/`R15-02` 的参数只在有明确故障时按序启用，不做默认叠加。
  5. **日志与其它工具** `[S29]`：`--verbose [LEVEL] [FILE]`（默认 `INFO`，单独使用设为 `DEBUG`）、`--debug-hang`（Ctrl-C 时输出堆栈）、`--quick-test-for-ci`（CI 快速启动后退出）、`--default-hashing-function`（默认 `sha256`）等，用于排障而非提速。
  6. **云端边界**：以上均为自托管 `main.py` 参数；Comfy Cloud 使用托管 GPU 与固定节点集，不适用 `[S06]`。

- **工作流与 API 文件占位清单**：`deploy/startup-cache-matrix.md`（状态：`模板待实机导出`）；`compliance/quantization-choice.csv`（记录所选格式与许可）。

- **关键参数与调参边界**：缓存组互斥；`--cache-lru N` 的 N 越大越占内存；`--force-output-rerun` 排除 API 节点 `[S29]`；`--cache-none` 每次全跑，长期运行不要用 `[S29]`。

- **成功验收标准**：能解释"重复运行更快"来自缓存；`--cache-none` 下每次日志显示节点重新执行；所用权重为原生量化 safetensors 而非 GGUF；启动脚本不含未经验证的加速 flag `[待实机核验]`。

- **常见失败与定位**：
  - 改了提示词结果不变：命中缓存或改到 `Bypass` 分支，用 `--cache-none` 排查 `[S29]` `[S08]`。
  - 多租户服务输出文件丢失：命中缓存未重写，可用 `--force-output-rerun`（注意 API 节点被排除）`[S29]`。
  - GGUF 加载失败或明显慢：原生不支持且官方建议移除，改用原生量化 `[S09]` `[S36]` `[S44]`。
  - 加了一堆 flag 后性能下降：回到干净启动并逐个验证 `[S36]`。

- **成本与安全提醒**：本地免费；`--force-output-rerun` 明确排除 API 节点以防重复扣费，但**其它付费节点调用仍需在成本表单独核对** `[S24]` `[S29]`；社区 GGUF 节点属第三方代码，需审计 `[S44]` `[R02-04]`。

- **参考资料**：`[S06]` `[S08]` `[S09]` `[S24]` `[S29]` `[S36]` `[S44]`。
