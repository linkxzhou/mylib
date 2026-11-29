# C01 安装选型、硬件后端与云端定位

> **优先级**：`P0` ｜ **前置知识**：基本命令行操作与 Python 虚拟环境概念 ｜ **对应大纲**：[OUTLINE.md](../OUTLINE.md) `C01`
> **资料核验基准**：2026-11-25（Asia/Shanghai）。本章所有版本号、命令、目录与参数均对照 [SOURCES.md](../SOURCES.md) 对应官方页面当前正文复核；凡涉及具体机器上的运行结果一律标注 `[待实机核验]`。

## 本章目标

动手前先按硬件平台、技术栈和团队协作需求，在 **Comfy Desktop**、**Windows Portable**、**手动安装**、**Comfy Cloud** 四种运行形态里选定一种，并避开已确认的平台限制（Apple Silicon 走 MPS 而非 MLX、无官方 Docker 镜像、云端固定节点集、服务默认无鉴权等）。

## 全书统一约定（后续各章沿用）

| 约定 | 含义 |
|---|---|
| `Desktop` / `Portable` / `手动安装` / `Cloud` | 四种互斥的运行形态。桌面版专属能力（胶囊菜单 Storage 面板、构建管理、稳定版更新通道）**不得**外推到另外三种形态。 |
| `[Comfy Core]` | 官方开源内核自带节点与能力，免费、本地运行。 |
| `[社区自定义节点: <Repo>]` | 第三方扩展，需自行审计代码、依赖与许可证；云端通常无法安装。 |
| `[付费 Partner API]` | 需 Comfy 账户与积分、联网调用的闭源 API 节点，不是本地免费功能。 |
| `workflows/Rxx-yy.json` | **占位路径**。本书不手写复杂节点图 JSON 冒充可导入工作流；获取方式一律为"从官方模板加载后由前端导出"。 |
| `[待实机核验]` | 该结论依赖具体 GPU / 版本 / 网络环境，尚未在真实实例上跑通，不得当作实测结果引用。 |

术语首次出现采用 `中文译名（Official Name）` 写法，例如 `Checkpoint加载器（Load Checkpoint）`、`绕过（Bypass）`、`子图（Subgraph）`。

> **补充来源标记**：`[自托管文档]` 指 `https://docs.comfy.org/zh/development/deploy/self-hosting`（"ComfyUI 服务器默认没有任何身份验证"的出处）。该页属于 [RESEARCH_NOTES.md](../RESEARCH_NOTES.md) 第三节已核验的次级深链，未编入 `SOURCES.md` 的 `S01`–`S45` 主表，故不使用 `Sxx` 编号。

![图 1-1　四种运行形态的决策路径](../images/c01-form-factors.png)

*图 1-1　四种运行形态的决策路径（本书绘制，依据 `S02`–`S06` 整理；源文件 `images/src/c01-form-factors.dot`）。Cloud 无法自行安装自定义节点；Desktop 的 Storage 面板与更新通道不可外推到其它形态。*

![官方 Comfy Cloud 运行工作流界面](../images/sourced/s-comfy-cloud-run.png)

*图 1-2　Comfy Cloud 中点击 `Run` 运行 Wan2.2 视频工作流的界面（截图来源：[Comfy Cloud 官方文档](https://docs.comfy.org/zh/get_started/cloud) `[S06]`，图片由官方文档 CDN 提供；版权归原作者所有，仅作说明性引用）。本书未在本地实机运行，此图为官方文档截图而非本书实测截图。*

## 本章 Recipe 导航

| ID | 解决的问题 | 能力来源 | 主要资料 |
|---|---|---|---|
| `R01-01` | 该装哪个版本、我的 GPU 走哪个后端 | `[Comfy Core]` | `S02` `S03` `S04` `S06` `S36` |
| `R01-02` | Windows 便携版怎么装、怎么安全地给局域网用 | `[Comfy Core]` | `S04` `S05` `S29` `S27` |
| `R01-03` | Linux / macOS 源码部署与虚拟环境隔离 | `[Comfy Core]` | `S02` `S04` `S05` `S36` |
| `R01-04` | 什么时候该把任务交给 Comfy Cloud | `[Comfy Cloud 付费资源]` | `S03` `S06` `S39` |

---

### R01-01：跨平台安装决策树与首次启动验证

- **目标**：产出一张可复用的"硬件 → 后端 → 安装形态"选型矩阵，以及对应的首次启动命令模板与验证清单，避免装错包后重装。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装` / `Cloud` 全覆盖。官方系统要求页当前标注：Python **3.13 支持良好且推荐**，3.14 可用但部分自定义节点可能有问题（自由线程版未完全支持），自定义节点遇 3.13 依赖问题时可回退 3.12；**PyTorch ≥ 2.7**，建议使用更新版本；NVIDIA 20 系及以上 GPU 需要 cu130 或更高版本的 PyTorch；浏览器建议 **Chrome 143+**（Chrome 142 及更早存在已知视觉/性能问题）`[S02]`。Windows 便携版标准包当前附带 Python 3.13 + PyTorch CUDA 13.0 `[S02]`。前端/模板/文档包版本以本机 `requirements.txt` 为准 `[S05]`。

- **节点与能力来源分类**：`[Comfy Core]`（安装与内核本身，GPL-3.0 `[S36]`）；Desktop 客户端代码为 `AGPL-3.0-or-later / 商业双许可` `[S03]`。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 本 Recipe 不涉及模型权重 | 不适用 | 不适用 | 安装包默认不含任何 checkpoint；模型下载与许可见 `C02` |

- **操作步骤与关键连线**：

  1. **先定形态**，按下列矩阵二选一（或组合：本地 + 云端双轨）：

     | 形态 | 支持系统 | 硬件后端 | 更新通道 | 自定义节点 | 成本 / 许可 |
     |---|---|---|---|---|---|
     | `Comfy Desktop` | Windows 10+（x64 / ARM64）、macOS 13+（Apple Silicon）、Linux x64（AppImage / `.deb`） | 推荐独立 NVIDIA 或 AMD GPU（非必需）；**ARM64 本地构建需要 NVIDIA GPU**；macOS 走 MPS | 默认 **稳定版**，可在管理面板切 `Latest on GitHub` | 可安装，需自行管理 | 本地构建免费；应用代码 AGPL-3.0-or-later / 商业双许可 `[S03]` |
     | `Windows Portable` | **仅 Windows** | NVIDIA（CUDA 13.0 / 12.6 两档包、Windows ARM64 包）、AMD ROCm、Intel、CPU | 始终跟踪最新提交，另有 stable 脚本 | 可安装，用 `python_embeded` 装依赖 | 免费 `[S02]` `[S04]` |
     | `手动安装` | Windows / Linux / macOS | **全部**：NVIDIA、AMD、Intel、Apple Silicon、Ascend NPU、Cambricon MLU、Iluvatar Corex、CPU | 自行 `git pull` / `git checkout` | 可安装任意包 | 免费，GPL-3.0 `[S02]` `[S04]` `[S36]` |
     | `Comfy Cloud` | 任意可联网浏览器 | 托管 **Blackwell RTX 6000 Pro** | 自动保持最新 | **固定预装集合，无法自行安装** | GPU 运行时消耗 Comfy 积分；免费套餐与付费订阅 `[S06]` |

  2. **再定 GPU 后端 wheel**（手动安装时直接使用对应安装命令）：

     | 后端 | 官方安装命令 / 要点 | 版本敏感性 |
     |---|---|---|
     | NVIDIA CUDA | `pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu130` | 20 系及以上需 cu130+；旧卡可选用 CUDA 12.6 / Python 3.12 的传统便携包 `[S02]` `[S04]` |
     | AMD（Linux） | `pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm7.2` | ROCm 7.2 稳定版或 nightly `[S02]` `[S04]` |
     | AMD（Windows） | 使用 AMD 多架构 PyTorch 包（ROCm 10.0），`torch[device-all]==2.13.0+rocm10.0.0` 等；可按 GPU 选 `device-gfx1201` / `gfx1100` 等目标 | 支持 RDNA 2/3/3.5/4，**无需单独安装 HIP SDK**；需 Windows 11、最新驱动、64 位 Python 3.13 `[S02]` `[S04]` |
     | Intel Arc | `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu` | 原生 `torch.xpu`，**不要装 CUDA wheel** `[S04]` |
     | Apple Silicon | `conda install pytorch-nightly::pytorch torchvision torchaudio -c pytorch-nightly`（官方手动安装页示例） | 后端为 **MPS（Metal Performance Shaders）**，官方明确不使用 MLX `[S02]` `[S04]` |
     | CPU | 启动时加 `--cpu` | 速度较慢 `[S02]` `[S29]` |
     | Ascend NPU / Cambricon MLU / Iluvatar Corex | 分别经 `torch_npu` / `torch_mlu` / Iluvatar Extension for PyTorch，仅手动安装路径支持 | `[S02]` |

  3. **按决策树落地**：需要零配置且只用预装节点 → `Cloud`；需要图形化安装器与多构建管理 → `Desktop`；Windows 单卡且要免环境配置 → `Portable`；需要特定 Python / Torch 版本、非 NVIDIA 后端、服务器无头部署或 CI → `手动安装`。
  4. **首次启动验证**（不依赖任何模型）：
     - 手动安装进入仓库根目录执行 `python main.py`，默认服务地址为 `http://127.0.0.1:8188` `[自托管文档]`；用 `python main.py --help` 核对本机参数表 `[S29]`。
     - 后端可用性自检：NVIDIA 用 `python -c "import torch; print(torch.cuda.is_available())"`；Apple Silicon 用 `python -c "import torch; print(torch.backends.mps.is_available())"`（后者为官方 FAQ 给出的命令）`[S02]`。具体输出 `[待实机核验]`。
     - 便携版启动后终端出现 `To see the GUI go to: http://127.0.0.1:8188` 即视为服务已起 `[S04]`。

- **工作流与 API 文件占位清单**：本 Recipe 不产出工作流。后续 `C03` 的最小闭环见 `workflows/R03-01.json`（状态：`待实机导出`）。

- **关键参数与调参边界**：`--listen`（默认 `127.0.0.1`，不带值时监听 `0.0.0.0,::`）、`--port`（默认 `8188`）、`--cpu`、`--disable-auto-launch`。这些是**网络与设备**参数，不是性能开关；官方主仓明确提醒"网传能提升性能的命令行参数往往适得其反，建议先移除所有启动 flag" `[S36]`，性能调优统一放到 `C15`。

- **成功验收标准**：能打开 `http://127.0.0.1:8188`；`python main.py --help` 输出与 `[S29]` 参数表一致；后端自检命令返回预期布尔值 `[待实机核验]`；浏览器版本符合建议。

- **常见失败与定位**：
  - Windows ARM64 或非 NVIDIA 硬件上 Desktop 设置界面显示"不支持"：官方建议改用 Comfy Cloud `[S03]`。
  - Apple Silicon 上误装 MLX 版依赖：ComfyUI 使用 PyTorch MPS，装错 wheel 会导致后端不可用 `[S02]`。
  - 找不到官方 Docker 镜像：官方明确**不提供**官方维护的 Docker 镜像，Docker Hub 上均为社区维护、需自行评估风险 `[S02]` `[S04]`。
  - 更新后功能缺失：常见原因是只 `git pull` 未同步 `comfyui-frontend-package` / `comfyui-workflow-templates` / `comfyui-embedded-docs` 等依赖，或仍停留在稳定版通道 `[S05]`。

- **成本与安全提醒**：四种形态中只有 `Cloud` 在 GPU 运行时消耗积分；本地三种形态免费但需自行承担磁盘与运维。**自托管 ComfyUI 服务器默认没有任何身份验证**，绑定非回环地址前务必只在可信网络或加带鉴权的反向代理 `[自托管文档]`，详见 `R01-02` 与 `R11-04`。

- **资料校正说明**：`SOURCES.md` 中 `S03` 的摘要曾记为"Windows x64/ARM64 仅支持 NVIDIA GPU"；2026-11-25 复核官方 Desktop 概览页当前正文为"推荐使用独立的 NVIDIA 或 AMD GPU，但并非必需。在 ARM64 上，本地构建需要 NVIDIA GPU"。**以官方页面当前正文为准**，本章矩阵按修正后的表述编写；后续章节引用 `S03` 时同样适用。

- **参考资料**：`[S01]` `[S02]` `[S03]` `[S04]` `[S05]` `[S06]` `[S29]` `[S36]`；自托管安全表述见 `[RESEARCH_NOTES.md](../RESEARCH_NOTES.md)` 第三节已核验深链 `development/deploy/self-hosting`。

---

### R01-02：Windows Portable 便携版安装与局域网受控暴露

- **目标**：完成 Windows 便携版解压即用部署，分清嵌入式 Python 与系统 Python 的隔离方法，并在不破坏安全边界的前提下让局域网内其他设备访问。

- **适用环境与版本基线**：`Portable`（**仅 Windows**）。NVIDIA 标准包为 CUDA 13.0 + Python 3.13；面向 10 系及更早 GPU 的传统包为 CUDA 12.6 + Python 3.12；另有 Windows ARM64（Python 3.14）包 `[S04]`。前端与模板包随 `update` 脚本同步 `[S05]`。

- **节点与能力来源分类**：`[Comfy Core]`；`advanced/run_nvidia_gpu_disable_api_nodes.bat` 等脚本只影响启动参数，不引入新节点 `[S04]`。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 本 Recipe 不涉及模型权重 | 不适用 | 不适用 | 便携版模型目录为 `ComfyUI_windows_portable\ComfyUI\models\`，见 `C02` `[S04]` |

- **操作步骤与关键连线**：

  1. 用 7-Zip 解压，确认目录结构（NVIDIA 包示例）`[S04]`：
     ```text
     ComfyUI_windows_portable
     ├── ComfyUI/                         # 程序主体，main.py 在此
     ├── python_embeded/                  # 独立嵌入式 Python，注意官方拼写为 embeded
     ├── update/                          # 升级批处理脚本
     ├── advanced/                        # run_cpu.bat、fast fp16、disable_api_nodes 等
     ├── README_VERY_IMPORTANT.txt
     └── run_nvidia_gpu.bat               # 双击启动
     ```
     AMD 包对应 `run_amd_gpu.bat`（另有 `run_amd_gpu_enable_dynamic_vram.bat`），Intel 包对应 `run_intel_gpu.bat` `[S04]`。
  2. 双击对应 `.bat` 启动；看到 `To see the GUI go to: http://127.0.0.1:8188` 即成功，**不要关闭命令行窗口** `[S04]`。
  3. **隔离 Python 环境**：装任何额外包都必须调用嵌入式解释器，不要用系统 `pip` `[S04]`：
     ```bat
     cd ComfyUI_windows_portable
     .\python_embeded\python.exe -m pip install <包名>
     ```
     启动脚本典型形式为 `.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build`（`-s` 隔离 site、`--windows-standalone-build` 自动开浏览器并启用资产系统）`[S04]` `[S29]`。
  4. **局域网受控暴露**：用记事本编辑 `.bat`，在 `main.py` 后追加 `--listen`，并可按需追加 `--port` `[S04]` `[S29]`：
     ```bat
     .\python_embeded\python.exe -s ComfyUI\main.py --listen --windows-standalone-build
     pause
     ```
     此时终端会显示 `http://0.0.0.0:8188` 与 `http://[::]:8188`；`Win + R` → `cmd` → `ipconfig` 查本机局域网 IP，其他设备访问 `http://<局域网IP>:8188` `[S04]`。
  5. **加固**：仅在可信局域网绑定非回环地址；防火墙只对该网段与 `8188` 端口放行白名单；若需从公网访问，必须前置带鉴权的反向代理或 SSH 隧道，**不要直接把 8188 暴露到公网** `[自托管文档]`。无头/仅服务场景可加 `--disable-auto-launch` `[S29]`。

- **工作流与 API 文件占位清单**：本 Recipe 不产出工作流；启动参数模板建议归档为 `deploy/portable-run.bat.example`（状态：`模板待实机导出`）`[待实机核验]`。

- **关键参数与调参边界**：`--listen [IP]`（可逗号分隔多个地址，不带值默认 `0.0.0.0,::`）、`--port`（默认 `8188`）、`--disable-auto-launch`、`--disable-partner-nodes`（只禁付费 API 节点）、`--offline`（追加 CSP 并同时禁用 Partner 节点）、`--disable-all-custom-nodes`（排障隔离）`[S29]`。注意 `--disable-api-nodes` 是 `--offline` 的**已弃用别名**，新脚本不要再使用 `[S29]`。

- **成功验收标准**：本机与同网段设备分别能打开界面；终端监听地址与预期一致；`python_embeded` 内 `pip list` 显示新装依赖而系统 Python 不受影响 `[待实机核验]`。

- **常见失败与定位**：
  - 双击 `.bat` 闪退或 GPU 不可用：先确认选的是与显卡匹配的包（cu130 标准包 vs cu126 传统包）；两者混装 wheel 会导致 GPU 无法启动 `[S05]`。
  - 局域网设备打不开：依次检查 `--listen` 是否写入了正确的 `.bat`、Windows 防火墙入站规则、IP 段与端口是否一致。
  - 更新后自定义节点崩坏：**不要**日常使用 `update\update_comfyui_and_python_dependencies.bat`，它会重装 PyTorch 与全部依赖、可能覆盖手动配置并破坏自定义节点；日常只用 `update_comfyui.bat`，稳定版用 `update_comfyui_stable.bat`，执行危险脚本前备份整个安装目录 `[S05]`。
  - 预览图/缩略图突然消失：检查启动脚本里是否被加入了 `--offline`（其 CSP 会拦截外部资源）`[S29]`。

- **成本与安全提醒**：便携版本身免费；`--listen` 后**任何能访问该端口的人都能提交工作流、读取输出目录且无需登录** `[自托管文档]`。若脚本里含 Partner/API 节点，联网运行会触发账户与积分扣费，可用 `--disable-partner-nodes` 或 `--offline` 隔离 `[S24]` `[S29]`。

- **参考资料**：`[S04]` `[S05]` `[S24]` `[S29]` `[S36]`；自托管原文见 `https://docs.comfy.org/zh/development/deploy/self-hosting`（`RESEARCH_NOTES.md` 第三节）。

---

### R01-03：Linux / macOS 手动源码部署与虚拟环境隔离

- **目标**：搭建一个与系统 Python 完全隔离、后端 wheel 与 GPU 精确匹配、依赖版本可锁定的源码部署，为后续无头服务、API 自动化与自定义节点开发打底。

- **适用环境与版本基线**：`手动安装`（Windows / Linux / macOS）。Python 3.13 推荐、3.14 可用但部分自定义节点有兼容问题、3.12 可作备选；PyTorch ≥ 2.7 `[S02]` `[S36]`。macOS 需 Apple 芯片，后端为 MPS `[S02]`。

- **节点与能力来源分类**：`[Comfy Core]`（GPL-3.0 `[S36]`）。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 本 Recipe 不涉及模型权重 | 不适用 | 不适用 | 权重默认不随仓库附带，需另行下载并核对许可 `[S09]` |

- **操作步骤与关键连线**：

  1. **创建隔离环境**（官方手动安装页给出 conda 示例，更新页给出 venv 激活写法）`[S04]` `[S05]`：
     ```bash
     conda create -n comfyenv
     conda activate comfyenv
     # 或 venv：python -m venv venv && source venv/bin/activate   （Windows：venv\Scripts\activate）
     ```
  2. **克隆仓库**（组织迁移已完成，`comfyanonymous/ComfyUI` 会重定向到 `Comfy-Org/ComfyUI`）`[S04]` `[S36]`：
     ```bash
     git clone https://github.com/Comfy-Org/ComfyUI.git
     ```
     Windows 手动安装前需先安装 Microsoft Visual C++ Redistributable `[S04]`。
  3. **按后端安装 PyTorch**（各命令互斥，见 `R01-01` 硬件矩阵）`[S04]`：
     ```bash
     # NVIDIA（稳定版 CUDA 13.0）
     pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu130
     # AMD Linux（ROCm 7.2）
     pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm7.2
     # Intel Arc（XPU，切勿装 CUDA wheel）
     pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
     # Apple Silicon（官方示例）
     conda install pytorch-nightly::pytorch torchvision torchaudio -c pytorch-nightly
     ```
  4. **安装并锁定依赖**：
     ```bash
     cd ComfyUI
     pip install -r requirements.txt
     python main.py
     ```
     `requirements.txt` 同时锁定 `comfyui-frontend-package`、`comfyui-workflow-templates`、`comfyui-embedded-docs`、`comfy-kitchen`、`comfy-aimdo` 等核心包版本；官方明确建议**按文件指定版本安装，不要单独升级到最新版**，否则会出现前端/模板/文档不同步 `[S05]`。需要国内镜像时可用 `-i https://pypi.tuna.tsinghua.edu.cn/simple` `[S05]`。
  5. **升级流程**：`git pull` → `pip install -r requirements.txt` → 重启；切换稳定版可用 `git fetch --tags` 后 `git checkout $(git describe --tags \`git rev-list --tags --max-count=1\`)`，返回开发版用 `git checkout master` `[S05]`。停止服务在运行终端按 `Ctrl+C` `[S04]`。
  6. **容器化边界**：官方不提供 Docker 镜像；社区镜像（如 `YanWenKun/ComfyUI-Docker`）非官方、许可可能为 NOASSERTION，生产使用前需自行审计 `[S02]` `[S04]` `[RESEARCH_NOTES.md]`。

- **工作流与 API 文件占位清单**：本 Recipe 不产出工作流；建议把最终可复现环境归档为 `deploy/requirements.lock.txt` 与 `deploy/startup.sh.example`（状态：`待实机导出`）`[待实机核验]`。

- **关键参数与调参边界**：`--base-directory` / `--models-directory` / `--output-directory` / `--user-directory` 可在不改仓库结构的前提下把大体积资产迁到独立磁盘；`--extra-model-paths-config` 可多次指定以加载多个 `extra_model_paths.yaml`（详见 `R02-01`）`[S29]`。无头服务加 `--disable-auto-launch` `[S29]`。

- **成功验收标准**：`python main.py` 正常起服务且日志无 `Falling back to the default frontend.`；`pip list` 中前端/模板/文档包版本与 `requirements.txt` 一致 `[待实机核验]`；`python main.py --help` 可列出本机全部参数 `[S29]`。

- **常见失败与定位**：
  - 依赖装进了系统 Python：未激活虚拟环境；官方特别提醒 `pip install -r requirements.txt` 前确认当前环境 `[S04]` `[S05]`。
  - 更新后找不到新模板/新节点或前端异常：只 `git pull` 未重装依赖，或停留在稳定版通道；按 `pip install -r requirements.txt` 修复，必要时逐个安装 `requirements.txt` 指定版本 `[S05]`。
  - NVIDIA 20 系以上 GPU 报错：PyTorch CUDA wheel 低于 cu130 或驱动过旧 `[S02]` `[S36]`。
  - Apple Silicon 上误以为需要 MLX：官方 FAQ 明确使用 MPS `[S02]`。
  - 日志出现 `Falling back to the default frontend.`：核心依赖安装失败回退旧版，检查网络、权限与镜像源 `[S05]`。

- **成本与安全提醒**：本地安装免费、可完全离线；核心内核不会主动联网下载内容，但自定义节点与 API 节点可能联网 `[S36]`。以 `--listen 0.0.0.0` 作为服务启动时同样适用"默认无鉴权"警告 `[自托管文档]`。

- **参考资料**：`[S02]` `[S04]` `[S05]` `[S29]` `[S36]` `[S39]`；组织迁移核验记录见 `[RESEARCH_NOTES.md](../RESEARCH_NOTES.md)` 第二节。

---

### R01-04：Comfy Cloud 云端沙箱与本地环境协同分工

- **目标**：明确云端能做什么、不能做什么，建立"本地做资产与调试、云端做算力"或"纯云端轻量试验"的分工规则，并提前配置企业网络白名单。

- **适用环境与版本基线**：`Cloud`（付费托管，GPU 为 Blackwell RTX 6000 Pro）`[S06]`；也可从 `Desktop` 首页的 Comfy Cloud 卡片直接进入（此时可跳过本地构建安装）`[S03]`。

- **节点与能力来源分类**：`[Comfy Cloud 付费资源]`；云端运行的是 **Comfy 维护的固定自定义节点集合**，不属于可自由扩展的本地 Core 环境 `[S06]`。

- **前置模型与许可来源**：

  | 模型角色 | 文件名 | 目标目录（`ComfyUI/` 下） | 来源与许可提醒 |
  |---|---|---|---|
  | 云端预装模型 | 由平台管理，无需本地下载 | 不适用（本地无 `models/` 参与） | 可从 Civitai / Hugging Face 导入模型；导入前仍需核对上游许可证与 gated 授权 `[S06]` `[S35]` |

- **操作步骤与关键连线**：

  1. **确认能力边界**：云端"所有模型与自定义节点已预装"，但**无法自行安装节点包**；工作流若含云端未内置的节点包，画布会标记、右侧面板 **错误** 标签页会列在 **不支持的节点包** 下，必须替换为云端支持的节点或改在本地运行 `[S06]`。
  2. **确认运行与并发上限**（以下为官方页面当前数值，套餐变更以官网为准）`[S06]`：

     | 项目 | 限制 |
     |---|---|
     | 单次最长运行 | Standard / Creator **30 分钟**，Pro **1 小时**；超时自动取消 |
     | 队列 | 最多同时等待 **100** 个工作流 |
     | UI 并发 | 每人每次只能运行一个工作流，多余的排队；**并发运行仅 API 提交且需付费订阅** |
     | 团队套餐 | Team / Enterprise 按成员计算并发 |
     | 计费 | 仅 GPU 运行时消耗积分；关闭浏览器标签页即停止会话 |

  3. **配置网络白名单**：企业网络需允许 TCP 443 出站 HTTPS / WebSocket 到 `cloud.comfy.org`、`api.comfy.org`、`cdn.comfy.org`（应用），`comfy-hub-assets.comfy.org`、`storage.googleapis.com`（上传与输出），Firebase / Google 身份相关域名（登录），以及 `registry.comfy.org`、`*.algolia.net`、`media.comfy.org`（其它功能）`[S06]`。
  4. **制定分工**：本地负责模型资产归档、自定义节点开发、含隐私素材的调试与批量离线跑批；云端负责无本地 GPU 时的开箱试验、Blackwell 级算力任务与团队工作区共享 `[S06]`。Apple Silicon 用户遇到 LTX 等大权重本地开源模型速度不理想时，官方 MCP 文档建议评估云端连接 `[S39]` `[RESEARCH_NOTES.md]`——这是**定性建议**，具体耗时与显存对比 `[待实机核验]`。
  5. **协作流程**：从左侧边栏模板图标选模板 → 按需改 `Load Image` / `CLIP Text Encode` 输入 → `Run`（`Ctrl + Enter`）→ 队列面板查看状态 → 右键结果保存到本地 `[S06]`。

- **工作流与 API 文件占位清单**：本 Recipe 不产出工作流。云端 API 提交需使用 **API 格式**工作流，导出方式见 `R04-01`；占位路径 `workflows/R01-04.api.json`（状态：`待实机导出`）。

- **关键参数与调参边界**：本 Recipe 无采样参数；需要关注的是**运行形态选择**与套餐的运行/队列上限，而非 `steps` / `cfg`。API 并发与幂等处理见 `C12` 的 Comfy Router 章节。

- **成功验收标准**：Comfy 账户积分余额可见；模板加载后无需补装节点即可运行；企业网络下登录与上传/下载均不报连接错误 `[待实机核验]`。

- **常见失败与定位**：
  - 工作流出现"不支持的节点包"：按第 1 步替换节点或转本地，无法在云端自行安装 `[S06]`。
  - 想同时跑多个工作流：UI 不支持，须改用 API 提交并具备付费订阅 `[S06]`。
  - 长视频任务被取消：超过单次最长运行时间，需切分任务或升级套餐 `[S06]`。
  - 本地 Mac 大权重模型极慢：属已知定性现象，不要编造倍率，按第 4 步评估切云端 `[S39]`。

- **成本与安全提醒**：**这是本章唯一会产生直接费用的形态**——GPU 运行时扣积分。素材需上传至云端，含商业机密/个人隐私的素材应留在本地；付费 Partner 节点与 Router 另需账户与积分，见 `C07` / `C12` `[S06]` `[S24]`。

- **参考资料**：`[S03]` `[S06]` `[S24]` `[S35]` `[S39]` `[RESEARCH_NOTES.md]`。
