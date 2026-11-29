# C16 排障方法论、插件冲突定位、安全模式与版本治理

> **优先级**：`P0` ｜ **前置知识**：`C01`、`C09`、`C15` ｜ **对应大纲**：[OUTLINE.md](../OUTLINE.md) `C16`
> **资料核验基准**：2026-11-25（Asia/Shanghai）。排障顺序、二分流程、Manager 配置与更新语义均对照 `[S05]` `[S29]` `[S30]` `[S33]` `[S34]` 及官方 `troubleshooting/overview`、`troubleshooting/custom-node-issues`、`manager/configuration`、`installation/update_comfyui` 页当前正文复核。
> **约定**：沿用 [`C01` 章首的全书统一约定](01-setup-hardware.md#全书统一约定阅读约定)。

## 本章目标

把"报错就重装"换成可复现的定位流程：先按官方排障树缩小范围，再用二分法锁定插件，随后用 Manager 安全等级与更新/回滚治理把生产环境稳住。

## 本章 Recipe 导航

| ID | 解决的问题 | 能力来源 | 主要资料 |
|---|---|---|---|
| `R16-01` | 报错/OOM/黑图/付费节点失败从哪查起 | `[Comfy Core]` | `S34` `S29` |
| `R16-02` | 一堆自定义节点，哪个在捣乱 | `[Comfy Core 官方工具]` | `S34` `S30` `S38` |
| `R16-03` | 生产环境怎么管第三方节点风险 | `[Comfy Core 官方工具 / 规范]` | `S33` `S32` |
| `R16-04` | 更新后功能缺失、如何回滚 | `[Comfy Core]` | `S05` `S30` `S36` |

---

### R16-01：建立标准排障树（显存 / 依赖 / 模型 / 自定义节点 / 合作节点）

- **目标**：按官方顺序用一组确定性动作把问题定位到具体类别，而不是凭经验乱改参数。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装`；`python main.py --help` 可核对本机参数 `[S29]`；Cloud 的失败分类另见 `R11-03` `[S28]`。

- **节点与能力来源分类**：`[Comfy Core]`。

- **前置模型与许可来源**：不适用；模型相关问题转 `R02-02` / `R02-03`。

- **操作步骤与关键连线**：

  1. **先做信息采集**：记录 ComfyUI 版本（或 `git rev-parse HEAD`）、操作系统、完整错误日志、复现步骤；官方 `custom-node-issues` 页明确"报告问题时要包含 ComfyUI 版本、错误消息/日志、重现步骤、操作系统" `[S34]`。可用 `--verbose DEBUG` 提日志级别 `[S29]`。
  2. **OOM / 显存不足**（官方 `troubleshooting/overview` 的顺序）`[S34]` `[S29]`：
     ```text
     ① --lowvram
     ② --cpu --preview-method none
     ③ --use-pytorch-cross-attention
     ④ --use-split-cross-attention          （Blackwell 架构尤其适用）
     ⑤ --disable-all-custom-nodes
     ⑥ --disable-smart-memory
     ⑦ --cache-none
     ```
     官方另给档位参考：**6–8 GB 显存用 `--no-vram`、8–12 GB 用 `--lowvram`** `[S34]`。每一步只改一个参数、重启后再测 `[S29]`。
     
     > **口径提醒**：`startup-flags` 页当前写明 `--lowvram` "启用动态 VRAM 时无效" `[S29]`，而排障页仍把它列在 OOM 序列首位 `[S34]`——两页版本口径不同，以**本机 `python main.py --help` 与实际启动日志**为准 `[待实机核验]`。
  3. **黑图 / 精度异常**：检查 `--fp16-vae`（官方注明可能导致黑图）`[S29]`、注意力后端与精度组互斥，见 `R15-02`。
  4. **"合作节点不工作"**（官方排障页列出的四类检查）`[S34]`：API 密钥 → 积分余额 → 网络连接 → 服务商状态。对应 Router 的 `402 insufficient_credits` 与密钥头见 `R12-03` `[S28]`。
  5. **模型 / 架构类**：加载器下拉为空、维度 `4 vs 16` 一类报错 → 回到 `R02-02` 的目录与分离组件规范，以及 `R13-02` 的 `IMAGE [B,H,W,C]` / `LATENT [B,C,H,W]` 契约 `[S36]` `[S10]`。
  6. **自定义节点类**：按 `R16-02` 走禁用与二分。若 `--disable-all-custom-nodes` 起不来之后问题**依旧存在**，官方明确"不是自定义节点问题"，应转报 Core / 桌面端 / 前端仓库 `[S34]`。
  7. **导入工作流类**：红色 `Missing` 节点分两种——Core 节点缺失需更新 ComfyUI，自定义节点缺失需安装扩展 `[S08]`；类型/端口不符用 `/object_info` 核对 `[S27]`。
  8. **报告渠道**（官方给出）`[S34]`：Core → `Comfy-Org/ComfyUI` Issues；桌面应用 → `Comfy-Org/Comfy-Desktop` Issues；前端 → `Comfy-Org/ComfyUI_frontend` Issues；自定义节点 → 对应作者仓库。

- **工作流与 API 文件占位清单**：`deploy/R16-01-runbook.md`（状态：`模板待实机导出`）；`deploy/diagnostic-bundle.sh`（收集版本/日志/启动参数，同上）。

- **关键参数与调参边界**：所有启动参数需重启生效 `[S29]`；`--disable-all-custom-nodes` 只用于隔离排障 `[S29]`；`--cache-none` 每次全跑，不宜长期启用 `[S29]`。

- **成功验收标准**：每个故障都能归到"显存 / 精度 / 模型 / 自定义节点 / 合作节点 / 前端"之一；工单包含版本、日志、复现步骤与 OS；定位过程中每次只改一个变量 `[待实机核验]`。

- **常见失败与定位**：
  - 换了参数没变化：未重启，或动态 VRAM 使该参数无效 `[S29]`。
  - `--disable-all-custom-nodes` 后仍报错：不是插件问题，转 Core/前端排查 `[S34]`。
  - 预览缩略图消失：检查 `--offline` 的 CSP 与 `--preview-method` `[S29]`。
  - 无法远程登录：官方提示普通登录仅 localhost 有效，局域网/远程需在 `platform.comfy.org/login` 生成 API 密钥 `[S34]`。

- **成本与安全提醒**：排障期间用 `--disable-partner-nodes` 隔离付费节点，避免反复触发扣费 `[S29]` `[S24]`；诊断包可能包含提示词与路径，对外提交前按 `R04-02` 脱敏 `[S26]`。

- **参考资料**：`[S08]` `[S10]` `[S24]` `[S26]` `[S27]` `[S28]` `[S29]` `[S34]` `[S36]`。

---

### R16-02：插件冲突的"禁用 - 二分 - 修复"完整流程

- **目标**：在几十个自定义节点中定位问题包，并区分"前端扩展冲突"与"Python 依赖冲突"两类根因。

- **适用环境与版本基线**：`Desktop`（设置菜单启动禁用自定义节点）/ `手动安装`（命令）/ `Portable`（复制 `.bat` 加参数）；`comfy node bisect` 需 `comfy-cli` `[S30]` `[S34]`。

- **节点与能力来源分类**：`[Comfy Core 官方工具]`；ComfyUI-Manager 属社区工具 `[S38]`。

- **前置模型与许可来源**：不适用；插件依赖与许可按 `R02-04` 审计。

- **操作步骤与关键连线**：

  1. **先备份**：官方明确"开始之前请**创建备份**你的 `custom_nodes` 文件夹" `[S34]`；手动二分用 `custom_nodes_backup` / `custom_nodes_temp` 两个目录 `[S34]`。
  2. **禁用全部，确认归因** `[S34]`：
     ```bash
     # 手动安装 / Desktop
     python main.py --disable-all-custom-nodes
     # 便携版：复制 run_nvidia_gpu.bat 后追加参数
     .\python_embeded\python.exe -s ComfyUI\main.py --disable-all-custom-nodes --windows-standalone-build
     ```
     也可用 `--disable-all-custom-nodes --whitelist-custom-nodes ComfyUI-Manager` 只保留白名单插件 `[S29]`。
     - 问题消失 → 自定义节点导致，继续二分；
     - 问题仍在 → 不是自定义节点问题，转 `R16-01` 第 8 步 `[S34]`。
  3. **优先排查 A 类：含前端扩展的自定义节点**（官方说这类冲突最常见）`[S34]`：在设置菜单"扩展"里禁用所有第三方扩展 → 重启一次 → 若问题消失则在这些扩展里做二分；典型症状包括工作流无法执行、预览图丢失、UI 错位/白屏、连线失效、前后端无法通信。根因多为前端更新后插件未同步升级或作者停止维护。
  4. **再排查 B 类：常规节点的依赖问题** `[S34]`：典型症状为 `Failed to import`、安装缺失节点后仍显示丢失、ComfyUI 崩溃；根因包括缺额外 wheel、插件固定版本（如 `torch==2.4.1` 与另一插件 `torch>=2.4.2` 冲突）、网络导致依赖未装好。
  5. **二分执行** `[S30]` `[S34]`：
     - 自动化（推荐）：`comfy node bisect start` → 按提示测试当前启用集 → `comfy node bisect good` / `bad` → 重复至定位 → `comfy node bisect reset`；
     - 手动：把一半节点移到 `custom_nodes_temp` → 启动 `python main.py` → 问题仍在则缩小剩余一半、问题消失则移回一半 → 重复到单个包。
  6. **修复四选项**（官方）`[S34]`：更新节点（Manager 查更新）→ 找替代节点（Registry）→ 向作者报 Issue（附版本/日志/复现/OS）→ 不需要则移除并重启。
  7. **依赖冲突收尾**：按 `R16-04` 重装 `requirements.txt` 锁定版本，必要时单独回退某个插件依赖 `[S05]` `[S34]`。

- **工作流与 API 文件占位清单**：`deploy/R16-02-bisect-log.md`（状态：`模板待实机导出`）；`deploy/run_disable_custom_nodes.bat.example`（骨架来自 `[S34]`）。

- **关键参数与调参边界**：`--disable-all-custom-nodes` 与 `--whitelist-custom-nodes` 可组合 `[S29]`；`--disable-partner-nodes`（付费节点）与 `--disable-all-custom-nodes`（全部自定义节点）作用范围不同 `[S29]`；`--offline` 还带 CSP，排障时容易误判为"预览图丢失" `[S29]`。

- **成功验收标准**：定位到单个插件包；修复或移除后干净启动恢复正常；`custom_nodes_backup` 完好可回滚；二分日志记录了每轮启用集 `[待实机核验]`。

- **常见失败与定位**：
  - 白屏无法进入前端：跳过前端扩展排查，直接走通用二分 `[S34]`。
  - `Failed to import` 反复出现：依赖 wheel 缺失或版本冲突，按第 4、7 步处理 `[S34]`。
  - 二分后问题"时有时无"：可能混入缓存命中或付费节点网络波动，用 `--cache-none` 与 `--disable-partner-nodes` 隔离 `[S29]`。
  - 恢复备份后仍异常：备份不完整或 `custom_nodes` 外还有 `extra_model_paths.yaml` 指向的共享节点目录 `[S09]`。

- **成本与安全提醒**：本地免费；`--disable-all-custom-nodes` 会让生产工作流暂时不可用，排障窗口应选低峰期；第三方插件按 `R14-03` 的安全红线审计后再恢复 `[S32]` `[S33]`。

- **参考资料**：`[S05]` `[S09]` `[S29]` `[S30]` `[S32]` `[S33]` `[S34]` `[S38]`。

---

### R16-03：配置 ComfyUI Manager 安全等级与离线策略

- **目标**：把第三方节点的安装、联网与前端扩展纳入可控策略，避免 `weak` 模式或误把两个 `offline` 开关混为一谈。

- **适用环境与版本基线**：装有 ComfyUI-Manager 的 `Desktop` / `Portable` / `手动安装`；配置文件 `custom_nodes/ComfyUI-Manager/config.ini`；**Manager V3.38+ 把 UI/API 路径统一到 `/__manager/` 前缀** `[S33]`。

- **节点与能力来源分类**：`[Comfy Core 官方工具 / 规范]`；Manager 为社区工具 `[S38]`。

- **前置模型与许可来源**：不适用；模型下载 URL 与许可证按 `R02-04` 核查。

- **操作步骤与关键连线**：

  1. **设置安全等级**（官方 `manager/configuration` 页）`[S33]`：

     | `security_level` | 行为 |
     |---|---|
     | `strong` | 仅允许白名单内的规则 |
     | `normal` | **默认**；仅拦截列入 `downgrade_blacklist` 的高风险/可疑规则 |
     | `normal-` | 同 `normal`，但允许被列入黑名单的高风险/可疑规则 |
     | `weak` | 几乎不限制；**官方明确"不推荐，仅供测试"** |

  2. **设置网络模式与配套项** `[S33]`：`network_mode` 取 `public`（默认，联网）/ `private`（仅私网）/ `offline`（完全离线）；`always_lazy_install` 默认 `False`；`bypass_ssl` 默认 `False`；`downgrade_blacklist` 决定 `normal` 模式下特定规则是否放行。
  3. **区分两个 `offline`**：

     | 开关 | 归属 | 作用 |
     |---|---|---|
     | `network_mode = offline` | **Manager `config.ini`** | Manager 完全离线，不能安装/更新节点 `[S33]` |
     | `--offline` | **ComfyUI `main.py` 启动参数** | 给前端加 CSP、同时禁用付费 Partner 节点 `[S29]` |
     | `--disable-partner-nodes` | 启动参数 | 只禁付费节点，前端其它联网不变 `[S29]` |

     三者不互相替代；排障时"预览/缩略图消失"优先查 `--offline` `[S29]`。
  4. **容器与反代**：Manager V3.38+ 的 `/__manager/` 前缀需在反向代理放行；Docker 镜像可设 `COMFYUI_MANAGER_SECURITY_LEVEL`、`GITHUB_ENDPOINT`、`HF_ENDPOINT` 等环境变量 `[S33]`，与 `R11-04` 的鉴权反代一并配置。
  5. **与发布规范联动**：安装第三方包前按 `R14-03` 检查 `eval` / 运行时 `pip install` / 代码混淆等红线 `[S32]`；发现可疑包按 `R16-02` 隔离并走 `security_level=strong`。

- **工作流与 API 文件占位清单**：`deploy/manager-config.ini.example`（状态：`模板待实机导出`，字段来自 `[S33]`）；`deploy/reverse-proxy.conf.example`（见 `R11-04`）。

- **关键参数与调参边界**：`security_level` 与 `network_mode` 是 **Manager 配置**，不是 `main.py` 参数 `[S33]` `[S29]`；`weak` 仅测试用 `[S33]`；改 `config.ini` 后需按 Manager 提示重启/生效 `[待实机核验]`。

- **成功验收标准**：生产环境 `security_level` 为 `normal` 或 `strong`；第三方安装动作可被审计；反代能访问 `/__manager/`；`--offline` 与 Manager 离线模式被分别理解 `[待实机核验]`。

- **常见失败与定位**：
  - Manager API 返回 404：V3.38+ 路径改为 `/__manager/`，反代规则未同步 `[S33]`。
  - 禁止安装后仍联网：改的是 `--offline`（前端 CSP），未改 Manager 的 `network_mode` `[S33]` `[S29]`。
  - 加了离线模式后预览图消失：实际是 `--offline` 的 CSP，而非 Manager `[S29]`。
  - 高风险节点仍被安装：`security_level` 被设成了 `weak` 或 `normal-` `[S33]`。

- **成本与安全提醒**：本地免费；`weak` 模式会显著扩大供应链风险 `[S33]`；付费节点另用 `--disable-partner-nodes` 控制扣费 `[S29]` `[S24]`。

- **参考资料**：`[S24]` `[S29]` `[S32]` `[S33]` `[S38]`。

---

### R16-04：依赖、前端包与版本治理（Stable / Master、快照与回滚）

- **目标**：让"更新后功能缺失"可预防、可回滚，理解 `git pull` 之外的依赖同步义务。

- **适用环境与版本基线**：`Desktop`（稳定版/Master 通道）/ `Portable`（脚本）/ `手动安装`（git 通道）；核心依赖由 `requirements.txt` 锁定 `[S05]`。

- **节点与能力来源分类**：`[Comfy Core]`；`comfy-cli` 与 Manager 为辅助工具 `[S30]` `[S38]`。

- **前置模型与许可来源**：不适用；模型目录与共享配置见 `R02-01`。

- **操作步骤与关键连线**：

  1. **理解两条通道** `[S05]`：桌面端默认跟踪**稳定版**（更新节奏更保守），可切 `Latest on GitHub`；Portable 默认跟踪最新提交、`update_comfyui_stable.bat` 可切稳定版；手动安装用 `git checkout` 自行切换 tag 与 `master`。新模板/新节点常常只在最新版可用 `[S05]` `[S18]` `[S21]`。
  2. **标准升级三步**（缺一不可）`[S05]`：
     ```bash
     git pull
     pip install -r requirements.txt      # 同步前端/模板/文档等依赖包
     # 重启 ComfyUI
     ```
     `requirements.txt` 锁定 `comfyui-frontend-package`、`comfyui-workflow-templates`、`comfyui-embedded-docs` 等；官方明确建议**按文件指定版本安装，不要单独升级到最新版** `[S05]`。
  3. **更新前快照**：备份 `custom_nodes/`、`extra_model_paths.yaml`（或 Desktop 的 `extra_models_config.yaml`）、`user/`、`output/` 配置与启动脚本；记录 `git rev-parse HEAD`、`pip freeze`、`python main.py --help` 输出 `[S05]` `[S29]` `[S34]`。
  4. **便携版脚本风险** `[S05]`：日常只用 `update\update_comfyui.bat`；**`update_comfyui_and_python_dependencies.bat` 会重装 PyTorch 与全部依赖**，可能覆盖手动配置、破坏自定义节点，执行前必须整体备份；切稳定版用 `update_comfyui_stable.bat`。NVIDIA 包在 cu130 与 cu126 之间混装 wheel 会导致 GPU 无法启动 `[S05]`。
  5. **回滚路径**：`git checkout <上一版本 tag 或 commit>` → 重装 `requirements.txt` → 恢复快照 → 重启；**不要**用覆盖式升级脚本回滚 `[S05]` `[待实机核验]`。按 `R16-02` 的 `comfy node bisect` 定位是否由某插件随更新失配 `[S30]`。
  6. **典型症状定位** `[S05]` `[S08]`：
     - 日志 `Falling back to the default frontend.` → 核心依赖安装失败回退旧版，检查网络、权限、镜像源；
     - 新模板/新节点找不到 → 只 `git pull` 未同步依赖，或停在稳定版通道；
     - 自定义节点集体失效 → 插件与前端/后端版本不同步，按 `R16-02` 处理；
     - 工作流报 Missing 节点 → 区分 Core 节点缺失与扩展缺失 `[S08]`。
  7. **CI/多实例一致性**：把 `requirements.lock.txt`、`startup.sh`、模型哈希写入 `R08-04` 的归档包；用 `comfy --json discover` 让脚本适配 CLI 命令树变化 `[S30]`。

- **工作流与 API 文件占位清单**：`deploy/requirements.lock.txt`（状态：`待实机导出`）；`deploy/upgrade-runbook.md`、`deploy/rollback.sh.example`（状态：`模板待实机导出`）。

- **关键参数与调参边界**：`requirements.txt` 是**版本契约**，不是建议清单 `[S05]`；稳定版通道会滞后于新模板 `[S05]`；启动参数变更后需重启 `[S29]`。

- **成功验收标准**：升级后 `pip list` 中前端/模板/文档包版本与 `requirements.txt` 一致；无 `Falling back to the default frontend.`；回滚演练能在快照基础上恢复到上一版本并跑通基线工作流 `[待实机核验]`。

- **常见失败与定位**：
  - 更新后模板消失：未重装依赖或仍在稳定版通道 `[S05]`。
  - GPU 起不来（便携版）：混装 cu130/cu126 依赖，按第 4 步重装匹配 wheel `[S05]`。
  - 自定义节点崩溃：插件未同步升级，按 `R16-02` 二分 `[S34]`。
  - 回滚后仍异常：快照缺 `extra_model_paths.yaml` 或 Desktop 的 `extra_models_config.yaml` `[S09]`。

- **成本与安全提醒**：本地免费；**升级/回滚前应停止对外服务**，避免 `--listen` 暴露的未鉴权端口在维护窗口被调用 `[自托管文档]`；付费节点用 `--disable-partner-nodes` 隔离 `[S29]` `[S24]`。

- **参考资料**：`[S05]` `[S08]` `[S09]` `[S18]` `[S21]` `[S24]` `[S29]` `[S30]` `[S34]` `[S38]` `[自托管文档]`。
