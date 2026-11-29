# C14 节点包工程化、安全红线与 Registry 发布

> **优先级**：`P1` ｜ **前置知识**：`C11`、`C13` ｜ **对应大纲**：[OUTLINE.md](../OUTLINE.md) `C14`
> **资料核验基准**：2026-11-25（Asia/Shanghai）。`pyproject.toml` 字段、发布命令与安全标准均对照 `[S30]` `[S32]` `[S33]` `[S37]` 及官方 `registry/specifications`、`registry/publishing`、`registry/standards`、`manager/configuration` 页当前正文复核。
> **重要校正**：大纲把 `SECURITY.md` 列为发布必备项；2026-11-25 复核的官方 `specifications` / `publishing` 两页**均未将其列为必填元数据**，只要求许可证合规与安全标准，本文按原文收录并标 `[待实机核验]`。
> **两页口径冲突**：`registry/publishing` 页写 `Icon` "最大 800x400px"，`registry/specifications` 页写"400x400 正方形"，二者不一致，见 `R14-01`。

## 本章目标

把一个本地能跑的 V3 节点做成可分发、可回滚、可自动发布的合规包：声明完整元数据、内嵌官方模板工作流、在 CI 里发布，并用 Manager 的安全等级管控第三方包。

## 本章 Recipe 导航

| ID | 解决的问题 | 能力来源 | 主要资料 |
|---|---|---|---|
| `R14-01` | 包怎么声明才能通过 Registry 校验 | `[Comfy Core 官方工具]` | `S30` Registry 规范页 |
| `R14-02` | 随包内嵌模板工作流 | `[Comfy Core 官方工具]` | `S10` `S37` |
| `R14-03` | 第三方节点的安全红线与自动发布 | `[Comfy Core 官方工具 / 规范]` | `S32` `S33` `S38` |

---

### R14-01：`pyproject.toml` 可发布性清单与版本治理

- **目标**：一次性写对 `[project]` 与 `[tool.comfy]` 字段，避免发布被 Registry 拒绝后再返工。

- **适用环境与版本基线**：`手动安装` / `Portable` / `Desktop`；`pip install comfy-cli` 并使用 `comfy node init` 或 `comfy node scaffold` `[S30]` `[S31]`；CLI 解析的是 **`pyproject.toml`**，旧版 `comfy-config.json` 正被迁移取代 `[S32]`。

- **节点与能力来源分类**：`[Comfy Core 官方工具]`。

- **前置模型与许可来源**：不适用（本 Recipe 不涉及模型权重）；**许可证文件是发布校验项** `[S32]`。

- **操作步骤与关键连线**：

  1. **生成并逐项核对**：`comfy node init` 会提示 Publisher ID、节点显示名、描述、版本、许可证与依赖 `[S30]`。官方 `specifications` 页给出的字段表 `[S32]`：

     | 字段 | 要求 |
     |---|---|
     | `[project].name` | 以字母/数字开头，仅字母数字、`-`、`_`、`.`；`_` 与 `.` 会归一为 `-` 并检查冲突 |
     | `[project].version` | 必须是 **PEP 440 语义化版本**；`Project-Version` 仅作发布阶段可选覆盖 |
     | `[project].requires-python` | 必须存在 |
     | `[project].dependencies` | 存在时须为合法依赖字符串列表 |
     | `[project].license` | 字符串、表或文件引用；使用 `license-files` 时对应文件必须存在 |
     | `[project].urls.{Repository, Documentation, Bug Tracker}` | 可选，但校验 URL 合法性 |
     | `[tool.comfy].PublisherId` | 必填；须与 Publisher 页面一致 |
     | `[tool.comfy].DisplayName` | 必填 |
     | `[tool.comfy].Icon` | 可选，`publishing` 页写"最大 800x400px"，`specifications` 页写"400x400 正方形"——**两页口径冲突，按平台当前校验器实测** `[待实机核验]` |
     | `[tool.comfy].includes` | 可选，额外包含文件/目录；默认排除见 `.comfyignore` |
     | `[tool.comfy].banner` / `.web` | 可选，用于商店展示与自定义前端 |
     | `[tool.comfy].models` | 可选，声明包所需模型资产 |

  2. **包名与版本**：`name` 与 `version` 组合在 Registry 上唯一，重复发布会失败；按语义化版本递增，回滚用新版本号而非覆盖旧版 `[S32]` `[R16-04]`。
  3. **`.comfyignore`**：官方说明默认排除权重文件（`*.safetensors`、`*.ckpt`）、`*.pth`、`.git/`、`.github/` 等；需要显式用 `includes` 放行 `[S32]`。
  4. **`README.md` 与 `LICENSE`**：作为商店展示与合规依据一并提交 `[S32]`；**`SECURITY.md` 未在官方两页的必填清单中**，但作为安全披露实践建议保留 `[待实机核验]` `[WRITING_GUIDE.md]`。
  5. **本地预检**：`comfy node init` 生成的 `pyproject.toml` 可用 `comfy --json discover` 查 CLI 校验错误码 `[S30]`；发布前再用 `comfy node publish` 的 `--dry-run`（若当前 CLI 版本提供）`[待实机核验]` `[S30]`。

- **工作流与 API 文件占位清单**：`custom_nodes/<publisher>/<node>/pyproject.toml`（状态：`模板待实机导出`，字段来自 `[S32]`）；`.comfyignore`、`LICENSE`、`README.md`（同上）。

- **关键参数与调参边界**：`PublisherId` 是**身份字段**，改错等于另一个发布者 `[S32]`；`version` 只增不覆盖 `[S32]`；`license` 与实际代码许可必须一致 `[S32]` `[R02-04]`。

- **成功验收标准**：`pyproject.toml` 通过 Registry 校验；许可证文件存在且与实际代码一致；版本号在 Registry 上唯一；`.comfyignore` 未误排除必需文件 `[待实机核验]`。

- **常见失败与定位**：
  - 发布被拒"invalid version"：不是 PEP 440 语义化版本 `[S32]`。
  - `PublisherId mismatch`：与 Publisher 页面登记不一致 `[S32]`。
  - 缺少权重/前端资源：被 `.comfyignore` 默认排除，用 `includes` 放行 `[S32]`。
  - 旧包元数据读不到：仍用 `comfy-config.json`，迁移到 `pyproject.toml` `[S32]`。

- **成本与安全提醒**：发布到公共 Registry 免费，但**代码一旦公开即等于对外承诺**；GPL/AGPL 组件与依赖必须按 `R02-04` 核对 `[S36]` `[S39]`。密钥只放 CI secrets `[S32]`。

- **参考资料**：`[S30]` `[S31]` `[S32]` `[S36]` `[S39]` `[WRITING_GUIDE.md]`。

---

### R14-02：随包内嵌 `example_workflows` 模板工作流与自动注册验证

- **目标**：让用户安装节点包后能在模板库直接找到可运行的示例，并用 `properties.models` 自动补齐缺失模型。

- **适用环境与版本基线**：全形态通用；模板包 `comfyui-workflow-templates` 为 MIT `[S37]`，随 `requirements.txt` 锁定版本 `[S05]`；ComfyUI 官方模板仓库 `Comfy-Org/workflow_templates` 用 `properties.models` 标注所需模型 `[S10]`。

- **节点与能力来源分类**：`[Comfy Core 官方工具]`；官方模板仓库 `[MIT]` `[S37]`。

- **前置模型与许可来源**：模板中引用的模型需在 `properties.models` 里给出 `name` / `url` / `directory`，由前端按 `R02-03` 提示下载 `[S10]`；**包内不应内嵌大体积权重**（默认被 `.comfyignore` 排除）`[S32]`。

- **操作步骤与关键连线**：

  1. **准备模板文件**：从 ComfyUI 前端把跑通的工作流 `文件 → 保存`，得到 UI 工作流 JSON（不是 API 格式 `[S25]`）；**不要手写复杂节点图 JSON** `[WRITING_GUIDE.md]`。
  2. **补模型元数据**：按官方模板仓库的做法，在节点的 `properties` 内嵌 `models` 数组，每项含 `name`（文件名）、`url`（HF/Civitai 可直链）、`directory`（应放入的 `models/` 子目录）`[S10]`；前端缺失检测只查**一级目录下同名文件** `[S10]`。
  3. **放入包内约定目录**：把模板放进节点包的示例工作流目录（社区惯例为 `example_workflows/`）；本书**不宣称"自动注册"的确切机制**——官方 `specifications` / `publishing` 页未给出该字段，具体由 `includes` 与当前 Registry/前端行为决定 `[待实机核验]` `[S32]`。必要时用 `[tool.comfy].includes` 显式包含该目录 `[S32]`。
  4. **验证链路**：安装节点包 → 重启 ComfyUI → `工作流 → 浏览工作流模板` 中能搜到 → 加载后 `Setup required → Missing Models` 能按 `properties.models` 列出并下载 → 运行无 Missing 节点 `[S10]` `[S08]`。
  5. **许可留痕**：模板仓库为 MIT `[S37]`，但模板引用的**模型各有独立许可证**，按 `R02-04` 逐个记录 `[S35]`。

- **工作流与 API 文件占位清单**：`custom_nodes/<publisher>/<node>/example_workflows/demo.json`（状态：`待实机导出`，必须由 ComfyUI 前端保存生成）；`workflows/R14-02.api.json`（可选，用于无头验证）。

- **关键参数与调参边界**：`properties.models[].directory` 决定下载落点，写错会一直报缺失 `[S10]`；`url` 必须为 HF/Civitai 可直链且格式为 `.safetensors` / `.sft` 等安全格式 `[S10]`。

- **成功验收标准**：安装后模板库能搜到该模板；缺失模型清单与 `properties.models` 完全一致；模板运行不报 Missing 节点；导出 API 格式后仍可被 `/prompt` 接受 `[待实机核验]`。

- **常见失败与定位**：
  - 模板库搜不到：`includes` 未包含示例目录、模板包未同步，或当前版本注册机制不同 `[S32]` `[S05]` `[待实机核验]`。
  - 模型一直判缺失：放在二级子目录或文件名与 `name` 不一致 `[S10]`。
  - 没有下载按钮：`url` 不是 HF/Civitai、格式不安全、或未标 `directory` `[S10]`。
  - 模板导入报 Missing 节点：包依赖未随节点安装，按 `R16-02` 排查 `[S08]` `[S34]`。

- **成本与安全提醒**：本地免费；模板 JSON 会包含提示词与模型名，对外发布前按 `R04-02` 脱敏 `[S26]`；不要通过 `url` 指向不可信来源的权重 `[S09]`。

- **参考资料**：`[S05]` `[S08]` `[S09]` `[S10]` `[S25]` `[S26]` `[S32]` `[S34]` `[S35]` `[S37]` `[WRITING_GUIDE.md]`。

---

### R14-03：第三方节点安全红线（禁止运行时安装与混淆代码）与 CI 自动发布

- **目标**：在引入第三方节点与自建发布流水线时，把"代码执行、运行时联网、依赖篡改"三类风险挡在门外。

- **适用环境与版本基线**：全形态通用；ComfyUI Manager 的 `config.ini` 位于 `custom_nodes/ComfyUI-Manager/config.ini`，V3.38+ 改用 `/__manager/` 路径前缀 `[S33]`；Registry 安全标准页见 `[S32]`。

- **节点与能力来源分类**：`[Comfy Core 官方工具 / 规范]`；ComfyUI-Manager 为社区工具 `[S38]`。

- **前置模型与许可来源**：不适用；但节点声明的 `models` 与下载 URL 需按 `R02-04` 审计 `[S32]`。

- **操作步骤与关键连线**：

  1. **Registry 安全标准（官方原文要点）** `[S32]`：
     - 节点代码**不得**使用 `eval()` / `exec()` 执行动态代码；
     - **不得**在节点运行时调用 `subprocess` 执行 `pip install`——依赖应在 `pyproject.toml` 声明并在安装阶段解决；
     - **不得**提交混淆/难以审计的代码；
     - 运行时下载仅限模型等资产且透明可追溯，不得夹带可执行代码；
     - 遵守基本标准（社区价值、兼容性、法律合规、质量、命名/分叉规范）。
     
     官方页面还给出分叉与命名指南（避免与已有节点重名、保留原作者署名）`[S32]`。
  2. **用 Manager 的安全等级管控** `[S33]`：

     | `security_level` | 行为 |
     |---|---|
     | `strong` | 仅允许白名单内的规则 |
     | `normal` | **默认**；仅拦截列入 `downgrade_blacklist` 的高风险/可疑规则 |
     | `normal-` | 与 `normal` 相同，但允许被列入黑名单的高风险/可疑规则 |
     | `weak` | 几乎不限制；**官方明确"不推荐，仅供测试"** |

     另有 `network_mode`：`public`（默认，联网）、`private`（仅私网）、`offline`（完全离线）；`always_lazy_install`（默认 `False`）；`bypass_ssl`（默认 `False`）；`downgrade_blacklist` 影响 `normal` 模式下特定规则是否放行 `[S33]`。
  3. **容器/镜像注意事项**：Manager V3.38+ 把 UI 与 API 路径统一到 `/__manager/`，反代需放行；Docker 镜像可设 `COMFYUI_MANAGER_SECURITY_LEVEL`、`GITHUB_ENDPOINT`、`HF_ENDPOINT` 等环境变量 `[S33]` `[S29]`。
  4. **CI 自动发布**：官方 `publishing` 页给出 GitHub Action 方式——在 Publisher 页面启用自动发布并生成 `REGISTRY_ACCESS_TOKEN`，写入仓库 secrets；Action 用 `Comfy-Org/publish-node-action` 打 zip 并发布，也可本地 `comfy node publish` 后逐步填写 Publisher ID / token `[S32]`。**密钥只放 secrets，绝不提交到仓库** `[S32]`。
  5. **可回滚与排障**：按 `R16-04` 做版本快照与回滚；用 `--disable-all-custom-nodes` 与二分法定位插件冲突 `[S34]`；用 `comfy node bisect` 定位是哪个自定义节点引入故障 `[S30]`。

- **工作流与 API 文件占位清单**：`.github/workflows/publish.yml`（状态：`模板待实机导出`，骨架来自 `[S32]`）；`deploy/manager-config.ini.example`（字段来自 `[S33]`）；`compliance/node-audit.csv`。

- **关键参数与调参边界**：`security_level` 与 `network_mode` 是 **Manager 配置**，不是 `main.py` 启动参数 `[S33]` `[S29]`；`weak` 仅用于测试 `[S33]`；`offline` 会同时影响 Manager 的联网能力，与 ComfyUI 的 `--offline`（CSP + 禁付费节点）不是同一开关 `[S33]` `[S29]`。

- **成功验收标准**：CI 在打 tag 后成功发布新版本且 Registry 上版本唯一；插件审计表中无 `eval` / 运行时 `pip install` / 混淆代码；`security_level` 保持 `normal` 或 `strong`；回滚演练可恢复到上一版本 `[待实机核验]`。

- **常见失败与定位**：
  - 发布 `403`：`REGISTRY_ACCESS_TOKEN` 缺失或 Publisher ID 不匹配 `[S32]`。
  - 安装依赖在运行时才发生：违反 Registry 安全标准，改在 `pyproject.toml` 声明 `[S32]`。
  - Manager API `404`：V3.38+ 路径改为 `/__manager/`，反代规则需同步 `[S33]`。
  - 更新后插件集体失效：依赖冲突，按 `R16-02` 二分定位 `[S34]` `[S38]`。
  - 混淆代码被平台拒绝：按第 1 步整改 `[S32]`。

- **成本与安全提醒**：发布免费；**第三方节点是可执行 Python 代码**，安装前审计依赖、网络行为与许可 `[S32]` `[R02-04]`；生产环境保持 `security_level=normal` 以上、`network_mode` 按最小权限设置 `[S33]`；付费 Partner 节点另用 `--disable-partner-nodes` 隔离 `[S29]` `[S24]`。

- **参考资料**：`[S24]` `[S29]` `[S30]` `[S32]` `[S33]` `[S34]` `[S38]`。
