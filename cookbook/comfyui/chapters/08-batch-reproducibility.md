# C08 批处理生成、参数网格与实验复现

> **优先级**：`P1` ｜ **前置知识**：`C04`、`C05` ｜ **对应大纲**：[OUTLINE.md](../OUTLINE.md) `C08`
> **资料核验基准**：2026-11-25（Asia/Shanghai）。批次数量、`batch_size`、列表/循环节点、XY 网格节点、`manifest.json` 脚本与并发上限均对照 `[S16]` `[S25]` `[S26]` 当前正文复核。
> **约定**：沿用 [`C01` 章首的全书统一约定](01-setup-hardware.md#全书统一约定阅读约定)。

## 本章目标

把"抽卡"变成可对比、可追溯的批量实验：理解六种批处理方式的差别，分清列表是**按位置配对**（不是笛卡尔积），并用 API 脚本 + `manifest.json` 让数周后的结果仍可复现。

## 本章 Recipe 导航

| ID | 解决的问题 | 能力来源 | 主要资料 |
|---|---|---|---|
| `R08-01` | 队列批次 vs 张量批次的显存权衡 | `[Comfy Core]` | `S16` |
| `R08-02` | 批量提示词/输入图目录遍历 | `[Comfy Core]` + `[社区自定义节点: ComfyUI-basic_data_handling，可选]` | `S16` |
| `R08-03` | 单变量控制实验的 XY 网格 | `[Comfy Core]` + `[社区自定义节点: ComfyUI_Fill-Nodes，可选]` | `S16` |
| `R08-04` | 数周后还能复现的归档包 | `[Comfy Core / 工程规范]` | `S16` `S25` `S26` |

---

### R08-01：UI 队列批次（Queue Batch）与张量 `batch_size` 显存权衡

- **目标**：区分"多次排队"与"一次并行采样"，按显存与任务类型选对批处理方式。

- **适用环境与版本基线**：全形态通用；`批次数量` 控件位于运行栏 **运行** 按钮旁 `[S16]`。云端并发受套餐限制（见 `R08-04`）`[S16]`。

- **节点与能力来源分类**：`[Comfy Core]`。

- **前置模型与许可来源**：沿用 `R05-01` 的 SD 1.5 checkpoint（`models/checkpoints/`）`[S07]`；本 Recipe 不新增权重。

- **操作步骤与关键连线**：

  1. **方式 A：批次数量（Queue Batch）**：把 `KSampler` 种子的 `control after generate` 设为 `randomize` 或 `increment`，设置运行栏的**批次数量**，点 **运行**；每次入队都会获得下一个种子 `[S16]`。官方明确 `control after generate` 适用于任何支持它的数字控件，若全部为 `fixed`，每次入队结果完全相同 `[S16]`。
  2. **方式 B：张量 `batch_size`**：在 `Empty Latent Image.batch_size` 设为图像数量（官方示例 `4`），`KSampler` 会**在一次处理中**把它们一起去噪，每张图获得不同噪波，`Save Image` 保存全部 `[S16]`。
  3. **对比表**：

     | 维度 | 批次数量 | `batch_size` |
     |---|---|---|
     | 执行方式 | N 次独立入队 | 1 次采样并行处理 N 个 latent |
     | 显存 | 单次峰值较低，可排队 | **更高**：所有图像同时采样 `[S16]` |
     | 变量 | 种子或任何设为 increment/randomize 的控件 | 每个 latent 的噪波不同 `[S16]` |
     | 适用 | 大批量、显存紧张、需要逐个检查 | 小幅变体、显存充足 |

  4. **固定种子复现**：官方给出用 `PrimitiveInt` + `Create List` 把指定种子列表接到 `KSampler.seed`，`KSampler` 会为每个种子运行一次 `[S16]`（详见 `R08-02`）。
  5. **显存纪律**：`batch_size` 增大导致 OOM 时降回 1 并改用批次数量；显存参数边界见 `C15` `[S29]`。

- **工作流与 API 文件占位清单**：`workflows/R08-01.json`（来源：`R05-01` 基线工作流另存）；`workflows/R08-01.api.json`。

- **关键参数与调参边界**：官方示例中 `batch_size = 4` 只是演示值 `[S16]`；本书不给出"最佳 batch_size"，**具体上限取决于显存** `[待实机核验]`。

- **成功验收标准**：批次数量为 N 时队列出现 N 个任务；`batch_size = 4` 时一次运行产出 4 张不同噪波图像；OOM 可通过降 `batch_size` 恢复 `[待实机核验]`。

- **常见失败与定位**：
  - 每次都出同一张图：`control after generate` 全为 `fixed` `[S16]`。
  - `batch_size` 一大就 OOM：符合官方"更大批次占用更多显存"的说明，改方式 A `[S16]` `[S29]`。
  - 只保存了一张图：`Save Image` 未接在批处理输出链末端，或列表被折叠。

- **成本与安全提醒**：本地 `[Comfy Core]` 免费；在 Cloud 上批量运行会按 GPU 时间消耗积分且受套餐并发限制 `[S16]` `[S06]`。固定种子会让结果可复现，也意味着输出元数据里的 `seed` 可被他人还原 `[S26]`。

- **参考资料**：`[S06]` `[S07]` `[S16]` `[S26]` `[S29]`。

---

### R08-02：使用列表与 `Start Loop` / `End Loop` 遍历提示词与输入图

- **目标**：在画布内批量读取提示词/参数（并延伸到输入图目录），理解列表配对语义，避免误以为会自动做笛卡尔积。

- **适用环境与版本基线**：全形态通用；`Create List`、`Start Loop`、`End Loop`、`Make Image Grid` 为较新 Core 节点，找不到时按 `S05` 更新 ComfyUI `[S16]`；`splitlines (from data list)` 来自社区包 `ComfyUI-basic_data_handling` `[S16]`。

- **节点与能力来源分类**：`[Comfy Core]` + `[社区自定义节点: StableLlama/ComfyUI-basic_data_handling]`（仅"每行一个提示词"方案，可选）。

- **前置模型与许可来源**：沿用 `R05-01` 基线；输入图片放 `ComfyUI/input/`，许可/隐私按 `R02-04` 处理 `[S26]`。

- **操作步骤与关键连线**：

  1. **提示词列表（少量）**：为每个提示词添加 `Text (Multiline)`（`PrimitiveStringMultiline`）节点 → 用 `Create List` 合并 → 把 `list` 接到正向 `CLIP Text Encode.text` → 运行，每个提示词独立编码与采样 `[S16]`。
  2. **提示词列表（大量）**：一个 `Text (Multiline)` 内每行写一个提示词 → `splitlines (from data list)` 的 `string` 输入 → **关闭 `keepends`**（否则换行符进入提示词）→ 输出接 `CLIP Text Encode.text`；空行会变成空提示词，需先删除 `[S16]`。
  3. **任意设置列表**：为每个值添加 `PrimitiveFloat` / `PrimitiveInt`，`Create List` 合并后把连线拖到 `KSampler.cfg` 等控件上；`steps`、`denoise`、图像尺寸、LoRA 强度同理 `[S16]`。下拉框（`sampler_name` / `scheduler` / 模型文件）**不能直接由文本列表驱动**，需复制多份 `KSampler` + `VAE Decode` 或用 `R08-03` 的 XY 节点 `[S16]`。
  4. **关键语义：列表按位置配对** `[S16]`：当节点收到多个列表时，ComfyUI 按位置一一对应（第 1 项对第 1 项），**较短列表的最后一项会重复**，且**不会生成所有组合**；三个提示词 + 三个种子 = 3 张图，不是 9 张。要交叉必须走网格或脚本。
  5. **循环**：`Start Loop` 三种模式 `[S16]`：

     | 模式 | 迭代次数 |
     |---|---|
     | `simple` | 执行 `num_iterations` 次，`iteration_index` 从 0 开始 |
     | `For` | 从 `start_iteration_index` 到（不含）`max_iteration`，步长 `step` |
     | `List` | 对连接的 `list` 每项执行一次，当前项由 `list_item` 输出 |

     把 `list` 接 `Start Loop.list`、`list_item` 接 `KSampler.cfg`，`VAE Decode.IMAGE` 接 `End Loop.output_value` 并**开启 `accumulate`**（否则只返回最后一次迭代），`End Loop.outputs` → `Make Image Grid` → `Save Image` `[S16]`。循环还能通过 `End Loop.next_iteration_value` / `Start Loop.current_iteration_value` 在迭代间传值，以及用 `parent_iteration` 嵌套 `[S16]`。
  6. **输入图目录**：把目录内文件整理成列表再接入 `Load Image` 一类节点的路径输入；**具体节点与端口名、目录遍历能力以本机模板/节点库为准** `[待实机核验]`，本书不手写复杂图 JSON。

- **工作流与 API 文件占位清单**：`workflows/R08-02.json`（来源：官方批处理教程工作流 PNG 或按上述连线自建，状态：`待实机导出`）；`workflows/R08-02.api.json`。

- **关键参数与调参边界**：`keepends` 必须关闭 `[S16]`；`End Loop.accumulate` 必须开启才能拿到全部迭代 `[S16]`；多个列表**不是**笛卡尔积 `[S16]`。

- **成功验收标准**：N 个提示词产出 N 张图；开启 `accumulate` 后 `Make Image Grid` 收到全部迭代图像；短列表配对行为与官方说明一致 `[待实机核验]`。

- **常见失败与定位**：
  - 只出最后一张图：`End Loop.accumulate` 未开启 `[S16]`。
  - 提示词里混入换行符：`keepends` 未关闭 `[S16]`。
  - 期待 3×3=9 张却只出 3 张：列表按位置配对，改用 `R08-03` / `R08-04` `[S16]`。
  - 找不到 `Start Loop`：Core 版本过旧，按 `S05` 更新 `[S16]`。
  - 下拉框接不上列表：类型不符，按第 3 步处理 `[S16]`。

- **成本与安全提醒**：本地免费（社区 `splitlines` 包需自审 `[R02-04]`）；批量输入图可能含个人信息，输出元数据按 `R04-02` 脱敏 `[S26]`。

- **参考资料**：`[S05]` `[S08]` `[S16]` `[S26]`。

---

### R08-03：XY 参数设置网格对比不同模型、CFG 与采样器

- **目标**：在固定提示词、模型与种子的条件下做单变量控制实验，产出带标签的拼图对照表。

- **适用环境与版本基线**：全形态通用；`FL KSampler XYZ Plot` 来自社区包 `ComfyUI_Fill-Nodes`，`Make Image Grid` / `TextOverlay` 为 Core 内置 `[S16]`；也可不自建，直接用 Comfy Hub 的 **Grid** 标签页（在 Cloud 上运行前会显示图像数量与费用）`[S16]`。

- **节点与能力来源分类**：`[Comfy Core]`（ImageGrid / TextOverlay）+ `[社区自定义节点: filliptm/ComfyUI_Fill-Nodes]`（XY Plot，可选）；Comfy Hub Grid 属 `[Comfy Cloud 付费资源]`。

- **前置模型与许可来源**：沿用 `R05-01` 基线；官方教程示例网格使用 `sd_xl_base_1.0.safetensors`（`models/checkpoints/`）`[S16]`，许可按上游模型卡核对 `[S35]`。

- **操作步骤与关键连线**：

  1. **固定对照条件**：官方明确"设置网格保持提示词、模型和种子不变，只改变采样器设置；若使用随机种子，每个单元格还会得到不同构图，就无法判断变化来自设置还是噪波" `[S16]`。
  2. **四个主要 `KSampler` 设置的官方定性说明** `[S16]`：

     | 设置 | 官方说明 |
     |---|---|
     | `cfg` | 模型遵循提示词的严格程度；低值松散柔和，高值饱和且过度锐化 |
     | `steps` | 降噪步数；更多步数在一定程度上增加细节，之后只增加时间 |
     | `sampler_name` | 每步去除噪波的算法（`euler`、`dpmpp_2m` 等） |
     | `scheduler` | 噪波水平如何逐步下降（`normal`、`karras`、`simple` 等） |

  3. **组合爆炸预警**：官方举例 `4 个 CFG × 3 个 steps × 3 个 sampler × 2 个 scheduler = 72 张图像`，建议先从一两个设置开始再缩小范围 `[S16]`。
  4. **用 XY Plot 节点**：以 `FL KSampler XYZ Plot` 替换 `KSampler`，接 `model` / `positive` / `negative` / `latent_image` / `vae`；把 `x_axis` / `y_axis` 设为 `steps`、`cfg`、`denoise`、`sampler_name`、`scheduler` 中的两项；`x_values` / `y_values` 用逗号分隔（官方示例 `euler,dpmpp_2m` 与 `4,8`）；`z_axis` / `z_values` 交叉第三项，`z_stack_mode` 决定排布；`IMAGE` → `Save Image` `[S16]`。
  5. **自行排布网格**：`Make Image Grid` 的 `columns` 设为水平轴数值个数，`cell_width` / `cell_height` 缩放每格，`padding` 控制间距；在 `VAE Decode` 与 `Make Image Grid` 之间插入 `TextOverlay`，用 `Text` 节点 + `Create List` 构造 `CFG 3` / `CFG 6` / `CFG 9` 之类标签列表接其 `text` 输入——"由于图像和标签都是列表，每张图像都会获得同一位置的标签" `[S16]`。
  6. **更广的交叉**（提示词 × 种子、LoRA 强度 × CFG）：官方建议用嵌套循环或脚本，见 `R08-04` `[S16]`。

- **工作流与 API 文件占位清单**：`workflows/R08-03.json`（来源：官方设置网格教程工作流 PNG 拖入后保存 `[S16]`）；`workflows/R08-03.api.json`；`batch/grid.png`（状态：`待实机导出`）。

- **关键参数与调参边界**：`columns` 应等于水平轴取值个数 `[S16]`；网格必须固定 `seed`。官方给出的 `4/3/3/2 = 72` 是**组合数示例**，不是推荐配置 `[S16]`，本书不推荐具体 CFG/steps 最佳值 `[待实机核验]`。

- **成功验收标准**：拼图行列与轴设置一一对应、每格带标签；仅改变目标设置时其它单元格结果可复现；组合数与 `itertools.product` 计算一致 `[待实机核验]`。

- **常见失败与定位**：
  - 无法判断差异来源：种子未固定，按第 1 步修正 `[S16]`。
  - 拼图列数错乱：`Make Image Grid.columns` 与水平轴取值数不一致 `[S16]`。
  - 报不支持的下拉值：`sampler_name` / `scheduler` 取值须与本机 `/object_info` 一致 `[S27]`。
  - 一次跑出几十张图导致排队过久：组合爆炸，按第 3 步缩减 `[S16]`。

- **成本与安全提醒**：本地 Core 免费；社区 `Fill-Nodes` 需自审 `[R02-04]`；**Comfy Hub Grid 标签页在 Cloud 上运行前会显示费用**，按积分预算确认后再 Run `[S16]` `[S06]`。

- **参考资料**：`[S06]` `[S16]` `[S27]` `[S35]`。

---

### R08-04：构建可复现实验归档包（Seed + 环境变量 + `manifest.json`）

- **目标**：用脚本化 API 批跑把"每次改了什么、产出哪个文件"落到磁盘，并补齐环境、模型与元数据锚点，保证数周后仍可复现。

- **适用环境与版本基线**：`Desktop` / `Portable` / `手动安装`（经 `comfy-api-proxy`）/ `Cloud`；脚本为官方 `batch.py` 示例，要求 Python 3.9+ 与 `requests` `[S16]`；API 格式导出见 `R04-01` `[S25]`。

- **节点与能力来源分类**：`[Comfy Core / 工程规范]`；Cloud 提交属 `[Comfy Cloud 付费资源]`。

- **前置模型与许可来源**：沿用基线 checkpoint；**归档包必须记录模型文件名、来源 URL、许可与文件哈希**，规范见 `R02-04` `[S35]` `[S36]`。

- **操作步骤与关键连线**：

  1. **导出 API 格式**：`工作流 → 导出（API）`，打开 JSON 记下要修改的节点 ID；官方默认文生图工作流中 `KSampler` 为 `"3"`、正向 `CLIP Text Encode` 为 `"6"` `[S16]` `[S25]`。
  2. **用 `AXES` 描述组合**：每个键是 `"<节点 ID>.<输入名>"`，值是取值列表，脚本用 `itertools.product` 跑全部组合。官方示例 `[S16]`：
     ```python
     AXES = {
         "3.seed": [42],
         "3.cfg": [3.0, 5.0, 7.0],
         "3.sampler_name": ["euler", "dpmpp_2m"],
         "6.text": ["a red fox in snow, photo", "a lighthouse at dusk, oil painting"],
     }
     ```
     常用条目还有 `"3.scheduler": ["normal", "karras"]`、从 `prompts.txt` 逐行读取提示词 `[S16]`。
  3. **控制提交节奏**：`MAX_IN_FLIGHT` 与套餐同时运行上限一致（官方表：Standard 1、Creator 3、Pro 5），队列最多 100 个任务；脚本收到 `429` 时按 `Retry-After` 退避 `[S16]`。`BASE_URL` 为 `https://cloud.comfy.org`，自托管经 `comfy-api-proxy` 时改为 `http://127.0.0.1:8189`，**同一脚本两端通用** `[S16]` `[S28]`。
  4. **产出 `manifest.json`**：官方脚本按编号命名输出文件（`0000_0.png` 等），并写 `batch/manifest.json`，结构为 `名称 → {"settings": <该次改动的组合>, "files": <输出路径列表>}` `[S16]`。用 `make_grid.py` 可按 `COLS` / `ROWS` / `FIXED` 反查文件并拼图 `[S16]`。
  5. **补齐复现锚点**（本书建议字段，在官方 `manifest.json` 之外另存 `repro/`）：

     | 字段 | 来源 |
     |---|---|
     | `seed` / `steps` / `cfg` / `denoise` / `sampler_name` / `scheduler` | `AXES` 与输出文件内嵌 `prompt` 元数据 `[S26]` |
     | `comfyui_commit` / `python` / `torch` / 前端与模板包版本 | `git rev-parse HEAD`、`pip list`、`requirements.txt` `[S05]` |
     | 每个模型的文件名、来源 URL、许可、`sha256` | `R02-04` 自查表 `[S35]` |
     | 环境变量与启动参数 | `main.py --help` 与部署脚本 `[S29]` |
     | 输入资产哈希、输出文件名、`workflow`/`prompt` 元数据 | 输出文件 `[S26]` |
     | `reviewed_at` / `reviewer` | 归档责任人 |

  6. **脱敏**：归档包含提示词与可能的客户素材路径，对外交付前按 `R04-02` 处理 `[S26]`。

- **工作流与 API 文件占位清单**：`workflows/R08-04.api.json`（来源：`R05-01` 工作流导出 API 格式）；`batch/manifest.json`、`batch/grid.png`（状态：`待实机导出`）；`repro/environment.json`（状态：`模板待实机导出`）。

- **关键参数与调参边界**：`MAX_IN_FLIGHT` 不得超过套餐并发上限（1/3/5）`[S16]`；`manifest.json` 只记录**改动过的设置**，未改动项需从基准 API JSON 与 `repro/environment.json` 反查 `[S16]`。

- **成功验收标准**：`manifest.json` 中每个编号都能反查到一组 `settings` 与至少一个输出文件；用归档的 `seed` 与基准工作流重跑能得到可对照的结果；归档含模型哈希与版本锚点 `[待实机核验]`。

- **常见失败与定位**：
  - 提交被 `429` 刷屏：`MAX_IN_FLIGHT` 超过套餐上限，按第 3 步调小并遵守 `Retry-After` `[S16]`。
  - 节点 ID 对不上：工作流改动后 ID 变化，重新导出 API 格式并更新 `AXES` `[S25]`。
  - 数周后复现不出：缺模型版本/哈希或前端包版本，补齐 `repro/environment.json` `[S05]` `[S35]`。
  - 输出 PNG 无法恢复工作流：启用了 `--disable-metadata` 或被重新编码，见 `R04-02` `[S26]`。

- **成本与安全提醒**：Cloud 批跑按 GPU 时间消耗积分，并发上限由套餐决定；提交前先在 Hub Grid 标签页或成本表确认数量与费用 `[S16]` `[S06]`。归档包含提示词与哈希，**纳入版本库前做脱敏与权限控制** `[S26]`。

- **参考资料**：`[S05]` `[S06]` `[S16]` `[S25]` `[S26]` `[S28]` `[S29]` `[S35]` `[S36]`。
