# C13 自定义节点开发：V3 架构、张量契约与进度反馈

> **优先级**：`P0` ｜ **前置知识**：`C03`、`C11` ｜ **对应大纲**：[OUTLINE.md](../OUTLINE.md) `C13`
> **资料核验基准**：2026-11-25（Asia/Shanghai）。代码结构、端口选项、张量 shape 与迁移对照均对照 `[S31]` `[S08]` `[S25]` 及官方 `custom-nodes/backend/datatypes`、`custom-nodes/v3_migration` 页当前正文复核。
> **约定**：沿用 [`C01` 章首的全书统一约定](01-setup-hardware.md#全书统一约定阅读约定)。本章代码骨架来自官方 V3 迁移指南，**未在真实 ComfyUI 上加载验证** `[待实机核验]`。

## 本章目标

用官方 V3 节点架构写出一个能注册、能导出 API 格式、能推送进度、不破坏缓存语义的自定义节点，并理解 `IMAGE` / `LATENT` / `MASK` / `AUDIO` 的强类型张量契约。

## 本章 Recipe 导航

| ID | 解决的问题 | 能力来源 | 主要资料 |
|---|---|---|---|
| `R13-01` | V1 老节点怎么迁到 V3 | `[Comfy Core V3 API]` | `S31` |
| `R13-02` | 自定义节点该收发什么张量 | `[Comfy Core V3 API]` | `S36` datatypes 页 |
| `R13-03` | 动态/组合/惰性端口怎么声明 | `[Comfy Core V3 API]` | `S31` `S08` |
| `R13-04` | 进度条、预览与缓存/API 兼容 | `[Comfy Core V3 API]` | `S31` `S25` `S29` |

---

### R13-01：从 V1 `NODE_CLASS_MAPPINGS` 迁移到 V3 `io.ComfyNode` 最小可运行代码

- **目标**：用官方脚手架与 V3 Schema 写出最小节点插件，并分清 V1→V3 的字段映射。

- **适用环境与版本基线**：`手动安装`（便于改代码与热重载）/ `Portable` / `Desktop`；V3 API 从 `comfy_api.latest` 导入 `[S31]`；模板仓库 `Comfy-Org/ComfyUI-Template-Custom-Nodes` `[S31]`。

- **节点与能力来源分类**：`[Comfy Core V3 API]`（官方支持的扩展机制）。

- **前置模型与许可来源**：不适用（本 Recipe 不加载模型）；插件自身许可按 `R14-01` 声明。

- **操作步骤与关键连线**：

  1. **用脚手架起步**（官方推荐，别手搓样板）`[S31]`：
     ```bash
     pip install comfy-cli
     comfy node scaffold
     # 填写 name / publisher id / description，生成含 pyproject.toml 与节点包的项目
     ```
     `comfy node init` 也可在已有项目中生成规范的 `pyproject.toml`（见 `R14-01`）`[S30]`。
  2. **最小 V3 节点骨架**（结构来自官方迁移指南，含 `Schema` 与 `execute`）`[S31]`：
     ```python
     from comfy_api.latest import ComfyAPI, ComfyExtension, io
     import torch

     api = ComfyAPI()

     class MyNode(io.ComfyNode):
         @classmethod
         def define_schema(cls) -> io.Schema:
             return io.Schema(
                 node_id="MyNode",
                 display_name="My Node",
                 category="image",
                 inputs=[
                     io.Image.Input("image"),
                     io.Int.Input("strength", default=1, min=0, max=100, step=1),
                     io.Boolean.Input("invert", default=False),
                 ],
                 outputs=[io.Image.Output()],
             )

         @classmethod
         def execute(cls, image: torch.Tensor, strength: int, invert: bool) -> io.NodeOutput:
             result = image
             return io.NodeOutput(result)

     class MyExtension(ComfyExtension):
         @classmethod
         async def get_node_list(cls) -> list[type[io.ComfyNode]]:
             return [MyNode]

     async def comfy_entrypoint() -> ComfyExtension:
         return MyExtension()
     ```
     > **注**：完整可运行文件（含导入与扩展类）以官方 V3 迁移指南为准 `[S31]`；上面是结构骨架，未在真实 ComfyUI 上加载验证 `[待实机核验]`。
  3. **V1 → V3 对照**（官方摘要表）`[S31]`：

     | V1 | V3 | 说明 |
     |---|---|---|
     | `INPUT_TYPES()` | `define_schema()` | 声明输入/输出与元数据 |
     | `RETURN_TYPES` / `RETURN_NAMES` / `FUNCTION` | `execute()` 返回值 | 不再单独声明 |
     | `NODE_CLASS_MAPPINGS` / `NODE_DISPLAY_NAME_MAPPINGS` | `get_node_list()` 返回的节点类列表 | 注册方式改变 |
     | `IS_CHANGED` / `fingerprint` | `fingerprint_inputs()` | 缓存指纹 |
     | `OUTPUT_NODE = True` | `is_output_node=True` | 输出节点标记 |
     | `VALIDATE_INPUTS` / 自定义类型校验 | `cls.VALIDATE_INPUTS` 或 `validate_inputs()` | 输入校验 |
     | `hidden` 字典 | `io.Hidden` 输入 | 隐藏上下文 |

  4. **V1 兼容**：官方说明 V1 节点仍可在新系统中运行，内部会转换为 V3 节点类 `[S31]`；因此不必一次性全量重写，按 `R16-04` 做版本治理。
  5. **注册后验证**：重启 ComfyUI → 节点库按 `category` 搜到 `My Node` → 用 `GET /object_info` 确认 `class_type` 与输入名 `[S27]` → `文件 → 导出工作流 (API)` 能正常序列化该节点 `[S25]`。

- **工作流与 API 文件占位清单**：`custom_nodes/<publisher>/<node>/`（状态：`待实机导出`）；`workflows/R13-01.json` / `R13-01.api.json`（用于验证节点可序列化）。

- **关键参数与调参边界**：`io.Int.Input` 的 `min` / `max` / `step` 与 `io.Float.Input` 的 `round` / `display_mode` 由 Schema 声明，前端据此渲染控件 `[S31]`；`execute` 可为 `async def` `[S31]`。

- **成功验收标准**：节点出现在节点库与 `/object_info`；运行不报注册错误；导出 API 格式后 `class_type` 与 `inputs` 完整 `[待实机核验]`。

- **常见失败与定位**：
  - 节点不出现在节点库：扩展未被扫描（`custom_nodes/` 路径、入口导出名不对），或 `get_node_list()` 未返回该类 `[S31]` `[S09]`。
  - `ImportError`：`comfy_api.latest` 在旧 Core 中不存在，按 `R16-04` 升级 `[S31]` `[S05]`。
  - 前端报错"未知输入"：`define_schema()` 的输入名与 `execute()` 参数名不一致 `[S31]`。
  - 老节点突然失效：V1 兼容层变更，按 `R16-02` 隔离定位 `[S31]` `[S34]`。

- **成本与安全提醒**：本地开发免费；自定义节点是**可执行 Python 代码**，第三方包需按 `R14-03` 的安全红线审计，生产环境用 Manager `security_level` 管控 `[S32]` `[S33]`。

- **参考资料**：`[S05]` `[S09]` `[S25]` `[S27]` `[S30]` `[S31]` `[S32]` `[S33]` `[S34]`。

---

### R13-02：核心张量契约与端口类型声明（`IMAGE` / `LATENT` / `MASK` / `AUDIO`）

- **目标**：让自定义节点收发的数据与 Core 管线完全兼容，避免维度错位或类型不匹配。

- **适用环境与版本基线**：全形态通用；类型契约由 ComfyUI 后端定义 `[S36]` datatypes 页；前端按强类型绘制连线 `[S08]` `[S07]`。

- **节点与能力来源分类**：`[Comfy Core V3 API]`。

- **前置模型与许可来源**：不适用。

- **操作步骤与关键连线**：

  1. **记住官方 shape 表**（`custom-nodes/backend/datatypes` 页）`[S36]`：

     | 类型 | Python 表示 | Shape / 说明 |
     |---|---|---|
     | `IMAGE` | `torch.Tensor` | `[B, H, W, C]`；官方示例 `[1, 1024, 1024, 3]` |
     | `MASK` | `torch.Tensor` | `[H, W]` 或 `[B, C, H, W]` |
     | `LATENT` | `dict` | `{"samples": tensor}`，其中 tensor 为 `[B, C, H, W]` |
     | `AUDIO` | `dict` | `{"waveform": tensor, "sample_rate": int}`；waveform 为 `[B, C, T]`（官方示例形状含 `T=74624`） |
     | `NOISE` / `SAMPLER` / `SIGMAS` / `GUIDER` | 不透明对象 | 自定义采样组件，与 `UNET` / `CLIP` / `VAE` / `CONDITIONING` 一样由 Core 拥有，`NODE_CLASS_MAPPINGS` **不可注册同名类型** `[S36]` `[S31]` |

     `IMAGE` 与 `LATENT` 的维度顺序不同（通道在最后一维 vs 第二维），这是最常见的自定义节点 bug 来源 `[S36]` `[待实机核验]`。
  2. **Schema 声明**：用 `io.Image.Input/Output`、`io.Mask.Input/Output`、`io.Latent.Input/Output`、`io.Audio.Input/Output`、`io.Conditioning.Input/Output`、`io.Model.Input/Output`、`io.Clip.Input/Output`、`io.Vae.Input/Output` 等类型化端口 `[S31]`。
  3. **自定义类型**：官方说明 `NODE_CLASS_MAPPINGS` 无法注册与 Core 数据类型同名的类型，自定义数据应走自有命名或 `io.Custom` 一类声明（具体以官方 V3 文档为准 `[待实机核验]`）`[S31]`。
  4. **工程建议（本书主张，非官方原文）**：不要就地修改只读输入张量，先 `clone()` 或创建新张量再返回；避免把 `LATENT` 的 `dict` 直接当 `Tensor` 运算。此条标为工程纪律，`[待实机核验]`。
  5. **类型不符的排障**：ComfyUI **不会在不同类型之间绘制连线** `[S07]`；导入工作流报端口错误时用 `/object_info` 对照声明的输入名与类型 `[S27]` `[S31]`。

- **工作流与 API 文件占位清单**：`custom_nodes/<publisher>/<node>/datatypes_test.py`（状态：`模板待实机导出`）；`workflows/R13-02.json`（用于验证端口类型）。

- **关键参数与调参边界**：`LATENT` / `AUDIO` 是**字典而非裸张量** `[S36]`；`MASK` 有两种合法形状 `[S36]`；类型不匹配无法通过改控件值绕过 `[S07]`。

- **成功验收标准**：节点能被连到 Core 的 `IMAGE` / `LATENT` 输出且端口颜色正确；`/object_info` 中声明类型与运行时一致；导出 API 格式无类型丢失 `[待实机核验]`。

- **常见失败与定位**：
  - 维度报错（`4` vs `16` 之类）：把 `IMAGE` 当成 `[B,C,H,W]` 处理，见 `R16-01` `[S36]`。
  - `dict` 无 `samples` 键：把 `LATENT` 当张量 `[S36]`。
  - 连线拖不过去：端口类型不同，按第 5 步核对 `[S07]` `[S08]`。
  - 音频节点无声：`AUDIO` 缺 `sample_rate` 或 waveform 维度不对 `[S36]`。

- **成本与安全提醒**：本地免费；错误的张量操作可能触发显存暴涨或静默数据损坏，先在 CPU/小尺寸上验证 `[待实机核验]`。

- **参考资料**：`[S07]` `[S08]` `[S27]` `[S31]` `[S36]`。

---

### R13-03：高级端口属性（动态组合、自动增长输入、惰性求值、隐藏上下文）

- **目标**：用 V3 Schema 的高级选项减少节点数量、支持可变输入，并避免不必要的计算。

- **适用环境与版本基线**：较新 Core 的 V3 API `[S31]`；前端渲染行为以本机为准 `[待实机核验]` `[S08]`。

- **节点与能力来源分类**：`[Comfy Core V3 API]`。

- **前置模型与许可来源**：不适用。

- **操作步骤与关键连线**：

  1. **对照官方给出的高级选项** `[S31]`：

     | 机制 | 声明方式 | 用途 |
     |---|---|---|
     | 惰性求值 | `io.Int.Input("x", lazy=True)` + `@classmethod check_lazy_status(...)` | 只在需要时求值该输入，返回缺失输入名列表 |
     | 隐藏上下文 | `io.Hidden.prompt.Input("prompt")` | 在 `execute` 里拿 `prompt` / `unique_id` 等上下文 |
     | 动态组合 | `io.DynamicCombo.Input("mode", options=[...])` | 不同选项动态改变其它输入是否出现 |
     | 自动增长输入 | `io.Autogrow.Input("image", template=...)` | 允许按需追加多个同类型输入 |
     | 类型匹配 | `io.MatchType` / `io.MultiType` | 声明一个端口接受多种类型或按另一端口类型联动 |
     | 输入列表 | `is_input_list=True` | 让 `execute` 接收批量输入列表 |
     | 控件联动 | `control_after_generate=True` | 与 `R08-01` 的 `randomize/increment/fixed` 一致 |
     | 高级/强制输入 | `advanced=True` / `forceInput=True` | 折叠到高级区 / 强制以连线提供 |

  2. **惰性求值最小写法**（官方示例骨架）`[S31]`：
     ```python
     io.Int.Input("strength", default=1, lazy=True)

     @classmethod
     def check_lazy_status(cls, image, strength):
         if image is None:
             return ["image"]
         return []
     ```
     官方示例中 `check_lazy_status` 负责检查必需输入是否已就绪，并返回仍需计算的输入名 `[S31]`。
  3. **`DynamicCombo` 示例语义**：官方示例中 `mode` 选 `simple` 时出现 `io.Int.Input("simple_value")`，选 `advanced` 时出现 `io.Autogrow.Input("advanced_values", ...)` 等；前端据此动态增删控件 `[S31]`。
  4. **缓存一致性**：`fingerprint_inputs()` 返回一个可哈希值（官方示例 `return str(seed)`），用于让 Core 判断节点是否需要重算；写错会导致改了参数仍命中旧结果 `[S31]` `[S29]`。
  5. **前端兼容**：Nodes 2.0 与 LiteGraph 渲染对部分自定义节点的显示可能不同，官方说明部分节点需更新才能完全支持；可用 `R16-02` 的方法隔离 `[S08]`。

- **工作流与 API 文件占位清单**：`custom_nodes/<publisher>/<node>/advanced_inputs.py`（状态：`模板待实机导出`）；`workflows/R13-03.json`（验证动态端口在导出 API 格式后仍完整 `[S25]`）。

- **关键参数与调参边界**：`lazy=True` 必须配套 `check_lazy_status` `[S31]`；`fingerprint_inputs()` 的返回值必须覆盖真正影响输出的参数 `[S31]`；`control_after_generate` 与 `R08-01` 的批处理行为联动 `[S16]`。

- **成功验收标准**：`DynamicCombo` 切换时前端控件按预期增减；惰性输入未被需要时不触发上游计算；修改 `fingerprint` 覆盖的参数后结果确实变化 `[待实机核验]`。

- **常见失败与定位**：
  - 改了参数结果不变：`fingerprint_inputs()` 没覆盖该参数或命中缓存，按第 4 步修正并用 `--cache-none` 排查 `[S31]` `[S29]`。
  - 惰性节点报错"缺少输入"：`check_lazy_status` 返回列表不完整 `[S31]`。
  - Nodes 2.0 下控件显示异常：自定义节点未适配新渲染，暂切回 LiteGraph `[S08]`。
  - 导出 API 格式丢失动态端口：按 `R04-01` 用官方前端重新导出核对 `[S25]`。

- **成本与安全提醒**：本地免费；动态端口与惰性求值会增加调试复杂度，生产插件应写最小回归用例；第三方插件按 `R14-03` 审计 `[S32]`。

- **参考资料**：`[S08]` `[S16]` `[S25]` `[S29]` `[S31]` `[S32]`。

---

### R13-04：节点进度推送、预览输出与 API 格式兼容

- **目标**：让长耗时节点向前端推送进度与中间预览，同时保证 `导出工作流 (API)` 与缓存语义不被破坏。

- **适用环境与版本基线**：较新 Core 的 V3 API；`ComfyAPI` 全局单例 `[S31]`；API 格式契约见 `R04-01` `[S25]`。

- **节点与能力来源分类**：`[Comfy Core V3 API]`。

- **前置模型与许可来源**：不适用。

- **操作步骤与关键连线**：

  1. **推送进度**（官方示例骨架）`[S31]`：
     ```python
     from comfy_api.latest import ComfyAPI
     api = ComfyAPI()
     # 在 execute 内：
     api.execution.set_progress(step, total_steps, preview_image=preview)
     ```
     官方示例使用 `ComfyAPI().execution.set_progress`，并说明 `preview_image` 为可选预览 `[S31]`。
  2. **声明输出节点**：需要作为工作流终点时，在 `io.Schema` 中设 `is_output_node=True`（对应 V1 的 `OUTPUT_NODE`），并可返回 `io.NodeOutput(ui=io.PreviewImage(...))` 一类 UI 结果 `[S31]`。
  3. **不要绕过 `NodeOutput`**：V3 的 `execute` 应返回 `io.NodeOutput`（可带 `ui=`），而不是 V1 风格的裸 tuple；返回值结构错误会让前端与 API 序列化不一致 `[S31]` `[S25]`。
  4. **导出兼容性验证**：把含该节点的工作流用 `文件 → 导出工作流 (API)` 导出，检查 `class_type`、`inputs` 与所有控件值都在 `[S25]`；再用 `GET /object_info` 核对输入名 `[S27]`。
  5. **缓存行为**：进度推送是 UI 事件，**不改变节点结果**；缓存命中时该节点可能根本不执行，因此不要依赖 `set_progress` 做业务计数或计费记录 `[S29]`。需要每次都重写输出文件的服务可用 `--force-output-rerun`（官方明确排除 API 节点以避免重复付费调用）`[S29]`。
  6. **输出文件与元数据**：若节点自行写盘，需按 `R04-02` 决定是否写入 `workflow` / `prompt` 元数据，避免隐私外泄 `[S26]`。

- **工作流与 API 文件占位清单**：`custom_nodes/<publisher>/<node>/progress_node.py`（状态：`模板待实机导出`）；`workflows/R13-04.json` / `R13-04.api.json`。

- **关键参数与调参边界**：`set_progress` 的 `step` / `total_steps` 只影响显示 `[S31]`；`is_output_node` 影响该节点是否为执行终点 `[S31]`；`--force-output-rerun` 是启动参数，需重启生效 `[S29]`。

- **成功验收标准**：运行过程中前端能看到进度；含该节点的工作流导出的 API 格式可被 `/prompt` 接受；缓存命中时不出现重复进度事件导致的业务计数错误 `[待实机核验]`。

- **常见失败与定位**：
  - 进度条不动：`set_progress` 未在 `execute` 内被调用，或 `api` 实例不正确 `[S31]`。
  - 导出 API 格式缺控件值：返回结构或 Schema 声明不完整，按第 3、4 步核对 `[S31]` `[S25]`。
  - 输出节点不被执行：未设 `is_output_node=True` `[S31]`。
  - 缓存命中导致输出文件没重写：按第 5 步使用 `--force-output-rerun` `[S29]`。

- **成本与安全提醒**：本地免费；**进度事件不可替代计费/审计日志**，尤其涉及付费节点 `[S24]`；自定义写盘节点需自行处理元数据脱敏 `[S26]`。

- **参考资料**：`[S24]` `[S25]` `[S26]` `[S27]` `[S29]` `[S31]`。
