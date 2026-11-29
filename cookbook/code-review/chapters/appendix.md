# 附录 A1–A3

> **对应大纲**：[OUTLINE.md](../OUTLINE.md) 附录 `A1`–`A3` ｜ **收口阶段**：`WP6`（正文定稿后）
> **资料核验基准**：2026-11-27（Asia/Shanghai）。本附录只整理 [SOURCES.md](../SOURCES.md) 中已核验的 `S01`–`S50`、[WRITING_GUIDE.md](../WRITING_GUIDE.md) 的术语与 [RESEARCH_NOTES.md](../RESEARCH_NOTES.md) 的淘汰记录，**不引入新资料、不引入未读技能**。未在真实 PR 上执行过的流程一律标 `[待实机核验]`。

## 本附录怎么用

| 附录 | 回答的问题 | 主要依据 |
|---|---|---|
| `A1` | 全书用语怎么统一，哪些口径最容易混 | [WRITING_GUIDE.md](../WRITING_GUIDE.md#术语中英对照) + 18 章正文 |
| `A2` | `S01`–`S09` 与官方 `/code-review` 入口各做什么、能不能改代码、输出什么 | [SOURCES.md](../SOURCES.md) 的 Skill 条目、`C13` 选择表 |
| `A3` | 怎么正确引用 `SOURCES.md`：热度、许可、404/403、论文数字 | [SOURCES.md](../SOURCES.md)、[RESEARCH_NOTES.md](../RESEARCH_NOTES.md) |

三节都是**收口表**：正文与这里冲突时，以 [OUTLINE.md](../OUTLINE.md) 的稳定 ID、[SOURCES.md](../SOURCES.md) 的已核验条目和 [WRITING_GUIDE.md](../WRITING_GUIDE.md) 的硬约束为准，先改元文档再改正文。

---

## A1 术语中英对照

下表与 [WRITING_GUIDE.md](../WRITING_GUIDE.md#术语中英对照) 一致，并补入正文实际使用的高频术语。首次出现的关键术语写作「中文（English）」；标题与 ID 保持大纲形式。

| 中文 | English | 用法说明 |
|---|---|---|
| 代码审查 | code review | 全书默认词；不写「code review 审查」叠词 |
| 变更列表 / 变更 | CL, change list, pull request, PR | Google 资料中的 CL 与 GitHub PR 对照写明，不混用平台操作 |
| 三方 diff | three-dot diff (`git diff A...B`) | 相对 merge-base；与两点 diff（`git diff A..B`）的两个端点快照之差区分 |
| 固定点 | fixed point | `S01` 中与 `HEAD` 比较的提交 / 分支 / 标签 |
| 规格轴 | spec axis | 是否兑现需求 / issue / 规格 |
| 规范轴 / 工程质量轴 | standards / engineering-quality axis | 是否符合仓库规范与工程质量 |
| 代码健康 | code health | `S21` 审查标准的目标，不是「完美」 |
| 严重级别 | severity | 本书默认 **Blocker / Important / Minor** |
| 发现类型 | finding type | bug / risk / nit 等，**不是**严重级别 |
| 合并建议 / 结论 | verdict | 本地建议：批准 / 请求修改 / 需要讨论 / 证据不足；不等于已在 forge 上审批 |
| 吹毛求疵 | nit | 作为类型或评论前缀；不要单独当作级别 |
| 橡皮图章 | rubber stamp | 未真正阅读就批准 |
| 附和 | sycophancy | 盲目接受人类或模型意见 |
| 过度纠正 | overcorrection | 尤其在「是否符合规格」上把正确实现判成不合格 |
| 误报 / 漏报 | false positive / false negative | 引用论文数字必须回原文 |
| 人在回路 | human-in-the-loop | AI 辅助审查的默认前提 |
| 上下文包 / brief | review brief, context pack | 给独立 reviewer 或 Agent 的输入，默认不外发 |
| 只读审查 | read-only review | 默认不改代码、不发 Review |
| 审查不完整 / 证据不足 | Review incomplete | 结论状态，不是第四种审批事件；见 `C07` |
| 未运行项 | Not run | 报告里列出未跑的验证与原因，见 `C07` `C18` |
| 代码托管平台 | forge | 泛指 GitHub / GitLab 等；本地 verdict 不等于其上的必需审批 |
| 教学虚构 | teaching fiction | 仍带此标记的段落是构造演练，不是公开 PR 的结论。各章「本章 Codex 实例」引用的是 openai/codex 公开历史，不要再标成虚构 |

### 最易混的四组口径

| 易混项 | 正确用法 | 出处 |
|---|---|---|
| 严重级别 vs 发现类型 | `Blocker / Important / Minor` 定级；`bug / risk / nit` 只标类型。安全风险可以是 `Blocker`，nit 也可以是 `Minor`，二者不互相换算 | `C07`、`S09` |
| 本地 verdict vs forge 审批 | Skill 或 Agent 给出的 Approve 只是建议；comment / approve / request changes 是平台语义（`S26`），需人类在 forge 上完成 | `C07`、`C13`、`S26` |
| 仓库 Stars vs 单 Skill 安装量 | GitHub `stargazers_count` 属于**整个仓库**；skills.sh `userInteractionCount` 属于**单个 Skill**。二者不可互换，不作质量排名 | `A3`、`S01`–`S09` |
| 三点 diff vs 两点 diff | `git diff A...B` 相对 merge-base；`git diff A..B` 是两个端点快照之差。先声明比较语义再动手 | `C05`、`S01`、`S09` |

> **上游术语保留**：介绍 Superpowers（`S02`）时保留其 `Critical / Important / Minor` 并做对照，不偷偷改写上游级别体系；本书默认仍用 `Blocker / Important / Minor`。Go 惯例（`S29`）只作「把语言惯例交给权威文档」的范例，不外推到其它语言。

---

## A2 Skill 对照表

一页对比 **已读过 `SKILL.md` 或官方文档** 的 `S01`–`S09`，以及三个容易混淆的官方 `/code-review` 入口（`S13`–`S15`）。表中能力均为 [SOURCES.md](../SOURCES.md) 记录的已核验要点概述，**不是本书运行过这些 Skill 的结论**；本书未运行任何 Skill `[待实机核验]`。

| ID | 完整来源名称（不要只写 `/code-review`） | 模式 / 能力要点 | 只读边界 | 输出格式 | 适用场景 | 许可 |
|---|---|---|---|---|---|---|
| `S01` | `mattpocock/skills` → `skills/engineering/code-review/` | 固定点到 `HEAD` 的三方 diff；新上下文子代理并行审 Standards / Spec；仓库文档优先 | 审查聚合，**非**自动改代码 | 双轴聚合报告 | 双轴主审、BASE/HEAD 钉扎（`C05` `C12` `C13`） | MIT |
| `S02` | `obra/superpowers` → `skills/requesting-code-review/` | 里程碑 / 合并前把目标、规格、`BASE_SHA` / `HEAD_SHA`、风险、验证交独立 reviewer | 只发起，默认不对外发送 | 上下文包；按 `Critical / Important / Minor` 处理结果 | 发起独立审查（`C07` `C09` `C12` `C13`） | MIT |
| `S03` | `obra/superpowers` → `skills/receiving-code-review/` | 收到意见先验证再修改，避免盲目接受 | 不自动改（须授权） | 四类分流、技术性反驳、逐项验证 | 接收意见（`C09` `C11` `C14`） | MIT（同 `S02` 仓库） |
| `S04` | `addyosmani/agent-skills` → `skills/code-review-and-quality/` | 正确性 / 可读性 / 架构 / 安全 / 性能五维质量门 | 出报告，须与仓库规范对照 | 多轴清单式报告 | 结构化门禁（`C04` `C06` `C07`） | MIT |
| `S05` | `DietrichGebert/ponytail` → `skills/ponytail-review/` | 优先级为正确、安全、真实负载、风险逻辑测试、够快、精简；要求读调用方并给具体输入情境 | **只出报告、不直接改代码** | 完整报告（无风格口味、不写含混 "consider"） | 只读报告式审查（`C03` `C06` `C07` `C13`） | MIT |
| `S06` | `JuliusBrussee/caveman` → `skills/caveman-review/` | 一条发现一行：位置 + 问题 + 修复；类型 `bug / risk / nit` | 只输出紧凑文本 | 可粘贴短评论（安全与架构解释不压缩） | 紧凑 PR 评论（`C08` `C13`） | Apache-2.0 |
| `S07` | `anthropics/knowledge-work-plugins` → `engineering/skills/code-review/` | 安全 / 性能 / 正确性 / 可维护性；可接 PR URL 或文件路径；连接源码托管后可拉 diff 与 CI 状态 | 输出建议，不代替审批 | Critical Issues / Suggestions / What Looks Good + Verdict | 结构化报告与官方入口对照（`C06` `C07` `C13` `C15`） | Apache-2.0 |
| `S08` | `getsentry/skills` → `skills/security-review/` | 系统检查注入、XSS、认证授权、密码学，按置信度报告 | 可独立运行的第二遍 | 带置信度的安全发现 | 安全专项（`C06` `C16`） | Apache-2.0 |
| `S09` | 本地 `skills/code-review-skill/`，名称 `code-review-skill` | 三模式：A 执行审查 / B 发起独立审查 / C 核实审查意见；双轴、三级严重性、交接 | **默认只读**：不改代码、不格式化、不改 Git index、不发布 Review | 完整报告或紧凑评论；本地 Verdict（含 `Review incomplete`） | 全书默认入口（`C05` `C07` `C09` `C13` `C17`） | 原创 MIT；上游 MIT / Apache-2.0 **不被再授权** |
| `S13` | Claude Code 官方文档：Code Review（PR / 插件） | 官方 PR 审查工作流与插件安装说明 | 平台侧动作按官方文档，不由本书代执行 | 平台评论 / 审批语义见 `S26` | 命名对照与触发策略（`C13` `C15`） | 官方文档（不适用 Skill 许可） |
| `S14` | Claude Code 捆绑的本地 `/code-review` | 审查本地分支或给定路径 | 本地读取 | 本地报告 | 命名冲突辨析（`C13` `C15`） | 官方文档（不适用 Skill 许可） |
| `S15` | Claude 市场：Code Review 插件页 | 官方插件命名与安装入口 | 产品页说明为准 | 产品页说明为准 | 命名对照（`C13` `C15`） | 产品页（不适用 Skill 许可） |

### 命名冲突与组合规则

- **四个 `code-review` 不是同一个入口**：`S01`（mattpocock）、`S07`（Anthropic knowledge-work-plugins）、`S14`（Claude Code 捆绑本地命令）、`S15`（市场插件）名称相近或相同；`S13` 是 PR / 插件工作流文档，与 `S14` 的本地分支审查也不是一回事。写作与调用一律写**完整来源路径**，不要只写 `/code-review`。本地整合包刻意命名为 `code-review-skill`（`S09`），只降低冲突概率，不保证各宿主绝无冲突，也不承诺 slash command 在所有工具中存在。
- **三条硬口径**：仓库 Stars ≠ 单 Skill 安装量；只读 vs 可改代码；Verdict 不是 forge 审批。展开见 `C13`、`C16` 与 [RESEARCH_NOTES.md](../RESEARCH_NOTES.md#skill-命名冲突必须写入-c13)。
- **组合不重复计数**：`S02` 发起 + `S03` 接收形成闭环；`S04` 五维门、`S05` 只读完整报告、`S06` 紧凑评论、`S08` 安全专项按场景挑选；多个 Skill 指向同一根因时用同一发现编号交叉引用，不重复开成 3 份同类评论（`R13-03`）。
- **不进本表的对象**：`mblode/agent-skills` 的 `tidy`（安装量 571，未达本次精选线）、`PaulRBerg/agent-skills` 的 `code-review`（`SKILL.md` 返回 404）、`unslop-review`、`go-coding-standards` 等均只在 [RESEARCH_NOTES.md](../RESEARCH_NOTES.md) 记录淘汰原因，**不是已读技能，不进对照表**。目录站排行与口径不清的热度数字同样不引用。
- **许可**：引用 Skill 时注明 MIT / Apache-2.0 与取舍，不把上游材料再授权，不复制未获准的原文（`R16-02`）。`S09` 的来源指纹与冲突处理见其 `references/sources.md`；本 cookbook 只读引用该目录，不复制、不修改。

---

## A3 资料索引用法

[SOURCES.md](../SOURCES.md) 是全书**唯一**的资料入口：正文只用 `Sxx` 引用，不粘贴易失效的口头热度或链接。每条资料含稳定 ID、完整 URL、分类、用途与映射章节、核验方式、版本敏感性。本附录只说明「怎么用」，不替代条目本身。

### 1. 热度口径

- GitHub **仓库 Stars**：当日 GitHub API 的 `stargazers_count`，属于**整个仓库**。
- skills.sh **单 Skill 安装量**：当日页面 schema.org `InteractionCounter.userInteractionCount`，并记下页面展示文案（如 `943.8K`）。
- 二者**不可互换**，也不沿用用户消息或历史对话中的约数。所有数值的核验基准是 **2026-11-27（Asia/Shanghai）**；`S01`–`S09` 的实测值见 [SOURCES.md](../SOURCES.md)，实测值与早期约数的对照见 [RESEARCH_NOTES.md](../RESEARCH_NOTES.md#用户原列表的核实结果)。
- 热度**不是质量证明、不构成排名**。典型反例：`S05` 仓库 Stars 高于其 Skill 安装量，`S06` 则相反；`S09` 是本地整合包，不在市场热度榜内，无安装量 / Stars。

### 2. 许可与版权

- Skill：`S01`–`S05` 为 MIT，`S06`–`S08` 为 Apache-2.0，`S09` 原创文字为 MIT；`S09` 的 `references/sources.md` 说明上游分别为 MIT / Apache-2.0，**借鉴不等于再授权**。
- 书籍：只记录书目信息与对全书的贡献点，禁止整段摘录受版权保护的正文。`S30` 的免费 HTML / PDF 以 Abseil 页说明的 CC BY-NC-ND 4.0 提供；`S31` 只核到 SmartBear PDF 题名页（作者、书名），页数不写成精确装帧事实；`S33` 的出版年等待后续打开官方目录再补；`S37` 的目录细节与「AI 专章」未读，不得点名具体章节内容；`S38` 是工艺观点且有争议，不能写成团队强制规范。
- 引用 Skill 的句式见 `R16-02`：标明来源、许可与取舍，说明是概述而非原文复制；若今后复制或派生上游材料，另保留其版权、许可与适用的 NOTICE。

### 3. HTTP 状态与「可达 vs 读到正文」

[SOURCES.md](../SOURCES.md) 区分三种状态，写作时按状态使用，不把题名页当正文：

| 状态 | 处理方式 | 例子 |
|---|---|---|
| HTTP 200 且抽到标题 / 正文要点 | 标「读到正文」，可概述观点 | `S21` `S25` `S45` `S46` |
| HTTP 200 但只核到题名页 / 目录 / 元数据 | 写明范围，不外推章节内容 | `S31` `S37` `S41`–`S44` |
| HTTP 403 | 保留 URL 但标「可达但本环境未读到正文」，换官方替代页 | `S30` 的 O'Reilly 页改以 Abseil / Google Research 为准；`S33` 的两个 O'Reilly URL，出版年留待补 |
| HTTP 404 | 删除或更换，不编造仓库路径 | `anthropics/claude-code` 的 `plugins/code-review` 路径（改以 `S13`–`S15` 文档为准）；`PaulRBerg` 的 `skills/code-review/SKILL.md`（未列入精选） |
| 重定向 | 引用**最终地址** | `S26` 的 GitHub Docs 旧地址重定向到 `pull-request-reviews` 参考页；`S49` 风格指南页记录了重定向 |

### 4. 引用论文数字的规则

- `S39`–`S44` 中，本轮只核到官方研究页 / arXiv **题录与书目信息**；`S41`–`S44` 的准确率、精确率、评论拒绝率等量化结果**一律未核 PDF 原文，不得写入正文**。二手博客与综述转述的数字同样不得转抄。
- 正文若确需数字：先打开对应 PDF / HTML，核对表格与 arXiv 版本（v1 / v2），注明出处与版本，再写入；`S39` `S40` 的量化发现、`S31` `S36` 的统计数字同理必须回原文。
- 本书阶段 2 正文**没有**任何论文量化数字，也没有产品评测排名；`C14` `C15` `C18` 只做定性讨论与官方文档能力对照。

### 5. 阶段状态、`[待实机核验]` 与未决问题

- **已完成**：阶段 1 的五份元文档；阶段 2 的 18 章 / 54 个 Recipe 与 `A1`–`A3`。
- **未完成（不得写成已验证）**：未在真实 PR 上做过审查实验；未运行过任何 Skill 或商业审查产品；未按 `S09` 的 `tests/scenarios.md` 做有 / 无 Skill 对照（六个场景状态为「未执行」）；`S09` 包内的 14 项静态测试只证明包结构契约，不证明 Agent 行为。
- **`[待实机核验]`**：正文里所有未在真实仓库执行过的解析 ref、跑 diff、发起子代理、运行测试、发布评论、配置触发策略的步骤都带此标记；`WP6` 收口时**不得删除该标记充数**。各章事实例子是 openai/codex 标签 `rust-v0.172.0` 的公开提交与评论，引用它们不等于重跑了审查。仍标「教学虚构」的 `acme/ledger-api` PR #128 是句式演练，行号、命令输出与耗时均为构造值。
- **未决问题**（完整清单见 [RESEARCH_NOTES.md](../RESEARCH_NOTES.md#未决问题)）：`S33` 出版年、`S37` 目录细节、2025–2026 其它 AI 工程书是否增补为后续新编号、`PaulRBerg` 路径是否恢复、Claude Code 插件源码位置、`S41`–`S44` 量化结果、`S31` 装帧页数，以及真实 PR 对照实验。新资料必须先按 [SOURCES.md](../SOURCES.md) 字段补核验（链接、分类、日期、可达 / 读到正文），才允许进入正文。
- **读者自检**：可自行核对各章 Recipe 数、七个规定小节、`Sxx` 是否都在 `S01`–`S50`、[OUTLINE.md](../OUTLINE.md) 与 [SOURCES.md](../SOURCES.md) 的双向映射、本地 Markdown 链接与锚点，以及 `[待实机核验]` 是否被删。本书不提供任何「已跑通」的自测成绩，也不自动改代码、不自动发布 Review、不执行 `git add` / `commit` / `push`。

---

**资料**：本附录为收口件，依据 [SOURCES.md](../SOURCES.md)（`S01`–`S50` 的许可、热度口径与核验状态）、[WRITING_GUIDE.md](../WRITING_GUIDE.md)（术语表与 `WP6` Done 条件）、[RESEARCH_NOTES.md](../RESEARCH_NOTES.md)（淘汰、命名冲突、未决问题）与 [OUTLINE.md](../OUTLINE.md)（附录范围）编写，不新增来源。
