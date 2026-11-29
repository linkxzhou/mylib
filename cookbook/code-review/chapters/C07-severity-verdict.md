# C07 严重级别、证据与合并建议

> **优先级**：`P0` ｜ **前置知识**：`C05`（双轴与范围钉扎）、`C06`（五维门与安全专项） ｜ **对应大纲**：[OUTLINE.md](../OUTLINE.md) `C07`
> **资料核验基准**：2026-11-27（Asia/Shanghai）。本章引用仅用 [SOURCES.md](../SOURCES.md) 的 `Sxx`；未在真实 PR 上执行过的步骤一律标 `[待实机核验]`。

## 本章目标

一条没有级别、没有证据、没有类型的「发现」，对作者和合并决策都没用。本章把三件事拆开：严重级别（severity）固定为 **Blocker / Important / Minor**，衡量后果与阻塞程度；发现类型（finding type）——bug / risk / nit——描述问题性质，**不是**级别；合并建议 / 结论（verdict）是本地给出的「批准 / 请求修改 / 需要讨论 / 证据不足」，明确不等于在代码托管平台（forge）上的正式审批。本章交付一段定级口诀、一张含「证据不足 / 审查未完成（Review incomplete）」状态的 Verdict 对照表、一份证据不足声明模板，以及一张「类型 × 级别」对照表。介绍 Superpowers（`S02`）时保留其 Critical / Important / Minor 并与本书三级做对照，不偷偷改写上游术语。

术语约定：严重级别（severity）与发现类型（finding type）是两个正交字段，`bug [Important]` 这样写才完整；吹毛求疵（nit）只是类型或评论前缀，不是级别名。合并建议（verdict）是本地建议，「批准」不表示零风险，更不等于已在 forge 点击审批（`S26`）。`Review incomplete` 是**状态**，不是第四种审批事件。代码健康（code health）是 Google 审查标准的目标，不是「完美」；橡皮图章（rubber stamp）指未真正阅读就批准。只读审查（read-only review）默认不改代码、不发布 Review；人在回路（human-in-the-loop）是 AI 辅助审查的默认前提。

本章事实例子见「本章 Codex 实例」，取自公开仓库 [openai/codex](https://github.com/openai/codex) 的标签 `rust-v0.172.0`（`3d86e43b075adeba2193ec5c22ac92f55afd82e6`）。Recipe 里若仍标「教学虚构」或出现 `acme/ledger-api`，那是句式演练，不是 Codex 的提交、路径或审查结论。本书未在真实 PR 上做过审查实验、未运行过任何 Skill 或商业产品、未复现论文数字；凡涉及运行测试、发布平台审批、把本地结论同步到 forge 的步骤一律标 `[待实机核验]`。

## 本章 Recipe 导航

| ID | 解决的问题 | 可验证产物 | 主要资料 |
|---|---|---|---|
| `R07-01` | 每条发现级别随意、总评含糊、把模型结论当批准 | 定级口诀 + Verdict 对照表（含证据不足状态） | `S02` `S09` `S07` `S21` `S04` |
| `R07-02` | 证据不足却假装确定、或直接放行 | 证据不足声明模板（含 Review incomplete） | `S09` `S05` `S12` `S02` `S21` |
| `R07-03` | 把 nit 当级别、把 risk 一律降成小问题 | 类型 × 级别二维对照表 | `S09` `S06` `S05` `S21` `S02` |

---


## 本章 Codex 实例

标签 `rust-v0.172.0`。同一 PR 上的两档标记，加上一次写明「不是否决」的请求修改。

**R07-01 / R07-03 级别看后果，类型不是级别。** [PR #22668](https://github.com/openai/codex/pull/22668) 合入 [`bca18cba40a601bc462b7079a06ae486e41a3afa`](https://github.com/openai/codex/commit/bca18cba40a601bc462b7079a06ae486e41a3afa)。viyatb-oai 的 P1 是未沙箱的父进程读取命令选定的 CA 文件（见 `C06`，`proxy.rs` 审查时第 650 行）。同一轮的 P2 在 `codex-rs/cli/src/debug_sandbox.rs` 审查时第 304 行（[评论](https://github.com/openai/codex/pull/22668#discussion_r3312509951)）：

> **[P2] Mount the managed CA bundle in `codex debug landlock`**
>
> This debug route exports `SSL_CERT_FILE=$CODEX_HOME/proxy/ca-bundle.pem` but passes `None` to `create_linux_sandbox_command_args_for_permission_profile`; with granular restricted read roots, bwrap never binds that generated file into the sandbox, so MITM TLS fails only in this flow.

P1 的后果是可能读出策略排除的文件；P2 的后果是一条 debug 路径上 TLS 失败。两条都是风险，级别不同。Codex 审查用的是 P1 / P2，不是本书的 Blocker / Important / Minor。对照时：P1 这类信任边界问题在本书里会进 Blocker 或 Important，P2 这种单路径失败更接近 Important 或 Minor，映射不是上游术语。

**R07-02 请求修改可以是「还有新发现」，同时写明证据边界。** [PR #18077](https://github.com/openai/codex/pull/18077) 上 fcoury-oai 的[审查](https://github.com/openai/codex/pull/18077#pullrequestreview-4155514503)状态是 CHANGES_REQUESTED，正文却写：

> I am just requesting changes so you can review the new findings but I am ready to approve after your pass.

> These are not showstoppers, just food for thought.

本地 verdict 要写成「请求修改，阻塞项是新的测试发现；可发现性是后续，不是否决」。平台上的 Request changes 仍以 GitHub 事件为准，本书没有代点 `[待实机核验]`。

## R07-01 如何用 Blocker / Important / Minor 定级，并给出 Approve / Request Changes / Needs Discussion（或本地等价 Verdict）

### 要解决的问题

同一次审查里，把「并发下会重复退款」和「变量命名可以更好」都写成「建议修改」，作者无法判断先修哪条，合并闸门也失去意义。另一种失败是把总评写成「看起来还行」：既没说有没有已证实的阻塞项，也没说证据是否够，等于把决策推给下一个人。严重级别（severity）要按后果与阻塞程度定，合并建议 / 结论（verdict）要按「已完成的范围审查 + 未解决的级别 + 未知项」给，两者不能混为一谈；而本地 verdict 只是建议，不等于在代码托管平台（forge）上点击 Approve / Request changes（`S26`）。本 Recipe 交付一段定级口诀与一张 Verdict 对照表，且对照表必须含「证据不足 / 审查未完成（Review incomplete）」这一状态——它是判断缺口的状态，不是第四种审批事件。

### 适用前提

- 读者已经具备：`C05` 的双轴报告骨架（每条发现已有位置、触发、后果、证据）、`C06` 的五维与安全专项结论；能区分「已证实」与「待核实」。
- 本 Recipe 不覆盖：证据不足时如何写局限（属 `R07-02`）、发现类型与级别的解耦（属 `R07-03`）、评论措辞与发布（属 `C08`）、接收意见后的核实（属 `C09`）。本 Recipe 只负责「给每条发现定级、给总评定 Verdict」。

### 步骤

1. **先按后果定级，不按「改起来难不难」「是不是我喜欢」。** 三级固定：Blocker（可达的安全漏洞、数据损坏 / 丢失、核心链路不可用，阻塞合并）、Important（需求缺失、真实边界 / 兼容回归、关键行为缺有效验证、实质结构退化，合并前应修）、Minor（不影响契约的可选简化、清晰度或有依据的小收益，可忽略或独立跟进）。
   - **为什么这样做（引用 `S09` `S21`）**：本地 `code-review-skill`（`S09`，本地原创 MIT）的三级判定表正是这个口径；`S21`（Google The Standard of Code Review）给出上位原则——审查标准是「整体代码健康（code health）随时间提升」而非追求完美，非关键意见用 `Nit:` 标记、风格以风格指南为权威，所以「还可以更好」应落 Minor / nit，而不是无限推迟合并。
   - **常见走偏**：把「我不喜欢这个写法」定成 Important；或把可达的安全漏洞因为「还没被利用」降成 Minor。
   - 教学虚构：`src/refunds/store.ts` 进程内缓存导致并发重复退款 → 可达的资金 / 数据后果 → Blocker；`handler.ts` 吞掉错误 → Important；命名建议 → Minor。
   - `[待实机核验]`：真实后果的可达性与影响面需在读者仓库核验，本书未对真实 PR 执行。

2. **介绍上游另一套术语时保留原词并做对照。** `S02`（obra/superpowers requesting-code-review，MIT）按 **Critical / Important / Minor** 处理结果，与本书的 Blocker / Important / Minor 不是同一套命名：Critical 大致对应本书 Blocker，但**不要**把上游写成 Blocker，也不要把本书改成 Critical。对照表写明「上游保留其原词」。
   - **为什么这样做（引用 `S02` `S09`）**：写作指南要求「在介绍 Superpowers 时保留其 Critical / Important / Minor，并做对照，不要偷偷改写上游术语」；`S02` 的能力要点确为 Critical / Important / Minor，`S09` 为本地三级。
   - **常见走偏**：写成「Superpowers 也用 Blocker / Important / Minor」，或反过来把本书表格改成 Critical。
   - 说明：`S02` 同时要求把目标、规格、`BASE_SHA` / `HEAD_SHA`、风险与验证交给独立 reviewer，本 Recipe 只借其级别命名做对照，不展开发起流程（属 `C12`）。

3. **汇总成 Verdict：按「已完成的范围审查 + 未解决级别 + 未知项」四档给本地建议**——双轴已查、无已证实问题、无重大未知 → 批准（Approve）；仅 Minor、不影响契约 → 带小意见批准（Approve with minor comments）；任一未解决 Blocker / Important → 请求修改（Request changes，列必修编号）；缺关键规格、未读关键调用方、关键验证无法完成或只抽样 → 证据不足 / 审查未完成（`Review incomplete`），暂不给合并 Verdict、列补齐条件。`S07`（Anthropic knowledge-work-plugins，Apache-2.0）的输出含 Approve / Request Changes / Needs Discussion 的 Verdict，可并列出「需要讨论（Needs Discussion）」用于范围或设计待商定的情形。
   - **为什么这样做（引用 `S09` `S07` `S02`）**：`S09` 的 Verdict gates 就是这四档，`Review incomplete` 明确定为「状态，不是第四种审批事件」；`S07` 提供 Needs Discussion 这一档；`S02` 强调独立 reviewer 而非自审，提醒总评不能由作者的自我判断给出。
   - **常见走偏**：把 `Review incomplete` 当成「拒绝」或「没跑完所有工具所以不批」——它是「判断缺口是否影响结论」；低风险静态改动可以有 `Not run`，只要说明证据为何足够。
   - `[待实机核验]`：真实 PR 的总评与平台审批动作本书未执行。

4. **明确本地建议 ≠ forge 审批。** 写在报告最前：`Verdict` 是本地建议，表示「所审范围无合并阻碍」，不表示零风险，也不等于已在代码托管平台（forge）上点击了 Approve / Request changes / Comment（`S26`）；正式审批由必需审查人在平台上完成（平台语义见 `C08`）。
   - **为什么这样做（引用 `S09` `S26`）**：本地 `S09` 边界明确「本地 Verdict 是建议，不等于发布 GitHub Review；未获用户明确授权，不发布评论、不提交审批、不合并」；`S26`（GitHub Docs：Pull request reviews）定义 comment / approve / request changes 的平台语义。
   - **常见走偏**：把 Skill 输出里的 `Approve` 直接当成「已批准合并」写进 PR 状态。
   - **三入口分开**：`S07`（Anthropic 官方开源插件仓，Apache-2.0）与 Claude Code 文档里的本地 `/code-review`（`S14`）、Claude 市场 Code Review 插件（`S15`）是三个不同入口，不能混为同一个 `/code-review` 命令；本 Recipe 只借 `S07` 的 Verdict 档位，不加载任何插件、不发布任何 Review。

5. **把级别、类型、Verdict 写进同一份报告，轴内按严重程度排序，两轴同根因只计一次（衔接 `C05`）**；总评附「各级发现数」与「Unknown 项」，不因沉默表示通过。
   - **为什么这样做（引用 `S09` `S04`）**：本地 `S09` 要求按轴分组、轴内按严重程度排序、证据化结论；`S04`（addyosmani，MIT）的多轴审查结果也应可并入既有结构。
   - **常见走偏**：级别定了但报告里不排序，作者仍要自己找哪条最急。

### 输出模板

「定级口诀」与「Verdict 对照表」可直接复制。**必须有证据的字段**：必修编号、各级发现数、补齐条件；**可直接声明但须回指表行的字段**：触发条件、forge 语义。填入值均为「教学虚构」，不是真实 PR 结论。

```text
定级口诀（R07-01）
1. 先问后果，不问口味：可达安全漏洞／数据损坏／核心链路不可用 → Blocker
2. 需求缺失、边界回归、关键行为缺有效验证、结构退化 → Important
3. 不影响契约的可选简化／清晰度／小收益 → Minor（或 nit 标记，见 R07-03）
4. 没证据就别定级：待核实的写「未证实／局限」，不冒充缺陷（见 R07-02）
5. 上游 Superpowers（S02）保留 Critical / Important / Minor；本书与本地 Skill 用 Blocker / Important / Minor，做对照不改写
```

| 本地建议（verdict） | 触发条件 | 对应 forge 语义（`S26`） | 是否等于正式审批 |
|---|---|---|---|
| 批准（Approve） | 双轴已查、无已证实问题、无重大未知 | Approve（需审查人点击） | **否**，仅本地建议 |
| 带小意见批准（Approve with minor comments） | 仅 Minor、不影响契约 | Comment + Approve | **否** |
| 请求修改（Request changes） | 任一未解决 Blocker / Important，列必修编号 | Request changes | **否** |
| 需要讨论（Needs Discussion，`S07`） | 范围或设计待商定 | Comment（讨论） | **否** |
| **证据不足 / 审查未完成（Review incomplete）** | 缺关键规格、未读关键调用方、关键验证无法完成或只抽样 | **无对应审批事件；是状态** | **否**；暂不给合并 Verdict，列补齐条件 |

上游术语对照（保留原词，不改写）：

| 本书 / 本地 `S09`（MIT） | Superpowers `S02`（MIT） | 说明 |
|---|---|---|
| Blocker | **Critical** | 上游保留 Critical，不写成 Blocker |
| Important | Important | 同名 |
| Minor | Minor | 同名 |

表下规则（可复制）：「`Review incomplete` 是状态、不是第四种审批事件；判断依据是『缺口是否影响结论』，不是『是否跑完所有工具』。低风险静态改动允许 `Not run`，须说明证据为何足够。仅工程轴完成时可给该轴判断，但不能宣称整体 Approve（缺规格时尤其如此，`C05`）。」任何「批准」字样前都要带「本地建议」限定语。

```text
教学虚构填写示例（构造演示，非真实结论）：
F1 [Blocker] [Spec/Quality] store.ts:行号 — 并发重复退款；证据：可达调用链 + 并发反例（构造）
F2 [Important] [Quality] handler.ts:行号 — 错误被吞返回成功；证据：可达路径（构造）
F3 [Minor] [nit] handler.ts:行号 — 命名建议，可选
各级发现数：Blocker 1 / Important 1 / Minor 1；Unknown：隔离级别证据未齐
Verdict（本地建议）：Request changes — 必修 F1/F2 后复审；不等于 forge 上已点击 Request changes
注：以上行号、结论均为构造的教学演示，非真实 PR 结论。[待实机核验]
```

### 与 Skill / 工具的关系

- **可选用**：本地 `code-review-skill`（`S09`，本地原创 MIT）的三级判定与 Verdict gates（含 `Review incomplete`）是本 Recipe 主依据；`S02`（obra/superpowers，MIT）保留 Critical / Important / Minor 做对照、并要求独立 reviewer；`S07`（Anthropic knowledge-work-plugins，Apache-2.0）提供 Approve / Request Changes / Needs Discussion 的 Verdict 档位与结构化输出；`S04`（addyosmani，MIT）、`S05`（ponytail，MIT）的多轴 / 优先级结论可并入排序；`S21`（Google 官方文档）给出「代码健康 vs 完美」与 Nit 标记的上位原则；`S26`（GitHub Docs）用于划清平台语义。
- **不要做**：不改代码、不自动发布 Review、不把 AI 结论当合并批准（本地 `Approve` 不是 forge 审批）；不把 `Review incomplete` 当拒绝或橡皮图章（rubber stamp）；不改写 `S02` 的上游级别术语；不把三个 `code-review` 入口（`S07` / `S14` / `S15`）混为一个。
- **许可与取舍**：`S02` MIT、`S04` MIT、`S05` MIT、`S09` 本地原创 MIT；`S07` Apache-2.0（引用时标明许可，不把上游材料再授权）；`S21` / `S26` 为官方工程实践文档（非 Skill 许可口径）；`S14` / `S15` 为官方文档与产品页。取舍：本书以 `S09` 的三级与四档为准，`S02` 仅作术语对照、`S07` 仅补充 Needs Discussion 档位。以上为已核验能力要点概述，非整段摘录任何上游 `SKILL.md`；`S09` 只读引用。

### 验证

- [ ] 用一份真实或明确标注为教学虚构的 diff 走完步骤（本章为「教学虚构」，标注保留；行号、发现数、结论均为构造演示）。
- [ ] 每条发现都有位置、证据、级别（`F1 [Blocker]` / `F2 [Important]` / `F3 [Minor]`，均带 `file:line` 与证据）。
- [ ] Verdict 对照表含「证据不足 / Review incomplete」状态，且注明它是状态而非审批事件；每个 Verdict 都带「本地建议」限定语。
- [ ] 介绍 `S02` 时保留了 Critical / Important / Minor 并与本书三级对照，未偷偷改写；`S07` / `S14` / `S15` 三入口分开表述。
- [ ] 若未在真实 PR 上执行、未发布任何平台审批，保留 `[待实机核验]`，不删除标记充数。

### 资料

- `S02`（MIT）：Critical / Important / Minor 处理结果、独立 reviewer 子代理——上游术语对照与「总评不自审」依据。
- `S09`（本地原创 MIT）：Blocker / Important / Minor 三级判定、Verdict gates（含 `Review incomplete` 为状态）、本地 Verdict 非 forge 审批——本 Recipe 主依据。
- `S07`（Apache-2.0）：Approve / Request Changes / Needs Discussion 的 Verdict 与结构化输出——Needs Discussion 档位来源。
- `S21`（Google 官方工程实践文档）：代码健康随时间提升、非关键意见用 `Nit:` 标记、风格以风格指南为权威——定级上位原则。
- `S04`（MIT）：多轴审查结果可并入既有报告结构——排序与汇总背景。
- `S05`（MIT）：优先级结论只出完整报告——并入总评的背景。
- `S26`（GitHub Docs：Pull request reviews）：comment / approve / request changes 的平台语义——本地建议与正式审批的界线。
- `S14`（Claude Code 官方文档：本地 `/code-review`）：与 `S07` 并列的另一入口，仅用于辨析命名。
- `S15`（Claude 市场：Code Review 插件页）：与 `S07` 并列的另一入口，仅用于辨析命名。

---

## R07-02 如何处理证据不足：标“未证实/局限”，而不是假装确定或直接放行

### 要解决的问题

「没跑测试、没读全调用方、规格缺一条」时，审查者最常做两种错误动作：一是假装确定，把静态推断写成「已证实的 bug」并据此请求修改；二是因为「也没看出问题」就直接放行，把证据缺口悄悄抹平。两者都让 verdict 失去可信度。正确做法是把「已证实」与「未证实 / 局限」分开：无法复现不等于不存在，但未证实的问题只能列「待核实」，不能冒充缺陷（`S09`）；当缺口影响合并结论，给「证据不足 / 审查未完成（Review incomplete）」状态并列出补齐条件，而不是硬给通过。本 Recipe 交付一份证据不足声明模板，把 `Not run`、`Unknown`、局限和补齐条件写成可复制的字段。

### 适用前提

- 读者已经具备：`R07-01` 的定级与 Verdict 对照表、`C05` 的证伪再报告、`C06` 的安全专项局限声明；能区分「静态推断」「作者提供的日志」「本轮实跑」三类证据。
- 本 Recipe 不覆盖：如何把「待核实」逐条核实并关闭（属 `C09`）、AI 意见的误报 / 过度纠正识别（属 `C14`）、过载时的降级策略（属 `C18`）。本 Recipe 只处理「证据不足时如何诚实收尾」。

### 步骤

1. **给每条证据标来源类别**：关键代码 / 有效复现（本轮实跑）、静态推断、作者提供的日志或旧结果、未执行。本地 `S09` 要求「静态推断与实跑结果分开」「引用作者旧日志要标『作者提供』，不等于本轮实跑」。
   - **为什么这样做（引用 `S09` `S05`）**：本地整合 Skill 的运行证据规范要求记录命令、位置、版本 / 快照、exit code、pass / fail / skip 与未跑原因；`S05`（ponytail，MIT）要求每条发现带具体输入 / 情境、不写含混 consider、只出完整报告。
   - **常见走偏**：把作者 PR 描述里「测试已通过」直接抄成本轮验证结果。
   - `[待实机核验]`：本轮实跑的命令与 exit code 需真实执行，本书未运行。

2. **对信息不足的疑点，写「待核实」而非缺陷**：给最小实验（应失败 / 应通过的行为、命令建议），不计入已证实发现数，也不据此定 Blocker / Important。「无法复现不等于不存在，但未证实的问题只能列待核实，不能冒充缺陷」（`S09`）。
   - **为什么这样做（引用 `S09` `S12`）**：本地整合 Skill 的证伪再报告原则；`S12`（Anthropic 官方产品说明）强调多阶段自证伪与置信度、建议补丁须人批准后才应用，提醒不要给虚假精确的置信百分比。
   - **常见走偏**：写「疑似有并发问题，建议修复」——既没证据又给了行动，等于把未证实的推断当成求改依据。
   - 教学虚构：`tests/refunds.spec.ts` 缺并发反例，隔离级别证据未齐 → 记 `q [待核实]`，不并入 `F1` 的缺陷数（构造演示，非真实结论）。
   - `[待实机核验]`：最小实验需真实执行，本书未运行。

3. **判断缺口是否影响合并结论，分流两种收尾**：低风险静态改动、缺口不影响结论 → 可给该范围判断，但写明 `Not run` 与「为什么证据足够」；缺口影响结论（缺关键规格、未读关键调用方、关键验证无法完成、只抽样）→ `Review incomplete`，暂不给合并 Verdict。
   - **为什么这样做（引用 `S09` `S21`）**：本地 `S09` 的 Verdict gates 明确「`Review incomplete` 不是没跑所有工具就拒绝，而是判断缺口是否影响结论」；`S21`（Google 官方文档）的「代码健康随时间提升」提醒不要因不确定就无限推迟，也不要在不确证时硬给通过。
   - **常见走偏**：把 `Review incomplete` 当成「拒绝合并」或橡皮图章式「反正没证据就算通过」。

4. **写证据不足声明**：列清「缺哪条契约 / 哪个调用方 / 哪项验证」「如何补齐」「当前能给的结论」「局限」。安全相关的未证实项尤其要写明「没有实时审计证据就不宣称『无漏洞』」（`S09`）。不写「未发现问题」当通过，也不写「已验证通过」。
   - **为什么这样做（引用 `S05` `S09` `S02`）**：`S05` 只出完整报告、不写含糊措辞；本地 `S09` 要求 Unknown / Questions 单列、范围外旧债另列；`S02`（Superpowers，MIT）要求把风险与验证交给独立 reviewer，缺口应显式而非默默略过。
   - **常见走偏**：声明只写「证据不足」四个字，不给补齐条件，作者无法行动。

5. **补齐后按原编号复审、更新审查对象**（新规格、新 HEAD 或新验证结果都使原结论失效），不把旧的 Unknown 直接改成「满足 / 已证实」；实跑项才从 `Not run` 变为带 exit code 的结果。
   - **为什么这样做（引用 `S09`）**：本地整合 Skill 明确「原结论只适用于原版本，不能照搬到新 head」「只改了源码没运行则说『已修改、未验证』，不是『已修好』」。
   - **常见走偏**：作者补了一句口头说明，审查者不核验就把 Unknown 改成满足。
   - `[待实机核验]`：复审与补齐动作需在真实流程执行，本书未对真实 PR 执行。

### 输出模板

「证据不足声明模板」可直接复制。**必须有证据或具体可执行描述的字段**：补齐条件、最小实验、发现位置、Unknown 原因；**可直接声明的字段**：`Not run` 原因。填入值均为「教学虚构」，不是真实 PR 结论。

```text
证据不足声明（R07-02）—— 教学虚构：acme/ledger-api PR #128，版本 f4e5d6a
Verdict（本地建议）：证据不足 / Review incomplete —— 暂不给合并 Verdict，不等于 forge 审批事件
已证实发现：F1 [Blocker] store.ts:行号（并发重复退款，证据：可达调用链 + 反例，构造演示）
未证实 / 待核实（不计入缺陷数）：
  q1 [待核实] store.ts:行号 —— 缺事务隔离级别证据；最小实验：并发重复请求反例，应回传首次结果 [必须带证据：命令／用例建议]
  q2 [待核实] tests/refunds.spec.ts:行号 —— 现有用例均为串行，缺并发路径；补齐：有效失败测试 [必须带证据]
Not run：并发压测、mutation、动态扫描（本书未运行任何命令）[待实机核验]
Unknown / 局限：docs/refund-idempotency.md 未定义隔离级别；未读全部隐式调用方；无实时审计证据，不宣称「无漏洞」
补齐条件 [必须带证据]：① 规格补隔离级别 ② 并发反例与有效失败测试 ③ 相关调用方清单
当前能给的结论：工程轴正确性／安全／架构／性能／测试已静态核查；规格轴验收点 1 标 Unknown，不判满足
注：以上行号、条款、结论均为构造的教学演示，非真实 PR 结论；凡实跑项一律保留 [待实机核验]。
```

配套句式（可复制）：「本条标『未证实 / 局限』，不计作已证实发现，也不代表已排除；补齐『规格补隔离级别 + 并发反例验证』后按原编号复审。」禁止出现「已验证通过」「未发现问题」这类把缺口抹平的措辞；`Verdict` 前必须带「本地建议」限定语。

### 与 Skill / 工具的关系

- **可选用**：本地 `code-review-skill`（`S09`，本地原创 MIT）的「证伪再报告」「运行证据规范」「`Review incomplete` 状态」「Unknown / Questions 单列」是本 Recipe 主依据；`S05`（ponytail，MIT）只出完整报告、不写含混 consider；`S02`（Superpowers，MIT）要求把风险与验证交给独立 reviewer（缺口显式化）；`S12`（Anthropic 官方产品说明）提供置信度与自证伪原则；`S21`（Google 官方文档）提供「代码健康 vs 完美」的收束原则。
- **不要做**：不改代码、不自动发布 Review、不把 AI 结论当合并批准；不把静态推断写成「已实测发现」、不写伪精确置信百分比、不把 `Review incomplete` 当拒绝或橡皮图章；不因未跑测试就宣称「无漏洞」或「零风险」。
- **许可与取舍**：`S05` MIT、`S02` MIT、`S09` 本地原创 MIT（只读或只出报告）；`S12` 官方产品说明（非 Skill 许可口径，版本敏感性高）；`S21` 官方工程实践文档。取舍：本书采用 `S09` 的「静态推断与实跑分开」「作者旧日志标『作者提供』」，比一句「证据不足」更可复核。以上为能力要点概述，非整段摘录；本书未在真实 PR 上做过审查实验，也未运行任何 Skill 或商业产品。

### 验证

- [ ] 用一份真实或明确标注为教学虚构的 diff 走完步骤（本章为「教学虚构」，标注保留；行号、条款、结论均为构造演示）。
- [ ] 每条发现都有位置、证据、级别（`F1` 带 `file:line` 与 `[Blocker]`；`q1/q2` 明确不计入缺陷数并带位置）。
- [ ] 声明模板含 `Review incomplete`、`Not run`、`Unknown / 局限`、补齐条件四部分；全文无「已验证通过」「未发现问题」等抹平措辞。
- [ ] 静态推断、作者提供、本轮实跑三类证据已分开标注，实跑项保留 `[待实机核验]`。
- [ ] 若未实际执行审查、未运行命令，保留 `[待实机核验]`，不删除标记充数。

### 资料

- `S09`（本地原创 MIT）：证伪再报告、运行证据规范（命令 / 版本 / exit code / 未跑原因）、`Review incomplete` 状态、Unknown / Questions 单列——本 Recipe 主依据。
- `S05`（MIT）：只出完整报告、不写含混 consider、每条发现带具体输入 / 情境——「不假装确定」的措辞口径。
- `S12`（Anthropic 官方产品说明）：多阶段自证伪、置信度、建议补丁须人批准——不写伪精确百分比的依据。
- `S02`（MIT）：把风险与验证交给独立 reviewer——缺口显式化依据。
- `S21`（Google 官方工程实践文档）：代码健康随时间提升、非关键意见用 `Nit:`——不因不确定无限推迟、也不硬给通过的收束原则。

---

## R07-03 如何把发现类型（bug / risk / nit）与严重级别解耦

> **大纲补充约束**：nit 不是级别；安全风险也可能是 Blocker。

### 要解决的问题

「nit 不是级别」「安全风险也可以是 Blocker」这两句话，专门纠正一种常见混淆：把发现类型（finding type）——bug / risk / nit——当成严重级别（severity）用。于是「这只是个 nit」被拿来给一条真实边界回归降级，或「risk 嘛，不是已复现的 bug」被拿来把越权路径压成 Minor。类型描述「问题是什么性质」，级别衡量「后果多大、是否阻塞」，二者是两条正交的轴；`nit`（吹毛求疵）只能作类型或评论前缀，不是一个严重级别名。本 Recipe 交付一张「类型 × 级别」二维对照表，明确每个组合是否合法、如何举证，并把「同一根因只用一个类型 + 一个级别」写成规则。

### 适用前提

- 读者已经具备：`R07-01` 的三级定级与 Verdict、`R07-02` 的证据分流；知道 `C08` 会用这些标签写紧凑评论。
- 本 Recipe 不覆盖：评论里的 Nit / Optional / FYI 前缀措辞（属 `C08`）、紧凑评论模板（属 `C08`）、定级口诀本身（属 `R07-01`）。本 Recipe 只负责「把类型与级别解耦」。

### 步骤

1. **先把两个维度分别写死**：类型 = bug（已证实的错误行为）/ risk（未证实的潜在风险或攻击路径）/ nit（吹毛求疵，不影响契约的可选项）；级别 = Blocker / Important / Minor。报告里用两个独立字段，例如 `bug [Important]`、`risk [Blocker]`、`nit [Minor]`，不允许只写其中一个当全部。
   - **为什么这样做（引用 `S09` `S06`）**：本地 `S09` 明确「`bug` / `risk` / `nit` 单行格式，类型不替代严重级别」；`S06`（caveman-review，Apache-2.0）的紧凑发现类型正是 bug / risk / nit，且「安全与架构解释不得为了压缩而牺牲」。
   - **常见走偏**：写 `nit` 就默认等于 Minor、写 `risk` 就默认轻于 `bug`——这是把类型当级别。
   - 教学虚构：`risk [Blocker]` 可用于「不可信输入跨越信任边界的越权退款路径」，即使尚未复现，后果足以阻塞（构造演示，非真实结论）。

2. **逐组合判定合法性**：bug 可跨 Blocker / Important / Minor（视后果）；risk 可跨三级（视潜在后果与置信度，未证实仍可因后果定 Blocker，但要标「待核实 / 局限」，衔接 `R07-02`）；nit 基本只在 Minor 且须写明「不影响契约」，一旦「nit」背后是真实回归，就必须改判为 bug + 相应级别。
   - **为什么这样做（引用 `S09` `S21`）**：本地 `S09` 的三级判定按后果而非按标签；`S21`（Google 官方文档）规定「非关键意见用 `Nit:` 标记」，即 nit 的前提就是非关键——若关键，就不是 nit。
   - **常见走偏**：把「错误被吞返回成功」标成 `nit [Minor]`，只因为改动小；实际是 Important 的 bug。
   - `[待实机核验]`：可达性与后果判定需在真实代码核验。

3. **给「nit 升格」设触发条件**：出现契约变化、错误结果、可达安全路径、缺有效验证任一项，立即从 nit 改判为 bug / risk 并重定级；不能用「顺手提一下」把真实问题塞进 nit 列表。`S05`（ponytail，MIT）不写风格口味、不写含混 consider，正是为避免这类稀释。
   - **为什么这样做（引用 `S05` `S09`）**：`S05` 优先级为正确、安全、真实负载等，不含风格口味；本地 `S09` 要求「不为了套模板堆字」「不把十个 nit 掩盖规格缺失」。
   - **常见走偏**：报告里十个 nit、零个 bug，看起来很勤奋，实际漏了规格缺失（该情形在 `C18` 展开）。

4. **与上游术语对照，避免二次混淆**：`S02`（Superpowers，MIT）的 Critical / Important / Minor 是**级别**，与 bug / risk / nit 这套**类型**不是同一维度；介绍时保留上游原词，不把 Critical 混进类型列，也不把 nit 写成级别。
   - **为什么这样做（引用 `S02` `S09`）**：写作指南要求保留 `S02` 上游级别术语；本地 `S09` 明确类型与级别正交。
   - **常见走偏**：做出一张把 Critical 和 bug 并列当选项的表。

5. **把类型与级别一起带进 `C08` 的评论模板**：行首保留轴标记与严重级别，类型只作性质说明；安全 / 架构解释不因「risk / nit」标签被压缩掉（`S06`）。同一根因只用一个编号、一个类型、一个级别，另轴为引用（`C05`）。
   - **为什么这样做（引用 `S06` `S09`）**：`S06` 的紧凑格式保留 `bug` / `risk` / `nit` 作类型、并规定安全解释不牺牲；本地 `S09` 要求同根因同编号。
   - **常见走偏**：同一处并发重复退款在规格轴写 `bug`、在质量轴又写 `risk`，制造两条同类发现。

### 输出模板

「类型 × 级别二维对照表」可直接复制。**必须有证据的字段**：每个「合法」格的可达路径、后果、触发条件；**须给改判去向的字段**：「不合法」格。填入值均为「教学虚构」，不是真实 PR 结论。

| 类型 \ 级别 | Blocker | Important | Minor |
|---|---|---|---|
| `bug`（已证实错误） | 合法：可达安全漏洞 / 数据损坏 / 核心链路不可用 [必须带证据] | 合法：真实边界 / 兼容回归、错误被吞 [必须带证据] | 合法：不影响契约的小偏差 [必须带证据] |
| `risk`（潜在风险 / 攻击路径） | 合法：越权、注入等后果足以阻塞，标「待核实 / 局限」[必须带证据] | 合法：潜在回归但后果可控 [必须带证据] | 合法：低后果风险提示 [必须带证据] |
| `nit`（吹毛求疵） | **不合法**：出现契约 / 安全 / 错误结果即改判 bug 或 risk | **不合法**：同上 | 合法：唯一默认区间，写明「不影响契约」[必须带证据] |

```text
解耦规则（R07-03）
1. 类型与级别是两个字段：bug [Important] / risk [Blocker] / nit [Minor]，不得互相替代
2. nit 不是级别名，只是类型或评论前缀；安全风险（risk）也可以是 Blocker
3. nit 升格触发：契约变化／错误结果／可达安全路径／缺有效验证 → 改判 bug 或 risk 并重定级
4. Superpowers（S02）的 Critical / Important / Minor 是级别，保留原词；不与 bug/risk/nit 并列
5. 同一根因只用一个编号 + 一个类型 + 一个级别；另轴为引用
```

```text
教学虚构填写示例（构造演示，非真实结论）：
F1 bug [Blocker] [Spec/Quality] store.ts:行号 — 并发重复退款（可达+反例，构造）
F2 bug [Important] [Quality] handler.ts:行号 — 错误被吞返回成功（可达，构造）
F3 risk [Blocker] [Quality/security] handler.ts:行号 — 未校验资源归属的越权退款路径；标「待核实／局限」，安全解释不压缩
F4 nit [Minor] [Quality/maintainability] handler.ts:行号 — 命名建议，不影响契约，可选
注：以上行号、结论均为构造的教学演示，非真实 PR 结论 [待实机核验]。
```

配套句式（可复制）：「本条为 `risk` 类型但定 `[Blocker]`，因为后果是可达的越权退款；类型不替代级别，且尚未复现故标『待核实 / 局限』（`R07-02`）。」

### 与 Skill / 工具的关系

- **可选用**：本地 `code-review-skill`（`S09`，本地原创 MIT）的紧凑评论格式（类型不替代级别、安全解释另附细节）与三级判定；`S06`（caveman-review，Apache-2.0）提供 bug / risk / nit 三类紧凑发现与「安全与架构解释不压缩」；`S05`（ponytail，MIT）不含风格口味，用于「nit 升格」判据；`S02`（Superpowers，MIT）保留 Critical / Important / Minor 做级别对照；`S21`（Google 官方文档）给出 Nit 标记的上位规则。
- **不要做**：不改代码、不自动发布 Review、不把 AI 结论当合并批准；不把 `nit` 当级别、不把 `risk` 一律降级、不把 `S02` 的 Critical 改写或混进类型列；不用一堆 nit 掩盖规格缺失。
- **许可与取舍**：`S06` Apache-2.0（引用时标明许可，不把上游材料再授权）；`S05` MIT、`S02` MIT、`S09` 本地原创 MIT；`S21` 官方工程实践文档。取舍：本书以 `S09` 的「类型不替代级别」为准，`S06` 只提供紧凑格式的类型命名与「不压缩解释」约束，两者一致。以上为已核验能力要点概述，非整段摘录任何上游 `SKILL.md`；`S06` 的紧凑评论模板在 `C08` 展开，本 Recipe 只做解耦。

### 验证

- [ ] 用一份真实或明确标注为教学虚构的 diff 走完步骤（本章为「教学虚构」，标注保留；行号、结论均为构造演示）。
- [ ] 每条发现都有位置、证据、级别，且同时写了类型与级别两个字段（`bug [Blocker]` 等）。
- [ ] 对照表覆盖 3 类型 × 3 级别的全部 9 格，标出「不合法」格与 nit 升格触发条件；至少给出一例 `risk [Blocker]` 说明安全风险可为 Blocker。
- [ ] `nit` 未在任何地方被当作级别名；`S02` 的 Critical / Important / Minor 保留原词且未与 bug / risk / nit 并列。
- [ ] 若未在真实 PR 上执行，保留 `[待实机核验]`，不删除标记充数。

### 资料

- `S09`（本地原创 MIT）：紧凑评论的 `bug` / `risk` / `nit` 类型不替代严重级别、安全解释另附细节、同根因同编号——解耦主依据。
- `S06`（Apache-2.0）：压缩式审查的 bug / risk / nit 三类、安全与架构解释不得为压缩牺牲——类型命名来源。
- `S05`（MIT）：优先级为正确 / 安全 / 真实负载，不含风格口味、不写含混 consider——「nit 升格」判据。
- `S21`（Google 官方工程实践文档）：非关键意见用 `Nit:` 标记——nit 前提是「非关键」的依据。
- `S02`（MIT）：Critical / Important / Minor 为级别，保留原词——避免与类型列混用的对照。
