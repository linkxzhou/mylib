# 代码审查 Cookbook

> **当前阶段**：阶段 2——正文已落盘，`chapters/` 下为 5 篇 / 18 章 / **54 个 Recipe** + 附录 `A1`–`A3`。阶段 1 的五份元文档继续作为结构、资料与写作规范的依据。
> **仍未完成**：未在真实 PR 上做过审查实验，未运行过任何 Skill 或商业审查产品，未做有 / 无 Skill 对照评测；正文里的 `[待实机核验]` 与「教学虚构」标记不得删除充数。
> **资料核验基准**：2026-11-27（Asia/Shanghai）。
> **目标仓库位置**：`/Volumes/my/github/mylib/cookbook/code-review/`（与 `cookbook/comfyui/` 等并列的独立书目，互不覆盖）。

---

## 本书定位与边界

本书面向需要把代码审查做成**可重复、可分级、可协作**实践的工程师、技术负责人，以及开始用 Agent / Skill 辅助审查的团队。它不是某一款 Skill 的说明书扩写，而是一本以问题为导向的 cookbook：先建立人工审查的核心判断力，再把经典工程实践与 AI / Skill 工作流组合起来。

规划材料来自四类已核验来源：Google / Microsoft / GitHub / Anthropic / OpenAI 等官方指南与文档、代码审查专题书与含重要审查章节的经典软工书、2023–2026 年关于 LLM 审查效果的论文，以及 skills.sh 上可核对 `SKILL.md` 的高质量审查类 Skill。完整条目见 [SOURCES.md](SOURCES.md)，章节结构见 [OUTLINE.md](OUTLINE.md)。

### 读者对象

1. **日常改动的作者与审查者**：需要写小而可审的 PR、做双轴（规格兑现 vs 工程质量）判断、写出可执行的评论，并在收到意见后先核实再修改。
2. **开始使用 AI 审查的工程师**：需要为独立 reviewer 或 Agent 准备 brief，核验而非盲从模型意见，并分清 Copilot / Codex / Claude / Gemini / Bugbot 等产品的能力边界。
3. **制定团队审查制度的负责人**：需要设定严重级别与合并建议、把 lint/CI 从人类判断中剥离，并处理安全、机密、许可与审查疲劳。

### 必须守住的硬边界

1. **先人工判断，后工具辅助**：经典实践（小改动、提升代码健康、评论分级、先理解再评论）是主体；Skill 与 AI 产品是加速器，不是替代人类对意图与设计权衡的责任。
2. **严格区分三类审查**：人工审查、AI 辅助审查、纯自动审查。后两者必须保留 human-in-the-loop；不得把自动评论写成“已批准合并”。
3. **无实测不伪造**：本书至今未对任何真实 PR 执行审查，也未运行 Skill 或商业审查产品。后续 Agent 凡未亲手核验的案例结论、误报率、审查耗时，不得写成“已实测通过”；`S41`–`S44` 的量化数字须打开论文原文、注明版本后才可写入。
4. **热度口径分离**：GitHub **仓库 Stars** 与 skills.sh **单 Skill 安装量**不可混用；数字必须带核验日期与出处，不得沿用口头约数。
5. **许可与机密留痕**：引用 Skill 须标明上游许可与取舍；不得把密钥、未公开代码或客户数据送进不恰当的审查通道；不得整段摘录受版权保护的书籍正文。
6. **默认只读**：正文只给可粘贴文本与模板，不改代码、不发布 Review、不执行 `git add` / `commit` / `push`（除非用户另行明确要求）。

### 与本地 `code-review-skill` 的关系

仓库中已有本地整合 Skill：[`/Volumes/my/github/mylib/skills/code-review-skill/`](../../skills/code-review-skill/README.md)。它把双轴审查、独立 reviewer 上下文包、核实意见后再修改等实践收成三种模式，默认只读、不自动改代码或发布 Review。

本书**引用并对照**该 Skill，也把它与 mattpocock、Superpowers、Addy Osmani、Ponytail、Caveman、Anthropic 官方与 Sentry 安全审查等来源一并比较，但：

- 不复制或修改 `skills/code-review-skill/` 目录；
- 不把该 Skill 写成唯一方案；
- 正文若引用其清单或模板，须标明这是本地整合结果，并指向其 `references/sources.md` 中的上游取舍。

各章的事实例子来自公开仓库 [openai/codex](https://github.com/openai/codex)，对照官方最新稳定标签 `rust-v0.172.0`（提交 `3d86e43b075adeba2193ec5c22ac92f55afd82e6`，2026-11-23）。每章「本章 Codex 实例」给出可在该标签上 `git show` 的合入提交，以及 PR 上的公开评论。审查当时的短 SHA 若不是该标签的祖先，正文会写明。Recipe 里仍标「教学虚构」的 `acme/ledger-api` PR #128 是句式演练：其中的 BASE / HEAD、文件、行号、命令输出与耗时都是构造值。引用公开评论不等于本书重跑了那次审查。

---

## 推荐学习路线

| 读者目标 | 建议阅读路径 | 关键输出物 |
|---|---|---|
| **先建立人工审查判断力** | [C01](chapters/C01-purpose.md)（目的与原则）→ [C02](chapters/C02-author-preparation.md)（作者准备）→ [C03](chapters/C03-reviewer-flow.md)（花费控制）→ [C04](chapters/C04-what-to-look-for.md)（该看什么）→ [C07](chapters/C07-severity-verdict.md)（定级）→ [C08](chapters/C08-comment-craft.md)（评论） | 一次有范围、有分级、有合并建议的人工审查 |
| **把规格与质量分开审** | [C05](chapters/C05-dual-axis.md)（双轴）→ [C06](chapters/C06-quality-gates.md)（五维与安全专项）→ [C07](chapters/C07-severity-verdict.md) → [C17](chapters/C17-handoff.md)（测试/重构交接） | 规格轴与工程轴分列、同根因交叉引用的报告 |
| **收到意见后不盲从** | [C09](chapters/C09-receiving-feedback.md)（核实协议）→ [C11](chapters/C11-disagreement.md)（分歧）→ [C14](chapters/C14-human-ai.md)（核验 AI 意见） | 接受 / 部分接受 / 反驳 / 超出范围的分流记录 |
| **把 AI / Skill 接入现有流程** | [C12](chapters/C12-review-brief.md)（brief）→ [C13](chapters/C13-skill-selection.md)（Skill 组合与命名冲突）→ [C14](chapters/C14-human-ai.md) → [C15](chapters/C15-tooling-landscape.md)（产品边界）→ [C16](chapters/C16-security-license.md)（安全与许可） | 可交给独立 reviewer 或 Agent 的上下文包，以及人工复核清单 |
| **设计团队制度** | [C02](chapters/C02-author-preparation.md) + [C03](chapters/C03-reviewer-flow.md) + [C10](chapters/C10-team-policy.md)（SLA 与所有权）→ [C15](chapters/C15-tooling-landscape.md)（自动审查触发策略）→ [C18](chapters/C18-antipatterns.md)（反模式） | 审查 SLA、门禁与“AI 不能单独合并”的书面约定 |

---

## 文件导航

| 文件 | 作用 |
|---|---|
| [OUTLINE.md](OUTLINE.md) | 5 篇 / 18 章 / 54 个 Recipe + 附录 `A1`–`A3`。含稳定章节 ID、问题导向 Recipe、优先级与资料映射。 |
| [SOURCES.md](SOURCES.md) | 50 条已核验资料（`S01`–`S50`），含官方文档、书籍、Skill、论文与产品页，以及按章节的反向索引。 |
| [WRITING_GUIDE.md](WRITING_GUIDE.md) | 写作模板、术语中英对照、写作包（`WP1`–`WP6`）的 Done 条件与防幻觉清单。 |
| [RESEARCH_NOTES.md](RESEARCH_NOTES.md) | 检索词与渠道、淘汰来源、`/code-review` 命名冲突、未决问题。 |
| [chapters/](chapters/) | 阶段 2 正文：18 个章节文件 + [appendix.md](chapters/appendix.md)。 |

### 章节索引

| 篇 | 章节 |
|---|---|
| 篇 1 审查的目的与人工基本功 | [C01](chapters/C01-purpose.md) 目的、标准与权衡 · [C02](chapters/C02-author-preparation.md) 作者准备 · [C03](chapters/C03-reviewer-flow.md) 审查者流程与花费控制 · [C04](chapters/C04-what-to-look-for.md) 该看什么 |
| 篇 2 双轴审查、质量门与评论艺术 | [C05](chapters/C05-dual-axis.md) 规格 vs 质量双轴 · [C06](chapters/C06-quality-gates.md) 五维质量门与安全专项 · [C07](chapters/C07-severity-verdict.md) 定级、证据与合并建议 · [C08](chapters/C08-comment-craft.md) 评论艺术与紧凑评论 |
| 篇 3 收到意见之后，以及团队制度 | [C09](chapters/C09-receiving-feedback.md) 核实协议 · [C10](chapters/C10-team-policy.md) 制度、SLA 与所有权 · [C11](chapters/C11-disagreement.md) 分歧、礼貌与学习 |
| 篇 4 AI 与 Skill 协作审查 | [C12](chapters/C12-review-brief.md) 准备 brief · [C13](chapters/C13-skill-selection.md) 选择、组合与命名冲突 · [C14](chapters/C14-human-ai.md) 人机协同与风险边界 · [C15](chapters/C15-tooling-landscape.md) 工具链、产品与自动化边界 · [C16](chapters/C16-security-license.md) 安全、机密与许可 |
| 篇 5 交接、排错与反模式 | [C17](chapters/C17-handoff.md) 与测试/整理/重构 Skill 交接 · [C18](chapters/C18-antipatterns.md) 排错、反模式与反满 |
| 附录 | [appendix.md](chapters/appendix.md)：`A1` 术语中英对照 · `A2` Skill 对照表 · `A3` 资料索引用法 |

### 各章 Codex 实例

标签一律是 `rust-v0.172.0`。下表只列各章主例；审查当时、但不在该标签历史上的提交，写在对应章节里。

| 章 | 公开 PR | 标签上的合入提交 | 这条材料示范的审查动作 |
|---|---|---|---|
| C01 | [#13860](https://github.com/openai/codex/pull/13860) | `bc24017d64829d0b97b8bc6ed529a389e1e8bc1b` | 带着 experimental 疑问和 Nit 仍然批准 |
| C02 | [#18076](https://github.com/openai/codex/pull/18076) / [#18077](https://github.com/openai/codex/pull/18077) | `4167628622a0af70374a7a6c44a547a99b5075eb` / `f1c963d77eabe02b0ebb26bea1d117ca14ffed9c` | 按栈切片；改动放错片会被要求挪回 |
| C03 | [#12334](https://github.com/openai/codex/pull/12334) / [#18077](https://github.com/openai/codex/pull/18077) | `60cd0cf75eb29798c71bdfd80f1625e69a26d58d` / `f1c963d77eabe02b0ebb26bea1d117ca14ffed9c` | 没看完就停；无关 diff 先剔除 |
| C04 | [#6467](https://github.com/openai/codex/pull/6467) | `a941ae76327d5ef4212571173fdd8af01f0c5cf5` | 命名和注释对着已有协议，prompt 放到仓库既有目录 |
| C05 | [#12252](https://github.com/openai/codex/pull/12252) | `bb0ac5be70fcef5f418abf77955e96e39add2f30` | 规格不变量和一条 nit 分开；squash 上三方 diff 与两点 diff 相同 |
| C06 | [#22668](https://github.com/openai/codex/pull/22668) / [#63266](https://github.com/openai/codex/pull/63266) | `bca18cba40a601bc462b7079a06ae486e41a3afa` / `14314df0799ce1d02d90c40145b2aa1dbe617ca6` | 安全 P1 单独写后果；性能对着真实的元数据往返 |
| C07 | [#22668](https://github.com/openai/codex/pull/22668) / [#18077](https://github.com/openai/codex/pull/18077) | `bca18cba40a601bc462b7079a06ae486e41a3afa` / `f1c963d77eabe02b0ebb26bea1d117ca14ffed9c` | P1 与 P2 分后果；请求修改可以写明不是否决 |
| C08 | [#6467](https://github.com/openai/codex/pull/6467) / [#13860](https://github.com/openai/codex/pull/13860) / [#22668](https://github.com/openai/codex/pull/22668) | `a941ae76327d5ef4212571173fdd8af01f0c5cf5` / `bc24017d64829d0b97b8bc6ed529a389e1e8bc1b` / `bca18cba40a601bc462b7079a06ae486e41a3afa` | FYI 写原因，Nit 标前缀，安全后果不压缩掉 |
| C09 | [#12334](https://github.com/openai/codex/pull/12334) / [#12252](https://github.com/openai/codex/pull/12252) | `60cd0cf75eb29798c71bdfd80f1625e69a26d58d` / `bb0ac5be70fcef5f418abf77955e96e39add2f30` | 回复写明改了哪个不变量；超出本 PR 的写 Follow-up |
| C10 | [#31675](https://github.com/openai/codex/pull/31675) / [#39089](https://github.com/openai/codex/pull/39089) | `20e5edfa74d44b2e767fa52a1d3769a4f65d49fa` / `31f23b6022ead6b2c01613c5eff0741370cc73a6` | CODEOWNERS 补路径；贡献政策写明不审外部 PR；CI 有单独的阻塞入口 |
| C11 | [#6467](https://github.com/openai/codex/pull/6467) / [#7769](https://github.com/openai/codex/pull/7769) / [#18077](https://github.com/openai/codex/pull/18077) | `a941ae76327d5ef4212571173fdd8af01f0c5cf5` / `cb9a189857c881b04520f8636492795a473eaf7d` / `f1c963d77eabe02b0ebb26bea1d117ca14ffed9c` | 风格回到协议；设计分歧给出方法形状；正向评论带测试观察 |
| C12 | [#12252](https://github.com/openai/codex/pull/12252) / [#61199](https://github.com/openai/codex/pull/61199) | `bb0ac5be70fcef5f418abf77955e96e39add2f30` / `94fc72960265bcd80b0dbda249dde104cae2bdd3` | PR 正文当 brief；`AGENTS.md` 写短的、可判定的规则 |
| C13 | [#12334](https://github.com/openai/codex/pull/12334) | `60cd0cf75eb29798c71bdfd80f1625e69a26d58d` | 通用审查和单文件安全审查分成两遍 |
| C14 | [#22668](https://github.com/openai/codex/pull/22668) / [#14942](https://github.com/openai/codex/pull/14942) | `bca18cba40a601bc462b7079a06ae486e41a3afa` / `347c6b12ec63e8fe41e1dce6b00cca83dd2dba67` | 复审点名 head 和未关闭项；拒绝机器人 P1 时若无反例，不算已证伪 |
| C15 | [#62489](https://github.com/openai/codex/pull/62489) | `d52a39b307b77e81cd272d08189341d944542b82` | 仓库内的 Guardian review 预算；不给产品打分 |
| C16 | [#25731](https://github.com/openai/codex/pull/25731) / [#18004](https://github.com/openai/codex/pull/18004) | `df7818c7d138ad081f5bd1fa584646c116da7022` / `18d61f6923896aa273ae9a369d423ac75dd8963a` | PAT 留在内部类型；漏洞走 SECURITY.md |
| C17 | [#12252](https://github.com/openai/codex/pull/12252) / [#18076](https://github.com/openai/codex/pull/18076) | `bb0ac5be70fcef5f418abf77955e96e39add2f30` / `4167628622a0af70374a7a6c44a547a99b5075eb` | 未跑的测试和放错片的改动分别交接 |
| C18 | [#12334](https://github.com/openai/codex/pull/12334) / [#12252](https://github.com/openai/codex/pull/12252) | `60cd0cf75eb29798c71bdfd80f1625e69a26d58d` / `bb0ac5be70fcef5f418abf77955e96e39add2f30` | 没看完就停；没跑的测试写成局限 |

**现在包含**：openai/codex 在 `rust-v0.172.0` 历史上的公开提交、PR 与审查评论，用作每章的实例。**仍不包含**：本书自己跑出来的审查实验数据、自动发布的 Review、运行时依赖或安装脚本、插图与截图。仓库里不存放 Codex 源码克隆。

---

## 继续工作如何开始

1. 先读 [WRITING_GUIDE.md](WRITING_GUIDE.md) 与本页的硬边界，再确认要改的是哪一章；按 [OUTLINE.md](OUTLINE.md) 的稳定章节 ID 与 Recipe ID 修改，不要擅自重编号。需拆合 Recipe 时先改 `OUTLINE.md`、同步 [SOURCES.md](SOURCES.md) 的反向索引与 `WRITING_GUIDE.md` 的写作包。
2. 引用资料只用 [SOURCES.md](SOURCES.md) 中的 `Sxx`；需要新来源时先按写作指南补核验条目（链接、分类、日期、可达 / 读到正文）。
3. 保留 `[待实机核验]`。仍标「教学虚构」的演练不要改成真实 PR；已经换成 Codex 提交的段落不要再标「教学虚构」。论文量化数字、产品评测排名、未读书籍章节不得凭摘要写入。
4. 剩余可做的工作：在真实 PR 上做审查对照实验、按 `S09` 的 `tests/scenarios.md` 做有 / 无 Skill 评测、补齐 [RESEARCH_NOTES.md](RESEARCH_NOTES.md#未决问题) 中的未决问题；这些完成前不得把效果写成已验证。
5. 不要修改本目录以外的 cookbook、也不要改动 `skills/code-review-skill/`；不要执行 `git add` / `commit` / `push`，除非用户另行明确要求。
