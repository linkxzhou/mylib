# 资料索引

> **核验基准**：2026-11-27（Asia/Shanghai）。
> **口径**：GitHub **仓库 Stars** 来自当日 `cursor-github` 的 `get_repository`（`stargazers_count`）；skills.sh **单 Skill 安装量** 来自当日页面 schema.org `userInteractionCount`，并记下页面展示文案（如 `943.8K`）。二者不可互换，也不可把用户消息里的约数当成已核实值。
> **可达 vs 读到正文**：`curl`/`WebFetch` 得到 HTTP 200 且实际抽取到标题/正文要点的，标「读到正文」。HTTP 200 但仅核到题名页或目录的，会写明范围。HTTP 403 的官方页可保留，标「可达但本环境未读到正文」。HTTP 404 的条目已删除或更换。

每个条目包含：稳定 ID、名称、完整 URL、分类、用途与映射章节、核验方式、版本敏感性。书籍只记录书目信息与对全书的贡献点，不摘录受版权保护的正文。

## 使用说明

- 正文用 `Sxx` 引用，不要粘贴易失效的口头热度。
- 章节与资料的双向映射以本文件与 [OUTLINE.md](OUTLINE.md) 为准。
- Skill 条目同时给出市场页（安装量）与仓库中的 `SKILL.md` 路径（能力依据）；仓库 Stars 属于整个仓库，不是单个 Skill 的星标。

---

## Skill

### S01 mattpocock/code-review（双轴审查）

- **链接**：市场页 <https://www.skills.sh/mattpocock/skills/code-review> ；仓库 <https://github.com/mattpocock/skills> ；`SKILL.md` <https://github.com/mattpocock/skills/blob/main/skills/engineering/code-review/SKILL.md>
- **分类**：Skill
- **许可**：仓库 SPDX 为 MIT（`LICENSE` 存在）。
- **热度（2026-11-27）**：仓库 Stars **333,799**；skills.sh 安装量 **943,793**（页面展示 `943.8K`）。用户先前提到的「约 92.2 万 / 约 33 万 Stars」是更早约数，以本次数值为准。
- **读过的能力要点**：对用户给出的固定点与 `HEAD` 做三方（`...`）diff；并行子代理分别审查 **Standards**（是否符合仓库文档化规范，并带一套 Fowler 气味基线，仓库文档优先）与 **Spec**（是否兑现源 issue/规格）；无规格时可跳过规格轴。要求子代理使用全新上下文窗口。默认做审查聚合，不是自动改代码工具。
- **与用户原列表的差异**：路径在仓库中为 `skills/engineering/code-review/`，不是仓库根下的 `skills/code-review/`。
- **Git 定位**：默认分支 `main`；该 `SKILL.md` 最近一次触及提交为 `7739eaed7f8f3915437a8def198a6d0d7206dbc7`（2026-10-29 18:24，Asia/Shanghai，提交时间戳为 UTC）。
- **用途与映射**：`C05` `C12` `C13`
- **核验**：skills.sh 与 raw `SKILL.md` HTTP 200 并读到正文；Stars 经 GitHub API。
- **版本敏感性**：高。Skill 流程与气味基线可能随仓库更新。

### S02 obra/superpowers：requesting-code-review

- **链接**：<https://www.skills.sh/obra/superpowers/requesting-code-review> ；仓库 <https://github.com/obra/superpowers> ；`SKILL.md` <https://github.com/obra/superpowers/blob/main/skills/requesting-code-review/SKILL.md>
- **分类**：Skill
- **许可**：MIT。
- **热度（2026-11-27）**：仓库 Stars **327,723**；安装量 **294,353**（展示 `294.4K`）。
- **读过的能力要点**：在完成任务、大功能或合并前，把目标、规格、`BASE_SHA`/`HEAD_SHA`、风险与验证交给**独立 reviewer 子代理**；按 Critical / Important / Minor 处理结果。强调不要用当前会话自己审自己。默认不对外发送，除非用户另有流程。
- **Git 定位**：`main`；该路径最近一次触及提交 `bb92a77741419a4ab5f06e711a283343f1ada0c3`（2026-10-10 08:28，Asia/Shanghai）。该提交是一次较大的发布提交，不代表正文当天被单独重写。
- **用途与映射**：`C07` `C09` `C12` `C13`
- **核验**：市场页与 `SKILL.md` 正文已读；Stars 经 GitHub API。
- **版本敏感性**：高。

### S03 obra/superpowers：receiving-code-review

- **链接**：<https://www.skills.sh/obra/superpowers/receiving-code-review> ；`SKILL.md` <https://github.com/obra/superpowers/blob/main/skills/receiving-code-review/SKILL.md>
- **分类**：Skill
- **许可**：与 S02 同仓库，MIT。
- **热度（2026-11-27）**：安装量 **252,102**（展示 `252.1K`）。Stars 计在同一仓库（见 S02）。
- **读过的能力要点**：收到审查意见后先验证再修改，尤其当意见含混或技术上可疑时；避免盲目接受。应与 S02 配套。
- **用途与映射**：`C09` `C11` `C14`
- **核验**：市场页与 `SKILL.md` 正文已读。
- **版本敏感性**：高。

### S04 addyosmani/code-review-and-quality（五维质量门）

- **链接**：<https://www.skills.sh/addyosmani/agent-skills/code-review-and-quality> ；仓库 <https://github.com/addyosmani/agent-skills> ；`SKILL.md` <https://github.com/addyosmani/agent-skills/blob/main/skills/code-review-and-quality/SKILL.md>
- **分类**：Skill
- **许可**：MIT。
- **热度（2026-11-27）**：仓库 Stars **120,661**；安装量 **96,293**（展示 `96.3K`）。
- **读过的能力要点**：在合并前对正确性、可读性、架构、安全、性能做多轴审查；适用于自审、审其他 Agent 或人类提交的代码。篇幅较长，清单更全，但仍须与仓库规范对照，不能当成普遍强制标准。
- **用途与映射**：`C04` `C06` `C07`
- **核验**：市场页与 `SKILL.md` 正文已读；Stars 经 GitHub API。
- **版本敏感性**：高。

### S05 ponytail-review（只出报告）

- **链接**：<https://www.skills.sh/dietrichgebert/ponytail/ponytail-review> ；仓库 <https://github.com/DietrichGebert/ponytail> ；`SKILL.md` <https://github.com/DietrichGebert/ponytail/blob/main/skills/ponytail-review/SKILL.md>
- **分类**：Skill
- **许可**：MIT。
- **热度（2026-11-27）**：仓库 Stars **199,528**；安装量 **79,874**（展示 `79.9K`）。
- **读过的能力要点**：优先级为正确、安全、真实负载下是否站得住、风险逻辑是否有测试、是否够快、是否精简。要求读被改代码的调用方，而不是只看 diff。每条发现需要具体输入/情境。**这是用户要求的报告，完整给出；不直接改代码。** 无风格口味、不写含混的 “consider”。
- **用途与映射**：`C03` `C06` `C07` `C13`
- **核验**：市场页与 `SKILL.md` 正文已读；Stars 经 GitHub API。
- **版本敏感性**：高。

### S06 JuliusBrussee/caveman-review（紧凑发现）

- **链接**：<https://www.skills.sh/juliusbrussee/caveman/caveman-review> ；仓库 <https://github.com/JuliusBrussee/caveman> ；`SKILL.md` <https://github.com/JuliusBrussee/caveman/blob/main/skills/caveman-review/SKILL.md>
- **分类**：Skill
- **许可**：Apache-2.0。
- **热度（2026-11-27）**：仓库 Stars **123,143**；安装量 **445,930**（展示 `445.9K`）。安装量高于用户原列表中除 mattpocock 以外的全部 Skill，是本次补充的高热候选。
- **读过的能力要点**：压缩式审查，一条发现一行，包含位置、问题与修复；类型包括 bug / risk / nit。安全与架构解释不得为了压缩而牺牲。适合需要可粘贴短评论的场景；完整报告仍应另存证据。
- **用途与映射**：`C08` `C13`
- **核验**：市场页与 `SKILL.md` 正文已读；Stars 经 GitHub API。
- **版本敏感性**：高。

### S07 Anthropic knowledge-work-plugins：code-review

- **链接**：<https://www.skills.sh/anthropics/knowledge-work-plugins/code-review> ；仓库 <https://github.com/anthropics/knowledge-work-plugins> ；`SKILL.md` <https://github.com/anthropics/knowledge-work-plugins/blob/main/engineering/skills/code-review/SKILL.md>
- **分类**：Skill（Anthropic 官方开源插件仓之一，面向 Claude Cowork / 知识工作，**不是** Claude Code 内置 `/code-review` 的同一份文件）
- **许可**：Apache-2.0。
- **热度（2026-11-27）**：仓库 Stars **37,121**；安装量 **10,342**（展示 `10.3K`）。
- **读过的能力要点**：从安全、性能、正确性、可维护性审查变更；可接受 PR URL 或文件路径。输出含 Critical Issues、Suggestions、What Looks Good，以及 Approve / Request Changes / Needs Discussion 的 Verdict。连接源码托管后可拉 diff 与 CI 状态。
- **命名冲突**：名称也是 `code-review` / `/code-review`，与 Claude Code 文档中的本地命令及官方插件可能互相遮盖。见 `C13` 与 [RESEARCH_NOTES.md](RESEARCH_NOTES.md)。
- **用途与映射**：`C06` `C07` `C13` `C15`
- **核验**：市场页与 `SKILL.md` 正文已读；Stars 经 GitHub API。
- **版本敏感性**：高。

### S08 getsentry/security-review

- **链接**：<https://www.skills.sh/getsentry/skills/security-review> ；仓库 <https://github.com/getsentry/skills> ；`SKILL.md` <https://github.com/getsentry/skills/blob/main/skills/security-review/SKILL.md>
- **分类**：Skill
- **许可**：Apache-2.0。
- **热度（2026-11-27）**：仓库 Stars **1,202**；安装量 **25,020**（展示 `25.0K`）。Stars 不高，但 Skill 正文完整，且定位为可独立运行的安全专项审查。
- **读过的能力要点**：系统检查注入、XSS、认证授权、密码学等问题，并按置信度报告。适合作为与通用审查分开的第二遍，避免安全发现被风格意见淹没。
- **用途与映射**：`C06` `C16`
- **核验**：市场页与 `SKILL.md` 正文已读；Stars 经 GitHub API。
- **版本敏感性**：高。

### S09 本地整合 Skill：code-review-skill

- **链接**：[`/Volumes/my/github/mylib/skills/code-review-skill/`](../../skills/code-review-skill/README.md)（只读引用，本 cookbook 不复制该目录）
- **分类**：Skill（本地整合，非市场热度榜）
- **许可**：该包原创文字为 MIT；其 `references/sources.md` 说明上游分别为 MIT / Apache-2.0，借鉴不等于再授权。
- **读过的能力要点**：三种模式——执行审查、发起独立审查、核实审查意见。默认只读；严重级别统一为 Blocker / Important / Minor；可输出完整报告或紧凑 PR 评论；缺测/假绿交 `tester-skill`，局部整理交 `simplify-code`，结构性重构交 `code-refactor`。包内静态测试不能替代真实 PR 评测。
- **用途与映射**：`C05` `C07` `C09` `C13` `C17`；全书与该 Skill 的关系见 [README.md](README.md#与本地-code-review-skill-的关系)。
- **核验**：2026-11-27 在用户机器上只读打开 `README.md`、`SKILL.md`、`references/sources.md`。
- **版本敏感性**：中。随本地包更新。

---

## 官方文档与工程实践

### S10 Anthropic：Claude Code Best Practices

- **链接**：<https://www.anthropic.com/research/claude-code-best-practices>
- **分类**：官方文档
- **用途与映射**：`C12` `C14` `C15`。关键点包括：用另一个 Claude 或 `/clear` 做独立审查；headless 模式可作主观 lint；可让 Claude 处理已有审查评论，但须人工满意后再提交。
- **核验**：HTTP 200，读到正文。文首日期为 Apr 18, 2025，后续实践以 S13/S14 为准。
- **版本敏感性**：中高。

### S11 Anthropic：Redesigning source control at Anthropic

- **链接**：<https://www.anthropic.com/research/redesigning-source-control>
- **分类**：官方文档
- **用途与映射**：`C14` `C10`。描述内部仍由人审查每个变更请求，但人更多看**意图**而不是逐行阅读；也提到对抗性审查可能把系统推向过度防御，需要有经验的工程师约束。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：中。

### S12 Anthropic：Claude Code Security（防御侧安全能力）

- **链接**：<https://www.anthropic.com/news/claude-code-security>
- **分类**：官方文档 / 产品说明
- **用途与映射**：`C06` `C14` `C16`。强调多阶段自证伪、严重级别与置信度；建议补丁须人批准后才应用。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：高。产品能力会变。

### S13 Claude Code 官方文档：Code Review（PR / 插件）

- **链接**：<https://code.claude.com/docs/en/code-review>
- **分类**：官方文档
- **用途与映射**：`C13` `C15`。官方 PR 审查工作流与插件安装说明；与 S07、S14 不是同一入口，写作时必须分开引用。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：高。

### S14 Claude Code 官方文档：本地 `/code-review`

- **链接**：<https://code.claude.com/docs/en/code-review-local>
- **分类**：官方文档
- **用途与映射**：`C13` `C15`。说明捆绑的本地 `/code-review` 技能，用于审查本地分支或给定路径，与 GitHub 插件式审查不同。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：高。

### S15 Claude 市场：Code Review 插件页

- **链接**：<https://claude.com/marketplace/plugins/code-review>
- **分类**：产品页
- **用途与映射**：`C13` `C15`。用于对照官方插件命名与安装入口。
- **核验**：HTTP 200，读到页面标题与产品说明。
- **版本敏感性**：高。

### S16 OpenAI：ChatGPT Learn — Code review

- **链接**：<https://learn.chatgpt.com/docs/code-review>
- **分类**：官方文档
- **用途与映射**：`C12` `C14` `C15`。Codex `/review` 审查本地 Git 变更，报告优先级发现且**不修改工作树**；PR 场景使用 Code Review 插件。官方明确要求对照 diff、预期行为与测试后再采信发现。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：高。

### S17 OpenAI：Review GitHub pull requests with Codex

- **链接**：<https://learn.chatgpt.com/docs/third-party/github>
- **分类**：官方文档
- **用途与映射**：`C12` `C15` `C10`。`@codex review`、自动审查、以及在 `AGENTS.md` 中写 `## Code Review Rules`；规则不能代替测试、分支保护与必需审批。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：高。

### S18 OpenAI Help Center：Review pull requests with Codex

- **链接**：<https://help.openai.com/en/articles/20001552-review-pull-requests-with-codex>
- **分类**：官方文档
- **用途与映射**：`C14` `C15`。再次强调先对照相关代码再依赖生成的 findings，可请 Codex 准备修复但提交前必须人工检查。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：高。

### S19 OpenAI：Custom instructions with AGENTS.md

- **链接**：<https://learn.chatgpt.com/docs/agent-configuration/agents-md>
- **分类**：官方文档
- **用途与映射**：`C12`。仓库级与目录级 Code Review Rules 的放置方式。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：中高。

### S20 Google Engineering Practices 总目录

- **链接**：<https://google.github.io/eng-practices/>
- **分类**：官方文档
- **用途与映射**：第 1 篇总引用；作者指南与审查者指南的入口。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：中。公开子集，不等于 Google 内部现行全部政策。

### S21 Google：The Standard of Code Review

- **链接**：<https://google.github.io/eng-practices/review/reviewer/standard.html>
- **分类**：官方文档
- **用途与映射**：`C01` `C07` `C11`。核心原则：审查标准是**整体代码健康随时间提升**，而不是追求完美；非关键意见用 “Nit:” 标记；风格以风格指南为权威。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：中。

### S22 Google：How to write code review comments

- **链接**：<https://google.github.io/eng-practices/review/reviewer/comments.html>
- **分类**：官方文档
- **用途与映射**：`C08` `C11`。对事不对人、解释原因、在“指出问题”与“给出具体改法”之间取平衡；用 Nit / Optional / FYI 标明强度；只存在于审查工具里的解释通常应回到代码本身。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：中。

### S23 Google：CL 作者指南

- **链接**：<https://google.github.io/eng-practices/review/developer/>
- **分类**：官方文档
- **用途与映射**：`C02` `C09`。作者如何写说明、拆分改动、处理评论。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：中。

### S24 Google：Small CLs

- **链接**：<https://google.github.io/eng-practices/review/developer/small-cls.html>
- **分类**：官方文档
- **用途与映射**：`C02` `C03`。自包含的最小改动；约 100 行通常合理、约 1000 行通常过大（这是指南判断，不是硬配额）；审查者可以只因为太大而拒绝。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：中。

### S25 Google：What to look for in a code review

- **链接**：<https://google.github.io/eng-practices/review/reviewer/looking-for.html>
- **分类**：官方文档
- **用途与映射**：`C04` `C06`。设计、功能、复杂性、测试、命名、注释、风格、文档等审查维度。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：中。

### S26 GitHub Docs：Pull request reviews

- **链接**：<https://docs.github.com/en/pull-requests/reference/pull-request-reviews>
- **分类**：官方文档
- **用途与映射**：`C08` `C10` `C15`。PR review 的平台语义（comment / approve / request changes 等）。
- **核验**：请求 <https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/reviewing-changes-in-pull-requests/about-pull-request-reviews> 时 HTTP 200 并**重定向**到上述最终 URL。引用请用最终地址。
- **版本敏感性**：中高。文档信息架构会变。

### S27 Microsoft Engineering Fundamentals Playbook：Process Guidance

- **链接**：<https://microsoft.github.io/code-with-engineering-playbook/code-reviews/process-guidance/>
- **分类**：官方文档
- **用途与映射**：`C10` `C03`。小而聚焦的 PR、自动化检查、审查 SLA 等过程建议。源仓库：<https://github.com/microsoft/code-with-engineering-playbook>
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：中。这是 Microsoft 对外的 engagement playbook，不是全公司唯一强制政策。

### S28 Microsoft Playbook：Reviewer Guidance

- **链接**：<https://microsoft.github.io/code-with-engineering-playbook/code-reviews/process-guidance/reviewer-guidance/>
- **分类**：官方文档
- **用途与映射**：`C04` `C08`。审查者应关注正确性、设计、可读性、测试与安全。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：中。

### S29 Go Wiki：Code Review Comments

- **链接**：<https://go.dev/wiki/CodeReviewComments>
- **分类**：官方文档（语言社区官方 wiki）
- **用途与映射**：`C04` `C08`。作为「把语言惯例交给权威文档，而不是每次审查重发明风格」的范例。不要把 Go 惯例外推到其他语言。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：中。

---

## 官方书籍与经典书籍

### S30 Software Engineering at Google（免费 HTML / 官方书页）

- **链接**：全书入口 <https://abseil.io/resources/swe-book> ；第 9 章 Code Review <https://abseil.io/resources/swe-book/html/ch09.html> ；Google Research 书目页 <https://research.google/pubs/software-engineering-at-google/>
- **分类**：官方书籍
- **书目**：Titus Winters、Tom Manshreck、Hyrum Wright 编，O'Reilly，2020。Abseil 页说明该书以 CC BY-NC-ND 4.0 提供免费 HTML/PDF。O'Reilly 图书馆页 <https://www.oreilly.com/library/view/software-engineering-at/9781492082781/> 在本环境返回 HTTP 403，**可达但未读到正文**，故以 Abseil 与 Google Research 页为准。
- **对 cookbook 的贡献**：把代码审查写成规模化工程实践（工具化、小改动、可读性与知识传播），为 `C01` `C03` `C10` 提供组织级语境。只引用观点与章节定位，不整章摘录。
- **用途与映射**：`C01` `C03` `C10`
- **核验**：Abseil 入口与 ch09、Google Research 页 HTTP 200 并读到正文/章节页。
- **版本敏感性**：低（2020 年书）；内部工具细节可能过时。

### S31 Best Kept Secrets of Peer Code Review

- **链接**：SmartBear 提供的 PDF <https://static1.smartbear.co/smartbear/media/pdfs/best-kept-secrets-of-peer-code-review_redirected.pdf>
- **分类**：经典书籍（出版方资料）
- **书目**：题名页载明作者 Jason Cohen、Steven Teleki、Eric Brown；PDF 元数据页数为 159（与常见 164 页装帧可能因封面/空白页不同，不以口传页数为准）。本环境只读取题名页以核验作者与书名，**未摘录正文**。
- **对 cookbook 的贡献**：同行评审的过程、速度与缺陷发现等经典议题，服务 `C03` `C10`。其中案例数据（如 Cisco）必须回看原书/原报告再引用，本阶段正文不得直接复述具体统计。
- **用途与映射**：`C03` `C10`
- **核验**：HTTP 200，PDF 可下载；用 `pdfinfo`/`pdftotext` 核到题名页。
- **版本敏感性**：低。较早期实践书，需与现代异步 PR 流程对照，不能原样照搬检查单。

### S32 Code Complete, 2nd Edition

- **链接**：Microsoft Press Store <https://www.microsoftpressstore.com/store/code-complete-9780735619678> ；作者书目页 <https://stevemcconnell.com/books/>
- **分类**：经典书籍
- **书目**：Steve McConnell，Microsoft Press，第 2 版（商店页标题为 *Code Complete, 2nd Edition*）。Pearson 目录页 <https://www.pearson.com/en-us/subject-catalog/p/code-complete/P200000000453/9780735636972> 亦可到达。
- **对 cookbook 的贡献**：可读性、复杂性、构建期质量与同行评审意识，服务 `C04` `C06`。不是审查流程专书。
- **用途与映射**：`C04` `C06`
- **核验**：Microsoft Press 与作者页 HTTP 200，读到书目页。
- **版本敏感性**：低。第 2 版年代较早。

### S33 The Art of Readable Code

- **链接**：O'Reilly 图书馆目录 <https://www.oreilly.com/library/view/the-art-of/9781449318482/> ；通稿页 <https://www.oreilly.com/pub/pr/2942>
- **分类**：经典书籍
- **书目**：Dustin Boswell、Trevor Foucher，O'Reilly。书名与作者在 John Ousterhout 的官方书籍页（见 S34）中被点名交叉确认。本环境访问上述两个 O'Reilly URL 均返回 HTTP 403，**可达但未读到出版社正文**，因此出版年等字段留待后续打开官方目录后再补，本条不填写未读到的出版日期。
- **对 cookbook 的贡献**：帮助审查者把「读不懂」翻译成具体的命名/结构/测试问题，服务 `C04` `C08`。主题范围以已核验的书名与通行书目描述为限，不引用未读章节。
- **用途与映射**：`C04` `C08`
- **核验**：两个官方 URL HTTP 403；书名/作者经 S34 页面交叉确认。
- **版本敏感性**：低。

### S34 A Philosophy of Software Design

- **链接**：作者官方页 <https://stanford.edu/~ouster/cgi-bin/aposd.php>
- **分类**：经典书籍
- **书目**：John Ousterhout。官方页确认第二版于 2021 年 7 月发行。
- **对 cookbook 的贡献**：复杂度、模块边界与「深模块」等设计判断，服务 `C04` `C06` 中的架构/复杂性讨论；不是审查流程书。
- **用途与映射**：`C04` `C06` `C17`
- **核验**：HTTP 200，读到作者官方页正文。
- **版本敏感性**：低（以第 2 版为准）。

### S35 Peer Reviews in Software: A Practical Guide

- **链接**：InformIT / Addison-Wesley 书目 <https://www.informit.com/store/peer-reviews-in-software-a-practical-guide-9780201734850> ；作者书目 <https://karlwiegers.com/books.html>
- **分类**：经典书籍
- **书目**：Karl E. Wiegers，Addison-Wesley，ISBN 978-0-201-73485-0。InformIT 页可用于核验书目；作者页可作补充。该书较早期，部分流程偏正式会议式评审。
- **对 cookbook 的贡献**：评审角色、准备、记录与跟进，服务 `C10` `C03`。
- **用途与映射**：`C03` `C10`
- **核验**：InformIT HTTP 200，读到书目页。
- **版本敏感性**：低。需标明与现代 PR 工具流的差异。

### S36 Accelerate

- **链接**：IT Revolution 产品页 <https://itrevolution.com/product/accelerate/>
- **分类**：经典书籍
- **书目**：Nicole Forsgren、Jez Humble、Gene Kim，IT Revolution。讨论软件交付绩效与相关能力，而非逐步教如何写一条 PR 评论。
- **对 cookbook 的贡献**：把审查延迟、批量大小、主干开发与交付绩效联系起来，服务 `C03` `C10`。引用具体发现时必须回到原书/DORA 报告，本阶段不复述统计数字。
- **用途与映射**：`C03` `C10`
- **核验**：HTTP 200，读到官方产品页。
- **版本敏感性**：中。后续 DORA 报告可能更新指标语境。

### S37 Looks Good to Me: Constructive Code Reviews

- **链接**：Manning 官方页 <https://www.manning.com/books/looks-good-to-me>
- **分类**：经典书籍 / AI 时代专书（2024 年审查专题书，含当代协作语境）
- **书目**：Adrienne Braganza，前言 Scott Hanselman，Manning Publications，2024-11-28，ISBN 9781633438125，官方页载明 352 页。副标题为 Constructive code reviews。
- **对 cookbook 的贡献**：当代代码审查的沟通、建设性反馈与团队文化；是少数以审查本身为全书主题且出版于 AI 普及期的书。具体「AI 专章」细节需后续打开 Manning 目录/样章后再写，本阶段只把该书作为审查专题书收录，不编造章节内容。
- **用途与映射**：`C08` `C11` `C14`
- **核验**：HTTP 200，读到官方页 schema.org Book 元数据与书目区正文。
- **版本敏感性**：中。

### S38 Clean Code: A Handbook of Agile Software Craftsmanship

- **链接**：InformIT / Pearson <https://www.informit.com/store/clean-code-a-handbook-of-agile-software-craftsmanship-9780132350884>
- **分类**：经典书籍
- **书目**：Robert C. Martin，Pearson（Robert C. Martin Series），页面记载 Published Aug 1, 2008，Copyright 2009，ISBN-13 978-0-13-235088-4，464 页。
- **对 cookbook 的贡献**：命名、函数、注释与气味等「什么样的代码更可审」；**不是**审查流程书，且部分建议有争议。引用时须标明这是工艺观点，不能当成团队强制规范，也不得把书中例子写成当前仓库的审查结论。
- **用途与映射**：`C04` `C08`
- **核验**：HTTP 200，读到 InformIT 书目页与目录（未摘录正文论述）。
- **版本敏感性**：低。2008/2009 年书。

---

## 论文与研究

### S39 Modern Code Review: A Case Study at Google

- **链接**：Google Research <https://research.google/pubs/modern-code-review-a-case-study-at-google/>
- **分类**：论文
- **书目**：Caitlin Sadowski、Emma Söderberg、Luke Church、Michal Sipko、Alberto Bacchelli，ICSE-SEIP 2018。
- **用途与映射**：`C01` `C03` `C10`。现代代码审查的工具化、异步、小改动等经验研究。引用量化结果时必须回到论文，本阶段大纲不复述具体百分比。
- **核验**：HTTP 200，读到官方研究页。
- **版本敏感性**：低。

### S40 Expectations, Outcomes, and Challenges of Modern Code Review

- **链接**：Microsoft Research <https://www.microsoft.com/en-us/research/publication/expectations-outcomes-and-challenges-of-modern-code-review/>
- **分类**：论文
- **书目**：Alberto Bacchelli、Christian Bird，ICSE 2013（研究页 citation 日期 2013-05-01）。
- **用途与映射**：`C01` `C04`。核心洞见是：期望常是找缺陷，实际收益还包含代码改进、知识传递与团队可见性；理解变更语境是主要难点。
- **核验**：HTTP 200，读到 Microsoft Research 书目页元数据与摘要信息。
- **版本敏感性**：低。

### S41 Evaluating Large Language Models for Code Review

- **链接**：<https://arxiv.org/abs/2505.20206>
- **分类**：论文
- **书目**：Umut Cihan、Arda İçöz、Vahid Haratian、Eray Tüzün，arXiv:2505.20206，citation date 2025-05-26。
- **用途与映射**：`C14`。用于讨论 LLM 审查能力与可靠性，引用任何准确率数字必须回到论文表格，不得转述二手摘要。
- **核验**：HTTP 200，读到 arXiv 题录与作者信息。
- **版本敏感性**：中。可能有修订版。

### S42 SWR-Bench: Assessing LLM Performance in Real-World Code Review Comment Generation

- **链接**：<https://arxiv.org/abs/2509.01494>
- **分类**：论文
- **书目**：Zhengran Zeng 等，arXiv:2509.01494，citation date 2025-09-01。正式题名以 arXiv 页为准（不是某些二手摘要里的宽泛标题）。
- **用途与映射**：`C14` `C18`。真实世界评论生成评测，服务「AI 评论质量」讨论。
- **核验**：HTTP 200，读到 arXiv 题录。
- **版本敏感性**：中。

### S43 Are LLMs Reliable Code Reviewers? Systematic Overcorrection in Requirement Conformance Judgement

- **链接**：<https://arxiv.org/abs/2603.00539>
- **分类**：论文
- **书目**：Haolin Jin、Huaming Chen，arXiv:2603.00539，citation date 2026-02-28。
- **用途与映射**：`C05` `C14`。针对「是否符合需求」判断中的系统性过度纠正，直接支持「核实而非盲从」与双轴中规格轴的风险讨论。
- **核验**：HTTP 200，读到 arXiv 题录。
- **版本敏感性**：中。

### S44 Is Agentic Code Review Helpful? Mining Developers' Feedback to CodeRabbit Reviews in the Wild

- **链接**：<https://arxiv.org/abs/2607.03316>
- **分类**：论文
- **书目**：Hong Yi Lin、Mingzhao Liang、Patanamon Thongtanunam、Kla Tantithamthavorn，arXiv:2607.03316，citation date 2026-07-03。
- **用途与映射**：`C14` `C15` `C18`。野外开发者对代理式审查评论的反馈。引用拒评率等数字必须回到论文；不得把该文写成对某一产品的广告或全面否定。
- **核验**：HTTP 200，读到 arXiv 题录。
- **版本敏感性**：中。

---

## 产品与工具页

### S45 GitHub Copilot code review（概念页）

- **链接**：<https://docs.github.com/en/copilot/concepts/agent-capabilities/agent-powered-workflows-and-operations/code-review>
- **分类**：产品页 / 官方文档
- **用途与映射**：`C14` `C15`。官方明确：Copilot 不能保证发现所有问题，有时会出错；必须仔细核验，并以人类审查补充。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：高。

### S46 在 PR 生命周期中使用 Copilot code review

- **链接**：<https://docs.github.com/en/copilot/tutorials/use-copilot-code-review-across-the-pull-request-lifecycle>
- **分类**：官方文档
- **用途与映射**：`C15` `C10`。手动 vs 自动（打开时 / draft / 每次推送）的适用场景；建议 draft 阶段先处理高置信问题，再交给人类看设计与产品影响。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：高。

### S47 用自定义指令改进 Copilot code review

- **链接**：<https://docs.github.com/en/copilot/tutorials/customize-code-review>
- **分类**：官方文档
- **用途与映射**：`C12`。`.github/copilot-instructions.md`、路径级 `*.instructions.md`、`AGENTS.md`；指令从**源分支**读取；应短、具体、可迭代，并承认非确定性。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：高。

### S48 Gemini Code Assist：在 GitHub 上审查代码

- **链接**：<https://docs.cloud.google.com/gemini/docs/code-review/review-repo-code>
- **分类**：产品页 / 官方文档
- **用途与映射**：`C15`。企业侧 GitHub 审查能力。消费版 GitHub 集成的下线见 S50，不得把已下线形态写成当前默认。
- **核验**：HTTP 200，读到正文。
- **版本敏感性**：高。

### S49 Gemini Code Assist：自定义与风格指南

- **链接**：审查行为自定义 <https://docs.cloud.google.com/gemini/docs/code-review/customize-repo-review> ；风格指南 <https://docs.cloud.google.com/gemini/docs/code-review/style-guide>（从 `developers.google.com/gemini-code-assist/docs/code-review-style-guide` 重定向而来）
- **分类**：官方文档
- **用途与映射**：`C12` `C15`。`.gemini/config.yaml`、评论严重度阈值、`.gemini/styleguide.md` 等。
- **核验**：HTTP 200，读到正文；记录重定向。
- **版本敏感性**：高。

### S50 Cursor Bugbot、PR-Agent、CodeRabbit 与 CodeGuru 边界

本组把「工具对照」常用入口收在一条下，避免把某一商业产品写成唯一方案。分项链接均已在 2026-11-27 访问：

- Cursor Bugbot 文档：<https://cursor.com/docs/bugbot> （HTTP 200，读到文档页；用于 `C15` 的 PR 自动找缺陷场景，不作广告。）
- 开源 PR-Agent 仓库：<https://github.com/The-PR-Agent/pr-agent> （2026-11-27 Stars **16,701**，SPDX MIT；仓库说明它**不是** Qodo 免费托管档。用于 `C15`。）
- Qodo 将 PR-Agent 交还社区的说明：<https://www.qodo.ai/blog/qodo-is-handing-pr-agent-over-to-the-community/> （HTTP 200，读到正文；写作时必须区分开源项目与托管产品。）
- CodeRabbit 文档入口：<https://docs.coderabbit.ai/> （HTTP 200，读到文档首页；与 S44 对照使用，不把文档声称写成实测效果。）
- Amazon CodeGuru Reviewer 可用性变更：<https://docs.aws.amazon.com/codeguru/latest/reviewer-ug/codeguru-reviewer-availability-change.html> （HTTP 200，读到正文。官方写明：自 **2025-11-07** 起不能创建新的仓库关联，只能用于既有关联；并指向 Amazon Q Developer / Amazon Inspector 作为相近能力。不得把 CodeGuru Reviewer 写成可新接入的默认方案。）

- **分类**：产品页
- **用途与映射**：`C15` `C16` `C18`
- **核验**：见上。Stars 仅对开源 PR-Agent 仓库给出。
- **版本敏感性**：很高。商业产品与维护状态变化快。

---

## 按章节的反向索引

| 章节 | 资料 |
|---|---|
| C01 | S20 S21 S30 S39 S40 |
| C02 | S23 S24 |
| C03 | S05 S24 S27 S30 S31 S35 S36 S39 |
| C04 | S04 S25 S28 S29 S32 S33 S34 S38 S40 |
| C05 | S01 S09 S43 |
| C06 | S04 S05 S07 S08 S12 S25 S32 S34 |
| C07 | S02 S04 S05 S07 S09 S21 |
| C08 | S06 S22 S26 S28 S29 S33 S37 S38 |
| C09 | S02 S03 S09 S23 |
| C10 | S11 S17 S26 S27 S30 S31 S35 S36 S39 S46 |
| C11 | S03 S21 S22 S37 |
| C12 | S01 S02 S10 S16 S17 S19 S47 S49 |
| C13 | S01 S02 S05 S06 S07 S09 S13 S14 S15 |
| C14 | S03 S10 S11 S12 S16 S18 S37 S41 S42 S43 S44 S45 |
| C15 | S07 S10 S13 S14 S15 S16 S17 S18 S26 S44 S45 S46 S48 S49 S50 |
| C16 | S08 S12 S50 ；并回看各 Skill 许可（S01–S09） |
| C17 | S09 S34 |
| C18 | S42 S44 S50 |
| A1–A3 | 本文件与 [WRITING_GUIDE.md](WRITING_GUIDE.md) |
