# 调研记录

> 检索与核验日期：2026-11-27（Asia/Shanghai）。
> 本文件记录检索过程、淘汰原因和未决问题，不代替 [SOURCES.md](SOURCES.md) 的可用条目。

---

## 检索词与渠道

### 渠道

- **Skill 市场**：skills.sh 的 Skill 页（安装量来自页面 schema.org `InteractionCounter.userInteractionCount` 与 “Installs” 展示文案）。顺带查看了 Alyn、Suede 等目录的排行，但**热度不以这些二手榜为准**。
- **GitHub**：经 `cursor-github` 只读接口读取仓库元数据与 `SKILL.md`；匿名 GitHub REST 在本环境曾触发速率限制，故不以未认证 API 数字为准。
- **官方站点**：Anthropic、OpenAI / ChatGPT Learn、Google Engineering Practices、Google Research、Google Cloud / Gemini、GitHub Docs、Microsoft Research、Microsoft Engineering Playbook、Claude Code Docs、Cursor Docs、AWS Docs。
- **书籍**：Manning、InformIT / Pearson、Microsoft Press、IT Revolution、Stanford 作者页、Abseil 免费书页；O'Reilly 图书馆页在本环境多次 403。
- **论文**：arXiv 题录页。
- **本地**：只读查看 `/Volumes/my/github/mylib/cookbook/comfyui/` 的文档结构，以及 `/Volumes/my/github/mylib/skills/code-review-skill/` 的 README / SKILL.md / `references/sources.md`。
- **未作为主渠道**：ClawHub、SkillHub、SkillsMP 当日未发现可替代上述精选清单的、带完整 `SKILL.md` 且热度更高的独特审查 Skill；有候选都回到 GitHub / skills.sh 再核。

### 主要检索词（英文与中文）

- `code review skill skills.sh`、`caveman-review`、`security-review getsentry`、`anthropics knowledge-work-plugins code-review`、`Claude Code /code-review plugin`
- `Claude Code best practices`、`OpenAI Codex code review`、`AGENTS.md Code Review Rules`
- `Google Engineering Practices Code Review Developer Guide`、`Software Engineering at Google chapter 9`、`Modern Code Review A Case Study at Google`
- `Gemini Code Assist code review`、`GitHub Copilot code review`、`Cursor Bugbot`
- `Best Kept Secrets of Peer Code Review`、`Peer Reviews in Software Karl Wiegers`、`Looks Good to Me Adrienne Braganza Manning`
- `LLM code review false positive arXiv`、`Are LLMs Reliable Code Reviewers`、`Agentic Code Review CodeRabbit`
- `Amazon CodeGuru Reviewer availability change`、`Qodo PR-Agent community`

---

## 用户原列表的核实结果

用户提供的约数**方向正确但不是当日实测值**。2026-11-27 实测：

| Skill | 用户约数（安装 / 仓库 Stars） | 当日实测（安装 / 仓库 Stars） |
|---|---|---|
| mattpocock/code-review | 约 92.2 万 / 约 33 万 | **943,793** / **333,799** |
| requesting-code-review | 约 28.9 万 / 约 32.4 万 | **294,353** / **327,723** |
| receiving-code-review | 约 24.7 万 / 同上 | **252,102** / 同上 |
| code-review-and-quality | 约 9.3 万 / 约 12 万 | **96,293** / **120,661** |
| ponytail-review | 约 7.6 万 / 约 19.7 万 | **79,874** / **199,528** |

正文与资料索引只使用实测列。

---

## 补充收录的 Skill 与官方入口

相对用户原 5 项，经阅读真实 `SKILL.md` 或官方文档后收入：

- **caveman-review**（S06）：安装量 445,930，高于原列表中除 mattpocock 外的全部 Skill；适合紧凑评论。
- **Anthropic knowledge-work-plugins / code-review**（S07）：官方开源仓中的结构化审查技能。
- **Claude Code 官方文档与市场插件**（S13–S15）：内置本地 `/code-review` 与 PR 插件，必须与 S07 区分。
- **getsentry/security-review**（S08）：安装量 25,020，作为独立安全专项。
- **本地 code-review-skill**（S09）：只引用，不复制。
- **OpenAI Codex `/review` 与 GitHub 审查文档**（S16–S19）：官方产品能力，不是 skills.sh 上的第三方 Skill。

---

## 淘汰、降级与未采用来源

| 对象 | 处理 | 原因 |
|---|---|---|
| PaulRBerg/agent-skills 的 `code-review` | 未列入精选 Skill | skills.sh 仍有页面，安装量 2,014，但 2026-11-27 在默认分支 `main` 的 `skills/` 下列出的目录中**没有** `code-review`，`skills/code-review/SKILL.md` 返回 404。市场页不能代替当前仓库正文。 |
| mblode/agent-skills 的 `tidy` | 降级为调研记录，不进入 S01–S50 精选 | `SKILL.md` 存在且完整（含 confirmed/plausible 分层，可选应用修复），但安装量仅 **571**，仓库热度也未达到本次精选线。若后续写作需要“可自动打补丁的审查 Skill”可再升级，并必须强调先读再应用。 |
| unslop-review、go-coding-standards 等“审查评论润色 / 单语言规范”技能 | 未单列 | 不是通用代码审查技能；Go 惯例改用官方 wiki（S29）。 |
| 目录站（Alyn、Suede 等）的排名与“34M”一类数字 | 不引用为热度 | 口径不清，且可能把包安装、站点分数与 skills.sh 安装量混在一起。 |
| Amazon 购书跟踪链接、Google Books 商城链接 | 不作为主链接 | 按任务要求优先出版社/官方页。 |
| O'Reilly 图书馆阅读页（SWE 书、Readable Code、Looks Good to Me） | 保留 URL 但标 403 | 本环境被拒绝，改用 Abseil、Manning、通稿或作者页核验书目。 |
| 把 *Clean Code* 或 *A Philosophy of Software Design* 当成审查专书的写法 | 已避免 | 二者是工艺/设计书，只在“什么样的代码更可审”处引用，并标明争议或范围。 |
| 为凑“AI 书单”而拉入的无关生成式 AI 书 | 未收录 | 未核到明确的代码审查/代理协作审查章节前，不收入。*Looks Good to Me*（S37）是 2024 年审查专题书，已收；其是否含独立 AI 专章，需后续打开官方目录再写，本阶段不编造章节名。 |
| *Agentic Coding with OpenAI Codex CLI*、*Generative AI for Software Development*、*The AI-Enabled SDLC* 等 2025–2026 新书 | 暂不收录 | 检索中出现，但本轮未能在官方页上读到足够书目+审查章节证据（部分 O'Reilly 页 403）。记为候选，见未决问题。 |
| 二手博客对论文准确率的转述 | 不写入 SOURCES 数字 | 例如有摘要称 GPT-4o 正确性分类 68.5%、某些工具精确率低于 10%、CodeRabbit 评论拒绝率 56.3%。这些数字**未经本轮打开 PDF 核对**，不得写入大纲正文。需要时由后续 Agent 读 S41–S44 原文。 |
| `anthropics/claude-code` 仓库路径 `plugins/code-review` | 不以该路径为来源 | 对该路径的 GitHub 读取返回 404（`plugins/` 下当时仅见 `README.md`）。官方能力改以 S13–S15 文档与市场页为准，不编造插件源码路径。 |
| 克隆上游仓库到本地 | 未做 | 任务禁止 clone。 |

---

## Skill 命名冲突（必须写入 C13）

1. **`code-review` 重名**：mattpocock 的 Skill、Anthropic knowledge-work-plugins 的 Skill、Claude Code 捆绑的本地 `/code-review`、以及市场里的 Code Review 插件，都可能在宿主里显示为相近或相同的命令。本地整合包因此命名为 `code-review-skill`。写作与使用时必须写**完整来源路径**，不要只写 `/code-review`。
2. **仓库 Stars ≠ Skill 安装量**：例如 ponytail 仓库 Stars（199,528）远高于该 Skill 安装量（79,874）；caveman 则相反，安装量（445,930）相对仓库 Stars（123,143）更突出。比较时必须声明口径。
3. **只读 vs 可改代码**：ponytail-review 明确只出报告；部分市场 Skill（如未精选的 `tidy`）可以应用修复。本书默认只读；若介绍可写 Skill，必须把“先核验再授权应用”写成硬步骤。
4. **Verdict 不是 forge 审批**：Skill 或 Agent 给出的 Approve 只是建议，不能代替 GitHub/GitLab 上的必需审查人。

---

## 未决问题

1. **O'Reilly 图书馆页 403**：*The Art of Readable Code* 的出版年等字段应以后续能打开的官方目录补全；当前书名/作者已交叉确认，出版年暂不擅自填写为“已核实”。
2. **S37 的目录细节**：Manning 官方页已确认书目，但本轮未完整阅读目录或样章，不能在正文中点名“第 X 章讲 AI 审查”。
3. **2025–2026 其他 AI 工程书**：见上表，若后续能在出版商页核到明确的代码审查章节，可考虑增补为 S51+，不必为凑数而现在写入。
4. **PaulRBerg `code-review` 是否改名或删除**：可能迁到其他目录或历史提交。若找回稳定路径并读到 `SKILL.md`，再决定是否升级为精选。
5. **Claude Code 插件的源码位置**：官方文档与市场页已够用；若 Anthropic 重新公开插件树，再补仓库路径与 commit。
6. **论文量化结果**：S41–S44 只核到题录。正文若需要准确率、精确率、拒绝率，必须打开对应 PDF/HTML 后再写，并注明版本（v1/v2）。
7. **SmartBear 书的装帧页数**：PDF 元数据为 159 页，常见书目或作 164 页。引用时写“题名页作者已核验”，不要把页数写成精确装帧事实。
8. **本 cookbook 尚未做真实 PR 对照实验**，也未按 `code-review-skill` 的 `tests/scenarios.md` 做有/无 Skill 评测。阶段 2 写作不得提前宣称效果。

---

## 探测时的仓库状态（落盘前）

- `cookbook/` 在 `mylib` 中原已为未跟踪目录（`git status --short -- cookbook` 显示 `?? cookbook/`）。
- 已有 `comfyui/`、`Personal-Agent-Cookbook/`、`geo-cookbook/` 等；**本任务只新增 `cookbook/code-review/`**，不修改上述目录中的已有文件。
- 工作区本身已有大量与本次无关的既有改动。落盘后应再次确认 `git status` 只多出 `cookbook/code-review/`，并且未执行 `git add` / `commit` / `push`。
