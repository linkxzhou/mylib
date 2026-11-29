# Grok Bot GitHub cookbook / 教程资源清单

核对日期：2026-11-16（Asia/Shanghai）。

这份清单只收录已打开仓库页或官方页面核对过的条目。时间均为 GitHub `pushed_at` 转换到 Asia/Shanghai 的**日期**（不是仓库创建日期）。未运行任何仓库中的代码，也不用星标数判断质量。标签沿用《Personal Agent 小食谱》的写法：【官方】【社区】【待核实】；本节另外用【易混淆】标出名字相近、但不是桌面端 Grok Bot 的项目。

本次用浏览器 UA 访问官方页、用 GitHub 仓库页 HTTP 状态复核链接。清单内官方页面与全部 GitHub 仓库均为 HTTP 200，**无死链可删**。补充观察见文末「可信度与缺口」。

## 1. 官方文档与产品页（非 GitHub）【官方】

xAI（`xai-org`）与 Cursor 官方 GitHub 组织下，**没有**专门面向桌面 Grok Bot 的 cookbook 仓库。现行入口在文档站、模板市场和更新日志：

| 页面 | 链接 | 一句说明 |
|---|---|---|
| Get started | https://docs.x.ai/grok-bot/get-started | 安装、第一个任务，以及如何把任务做成定时任务 |
| Skills and routines | https://docs.x.ai/grok-bot/skills-routines-and-automations | Skill、Routine 与自动化，最接近官方 cookbook 的一页 |
| Use cases | https://docs.x.ai/grok-bot/use-cases | 官方用例与入门提示（晨报、收件箱、竞品跟踪等） |
| Create and manage Bots | https://docs.x.ai/grok-bot/bots | 创建、管理、分享 Bot |
| 模板市场 | https://x.ai/bot/marketplace | 官方 Bot 模板，可添加到自己的 Grok Bot |
| 更新日志 | https://x.ai/changelog/bot | 产品仍在快速迭代，社区手册与官方不一致时以这里和文档站为准 |

本次复核：上述 6 个地址在浏览器 UA 下均为 HTTP 200。`https://x.ai/changelog/bot` 在默认 curl User-Agent 下会返回 403（站点反爬），换浏览器 UA 后可打开，标题为 “Grok Bot Changelog”，**不是死链**。

## 2. 社区教程与手册【社区】

| 仓库 | 许可证 | 最近推送（Asia/Shanghai） | 一句说明 |
|---|---|---|---|
| [0xkaize/grok-bot-handbook](https://github.com/0xkaize/grok-bot-handbook) | 未附 LICENSE | 2026-11-09 | 英文 A–Z 手册，从安装、Skill、Routine 讲到 MCP 与安全 |
| [AIPMAndy/grok-bot-handbook](https://github.com/AIPMAndy/grok-bot-handbook) | MIT | 2026-11-13 | 中文 26 章，附 40 套任务指令；站点 https://aipmandy.github.io/grok-bot-handbook/ ；作者说明还没有真实账号实测记录 |
| [unicodef1wn/grokbot-field-notes](https://github.com/unicodef1wn/grokbot-field-notes) | MIT | 2026-09-20 | 个人根据 xAI 72 小时直播整理的笔记，**不是官方仓库** |
| [JeffShanCha/grokbotguide](https://github.com/JeffShanCha/grokbotguide) | MIT | 2026-11-13 | 社区共建的中英文手册；站点 https://grokbotguide.ai （本次打开后跳到 `/en/`） |
| [RongleCat/grok-bot-learn](https://github.com/RongleCat/grok-bot-learn) | 未附许可证 | 2026-11-15 | 中文新手指南与案例；站点 https://bot.fmcat.top |
| [yuanyijie/learn-grok-bot](https://github.com/yuanyijie/learn-grok-bot) | MIT | 2026-08-27 | 16 课讲桌面 agent 架构（进程隔离、RPC、回合循环等）；推送较早，内容可能落后于现行客户端 |
| [Licoy/study-grokbot](https://github.com/Licoy/study-grokbot) | MIT | 2026-11-16 | 每日更新的技巧站；站点 https://studygrokbot.com ；条目需自行逐条核实 |

配套站点本次复核均为 HTTP 200：`aipmandy.github.io/grok-bot-handbook/`、`grokbotguide.ai`、`bot.fmcat.top`、`studygrokbot.com`。

## 3. Awesome 列表与目录【社区】

| 仓库 | 许可证 | 最近推送（Asia/Shanghai） | 一句说明 |
|---|---|---|---|
| [sit-in/awesome-grokbot-playbooks](https://github.com/sit-in/awesome-grokbot-playbooks) | MIT | 2026-11-15 | 中文为主的玩法与可抄配方，并附生态清单，适合当入口 |
| [majiayu000/awesome-grok-bot](https://github.com/majiayu000/awesome-grok-bot) | 目录 CC0，脚本 MIT | 2026-11-16 | 约 7800 条公开分享链接（仓库自述量级，未逐条核实），更新很频繁，质量参差不齐 |
| [RongleCat/awesome-grok-bot](https://github.com/RongleCat/awesome-grok-bot) | CC0 | 2026-10-10 | 中英日资源列表，把 Grok Bot 和其他 Grok 产品分开整理 |
| [kydlikebtc/awesome-grokbot](https://github.com/kydlikebtc/awesome-grokbot) | Other | 2026-10-20 | 公开分享链接目录（仓库自述会对链接做存活检查） |
| [ZeroPointRepo/awesome-grok-bot](https://github.com/ZeroPointRepo/awesome-grok-bot) | CC BY 4.0 / MIT | 2026-10-04 | 英文生态索引，收录 skills、插件和 MCP |
| [Maimuzamilhu/awesome-grok-bot-templates](https://github.com/Maimuzamilhu/awesome-grok-bot-templates) | Other | 2026-11-11 | 模板目录；站点 https://botsdots.site （本次 HTTP 200） |

这些清单彼此独立，条目数不能直接加减。例如 RongleCat 清单与 majiayu000 清单统计口径不同，并不矛盾。

## 4. Skills 与模板仓库【社区】

| 仓库 | 许可证 | 最近推送（Asia/Shanghai） | 一句说明 |
|---|---|---|---|
| [cobusgreyling/grok-bot-templates](https://github.com/cobusgreyling/grok-bot-templates) | MIT | 2026-09-24 | Bot、Skill、Routine 的模板套件 |
| [templatesgrokbot/templatesgrokbot.com](https://github.com/templatesgrokbot/templatesgrokbot.com) | MIT | 2026-11-15 | 第三方模板库，带商业色彩；导入前请读描述、权限与审批边界 |
| [adamanz/grok-bot-skill](https://github.com/adamanz/grok-bot-skill) | MIT | 2026-11-08 | 让 Cursor / Claude Code / Codex 等通过本机桌面端操作 Grok Bot |
| [coolxeo/grok-bot-skills](https://github.com/coolxeo/grok-bot-skills) | MIT | 2026-11-16 | 可复用的 `SKILL.md` 合集 |
| [MrBekoX/root-agent-skill-framework](https://github.com/MrBekoX/root-agent-skill-framework) | MIT | 2026-11-16 | 按任务规模组织多个 Bot 协作的框架 |
| [RawPowered/Grok-Bot-Templates](https://github.com/RawPowered/Grok-Bot-Templates) | 未附许可证 | 2026-10-29 | 模板仓库；使用前需自行确认许可与内容时效 |
| [SSBrouhard/grokbot-telegram-bridge](https://github.com/SSBrouhard/grokbot-telegram-bridge) | MIT | 2026-08-14 | Telegram 桥接；推送较早，对接方式需对照现行官方 Routine / webhook 文档 |
| [jexmarc/grokbot-telegram](https://github.com/jexmarc/grokbot-telegram) | MIT | 2026-10-09 | 用 webhook Routine 把 Grok Bot 接到 Telegram |

导入任何第三方模板或 Skill 之前：看清它会使用你的账号、连接器和登录态；能只读就只读；密钥不要贴进聊天。官方模板优先走 https://x.ai/bot/marketplace 。

## 5. 名字易混淆、但不是桌面 Grok Bot 的项目【易混淆】

| 仓库 | 许可证 | 最近推送（Asia/Shanghai） | 一句说明 |
|---|---|---|---|
| [xai-org/xai-cookbook](https://github.com/xai-org/xai-cookbook) | 本次未单独核对许可证 | 2026-10-27 | xAI **Grok API** 的开发示例，不是桌面 Grok Bot 手册 |
| [xai-org/grok-prompts](https://github.com/xai-org/grok-prompts) | AGPL-3.0 | 2025-11-18 | Grok **聊天助手**与 X 上 `@grok` 的提示词，不是 Grok Bot |
| [xai-org/plugin-marketplace](https://github.com/xai-org/plugin-marketplace) | 本次未单独核对许可证 | 2026-11-16 | **Grok Build** 插件市场，不是 Grok Bot 模板市场 |
| [cursor/cookbook](https://github.com/cursor/cookbook) | 本次未单独核对许可证 | 2026-11-10 | Cursor IDE / SDK 示例，不是 Grok Bot cookbook |
| [artickc/grok-telegram-bot](https://github.com/artickc/grok-telegram-bot) | MIT | 2026-08-31 | 面向 **Grok Build CLI** 的 Telegram 机器人 |
| [Z4YT0N/OpenGrokBot](https://github.com/Z4YT0N/OpenGrokBot) | MIT | 2026-10-02 | 自托管平替，不是官方 Grok Bot |

所有仓库 URL 均为 `https://github.com/<owner>/<repo>`。

## 6. 可信度、缺口与推荐阅读顺序

### 可信度

- **产品事实**（菜单路径、限制、安全边界、计费）：以【官方】文档和 https://x.ai/changelog/bot 为准。社区手册、awesome 清单和技巧站可能滞后，冲突时不要以社区为准。
- **工作方法与提示词**：社区教程和配方往往更有用，但要当作「可改写的草稿」，先按官方审批与安全边界收紧，再在自己的账号上小范围试。
- **作者自述需要注意的**：`AIPMAndy/grok-bot-handbook` 作者称尚无真机实测记录；`unicodef1wn/grokbot-field-notes` 是个人直播笔记，不是官方仓库；`Licoy/study-grokbot` 更新快，条目需逐条核实；`yuanyijie/learn-grok-bot` 与两个 Telegram 桥接仓库推送较早，可能过时。
- **许可证**：`0xkaize/grok-bot-handbook`、`RongleCat/grok-bot-learn`、`RawPowered/Grok-Bot-Templates` 未附许可证文件；`kydlikebtc/awesome-grokbot`、`Maimuzamilhu/awesome-grok-bot-templates` 标为 Other。使用或再分发前请自己打开仓库确认。三个【易混淆】官方/Cursor 仓库的许可证本次未单独核对，表中已标明。
- 未运行任何仓库代码，因此不保证模板、Skill 或桥接项目在现行客户端上能直接用。

### 缺口

- 官方 GitHub 上仍无桌面 Grok Bot 专用 cookbook；本清单把文档站、模板市场和更新日志列为官方入口，以补这个空缺。
- 百度、豆包、Kimi 等国内平台政策，以及付费墙/登录后才能看的内容，不在本次范围。
- 旧的 Cursor 帮助中心路径 `https://cursor.com/help/grok-bot/*`（例如 `/plans`）在 2026-11-16 复核时会 308 到 `https://grok.com/help/grok-bot/*`，再 302 到 `https://grok.com/` 首页，**原帮助正文已无法由此打开**。计费与计划请改看 https://x.ai/pricing 与 https://docs.x.ai/grok-bot/ 现行文档。这不是清单正文里的死链，但属于已过时的官方入口。
- `https://www.datacamp.com/tutorial/grok-bot-tutorial` 不在本清单正文中；本次从该环境访问返回 403（Cloudflare 拦截页），不能据此断定文章已下线，故未删除任何既有引用。

### 推荐阅读顺序

1. 先读【官方】[Get started](https://docs.x.ai/grok-bot/get-started) 与 [Skills and routines](https://docs.x.ai/grok-bot/skills-routines-and-automations)，需要现成 Bot 时再看 [模板市场](https://x.ai/bot/marketplace)；之后养成隔周看 [更新日志](https://x.ai/changelog/bot) 的习惯。
2. 想要可抄的中文配方，从 [sit-in/awesome-grokbot-playbooks](https://github.com/sit-in/awesome-grokbot-playbooks) 开始。
3. 想系统读一本社区手册：中文看 [AIPMAndy/grok-bot-handbook](https://github.com/AIPMAndy/grok-bot-handbook)（注意作者尚无真机实测记录），英文看 [0xkaize/grok-bot-handbook](https://github.com/0xkaize/grok-bot-handbook)；与官方冲突时以官方为准。
4. 需要浏览大量公开分享或插件索引时，再用 majiayu000、RongleCat、ZeroPointRepo 等 awesome 清单，并自行判断质量与权限。
5. 不要把第 5 节的 API cookbook、Grok 提示词、Grok Build 插件市场或 Cursor IDE cookbook 当成桌面 Grok Bot 教程。
