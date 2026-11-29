# 第 22 章 社区资源与延伸阅读

<!--p2enrich-->
> **对应原理（上篇）**：第 8 章 8.3–8.6（为下一代模型而建；新的基础件与生态）

> Grok Bot 迭代很快：本书写作期间（2026 年 8 月公测到 10 月），官方文档的菜单名、计费描述、平台支持都变过。2026-11-16（Asia/Shanghai）再次核对官方入口与一批 GitHub 社区仓库，见 22.2、22.6。本章告诉你**去哪里核对最新信息**，以及社区里哪些资源值得收藏、使用时要注意什么。

## 22.1 信息源的可信度分层

本书一直用【官方】【社区】【待核实】三种标签，背后的分层是：

| 层级 | 代表 | 适合用来 | 注意 |
|---|---|---|---|
| 一级：官方文档 | docs.x.ai/grok-bot/* | 菜单路径、限制数字、安全边界、计费规则 | 页面底部有 "Last updated" 日期，引用时一并记录。旧的 cursor.com/help/grok-bot/* 路径在 2026-11-16 已无法打开原文，见 22.2 |
| 二级：官方公告与产品页 | x.ai/changelog/bot、x.ai/bot、x.ai/bot/marketplace、x.ai/news、@bot 账号帖子 | 新功能上线时间、开放范围、官方模板 | 公告措辞偏营销，数字（如倍数）可能与定价页不一致；更新日志是核对「社区是否过时」的首选 |
| 三级：员工论坛回复 | forum.cursor.com 上的员工答复 | 已知问题、变通办法 | 针对当时版本，可能很快过期 |
| 四级：社区教程/清单 | Flavio、DataCamp、橙皮书、awesome 清单、xianyu110 指南、22.6 所列 GitHub 手册与模板仓库 | 工作方法、实战经验、提示词 | 可能滞后于官方；价格与购买渠道信息尤其要谨慎 |

**一条实用规则**：涉及"能不能做"和"怎么点"，以一级为准，并用更新日志核对近期变化；涉及"怎么做得好"，二到四级往往更有价值。

## 22.2 官方资源

### 官方文档（docs.x.ai/grok-bot）

本书各章主要依据以下页面（均为本书写作时抓取的版本）：

| 页面 | 本书对应章节 |
|---|---|
| Overview | 第 10 章 |
| Get started | 第 11 章 |
| Message and collaborate（chat-and-collaboration） | 第 12 章 |
| Use the computer and apps（computer-and-apps） | 第 13 章 |
| Create and manage Bots（bots） | 第 14 章 |
| Skills and routines（skills-routines-and-automations） | 第 15、16 章 |
| Files and results | 第 17 章 |
| Approvals, security, and privacy；Security | 第 18 章 |
| Tag @bot on X；Mobile | 第 19 章 |
| Use cases | 第 20 章 |
| Troubleshooting；FAQ | 第 21 章 |

官方文档每页都有 "Copy for LLM / View as Markdown" 入口——这对你自己也有用：可以让 Bot 直接读取最新的 Markdown 版官方文档来回答"这个功能现在怎么用"，而不是依赖它的记忆。

> 本书未抓取、但官方文档目录中存在的页面（据 awesome 清单与橙皮书转引）：Settings and notifications、Teams and enterprises、Team Bots。涉及这几块的内容本书标注为【社区转引】。

xAI（`xai-org`）与 Cursor 官方 GitHub 组织下，**没有**专门面向桌面 Grok Bot 的 cookbook 仓库。Skills and routines 一页是最接近官方 cookbook 的材料；不要把 `xai-org/xai-cookbook` 或 `cursor/cookbook` 当成 Grok Bot 教程，见 22.6。

### 官方更新日志与模板市场（2026-11-16 核对）【官方】

- **x.ai/changelog/bot**：Grok Bot 更新日志。产品仍在快速迭代，社区手册、清单与官方描述冲突时，应回到这里和文档站核对。本次用浏览器 UA 打开为 HTTP 200；默认 curl User-Agent 可能被站点返回 403，属反爬而非页面消失。
- **x.ai/bot/marketplace**：官方 Bot 模板市场，可以把模板添加到自己的 Grok Bot。它与「Connect apps」（插件/技能入口）不是同一处；第 14 章记录过侧栏「Marketplace」与「Connect apps」的命名冲突，请以你的客户端和这个官方地址为准。

### 关于 Cursor 帮助中心（cursor.com/help/grok-bot）

本书 2026-10 月写作时，Cursor 帮助中心有一组更"按症状"组织的短文，awesome 清单收录了其中多篇，如：计划与账单（plans）、关联订阅、群聊与 Bot 间消息、修改 Bot 名称头像和描述、语音对话、连接插件、安全保存密钥、云电脑数据恢复、移动端等。本书当时核对过其中的 plans 页。

**2026-11-16 复核【官方入口已变化】**：`https://cursor.com/help/grok-bot/*`（包括 `/plans`）会 308 跳到 `https://grok.com/help/grok-bot/*`，再 302 到 `https://grok.com/` 首页，原帮助正文已无法由此打开。`https://cursor.com/docs/grok-bot` 会转到 `https://docs.x.ai/grok-bot/overview`。涉及计划与计费，请改看 [x.ai/pricing](https://x.ai/pricing) 与 docs.x.ai 现行文档，不要继续把 cursor.com/help/grok-bot 当作有效入口。

### 官方公告

- **x.ai/bot**：产品落地页，含功能介绍与计划说明（本书第 10 章引用；其中"Super 3.5x Premium"的说法与定价页 15x/4x 不一致，已标注）。
- **x.ai/news**：首发稿《Introducing Grok Bot》、扩大计划覆盖的公告、客服案例《How SpaceXAI is using Grok Bot to scale customer support》等（据 awesome 清单转引，本书未逐篇抓取）。
- **@bot（X 账号）**：功能更新、每周用例汇总。第 10 章时间线中的若干节点来自 awesome 清单对 @bot 帖子的转引，本书未逐条核实。
- **x.ai/pricing**：The X Subscription 定价页（第 10 章引用）。

## 22.3 社区教程（本书主要参考）

### Flavio Copes《Grok Bot》长文

https://flaviocopes.com/grok-bot/

本书引用最多的社区来源。特点：从"为什么要一个有电脑的 Bot"讲到 Skill、Routine、多 Bot 交接、名单（roster）、安全与成本，每一节都有可直接改写的提示词。第 20 章的 Blog Pulse、多 Bot 写作流水线、外循环模式都改编自这里。文中也收录了 Bot Directory、GrokBot.dev 两个社区站点，并明确说明它们"是独立社区项目，不是 xAI 官方文档"。

**注意**：文中提到的 Primary Bot 概念在本书抓取的官方文档中未找到对应描述，本书按社区说法处理。

### DataCamp《Grok Bot Tutorial》

https://www.datacamp.com/tutorial/grok-bot-tutorial

一个完整的"学习计划 Scout"案例：从写 Profile、第一次任务、发现错误（级别标签与页面不符）、纠正、固化 Skill 到 Routine，过程非常真实，第 20 章 R18 即据此改编。部分菜单路径（如在 Settings → General → Agent 设时区、"Create new agent"）与现行官方文档措辞不同，可能是早期版本的界面，本书已标注。

> 2026-11-16 从本书所用环境访问该页返回 403（Cloudflare 拦截页），**不能据此断定文章已下线**，故保留原链接。【待核实】

### electrify.tw《什么是 Grok Bot》

https://electrify.tw/what-is-grok-bot/

繁体中文的产品综述，适合给非技术同事看。其中的价格信息属于早期版本，与当前 x.ai/pricing 不一致，引用时请以定价页为准。

### 橙皮书 × Awesome 手册

https://grokbot.aihuangshu.com/

中文社区维护的超长手册，特点是**逐日记录官方文档差分**并列出"冲突清单"，对追踪变化很有帮助。例如它记录了：社区清单条目数在 2026-10-16 达到 4814 条（指 majiayu000/awesome-grok-bot 自报合计），而 RongleCat 清单的徽章仍为 2183 条——两者是**不同的清单**，并不矛盾。2026-11-16 再看 majiayu000 仓库，自述量级已到约 7800 条（【社区】，未逐条核实）；更多同类清单见 22.6。

**注意**：橙皮书中个别早期论断（例如"不会控制你的本地设备"）与官方文档现行的"本机执行（Local execution，默认每次询问）"描述不一致，应以官方为准。

### xianyu110/grokbot《Grok Bot 完整使用指南》

https://github.com/xianyu110/grokbot

本书章节结构的主要参考：从"先看结论"到上手五步、核心概念、Profile 写法、五要素派活、Skill/Teach/Routine、审批与安全、多 Bot 与分享、场景模板、排错与 FAQ，覆盖面很完整，适合作为速查。

**注意**：该指南包含一个第三方"人民币月卡"购买链接。x.ai/pricing 页面声明没有授权经销商，本书**不收录也不推荐**任何第三方代购渠道，请只通过官方渠道订阅。

## 22.4 awesome-grok-bot 清单

https://github.com/RongleCat/awesome-grok-bot （CC0 协议，中/英/日三语）

本书克隆的版本数据文件 `data/catalog.json` 标注更新于 2026-10-10，共 **2183** 条，加上 272 条活动记录。该仓库 2026-11-16 复核时最近推送日期仍为 2026-10-10（Asia/Shanghai），分区与条目数如下：

| 分区 | 条目数 | 内容 |
|---|---|---|
| 官方资源 | 129 | 官方文档、Cursor 帮助、x.ai/news、@bot 帖子 |
| 教程与上手指南 | 94 | 博客、视频、中文笔记、直播档案 |
| 真实使用案例 | 221 | 社区用 Grok Bot 做出的项目 |
| 技能、插件与 MCP | 690 | 第三方插件、技能包、MCP 连接器 |
| 评测与对比 | 24 | 媒体报道、与其他 Agent 产品的对比 |
| 开源替代 | 405 | 自托管方案、周边工具、编排模板 |
| 社区与故障现场 | 314 | 论坛帖、已知问题、员工答复 |
| 相关列表 | 306 | 周边项目与其他清单 |

![awesome 清单分区](../images/c22-awesome-sections.png)

*图 22-1　awesome-grok-bot 各分区条目数（本书根据其 data/catalog.json 统计绘制）*

### 怎么用这份清单

- **找提示词**：仓库内的《玩法提示词》（`prompts/playbook-prompts.zh.md`，在线版 usegrokbot.com）有十个角色提示词，总则是"贴进一个有名字的 Bot；先只读；审批线画在不可逆动作上；账号下所有 Bot 共享一台电脑"。第 20 章多个菜谱引用了它。
- **查故障**：遇到奇怪的问题，先在「社区与故障现场」里搜关键词，看是否有员工答复过（第 21 章 21.6 节摘录了几条省用量的经验）。
- **选插件**：「技能、插件与 MCP」分区数量最多，但质量参差。安装第三方插件前请检查：维护者是谁、需要哪些权限、是否托管 MCP（数据会经过第三方服务器）、是否要求你粘贴长期有效的 API Key。
- **别和别的清单混在一起算**：除本仓库外，还有 majiayu000、sit-in、ZeroPointRepo 等目录，口径不同，见 22.6。上面「官方资源」里提到的 Cursor 帮助条目，请先按 22.2 的入口变化核对是否仍能打开。

### 使用第三方插件和技能的安全清单

1. 优先使用官方市场或知名厂商发布的连接器；
2. 先在一个无敏感数据的测试 Bot 上试用；
3. 权限最小化：能只读就只读，能限定工作区/仓库就限定；
4. 密钥只通过安全密钥请求提供，绝不贴进聊天；
5. 不再使用时及时移除，并在源服务撤销授权；
6. 记住：插件装在账号层面，**所有 Bot 都能用**——共享电脑不是安全边界。

（以上清单综合官方 Approvals/Security 文档与社区建议整理。）

## 22.5 社区提示词与 Bot 模板站

| 站点 | 性质 | 本书态度 |
|---|---|---|
| 官方模板市场（x.ai/bot/marketplace） | 官方 Bot 模板【官方】 | 优先从这里找现成模板；导入后仍要读 Profile、Skill 和 Routine，补上审批边界 |
| Bot Directory（botdirectory.ai） | 开源的"一条提示词搭一个 Bot"目录，由 Elie Steinbock 创建（Flavio 引用） | 可以借鉴模式（如 Subscription Pruner、Automation Scout），使用前按本书第 18 章加上审批边界 |
| GrokBot.dev | 社区收集的用例集合（Flavio 引用，如 Amazon 购物车、会议纪要拆分、内容流水线） | 同上；注意"在结账前停下"这类边界要保留 |
| usegrokbot.com | awesome 清单配套的《玩法提示词》在线版 | 第 20 章引用 |
| 官方模板分享链接（x.ai 上的 Bot 预览页） | 通过 Share → Create template 产生 | 导入前看清它的 Profile、Skill 和 Routine；社区报告过导入时技能丢失的问题（截至 2026-08-29，待核实） |

> 无论来源多权威，导入别人的 Bot 模板之前都请读一遍它的描述：它会以你的账号、你的连接器、你的登录态干活。GitHub 上的第三方模板仓库见 22.6。

## 22.6 GitHub 上的 cookbook、教程与模板仓库（2026-11 更新）

本节是 2026-11-16（Asia/Shanghai）对 GitHub 社区资源的一次集中核对：打开了仓库页（均为 HTTP 200），记录许可证与最近推送日期（GitHub `pushed_at` 转到 Asia/Shanghai 的日期）。**未运行任何仓库代码**，也不用星标数判断质量。与 22.3、22.4 已写过的 xianyu110/grokbot、RongleCat/awesome-grok-bot 不重复展开。

### 社区教程与手册【社区】

| 仓库 | 许可证 | 最近推送 | 说明与注意 |
|---|---|---|---|
| [0xkaize/grok-bot-handbook](https://github.com/0xkaize/grok-bot-handbook) | 未附 LICENSE | 2026-11-09 | 英文 A–Z 手册，从安装、Skill、Routine 讲到 MCP 与安全 |
| [AIPMAndy/grok-bot-handbook](https://github.com/AIPMAndy/grok-bot-handbook) | MIT | 2026-11-13 | 中文 26 章，附 40 套任务指令；站点 https://aipmandy.github.io/grok-bot-handbook/ ；作者说明还没有真实账号实测记录 |
| [unicodef1wn/grokbot-field-notes](https://github.com/unicodef1wn/grokbot-field-notes) | MIT | 2026-09-20 | 个人根据 xAI 72 小时直播整理的笔记，**不是官方仓库** |
| [JeffShanCha/grokbotguide](https://github.com/JeffShanCha/grokbotguide) | MIT | 2026-11-13 | 社区共建的中英文手册；站点 https://grokbotguide.ai |
| [RongleCat/grok-bot-learn](https://github.com/RongleCat/grok-bot-learn) | 未附许可证 | 2026-11-15 | 中文新手指南与案例；站点 https://bot.fmcat.top |
| [yuanyijie/learn-grok-bot](https://github.com/yuanyijie/learn-grok-bot) | MIT | 2026-08-27 | 16 课讲桌面 agent 架构；推送较早，内容可能落后于现行客户端 |
| [Licoy/study-grokbot](https://github.com/Licoy/study-grokbot) | MIT | 2026-11-16 | 每日更新的技巧站；站点 https://studygrokbot.com ；条目需自行逐条核实 |

### 其他 awesome / 目录【社区】

| 仓库 | 许可证 | 最近推送 | 说明与注意 |
|---|---|---|---|
| [sit-in/awesome-grokbot-playbooks](https://github.com/sit-in/awesome-grokbot-playbooks) | MIT | 2026-11-15 | 中文为主的玩法与可抄配方，并附生态清单，适合当入口 |
| [majiayu000/awesome-grok-bot](https://github.com/majiayu000/awesome-grok-bot) | 目录 CC0，脚本 MIT | 2026-11-16 | 约 7800 条公开分享链接（仓库自述量级，未逐条核实），质量参差不齐 |
| [kydlikebtc/awesome-grokbot](https://github.com/kydlikebtc/awesome-grokbot) | Other | 2026-10-20 | 公开分享链接目录（仓库自述会对链接做存活检查） |
| [ZeroPointRepo/awesome-grok-bot](https://github.com/ZeroPointRepo/awesome-grok-bot) | CC BY 4.0 / MIT | 2026-10-04 | 英文生态索引，收录 skills、插件和 MCP |
| [Maimuzamilhu/awesome-grok-bot-templates](https://github.com/Maimuzamilhu/awesome-grok-bot-templates) | Other | 2026-11-11 | 模板目录；站点 https://botsdots.site |

RongleCat/awesome-grok-bot（CC0，最近推送 2026-10-10）的分区统计见 22.4，此处不重复。

### Skills 与模板仓库【社区】

| 仓库 | 许可证 | 最近推送 | 说明与注意 |
|---|---|---|---|
| [cobusgreyling/grok-bot-templates](https://github.com/cobusgreyling/grok-bot-templates) | MIT | 2026-09-24 | Bot、Skill、Routine 的模板套件 |
| [templatesgrokbot/templatesgrokbot.com](https://github.com/templatesgrokbot/templatesgrokbot.com) | MIT | 2026-11-15 | 第三方模板库，带商业色彩；导入前请读描述与权限 |
| [adamanz/grok-bot-skill](https://github.com/adamanz/grok-bot-skill) | MIT | 2026-11-08 | 让 Cursor / Claude Code / Codex 等通过本机桌面端操作 Grok Bot |
| [coolxeo/grok-bot-skills](https://github.com/coolxeo/grok-bot-skills) | MIT | 2026-11-16 | 可复用的 `SKILL.md` 合集 |
| [MrBekoX/root-agent-skill-framework](https://github.com/MrBekoX/root-agent-skill-framework) | MIT | 2026-11-16 | 按任务规模组织多个 Bot 协作的框架 |
| [RawPowered/Grok-Bot-Templates](https://github.com/RawPowered/Grok-Bot-Templates) | 未附许可证 | 2026-10-29 | 模板仓库；使用前需自行确认许可与时效 |
| [SSBrouhard/grokbot-telegram-bridge](https://github.com/SSBrouhard/grokbot-telegram-bridge) | MIT | 2026-08-14 | Telegram 桥接；推送较早，需对照现行官方 webhook / Routine 文档 |
| [jexmarc/grokbot-telegram](https://github.com/jexmarc/grokbot-telegram) | MIT | 2026-10-09 | 用 webhook Routine 把 Grok Bot 接到 Telegram |

官方模板优先走 https://x.ai/bot/marketplace 。导入第三方模板或 Skill 时，仍适用 22.4 的安全清单。

### 名字易混淆、但不是桌面 Grok Bot 的项目【社区·易混淆】

| 仓库 | 许可证 | 最近推送 | 一句说明 |
|---|---|---|---|
| [xai-org/xai-cookbook](https://github.com/xai-org/xai-cookbook) | 本次未单独核对 | 2026-10-27 | xAI **Grok API** 的开发示例，不是桌面 Grok Bot 手册 |
| [xai-org/grok-prompts](https://github.com/xai-org/grok-prompts) | AGPL-3.0 | 2025-11-18 | Grok **聊天助手**与 X 上 `@grok` 的提示词 |
| [xai-org/plugin-marketplace](https://github.com/xai-org/plugin-marketplace) | 本次未单独核对 | 2026-11-16 | **Grok Build** 插件市场，不是 Grok Bot 模板市场 |
| [cursor/cookbook](https://github.com/cursor/cookbook) | 本次未单独核对 | 2026-11-10 | Cursor IDE / SDK 示例，不是 Grok Bot cookbook |
| [artickc/grok-telegram-bot](https://github.com/artickc/grok-telegram-bot) | MIT | 2026-08-31 | 面向 **Grok Build CLI** 的 Telegram 机器人 |
| [Z4YT0N/OpenGrokBot](https://github.com/Z4YT0N/OpenGrokBot) | MIT | 2026-10-02 | 自托管平替，不是官方 Grok Bot |

### 怎么读这些仓库【本书】

1. 先读官方 Get started 与 Skills and routines，需要现成 Bot 时看模板市场，并隔周看更新日志。
2. 想要可抄的中文配方，从 sit-in/awesome-grokbot-playbooks 开始。
3. 想系统读社区手册：中文看 AIPMAndy（注意作者尚无真机实测记录），英文看 0xkaize；与官方冲突时以官方为准。
4. 需要浏览大量公开分享或插件索引时，再用 majiayu000、RongleCat、ZeroPointRepo 等清单，并自行判断质量与权限。
5. 不要把上一小节的 API cookbook、Grok 提示词、Grok Build 插件或 Cursor IDE cookbook 当成桌面 Grok Bot 教程。

## 22.7 保持更新的建议

1. **订阅官方变化**：关注 https://x.ai/changelog/bot 与 @bot 账号；每隔一两周看一下官方文档页底部的 "Last updated"。
2. **让 Bot 帮你盯**：用第 20 章 R04（文档变更监控）给 docs.x.ai/grok-bot 的关键页面和一个更新日志页做一个每周 diff。
3. **记录自己的版本**：在 `/workspace/_shared/notes.md` 里记下你所用客户端的版本号和实际菜单路径——本书标注【待核实】的菜单差异，在你的客户端上只有一个正确答案。
4. **回馈社区**：awesome 清单接受贡献（见其 CONTRIBUTING 文件），发现过时信息可以提 PR。

### 参考来源

- 官方文档目录：https://docs.x.ai/grok-bot/overview
- Get started：https://docs.x.ai/grok-bot/get-started
- Skills and routines：https://docs.x.ai/grok-bot/skills-routines-and-automations
- Use cases：https://docs.x.ai/grok-bot/use-cases
- Create and manage Bots：https://docs.x.ai/grok-bot/bots
- 更新日志：https://x.ai/changelog/bot
- 官方模板市场：https://x.ai/bot/marketplace
- x.ai/bot：https://x.ai/bot ；x.ai/pricing：https://x.ai/pricing
- Flavio Copes：https://flaviocopes.com/grok-bot/
- DataCamp：https://www.datacamp.com/tutorial/grok-bot-tutorial （2026-11-16 访问曾返回 403，见 22.3）
- electrify.tw：https://electrify.tw/what-is-grok-bot/
- 橙皮书 × Awesome 手册：https://grokbot.aihuangshu.com/
- xianyu110/grokbot：https://github.com/xianyu110/grokbot
- awesome-grok-bot：https://github.com/RongleCat/awesome-grok-bot （data/catalog.json，2026-10-10；2026-11-16 复核推送日期未变）
- Bot Directory：https://botdirectory.ai/ ；GrokBot.dev：https://grokbot.dev/ （经 Flavio 文章引用，本书未直接抓取）
- 22.6 所列 GitHub 仓库与配套站点（2026-11-16 核对，仓库页均为 HTTP 200）
