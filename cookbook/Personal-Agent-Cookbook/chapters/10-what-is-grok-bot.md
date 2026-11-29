# 第 10 章 Grok Bot 是什么

<!--p2enrich-->
> **对应原理（上篇）**：第 1 章（同事而非聊天框，1.2 五个特征）、第 3 章（always-on 的三个部分）、第 9 章 9.6（原则 → Grok Bot 总表）

![Grok Bot 一图看懂](../images/c10-grokbot-at-a-glance.png)

*图 10-0　Grok Bot 一图看懂：入口、Bot、能力、共享云电脑与安全边界（本书绘制，依据官方文档 Overview / Computer and apps / Approvals）*

## 10.1 一句话定位

官方文档对 Grok Bot 的描述可以概括为：它给你一些**可以长期留着的 Bot**——有名字、有职责、上下文会随时间累积的 AI 队友；每个 Bot 都在一台**持久的云端电脑**上工作，这台电脑有浏览器、文件系统和终端，所以任务是在你真实的工具里完成，而不是停留在聊天草稿里。【官方·Overview】

x.ai/bot 产品页的说法更口语化："像给同事发消息一样给 Bot 派活"，Bot 会把项目从头做到尾、记住你的工作方式，并在需要你批准时回来找你。【官方·x.ai/bot】

![Grok 产品家族](../images/c10-product-family.png)

### 和 Grok 聊天、Grok Build 的区别

社区资料普遍强调"三个不是"：Grok Bot 不是 grok.com 聊天，不是 Grok Build，也不是 Grok Imagine。【社区·DataCamp / electrify.tw / awesome-grok-bot】

| | Grok 聊天 | Grok Build | Grok Bot |
|---|---|---|---|
| 形态 | 网页 / App / X 内的对话助手 | 本机终端里的编码 CLI | 独立桌面与移动 App + 云端电脑 |
| 登录 | Grok / X 账号 | 见其官方文档 | Cursor 账号（可关联 SuperGrok 等） |
| 你怎么用 | 提问 | 让它改代码 | 派活、审批、接管 |
| 交付物 | 一段回答 | 代码改动 | 在网站/应用/文件里做完的工作 |
| 持续性 | 会话级 | 会话/项目级 | Bot 长期存在，关机后继续跑 |

electrify.tw 的对比表把"持久云端工作环境、操作浏览器与网站、终端、Skill、Routine、多 Bot 分工、关闭本机后持续工作"列为 Grok Bot 独有的能力。【社区·electrify.tw】

![x.ai/bot 产品页首屏："Meet Grok Bot"，左侧是多个有名字的 Bot 列表](../images/sourced/s-xai-bot-hero.jpg)

*截图 10-1　x.ai/bot 产品页首屏："Meet Grok Bot"，左侧是多个有名字的 Bot 列表（来源：x.ai/bot 产品页（https://x.ai/bot），截图取自 xianyu110/grokbot 仓库 docs/assets/09-product-page.png，本书裁切；版权归 xAI）*

![Grok Bot 官方发布图](../images/sourced/s-xai-grokbot-og.jpg)

*截图 10-2　Grok Bot 官方发布图（来源：x.ai 新闻页 Introducing Grok Bot 的分享图（https://x.ai/images/news/introducing-grok-bot-og-2.png）；版权归 xAI）*



## 10.2 官方列出的五个差异点

官方 Overview 页总结了"Grok Bot 有什么不同"，转述如下：【官方·Overview】

1. **每个 Bot 都有电脑**。Bot 在持久云端电脑上运行，有浏览器、文件系统、终端；能用连接器时用连接器，其他情况用"电脑操作"（computer use）；你合上笔记本，工作继续。
2. **配置就是一条消息，而不是流程编排器**。建一个 Bot、描述工作、按它的请求授予权限即可；同一个 Bot 在桌面端和移动端都能找到。
3. **Bot 之间能协调**。可以并行工作、互相发消息、在群聊里共享上下文、转交任务归属——你不用当工具之间的"路由器"。
4. **能从示范中学习流程**。带着 Bot 走一遍多步骤路径，它可以存成 Skill 并按计划重跑。
5. **上下文会复利**。有名字的 Bot 会跨会话保留记忆、文件、浏览器会话与偏好，而不是每个任务都从零开始。

![产品页"Work with many Bots at once"功能区](../images/sourced/s-xai-bot-features.jpg)

*截图 10-3　产品页"Work with many Bots at once"功能区（来源：x.ai/bot 产品页（https://x.ai/bot），截图取自 xianyu110/grokbot 仓库 docs/assets/09-product-page.png，本书裁切；版权归 xAI）*


## 10.3 运行模型：一个账号，一台电脑，多个 Bot

这是全书最重要的一张图。

![Grok Bot 运行模型](../images/c10-architecture.png)

要点（均出自官方 Overview / Computer and apps / FAQ）：

- **电脑属于账号，不属于某个 Bot**。你的所有 Bot 共用同一台云电脑：浏览器 Cookie 与登录态共享、文件对每个 Bot 可见、命令行凭证共享，一个 Bot 可以接着另一个 Bot 保存的工作继续。
- **每个 Bot 有自己的"屏幕"**。多个 Bot 可以并行使用浏览器与桌面工具，但**同一个 Bot 同一时间只能在自己的屏幕上运行一个 computer-use 任务**。官方特别说明：这些屏幕是"分开的工作面"，**不是分开的安全边界**。
- **用户之间隔离严格**。安全文档提到每个成员有自己的电脑，用户之间严格隔离；但同一用户名下的 Bot 之间不隔离。
- **对话与学到的上下文按 Bot 分开**，而共享文件、浏览器会话、群聊消息和直接交接会在 Bot 之间传递上下文。

> 官方原话很直接："Do not use separate Bots as a security boundary."（不要把分开的 Bot 当作安全边界。）【官方·FAQ】

Flavio Copes 用一个四层结构描述同一件事：Bot →（对话、角色、记忆、Skill、Routine）→ 个人云电脑 →（浏览器会话、文件、命令行工具、应用）→ 插件与可选的本机访问；并补充团队文档把这台电脑描述为"托管的 Linux 虚拟机"。【社区·Flavio】

### "持久"不等于"永久"

官方建议把持久工作放在 `/workspace` 下，并用清晰的项目文件夹。文件、浏览器状态和支持的登录状态被设计为在正常的电脑更新与恢复后保留；但**临时目录、手动安装的软件包、未提交的应用状态**应视为可替换的。重要结果要拷到共享工作区或直接作为附件发回对话。【官方·Computer and apps】

Flavio 的说法很贴切：它是一台"托管的工作电脑，不是档案馆"。重要产物应当最终落到真正的记录系统里——代码仓库、文档库、CRM、项目管理工具等。【社区·Flavio】

![App Store 官方截图五联：一队 always-on agent、同时与多个 Bot 协作、登录你的工具、到处可用、带着完成的工作回来](../images/sourced/s-appstore-screens.jpg)

*截图 10-4　App Store 官方截图五联：一队 always-on agent、同时与多个 Bot 协作、登录你的工具、到处可用、带着完成的工作回来（来源：Apple App Store 上 Grok Bot 的官方截图（https://apps.apple.com/us/app/grok-bot/id6794501026），本书拼版；版权归 xAI）*


## 10.4 平台与入口

【官方·Overview / FAQ / Get started】

| 平台 | 支持情况 |
|---|---|
| macOS | Apple silicon 与 Intel |
| Windows | x64 与 Arm64 |
| Linux | x64 与 Arm64；`.deb` / `.rpm` / AppImage（在 x.ai/bot 的 **More downloads** 下） |
| iPhone | iOS 18 及以上 |
| iPad | iOS App 可在 iPadOS 18 及以上运行 |
| Android | Android 9 及以上 |

云端电脑运行在 Cursor 的云上。安全文档补充：Grok Bot 电脑目前运行在美国，这与 Cursor 的"仅美国数据驻留"计划不是一回事，后者默认不适用于 Grok Bot。【官方·Security】

> 来源冲突：awesome-grok-bot 清单对 Get started 页的旧注释写着"官方无 Linux 桌面"，DataCamp 教程（2026-08-27）也建议 Linux/Android/iPad 用户"自行确认"。截至本书编写时，官方 Get started 与 FAQ 已明确列出 Linux、Android 与 iPad 支持，旧说法已过时。

![Flavio 实测时的产品页与下载入口](../images/sourced/s-flavio-product-page.jpg)

*截图 10-5　Flavio 实测时的产品页与下载入口（来源：Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者）*


## 10.5 谁能用、怎么计费（变化最快的部分）

这一节的信息**变化非常快**，请务必以 App 内 **Usage & Billing** 页面与官方定价页为准。

**官方文档的表述**（Overview / FAQ / Get started，最后更新于 2026-09 至 10 月）：Grok Bot 包含在每一档付费个人 Cursor 计划和 Cursor Teams 计划中；也可以关联个人 SuperGrok、SuperGrok Plus 或 SuperGrok Heavy 订阅。订阅含**每周用量**，每周重置；符合条件的账号可以加按需用量，按模型与 token 成本计费；同时有 Cursor 与 SuperGrok 时，使用用量更多的那一个。【官方·FAQ】

**2026-10-12 之后的新口径**：官方定价页 [x.ai/pricing](https://x.ai/pricing) 推出了统一的 "The X Subscription"，列出 Free（$0）、Plus（$8）、Premium（$30）、Super（$100）、Ultra（$200）五档，Grok Bot 从 **Premium** 档开始列出；各档共享一个跨 Grok 与 Cursor 的 AI 用量池，每周刷新，用完可以充值（top-up）。Cursor 帮助中心的 Plans 页也已改写为：The X Subscription 的 Premium / Super / Ultra 含 Grok Bot，Plus 与 Free 不含；旧版 Cursor Pro / Pro+ / Ultra、Teams，以及 SuperGrok / X Premium+ 关联仍按旧规则。【官方·x.ai/pricing；Cursor Help·Plans】

**免费试用**：Cursor 帮助中心说明，试用是一笔"用量额度"，同时有 7 天窗口；额度按 Agent 步骤和 token 消耗，而不是按消息条数；一个大任务可能一次用光，用掉的额度不会恢复。【Cursor Help·Plans】DataCamp 与 Flavio 也给出了同样的提醒。【社区】

> 来源冲突与未核实项：
> - docs.x.ai 的 Overview/FAQ 仍用"包含在每档付费 Cursor 计划中"的旧表述，而定价页与 Cursor Plans 页已经是 The X Subscription 口径。两者并不矛盾（旧套餐用户仍适用），但新用户应以定价页为准。
> - x.ai/bot 产品页抓取到的定价片段写"Super：3.5x Premium usage"，而 x.ai/pricing 写 Premium 为 Plus 的 4 倍、Super 为 Plus 的 15 倍（折算约 3.75 倍 Premium）。两处倍数描述不完全一致，本书不做换算结论。
> - electrify.tw（2026-09-05）列出 "Cursor Pro US$20 / SuperGrok US$30" 等旧套餐价格，属于 The X Subscription 推出前的信息。

## 10.6 时间线（社区整理，供参考）

![时间线](../images/c10-timeline.png)

上图把社区资料与官方公告里的里程碑放在同一条时间轴上，括号中标注了来源。需要注意：其中不少条目来自官方 @bot 账号的帖子或更新日志，被 awesome-grok-bot 与橙皮书 × Awesome 手册转引；本书没有逐条打开原帖核对，属于"转引"级别的信息。

## 10.7 它适合做什么、不适合做什么

**适合**——Flavio 总结了"最好的 Grok Bot 工作"具备的七个特征：【社区·Flavio】

1. 重复发生；
2. 跨多个应用或网站；
3. 需要判断，而不仅是固定的数据转换；
4. 能从持久的登录会话与文件中获益；
5. 能产出可审查的交付物；
6. 大部分步骤无需审批也安全；
7. 有风险的最后一步可以被单独拆出来审批。

最典型的例子是"运营复盘"：定时检查几个来源、发现变化、调和矛盾信息、保存证据，最后给你一份简短的待决策清单。

**不适合**——同样来自 Flavio 的总结：

- **确定性的任务**：固定输入、固定规则、固定输出（例如表单入库、图片缩放、Webhook 发收据、每次 push 跑测试），写脚本或用自动化服务更便宜、更快、更好测；
- **硬实时任务**：不要把 Bot 放在支付请求与必需响应之间，或毫秒级健康检查、安全攸关的控制回路里；
- **需要分隔信任区的任务**：两份工作绝对不能共享 Cookie、文件、凭证、客户数据时，需要分开账号；
- **需要精确控制模型时**：官方安全文档说明模型选择由 Cursor 管理，没有面向用户的模型选择器，服务的模型组合可能随时间变化；需要固定模型、本地模型或掌控推理栈时，Grok Bot 不合适；
- **模糊的高风险自主**：不要用开放式指令 + 宽权限去管合同、财务决策、生产运维或客户沟通。

## 10.8 本章小结

- Grok Bot = 有名字的 AI 队友 + 一台账号级持久云电脑 + 连接器 + Skill/Routine + 审批。
- 所有 Bot 共享一台电脑，屏幕分开但**不是安全边界**。
- 持久文件放 `/workspace`，重要结果落到真正的记录系统。
- 资格与价格变化最快，以 x.ai/pricing、Cursor Plans 页与 App 内 Usage & Billing 为准。

---

### 参考来源

- Grok Bot overview：https://docs.x.ai/grok-bot/overview
- FAQ：https://docs.x.ai/grok-bot/faq
- Use the computer and apps：https://docs.x.ai/grok-bot/computer-and-apps
- Grok Bot security：https://docs.x.ai/grok-bot/security
- Get started：https://docs.x.ai/grok-bot/get-started
- 产品页：https://x.ai/bot
- 定价页：https://x.ai/pricing
- Cursor Help · Plans and billing：https://cursor.com/help/grok-bot/plans （2026-11-16 复核：该路径已重定向，原正文无法打开，现行入口见第 22 章 22.2）
- Flavio Copes：https://flaviocopes.com/grok-bot/
- DataCamp：https://www.datacamp.com/tutorial/grok-bot-tutorial
- electrify.tw：https://electrify.tw/what-is-grok-bot/
- awesome-grok-bot：https://github.com/RongleCat/awesome-grok-bot

![官方文档 Overview 页](../images/sourced/s-docs-overview.png)

*截图 10-6　官方文档 Overview 页（来源：官方文档 Overview（https://docs.x.ai/grok-bot/overview） 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI）*

