# 附录 术语表、提示词模板、检查清单与图片来源

## 附录 A　术语表（中英对照）

| 英文（官方界面/文档用语） | 本书译法 | 一句话解释 | 首次出现 |
|---|---|---|---|
| Grok Bot | Grok Bot | xAI 与 Cursor 推出的、自带云电脑的 AI 同事产品 | 第 10 章 |
| Bot | Bot | 有名字、有职责描述（Profile）、有独立对话和角色记忆的工作者 | 第 10 章 |
| Bot's computer / cloud computer | 云电脑 / 共享电脑 | 每个**账号**一台的持久云端电脑，所有 Bot 共用，含浏览器、文件系统、终端 | 第 13 章 |
| Screen | 屏幕 | 每个 Bot 在共享电脑上的独立屏幕；**不是安全边界** | 第 13 章 |
| /workspace | 工作区目录 | 云电脑上保存持久工作文件的位置；临时目录不可靠 | 第 13、17 章 |
| Take over / I'm done | 接管 / 交还 | 你接管电脑完成登录、2FA、验证码等"只能人做"的步骤，然后交还 | 第 13 章 |
| Secret request / secret card | 安全密钥请求 | 以专门卡片安全提交密钥，不进入聊天记录 | 第 13、18 章 |
| Connect apps / plugins / connectors | 连接应用 / 插件 / 连接器 | 账号层面安装的结构化集成，比浏览器操作更可靠 | 第 13 章 |
| Local computer / Execution on Local Computer | 本机 / 本机执行 | 让 Bot 在你注册的电脑上执行命令或读写文件，权限独立配置，默认每次询问 | 第 13、18 章 |
| Recover / Update / Reset | 恢复 / 更新 / 重置 | 云电脑出问题时的三级处理；Reset 可能丢失未同步工作 | 第 13、21 章 |
| Profile / description | 配置 / 职责描述 | Bot 的长期身份与边界说明，比单条消息更持久 | 第 14 章 |
| Primary Bot | 主 Bot | 社区用法（Flavio）：作为总入口和协调者的 Bot；官方文档未见此术语 | 第 14 章 |
| Group chat | 群聊 | 2–6 个 Bot 与你在同一对话中协作；审批、密钥、草稿不在群里进行 | 第 12 章 |
| Handoff | 交接 | Bot 之间传递任务；群内交接目前仅文本 | 第 12、14 章 |
| Template / Share | 模板 / 分享 | 把 Bot 配置做成可复制的链接，不含电脑、登录和对话 | 第 14 章 |
| Team Bot | 团队 Bot | 团队共用的一个 Bot（而非各自副本） | 第 14 章 |
| Skill | 技能 | 描述"怎么做"的可复用说明，用 `/` 调用 | 第 15 章 |
| Teach a task | 演示教学 | 录制一段不超过 10 分钟的浏览器操作（不录麦克风），生成草稿 Skill | 第 15 章 |
| Routine | 例程 | 规定"谁、何时、做什么"的定时或事件触发工作流 | 第 16 章 |
| Test run | 试运行 | 立即运行一次 Routine；**会做真实的外部动作** | 第 16 章 |
| Event trigger | 事件触发 | 由 Slack 消息等事件启动 Routine，通过 Cursor 账号集成配置 | 第 16 章 |
| Reviewable result | 可审阅结果 | 带来源、证据、待决事项的结果形态 | 第 17 章 |
| Draft card | 草稿卡 | 外发内容（邮件、消息）先以草稿形式等你 Send / Discard | 第 17、18 章 |
| Approval card | 审批卡 | 敏感动作执行前请求你批准；无人值守时约 10 分钟过期 | 第 18 章 |
| Auto-review / Auto Review | 自动审查 | 按规则自动放行或拦截动作；Ask first 优先于 Allow automatically | 第 18 章 |
| Ask first / Allow automatically | 先问我 / 自动允许 | Auto-review 的两类规则 | 第 18 章 |
| Legacy Privacy Mode | 旧版隐私模式 | 不允许所需云端存储的数据模式，Grok Bot 不支持 | 第 18、21 章 |
| Tag @bot | 在 X 上 @bot | 在 X 帖子中标记 @bot 让它回复；有地区与内容限制 | 第 19 章 |
| Cloud Agent | 云端编码 Agent | Cursor 的云端编码代理；Bot 可把实现任务交给它并取回 PR、截图 | 第 17、20 章 |
| On-demand usage | 按需用量 | 周额度之外按模型与 token 成本计费的用量 | 第 10 章 |
| Harness | 脚手架 / harness | 包在模型外面的那层程序：系统提示、工具、循环、上下文管理 | 第 2 章 |
| Agent loop | Agent 循环 | "模型思考 → 调工具 → 读结果 → 再思考"直到完成的循环 | 第 2 章 |
| Always-on agent | 常驻 Agent | 合上电脑也在干活、可被事件唤醒、知道何时安静的 Agent | 第 1 章 |
| Trigger / router | 触发器 / 路由 | 把 Slack、邮件、定时等事件去重、定优先级后交给 Agent 的入口层 | 第 3 章 |
| Durable workflow | 持久化工作流 | 每一步都有记录、崩溃后可从中断处继续的执行方式；公开资料里常提到 Temporal | 第 3 章 |
| send_to_user | 发给用户 | 一种常见描述是，客户端与服务器之间只保留这一个沟通工具（公开转写记作 "send user"）；富展示交给客户端 | 第 4 章 |
| Dynamic tool discovery | 动态工具发现 | 只把工具名放进上下文，需要时再读取完整 schema | 第 4 章 |
| Sub-agent / helper | 子智能体 / 帮手 | 主 Agent 派出的、带独立上下文的工作者；只把结果交回 | 第 5 章 |
| Prompt caching | 提示缓存 | 重复使用相同前缀以降低延迟与成本；缓存未命中应当作系统问题来查 | 第 5 章 |
| Compaction | 压缩 | 把长对话总结成短摘要；趁缓存还热时做，往往更便宜 | 第 5 章 |
| Auto review（通用） | 自动审查 | 由独立模型在执行前审查命令或动作；Grok Bot 中对应 Auto-review | 第 7、18 章 |
| Prompt injection | 提示注入 | 外部内容里藏着的"指令"；应当作数据而非命令 | 第 7、18 章 |
| Eval / inner & outer loop | 评测 / 内外循环 | 把线上失败变成评测并修复（内循环），再用于训练新模型（外循环） | 第 8 章 |

## 附录 B　提示词模板

以下模板均为本书根据官方"五要素"（目标、来源、边界、输出、完成标准）与社区实践整理，方括号处替换为你的内容。

### B1　五要素通用任务模板

```text
目标：【要达成什么，一句话】
来源：【只使用这些来源：链接 / 文件路径 / 连接器】
边界：【可以做什么；不可以做什么；哪些动作必须先问我】
输出：【格式、长度、保存位置（/workspace/...）、是否附截图/链接】
完成标准：【什么情况下算完成；查不到时怎么办】
```

### B2　Bot 职责描述（Profile）模板

```text
你是【名字】，负责【一个明确的结果】。
你服务的对象：【我 / 团队】。
你常用的来源：【连接器、网站、/workspace 目录】。
你的产出：【报告/草稿/文件】，统一保存到 /workspace/【目录】/。
常设边界：
- 只读为默认；任何发送、发布、删除、付款、修改生产系统的动作必须先问我。
- 不把密码、验证码、密钥写进聊天或文件；需要时发起安全密钥请求或请我接管。
- 结论必须附来源；事实与推测分开写。
- 查不到就写“未找到”，不要猜。
交接时写明：产物路径 / 已完成 / 证据 / 未解决 / 下一位负责人。
```

### B3　Skill 模板（六要素）

```text
# Skill：【名称】
用途：【什么时候用这个 Skill】
输入：【需要哪些参数或文件；缺失时先问】
步骤：
1. 【……】
2. 【……】
工具与来源：【连接器 / 网站 / 脚本路径】
输出：【格式与保存位置】
边界与审批：【哪些动作必须停下等我】
完成检查：【交付前自查的清单，例如：每条都有链接、数字与原页面一致】
```

### B4　Routine 模板

```text
负责 Bot：【名字】
日程：【每天/每周几 HH:MM，时区 Asia/Shanghai】 或 事件：【窄的匹配规则】
运行：/【skill 名】，输入【……】
结果：完整版保存到 /workspace/【目录】/YYYY-MM-DD.md，本对话只发摘要。
无变化时：只发一行“无变化”。
来源不可用时：完成其余部分，在顶部列出不可用来源，不要用旧数据填空。
审批：需要外发或修改的动作做成草稿等我回来；不要在无人值守时执行。
去重：同一对象在【时间窗】内只处理一次。
```

### B5　研究简报模板

```text
主题：【……】
只使用：官方文档、一手公告、论文/源码；二手来源要标注。
输出结构：
1. 一句话结论
2. 关键事实（每条附链接与访问日期）
3. 不同来源的冲突点
4. 仍不确定、需要人工核实的问题
5. 建议的下一步
长度不超过【800】字，保存到 /workspace/research/【slug】.md。
```

### B6　多 Bot 交接模板

```text
@【下一位 Bot】
产物：/workspace/【路径】
已完成：【……】
证据：【链接 / 截图路径】
未解决：【……】
你要做的：【明确的一件事】
不要：【越界的动作】
完成后：在本群用一行回复“产物路径 / 已完成 / 未解决 / 下一位”。
```

### B7　纠偏与停止

```text
停一下。当前做法的问题是【……】。
请改为：【新的做法】。
已经做过的【……】请先列出来，不要撤销，等我决定。
```

```text
Stop now。列出你已经执行的外部动作（如有），以及 /workspace 中新建或修改的文件。
```

### B8　自查与复核

```text
交付前请逐条自查并在末尾附“自查结果”：
- 每个数字是否能在附带链接的页面上找到原文？
- 是否把推测写成了事实？
- 是否有未经批准的外部动作？
- 有没有来源打不开而被跳过？列出来。
```

## 附录 C　检查清单

### C1　新建一个 Bot 之前

- [ ] 它负责的**结果**能用一句话说清吗？
- [ ] 现有的 Bot 能不能顺手做？（能就别建新的）
- [ ] 它需要哪些连接器？这些连接器所有 Bot 都能用，可以接受吗？
- [ ] 职责描述里写了常设边界（发送、发布、删除、付款、改生产必须先问）吗？
- [ ] 产出目录定在 `/workspace/` 下哪里？
- [ ] 在名单（`/workspace/_shared/roster.md`）里登记了吗？

### C2　把 Skill 变成 Routine 之前

- [ ] 在真实的一次性任务上手动跑通过至少一次；
- [ ] 输出格式已经稳定，不需要每次纠正；
- [ ] 写好了"无变化""来源不可用""需要审批"三种情况的处理方式；
- [ ] 日程与时区正确，两次运行至少间隔 5 分钟（官方下限），实际建议更疏；
- [ ] Test run 只用安全输入（它会做真实的外部动作）；
- [ ] 想好了怎么停：谁能关掉它、删除不可恢复。

### C3　每周安全复查

- [ ] 浏览器里保持登录的站点是否都还需要？
- [ ] 连接器是否有闲置可移除的？
- [ ] Auto-review 里的 Allow automatically 规则是否在悄悄变宽？
- [ ] 本机执行策略是否仍为"每次询问"或更严？
- [ ] 一次性的监视 Routine 是否已过期未删？
- [ ] 分享出去的模板链接里是否含有不该公开的配置？

### C4　联系支持前

- [ ] Grok Bot 版本、系统版本；
- [ ] 准确报错、Bot/Routine 名称；
- [ ] 时间与时区；
- [ ] Request ID / Conversation ID；
- [ ] 已尝试 Retry、重启、Recover、Update 的结果；
- [ ] 确认没有包含任何密码、验证码、私钥或密钥。

## 附录 D　限制与数字速查

| 项目 | 数值 / 规则 | 依据 |
|---|---|---|
| 每个 Bot 的 Routine 上限 | 50 个 | 官方 Skills and routines |
| 保留的运行记录 | 最近 20 次 | 官方 Skills and routines |
| Routine 最短间隔 | 两次运行至少 5 分钟 | 官方 Skills and routines |
| Teach a task 录制时长 | 最多 10 分钟，不录麦克风 | 官方 FAQ / Skills and routines |
| 桌面端单次附件 | 最多 6 个 | 官方 Troubleshooting |
| 附件大小 | 25 MB；视频 200 MB | 官方 Troubleshooting |
| 群聊 Bot 数量 | 2–6 个 | 官方 Chat and collaboration |
| 无人值守审批卡 | 约 10 分钟过期 | 官方 Approvals |
| 支持平台 | macOS、Windows、Linux（x64/Arm64）、iOS 18+、Android 9+、iPadOS 18+ | 官方 FAQ |
| 每个账号 Bot 上限 | 社区说法 50 个 | 【待核实】 |

> 数字随版本变化，使用前请以官方文档页面为准。

### 参考来源

- Get started：https://docs.x.ai/grok-bot/get-started
- Skills and routines：https://docs.x.ai/grok-bot/skills-routines-and-automations
- Approvals, security, and privacy：https://docs.x.ai/grok-bot/approvals-security-and-privacy
- Message and collaborate：https://docs.x.ai/grok-bot/chat-and-collaboration
- Troubleshooting：https://docs.x.ai/grok-bot/troubleshooting
- FAQ：https://docs.x.ai/grok-bot/faq
- 更新日志：https://x.ai/changelog/bot
- 官方模板市场：https://x.ai/bot/marketplace
- Flavio Copes：https://flaviocopes.com/grok-bot/
- xianyu110/grokbot：https://github.com/xianyu110/grokbot
- 社区 GitHub 教程与模板仓库清单见第 22 章 22.6（2026-11-16 核对）

## 附录 E　图片来源与授权

全书共 **46 张本书原创图**（含封面）与 **31 处引用截图**。原创图由 tools/ 下的脚本生成，可自由复用；引用截图的版权归原作者或原平台，本书仅为评论与教学目的引用，并在图注中逐一标明来源。未收录的图片及原因见 E3。

**E1　原创图（本书绘制）**

| 文件 | 生成方式 |
|---|---|
| images/00-cover.png | matplotlib（tools/charts.py） |
| images/c01-chat-vs-colleague.png | Graphviz（tools/part1_diagrams.py） |
| images/c01-four-eras.png | Graphviz（tools/part1_diagrams.py） |
| images/c02-agent-loop.png | Graphviz（tools/part1_diagrams.py） |
| images/c02-six-capabilities.png | Graphviz（tools/part1_diagrams.py） |
| images/c03-durable-vs-queue.png | Graphviz（tools/part1_diagrams.py） |
| images/c03-message-priority.png | Graphviz（tools/part1_diagrams.py） |
| images/c03-sleep-wake.png | Graphviz（tools/part1_diagrams.py） |
| images/c03-three-parts.png | Graphviz（tools/part1_diagrams.py） |
| images/c04-capability-ladder.png | Graphviz（tools/part1_diagrams.py） |
| images/c04-computer-reading.png | Graphviz（tools/part1_diagrams.py） |
| images/c04-dynamic-tools.png | matplotlib（tools/part1_charts.py） |
| images/c04-thin-client.png | Graphviz（tools/part1_diagrams.py） |
| images/c05-main-helpers.png | Graphviz（tools/part1_diagrams.py） |
| images/c05-memory-layers.png | Graphviz（tools/part1_diagrams.py） |
| images/c05-prompt-cache.png | matplotlib（tools/part1_charts.py） |
| images/c05-warm-compaction.png | Graphviz（tools/part1_diagrams.py） |
| images/c06-show-once.png | Graphviz（tools/part1_diagrams.py） |
| images/c07-safety-layers.png | Graphviz（tools/part1_diagrams.py） |
| images/c08-building-blocks.png | Graphviz（tools/part1_diagrams.py） |
| images/c08-flywheel.png | Graphviz（tools/part1_diagrams.py） |
| images/c09-blueprint.png | Graphviz（tools/part1_diagrams.py） |
| images/c10-architecture.png | Graphviz（tools/diagrams.py） |
| images/c10-grokbot-at-a-glance.png | Graphviz（tools/part1_diagrams.py） |
| images/c10-product-family.png | Graphviz（tools/diagrams.py） |
| images/c10-timeline.png | matplotlib（tools/charts.py） |
| images/c11-five-elements.png | Graphviz（tools/diagrams.py） |
| images/c11-onboarding.png | Graphviz（tools/diagrams.py） |
| images/c12-group-chat.png | Graphviz（tools/diagrams.py） |
| images/c13-access-ladder.png | Graphviz（tools/diagrams.py） |
| images/c13-recovery-order.png | Graphviz（tools/diagrams.py） |
| images/c14-bot-roster.png | Graphviz（tools/diagrams.py） |
| images/c14-context-layers.png | Graphviz（tools/diagrams.py） |
| images/c15-skill-anatomy.png | Graphviz（tools/diagrams.py） |
| images/c15-teach-a-task.png | Graphviz（tools/diagrams.py） |
| images/c16-frequency.png | matplotlib（tools/charts.py） |
| images/c16-routine-lifecycle.png | Graphviz（tools/diagrams.py） |
| images/c16-schedule-vs-event.png | Graphviz（tools/diagrams.py） |
| images/c17-reviewable-result.png | Graphviz（tools/diagrams.py） |
| images/c18-approval-flow.png | Graphviz（tools/diagrams.py） |
| images/c18-defense-layers.png | Graphviz（tools/diagrams.py） |
| images/c19-devices.png | Graphviz（tools/diagrams.py） |
| images/c19-tag-on-x.png | Graphviz（tools/diagrams.py） |
| images/c20-recipe-map.png | Graphviz（tools/diagrams.py） |
| images/c21-troubleshoot.png | Graphviz（tools/diagrams.py） |
| images/c22-awesome-sections.png | matplotlib（tools/chart13.py） |

**E2　引用截图**

| 编号 | 文件 | 内容 | 来源与授权 |
|---|---|---|---|
| 10-1 | images/sourced/s-xai-bot-hero.jpg | x.ai/bot 产品页首屏："Meet Grok Bot"，左侧是多个有名字的 Bot 列表 | x.ai/bot 产品页（https://x.ai/bot），截图取自 xianyu110/grokbot 仓库 docs/assets/09-product-page.png，本书裁切；版权归 xAI |
| 10-2 | images/sourced/s-xai-grokbot-og.jpg | Grok Bot 官方发布图 | x.ai 新闻页 Introducing Grok Bot 的分享图（https://x.ai/images/news/introducing-grok-bot-og-2.png）；版权归 xAI |
| 10-3 | images/sourced/s-xai-bot-features.jpg | 产品页"Work with many Bots at once"功能区 | x.ai/bot 产品页（https://x.ai/bot），截图取自 xianyu110/grokbot 仓库 docs/assets/09-product-page.png，本书裁切；版权归 xAI |
| 10-4 | images/sourced/s-appstore-screens.jpg | App Store 官方截图五联：一队 always-on agent、同时与多个 Bot 协作、登录你的工具、到处可用、带着完成的工作回来 | Apple App Store 上 Grok Bot 的官方截图（https://apps.apple.com/us/app/grok-bot/id6794501026），本书拼版；版权归 xAI |
| 10-5 | images/sourced/s-flavio-product-page.jpg | Flavio 实测时的产品页与下载入口 | Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者 |
| 10-6 | images/sourced/s-docs-overview.png | 官方文档 Overview 页 | 官方文档 Overview（https://docs.x.ai/grok-bot/overview） 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI |
| 11-1 | images/sourced/s-docs-get-started.png | 官方文档 Get started 页 | 官方文档 Get started 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI |
| 11-2 | images/sourced/s-flavio-macos-installer.jpg | macOS 安装器：把 Grok Bot.app 拖进 Applications | Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者 |
| 11-3 | images/sourced/s-flavio-sign-in-screen.jpg | 桌面端登录屏："Your team of always-on Bots that you can give real work to." | Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者 |
| 11-4 | images/sourced/s-flavio-account-authorization.jpg | 浏览器中的账号授权确认页（Sign in to Grok Bot） | Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者 |
| 11-5 | images/sourced/s-datacamp-app.png | 首次进入后的桌面主界面 | DataCamp 教程（Khalid Abdelaty，https://www.datacamp.com/tutorial/grok-bot-tutorial，原注 "Image by Author"），经 xianyu110/grokbot 仓库转引；版权归原作者 |
| 11-6 | images/sourced/s-flavio-create-first-bot.jpg | "Create your first Bot"：选头像、颜色、名字，下方有建议模板 | Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者 |
| 13-1 | images/sourced/s-datacamp-agent-computer.png | 打开 Bot 的电脑：在共享桌面里观看浏览器操作 | DataCamp 教程（Khalid Abdelaty，https://www.datacamp.com/tutorial/grok-bot-tutorial，原注 "Image by Author"），经 xianyu110/grokbot 仓库转引；版权归原作者 |
| 13-2 | images/sourced/s-flavio-plugins.jpg | Plugins 面板：按类别浏览并 Add 连接器 | Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者 |
| 13-3 | images/sourced/s-docs-computer-apps.png | 官方文档 Computer and apps 页 | 官方文档 Computer and apps 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI |
| 13-4 | images/sourced/s-awesome-01-grok-build-auth.png | 社区实录：用户说"已经登录了"，Bot 先核实登录是否真正生效，发现 Grok Build 尚未授权，便用已登录的浏览器重走授权并截图确认 "Connection successful" | RongleCat/awesome-grok-bot 仓库 assets/article/handover-case（https://github.com/RongleCat/awesome-grok-bot，CC0 1.0） |
| 14-1 | images/sourced/s-flavio-blog-pulse-role.jpg | 为 Bot 写职责描述（Flavio 的 "Blog Pulse" 每日审阅 Bot） | Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者 |
| 14-2 | images/sourced/s-docs-bots.png | 官方文档 Create and manage Bots 页："Give each Bot a clear job" | 官方文档 Bots 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI |
| 14-3 | images/sourced/s-flavio-primary-bot.jpg | "Introducing Primary Bot" 提示框 | Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者 |
| 14-4 | images/sourced/s-awesome-02-handover.png | 社区实录：用户请 Bot 接管一个仓库的维护；Bot 先盘点仓库现状，再说明卡在写权限，请用户连接 GitHub | RongleCat/awesome-grok-bot 仓库 assets/article/handover-case（https://github.com/RongleCat/awesome-grok-bot，CC0 1.0） |
| 15-1 | images/sourced/s-docs-skills-routines.png | 官方文档 Skills and routines 页 | 官方文档 Skills and routines 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI |
| 15-2 | images/sourced/s-awesome-03-keys-and-meetup.png | 反面教材（社区实录）：Bot 自行保存令牌并直接推送到 main 分支——这正是第 7 章和第 18 章建议用审批与最小权限防止的情形 | RongleCat/awesome-grok-bot 仓库 assets/article/handover-case（https://github.com/RongleCat/awesome-grok-bot，CC0 1.0） |
| 16-1 | images/sourced/s-flavio-daily-routine.jpg | 在对话旁的 Routine 面板里设置每日运行 | Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者 |
| 16-2 | images/sourced/s-datacamp-routine.png | DataCamp 教程中的 Routine 配置与运行结果 | DataCamp 教程（Khalid Abdelaty，https://www.datacamp.com/tutorial/grok-bot-tutorial，原注 "Image by Author"），经 xianyu110/grokbot 仓库转引；版权归原作者 |
| 17-1 | images/sourced/s-flavio-blog-pulse-first-run.jpg | 首次手动运行：Bot 列出它检查了什么、哪些数据源读不到 | Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者 |
| 17-2 | images/sourced/s-flavio-blog-pulse-morning-report.jpg | 交付物：一份结构化的晨报（Blog Pulse） | Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者 |
| 17-3 | images/sourced/s-flavio-update-old-posts-bot.jpg | 另一个 Bot（Update old posts）的工作记录与可审阅的结果 | Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者 |
| 18-1 | images/sourced/s-docs-approvals-security.png | 官方文档 Approvals, security, and privacy 页："Set a boundary in the request" | 官方文档 Approvals, security, and privacy 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI |
| 18-2 | images/sourced/s-awesome-04-small-site-promo.png | 社区实录：对话中出现 Auto Review 的 "Always allowed" 规则提示——放宽前请读 18.3 的建议 | RongleCat/awesome-grok-bot 仓库 assets/article/handover-case（https://github.com/RongleCat/awesome-grok-bot，CC0 1.0） |
| 20-1 | images/sourced/s-docs-use-cases.png | 官方文档 Use cases 页 | 官方文档 Use cases 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI |
| 21-1 | images/sourced/s-docs-troubleshooting.png | 官方文档 Troubleshooting 页："Sign-in does not complete" | 官方文档 Troubleshooting 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI |

### E3　考虑过但未收录的图片

| 图片 | 原因 |
|---|---|
| xianyu110/grokbot 仓库中的第三方购买页截图（13-momoai-buy-9.png）与该仓库封面 | 购买渠道截图与本书主题无关，且涉及第三方商业推广；封面为他人作品 |
| electrify.tw 文章配图 | 站点标注 DMCA 保护，未获授权 |
| 橙皮书配图 | 多为第三方用户推文截图，二次授权不明 |
| x.ai 预告片海报 | 照片类宣传图，缺少教学价值 |
| Google Play 截图、App Store 启动页 | 与已收录的 App Store 截图重复 |
| 屏幕录像 | 本书不收录录屏 |

### 参考来源（附录 E）

以下链接便于核对引用截图的出处，不是我的原创。

- xianyu110/grokbot（截图来源仓库，提交 fd38bc4，2026-10-14；仓库未附许可证文件）：https://github.com/xianyu110/grokbot
- RongleCat/awesome-grok-bot（CC0 1.0）：https://github.com/RongleCat/awesome-grok-bot
- Flavio Copes：https://flaviocopes.com/grok-bot/
- DataCamp：https://www.datacamp.com/tutorial/grok-bot-tutorial
- App Store：https://apps.apple.com/us/app/grok-bot/id6794501026
- x.ai/bot：https://x.ai/bot
