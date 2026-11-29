# 第 14 章 Bot 与多 Agent：职责设计与团队编排

<!--p2enrich-->
> **对应原理（上篇）**：第 5 章 5.2（一个主 Agent，许多帮手）、第 5 章 5.6（记忆分层）、第 8 章 8.7（从一个同事到一个团队）

官方对 Bot 的定义是：一个持久的 AI 队友，有名字、有职责、有自己的对话，以及随时间发展的工作上下文。【官方·Bots】

这一章讨论三个问题：**什么时候该新建一个 Bot？Bot 的描述该怎么写？多个 Bot 怎么组织才不乱？**

## 14.1 给每个 Bot 一个清晰的职责

官方建议，当工作在以下任一方面有明显区别时，就单独建一个 Bot：【官方·Bots】

- 目标或负责的领域；
- 使用的工具与来源；
- 工作风格；
- 审批边界；
- 周期性的日程。

好的职责例子是 **Talent Scout**、**Expense Manager**、**Bug Reproduction**；像 **General Helper** 这样的职责给 Bot 的指导更少，保存的上下文也更难复用。

用"运营语言"描述职责，官方示例（意译）：

> 负责每周的客户健康度复盘。拉取产品使用与支持信号，标出流失或扩张的证据，为客户成功团队产出一份带链接的观察名单。**未经批准，绝不联系客户或修改账户。**

Flavio 的版本更具体：好的描述回答六个问题——这个 Bot 负责什么结果？可用哪些来源？可用哪些工具？交付物长什么样？哪些动作需要审批？信息缺失时怎么办？【社区·Flavio】

他还建议把较长的描述分三段：

1. **不可妥协的规则**：证据要求、审批边界、禁止动作（很少改）；
2. **周期性工作**：负责的结果、来源、常规交付物（重新设计 Bot 时才改）；
3. **当前任务**：临时的优先级、截止日期或例外（随时可改，不必动安全规则）。

并提醒：描述里不需要"你很聪明、主动、世界一流"之类的词——**这些词不定义工作**；要定义的是来源、比较周期、证据、输出位置、停止条件和权限。

![上下文分层](../images/c14-context-layers.png)

![为 Bot 写职责描述（Flavio 的 "Blog Pulse" 每日审阅 Bot）](../images/sourced/s-flavio-blog-pulse-role.jpg)

*截图 14-1　为 Bot 写职责描述（Flavio 的 "Blog Pulse" 每日审阅 Bot）（来源：Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者）*

![官方文档 Create and manage Bots 页："Give each Bot a clear job"](../images/sourced/s-docs-bots.png)

*截图 14-2　官方文档 Create and manage Bots 页："Give each Bot a clear job"（来源：官方文档 Bots 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI）*



## 14.2 创建、编辑、置顶与隐藏

**创建**【官方·Bots】

1. 侧栏选 **New** 或按 `Cmd/Ctrl+N`；
2. 在 **New chat** 里选 **Create new Bot**，或输入名字后选 **Create "name" Bot**；
3. Grok Bot 创建并打开一个名为 **New Bot** 的 Bot；
4. 打开 Bot 菜单或选 **Edit Profile**，设置名字、标签（label）、描述与头像；
5. 用一个具体任务开始对话。

> 界面用词差异：DataCamp 教程（2026-08-27）写的是 "Create new agent"，入口为 "Bot actions → Edit Profile"；当前官方文档写 "Create new Bot"。不同版本客户端用词可能不同。

**编辑**：发现一条持久的偏好、边界或职责时，就更新描述。**任务相关的指令放在对话里，应当一直成立的规则放在描述里**：

| 放进描述（长期） | 放进消息（本次） |
|---|---|
| "未经批准绝不发送外部消息。" | "为这 12 个账户起草跟进邮件。" |

**置顶与隐藏**【官方·Bots】

- **Pin**：把活跃的 Bot 固定在侧栏顶部；
- **Hide from sidebar**：从主列表移除但不删除它的工作；在侧栏底部 **Hidden Bots** 里选 **Show in sidebar** 恢复（iPhone/Android 用 **Unhide**；当所有 Bot 都被隐藏时，主页会显示 **Show Hidden Bots**）；
- **隐藏不会暂停 Bot，也不会暂停它的 Routine。** 这一点 DataCamp 和 xianyu110 都特别强调过。

## 14.3 复制、分享、市场与删除

**复制（Duplicate）**：当你想用同一个角色作为另一个范围的起点时用——比如每个区域一个 Account Health Bot。副本名为 "`<name>` copy"，会带上 Profile、设置、已启用的 Skill、Routine 和头像；**不会**复制对话历史、学到的记忆或聊天附件。分配工作前先改名并给出新范围。【官方·Bots】

Flavio 提醒：复制对"聚焦"有用，但**不是安全隔离手段**，两个 Bot 仍然共享同一台电脑。【社区·Flavio】

**分享模板（Share）**【官方·Bots】

1. 打开 **Share menu**，选 **Create template**。Bot 会构建模板，完成后出现 **Copy link**、**View template details**、**Update template**；
2. 选择谁能打开链接：**Public link** 或 **Team-only**。Enterprise 账号默认 Team-only，其他账号默认公开链接；
3. 发送链接。接收者在 x.ai 上打开预览，可以选 **Add to Grok Bot**，需要 Grok Bot App 才能完成添加。

公开链接任何拿到的人都能打开，会显示 Bot 的共享配置：身份、描述、Skill 与 Routine。分享前要移除 API Key、内部 URL、客户数据以及任何你不会放进公开文档的东西。添加分享的 Bot 会在接收者账号上创建一个**副本**，不会给对方你的电脑、登录或对话历史。分享的 Bot 由其他用户创建，添加即表示接受第三方 Bot 条款。

Flavio 的补充与提醒：【社区·Flavio】

- 他把这比作"分享菜谱，而不是做好的菜"；模板可以包含指令、选定的记忆、Skill、Routine 和第一方集成，但**自定义 MCP 服务器、脚本和代码不会被复制**；
- 首次创建模板时什么都不会公开，先查看模板详情、检查每一项（指令与记忆、Skill 与 Routine、插件与集成、内部名称/URL/项目细节）再发布；**不要信任自动过滤能挡住机密信息**；
- 让原 Bot 为模板写安装说明：列出每个必需的插件、账号、API Key、MCP 服务器、本地文件、脚本与命令行工具，但不包含私密值本身；
- **把模板当作你没写过的软件对待**：安装前读详情，只连它需要的账号，从最小权限开始，先盯着跑一个安全任务。

> 已知问题（【社区·awesome-grok-bot / 橙皮书 × Awesome，截至 2026-08-29，待核实】）：曾有报告称公开分享链接导出时 `skills: []`，技能不会随模板带过去；变通办法是从预览复制 Skill 正文，让新 Bot 重新创建。本书无法确认该问题当前是否已修复。

**从 Marketplace 添加**：官方 Bots 页写道，侧栏的 **Marketplace** 也列出可添加的 Bot，选 **Add** 或打开后选 **Import Bot** 即可基于模板创建自己的副本。【官方·Bots】

> 来源冲突：awesome-grok-bot 转引官方更新日志称 v0.67/0.68 中 "Marketplace 改名为 Connect Apps"；而官方 Bots 页（2026-10-12 更新）仍写侧栏 **Marketplace**，Skills 页则使用 **Connect apps** 指代插件与技能入口。两者可能分别指"Bot 模板市场"和"插件/技能入口"，请以你的客户端为准。截至 2026-11-16，官方 Bot 模板市场页面为 https://x.ai/bot/marketplace ，更新日志为 https://x.ai/changelog/bot ，详见第 22 章 22.2、22.5。

**删除**：删除 Bot 会从 Grok Bot 移除其活跃 Profile、对话和 Routine。**共享电脑上的文件和登录不按 Bot 隔离，可能仍留在电脑上**。如果之后可能还需要这份工作，改为隐藏。【官方·Bots】

## 14.4 Bot 记得什么

Bot 可以保留稳定的工作偏好、重要事实，以及工作摘要，帮助它长期维持一个角色，而不必重放每条历史消息。但官方强调**记忆不能替代权威数据源**：【官方·Bots】

- 会变的事实留在源系统里；
- 重要决策时，要求 Bot 引用或重新打开当前数据；
- 直接纠正过时的假设；
- 把明确的安全边界写进 Bot 描述。

DataCamp 的做法值得照抄：把每周会变的学习者信息写进 `/workspace/learner-profile.md`，作为每次运行的"事实来源"，并要求 Bot 在文件缺失或过期时停下。【社区·DataCamp】

Flavio 也提醒记忆会带来新的维护工作：Bot 可能在政策变化后仍记得旧偏好；长对话可能混杂不相关的项目；一条方便的笔记可能变成非官方的事实来源。应当让记忆帮助 Bot 找到并解读权威来源，而不是悄悄替代它们。【社区·Flavio】

## 14.5 Primary Bot

Flavio 在 2026-09-30 打开 macOS App 时看到要求选择 **Primary Bot** 的对话框，App 的描述是："Primary Bot 主动工作，是你处理日常任务的首选，帮你解除阻塞，并在需要你帮助时来找你。"可以选 **Create Primary Bot** 新建，或 **Use an existing Bot** 提升一个已有 Bot；只能有一个 Primary Bot，侧栏有星标，其菜单里用 **Replace with different Bot** 代替 Delete。【社区·Flavio；他注明当时官方文档尚未描述此功能】

awesome-grok-bot 转引官方 @bot（2026-10-01）称 Bot 可以"在你开口前主动建议能帮忙的事"，且建议本身不计用量。【社区转引·待核实】官方 Tag on X 页提到的"main Bot（主 Bot）"接收 @bot 任务（第 19 章），二者可能相关，但本书未在官方文档中找到明确对应关系。

Flavio 的建议是把 Primary Bot 的职责保持很小：处理日常小请求、把属于其他 Bot 的工作转给它们、在某个 Bot 被阻塞或需要决策时来找你。

!["Introducing Primary Bot" 提示框](../images/sourced/s-flavio-primary-bot.jpg)

*截图 14-3　"Introducing Primary Bot" 提示框（来源：Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者）*


## 14.6 组织一支 Bot 小队

官方建议从**最小的有用名单**开始：【官方·Bots】

1. 让一个 Bot 端到端负责一个结果；
2. 只有当工作出现稳定的专家角色时，才加另一个 Bot；
3. 当交接本身需要被看见时，把 Bot 放进群聊；
4. 对外动作保持在清晰的审批边界之后。

官方示例：一个"网站发布"群组可以包括发布协调员、内容编辑和分析评审；协调员分配工作，群组把交接保存在同一个对话里。

![Bot 小队](../images/c14-bot-roster.png)

### 社区的编排经验

- **一个 Bot 启动工作的三种方式**：你发消息；Routine 或外部事件触发；另一个 Bot 调用它。第三种让 Bot 可组合——一个 Bot 负责结果，只在需要时调用专家。【社区·Flavio】
- **上限**：Flavio 与 xianyu110 都写"最多 50 个 Bot 与群聊合计"。【社区；本书阅读的官方页面未写明此数字，待核实】橙皮书认为实际可管理的规模约 5–8 个，"再多你会记不住谁是谁"。【社区·橙皮书】
- **名单要写在对话之外**：为每个 Bot 记录它负责的结果、如何启动、能触达哪些系统、哪些动作需审批、最近一次有用产出、上次检查用量的时间；运行一周后复盘，退役重复或"耗费的注意力比节省的还多"的 Bot。**Bot 的数量不是进步的度量。**【社区·Flavio】
- **任务账本放在外部系统**：Brian Lovin 用 Notion 数据库当任务账本，每个任务页记录进度、阻塞与下一步，旧任务更容易恢复。Flavio 强调这不是把 Notion 当作 Bot 的记忆，而是把 Notion 当作工作的**可见记录系统**。【社区·Flavio】
- **官方多团队指南**（Eric Zakariasson，转述自 Flavio）：一个项目一个频道、一份名单、一个管理者 Bot；先复用现有专家、团队保持小、没有合适角色且经批准才新建 Bot、进度停滞时把任务移到 `Blocked` 并联系人。他"一个管理者 + 五个专家"的上限是个人规则，不是产品限制。
- **按业务域切，而不是按软件切**：橙皮书建议"负责邮件的 Bot"是好设计，"负责 Chrome 的 Bot"不是；花钱的事交给一个专门的 Bot，授权范围最小化。【社区·橙皮书】
- **职责分离**：Flavio 转述官方移动开发指南中 Ryan Perry 的六 Bot 工作室：编排者路由工作；只有分析 Bot 能宣布"发现"；创意 Bot 把发现做成广告但不能买量；工程 Bot 负责应用与后端；基础设施 Bot 控制部署与回滚；Bug Bot 修明显的 Sentry 问题、不确定的上报。可复用的经验是：**把"谁能解读数据、谁准备改动、谁部署、谁花钱"分开**。

### 外循环与内循环：Grok Bot 与编码 Agent

Matt Palmer 把 Grok Bot 称作编码 Agent 外面的"外循环"：它收集上下文、探索问题、比较多个系统的信息（Slack 里的客户报告、Notion 里的政策、仓库里的代码），问题清晰后再为一个新的编码 Agent 准备干净的任务——那是"内循环"，从仓库、约定的计划和确切的实现请求开始。这样头脑风暴、死胡同和无关材料不会污染编码上下文。【社区·Flavio】

官方 Files and results 页也说明：Bot 可以把编码工作交给 Cloud Agent，完成后会把 Cloud Agent 最终报告里引用的图片、视频和其他文件复制到自己的电脑并附到回复里。【官方·Files and results】

![社区实录：用户请 Bot 接管一个仓库的维护；Bot 先盘点仓库现状，再说明卡在写权限，请用户连接 GitHub](../images/sourced/s-awesome-02-handover.png)

*截图 14-4　社区实录：用户请 Bot 接管一个仓库的维护；Bot 先盘点仓库现状，再说明卡在写权限，请用户连接 GitHub（来源：RongleCat/awesome-grok-bot 仓库 assets/article/handover-case（https://github.com/RongleCat/awesome-grok-bot，CC0 1.0））*


## 14.7 Team Bots（团队共享 Bot，简述）

官方 Bots 与 FAQ 页提到：若想让整个团队和**同一个** Bot 对话（而不是每人一份副本），可以发布 **Team Bot**。【官方·Bots / FAQ】

Flavio 根据 Team Bots 文档（2026-09-28 推出，Teams 与 Enterprise 公测）总结了几条要点：【社区·Flavio】

- 每个队友有私密对话，所有者看不到队友的对话，反之亦然；
- 需要登录的插件使用**发问者**的账号；用 key 或 token 配置的插件对所有人用同一个 key；
- 密钥对整个团队可用（队友看不到值，Bot 按名字使用），所以应添加**范围受限的只读服务账号密钥**，而不是个人密钥；
- 记忆分两层：团队记忆，以及按人私有的笔记；
- Routine 仍是个人的：为设置它的人运行、计入其用量；
- 所有者的对话跑在所有者的电脑上，每个队友的对话跑在队友自己的电脑上；Slack 频道与线程共享该 Bot 的一台独立电脑，所以频道线程里分享的内容应视为对整个频道可见。

本书未直接抓取 docs.x.ai/grok-bot/team-bots 页面，以上细节以官方文档为准。

---

### 参考来源

- Create and manage Bots：https://docs.x.ai/grok-bot/bots
- FAQ：https://docs.x.ai/grok-bot/faq
- Files and results：https://docs.x.ai/grok-bot/files-and-results
- Flavio Copes：https://flaviocopes.com/grok-bot/
- DataCamp：https://www.datacamp.com/tutorial/grok-bot-tutorial
- 橙皮书 × Awesome 手册：https://grokbot.aihuangshu.com/
- xianyu110/grokbot：https://github.com/xianyu110/grokbot
- awesome-grok-bot：https://github.com/RongleCat/awesome-grok-bot
