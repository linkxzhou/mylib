# 第 19 章 在 X 上 @bot 与移动端

<!--p2enrich-->
> **对应原理（上篇）**：第 1 章 1.3（"bot" 之所以成立，是因为大家都在发消息）、第 3 章 3.2（什么会唤醒它）、第 4 章 4.1（瘦客户端）

Grok Bot 有三个入口：桌面 App、移动 App，以及在 X 上 tag **@bot**。三者连接的是同一组 Bot、对话和同一台云电脑。

## 19.1 在 X 上 tag @bot

在 X 的帖子或回复里 tag [@bot](https://x.com/bot)，就能把那条帖子作为任务交给你的 Grok Bot。例如在一个讨论串里回复：【官方·Tag on X】

> @bot summarize this thread and send the key points to my Slack

@bot 会在 X 上用一条简短的回复确认你的 Grok Bot 已收到请求，你的**主 Bot（main Bot）**开始在云电脑上工作。**工作和结果都留在 Grok Bot App 中那个 Bot 的对话里**；@bot 在 X 上只发确认。

你的 Bot 会收到：你的帖子、你回复的那条帖子，以及这两条帖子引用的任何帖子（包括静态图片）。第一次请求成功时，X 会通知你：**tag 发起的请求会自动开始工作，并消耗你的 Grok Bot 用量**。

![tag 流程](../images/c19-tag-on-x.png)

### 前置条件

【官方·Tag on X】

- 一个**已连接 X 账号**的 Grok 账号：在 grok.com 打开 **Settings → Account**，点 **𝕏 Account** 旁边的 **Connect**；
- 同一个 Grok 账号拥有 Grok Bot 访问权限（从 x.ai/bot 下载 App；若资格来自 SuperGrok，按第 11 章关联）；
- **至少一个你自己的 Bot**。别人分享给你的 Bot 不能接收 tag 请求；
- X 账号所在地区支持 tag。

X for Grok Bot 插件是可选的：它让 Bot 能搜索帖子、读时间线、查提及、用趋势和书签；无论装没装，@bot 都会转发请求。

### 地区限制

tag @bot 对大多数国家的 X 账号可用，但**暂不支持**：澳大利亚、英国、欧盟、冰岛、列支敦士登、挪威。@bot 依据的是 **X 记录的账号所在国家**，你当前的位置和 VPN 都没有影响。如果 X 只记录了一个更宽泛的地区（如"South Asia"）或没有国家信息，也暂不可用。这些情况下 @bot 都不会回复。【官方·Tag on X】

### @bot 的回复代表什么

| @bot 的回复 | 含义 | 该做什么 |
|---|---|---|
| 一句话说已把请求发给你的 Grok Bot | 主 Bot 已接到任务 | 打开 Grok Bot 跟进工作、审阅结果 |
| "Sign up for Grok Bot: x.ai/bot" | 你发帖的 X 账号没有连接 Grok 账号 | 在 grok.com 连接 X，设置 Grok Bot，再 tag 一次 |
| "Grok Bot isn't set up yet. Open x.ai/bot" | 账号已连接，但你还没有自己的 Bot | 打开 Grok Bot 创建一个 Bot，再 tag 一次 |

【官方·Tag on X】

### @bot 不回复的常见原因

如果 @bot 没有回复，说明你的 Bot **没有收到**请求。常见原因：【官方·Tag on X / Troubleshooting】

- X 账号所在地区暂不支持；
- 你在一个已经包含 @bot 的讨论串里回复，但自己没有 tag @bot；
- 帖子同时 tag 了 @grok；
- 帖子、它回复的帖子或被引用的帖子含有**视频或 GIF**；
- 帖子没有通过内部审核；
- Grok Bot 没有关联到你的 Grok 账号，或你的每周用量已用完。

### 用法建议（本书整理）

- tag 请求会**自动开始工作**并消耗用量，所以主 Bot 的描述里最好写清边界：例如"来自 X 的 tag 请求只做阅读与总结，任何外发（包括发到 Slack）先出草稿"。上面官方示例里的"send the key points to my Slack"是一个外发动作，按第 18 章的原则，应该让它停在草稿。
- 适合 tag 的任务：总结讨论串、把一条产品反馈整理成 Issue 草稿、把一篇长帖的论点和来源整理成笔记。
- 不适合：需要大量私有上下文或高风险动作的任务——这些更适合在 App 里直接派给专职 Bot。

## 19.2 移动端

在 iPhone 或 Android 上可以开始工作、回答问题、批准步骤、审阅结果。移动 App 连接与桌面 App **相同的** Bot、对话、Routine、连接器和共享云电脑；App 关闭时工作在云端继续。【官方·Mobile】

![设备分工](../images/c19-devices.png)

### 要求与安装

- iOS 18 及以上的 iPhone，或 Android 9 及以上的手机；iOS App 也可以在 iPadOS 18 及以上的 iPad 上运行；
- 合格的计划（同桌面）；
- 网络连接。

从 App Store（iPhone）或 Google Play（Android）下载。【官方·Mobile】

### 登录与设置

1. 打开 Grok Bot；
2. 选 **Log In or Sign Up**；
3. 在浏览器完成 Cursor 认证；
4. 返回 App。若资格来自 SuperGrok，在访问页提示时选 **Link Grok Account**，在浏览器完成关联，再选 **Finished Linking? Refresh My Status**。

新用户可以完成首次引导、选第一个 Bot、等待共享电脑准备好；老用户直接进入已同步的 Bot 列表。【官方·Mobile】

**通知**：开启通知可以在 Bot 有结果、问题或审批请求时收到提醒。官方说明：当你在 macOS 或 Windows 上使用桌面 App 时，你拥有的 Bot 的通知会改发到桌面。awesome-grok-bot 转引官方 @bot（2026-08-18）称手机通知按 Bot 分组并显示该 Bot 的图标。【官方·Mobile；社区转引】

### 在手机上能做什么

【官方·Mobile】

- 发文本；用 **Start dictation** 听写；用 **Start voice chat** 实时语音；播放 Bot 的 **voice memo**；
- 拍照或附加照片；选择图片或文件；
- 在群里 @ 其他 Bot 或 `@everyone`；在线程中回复；表情回应；
- 离开对话时草稿按对话自动保存；
- 当 Bot 准备了邮件或 Slack 消息时，可以编辑草稿并选 **Send** 或 **Discard**；
- 用主屏的 **+** 选 **New Bot** 或 **New Group Chat**；编辑 Bot Profile、管理群成员、置顶或隐藏、删除 Bot；
- 打开电脑：观看浏览器或桌面工作、为密码/两步验证/CAPTCHA 接管、查看当前屏幕、用 **I'm done** 交还控制；
- 在 Bot 的 Profile 里查看 Routine 的日程、下次运行、指令和 **Run history**，用 **Active** 暂停或恢复，或删除 Routine；
- 从主屏搜索 **Messages**、**Bots**、**Group Chats**、**Files**、**Routines** 或 **All**。

### 移动端暂时做不到的事

- **编辑 Routine 的日程或指令、测试 Routine**，目前需要桌面 App；
- 部分高级桌面控制和**示范教学（Teach a task）**不在移动端提供；
- Android 分享面板目前只接受文本。

【官方·Mobile】

### Settings（移动端）

管理账号；安装或查看插件；编辑 Bot 设置；在可用时配置 Auto Review；选择外观；选择语言（**System** 跟随设备，列表比桌面短）；查看用量或管理符合条件的 App Store / Google Play 订阅；登出或删除账号。【官方·Mobile】

> 关于删除账号：awesome-grok-bot 转引 Cursor 帮助称，Grok Bot 没有独立账号，删除等同于删除 Cursor 账号及其 Bot、对话和云电脑；iOS 可删号，桌面只能退出。【社区转引·请在操作前阅读 Cursor 官方说明】

### 用手机的正确姿势

Flavio 的建议：把手机当作**快速派活**的入口，而不是一块缩小的管理屏。信息已经在屏幕上时，直接附截图而不是重新打字，让 Bot 提取日期、人名、地址和请求的动作；比如附一张活动邀请截图让它起草日历条目——如果日期、时区或人有歧义，Bot 应该先给你看它提取了什么，再改日历。【社区·Flavio】

橙皮书强调了一个心态转变：派活之后 Bot 会简短确认理解，然后"没声了"——不是卡住，而是在云电脑上干活；干完或需要审批时会像同事一样回来找你。"你是审批者，不是监工。"【社区·橙皮书】

---

### 参考来源

- Tag @bot on X：https://docs.x.ai/grok-bot/tag-on-x
- Grok Bot for Mobile：https://docs.x.ai/grok-bot/mobile
- Troubleshooting：https://docs.x.ai/grok-bot/troubleshooting
- Files and results：https://docs.x.ai/grok-bot/files-and-results
- Flavio Copes：https://flaviocopes.com/grok-bot/
- 橙皮书 × Awesome 手册：https://grokbot.aihuangshu.com/
- awesome-grok-bot：https://github.com/RongleCat/awesome-grok-bot
