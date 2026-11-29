# 第 11 章 上手：从安装到第一个可用结果

<!--p2enrich-->
> **对应原理（上篇）**：第 2 章（harness：模型 + 工具 + 循环）、第 6 章 6.3（示范一次再沉淀）、第 7 章 7.4（不可撤销动作先审批）

本章按官方 Get started 的顺序走一遍，并穿插社区实测的注意事项。目标：**30 分钟内拿到第一个可审查的结果**。

![上手流程](../images/c11-onboarding.png)

## 11.1 开始前的三项检查

官方列出的前置条件：【官方·Get started】

1. **合格的计划**：见第 10 章 10.5 节。简单说，以账号在 App 内显示的资格为准。
2. **桌面 App**：macOS、Windows 或 Linux。
3. **一个能让第一个 Bot 做有用工作的应用或网站**。

还有一个经常被忽略的硬门槛：

> **Grok Bot 需要云端数据存储。** 使用 Legacy Privacy Mode（旧版隐私模式）的 Cursor 账号，必须先切换到受支持的数据设置，Grok Bot 才能启动。可以在 Cursor 隐私设置页（`cursor.com/dashboard/settings?openPrivacy=true`）查看账号设置。【官方·Get started】

如果你所在的团队由管理员管理隐私设置，这一步可能需要联系管理员（排障文档也这样建议）。

![官方文档 Get started 页](../images/sourced/s-docs-get-started.png)

*截图 11-1　官方文档 Get started 页（来源：官方文档 Get started 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI）*


## 11.2 安装桌面端

从 [x.ai/bot](https://x.ai/bot) 下载对应系统的安装包。【官方·Get started】

**macOS**

1. 选择 Apple silicon 或 Intel 版本；
2. 打开下载的磁盘映像，把 **Grok Bot** 拖进 **Applications**；
3. 打开 Grok Bot；若 macOS 要求确认，选 **Open**。

判断芯片：**Apple 菜单 → About This Mac**，显示 **Chip** 字段是 Apple silicon，显示 **Processor** 是 Intel。

**Windows**

1. 选择 x64 或 Arm64；运行安装程序；从开始菜单打开。

判断架构：**Settings → System → About → System type**。

**Linux**

Linux 版本随每个稳定版本发布，入口在 x.ai/bot 的 **More downloads** 下。

1. 按发行版选择：Debian/Ubuntu 用 `.deb`，Fedora/RHEL 用 `.rpm`，其他发行版用 AppImage；
2. 用包管理器安装 `.deb`/`.rpm`，或给 AppImage 加执行权限后运行；
3. 从应用启动器打开。

判断架构：

```bash
uname -m   # x86_64 → x64；aarch64 → Arm64
```

对于 Linux 用户，可以这样操作（以 Debian 系为例，文件名以实际下载为准）：

```bash
sudo apt install ./grok-bot_*_amd64.deb      # .deb
# 或
chmod +x Grok-Bot-*.AppImage && ./Grok-Bot-*.AppImage
```

> 注意：上面的文件名通配只是示意，官方文档没有给出具体文件名。

**更新**：Grok Bot 会自动检查更新，也可以在 **Settings → Updates → Check for Updates** 手动检查。【官方·Get started】

![macOS 安装器：把 Grok Bot.app 拖进 Applications](../images/sourced/s-flavio-macos-installer.jpg)

*截图 11-2　macOS 安装器：把 Grok Bot.app 拖进 Applications（来源：Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者）*


## 11.3 登录

【官方·Get started】

1. 在欢迎页选 **Sign in**；如果已经在 App 里，从 Settings 用 **Sign In with Cursor**。
2. 在弹出的浏览器窗口完成认证。
3. 浏览器确认登录成功后回到 Grok Bot。
4. 如果你的资格来自 SuperGrok 订阅，按提示关联：桌面端在 **Settings → Usage & Billing** 有 **Get Access with Grok**；iPhone/Android 的访问页提供 **Link Grok Account**，完成后点 **Finished Linking? Refresh My Status**。

Grok Bot 使用你的 Cursor 账号；如果组织要求 SSO，按正常的组织登录流程走。

社区补充两点：

- Flavio 提醒，浏览器会让你确认用哪个 Cursor 账号授权 Grok Bot——**只在确实是从 Grok Bot App 打开的页面上确认**。【社区·Flavio】
- Cursor 帮助中心说明，SuperGrok / X Premium+ 的关联是**永久的**，不能解除或迁到另一个 Cursor 账号，所以关联前确认登录的是正确的 Cursor 账号。【Cursor Help·Plans】

![桌面端登录屏："Your team of always-on Bots that you can give real work to."](../images/sourced/s-flavio-sign-in-screen.jpg)

*截图 11-3　桌面端登录屏："Your team of always-on Bots that you can give real work to."（来源：Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者）*

![浏览器中的账号授权确认页（Sign in to Grok Bot）](../images/sourced/s-flavio-account-authorization.jpg)

*截图 11-4　浏览器中的账号授权确认页（Sign in to Grok Bot）（来源：Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者）*



## 11.4 首次引导

首次使用时，Grok Bot 会介绍 Bot、共享电脑和 Routine，然后问你常用哪些工具。官方特别说明：**这些回答只影响首批队友推荐，本身不会连接或修改那些工具**。电脑在后台准备，最后一步打开 **Meet a future teammate**。【官方·Get started】

DataCamp 的实测经验：如果首次启动卡在这一屏，先**彻底退出 Grok Bot 再重开**；仍不行就更新桌面 App、再彻底退出重开，然后重新打开电脑视图并给它时间完成；接下来才是 Recover，Reset 只作最后手段，因为 Reset 可能丢失未同步的工作。【社区·DataCamp】

![首次进入后的桌面主界面](../images/sourced/s-datacamp-app.png)

*截图 11-5　首次进入后的桌面主界面（来源：DataCamp 教程（Khalid Abdelaty，https://www.datacamp.com/tutorial/grok-bot-tutorial，原注 "Image by Author"），经 xianyu110/grokbot 仓库转引；版权归原作者）*


## 11.5 创建第一个 Bot

在 **Meet a future teammate** 选一个推荐的队友，或选 **Create your own**，给 Bot 三样东西：【官方·Get started】

- 一个短名字；
- 一个主要职责；
- 一段"它应该怎么工作"的描述。

官方示例（意译）：

> **名字**：Piper
> **职责**：产品性能
> **描述**：用我们的可观测性工具调查产品性能问题。保留链接与截图，把证据和假设分开，返回一份简短总结，影响最大的问题放在最前。**绝不修改生产设置。**

之后要加更多 Bot，用 **New → Create new Bot**（或 `Cmd/Ctrl+N`）。官方的建议是：**专注的 Bot 比一个包揽一切的 Bot 能积累更有用的上下文**。

### 一个容易踩的坑：描述写得像"立刻开工"

DataCamp 作者第一次建 Bot 时，Bot 把 Profile 当成了一个现成任务，直接开始做一个无关的 ETL 计划。他停掉它、重建 Bot，并在描述里加了两条"等待规则"之后才正常：【社区·DataCamp】

- 把这份 Profile 当作长期上下文，不是任务；**等收到单独的消息再开始**。
- 目标含糊时先问一个澄清问题，不要猜。

xianyu110/grokbot 指南也记录了同样的经验。【社区·xianyu110】

### 中文工程师的第一个 Bot（示例）

```text
名字：Repo Scout
职责：开源仓库与依赖情报
描述：
- 你负责跟踪我指定的 GitHub 仓库与 Go/C++ 依赖的版本、Release Notes 和安全公告。
- 只读：不 push、不开 PR、不评论 Issue，除非我在对话里明确批准。
- 每条结论都给出原始链接（Release 页、Commit、CVE 公告），把“事实”和“你的判断”分开写。
- 查不到就写“未找到”，不要猜版本号或日期。
- 把这段描述当作长期规则，等我发单独的消息再开始工作。
```

!["Create your first Bot"：选头像、颜色、名字，下方有建议模板](../images/sourced/s-flavio-create-first-bot.jpg)

*截图 11-6　"Create your first Bot"：选头像、颜色、名字，下方有建议模板（来源：Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者）*


## 11.6 下第一个任务：五要素

在输入框打字，或用 **Start voice input** 听写（桌面 `Cmd/Ctrl+D`；iPhone/Android 用 **Start dictation**），也可以选 **Start voice chat** 进行实时语音对话。【官方·Get started】

官方建议，一个好请求包含五个要素：

![五要素](../images/c11-five-elements.png)

1. **Outcome**：要完成什么？
2. **Sources**：哪些应用、网站、文件或对话相关？
3. **Constraints**：Bot 必须避免什么、做之前要先问什么？
4. **Deliverable**：返回什么？
5. **Review point**：什么时候停下来等你？

### 五分钟练习（无需任何连接器或登录）

官方建议先附上一份文档，试这样的请求（意译）：

> 用五条要点总结这份文档。把每个日期、决定和未决问题分别列在单独的小节里，每一条都注明页码或章节。不要修改源文件。

### 第二个练习：在你自己的工具里

> 打开我们的分析看板，把本周新用户激活与前四周对比。找出变化最大的一步，起草一份简短的调查计划，并附上相关图表的链接。不要改任何看板。需要登录时叫我。

### 大任务先要计划

Flavio 建议：任务跨多个应用、运行时间长、或可能修改外部数据时，先让 Bot 出计划、不要执行：列出要用的来源与工具、可能改动的每个文件与外部系统、最终交付物与存放位置、每个需要批准的步骤、如何验证结果。小的只读请求则没必要走这套仪式。【社区·Flavio】

## 11.7 登录它需要的工具

当 Bot 遇到需要认证的应用时，它可能会请你接管电脑：【官方·Get started】

1. 在对话里的请求上点 **Take over**；
2. 自己输入密码、Passkey、两步验证码，或完成 CAPTCHA；
3. 点 **I'm done** 把控制权交还。

浏览器会话会保留在共享电脑上，所以**其他 Bot 在合适的时候也可以使用这个已登录的会话**。对于受支持的服务，也可以在侧栏 **Connect apps** 安装插件并在浏览器里授权。

> 千万不要把密码或一次性验证码贴进聊天。详见第 18 章。

## 11.8 审阅结果，点名长期偏好

让 Bot 修改不完整或格式不对的部分，并**明确说出长期偏好**，例如（意译官方示例）：

> 以后的周报都用这个格式：五条要点，来源链接放在行内，最后一节叫"需要决策"。

流程稳定后，再让 Bot 存成 Skill 或创建 Routine（第 15、16 章）。

## 11.9 xianyu110 指南的"六级用法心法"

xianyu110/grokbot 把上手经验浓缩为六条，与官方建议一致，抄录供参考：【社区·xianyu110】

1. 先装好；
2. 先连**一个**日常插件；
3. 一个窄职责，不是一整份岗位说明书；
4. 先建审批，再给自主权；
5. 稳定后再上 Routine；
6. 第一次定时任务要盯完整场。

## 11.10 橙皮书的"大脑倾倒"与"反向配置"

橙皮书 × Awesome 手册（grokbot.aihuangshu.com）推荐的第一个动作不是下命令，而是"大脑倾倒"：把你是谁、做什么、每天重复做什么、最近想推进什么一次性讲给 Bot；然后问它"如果是你，会建哪几个 Bot、各自职责和日常例行工作是什么"，让它反过来帮你设计工作台。【社区·橙皮书】

这个做法的好处是快，但要注意两点：

- 官方文档提醒，现有 Bot 也可以建议或创建新 Bot，"如果你想保持名单精简，先让它问你再创建"。【官方·Bots】
- 大脑倾倒的内容会成为 Bot 的记忆，而记忆**不是权威数据源**（第 14 章）。会变的事实请放进 `/workspace` 文件或源系统。

---

### 参考来源

- Get started：https://docs.x.ai/grok-bot/get-started
- Create and manage Bots：https://docs.x.ai/grok-bot/bots
- Troubleshooting：https://docs.x.ai/grok-bot/troubleshooting
- Cursor Help · Plans and billing：https://cursor.com/help/grok-bot/plans （2026-11-16 复核：该路径已重定向，原正文无法打开，现行入口见第 22 章 22.2）
- DataCamp：https://www.datacamp.com/tutorial/grok-bot-tutorial
- Flavio Copes：https://flaviocopes.com/grok-bot/
- xianyu110/grokbot：https://github.com/xianyu110/grokbot
- 橙皮书 × Awesome 手册：https://grokbot.aihuangshu.com/
