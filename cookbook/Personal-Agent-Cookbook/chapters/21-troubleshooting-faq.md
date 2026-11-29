# 第 21 章 排错与常见问题

<!--p2enrich-->
> **对应原理（上篇）**：第 3 章 3.5–3.7（服务器上的 loop、持久化工作流与可重建的电脑）、第 8 章 8.3（产品变化快："把产品删掉"）

> 官方排错文档的第一句话就是本章的总原则：**先做破坏性最小的那一步。** 而且，Bot 的云端工作在桌面端或手机端断开时仍可能在继续——"界面连不上"不等于"活停了"。

![排错决策图](../images/c21-troubleshoot.png)

*图 21-1　按症状找入口：从最轻的动作开始，逐级升级（本书绘制，依据官方 Troubleshooting）*

## 21.1 一张"症状 → 首选动作"速查表

| 症状 | 首选动作（最轻） | 再升级 | 最后手段 |
|---|---|---|---|
| 登录不成功 | 保持应用开着，确认浏览器显示 Cursor 登录成功，手动切回应用 | 欢迎页再点 Sign in / 设置里 Sign In with Cursor | 确认账号有 Grok Bot 访问权限；SSO 走组织登录 |
| 电脑一直在"设置中" | 进度还在变就等 | 从错误态 Retry → 重启应用 → 检查应用更新 | Settings → Computer → Update Bot's Computer |
| 电脑连不上 | Retry / 重开对话 | 重启应用 → Recover computer | Update Bot's Computer → 最后才 Reset |
| Bot 好像卡住 | 看侧边栏状态，打开电脑画面 | 找问题、审批、登录、验证码或密钥请求 | 发一句短的纠偏，或直接"Stop now" |
| 网站一直要求登录 | Take over，自己登录、完成 2FA/验证码 | 确认登录后的页面已加载再交还 | 告诉 Bot 从当前页面继续 |
| 插件装不上/认证失败 | Connect apps → Your plugins → 确认在 Installed | 重开详情页走认证；用正确账号授权 | 源服务撤销过授权：移除后重连；检查是否需要管理员配置 |
| 附件读不了 | 核对大小/数量/加密/类型 | 导出为 PDF、CSV、纯文本或图片 | 不要为此违反数据政策去掉文档保护 |
| Routine 没跑 | 打开 Routine 检查启用、日程、时区 | 检查所属 Bot、插件认证、可达性、用量 | 查运行历史；Test run 只用安全输入 |
| 审批卡住 | 读清目标和参数 | 拒绝/取消 → 发替代指令 → 让它按新范围重新生成 | 检查 Auto-review 中匹配的 Ask first 规则 |
| 本机工作被拒绝 | 检查本机执行策略 | 对应电脑行的策略 | 非必要不开本机权限 |
| @bot 在 X 上没回 | 看是否地区未开放、帖子含视频、同时 @grok | 看 Tag @bot 文档的"保持安静"原因 | — |

（整理自官方 Troubleshooting；路径名以官方英文界面为准。）

![官方文档 Troubleshooting 页："Sign-in does not complete"](../images/sourced/s-docs-troubleshooting.png)

*截图 21-1　官方文档 Troubleshooting 页："Sign-in does not complete"（来源：官方文档 Troubleshooting 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI）*


## 21.2 逐项展开

### 登录不成功

官方步骤：认证在浏览器里进行时保持 Grok Bot 打开；确认浏览器显示 Cursor 登录成功；应用没自动回到前台就手动切回；在欢迎页重新选 **Sign in**，若已在应用内则从设置里用 **Sign In with Cursor**；确认账号有 Grok Bot 访问权限。组织使用 SSO 时，应完成组织登录，而不是换一个个人账号。

**一个专门的报错**：如果提示 **Legacy Privacy Mode**，说明账号使用的数据模式不允许 Grok Bot 所需的存储。需要修改 Cursor 账号的数据设置，或联系组织管理员。FAQ 也明确：Grok Bot 需要云端数据存储，因此不支持 Legacy Privacy Mode。【官方】

### 电脑还在设置中 / 连不上

首次设置和镜像更新可能需要几分钟，保持应用打开直到 **Starting your computer** 或 **Updating your computer** 完成。进度还在变就等；失败或不动了，按"从错误态重试 → 重启应用 → 检查应用更新 → Settings → Computer → Update Bot's Computer"处理。

电脑暂时不可达时，**Bot 配置和保存的对话不一定丢失**。官方恢复顺序（第 13 章"恢复顺序"图已画过）：

1. **Retry** 或重开对话；
2. 重启 Grok Bot 应用；
3. 在"不可达"状态下出现时选 **Recover computer**（确认对话框里叫 **Recover Grok Bot's Computer**）；
4. 没有恢复选项时，Settings → Computer → **Update Bot's Computer**；在 iPhone 和 Android 上是 Settings → Bot → Bot Computer 里的 **Reset Computer**；
5. 等待替换电脑可用；
6. 只有在恢复和更新都失败、且你接受丢失最近未同步工作时，才用 **Reset**。

关键区别：**Recover computer 和 Update 会保留持久文件与登录；Reset 回到最近一次保存的快照，可能丢失最近或未同步的工作。**【官方】

> 【社区】awesome-grok-bot 收录的论坛员工说明：退出登录后 Bot 数据仍在服务端，发不出消息时应**重新绑定原有电脑，不要 Reset**。论坛中也有 Reset 卡在半完成状态、Update 卡在 43%、电脑 48–72 小时停在 "starting up" 等报告——这些属于个案，遇到时请收集信息联系支持，而不是反复 Reset。【待核实：个案，未必适用于当前版本】

### Bot 好像卡住了

官方给的检查清单很朴素：看侧边栏和对话里的状态；打开电脑画面，看它是不是在等某个页面；找有没有问题、审批、登录、验证码或密钥请求在等你；当前路子不对就发一句简短的纠偏；需要终止就直接发"Stop now"。

还有两个容易忽略的原因：

- **同一屏幕一次只能跑一个电脑操作任务**：该 Bot 屏幕上已有的电脑任务可能需要先完成或被改道，另一个才能开始。
- **用量耗尽或达到按需消费上限**：从账号访问页或 **Usage & Billing**（该区域可用时）查看用量与账单。

### 网站反复要求登录

接管电脑自己登录 → 完成 2FA 或验证码 → 确认登录后的页面已加载再交还 → 告诉 Bot 从当前页面继续。**不要把密码或验证码贴进普通聊天。** 有些站点会让会话过期，或者每个敏感操作都要求验证，这不一定能避免。【官方】

> 【社区】awesome-grok-bot 收录了"云电脑登录 X 撞上站点风控登录锁"的论坛帖——云电脑的出口 IP 和行为模式可能触发站点风控，这时只能按站点规则处理，不要让 Bot 尝试绕过。

### 插件装不上或认证失败

官方步骤：从侧边栏打开 **Connect apps**，选 **Your plugins**，确认插件在 **Installed** 下；重开详情页选择认证动作；在浏览器里用**目标账号**完成授权；回到 Grok Bot 重试；检查连接器是否需要组织提供的变量或管理员配置。若在源服务那边撤销过授权，就移除插件再重连。

> 【社区·待核实】论坛中出现过的个案：某连接器显示"已连接"但工具数为 0、显示 51 个工具但 Agent 报找不到 MCP server、桌面端 Zoom 授权报 4700、1Password 在 Windows 上需要先在装有 1Password 桌面端的 Mac 上完成一次绑定。遇到"显示已连接但用不了"时，先按官方步骤移除重连，仍不行再带信息反馈。

### 附件读不了

核对：文件不超过 25 MB（视频 200 MB）；桌面端一次不超过 6 个附件；文件没有加密或密码保护；上传在发送前已完成；文件类型受支持。不常见格式可导出为 PDF、CSV、纯文本或图片。官方特别提醒：如果去掉文档保护会违反你的数据政策，就不要这么做。【官方】

> 【社区】论坛员工给过一个大文件的变通思路：聊天视频上限 200 MB，连接器目前不擅长接收大体积二进制；超大文件先在本地压缩/转码到限额以内，或改为放到云存储再让 Bot 读取链接。

### Routine 没有运行

打开 Routine 检查：已启用；日程与时区正确；所属 Bot 仍然存在；所需插件仍处于认证状态；电脑能访问源系统；用量或账号访问未被暂停。再看最近的运行历史有无失败。**Test run 只用安全输入——测试可能执行真实的外部动作。** 事件触发的 Routine，还要确认源频道、仓库和匹配规则仍然有效。【官方】

> 【社区·待核实】论坛有人报告"新的一天开始时 Routine 不会自动跑第一次，除非手动叫醒"。若你遇到类似现象，先核对时区，再看运行历史；仍复现则作为 Bug 反馈。

### 审批卡住

读清卡片上的目标和参数。卡片已不可操作时：能拒绝/取消就先拒绝/取消；给 Bot 发一条替代指令；让它按修正后的范围重新生成动作。

如果某个动作**总是**要求审批，去 **Settings → General → Bot → Auto-review** 找匹配的 **Ask first** 规则——包括管理员要求的团队规则。**Ask first 优先于 Allow automatically。**【官方】

> 注意路径差异：官方 Troubleshooting 写的是 Settings → General → Bot → Auto-review；Approvals 文档与部分社区教程写作 Settings → General → Auto-review。以你客户端里实际看到的为准（第 18 章已标注）。【待核实】
>
> 【社区】论坛帖"ExternalShell blocked despite Always allow"提醒：白名单仍可能被拦，Always allow 不等于永远允许——这与官方"Ask first 优先、Auto Review 仍会检查"的描述一致。

### 本机工作被拒绝

云电脑工作和本机工作使用**不同的权限**。打开 **Settings → General → Bot → Execution on Local Computer**（或 **Settings → Computer → Computers** 下该电脑的那一行）查看策略。除非任务确实需要你面前这台电脑上的文件或命令，否则保持本机访问关闭。【官方】

> 【社区】论坛员工说明（2026-09-19）：在已注册的本机上，Read / CopyFromBox / CopyToBox 等文件工具只限用户主目录范围，Shell 没有这个限制，所以其他盘符或指向主目录外的路径会被文件工具拒绝。【待核实：可能随版本调整】

### @bot 在 X 上没有回复

标记 @bot 还没有在所有地区开放；帖子包含视频、同时标记了 @grok，或未通过内部审核时，@bot 也会保持安静。第 19 章列了各种 @bot 回复的含义。【官方】

## 21.3 两类更新，别搞混

| | 应用更新 | 云电脑更新 |
|---|---|---|
| 入口 | Settings → Updates → Check for Updates，就绪后 Restart to Update | Settings → Computer → Update Bot's Computer |
| 作用 | 更新桌面端程序 | 重建云电脑 |
| 会不会重置云电脑 | **不会** | 保留持久文件与登录（官方） |

官方原话的意思是：Grok Bot 应用和 Grok Bot 的电脑**各自更新**，更新桌面应用不会重置云电脑。

> 【社区·待核实】社区教程提到：云电脑更新后，部分系统级安装（如通过 apt 安装的包）或某些状态目录可能不保留。稳妥做法是把环境准备写成 `/workspace` 下的脚本（例如 `setup.sh`），更新后让 Bot 重跑一遍。

## 21.4 联系支持前，先收集这些

官方建议准备：

- Grok Bot 版本；
- 操作系统及版本；
- 准确的报错信息；
- Bot 或 Routine 的名称；
- 大致时间与**时区**；
- 界面显示的完整 request ID 或 conversation ID；
- 重试、重启应用或更新云电脑后结果是否有变化。

**不要附上密码、一次性验证码、私钥或任何密钥值。**

可以直接复制下面的模板：

```text
【Grok Bot 问题反馈】
版本：
系统与版本：
Bot / Routine 名称：
发生时间（含时区，如 2026-10-20 09:30 Asia/Shanghai）：
报错原文：
Request ID / Conversation ID：
复现步骤：
已尝试：Retry □  重启应用 □  Recover □  Update Bot's Computer □
尝试后的变化：
（已确认未包含任何密码、验证码、私钥或密钥）
```

## 21.5 常见问题（FAQ 精选）

**Q：Grok Bot 和普通 AI 助手有什么不同？**
A：Bot 能使用一台持久的云电脑、已连接的工具、网站和文件去**完成工作**，而不只是回答问题；可以在后台持续工作、保留角色上下文、与其他 Bot 协作。【官方 FAQ】

**Q：在哪里和它对话？**
A：macOS、Windows、Linux 的桌面应用，或 iOS、Android 的伴侣应用；同一账号下 Bot 与对话跨设备同步。【官方 FAQ】

**Q：支持哪些平台？**
A：macOS（Apple 芯片与 Intel）、Windows（x64 与 Arm64）、Linux（x64 与 Arm64，提供 .deb、.rpm 和 AppImage）、iOS 18 及以上的 iPhone、Android 9 及以上；iOS 应用也可在 iPadOS 18 及以上的 iPad 上运行。【官方 FAQ】
> 注意：部分社区资料（如 awesome-grok-bot 早期条目"官方无 Linux 桌面"、一些教程的"仅 macOS/Windows"）已过时，以官方 FAQ 为准。

**Q：合上笔记本它还在干活吗？**
A：在。Bot 的工作运行在云电脑上，关闭应用、笔记本或手机都不会停止后台回合或 Routine。【官方 FAQ】

**Q：我的多个 Bot 共用一台电脑吗？能同时工作吗？**
A：共用。每个账号一台持久云电脑，Bot 们共享文件、浏览器会话和登录，**不要把分开的 Bot 当作安全边界**。可以并行推理、用连接器、处理文件；每个 Bot 在共享电脑上有自己的屏幕，一个 Bot 同一时间在自己屏幕上只跑一个电脑操作任务。【官方 FAQ】

**Q：Bot 会记住什么？**
A：稳定偏好、角色上下文、以往工作的摘要。它的对话和习得的角色与其他 Bot 分开，但共享文件、浏览器会话、群消息和直接交接可以在 Bot 之间传递上下文。重要决策请让它查当前来源，而不是依赖记忆。【官方 FAQ】

**Q：它能用任何网站吗？**
A：能用很多浏览器工具，包括没有专用连接器的服务；但站点可能阻止自动化、要求重新登录、出现验证码或要求人工确认，Bot 应把这些步骤交给你，而不是绕过。有连接器时优先用连接器。【官方 FAQ】

**Q：哪些动作需要我批准？**
A：取决于工具、动作风险，以及（启用强制时）你的 Auto-review 规则。密码、2FA、验证码等"只能人做"的步骤走接管。建议把常设边界写进每个 Bot 的描述，并为发送、发布、删除、购买、修改生产系统等动作添加**窄的 Ask first 规则**。【官方 FAQ】

**Q：多少钱？**
A：**这是本书资料冲突最多的一项。** 官方 FAQ（2026-09-29 更新）写的是：包含在每个付费的 Cursor 个人计划和 Cursor Teams 计划中，并可关联个人 SuperGrok / SuperGrok Plus / SuperGrok Heavy 订阅，两者都有时用额度更多的那个；订阅含每周用量，符合条件的账号可追加按需用量。而 x.ai/pricing 与 Cursor 帮助的 plans 页（本书抓取时）以 **The X Subscription** 档位描述（Premium 起包含 Grok Bot）。橙皮书 2026-10-16 的差分也记录"Cursor 帮助 plans/mobile 仍写 The X Subscription"。请以你账号的访问页与当期官方定价页为准，第 10 章有详细对比。【冲突，待核实】

**Q：能给团队/企业用吗？**
A：自助的 Cursor Teams Standard 与 Premium 席位包含 Grok Bot；企业访问正在逐步开放，管理控制因组织而异。【官方 FAQ】

**Q：能语音吗？快捷键？**
A：桌面端 `Cmd/Ctrl+D` 或 **Start voice input** 听写；iPhone/Android 用 **Start dictation**；**Start voice chat** 在桌面、iPhone、Android 上开启实时语音对话（它是按钮，没有快捷键）；Bot 也能发送可在对话中播放的语音备忘。设置是 `Cmd/Ctrl+,`。【官方 FAQ】

**Q：能改界面语言、用多个账号吗？**
A：Settings → **Language**；桌面端有 **Follow System** 和 20 多种语言，手机端跟随设备的选项叫 **System**，列表更短。桌面端在账号菜单里 **Switch account** / **Add account**。【官方 FAQ】

**Q：Skill 和 Routine 有什么区别？**
A：Skill 描述**怎么做**；Routine 把一个工作流分配给一个 Bot，并规定**何时运行**（按日程，或在支持的情况下由事件触发）。先在真实的一次性任务上测试 Skill，再把它变成 Routine。【官方 FAQ】

**Q：能演示给 Bot 看吗？**
A：**Teach a task** 可用时，从电脑画面录制一段浏览器工作流，Bot 把演示变成可审阅、可测试的**草稿 Skill**；逐步开放，录制上限 10 分钟。【官方 FAQ】

**Q：能把 Bot 分享给别人吗？**
A：Share 菜单 → **Create template** → **Copy link**，选择 **Public link** 或 **Team-only**（企业账号默认 Team-only）。对方能在 x.ai 预览并把副本加入自己的账号，**拿不到你的电脑、登录或对话历史**；但链接会暴露 Bot 的配置，分享前去掉密钥和机密内容。想让团队共用一个 Bot（而不是各自一份副本），发布 Team Bot。【官方 FAQ】

**Q：删除 Bot 会怎样？**
A：删除会移除 Bot 的活跃配置、对话和 Routine；因为 Bot 共享电脑，电脑上的文件和登录可能仍在。以后可能还要用它的成果就**隐藏**而不是删除。【官方 FAQ】

## 21.6 社区经验：省用量的几条实践

以下来自 awesome-grok-bot 收录的 Cursor 论坛员工回复（【社区转引】，未逐条在官方文档中核实）：

- **每轮都会重读该 Bot 的整段对话**：一个跑了一周的长对话，一步就可能消耗大量 token。建议按任务新开对话，把长期说明放进 Bot 的 Profile 或文档里。
- **群聊里每个收到消息的 Bot 都会跑一轮**：一次拉起很多 Bot 再进群聊会很快耗尽周额度。少建 Bot、删除闲置 Bot、禁止 Bot 之间互相致谢或频繁同步进度。
- **Routine 拉疏**：能按小时就别按分钟（官方硬性下限是两次运行至少间隔 5 分钟）。
- **精确改图给矢量源**：需要精确几何修改时，给 SVG、draw.io 或 CAD 源文件，而不是 PNG。
- **Origin CLI 在 Grok Bot 上是只读的**：合并 PR 请在网页 UI 或你自己的机器上完成。

这些与 Flavio 的建议方向一致：先用代码或确定性脚本处理稳定部分，Bot 只处理需要判断的部分；每次检查 Bot 花的时间比自己干还多，就该删掉它。

### 参考来源

- Troubleshooting：https://docs.x.ai/grok-bot/troubleshooting（页面标注最后更新 2026-10-12）
- FAQ：https://docs.x.ai/grok-bot/faq（页面标注最后更新 2026-09-29）
- Approvals, security, and privacy：https://docs.x.ai/grok-bot/approvals-security-and-privacy
- Tag @bot on X：https://docs.x.ai/grok-bot/tag-on-x
- The X Subscription 定价：https://x.ai/pricing ；Cursor 帮助 plans：https://cursor.com/help/grok-bot/plans
- awesome-grok-bot「社区与故障现场」：https://github.com/RongleCat/awesome-grok-bot （论坛帖均为 forum.cursor.com 链接，见该清单）
- 橙皮书 × Awesome 手册：https://grokbot.aihuangshu.com/
- Flavio Copes：https://flaviocopes.com/grok-bot/
