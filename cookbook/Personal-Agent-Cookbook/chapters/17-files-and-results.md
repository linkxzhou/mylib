# 第 17 章 文件与结果：输入怎么给，交付物怎么验

<!--p2enrich-->
> **对应原理（上篇）**：第 4 章 4.1（send_to_user 与富展示）、第 5 章 5.4（长输出写文件，主上下文只收结论）

官方建议：给请求附上源材料，并要求 Bot 以**你能检查、编辑和转交**的形式返回工作。【官方·Files and results】

## 17.1 附件

用附件控件或把文件拖进输入框，也可以粘贴图片和链接。常见支持的输入包括：【官方·Files and results】

- 图片、音频、视频；
- PDF 与纯文本文档；
- Word、Excel、PowerPoint；
- CSV、JSON、YAML 与源代码文件；
- HTML 与邮件文件；
- Jupyter notebook。

**数量与大小限制**（桌面端）：

| 项目 | 上限 |
|---|---|
| 一次附件数量 | 6 个 |
| 文档、图片、音频 | 每个 25 MB |
| 视频 | 每个 200 MB |

过大、加密、损坏或不常见的文件可能无法读取。排障文档建议把不常见格式导出为 PDF、CSV、纯文本或图片；同时提醒：**如果去除文档保护会违反你的数据政策，就不要这样做**。【官方·Troubleshooting】

**移动端分享**：在 iPhone 上可以从其他 App 用系统分享面板把照片、文件、链接或文本发进 Grok Bot——选 **Grok Bot**、选一个对话、选 **Attach**，内容会进入该对话的输入框；Android 的分享面板目前只接受文本。【官方·Files and results / Mobile】

### 说明每个附件的角色

官方示例（意译）：

> 这个 PDF 是已签署的政策，这张表是本月的交易。用政策核对表格，每个例外都引用对应的政策条款，返回一张新表和一份简短总结。**不要修改原件。**

这句话做了三件事：给每个附件命名角色、给出核对规则、保护原始文件。

## 17.2 分享链接

当 Bot 能从它的电脑或某个连接器访问该页面时，直接粘贴链接即可。私有页面需要通过电脑登录，或安装相应连接器。【官方·Files and results】

官方还提醒：消息与结果里的链接会在你的**系统浏览器**中打开，悬停在链接卡片上会先显示预览。**在输入凭证或批准外部动作前，总要检查链接目的地。**

## 17.3 要求一个可审查的结果

明确指定交付物及其验收标准。官方列举了几种形态：【官方·Files and results】

- 带标题与来源链接的文档；
- 定义好列与公式的电子表格；
- 带演讲者备注的幻灯片；
- 一个包含截图与日志的文件夹；
- 一份**尚未发送**的消息草稿；
- 一条简短建议，后面附上支撑证据。

对重要工作，让 Bot 把内容分成五部分：

![可审查交付物](../images/c17-reviewable-result.png)

1. 在源系统中找到的事实；
2. 假设或推断；
3. 已完成的动作；
4. 等待审批的动作；
5. 未解决的问题。

Flavio 说这个结构"能防止一份自信的总结掩盖 Bot 并不知道的东西"。他的 Blog Pulse 日报则用了另一种结尾结构：**变了什么 / 可能需要注意什么 / 我查了什么 / 我没能查什么 / 三个建议的下一步**。【社区·Flavio】

### 关于幻灯片与格式化邮件（转引）

awesome-grok-bot 转引官方更新日志：v0.68.1（10 月 7 日）新增可交付 PowerPoint 或 Google Slides 的幻灯片、格式化邮件，以及 1920 × 1200 的 Bot 屏幕。【社区转引·待核实】官方 Files and results 页列出了"带演讲者备注的幻灯片"作为交付物形态之一，但没有描述具体的幻灯片制作流程。

![首次手动运行：Bot 列出它检查了什么、哪些数据源读不到](../images/sourced/s-flavio-blog-pulse-first-run.jpg)

*截图 17-1　首次手动运行：Bot 列出它检查了什么、哪些数据源读不到（来源：Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者）*


## 17.4 预览生成的工作

文件、图片、链接和工具结果会以**卡片**形式出现在对话中。打开卡片可以预览支持的格式，然后保存文件、打开来源链接，或继续给反馈。【官方·Files and results】

要求 Bot **修改已有产物**，而不是生成互不相关的副本。官方示例（意译）：

> 更新你刚才创建的报告：给前两条论断加上来源链接，把最后那张表换成 CSV 附件。

![交付物：一份结构化的晨报（Blog Pulse）](../images/sourced/s-flavio-blog-pulse-morning-report.jpg)

*截图 17-2　交付物：一份结构化的晨报（Blog Pulse）（来源：Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者）*


## 17.5 Cloud Agent 的结果

Bot 可以把编码工作交给 Cloud Agent。Cloud Agent 完成后，Bot 会把其最终报告里引用的图片、视频和其他文件复制到自己的电脑，并附在回复里。在桌面 App 中，Cloud Agent 在对话里的卡片也显示同样的文件；打开图片或视频可以全屏查看。【官方·Files and results】

社区补充（【社区·awesome-grok-bot，待核实】）：如果找不到 Grok Bot 拉起的 Cloud Agent，可以在 cursor.com/agents 里按 **Source → Grok Bot** 筛选。

## 17.6 保全证据

一个好结果应当能被**独立审查**。按任务需要，可以要求：【官方·Files and results】

- 直接的来源链接；
- 能看到相关状态的截图；
- 带时区的时间戳；
- 输入与输出的文件名；
- 简洁的动作日志；
- 一份 Bot **无法核实**的事项清单。

对快速变化的数据，**不要只依赖截图**；能保留来源系统的链接或导出就保留。

Flavio 对浏览器操作的证据要求更具体：结果 URL、截图、时间戳、确认编号，以及它观察到的最终状态——因为"一个可视化动作看起来完成了，服务器可能其实拒绝了"。【社区·Flavio】

## 17.7 共享电脑上的文件

Bot 可以读取其他 Bot 存在 `/workspace` 里的文件。用项目文件夹和描述性名称让交接更可靠。共享工作区适合放中间材料，但**对话里仍应包含最终结果，或指向它的清晰链接**。【官方·Files and results】

DataCamp 的 `learner-profile.md` 是一个很好的"输入文件"范例——把每周会变的信息放在文件里，作为 Routine 的事实来源：【社区·DataCamp】

```markdown
# Learner profile
Current goal: AI agent orchestration
Weekly budget: 4 hours
Background: Comfortable with Python and basic LLM concepts
Preference: Practical, hands-on resources
Completed resources: None
```

> 安全提醒：Flavio 明确建议**不要把连接器密钥保存在 `/workspace` 下**，那里的文件对共享电脑上的每个 Bot 都可见。【社区·Flavio】

## 17.8 交付物验收清单

- [ ] 交付物的形态（文档/表格/幻灯片/文件夹/草稿）和验收标准在请求里写明了。
- [ ] 事实、推断、已做动作、待批动作、未决问题分开写。
- [ ] 每个关键结论都有来源链接；时间戳带时区。
- [ ] 有"无法核实"清单，没有用猜测填空。
- [ ] 最终结果在对话里，或在对话里有指向 `/workspace` 文件的链接。
- [ ] 要求修改时让 Bot 改原产物，而不是另起炉灶。

---

### 参考来源

- Files and results：https://docs.x.ai/grok-bot/files-and-results
- Troubleshooting：https://docs.x.ai/grok-bot/troubleshooting
- Grok Bot for Mobile：https://docs.x.ai/grok-bot/mobile
- Flavio Copes：https://flaviocopes.com/grok-bot/
- DataCamp：https://www.datacamp.com/tutorial/grok-bot-tutorial
- awesome-grok-bot：https://github.com/RongleCat/awesome-grok-bot

![另一个 Bot（Update old posts）的工作记录与可审阅的结果](../images/sourced/s-flavio-update-old-posts-bot.jpg)

*截图 17-3　另一个 Bot（Update old posts）的工作记录与可审阅的结果（来源：Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者）*

