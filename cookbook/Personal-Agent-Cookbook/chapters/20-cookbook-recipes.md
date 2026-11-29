# 第 20 章 实战菜谱：20 道可照做的场景

<!--p2enrich-->
> **对应原理（上篇）**：第 9 章（十条设计原则与参考架构）；每道菜的"依据"即其对应的模式来源

下篇前面几章（第 10–19 章）是"厨房"和"刀具"，这一章是"菜"。每道菜按同样的格式写：

- **目标**：做完之后你得到什么；
- **准备**：需要的 Bot、连接器、输入文件；
- **Prompt 示例**：可直接粘贴、再按自己情况改写（中文写成，Bot 能理解中英文）；
- **步骤**：从手动跑通到（可选的）Routine；
- **提示与坑**：踩坑经验、审批边界；
- **依据**：这道菜的模式来自哪些资料。

![菜谱地图](../images/c20-recipe-map.png)

## 通用做法（每道菜都适用）

在开始任何一道菜之前，请先记住这五条（它们来自官方 Use cases 页的"七步法"、Skills 页的"为信任而设计"与 Flavio 的检查清单）：

1. **先只读、先草稿**。官方 Use cases 页的原话是：最好的角色负责一个可重复的结果；从"阅读并准备"的工作开始，审阅结果，然后再加批准后的动作或 Routine。
2. **一道菜一个 Bot**（或一个现有专职 Bot），不要让"万能助手"包办。
3. **手动跑通 → 纠正流程 → 存 Skill → 换输入再测 → Test run → 才排程**。
4. **会变的输入放在 `/workspace/<项目>/` 的文件里**，Routine 每次重读。
5. **外发、付款、删除、发布、改生产**一律审批；无人值守发起的审批约 10 分钟过期，所以 Routine 里的写操作最好设计成"产出草稿，等我回来看"。

下面所有 Prompt 里的"【】"是需要你替换的占位符。

![官方文档 Use cases 页](../images/sourced/s-docs-use-cases.png)

*截图 20-1　官方文档 Use cases 页（来源：官方文档 Use cases 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI）*


---

## 一、只读 · 出报告

### R01 单问题研究简报（研究侦察）

**目标**：针对一个具体问题，拿到一份带一手来源链接、区分"事实/传闻/可忽略"的简报。

**准备**：一个名为 "Research Scout" 的 Bot；不需要连接器（公开网页 + X 只读即可）。

**Prompt 示例**

```text
问题：【例如：Kubernetes 1.3x 中 sidecar 容器特性的当前状态与迁移注意事项】
要求：
1. 优先官方文档、Release Notes、KEP、带日期的原帖；二手盘点文只作线索，不作证据。
2. 每条结论必须附 URL；打开原页面核对后再写，不得只依据搜索摘要。
3. 输出四段：发生了什么 / 一手来源（带日期）/ 尚未证实的传闻 / 可以忽略的噪音。
4. 若只能用云浏览器而没有结构化接口，请在末尾说明。
5. 不要登录任何付费网站；不要发布或外发任何内容。
完成后把全文保存为 /workspace/research/【主题】-YYYY-MM-DD.md，并在对话里给我 8 行以内的摘要。
```

**步骤**

1. 新建 Bot，描述里写："每次只接一个问题；只读；每条结论带链接；查不到写'未找到'。"
2. 发上面的 Prompt，打开电脑视图观察它是否真的打开了原页面（DataCamp 的经验：电脑视图能证明访问过页面，但不能证明结论对）。
3. 逐条点开链接核对 2–3 条关键结论；有错就**纠正流程**（例如"版本号必须来自 Release 页"），让它重跑。
4. 满意后："把这个流程存成 Skill，叫 research-brief。"

**提示与坑**

- 这道菜基本不需要 Routine——研究问题每次都不一样。需要定期跟踪同一主题时，换用 R04。
- 让 Bot 写"无法核实清单"，避免一份流畅的总结掩盖不确定性。

**依据**：awesome-grok-bot《玩法提示词》"研究 / 侦察"；官方 Files and results（证据保全）；DataCamp（不以搜索摘要为证据）。

---

### R02 每日 AI 新闻日报（定时 Routine）

**目标**：每天早上一份 5 条以内、去重、优先官方来源的 AI 新闻摘要；没有大事就只发一行。

**准备**：一个专职 Bot "Daily Brief"；输入文件 `/workspace/daily-brief/sources.yaml`（关注的公司、产品、关键词、排除项）。

**Prompt 示例（第一次手动跑）**

```text
读取 /workspace/daily-brief/sources.yaml。
整理过去 24 小时（以 Asia/Shanghai 计）最重要的 AI 新闻：
- 优先官方博客、官方 X 账号、论文页；同一事件的多篇报道合并为一条，保留最原始的来源。
- 每条：一句话标题 + 一句话“为什么重要” + 原始链接 + 发布时间（带时区）。
- 最多 5 条，按重要性排序；如果没有达到“重要”标准的新闻，只回复“今日无重大更新”。
- 不要转发、不要点赞、不要在任何平台发帖。
保存到 /workspace/daily-brief/YYYY-MM-DD.md，并在对话里发摘要。
```

**步骤**

1. 手动跑 2–3 天，每天花两分钟检查：有没有漏掉重要事件、有没有把旧闻当新闻、链接是否原始。
2. 把纠正写进流程（例如"发布时间必须来自原页面"），存为 Skill `daily-ai-brief`。
3. 创建 Routine：

```text
每天 08:30（Asia/Shanghai）运行 /daily-ai-brief。
输入：/workspace/daily-brief/sources.yaml；文件缺失时报告失败并停止。
输出：写入 /workspace/daily-brief/ 下当天文件，并在本对话发摘要。
若某个来源不可达：列在顶部“未能检查”，继续其余来源。
不要外发任何内容。
```

4. 用 **Test run** 立刻跑一次，确认格式与停止点；之后再启用。

**提示与坑**

- electrify.tw 给出的示例几乎就是这道菜："整理过去 24 小时最重要的 AI 新闻，优先官方与原始来源，排除重复报道，挑出最值得关注的 5 则"，并建议确认结果后再保存为定期流程。
- 频率别贪：每天一次足够。每 15 分钟一次就是每天 96 次运行（Flavio 引 Lauren Tan）。
- 橙皮书的流水线版本："连续三天没有大事的日子，只发一行'今日无事'"——把"安静"写进验收标准。

**依据**：electrify.tw；官方 Skills and routines；Flavio；橙皮书 × Awesome 手册（第 19 章流水线）。

---

### R03 X 话题雷达

**目标**：跟踪 X 上某个话题或若干账号的新动态，只在出现"新的、相关的变化"时提醒。

**准备**：Bot "X Radar"。官方文档说明 Bot 可以在**不连接 X 账号**的情况下只读搜索公开帖子、读账号的帖子和提及、查看引用/转发、统计话题帖子数、看趋势与新闻；需要你的私信、书签、主页时间线时才要装 X 插件。

**Prompt 示例**

```text
关注以下账号与关键词（只读，不要以我的身份登录）：
- 账号：【@xxx, @yyy】
- 关键词：【"Grok Bot" routine, "Grok Bot" skill】
任务：
1. 汇总过去 24 小时与上述内容相关的新帖，按“产品更新 / 用户反馈 / 讨论热点”分类。
2. 每条附帖子链接、作者、发布时间（Asia/Shanghai）、引用或转发数（如能获取）。
3. 对“产品更新”类，尽量找到对应的官方文档或公告链接；找不到就标“仅见于 X”。
4. 不点赞、不转发、不回复、不关注任何人。
```

**步骤**：手动跑 → 存 Skill → 建每日或每半天一次的 Routine → Test run。

**提示与坑**

- Flavio：X 连接器比在 X 网站上点来点去更合适——调用更便宜，也不依赖页面布局；但 X 的 API 额度与 Grok Bot 用量分开，高频轮询会同时快速消耗两者。
- 发帖、点赞、关注、私信都应视为需要审批的动作。
- Flavio 的经验：人不需要"整个互联网的又一份总结"，有用的是"一小份新的、相关的变化清单，附证据"。

**依据**：官方 Computer and apps（Search and read X）；Flavio（X 集成、监控与每日研究）。

---

### R04 竞品 / 官方文档变更监控（哨兵型）

**目标**：每周检查一组页面（竞品定价页、官方文档、Release Notes），只报告变化，并说明变化的含义。

**准备**：Bot "Doc Watch"；`/workspace/doc-watch/pages.yaml`（URL 列表、关注的字段）；上次快照保存在 `/workspace/doc-watch/snapshots/`。

**Prompt 示例**

```text
读取 /workspace/doc-watch/pages.yaml 中的每个 URL：
1. 打开页面，提取我关注的字段（价格、限额、平台、“Last updated” 日期等）。
2. 与 /workspace/doc-watch/snapshots/ 下的上次快照对比。
3. 只报告变化：旧值 → 新值、页面链接、页面上的更新日期、你对影响的判断（标注为“判断”）。
4. 把本次提取结果写为新快照（按日期命名，不覆盖旧快照）。
5. 页面打不开或要求登录：记录为“未能检查”，不要猜测。
不要修改任何外部系统。
```

**步骤**：先手动跑一次生成基线快照 → 第二次运行验证"无变化"时的输出是否安静 → 存 Skill → 每周 Routine。

**提示与坑**

- Flavio 说他每两周跑一次 Routine 维护"支付/托管服务商比价"数据：固定爬虫只能告诉你"文字变了"，Bot 能读懂变化意味着什么。但**最终改数据前要人看**。
- 定时 Routine 适合这类"没有变化也值得确认"的场景；如果有事件源（如 RSS / GitHub Release 通知），优先事件触发。
- 本书自己就是这道菜的用户：Grok Bot 官方文档页底部都有 "Last updated" 日期，适合作为变更检测字段。

**依据**：Flavio（定期维护数据、哨兵与事件触发）；官方 Skills and routines（无数据/过期数据策略、幂等重试）；橙皮书（哨兵型）。

---

### R05 GitHub 仓库日报（工程师向）

**目标**：每天/每周汇总一组仓库的 Release、合并的 PR、新开的 Issue 与安全公告，标出需要你关注的 breaking change。

**准备**：Bot "Repo Scout"（第 11 章示例）；GitHub 连接器（只读起步）；`/workspace/repo-scout/repos.yaml`。

**Prompt 示例**

```text
读取 /workspace/repo-scout/repos.yaml（格式：owner/repo + 关注标签 + 我们当前使用的版本）。
对每个仓库，统计过去 7 天：
- 新 Release：版本、发布日期、是否含 breaking change（必须打开 Release 页核对）
- 已合并 PR：只列带关注标签的，附链接
- 新的 security advisory / CVE：附公告链接与受影响版本范围
然后对照“我们当前使用的版本”，列出建议升级项及理由（标注为“建议”）。
只读：不要评论、不要开 Issue、不要开 PR、不要打标签。
输出：/workspace/repo-scout/YYYY-MM-DD.md + 本对话 10 行摘要。
```

**步骤**：手动跑 → 核对两三个版本号 → 存 Skill（第 15 章 15.5 的模板）→ 每周一 09:00 的 Routine → Test run。

**提示与坑**

- awesome-grok-bot 转引官方 @bot（2026-09-30）：Bot 可以用 GitHub 与 Origin 插件管理 PR，并把编码任务交给 Cursor。这道菜只用"读"的部分；写操作见 R13。
- 对 Go 项目，可以让 Bot 在云电脑终端里对你的公开仓库跑 `go list -m -u all` 之类的只读命令作为补充证据（终端能力见官方 Computer and apps）；命令输出要附在报告里。
- 若想按事件触发（如某仓库发 Release 时），官方说明事件触发走 **Cursor 账号集成**，与 GitHub 插件是两条不同的连接。

**依据**：官方 Computer and apps / Skills and routines；awesome-grok-bot（GitHub/Origin 公告转引）；Flavio（API/CLI 优先于浏览器）。

---

## 二、出草稿 · 等你点头

### R06 收件箱分拣（先只读）

**目标**：每天早上一份"需要我回复/决策"的线程清单，附回复草稿；**不代发**。

**准备**：Bot "Inbox Triage"；邮件连接器（如 Gmail 或 Outlook，以 **Connect apps** 中可用为准）；可选日历连接器。

**Prompt 示例**

```text
你负责分拣我的收件箱，先只读。
每天早上：
1. 只看“可能需要我回复”的邮件；跳过 newsletter、收据、日历回执、自动通知和内部群发。
2. 每封：发件人、主题、一句话摘要、我需要做什么、建议截止时间、原邮件链接。
3. 需要回复的，起草一份回复草稿（使用草稿卡，不要发送）。
4. 列出今天的日历冲突。
5. 没有需要处理的邮件时，只回复“今天收件箱无需处理”。
在我在对应线程里明确同意前：不要发信、不要拒绝会议、不要下单、不要分享会议链接。
遇到验证码、2FA 或账号锁：停下来让我 Take over。
```

**步骤**

1. 连接邮件连接器（Connect apps → Add → 浏览器授权）。
2. 手动跑一周，每天在草稿卡上选 **Send** 或 **Discard**——官方说明，Bot 准备的邮件/Slack 消息会以可编辑草稿出现在对话里。
3. 把"什么算噪音"的纠正写进描述（例如"来自 noreply 的一律跳过"）。
4. 稳定后建每日 Routine。

**提示与坑**

- Flavio 转述官方 GTM 指南中的收件箱 Routine：只扫描可能需要回复的消息，跳过新闻信、收据、日历回执、自动通知和内部噪音；每条有用消息准备摘要与回复草稿；**不发送任何东西**；没有需要关注的就保持安静。"这些细节比'帮我管理收件箱'重要得多。"
- 注意：**邮件/Slack 草稿不会出现在群聊里**（官方 Chat and collaboration），这道菜请在一对一对话里做。
- 考虑用专用邮箱身份做外联类工作（第 13 章）。

**依据**：awesome-grok-bot《玩法提示词》"收件箱 / 日历"；Flavio（GTM 收件箱 Routine）；官方 Chat and collaboration（草稿卡）。

---

### R07 会议纪要 → 承诺清单与跟进草稿

**目标**：读新的会议纪要，分清"我承诺了什么"和"对方承诺了什么"，为每个对外承诺起草跟进消息。

**准备**：Bot "Meeting Follow-up"；纪要所在的文档连接器或共享文件夹。

**Prompt 示例**

```text
读取【文档位置】中昨天以来新增的会议纪要（以纪要为唯一事实来源）。
对每场会议输出：
- 我方承诺（谁、做什么、截止时间、纪要原文位置）
- 对方承诺（同上）
- 未决问题
- 需要我做决定的事项
为每个“我方需要对外跟进”的事项起草一条消息（草稿，不发送）。
纪要里没写的内容不要补；时间不明确就标“未注明”。
```

**提示与坑**

- Flavio 引用 GrokBot.dev 社区收录的"会议跟进 Bot"模式：读取新的转写稿，把"你承诺的"和"对方承诺的"分开。
- 官方 Use cases 的 Chief of Staff 示例也要求每条都写"来源、为什么重要、建议的下一步、我是否欠一个决定"。

**依据**：Flavio（社区模式与 GTM 指南）；官方 Use cases（Chief of Staff）。

---

### R08 周报与幻灯片

**目标**：从本周的工作记录（Issue、PR、文档、日报文件）生成一份结构化周报，并可选生成一份带演讲者备注的幻灯片。

**准备**：Bot "Weekly Report"；`/workspace/weekly-report/priorities.md`（本季度优先事项）；可选 Google Slides / PowerPoint 交付（见下方提示）。

**Prompt 示例**

```text
根据以下来源生成本周（周一至周五，Asia/Shanghai）周报：
- /workspace/repo-scout/ 与 /workspace/daily-brief/ 下本周的文件
- 【项目管理工具/文档链接】
结构：
1. 本周完成（每条附链接）
2. 进行中与风险（区分“事实”与“判断”）
3. 下周计划（只列与 /workspace/weekly-report/priorities.md 对应的事项）
4. 需要决策（我需要拍板的事）
另外生成一份 6 页以内的幻灯片，每页带演讲者备注；先给我看大纲，确认后再做完整版。
不要发送给任何人。
```

**步骤**：先要大纲 → 你确认 → 再要完整版 → 让它"在原产物上修改"而不是另起一份（官方 Files and results 的建议）。

**提示与坑**

- 官方 Files and results 列出"带演讲者备注的幻灯片"是可要求的交付物之一；awesome-grok-bot 转引更新日志称 v0.68.1 起可交付 PowerPoint 或 Google Slides，并会先给几版样张挑选【转引，待核实】。
- 官方 Get started 的示例："以后的周报都用这个格式：五条要点、来源链接放在行内、最后一节叫'需要决策'"——把格式偏好**明确说出来**，它会作为长期偏好保留。

**依据**：官方 Files and results / Get started；awesome-grok-bot（更新日志转引）；xianyu110（"周报助理"中文开场）。

---

### R09 报销与票据对账

**目标**：本周的报销汇总，对照政策标出例外，每个例外引用政策条款；为每位负责人起草一条补充材料的跟进。

**准备**：Bot "Expense Manager"；报销系统、财务邮箱、共享盘与表格的连接器；政策 PDF。

**Prompt 示例（改写自官方 Use cases）**

```text
附件 PDF 是已签署的报销政策，表格是本周的报销记录。
1. 从财务邮箱匹配收据，标出缺失分类与政策例外；每个例外引用政策的具体条款。
2. 汇总金额必须能与原始记录对上，列出核对过程。
3. 为每位负责人起草一条跟进消息（草稿）。
返回汇总表（新文件）与草稿；不要发送消息，不要修改任何报销状态，不要改动原文件。
```

**提示与坑**

- 官方建议：每个例外都要有政策引用，总数要能回溯到源数据。
- 这是"说明每个附件角色"的典型场景（第 17 章）：PDF 是政策、表格是流水、输出是新表、原件不动。

**依据**：官方 Use cases（Expense Manager）；官方 Files and results（附件角色示例）。

---

### R10 订阅断舍离

**目标**：从邮箱和账单页整理一份订阅台账，你逐行标注"留/砍"后，只取消你点名的那几项。

**准备**：Bot "Subscription Pruner"；邮件连接器；需要登录的账单网站由你接管登录。

**Prompt 示例**

```text
从我指定的邮箱【账号】和账单网站整理订阅台账，列：商家、金额、周期、最近扣款日、建议（留/砍，标为“建议”）、取消入口链接。
先把完整列表给我；在我对某一行明确标注“取消”之前，不要改任何套餐。
取消时：每一步遇到登录、验证码或支付确认都让我接管；取消完成后把确认页截图保存到 /workspace/subscriptions/，并记录确认编号。
```

**提示与坑**

- Flavio 提到 Bot Directory 中的 Subscription Pruner 模式："在碰任何东西之前先展示完整列表"。
- 取消订阅属于"修改外部账户"，即使是你点名的也建议 **Allow once** 逐条批准，并要求证据（确认页截图、编号）。

**依据**：awesome-grok-bot《玩法提示词》"订阅断舍离"；Flavio（Bot Directory 模式、证据要求）。

---

## 三、工程类

### R11 Bug 复现包

**目标**：把一份 Bug 报告变成可靠的复现包：确切步骤、期望 vs 实际、截图、浏览器与系统信息、控制台/网络记录，尽可能附最小测试用例。

**准备**：Bot "Bug Repro"；Issue 跟踪器连接器；staging 环境；测试账号凭证通过**安全交接**提供（不要贴进聊天）。

**Prompt 示例（改写自官方 Use cases）**

```text
阅读这个 Bug 报告：【链接】
在 staging 用一个全新的测试账号复现。返回：
1. 确切的复现步骤（编号）
2. 期望行为 vs 实际行为
3. 截图（保存到 /workspace/bug-repro/【issue号】/）
4. 浏览器与操作系统信息
5. 相关的控制台与网络请求记录
6. 若可能，一个最小测试用例
不要使用生产环境的客户数据；不要合并代码，不要推 main；需要登录时让我接管。
最后起草一条 Issue 评论（草稿，不要发布）。
```

**提示与坑**

- 官方明确：批准的测试凭证通过安全交接提供，而不是聊天。
- Flavio 列出了一份好复现报告的完整字段：测试的版本或部署、账号与环境、确切步骤、期望结果、观察结果、截图或录屏、控制台与网络证据、建议修复、已运行的测试。"最好的输出不是'我测过了'。"
- 持久电脑的好处：测试账号、浏览器状态、截图、仓库与工作文件可以在多次运行之间保留。

**依据**：官方 Use cases（Bug Reproduction）；Flavio（浏览器测试与软件工作）；awesome-grok-bot《玩法提示词》"工程复现 / 开单"。

---

### R12 Issue 分诊（事件触发）

**目标**：当某个 Slack 频道出现"带工单链接 + 需要复现"的消息时，自动开始复现，并把复现包发回 Grok Bot 对话，**不回帖到 Slack**。

**准备**：R11 的 Skill；通过 Cursor 账号集成设置的 Slack 事件触发（官方说明它与 Slack 插件是两回事，可能需要单独连接）。

**Routine 指令示例（改写自官方）**

```text
当 #【频道名】 中出现同时满足以下条件的消息：
- 包含【工单系统】链接
- 包含短语 “needs repro”
就运行 /bug-repro：打开工单，在 staging 复现，在本对话发复现包。
未经我批准，绝不回帖到 Slack。
同一工单 24 小时内只处理一次（先检查 /workspace/bug-repro/ 下是否已有该工单目录）。
```

**提示与坑**

- 官方强调匹配规则要窄："每条新消息都触发"会制造噪音、消耗用量，并增加对无关输入行动的风险。
- 最后一条"同一工单只处理一次"是对官方"重试尽量幂等"原则的落地。
- Routine 由无人值守事件发起，期间的审批卡约 10 分钟过期——所以把需要审批的动作（回帖）设计成"草稿 + 等你回来"。

**依据**：官方 Skills and routines（事件触发示例、为信任而设计）；官方 Approvals（过期规则）。

---

### R13 外循环 → Cloud Agent → PR

**目标**：Grok Bot 负责"外循环"（收集上下文、整理问题、写清任务），编码交给 Cloud Agent（"内循环"），最终拿回 PR、截图与视频。

**准备**：一个协调用 Bot；GitHub（或 Origin）连接；Cursor Cloud Agent 可用。

**Prompt 示例**

```text
目标：修复【问题描述】。
第一步（外循环，只读）：
- 汇总相关来源：【Slack 讨论链接】【Issue 链接】【设计文档】【相关代码路径】
- 写一份实现简报：背景、复现方式、验收标准、不在范围内的事、需要改动的模块猜测（标为“推测”）
- 把简报保存为 /workspace/eng/【任务名】/brief.md，然后停下来等我审阅。
第二步（我确认后）：
- 把简报交给 Cloud Agent 实现，要求附测试与截图/录屏。
- 回来后给我：PR 链接、改动摘要、测试结果、Cloud Agent 报告里引用的文件。
不要合并 PR，不要修改 CI 配置，不要推 main。
```

**提示与坑**

- 官方 Files and results：Cloud Agent 完成后，Bot 会把其最终报告里引用的图片、视频和其他文件复制到自己的电脑并附在回复里。
- Flavio 描述的 Matt Palmer 工作流：`新信息 → 审阅过的简报 → 编码 Agent → PR 与证据`；Bot 负责协调，编码 Agent 拿到聚焦的实现任务。他的建议是：问题起源于仓库之外时用这个模式；如果本来就是清晰的代码改动，直接交给编码 Agent。
- 社区记录（待核实）：Cloud Agent 可能不使用你在 Cursor 设置的默认模型；找不到 Grok Bot 拉起的 Cloud Agent 时可在 cursor.com/agents 按来源筛选。

**依据**：官方 Files and results（Cloud Agents）；Flavio（outer loop）；awesome-grok-bot（2026-09-30 公告转引、故障汇总）。

---

### R14 线上性能调查（只读）

**目标**：针对一次具体的性能退化，产出一份带截图和直链的调查报告，区分事实与假设。

**准备**：Bot "Perf Investigator"（第 11 章官方示例 "Piper"）；可观测性、分析、事故管理工具的只读访问。

**Prompt 示例（改写自官方 Use cases）**

```text
调查自昨天发布以来 checkout 延迟上升的问题。
查看仪表盘、trace 和火焰图，找出置信度最高的热点。
返回一份简短报告：截图 + 直接链接；“事实”与“假设”分两节。
不要修改告警，不要改任何生产设置。
```

**提示与坑**

- 官方建议：用 Routine 做**周期性健康报告**，而不是做无人监督的生产变更。
- 截图对快速变化的数据不够，要附上看板链接或导出（官方 Files and results）。

**依据**：官方 Use cases（Product Performance）；官方 Get started（Piper 示例）。

---

### R15 依赖与版本巡检（Go / C++ / 云原生）

**目标**：每周检查你关心的依赖（Go module、C++ 库、Helm chart、基础镜像）是否有新版本或安全公告，输出升级建议清单。

**准备**：Bot "Dep Watch"；`/workspace/dep-watch/deps.yaml`（名称、当前版本、上游 Release 页或公告页 URL）。

**Prompt 示例**

```text
读取 /workspace/dep-watch/deps.yaml。对每个依赖：
1. 打开上游 Release 页 / 安全公告页，记录最新版本与发布日期（必须来自页面原文）。
2. 若最新版本 > 当前版本：摘录 breaking changes 与安全修复条目（附链接）。
3. 给出升级建议：立即 / 计划内 / 观望，并写理由（标为“建议”）。
4. 页面打不开：列入“未能检查”。
只读：不要修改任何仓库、不要开 PR。
输出到 /workspace/dep-watch/YYYY-MM-DD.md，并更新一份 latest.json（依赖名 → 最新版本 → 检查时间，时区 Asia/Shanghai）。
```

**提示与坑**

- Flavio 建议把稳定、确定性的部分交给代码：如果只是比对版本号，脚本更便宜；Bot 的价值在于**读懂** Release Notes 里"这对我们意味着什么"。可以让 Bot 帮你写一个版本比对脚本放进 `/workspace/dep-watch/`，Bot 只处理"有变化"的条目。
- 记得在 Routine 里写"无变化时只发一行"。

**依据**：Flavio（何时用代码而不是 Bot、API/CLI 优先）；官方 Skills and routines（无数据策略）。

---

## 四、团队与运营

### R16 幕僚长日报（Chief of Staff）

**目标**：每天一份跨渠道摘要：只保留与你优先事项文档对应的条目，每条写来源、为什么重要、建议下一步、你是否欠一个决定。

**准备**：Bot "Chief of Staff"（可同时作为 Primary Bot）；Slack、邮件、日历、会议纪要、规划文档的连接器；`/workspace/_shared/priorities.md`。

**Prompt 示例（改写自官方 Use cases）**

```text
回顾昨天以来我批准的频道、收件箱、日历和会议纪要中的活动。
只返回能对应到 /workspace/_shared/priorities.md 中某项优先事项的条目。
每条：来源链接、为什么重要、建议的下一步、我是否欠一个决定。
另外：列出其他 Bot 没做完的活与被阻塞的 Bot。
不要发送消息，不要改会议。
```

**提示与坑**

- 官方建议：通过标注"哪些有用、哪些是噪音"来调教它，然后把摘要安排在你能审阅的时间。
- 《玩法提示词》的幕僚长版本增加了"每周提出下周派活、标出需要我批准的不可逆动作"，并提醒"不要把分开几个 Bot 当成安全边界"。
- 官方 PM 指南的"注意力清单（attention list）"思路（Flavio 转述）：Bot 记录正在获得关注的项目、当前状态和下一步，你可以对比"声称的优先级"与"时间实际花在哪"。Flavio 建议把它当报告，而不是自动归档消息或改优先级的授权。

**依据**：官方 Use cases（Chief of Staff）；awesome-grok-bot《玩法提示词》"幕僚长"；Flavio（attention list）。

---

### R17 多 Bot 写作流水线

**目标**：研究 → 技术审校 → 编辑，三个 Bot 通过 `/workspace` 文件交接，产出一份大纲与未决论断清单，不发布。

**准备**：三个 Bot：Research、Technical Review、Editor；一个群聊（可选，用于让交接可见）。

**Prompt 示例（改写自 Flavio 的分工示例）**

```text
@Research：收集【主题】的官方文档与 Release Notes，写入 /workspace/posts/【slug】/brief.md，每条附链接。
@TechReview：读取 brief.md，只核对其中的技术论断，补引用，写入 review.md；不要改写 brief。
@Editor：等两个文件都就绪后，产出一份大纲与“未决论断清单”。
任何人都不要发布任何内容。完成各自部分后，在群里用一行说明：产物路径 / 已完成 / 未解决 / 下一位负责人。
```

**提示与坑**

- 官方：群里 Bot 之间的交接消息目前仅文本；需要看图时让 Bot 私信对方。
- Flavio：共享电脑不等于共享记忆，交接要写明输出路径、完成内容、证据、未决事项、下一位负责人；多 Bot 群聊可能变吵，顺序型工作直接发给一个负责人 Bot 更省。

**依据**：官方 Chat and collaboration；Flavio（多 Bot 交接示例与失败模式）。

---

### R18 每周学习计划 Scout（DataCamp 案例改编）

**目标**：根据学习者档案文件，每周推荐不超过时间预算的学习资源，每项都核对过原页面的级别与时长。

**准备**：Bot "Scout"；`/workspace/learner-profile.md`（目标、预算、背景、偏好、已完成）。

**Prompt 示例（改写自 DataCamp 首次任务）**

```text
读取 /workspace/learner-profile.md。
在【学习平台】上搜索与当前目标相关的内容；考虑任何候选前，先打开它自己的页面。
选少量资源，使页面列出的时长总和不超过预算，从基础到实践排序。
每项：标题、类型、页面原文的级别与时长、链接、为什么适合这位学习者（一句话）、在顺序中的位置。
最后给出总时长与本周学习目标。
不要把搜索摘要当证据；页面没写时长或级别就写“未列出”，不要估算；目标太宽泛先问我。
给出计划后停下；不要替我报名任何课程。
```

**提示与坑**（DataCamp 实测）

- 第一次输出把一门课的级别写成 "Beginner"，而页面写的是 "Basic"——"一个有效链接和一个看似合理的标签并不够"，要求它重开所有页面核对。
- 时长区间（如 "1 hr – 3 hr"）要保留原文并说明用的是哪个字段，区间上限只用于预算检查。
- Skill 要对照学习者档案检查**先修条件**；不满足就排除，宁可返回"Total: 0"。

**依据**：DataCamp 教程全流程。

---

### R19 安全官周审计

**目标**：每周一次，审计共享电脑上的登录态、已安装连接器、活跃 Routine、Auto-review 规则漂移，输出"建议撤销什么"。

**准备**：Bot "Security Officer"；不需要额外连接器。

**Prompt 示例**

```text
每周一次，只读审计并输出报告：
1. 共享云电脑浏览器中当前保持登录的网站列表（只列站点名与最近使用时间，不要打开敏感页面、不要读取或导出任何 Cookie/密码）。
2. 已安装的连接器及其用途；超过 30 天未被任何 Routine 或任务使用的，标为“建议移除”。
3. 各 Bot 的活跃 Routine：归属、频率、上次运行结果；一次性监视任务若事件已过，标为“建议删除”。
4. /workspace 下疑似敏感文件（如 .env、*.pem、包含 token 字样的文件）——只列路径，不要打开内容。
5. 我需要人工检查的 Auto-review “Allow automatically” 规则（提醒我去 Settings 查看；你不要修改规则）。
不要登出、删除或修改任何东西；所有处置由我决定。
```

**提示与坑**

- 《玩法提示词》"安全官"角色的思路：每周审计已登录网站、secret card、Always allow 漂移，给出该撤销什么。本书版本强调**只列不动**。
- 官方撤除访问的顺序（第 18 章 18.8）就是这份报告的"处置清单"。
- 注意 Auto Review 不审查所有副作用（如记忆写入），审计报告也不能替代最小权限。

**依据**：awesome-grok-bot《玩法提示词》"安全官"；官方 Approvals（共享电脑边界、撤除访问）；官方 Security。

---

### R20 博客 / 站点每日巡检（Blog Pulse 改编）

**目标**：每天早上确认今天的文章已上线（首页 + RSS）、对比流量、检查最新部署是否成功，并写清"查了什么、没能查什么"。

**准备**：Bot "Site Pulse"；分析工具、部署平台、代码仓库的访问（尽量只读）；`/workspace/site-pulse/`。

**Prompt 示例（改写自 Flavio 的 Blog Pulse 角色）**

```text
你是【站点】的每日巡检员。每次报告：
1. 确认今天预定的文章已上线：检查首页与 RSS，附新文章链接。
2. 昨日访问量与“前四周同一星期几”的均值对比（不要与昨天比，周末天然偏低）；每个数字旁附看板 URL。
3. 列出 Top 5 页面及流量来源。
4. 检查最新一次部署是否无错误完成。
5. 事实与解读分开；每条论断附来源。
6. 保存为 /workspace/site-pulse/YYYY-MM-DD.md。
结尾：变了什么 / 可能需要注意什么 / 我查了什么 / 我没能查什么 / 三个建议的下一步。
可以读取已连接系统并准备草稿；未经批准不要发布文章、推送仓库、发邮件、关闭 Issue 或购买任何东西。
某个来源不可用时不要猜，记录缺失并继续其余检查。
```

**Routine 示例**

```text
每天 08:00（Asia/Shanghai）运行 /site-pulse。
完整报告存 /workspace/site-pulse/；本对话发摘要。
已连接来源不可用：完成其余检查，把不可用来源列在顶部。
不要发布、发邮件或修改任何外部系统；开 GitHub Issue 前先问我。
```

**提示与坑**

- Flavio 的第二轮纠正正是"比较周期选错了"：应与前四周同一星期几比较，并在每个数字旁附 URL；分析工具不可用时标记该节不可用，而不是用上一份报告填空。
- 他的实测：第二天早上的报告找到了当天的文章、确认了页面与 RSS，并把需要登录的分析来源标为"未核实"而不是猜测。
- 08:00 的时间点选在"预定文章 07:00 后发布"之后——日程要贴合真实业务时间。

**依据**：Flavio（Blog Pulse 全流程）。

---

## 五、组合套餐：一位云原生工程师的一周

把上面的菜组合起来，下面是一个建议的起步配置（从少到多，逐步加）：

| 第几周 | 加入的 Bot / Routine | 来自菜谱 | 审批要点 |
|---|---|---|---|
| 第 1 周 | Research Scout（无 Routine） | R01 | 全程只读 |
| 第 2 周 | Repo Scout + 每周一 09:00 Routine | R05 | 只读；任何写操作 Ask first |
| 第 3 周 | Daily Brief + 每天 08:30 Routine | R02 / R03 | 不外发 |
| 第 4 周 | Inbox Triage（先手动一周再 Routine） | R06 | 草稿卡逐条 Send/Discard |
| 第 5 周 | Chief of Staff 作为 Primary Bot | R16 | 不发消息、不改会议 |
| 第 6 周 | Bug Repro + 事件触发 | R11 / R12 | 不回帖 Slack；不碰生产数据 |
| 每周 | Security Officer 周审计 | R19 | 只列不动 |

每加一个 Bot，就在 `/workspace/_shared/roster.md` 里记一行：负责的结果、触发方式、能触达的系统、需要审批的动作、上次有用产出、上次检查用量的时间（Flavio 的名单建议）。第一周的定时运行结束后复盘一次：**如果你检查 Bot 花的时间比自己干还多，就删掉它**——这也是 Flavio 的结束语。

---

### 参考来源

- Use cases：https://docs.x.ai/grok-bot/use-cases
- Skills and routines：https://docs.x.ai/grok-bot/skills-routines-and-automations
- Files and results：https://docs.x.ai/grok-bot/files-and-results
- Use the computer and apps：https://docs.x.ai/grok-bot/computer-and-apps
- Message and collaborate：https://docs.x.ai/grok-bot/chat-and-collaboration
- Approvals, security, and privacy：https://docs.x.ai/grok-bot/approvals-security-and-privacy
- Get started：https://docs.x.ai/grok-bot/get-started
- Flavio Copes：https://flaviocopes.com/grok-bot/
- DataCamp：https://www.datacamp.com/tutorial/grok-bot-tutorial
- electrify.tw：https://electrify.tw/what-is-grok-bot/
- 橙皮书 × Awesome 手册：https://grokbot.aihuangshu.com/
- awesome-grok-bot《玩法提示词》：https://github.com/RongleCat/awesome-grok-bot/blob/main/prompts/playbook-prompts.zh.md
- xianyu110/grokbot：https://github.com/xianyu110/grokbot
