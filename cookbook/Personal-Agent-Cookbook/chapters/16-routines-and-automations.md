# 第 16 章 Routine 与自动化：让 Bot 按时上班

<!--p2enrich-->
> **对应原理（上篇）**：第 6 章 6.4–6.5（Routine 排班与触发器）、第 3 章 3.1–3.2（睡眠、唤醒与路由）、第 1 章 1.2（知道何时安静）

Routine 告诉**一个** Bot 何时运行一个工作流：按日程，或在支持的情况下由事件触发。后台 Routine 可以在你的笔记本合上时运行。【官方·Skills and routines】

## 16.1 生命周期总览

![Routine 生命周期](../images/c16-routine-lifecycle.png)

Flavio 把最可靠的路径总结为：

```text
一次性任务 → 纠正后的任务 → 保存的 Skill → 测试过的 Routine
```

【社区·Flavio】这与官方 Use cases 页"把例子变成持久 Bot 的七步"一致：职责与边界写进描述 → 安全范围内跑一次真任务 → 改到可审查 → 存 Skill → 换输入测试 → **定义好重试与失败情况后才建 Routine** → 对外动作始终放在审批后。【官方·Use cases】

## 16.2 创建 Routine

向**应该负责这项周期性工作的 Bot** 提出请求。官方示例（意译）：【官方·Skills and routines】

> 每个工作日上午 8:00，针对当前的账户列表运行 Daily customer-risk Skill。在这个对话里发一份带链接的观察名单。不要联系客户。如果源数据不可用，报告失败，不要用旧数据。

创建时要确认六件事：

1. 归属的 Bot；
2. 日程与**时区**；
3. 输入来源；
4. 预期结果；
5. 审批边界；
6. 来源缺失时怎么办。

Bot 创建 Routine 后会显示下一次运行时间。

Flavio 列出的清单更完整，额外加了"输出目的地、通知阈值、无事可报时的行为"。【社区·Flavio】他特别强调**日程与通知策略是两回事**：一个监视任务可以每小时运行并保存每次检查，但只在价格变化、部署失败或越过某个阈值时才联系你——"安静的一次运行也是成功的运行"。

### 时区

官方 Skills 页提示时区与用量控制见 Settings and notifications 页（本书未抓取该页）。DataCamp 写的是在 **Settings → General → Agent** 设置时区。【社区·DataCamp，界面名称可能随版本变化，待核实】无论入口在哪，**在 Routine 指令里显式写出时区**（如 `Asia/Shanghai`）是最稳妥的做法。

![在对话旁的 Routine 面板里设置每日运行](../images/sourced/s-flavio-daily-routine.jpg)

*截图 16-1　在对话旁的 Routine 面板里设置每日运行（来源：Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者）*


## 16.3 事件触发

Cursor 账号集成可以由事件启动 Routine，例如一条 Slack 消息或一个 GitHub 通知。官方特别说明：**这些集成与 Slack、GitHub 插件是分开的**，可能需要单独的连接流程。【官方·Skills and routines】

定义一条**窄的匹配规则**和清晰的响应。官方示例（意译）：

> 当 `#customer-escalations` 里的一条消息包含工单链接和"needs repro"字样时，打开工单，在 staging 复现问题，并在这个对话里发一份复现包。未经批准绝不回帖到 Slack。

避免"每条新消息都触发"这类宽泛监听：它们制造噪音、消耗用量，并增加对无关输入采取行动的风险。

![定时 vs 事件](../images/c16-schedule-vs-event.png)

Flavio 转述 Eric Zakariasson 的建议：**有事件触发就优先用事件触发**——Slack 消息、GitHub 事件等只在有变化时才启动工作，而定时 Routine 即使无事可做也会醒来。但当"没有变化"本身值得检查时（比如"今天的文章是否按时发布"），就该用定时。【社区·Flavio】

社区补充（【社区·awesome-grok-bot，待核实】）：webhook 类 Routine 的 POST 地址和 sender key 只在桌面端的 Routine 卡片上显示，iOS 上看不到。

## 16.4 启用前先 Test run

创建或编辑 Routine 后，用 **Test run**。官方用醒目的提示强调：

> **Test run 会执行真实工作。** 它可以浏览网站、修改文件、调用已连接的工具。用安全的输入，并把写操作放在审批后面。【官方·Skills and routines】

Test run 后检查：

- 是否选择了**当前**的输入；
- 输出是否符合要求的格式；
- 每个动作是否都有来源或审计痕迹；
- 是否在预定的审批点停下；
- 失败状态是否明确。

Flavio 的做法：测试时把时间设成几分钟后（他用了 10:01），以便立刻观察第一次运行，测通后再改回真实需要的时间。【社区·Flavio】DataCamp 则直接用 Test run 代替"等到周一"，运行结果出现在 Run history 里并带完成标记。【社区·DataCamp】

![DataCamp 教程中的 Routine 配置与运行结果](../images/sourced/s-datacamp-routine.png)

*截图 16-2　DataCamp 教程中的 Routine 配置与运行结果（来源：DataCamp 教程（Khalid Abdelaty，https://www.datacamp.com/tutorial/grok-bot-tutorial，原注 "Image by Author"），经 xianyu110/grokbot 仓库转引；版权归原作者）*


## 16.5 管理 Routine

打开 Bot，选 **View conversation details**，再打开 **Routines**，可以查看它的 Routine 与最近运行。你可以：【官方·Skills and routines】

- 启用或暂停；
- 运行测试；
- 编辑日程或指令；
- 查看最近的成功与失败历史；
- 删除。

官方给出的数字：

| 项目 | 限制 |
|---|---|
| 每个 Bot 可拥有的 Routine | 最多 50 个 |
| 每个 Routine 保留的运行记录 | 最近 20 次 |
| 日程间隔 | 至少相隔 5 分钟 |
| 删除 Routine | 立即生效，**不可撤销** |
| 删除 Bot | 同时删除该 Bot 拥有的 Routine |

为控制无人值守的用量，Grok Bot 可能在你长时间离开后询问是否继续运行 Routine，如果没有回应就暂停。回来后检查被暂停的 Routine。【官方·Skills and routines】

移动端可以查看 Routine 的日程、下次运行、指令与 **Run history**，用 **Active** 暂停或恢复，以及删除；但**编辑日程/指令与测试 Routine 目前需要桌面 App**。【官方·Mobile】

Flavio 的两条运维建议：重要输出要保存在 Routine 历史之外（因为只保留 20 次）；一次性的监视 Routine 在事件过去后要删除，否则它会一直醒来、一无所获、白白消耗用量。【社区·Flavio】

## 16.6 为信任而设计

官方的七条设计原则（意译）：【官方·Skills and routines】

1. 先自动化**准备**工作，再自动化**执行**；
2. 让 Bot 先起草、对账或建议；
3. 发送、购买、删除、发布、修改生产系统都需要审批；
4. 包含"无数据"与"过期数据"策略；
5. 尽可能让重试**幂等**；
6. 告诉 Bot 部分完成时向哪里报告；
7. 网站、连接器或源格式变化后重新测试。

对工程师而言，第 5 条值得展开：例如"创建 Issue"这类写操作，应先查询是否已存在同标题/同指纹的 Issue；"写日报文件"用日期命名、覆盖写，而不是追加；"发草稿"只生成草稿卡片，不直接发送。

## 16.7 用量：频率是最大的变量

![频率与运行次数](../images/c16-frequency.png)

Flavio 引用 Lauren Tan 的提醒：每 15 分钟运行一次的 Routine 一天就是 96 次；每小时或每天几次通常就够。每次运行都消耗用量，即使醒来什么也没发现。长对话也会让周期性运行更贵，因为每次都要处理更多上下文——**把周期性工作交给一个新的、专注的 Bot**。【社区·Flavio】

橙皮书总结了"六个隐形吞金兽"：重复交代背景、让主力 Bot 干杂活、失败的尝试、无意义的轮询、在一个 Bot 里无限连聊、简单任务拉起一大群 Bot。省用量的心法包括任务分层、能 Routine 化就 Routine 化、验收标准前置（返工等于双倍计费）、留意每周重置节奏。【社区·橙皮书】

关于超额计费，Cursor 帮助中心的说法是：在旧版 Cursor 计划上，每周包含用量用完后，若开启了按需用量（On-demand），工作会继续并计入按需月度上限；该上限**不是运行中途的硬停止**，已经在跑的 Bot 可以越过上限完成；若关闭按需，用量用完 Grok Bot 就会停。旧版 Teams 计划默认开启按需。The X Subscription 则改为用预付额度充值（top-up）。【Cursor Help·Plans】

> 社区说法（【社区·awesome-grok-bot / 橙皮书，待核实】）：周额度用完后会"自动溢出到共享 On-Demand 计费且应用内无警告"，建议把 On-Demand 上限设为 $0。Cursor 帮助中心的描述与之部分吻合（开启按需时会继续计费），但"无警告"一点本书未能核实。

## 16.8 无人值守的三种形态

橙皮书把无人值守分成三类：【社区·橙皮书】

- **哨兵型**：定时扫描 + 异常上报（盯竞品、价格、舆情、服务），平时静默、有事才说话——最适合第一个上；
- **流水线型**：多个 Bot 串成链，每一环是独立 Bot，靠消息接力；
- **夜班型**：把重活放在夜里跑（如过夜给销售线索评分），早上看报告。官方 Use cases 页的 Sales Outbound 示例也建议"输出可靠后，建一个停在审查名单的夜间研究 Routine"。【官方·Use cases】

以及三道质控保险：**验收标准前置、抽样复核、异常上报通道**——"无人值守系统最怕的不是出错，是出了错还一声不吭地继续跑"。这与 Flavio "让每个 Bot 一旦无法推进就立刻报告，不要把剩余的计划耗在重试同一步上"的建议一致。

## 16.9 Routine 指令模板

```text
Routine：<名称>
归属 Bot：<Bot 名>
日程：每周一 09:00（Asia/Shanghai）
调用：/ <skill 名>
输入：/workspace/<项目>/input.yaml（缺失或超过 7 天未更新 → 报告失败并停止）
输出：完整版写入 /workspace/<项目>/YYYY-MM-DD.md；本对话发 ≤10 行摘要
通知阈值：仅当出现 <条件> 时 @我；否则只发一行“本期无重大变化”
审批：任何外发/写操作先问我；未经批准不发 Slack、不发邮件、不开 Issue
失败：单个来源不可达 → 列在顶部“未能检查”，继续其余步骤；同一步最多重试 2 次
```

---

### 参考来源

- Skills and routines：https://docs.x.ai/grok-bot/skills-routines-and-automations
- Use cases：https://docs.x.ai/grok-bot/use-cases
- Grok Bot for Mobile：https://docs.x.ai/grok-bot/mobile
- Troubleshooting：https://docs.x.ai/grok-bot/troubleshooting
- Cursor Help · Plans and billing：https://cursor.com/help/grok-bot/plans （2026-11-16 复核：该路径已重定向，原正文无法打开，现行入口见第 22 章 22.2）
- Flavio Copes：https://flaviocopes.com/grok-bot/
- DataCamp：https://www.datacamp.com/tutorial/grok-bot-tutorial
- 橙皮书 × Awesome 手册：https://grokbot.aihuangshu.com/
- awesome-grok-bot：https://github.com/RongleCat/awesome-grok-bot
