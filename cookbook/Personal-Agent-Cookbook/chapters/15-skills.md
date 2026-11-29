# 第 15 章 Skill：把"怎么做"沉淀下来

<!--p2enrich-->
> **对应原理（上篇）**：第 6 章 6.2–6.3（Skill 是写给 Agent 的操作手册；示范一次再沉淀）、第 2 章 2.5（知道的东西都在文件里）

官方把可重复工作的构建块分成两个：**Skill** 是一组"怎么做某件任务"的可复用说明；**Routine** 告诉某个 Bot 何时运行一个工作流——按计划，或在支持的情况下由事件触发。官方顺序很明确：**先做一次性任务，让它可靠，再把方法存成 Skill，然后才自动化。**【官方·Skills and routines】

本章讲 Skill，下一章讲 Routine。

## 15.1 Skill 与 Routine 的分工

| | Skill | Routine |
|---|---|---|
| 回答的问题 | **怎么做** | **何时做** |
| 主要内容 | 步骤、判断规则、预期输出、安全边界 | 归属 Bot、日程或事件、输入来源、缺数据策略 |
| 作用范围 | 私有 Skill 是一个库，你所有 Bot 共享（某个 Bot 可能还需要相应连接器或登录才能用） | 绑定到一个 Bot |
| 调用方式 | 输入框里 `/` 引用 | 到点或事件发生时自动运行，或 Test run |

【官方·Skills and routines / FAQ】

electrify.tw 用一句话概括了三者的串联："示范怎么做 → 保存成 Skill → 建立 Routine 自动执行。"【社区·electrify.tw】

## 15.2 一份好 Skill 写清楚的六件事

官方列出：【官方·Skills and routines】

![Skill 解剖](../images/c15-skill-anatomy.png)

1. 何时使用；
2. 需要的输入与访问权限；
3. 工作顺序；
4. 如何校验结果；
5. 返回什么；
6. 什么需要审批。

Flavio 的版本更细，增加了"来源优先级、失败行为、正确结果示例"：目的与预期结果、必需输入、来源优先级、确切流程、校验检查、预期输出、失败行为、审批边界、正确结果示例。【社区·Flavio】

他同时提醒两个极端：**含糊的 Skill** 会让 Bot 东游西逛、反复重试、多耗用量；**过死的 Skill** 一遇到正常的输入变化就失败。应当定义结果、可信来源、重要决策、失败行为和停止条件，把无关紧要的实现细节留给 Bot。

## 15.3 保存 Skill

最简单的方式是在一次成功的任务之后直接让 Bot 保存。官方示例（意译）：

> 把我们刚才用的流程存成一个叫"Weekly account health"的 Skill。包括来源系统、风险定义、输出格式，以及"联系客户一律需要审批"这条规则。

几条要点：【官方·Skills and routines】

- 侧栏的 **Connect apps** 可以发现和安装受支持的连接器与**打包好的 Skill**；
- 在桌面输入框里输入 `/` 引用已保存的 Skill；`@` 用于 Bot、群组、Routine 和连接器；
- **私有 Skill 是一个由你所有 Bot 共享的库**。如果某个 Skill 没有出现在 `/` 菜单里，打开 **Connect apps → Your plugins → Manage plugins and skills**，检查它是否列在 **Private skills** 下。

> 来源冲突：DataCamp（2026-08-27）与 xianyu110 指南写的是"看不到就去 **Settings → Plugins → Yours** 为当前 Bot 启用"。当前官方文档的路径已变为 **Connect apps → Your plugins → Manage plugins and skills → Private skills**。旧客户端可能仍是旧入口。

### 先跑通，再保存

DataCamp 给了两条最佳实践：【社区·DataCamp】

- **手动版本没跑对之前不要保存流程**，否则 Skill 只会重复同样的问题；
- **保持 Skill 窄**：一个来源族、一种输出格式、一个审批边界。如果它得猜用哪个系统、返回什么，就会游走并多耗用量。

Flavio 说得更直白："不要把第一次碰巧成功的运行存成 Skill。你要保存的是一个**可用的方法**，而不是碰巧产出它的那段对话。"【社区·Flavio】

### 用另一个输入测试

DataCamp 的实验很有代表性：Scout 的学习计划 Skill 存好后，作者把学习目标从"AI Agent 编排"换成"LLM 评估"，预算从 4 小时降到 3 小时，用一句话调用 Skill。结果暴露了两个新问题：【社区·DataCamp】

1. 课程页同时有"2 hr 估计"和"1 hr – 3 hr"两种时长格式，Bot 把区间上限当成了固定总时长；
2. 推荐的课程有一个学习者尚未完成的先修课。

作者随后更新了 Skill：对照学习者档案检查每个先修条件，并在选课前报告所有冲突的时长字段。最终 Routine 测试返回"Total: 0"——**宁可不推荐，也不放松校验规则**。这就是"换输入再测"的价值。

![官方文档 Skills and routines 页](../images/sourced/s-docs-skills-routines.png)

*截图 15-1　官方文档 Skills and routines 页（来源：官方文档 Skills and routines 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI）*


## 15.4 Teach a task：通过示范来教

当 **Teach a task** 可用时，你可以演示一个浏览器工作流，而不必描述每一步。【官方·Skills and routines】

![Teach a task](../images/c15-teach-a-task.png)

1. 打开与某个 Bot 的一对一对话及其电脑视图；
2. 选 **Teach a task**；
3. 描述你即将演示的结果；
4. 把工作流做一遍；
5. 停止录制，审阅 Bot 生成的 Skill；
6. 在安全样例上测试后，再考虑排程。

限制与注意事项：

- 录制**可见的电脑交互，最长 10 分钟**；**不录麦克风音频**；
- 演示过程中避免暴露密钥；凭证用安全交接流程；
- 学到的 Skill 是**草稿**——需要补充单个示例里看不出来的判断规则、失败处理和审批边界；
- 该功能可能逐步开放；如果看不到这个控件，让 Bot 根据书面说明和已完成的任务创建 Skill；
- 移动端暂不支持示范教学（官方 Mobile 页："teach-by-demonstration workflows are not available on mobile"）。【官方·Mobile；electrify.tw 亦有记载】

Flavio 列出了一次录制通常**说明不了**的事情，值得在草稿里补齐：【社区·Flavio】

- 如何识别过期页面；
- 没有返回记录时怎么办；
- 哪个账号或工作区是对的；
- 什么时候某个值可疑；
- 哪个确认信号表示操作真正完成；
- 什么东西绝不能被自动点击。

> 来源冲突：x.ai/bot 产品页的宣传文案写"让 Bot 跟着你完成一次工作流，它会**把它存成 routine**，下次自己运行"；官方文档则明确 Teach a task 产出的是**草稿 Skill**，Routine 是另外创建的。橙皮书也把 Teach a task 的产物描述为"Routine"。本书以官方文档的术语为准：示范 → Skill 草稿 → （测试后）Routine。

### 橙皮书的"示范前四问"

橙皮书给出了一份教学前的检查清单，与官方建议互补：【社区·橙皮书】

1. 这个流程我自己手动跑熟过两次以上吗？
2. 每一步的判断能不能写成"如果……就……"？
3. 中间有没有只有我知道的"暗知识"（某个后台入口、某个约定俗成的口径）？有就先写下来；
4. 教完之后，前三次执行结果务必人工核对。

橙皮书还指出一个未定论的问题：Routine/Skill 记住的到底是"点击轨迹"还是"做事意图"，官方没明说；目标网站大改版时，旧流程可能失效，**重要流程要定期抽查**。【社区·橙皮书】这与官方"网站、连接器或源格式变化后要重测"的建议一致。

## 15.5 一个 Skill 模板（可直接改写）

```markdown
# Skill: <名称，如 weekly-repo-digest>

## 何时使用
- 当我要求"本周仓库周报"或由 Routine "Monday repo digest" 调用时。

## 输入与权限
- 输入文件：/workspace/repo-scout/repos.yaml（仓库列表、关注的标签）
- 需要：GitHub 连接器（只读）；无需登录其他网站。
- 若输入文件缺失或超过 14 天未更新：停止并报告，不要用旧数据。

## 步骤
1. 读取 repos.yaml。
2. 对每个仓库：列出过去 7 天的 Release、合并的 PR（按标签过滤）、新开的 security advisory。
3. 打开每个 Release 页核对版本号与日期（不得只依据搜索摘要）。
4. 标注 breaking change 与需要我们升级的依赖。

## 校验
- 每条都有原始链接；版本号与 Release 页一致；日期带时区（Asia/Shanghai）。
- 把"事实"与"推断"分开。

## 输出
- /workspace/repo-scout/YYYY-MM-DD.md（完整版）
- 对话里发一段 ≤10 行的摘要 + 文件卡片。

## 失败处理
- 某个仓库访问失败：记录在"未能检查"小节，继续其他仓库；不要重试超过 2 次。

## 需要审批
- 任何写操作（评论、开 Issue、开 PR、打标签）一律先问我。
```

## 15.6 本章检查清单

- [ ] 这个流程至少手动成功跑过一次，并且我纠正过的是**流程**而不只是结果。
- [ ] Skill 写清了六件事，尤其是"校验"和"需要审批"。
- [ ] 用一组**不同的正常输入**再测过一次。
- [ ] Skill 引用的会变的事实放在 `/workspace` 文件或源系统里，而不是写死在 Skill 正文。
- [ ] 若用 Teach a task，已补齐失败处理和"绝不能自动点击"的清单。

---

### 参考来源

- Skills and routines：https://docs.x.ai/grok-bot/skills-routines-and-automations
- FAQ：https://docs.x.ai/grok-bot/faq
- Grok Bot for Mobile：https://docs.x.ai/grok-bot/mobile
- 产品页：https://x.ai/bot
- DataCamp：https://www.datacamp.com/tutorial/grok-bot-tutorial
- Flavio Copes：https://flaviocopes.com/grok-bot/
- electrify.tw：https://electrify.tw/what-is-grok-bot/
- 橙皮书 × Awesome 手册：https://grokbot.aihuangshu.com/
- xianyu110/grokbot：https://github.com/xianyu110/grokbot

![反面教材（社区实录）：Bot 自行保存令牌并直接推送到 main 分支——这正是第 7 章和第 18 章建议用审批与最小权限防止的情形](../images/sourced/s-awesome-03-keys-and-meetup.png)

*截图 15-2　反面教材（社区实录）：Bot 自行保存令牌并直接推送到 main 分支——这正是第 7 章和第 18 章建议用审批与最小权限防止的情形（来源：RongleCat/awesome-grok-bot 仓库 assets/article/handover-case（https://github.com/RongleCat/awesome-grok-bot，CC0 1.0））*

