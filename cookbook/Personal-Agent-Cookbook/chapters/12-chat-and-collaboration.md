# 第 12 章 对话与协作

<!--p2enrich-->
> **对应原理（上篇）**：第 3 章 3.8（新消息的处理规则）、第 4 章 4.1（只有一个和你说话的工具，富展示放客户端）、第 8 章 8.7（群聊是涌现用法）

官方的设计目标是：和 Bot 交流就像给同事发消息。请求可以很自然，但**结果和决策边界要明确**。【官方·Chat and collaboration】

## 12.1 在一对一对话里能做什么

从侧栏打开一个 Bot 输入消息。官方列出的能力包括：【官方·Chat and collaboration】

- 粘贴文本、链接与图片；附加本地文件；
- 听写到输入框；发起语音聊天；播放 Bot 发来的语音备忘（voice memo）；
- 用 `/` 引用已保存的 Skill；用 `@` 提及 Bot、群组、Routine 或连接器；
- 回复某条具体消息；对消息做表情回应；
- **在工作进行中继续发指令**。

对话记录里会显示工具活动、电脑操作、创建的文件、问题、审批请求和语音备忘。

### 听写、语音备忘与语音聊天

| 能力 | 桌面端 | iPhone / Android |
|---|---|---|
| 听写到输入框 | **Start voice input** 或 `Cmd/Ctrl+D`（光标在输入框时） | **Start dictation** |
| 实时语音聊天 | 输入框为空时选 **Start voice chat**（无快捷键） | **Start voice chat** |
| 播放 Bot 的语音备忘 | **Play voice memo** / **Pause voice memo**，展开可读转写 | 同 |

语音聊天进行中，App 会显示 **Voice chat**；桌面侧栏可能显示 **Voice chat in progress**；通话结束后对话里可能出现一张 **Voice chat** 卡片。【官方·Chat and collaboration / FAQ】

### 发送前审阅草稿

当 Bot 帮你准备邮件或 Slack 消息时，对话里会出现一张**可编辑的草稿**。检查收件人和正文，再选 **Send**（桌面端的 Slack 草稿是 **Send message**），或选 **Discard** 丢弃。【官方·Chat and collaboration】

这是本书反复推荐的"先草稿、后发送"模式的官方落点：让 Bot 准备，你按发送键。

### 中途改方向与紧急刹车

- 优先级变了就直接发新消息。**你的直接消息优先于后台工作**，可以改变当前这一轮的方向。
- 需要立刻停止时，发一条直接的 **"Stop now"**。注意：**这不会撤销 Bot 已经完成的动作**。【官方·Chat and collaboration】

## 12.2 群聊：当交接本身需要被看见

当几个 Bot 需要一个共同结果、且交接需要可见时，用群聊。【官方·Chat and collaboration】

创建步骤：

1. 侧栏选 **New**；
2. 在 **New chat** 里选 **2 到 6 个 Bot**；
3. 打开群组，必要时修改自动生成的名字；
4. 描述共同目标，以及**下一步由谁负责**。

iPhone / Android 上用 **+ → New Group Chat**。成员之后可以编辑。

![群聊分工](../images/c12-group-chat.png)

### 如何把消息"指"给某个 Bot

- 正常写，让参与的 Bot 自己决定谁回应；
- 输入 `@` 选择某个 Bot，表示由它负责；
- 对某个 Bot 的消息点 **Reply**，回答就定向给它；
- 确实需要多个 Bot 时才同时 @ 多个；
- `@everyone` 少用，留给群体性更新。

官方给的开场示例（意译）：

> @Researcher 收集素材，每条结论都附链接。@Writer 把发现写成发布稿。@Reviewer 对照来源检查草稿，只列阻塞性问题。不要发布任何东西。

### 群聊里的几条限制（容易忽略）

【官方·Chat and collaboration】

- 你在群里的消息可以带附件；Bot 在群里的回复也可以包含文件、问题和表单，你对问题或表单的回答会回到提问的那个 Bot。
- **审批请求、密钥与登录请求、邮件或 Slack 草稿不会出现在群聊里**。
- **Bot 发到群里的交接消息目前只支持文本**。如果某个队友必须看一张图片，应让 Bot **直接私信**那个 Bot。

### 社区经验：群聊会"吵"

- Flavio 转述 Matt Palmer 的解释：未指定对象的群消息，背后由群主依次唤醒每个成员；即使最后只有一个 Bot 给出有用回答，每个 Bot 都可能花时间（和用量）去考虑这条消息。**顺序型工作流，直接发给一个负责人 Bot**，告诉它去找哪个专家、带回什么。【社区·Flavio】
- 早期用户反馈，无约束的多 Bot 对话可能变吵：互相重复、无谓循环、花用量讨论而不是干活。Eric Zakariasson 建议给长期群组配一个小的"工作量检查员" Bot：定期检查其他 Bot，对停滞的 Bot 提醒一次，工作推进时保持安静，只有在必须人工介入时才联系你。【社区·Flavio】

## 12.3 Bot 之间的异步交接

一个 Bot 可以给另一个 Bot 发**异步消息**；接收方会被唤醒、处理请求，并可以稍后回复。交接在对话里可见。【官方·Chat and collaboration】

适用场景：

- 一个 Bot 负责源系统，另一个负责交付物；
- 需要专家评审草稿；
- 阻塞问题属于另一个角色；
- 长时间运行的工作需要在你不逐步协调的情况下继续。

官方建议：**每个阶段只有一个负责人**。太多并行交接会造成重复劳动和嘈杂的更新。

Flavio 补充：共享电脑不等于共享对话记忆。一个 Bot 可能有权访问某个文件，却不知道它存在或为什么重要。所以每次交接都应写明：【社区·Flavio】

- 精确的输出路径；
- 已完成什么；
- 使用的证据；
- 还剩什么未解决；
- 下一步由哪个 Bot 负责。

一个可直接复用的交接模板：

```text
【交接】
产物路径：/workspace/<项目>/<文件名>
已完成：……
证据：……（链接 / 截图路径）
未解决：……
下一步负责人：@<Bot 名>，期望在 <时间> 前返回 <交付物>
禁止：不要发布 / 不要外发 / 不要修改原始数据
```

## 12.4 线程与表情回应

- 反馈只针对某一个结果或某一个审批请求时，**在线程里回复**，主对话保持清爽，同时保留决策上下文。
- 表情回应适合轻量确认。**需要改变指令时要写文字**；官方明确提示：安全攸关的决定不应只靠一个表情。【官方·Chat and collaboration】

## 12.5 找回以前的工作

用搜索或命令面板可以：切换 Bot 与群组、找以前的消息、找文件/链接/Routine、打开设置与常用动作、跳回对话中的匹配位置。官方提示搜索能力在推出过程中可能有差异；跨对话搜索不可用时，打开对应 Bot 用它的对话历史。【官方·Chat and collaboration】

## 12.6 桌面快捷键速查

以下来自官方 Chat and collaboration 页（macOS 用 `Cmd`，Windows/Linux 用 `Ctrl`，另有说明的除外）：

| 动作 | 快捷键 |
|---|---|
| 跳转 / 搜索面板 | `Cmd/Ctrl+K` |
| 搜索 Bot | `Cmd/Ctrl+Shift+F` |
| 新 Bot / 新对话 | `Cmd/Ctrl+N` |
| 在当前对话内查找 | `Cmd/Ctrl+F` |
| 紧凑侧栏 | `Cmd/Ctrl+B` |
| 聚焦输入框 | `Cmd/Ctrl+I` |
| 把选中文字加入对话 | `Cmd/Ctrl+L` |
| 侧栏第 1–9 个 Bot | `Cmd/Ctrl+1` … `Cmd/Ctrl+9` |
| 上一个 / 下一个 Bot | `Alt+↑` / `Alt+↓` |
| 访问历史后退 / 前进 | `Cmd/Ctrl+[` / `Cmd/Ctrl+]` |
| 循环切换 Bot | `Control+Tab` / `Control+Shift+Tab`（macOS 也用 Control） |
| Connect apps | `Cmd/Ctrl+Shift+M` 或 `Cmd/Ctrl+Shift+W` |
| 切换 Bot 设置 | `Cmd/Ctrl+Shift+,` |
| 对话详情 | macOS：`Cmd+Shift+I` 或 `Cmd+Alt+B`；Windows/Linux：`Ctrl+Alt+B` |
| 发送 | 输入框内 `Enter`，任意位置 `Cmd/Ctrl+Enter` |
| 换行 | `Shift+Enter` |
| 听写 | `Cmd/Ctrl+D`（光标在输入框） |
| 打开设置 | `Cmd/Ctrl+,` |
| 缩放 | `Cmd/Ctrl+=` / `-` / `0` |
| 全屏 | `F11`；macOS 另有 `Control+Cmd+F` |

## 12.7 让对话更有效的六条习惯

官方建议（意译）：【官方·Chat and collaboration】

1. 先说你需要的结果，而不是逐个点击地模仿；
2. 链接到事实来源（source of truth）；
3. 说明 Bot 可以改什么、什么需要审批；
4. 要证据：链接、截图或简短的动作日志；
5. 明确纠正长期偏好；
6. 当对话已经变成另一份长期工作时，开线程或新建一个 Bot。

橙皮书补充了一个省用量的视角：在一个 Bot 里无限连聊，上下文像滚雪球，每一轮都要为全部历史买单；话题切换就开新对话或新 Bot。【社区·橙皮书】Flavio 也提到长对话会让周期性运行更贵，建议把周期性工作交给一个新的、专注的 Bot。【社区·Flavio】

---

### 参考来源

- Message and collaborate：https://docs.x.ai/grok-bot/chat-and-collaboration
- FAQ：https://docs.x.ai/grok-bot/faq
- Flavio Copes：https://flaviocopes.com/grok-bot/
- 橙皮书 × Awesome 手册：https://grokbot.aihuangshu.com/
