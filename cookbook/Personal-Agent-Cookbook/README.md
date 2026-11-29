# Personal Agent Little Cookbook · 第二版

![封面](images/00-cover.png)

一本写给工程师的中文小书。我把内容分成两篇：**上篇**讲 personal / always-on agent 的通用设计，说明一个“永远在线的 AI 同事”是怎么被设计出来的；**下篇**把 Grok Bot 当作真实世界的案例，逐章对应回上篇的原则，给出可照做的用法与 20 道实战菜谱。

写作原则：只写有出处的事实；无法确认的标【待核实】；转述而不长段照抄。上篇依据公开的技术讨论、转写稿、教学材料与中文导读，我把它们整理成自己的理解，而不是写成某一场分享的听课笔记；下篇以官方文档和社区实践为准。各章末尾用中性标题加上原始 URL 列出参考来源，正文不再以某门课或某一场公开分享作为叙事中心。

2026-11-20（Asia/Shanghai）更新：全书改为第一人称叙述的独立技术书，去掉听课笔记式的叙述框架；书名仍为 Personal Agent Little Cookbook，原创图的编辑风格保持不变。

2026-11-20（Asia/Shanghai）先前更新：书名统一为 Personal Agent Little Cookbook；全书原创图（封面、Graphviz、Matplotlib）按同一套编辑风格重绘，引用截图未改。

2026-11-16（Asia/Shanghai）更新：第 22 章增补「GitHub 上的 cookbook、教程与模板仓库」一节，并校正官方入口（更新日志 https://x.ai/changelog/bot 、模板市场 https://x.ai/bot/marketplace ）与部分过时链接说明。第二版其余正文仍以 2026-10-20 抓取为准。

另有合并版 [book.md](book.md) 与 PDF 版 [book.pdf](book.pdf)。

## 目录

- [第 0 章 前言：第二版怎么读](chapters/00-preface.md)

### 上篇　Personal / Always-on Agent 原理

- [第 1 章 从聊天框到同事：什么是 personal / always-on agent](chapters/01-from-chatbox-to-colleague.md)
- [第 2 章 Agent loop 与 harness：一切从“模型 + 工具 + 循环”开始](chapters/02-agent-loop-and-harness.md)
- [第 3 章 永远在线：唤醒、睡眠与不丢状态](chapters/03-always-on-architecture.md)
- [第 4 章 工具与电脑：能力阶梯](chapters/04-tools-and-computer.md)
- [第 5 章 上下文与记忆：让主 Agent 保持稀疏](chapters/05-context-and-memory.md)
- [第 6 章 Skill、Routine 与触发器：把一次性的活变成流程](chapters/06-skills-routines-triggers.md)
- [第 7 章 审批与安全：让人敢把长任务交出去](chapters/07-approvals-and-safety.md)
- [第 8 章 多 Agent、飞轮与未来：模型和产品一起进化](chapters/08-multi-agent-flywheel-future.md)
- [第 9 章 动手：设计你自己的 personal agent](chapters/09-build-your-own.md)

### 下篇　Grok Bot 实战用例

- [第 10 章 Grok Bot 是什么](chapters/10-what-is-grok-bot.md)
- [第 11 章 上手：从安装到第一个可用结果](chapters/11-getting-started.md)
- [第 12 章 对话与协作](chapters/12-chat-and-collaboration.md)
- [第 13 章 电脑与应用：共享云电脑、浏览器、连接器与本机](chapters/13-computer-and-apps.md)
- [第 14 章 Bot 与多 Agent：职责设计与团队编排](chapters/14-bots-and-multi-agent.md)
- [第 15 章 Skill：把“怎么做”沉淀下来](chapters/15-skills.md)
- [第 16 章 Routine 与自动化：让 Bot 按时上班](chapters/16-routines-and-automations.md)
- [第 17 章 文件与结果：输入怎么给，交付物怎么验](chapters/17-files-and-results.md)
- [第 18 章 审批、安全与隐私](chapters/18-approvals-security-privacy.md)
- [第 19 章 在 X 上 @bot 与移动端](chapters/19-tag-on-x-and-mobile.md)
- [第 20 章 实战菜谱：20 道可照做的场景](chapters/20-cookbook-recipes.md)
- [第 21 章 排错与常见问题](chapters/21-troubleshooting-faq.md)
- [第 22 章 社区资源与延伸阅读](chapters/22-community-resources.md)

### 附录

- [附录 术语表、提示词模板、检查清单与图片来源](chapters/99-appendix.md)

## 图片说明

全书原创图（Graphviz / Matplotlib 绘制）与引用截图（xAI 官方页面、App Store、Flavio Copes、DataCamp、RongleCat/awesome-grok-bot（CC0）、经 xianyu110/grokbot 仓库转引的官方文档截图）分开存放；每张引用截图的图注都写明来源，完整清单见附录 E。不含任何屏幕录像。

## 目录结构

```text
personal-agent-cookbook/
├── README.md            本文件
├── book.md / book.html / book.pdf   合并版
├── chapters/            00 前言；01–09 上篇；10–22 下篇；99 附录
├── images/              原创图（c01–c22 前缀对应章节，00-cover 为封面）
│   ├── src/             Graphviz 源文件
│   └── sourced/         引用截图（s- 前缀，来源见附录 E）
└── tools/               生成图片与合并成书的脚本
```

重新生成：

```bash
python3 tools/part1_diagrams.py && python3 tools/part1_charts.py
python3 tools/diagrams.py && python3 tools/charts.py && python3 tools/chart13.py
python3 tools/build_book.py
google-chrome --headless --no-sandbox --disable-gpu --no-pdf-header-footer --print-to-pdf=book.pdf book.html
```
