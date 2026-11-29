# GEO Cookbook：让内容可发现、可验证、可准确引用

中文实操版 · 检索日期：2026-11-09（Asia/Shanghai）；GitHub 工具箱扩充核验同日

GEO = Generative Engine Optimization（生成式引擎优化）。这本书面向内容负责人、站长和开发者，重点不是“操纵模型”，而是做好公开内容、检索可达性与评估闭环。不保证抓取、索引、排名、引用或收入。

## 先读这五条
1. SEO 基础仍是底座；可访问不等于被索引，被索引不等于被引用。
2. 搜索 Bot、训练 Bot、用户触发 fetcher 必须分开决策。
3. llms.txt 是可选代理导航，不是 Google Search 排名因素或收录必需。
4. GEO 论文的“最高约 40%”是特定实验下的可见性指标，不是网站增长保证。
5. 先保留基线，再改少量页面；把提及、引用准确性、流量和业务转化分开。

## 阅读导航
1. [概念与证据边界](01-boundaries.md)
2. [抓取、索引与权限](02-crawlers-permissions.md)
3. [用户问题库与页面地图](03-question-map.md)
4. [内容证据结构与改写](04-evidence-content.md)
5. [结构化数据、实体与品牌可信度](05-schema-entities.md)
6. [技术实施：HTML、发现与内容协商](06-technical-recipes.md)
7. [基线监测与可复现实验](07-measurement.md)
8. [GitHub 工具箱与选型](08-github-toolbox.md)
9. [30 天执行路线](09-30day-plan.md)
10. [排错、反模式与维护](10-troubleshooting.md)
11. [附录：GitHub 教程学习路径](11-github-learning-path.md)

## 资料与复制模板
- [来源证据库：37 组核心来源（含扩充 GitHub）](sources.md)
- [问句库](templates/question-library.md)
- [基线监测 CSV 复制模板与字段口径](templates/baseline-monitoring.md)
- [内容验收清单](templates/content-review.md)
- [robots 示例与实际效果](templates/robots-examples.md)
- [优化前后示例（虚构）](templates/before-after.md)
- [实验卡与变更日志](templates/experiment-card.md)
- [证据审计及缺口](research/verification-notes.md)

## 如何使用
**一小时起步**：读第 1、2、7 章 → 选 5 个公开核心页面 → 填 10 个优先问题 → 留下一轮未改站前的基线。
**内容工作流**：第 3–5 章 → 内容验收单 → 第 7 章评估。
**工程工作流**：第 2、6、8、10 章 → 在获得站点变更授权后再实施。
**GitHub 实操路径**：第 8 章选型 + [第 11 章学习路径](11-github-learning-path.md)（从教材/规格到审计、llms.txt、监测）。
**团队路线**：第 9 章安排 30 天探索周期，先解决 P0/P1，不先做漂亮仪表盘。

A=平台官方事实/政策；B=原始研究；C=工程经验、社区提案或项目文档；H=本书实践建议。证据等级不是“保证有效程度”。所有示例中的品牌、数据和结果若标记虚构，都不能用作宣传证据。

本次仅做公开资料研究与本地写作，没有修改站点、部署服务、提交 URL、运行付费评测或发送外部消息。来源为摘要与分析，不整篇转载；工具和第三方资料的权利仍归原权利人。
