# 附录：GitHub 教程学习路径

检索基准：2026-11-09（Asia/Shanghai）。本路径只安排**已读取过的公开仓库文档**，不保证排名或引用。配合 [第 8 章工具箱](08-github-toolbox.md) 与 [来源库](sources.md)。

## 阶段 A · 建立边界（约半天）

1. 本书 [第 1 章](01-boundaries.md)、[第 2 章](02-crawlers-permissions.md)：分清搜索 / 训练 / 用户触发。
2. `ivantsai1982/geo-lab`：
   - 简体：[`book/zh-hans/00_先读这一页.md`](https://github.com/ivantsai1982/geo-lab/blob/main/book/zh-hans/00_%E5%85%88%E8%AF%BB%E8%BF%99%E4%B8%80%E9%A1%B5.md)
   - [`book/zh-hans/第00章_先学会不被骗.md`](https://github.com/ivantsai1982/geo-lab/blob/main/book/zh-hans/%E7%AC%AC00%E7%AB%A0_%E5%85%88%E5%AD%A6%E4%BC%9A%E4%B8%8D%E8%A2%AB%E9%AA%97.md)
   - [`book/zh-hans/第01章_AI回答前的七道关.md`](https://github.com/ivantsai1982/geo-lab/blob/main/book/zh-hans/%E7%AC%AC01%E7%AB%A0_AI%E5%9B%9E%E7%AD%94%E5%89%8D%E7%9A%84%E4%B8%83%E9%81%93%E5%85%B3.md)
   - 英语平行：[`book/en/00_Start_Here.md`](https://github.com/ivantsai1982/geo-lab/blob/main/book/en/00_Start_Here.md)
3. 原始论文入口：[`GEO-optim/GEO` README](https://github.com/GEO-optim/GEO/blob/main/README.md) + arXiv HTML（[S15]）；注意 Appendix C.1 的 Perplexity 设定是文件注入，不是自然线上 A/B。

## 阶段 B · 规格与目录（约 2–4 小时）

1. llms.txt 提案：[`AnswerDotAI/llms-txt` README / `nbs/index.qmd`](https://github.com/AnswerDotAI/llms-txt) —— **代理导航 ≠ 排名因素**。
2. 开源工具地图：[`cloudapp-dev/awesome-open-geo/readme.md`](https://github.com/cloudapp-dev/awesome-open-geo/blob/main/readme.md) 的 Contents 各节。
3. 更广资源（含商业）：[`amplifying-ai/awesome-generative-engine-optimization/readme.md`](https://github.com/amplifying-ai/awesome-generative-engine-optimization/blob/main/readme.md) —— 当作索引，不把营销数字当事实。
4. Bot 清单对照：[`ai-robots-txt/ai.robots.txt` README + `table-of-bot-metrics.md`](https://github.com/ai-robots-txt/ai.robots.txt) —— 先对照官方文档再决定允许/拒绝。

## 阶段 C · 访问层实践（约 1 天）

目标：弄清“Bot 能不能拿到可读正文”，不做引用承诺。

1. robots 策略缺口：[`seoprocheck/ai-crawler-audit` README](https://github.com/seoprocheck/ai-crawler-audit/blob/main/README.md) 的三类用途表。
2. robots + 实抓 + CI：[`crawlerpeek/crawlerpeek` README](https://github.com/crawlerpeek/crawlerpeek/blob/main/README.md) 中 “What you should know” 与 CLI 示例。
3. 诚实探针 + 日志：[`abouchard11/geo-crawl-audit`](https://github.com/abouchard11/geo-crawl-audit)
   - [`references/interpreting.md`](https://github.com/abouchard11/geo-crawl-audit/blob/master/references/interpreting.md)
   - [`references/log-pipeline.md`](https://github.com/abouchard11/geo-crawl-audit/blob/master/references/log-pipeline.md)
4. 综合 CLI（robots/logs/referrers）：[`TryGeoSuite/ai-crawler-bots` README](https://github.com/TryGeoSuite/ai-crawler-bots/blob/main/README.md) 的 bot taxonomy 与 `examples/robots.txt`。
5. 可选一站体检：[`genzagents/citable` README](https://github.com/genzagents/citable/blob/main/README.md) + [`docs/watch.yml`](https://github.com/genzagents/citable/blob/main/docs/watch.yml)。

**实践顺序建议**：先在授权测试环境跑 robots 审计 → 再对 1 个公开 URL 做模拟 UA 抓取 → 最后（有日志授权时）跑日志解析。把模拟结果标为“待日志确认”。

## 阶段 D · llms.txt 与结构化数据（约半天）

1. 读完阶段 B 的提案后，用 [`dotenvx/llmstxt`](https://github.com/dotenvx/llmstxt) 从 sitemap 生成草稿，人工删减到可放入上下文的核心链接。
2. 结构化数据工程：[`google/schema-dts` README](https://github.com/google/schema-dts/blob/main/README.md) 的 Organization / Article 示例；再回到本书 [第 5 章](05-schema-entities.md)。
3. 渲染对比：用 Playwright 对核心页保存无登录 DOM（[S20]），对照 crawlerpeek/geo-crawl-audit 的“无 JS 正文”结论。

## 阶段 E · 监测与实验（约 1–2 周并行）

1. 方法：本书 [第 7 章](07-measurement.md) + [`templates/baseline-monitoring.md`](templates/baseline-monitoring.md) + [`templates/experiment-card.md`](templates/experiment-card.md)。
2. 评估编排：[`promptfoo/promptfoo`](https://github.com/promptfoo/promptfoo) —— 固定题库，API 与 UI 分开记。
3. 自托管可见性（可选）：[`elmohq/elmo` README](https://github.com/elmohq/elmo/blob/main/README.md) 的 Quick Start / Providers；或 [`yaojingang/GEOInflow`](https://github.com/yaojingang/GEOInflow) 的 [`docs/getting-started.en.md`](https://github.com/yaojingang/GEOInflow/blob/main/docs/getting-started.en.md) 与 [`docs/ai-crawler-analytics.md`](https://github.com/yaojingang/GEOInflow/blob/main/docs/ai-crawler-analytics.md)。
4. 日志运营（nginx）：[`SpeyTech/crawler-log-analyser` README](https://github.com/SpeyTech/crawler-log-analyser/blob/main/README.md)。
5. 研究向加深：[`cxcscmu/AutoGEO` README](https://github.com/cxcscmu/AutoGEO/blob/main/README.md) —— 仅在隔离环境、脱敏样本上理解规则挖掘，不把自动改写直接推生产。

## 阶段 F · 排错回环

遇到异常时按本书 [第 10 章](10-troubleshooting.md)：先访问层证据（robots、WAF、日志 IP 核验），再索引层，再答案层。工具分数下降不等于业务失败；无工具分数也不等于不可见。

## 刻意不安排的内容

- 不运行未审计的第三方 CLI 对生产站点批量改写。
- 不把 awesome 列表里的商业案例数字写入验收 KPI。
- 不把 `ai.robots.txt` 的全量 Disallow 模板当作 GEO 最佳实践。
- 不把 API 答案中的引用率直接等同消费者产品中的引用率。

[返回目录](README.md) · [工具箱](08-github-toolbox.md) · [来源](sources.md)
