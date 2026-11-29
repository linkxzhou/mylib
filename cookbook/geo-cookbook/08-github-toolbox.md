# GitHub 工具箱与选型

检索基准：2026-11-09（Asia/Shanghai）。平台规则以来源库对应原文为准。

本章按用途分类公开仓库，方便对照缺口选型。每个条目都读取了 README、LICENSE（或明确无 LICENSE 文件）与默认分支最近提交；**没有安装、运行或安全审计完整代码**。许可证不自动覆盖数据集、API 服务和所有依赖。不用 star 数判断质量；最近提交可能只是文档/CI 改动。

证据等级：C=工程经验/提案/项目文档；B=原始研究。工具自述的“提升可见性/分数”一律标注为作者自述，不能当作平台保证。llms.txt 不是 Google Search 排名因素；训练爬虫与搜索爬虫必须分开决策。

交叉引用：[第 2 章](02-crawlers-permissions.md) · [第 6 章](06-technical-recipes.md) · [第 7 章](07-measurement.md) · [第 11 章学习路径](11-github-learning-path.md) · [来源库](sources.md) S19–S37

## 0. 既有核验（保留）

| 项目 | 用途 | 许可证 | 最近默认分支提交（上海时间） | 不能证明 |
|---|---|---|---|---|
| GEO-optim/GEO | 读论文方法、指标与 GEO-BENCH | Apache-2.0 | 2025-10-30 10:55:23 | 当代线上排名或流量效果 |
| microsoft/playwright | 比较原始与渲染内容、浏览器回归 | Apache-2.0 | 2026-11-07 09:02:36 | 搜索爬虫执行逻辑和收录 |
| promptfoo/promptfoo | 固定题库、比较模型/提示与评估 | MIT | 2026-11-08 03:12:54 | 消费者搜索 UI 的引用表现 |

详情见 [S19][S20][S21]。Playwright 是站点测试器，不是爬虫模拟器；Promptfoo 是评估编排器，API≠消费者 UI。

## 1. 教程 / 学习资源

### cloudapp-dev/awesome-open-geo · C
- **用途**：只收录免费、OSI 许可、可自托管的 GEO 工具目录。
- **适用**：先摸清开源版图，避免只看付费 SaaS。
- **要点**：按 Standards / Audit / Visibility / llms.txt / Crawler Access 等分节；明确排除无许可与仅托管产品。
- **局限**：列表本身不证明工具有效。
- **核验**：CC0-1.0（`license`）；最近提交 `975f995685a25b9a08c1f23e0f5e10bbe78c4993`（2026-08-20 16:49:08）。[S22]

### amplifying-ai/awesome-generative-engine-optimization · C
- **用途**：更广的 GEO/AEO 资源目录：指南、案例、论文、商业工具与监测。
- **适用**：对照商业产品与行业文章；与 awesome-open-geo 互补。
- **要点**：README 含 Guides、Research、Monitoring 等。
- **局限**：**仓库根目录无 LICENSE 文件**，仅 README 徽章写 CC0；含大量闭源/营销页，证据参差。商业增长数字均为转述，需独立核验。
- **核验**：最近提交 `7c37369ceb6f4642d1ef0a9f778e4974dbc23276`（2026-04-15 05:42:00）。[S23]

### ivantsai1982/geo-lab · C（教材）
- **用途**：证据分级的 GEO 活教材（中英繁），强调七道关与研究/实践者说法分离。
- **适用**：中文团队系统阅读；对照本书边界与反模式。
- **要点**：从 `book/zh-hans/00_先读这一页.md`、`第00章_先学会不被骗.md`、`第01章_AI回答前的七道关.md` 起读；正文 CC BY-NC-ND 4.0，代码 MIT。
- **局限**：教材主张仍需对照平台官方文档；作者自述的论文/社群规模不是独立审计。
- **核验**：双许可；最近提交 `cebc655b00be914c7ecaaaec7f6839044804b292`（2026-11-03 13:13:03）。[S24]

### AnswerDotAI/llms-txt · C
- **用途**：`/llms.txt` v2 提案说明与参考解析工具。
- **适用**：理解格式、与 robots/sitemap 差异。
- **要点**：提案强调按需导航，不是抓取许可；亦见 [S18]。
- **局限**：**不是 Google Search 排名因素或收录必需**；adoption 自述未独立普查。
- **核验**：Apache-2.0；最近提交 `3700a0a624a4a004c6a246789b37f389940b1b58`（2026-09-25 02:20:20）。[S25]

### cxcscmu/AutoGEO · B/C
- **用途**：ICLR 2026 框架：挖取引擎偏好规则并改写内容，含评测脚本。
- **适用**：研究复现与理解“可见性 vs 效用”；不适合直接对生产站自动改写。
- **要点**：换引擎/数据集需重挖规则；需 API 与算力。
- **局限**：实验设定≠线上自然引用；本书未安装运行。
- **核验**：MIT；最近提交 `49456df236774ea24087c44f45e9e52005b8e6a4`（2026-06-14 10:17:31）。[S26]

## 2. 审计工具

### crawlerpeek/crawlerpeek · C
- **用途**：多 AI Bot 的 robots 判定 + 用该 UA 抓取；含 lint、sitemap 扫描、IP 校验、CI/MCP。
- **适用**：上线前检查答案侧 Bot 是否被 robots/WAF 挡掉。
- **要点**：模拟 UA≠真实 Bot IP；Google-Extended 等是策略 token；用户触发 fetcher 可能不遵守 robots。
- **局限**：HTTP 200 仍可能是挑战页；分数是启发式。
- **核验**：MIT；最近提交 `f84bd04ade370e9319521d6a404428269623ca66`（2026-10-30 05:13:23）。[S27]

### seoprocheck/ai-crawler-audit · C
- **用途**：零依赖 Python，按训练/搜索/用户抓取三类评估 robots 覆盖。
- **适用**：发现“只挡 GPTBot、漏掉搜索 Bot”等策略缺口。
- **要点**：强调 longest-match 等规则；`--json` 便于 CI。
- **局限**：只读 robots，不测 WAF/日志。
- **核验**：MIT；最近提交 `63c4dee16bedb814efbef07d429b19107b20685c`（2026-07-12 21:12:06）。[S28]

### abouchard11/geo-crawl-audit · C
- **用途**：多 UA 探测、TTFB、SSR/CSR 粗分类、robots，以及日志 Mode B（含 IP 核验）。
- **适用**：区分浏览器可读与无 JS 薄正文；模拟差异需日志确认。
- **要点**：作者写明：模拟差异只证明存在过滤层，不证明真实 Bot 被拦；llms.txt 故意低权重。读 `references/interpreting.md`、`references/log-pipeline.md`。
- **局限**：探针分数≠引用保证。
- **核验**：Apache-2.0；最近提交 `a0e6271882ded9ebf3809203ee97dd0c15c28d55`（2026-10-20 23:07:39）。[S29]

### genzagents/citable · C
- **用途**：首页多 Bot 抓取 + robots/llms.txt/JSON-LD/无 JS 正文检查；可选 prompt track 与 watch。
- **适用**：单站体检与 CI；`docs/watch.yml` 可作回归模板。
- **要点**：答案 Bot 与训练 Bot 分计；训练 Bot 不计入惩罚（作者规则）。
- **局限**：综合分数是启发式；track 用 API≠消费者 UI。
- **核验**：MIT；最近提交 `3d8d974f47a992f099cd571e59c0c9106ef959ff`（2026-11-06 01:19:02）。[S30]

### google/schema-dts · C
- **用途**：Schema.org JSON-LD 的 TypeScript 类型。
- **适用**：工程侧减少错误结构化数据。
- **要点**：类型正确≠富结果或 AI 引用提升。
- **局限**：不是在线校验器。
- **核验**：Apache-2.0；最近提交 `0dc1d1f518af5a727ada9d162c714ddf74710686`（2026-11-02 03:13:30）。[S36]

## 3. llms.txt 相关

### dotenvx/llmstxt · C
- **用途**：从 sitemap 生成候选 llms.txt。
- **适用**：先产出草稿，再人工精选链接。
- **要点**：用 `--exclude-path` 等裁剪；生成后人工审核。
- **局限**：README 含“训练/微调”措辞——**提案定位是按需导航，不是训练许可或 Google 排名因素**。
- **核验**：BSD-3-Clause；最近提交 `68b49156ea0086a866f06b730b77dd2ee3f1e3b6`（2026-03-06 03:06:04）。[S31]

### AnswerDotAI/llms-txt
规格源，见第 1 节。[S25]

## 4. 日志与爬虫分析

### TryGeoSuite/ai-crawler-bots · C
- **用途**：Bot 清单 + robots 审计 + 可达性探测 + 访问日志解析 + AI 引荐 CSV；GitHub Action 门禁。
- **适用**：分开训练与答案/搜索策略，并防止 CI 误挡 `OAI-SearchBot` 等。
- **要点**：UA 可伪造；`logs` 与 `referrers` 回答不同问题；识别 Cloudflare Logpush 字段。
- **局限**：商业宣传与流量占比等自述需独立验证；`--ai` 会外送结构化摘要。
- **核验**：MIT；最近提交 `f4db6217e82f9e2df889e2571696838eb61464bf`（2026-10-19 16:30:33）。[S32]

### SpeyTech/crawler-log-analyser · C
- **用途**：nginx 日志分析：搜索/AI 爬虫、部署窗口异常、robots/sitemap/llms.txt 访问、疑似伪造。
- **适用**：自托管站点用真实日志做运营观察。
- **要点**：强调部署瞬间失败；AGPL-3.0-or-later。
- **局限**：主要面向 nginx；作者声明 feature-freeze 至 2026-08-31；不替代索引状态查询。
- **核验**：AGPL-3.0-or-later；最近提交 `22868220cd7e578da2b290fee8ca278e0bf27b8a`（2026-05-17 08:22:16）。[S33]

### ai-robots-txt/ai.robots.txt · C
- **用途**：社区维护的 AI 相关爬虫 UA 列表，并生成“一键拦截”配置片段。
- **适用**：盘点 UA，对照官方文档做**分用途**决策。
- **要点**：默认产物偏全面封锁；GEO 常需允许搜索/用户抓取、单独决定训练。**勿原样粘贴后声称已优化 GEO。**
- **局限**：列表≠官方完整真相；封锁训练≠提升引用。
- **核验**：MIT；最近提交 `04e0048d7bf9c709c5abe64a577aba2e2f8ccd16`（2026-11-05 12:56:35）。[S34]

## 5. 引用监测

### elmohq/elmo · C
- **用途**：可自托管可见性平台：提示词、多引擎运行、提及/情感/引用、query fan-out。
- **适用**：有运维能力、希望指标可审计的团队。
- **要点**：可刮取消费者应用或调 API（作者自述）；与 Profound 等对比表亦为作者自述。
- **局限**：依赖第三方服务与费用；**提及率≠流量或转化**。
- **核验**：MIT（`LICENSE.md`）；最近提交 `a96f1af33691202b0748cbb2e5aca4b3aa41e714`（2026-11-08 06:08:13）。[S35]

### yaojingang/GEOInflow · C
- **用途**：自托管网站分析 + AI 爬虫分析：身份/目的、覆盖、失败证据、AI 引荐与转化。
- **适用**：需要中文文档、把爬取日志与业务流量放在同一上下文的团队。
- **要点**：README 明确：爬取日志≠索引、训练、答案引用、获客；UA 不足以确认身份。
- **局限**：部署较重；部分能力在 Beta（作者自述）。
- **核验**：MIT；最近提交 `13c32ecc6eb76b9e6d68a0a92d973ea859e8700b`（2026-11-03 22:29:49）。[S37]

## 6. 示例项目 / 研究代码

| 项目 | 角色 | 说明 |
|---|---|---|
| GEO-optim/GEO | 原始论文代码 | 读方法与 benchmark，不直接当线上增长药方。[S19] |
| cxcscmu/AutoGEO | 后续研究框架 | 规则挖掘与改写评测；换域需重跑。[S26] |
| microsoft/playwright | 渲染对比示例 | 对比原始 HTML 与浏览器渲染。[S20] |
| promptfoo/promptfoo | 评估编排示例 | 固定题库回归，不替代真实消费者 UI。[S21] |

## 选型验收（H）

每个工具只解决一个明确问题，并具备：可重复输入、可观察输出、成本边界、退出方案。不购买“黑箱 GEO 分数”替代 robots 原文、日志与人工审阅的引用。先修访问层（robots/WAF/无 JS 正文），再谈监测仪表盘。

[返回目录](README.md) · [学习路径](11-github-learning-path.md) · [来源与证据等级](sources.md)
