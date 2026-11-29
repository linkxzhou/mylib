# 来源与证据库

统一核验日期：2026-11-09（Asia/Shanghai）。共 37 组核心来源（原 21 组 + 本次新增 16 个 GitHub 来源），均实际读取页面正文或 GitHub 文件，不将搜索摘要当唯一证据。原 S01–S21 主体内容保留；GitHub 工具条目的提交时间以本次核验为准。日期仅代表本次读取，不保证实时缓存已经最新。

A=平台官方；B=原始研究；C=工程经验/提案/项目文档；H=本书建议。来源的权威性不能跨平台外推。

## S01 · A · Google：AI features and your website

- 链接：<https://developers.google.com/search/docs/appearance/ai-features>
- 核验：正文已读；页面标注更新日 2025-12-10。
- 可支持：Google AI Overviews/AI Mode 的索引与 snippet 资格、基本 SEO、query fan-out；不要求特殊文件或 schema。
- 限制：该旧页的 Web 汇总报告说明不能覆盖后续独立报告更新；与 S02/S03 对照。

## S02 · A · Google：Optimizing your website for generative AI features

- 链接：<https://developers.google.com/search/docs/fundamentals/ai-optimization-guide>
- 核验：正文已读；页面标注更新日 2026-07-10。
- 可支持：明确 SEO 延续、非同质内容、无需特殊 chunking/标记；Search 忽略 llms.txt 的特殊用途；提及 Generative AI performance report。
- 限制：只适用 Google Search，不证明其他厂商如何使用 llms.txt。

## S03 · A · Google Search Console：Search generative AI control

- 链接：<https://support.google.com/webmasters/answer/16908024?hl=en>
- 核验：正文已读；说明 2026-08-31 已全球推出。
- 可支持：Include/Exclude/Inherit、父子属性继承、作用于指定 Search AI 功能；不影响其他 Search 排名，不控制训练。
- 限制：实际账户 UI、报告可用维度未登录验证；生效传播不等于重新抓取 SLA。

## S04 · A · OpenAI：Overview of OpenAI Crawlers

- 链接：<https://developers.openai.com/api/docs/bots>
- 核验：正文已读。
- 可支持：OAI-SearchBot/GPTBot 控制独立；ChatGPT-User 为用户动作且不是搜索资格控制；有官方 IP JSON 入口。
- 限制：厂商用途声明，不证明真实请求一定合法；UA 要结合身份验证。

## S05 · A · Microsoft：Bing Webmaster Guidelines

- 链接：<https://www2.bing.com/webmasters/help/webmaster-guidelines-30fba23a>
- 核验：正文已读。
- 可支持：SEO 与 grounding 共用基础；NOARCHIVE/NOCACHE、实体、独立证据、结构化数据、提示注入和垃圾内容政策。
- 限制：Bing 的 meta/属性语义不能直接套到 Google/OpenAI。

## S06 · A · Microsoft：Introducing AI Performance in Bing Webmaster Tools Public Preview

- 链接：<https://blogs.bing.com/webmaster/2026/2/Introducing-AI-Performance-in-Bing-Webmaster-Tools-Public-Preview/>
- 核验：正文已读；发布日 2026-02-10。
- 可支持：Total Citations、Average Cited Pages、抽样 grounding queries、URL 级活动；覆盖 Copilot/Bing/部分伙伴。
- 限制：引用计数不等于排名、权威、点击或消费者所有入口的全量可见性。

## S07 · A · Anthropic：Web crawlers and blocking

- 链接：<https://privacy.claude.com/en/articles/8896518-does-anthropic-crawl-data-from-the-web-and-how-can-site-owners-block-the-crawler>
- 核验：正文已读；动态标记 Updated this week。
- 可支持：ClaudeBot/Claude-User/Claude-SearchBot 三用途，尊重 robots；提及 2026-10-30 起逐步承认新训练偏好信号。
- 限制：新信号仍在演进并分阶段推出，本书不据此生成通用 AIPREF 配置。抽取文本的 robots 行折叠，书中示例已补换行。

## S08 · A · Perplexity：Perplexity Crawlers

- 链接：<https://docs.perplexity.ai/docs/resources/perplexity-crawlers>
- 核验：正文已读。
- 可支持：PerplexityBot 用于搜索而非基础模型训练；Perplexity-User 通常忽略 robots；WAF 应匹配对应 UA 与当前 IP。
- 限制：官方范围定期变化；不能给读者静态 IP 白名单并假设永久有效。

## S09 · A · Google：Robots.txt introduction

- 链接：<https://developers.google.com/search/docs/crawling-indexing/robots/intro>
- 核验：正文已读。
- 可支持：robots 控制抓取，不是保密手段或保证删除索引；被阻止 URL 仍可能出现。
- 限制：不同爬虫解析不同；noindex 必须能被读取。

## S10 · A · Google：General structured data guidelines

- 链接：<https://developers.google.com/search/docs/appearance/structured-data/sd-policies>
- 核验：正文已读；更新日 2026-07-10。
- 可支持：可见内容一致性、真实评论、类型政策；验证通过也不保证富结果展示。
- 限制：不能由 rich result 资格推导 AI 引用提升。

## S11 · A · Google：FAQ 文档重定向后的文档更新日志

- 链接：<https://developers.google.com/search/docs/appearance/structured-data/faqpage>
- 核验：访问后返回 Latest documentation updates；已读 2026-05/06 条目。
- 可支持：日志记录 2026-05-07 停止 FAQ 富结果，2026-06-15 移除文档。
- 限制：原 FAQ 页不是仍有效的 FAQ 指南；schema 词汇存在与 Search 支持不同。

## S12 · A · Google：Common crawlers（概览旧入口另核对）

- 链接：<https://developers.google.com/search/docs/crawling-indexing/overview-google-crawlers#google-extended>
- 核验：访问返回新版 crawling infrastructure 总览；正文已读。
- 可支持：总览分类、UA 可伪造、缓存/文件大小等按具体 crawler 区分。
- 限制：旧锚点不是 Google-Extended 明细的可靠落点，实际用途看 S13；不引用统一 15MB 为所有 Googlebot 上限。

## S13 · A · Google：List of common crawlers

- 链接：<https://developers.google.com/crawling/docs/crawlers-fetchers/google-common-crawlers>
- 核验：正文已读；更新日 2026-10-30。
- 可支持：Googlebot 影响 Search；Google-Extended 无独立 HTTP UA，控制指定训练/grounding 用途，不影响 Search 收录或排名。
- 限制：未来 AIPREF 支持计划不能写成已经全面生效。

## S14 · A · IndexNow：Documentation

- 链接：<https://www.indexnow.org/documentation>
- 核验：正文已读。
- 可支持：新增/更新/删除通知、站点所有权验证；200 仅表示收到，参与引擎之间共享。
- 限制：不保证索引；不表示 Google 或全部 AI 引擎接收。

## S15 · B · GEO：Generative Engine Optimization，KDD 2024 原始论文

- 链接：<https://arxiv.org/html/2311.09735v3>
- 核验：正文与 Appendix C.1 已读。
- 可支持：10K benchmark，主实验前五来源/GPT-3.5-turbo；报告位置调整字数、主观印象等指标。
- 限制：Perplexity 用上传来源文件的 200 样本实验，不是自然线上抓取 A/B；相对提升不能换算流量/收入。

## S16 · C · Vercel：How we’re adapting SEO for LLMs and AI search

- 链接：<https://vercel.com/blog/how-were-adapting-seo-for-llms-and-ai-search>
- 核验：正文已读；发布日 2025-06-10。
- 可支持：内容深度、结构、静态可读性、案例与引荐监测的厂商实践。
- 限制：注册占比等为其自述，非独立因果验证；对引擎索引来源/模型偏好的泛化不当作现行平台规则；无 dashboard 说法已需对照 2026 官方更新。

## S17 · C · Cloudflare：Introducing Markdown for Agents

- 链接：<https://blog.cloudflare.com/markdown-for-agents/>
- 核验：正文已读；发布日 2026-02-12。
- 可支持：Accept: text/markdown 协商转换、Vary: Accept、token 估计及 Content-Signal 示例。
- 限制：工程产品博文；不是 GEO 排名实验。80% token 缩减是该文示例，不是所有页面保证；套餐与产品当前能力需重核。

## S18 · C · Jeremy Howard：The /llms.txt file, v2 proposal

- 链接：<https://llmstxt.org/>
- 核验：正文已读；页面注明 v2 更新日期 2026-08-10。
- 可支持：用于代理按需发现 LLM 友好资料的 Markdown 提案；与 robots/sitemap 用途不同。
- 限制：不是平台必须遵守的标准，也不是搜索排名证据；其 adoption 自述未独立普查。

## S19 · C · GitHub：GEO-optim/GEO

- 链接：<https://github.com/GEO-optim/GEO>
- 核验：GitHub 只读接口读取 README.md、LICENSE、最近默认分支提交。
- 可支持：Apache-2.0；研究代码/数据入口；最近提交 c9e985f2bc4b539a01e8e9d226ff2a3d8d29a888（2025-10-30 10:55:23 Asia/Shanghai）。
- 限制：未安装运行；数据集许可、依赖兼容性和远程 API 当前可复现性未测试。
- 核验对象：README.md、LICENSE（默认分支）；最近提交 SHA `c9e985f2bc4b539a01e8e9d226ff2a3d8d29a888`。可追溯路径为仓库 `/blob/c9e985f2bc4b539a01e8e9d226ff2a3d8d29a888/README.md`、`/blob/c9e985f2bc4b539a01e8e9d226ff2a3d8d29a888/LICENSE`、`/commit/c9e985f2bc4b539a01e8e9d226ff2a3d8d29a888`。本次读取的是文件接口与提交接口，未逐一请求这些派生网页。

## S20 · C · GitHub：microsoft/playwright

- 链接：<https://github.com/microsoft/playwright>
- 核验：GitHub 只读接口读取 README.md、LICENSE、最近默认分支提交。
- 可支持：Apache-2.0；跨浏览器自动化；最近提交 07c7069cdbb1f5c7331d3f4d2abd864dcfde745a（2026-11-07 09:02:36 Asia/Shanghai）。
- 限制：浏览器测试不是搜索爬虫或收录证明；本次未运行。
- 核验对象：README.md、LICENSE（默认分支）；最近提交 SHA `07c7069cdbb1f5c7331d3f4d2abd864dcfde745a`。可追溯路径为仓库 `/blob/07c7069cdbb1f5c7331d3f4d2abd864dcfde745a/README.md`、`/blob/07c7069cdbb1f5c7331d3f4d2abd864dcfde745a/LICENSE`、`/commit/07c7069cdbb1f5c7331d3f4d2abd864dcfde745a`。本次读取的是文件接口与提交接口，未逐一请求这些派生网页。

## S21 · C · GitHub：promptfoo/promptfoo

- 链接：<https://github.com/promptfoo/promptfoo>
- 核验：GitHub 只读接口读取 README.md、LICENSE、最近默认分支提交。
- 可支持：MIT；模型/提示评估编排；最近提交 2a6fdf9b2e1600ffa2a204e70e9fea7cb0c14cff（2026-11-08 03:12:54 Asia/Shanghai）。
- 限制：最近提交是依赖更新，不自动表示核心功能维护；调用云模型可能传出数据；API 不是消费者搜索 UI。
- 核验对象：README.md、LICENSE（默认分支）；最近提交 SHA `2a6fdf9b2e1600ffa2a204e70e9fea7cb0c14cff`。可追溯路径为仓库 `/blob/2a6fdf9b2e1600ffa2a204e70e9fea7cb0c14cff/README.md`、`/blob/2a6fdf9b2e1600ffa2a204e70e9fea7cb0c14cff/LICENSE`、`/commit/2a6fdf9b2e1600ffa2a204e70e9fea7cb0c14cff`。本次读取的是文件接口与提交接口，未逐一请求这些派生网页。



## S22 · C · GitHub：cloudapp-dev/awesome-open-geo

- 链接：<https://github.com/cloudapp-dev/awesome-open-geo>
- 核验：读取 `readme.md`、`license`；list_commits 最近一条。
- 可支持：OSI/自托管导向的 GEO 开源工具分类目录；CC0-1.0。
- 限制：目录不等于工具有效性证明。
- 最近提交：`975f995685a25b9a08c1f23e0f5e10bbe78c4993`（2026-08-20 16:49:08 Asia/Shanghai）。

## S23 · C · GitHub：amplifying-ai/awesome-generative-engine-optimization

- 链接：<https://github.com/amplifying-ai/awesome-generative-engine-optimization>
- 核验：读取 `readme.md`；根目录无 `LICENSE` 文件（仅徽章标注 CC0）。
- 可支持：更广 GEO/AEO 资源索引（指南、论文、商业工具）。
- 限制：含营销转述；无正式 LICENSE 文件；商业案例数字未独立核验。
- 最近提交：`7c37369ceb6f4642d1ef0a9f778e4974dbc23276`（2026-04-15 05:42:00 Asia/Shanghai）。

## S24 · C · GitHub：ivantsai1982/geo-lab

- 链接：<https://github.com/ivantsai1982/geo-lab>
- 核验：读取 README、LICENSE；确认 `book/zh-hans/` 章节路径存在。
- 可支持：证据分级教材入口；正文 CC BY-NC-ND 4.0，代码 MIT。
- 限制：教材主张需对照平台官方文档；作者自述规模非独立审计。
- 最近提交：`cebc655b00be914c7ecaaaec7f6839044804b292`（2026-11-03 13:13:03 Asia/Shanghai）。

## S25 · C · GitHub：AnswerDotAI/llms-txt

- 链接：<https://github.com/AnswerDotAI/llms-txt>
- 核验：读取 README、LICENSE（Apache-2.0）。
- 可支持：llms.txt v2 提案与参考工具；与 robots/sitemap 用途区分。
- 限制：不是 Google 排名因素；adoption 自述未普查。
- 最近提交：`3700a0a624a4a004c6a246789b37f389940b1b58`（2026-09-25 02:20:20 Asia/Shanghai）。

## S26 · B/C · GitHub：cxcscmu/AutoGEO

- 链接：<https://github.com/cxcscmu/AutoGEO>
- 核验：读取 README、LICENSE（MIT）。
- 可支持：ICLR 2026 AutoGEO 代码/数据入口说明；可见性与效用指标框架（作者定义）。
- 限制：未安装运行；实验≠线上自然引用；需 API/算力。
- 最近提交：`49456df236774ea24087c44f45e9e52005b8e6a4`（2026-06-14 10:17:31 Asia/Shanghai）。

## S27 · C · GitHub：crawlerpeek/crawlerpeek

- 链接：<https://github.com/crawlerpeek/crawlerpeek>
- 核验：读取 README、LICENSE（MIT）；仓库页可访问。
- 可支持：robots+模拟 UA 抓取、lint、IP 校验、CI/MCP 能力说明；诚实限制写明。
- 限制：未运行；模拟≠真实 Bot；分数启发式。
- 最近提交：`f84bd04ade370e9319521d6a404428269623ca66`（2026-10-30 05:13:23 Asia/Shanghai）。

## S28 · C · GitHub：seoprocheck/ai-crawler-audit

- 链接：<https://github.com/seoprocheck/ai-crawler-audit>
- 核验：读取 README、LICENSE（MIT）。
- 可支持：按训练/搜索/用户抓取三类审计 robots 的零依赖 CLI 说明。
- 限制：不测 WAF/日志；Bot 列表会漂移；未运行。
- 最近提交：`63c4dee16bedb814efbef07d429b19107b20685c`（2026-07-12 21:12:06 Asia/Shanghai）。

## S29 · C · GitHub：abouchard11/geo-crawl-audit

- 链接：<https://github.com/abouchard11/geo-crawl-audit>
- 核验：读取 README、LICENSE（Apache-2.0）；确认 `references/interpreting.md`、`references/log-pipeline.md`。
- 可支持：输入侧探测 + 日志 Mode B 方法与诚实条款。
- 限制：未运行；探针分数≠引用。
- 最近提交：`a0e6271882ded9ebf3809203ee97dd0c15c28d55`（2026-10-20 23:07:39 Asia/Shanghai）。

## S30 · C · GitHub：genzagents/citable

- 链接：<https://github.com/genzagents/citable>
- 核验：读取 README、LICENSE（MIT）。
- 可支持：多 Bot 体检、watch/track 能力说明；答案/训练 Bot 分计。
- 限制：分数启发式；track 用 API；含付费托管自述。
- 最近提交：`3d8d974f47a992f099cd571e59c0c9106ef959ff`（2026-11-06 01:19:02 Asia/Shanghai）。

## S31 · C · GitHub：dotenvx/llmstxt

- 链接：<https://github.com/dotenvx/llmstxt>
- 核验：读取 README、LICENSE（BSD-3-Clause）。
- 可支持：sitemap→llms.txt 草稿生成用法。
- 限制：生成物需人工审核；README“训练”措辞不等于平台训练许可或排名因素。
- 最近提交：`68b49156ea0086a866f06b730b77dd2ee3f1e3b6`（2026-03-06 03:06:04 Asia/Shanghai）。

## S32 · C · GitHub：TryGeoSuite/ai-crawler-bots

- 链接：<https://github.com/TryGeoSuite/ai-crawler-bots>
- 核验：读取 README、LICENSE（MIT）。
- 可支持：Bot 分类、robots/logs/referrers CLI 与 CI 门禁说明；UA 伪造警告。
- 限制：商业宣传与流量占比等自述未独立验证；未运行。
- 最近提交：`f4db6217e82f9e2df889e2571696838eb61464bf`（2026-10-19 16:30:33 Asia/Shanghai）。

## S33 · C · GitHub：SpeyTech/crawler-log-analyser

- 链接：<https://github.com/SpeyTech/crawler-log-analyser>
- 核验：读取 README、LICENSE（AGPL-3.0-or-later）。
- 可支持：nginx 日志侧搜索/AI 爬虫观察与部署窗口异常检测说明。
- 限制：主要面向 nginx；feature-freeze 为作者声明；未运行。
- 最近提交：`22868220cd7e578da2b290fee8ca278e0bf27b8a`（2026-05-17 08:22:16 Asia/Shanghai）。

## S34 · C · GitHub：ai-robots-txt/ai.robots.txt

- 链接：<https://github.com/ai-robots-txt/ai.robots.txt>
- 核验：读取 README、LICENSE（MIT）。
- 可支持：社区 AI 爬虫 UA 列表与拦截配置生成。
- 限制：默认偏封锁；不等于 GEO 最优策略；列表非官方完备。
- 最近提交：`04e0048d7bf9c709c5abe64a577aba2e2f8ccd16`（2026-11-05 12:56:35 Asia/Shanghai）。

## S35 · C · GitHub：elmohq/elmo

- 链接：<https://github.com/elmohq/elmo>
- 核验：读取 README、LICENSE.md（MIT）；仓库页可访问。
- 可支持：自托管 AI 可见性平台能力与架构自述。
- 限制：依赖第三方 scraper/API；对比表与效果为作者自述；未部署运行。
- 最近提交：`a96f1af33691202b0748cbb2e5aca4b3aa41e714`（2026-11-08 06:08:13 Asia/Shanghai）。

## S36 · C · GitHub：google/schema-dts

- 链接：<https://github.com/google/schema-dts>
- 核验：读取 README、LICENSE（Apache-2.0）。
- 可支持：Schema.org JSON-LD TypeScript 类型与示例。
- 限制：类型正确≠富结果或 AI 引用；非官方 Google 产品声明见 README。
- 最近提交：`0dc1d1f518af5a727ada9d162c714ddf74710686`（2026-11-02 03:13:30 Asia/Shanghai）。

## S37 · C · GitHub：yaojingang/GEOInflow

- 链接：<https://github.com/yaojingang/GEOInflow>
- 核验：读取 README、LICENSE（MIT）。
- 可支持：自托管网站+AI 爬虫分析定位；明确爬取≠索引/引用/获客。
- 限制：部署较重；部分 Beta；未部署运行。
- 最近提交：`13c32ecc6eb76b9e6d68a0a92d973ea859e8700b`（2026-11-03 22:29:49 Asia/Shanghai）。


## 冲突与时效性处理

1. S01 旧页描述 Search Console Web 汇总，S02/S03 新指南说明 Generative AI performance report。书中保留差异并优先最新专门文档，未声称亲自检查用户账户。
2. S11 原 FAQ URL 返回更新日志，而非 FAQ 指南；日志中的废弃日期比旧建议更适用。
3. S12 旧 crawler URL 返回新总览，Google-Extended 的实际条目以 S13 为准。
4. S16 是 2025 工程经验，不压过 2026 平台政策；“缺少仪表盘”“所有厂商都用某索引”等不能原样当现状。
5. S07 的新训练偏好信号与 S13 的未来支持计划均在演进；未提供未经验证的统一配置。

## 冲突与时效性处理（2026-11-09 增补）
6. S23 无 LICENSE 文件与徽章 CC0 并存：正文标明“无 LICENSE 文件”，不把它当已确认公共域捐赠完成的法律结论。
7. S31 / S25 / S18：生成器或社区 README 若把 llms.txt 写成训练或排名手段，一律退回提案原文与 Google 官方“Search 忽略特殊用途”表述。
8. S34 默认封锁模板与 S04/S07/S08 分用途控制冲突：书中要求先决策搜索/训练/用户抓取，再编辑 robots。
9. S32/S35 等含商业对比与流量占比：一律标作者自述。

## 研究方法与范围

先以 2026 检索 Google/Bing/OpenAI/Anthropic/Perplexity 官方文档与大厂工程博客，再读原文、原始论文附录和 GitHub README/许可证/最新提交。2026-11-09 增补检索了 GitHub 仓库搜索、awesome 列表与专项工具（审计、llms.txt、日志、引用监测）。未使用营销榜单或 stars 判定工具质量。官方事实仅代表厂商公开承诺；真实执行效果仍需站点日志与实验核实。此清单不是所有 GEO 文献的系统综述，也没有评估中文本土 AI 搜索平台的完整政策。未安装运行第三方仓库。
