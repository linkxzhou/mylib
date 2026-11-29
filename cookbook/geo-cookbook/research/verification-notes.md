# 核验说明与已知缺口

检索日期：2026-11-09（Asia/Shanghai）。此前基线核验日期为 2026-11-08。

## 已完成
- 原 21 组来源正文/文件核对：Google、Microsoft/Bing、OpenAI、Anthropic、Perplexity、IndexNow、Vercel、Cloudflare、llms.txt 提案、原始 GEO 论文、三个 GitHub 项目（GEO / Playwright / Promptfoo）。
- **2026-11-09 增补**：GitHub 仓库搜索 + awesome 列表追踪，新增核验 **16** 个仓库（S22–S37），均读取 README（或 readme.md）、LICENSE（或记录缺失）、默认分支最近提交；对若干仓库页做了可达性抽查。不引用 stars 评质量。
- 新增分类工具箱第 8 章与第 11 章学习路径；README/相关章节交叉引用已更新。
- 明确检查原始论文 Appendix C.1：Perplexity 实验是文件来源注入设定，而非线上网站自然引用实验。
- 发现 Google 新旧文档差异、FAQ 重定向及 crawler 入口迁移，已在正文和来源库交代。

## 本次新增项目名单（16）
1. cloudapp-dev/awesome-open-geo
2. amplifying-ai/awesome-generative-engine-optimization
3. ivantsai1982/geo-lab
4. AnswerDotAI/llms-txt
5. cxcscmu/AutoGEO
6. crawlerpeek/crawlerpeek
7. seoprocheck/ai-crawler-audit
8. abouchard11/geo-crawl-audit
9. genzagents/citable
10. dotenvx/llmstxt
11. TryGeoSuite/ai-crawler-bots
12. SpeyTech/crawler-log-analyser
13. ai-robots-txt/ai.robots.txt
14. elmohq/elmo
15. google/schema-dts
16. yaojingang/GEOInflow

另保留原有：GEO-optim/GEO、microsoft/playwright、promptfoo/promptfoo。

## 关键发现
- 开源 GEO 工具已明显分层：**访问层审计**（robots/WAF/无 JS）与 **答案层监测**（提示词/引用）分开，好的 README 会自己写清模拟 UA≠真实 Bot。
- llms.txt 生态有规格源（AnswerDotAI）与大量生成器；生成器文档偶发把用途写成训练/排名，需退回提案与 Google 官方表述。
- `ai.robots.txt` 一类“全量封锁”清单与“希望被 AI 搜索引用”目标常冲突，必须分用途决策。
- 中文可读路径：`geo-lab` 教材 + `GEOInflow` 运维文档，可补国际文档的本地化缺口（仍非本土引擎政策全集）。

## 未完成/不能由本次证明
- 没有登录用户站长平台；账户功能、可导出报告维度、实际索引状态未知。
- 没有真实站点域名、日志、用户研究或分析数据；全部效果测量步骤尚未执行。
- **没有运行第三方 GitHub 工具**、付费模型/API 或真实重抓/引用实验；许可证核验不等于安全审计。
- 没有系统覆盖百度、豆包、夸克、Kimi 等本土产品的现行抓取/搜索政策；不能把国际平台矩阵直接套用。
- WebFetch/GitHub API 可能返回缓存；读取日期不是页面内容绝对实时保证。
- amplifying-ai awesome **无 LICENSE 文件**；仅徽章声明，已在 S23 标明。
- dotenvx/llmstxt 最近提交偏旧（2026-03）；仍可用作草稿生成器，但需复核是否跟 llms.txt v2 细节完全对齐。
- SpeyTech 工具作者声明 feature-freeze 至 2026-08-31；是否延长未在本次后核实。
- 候选池中大量个人 skill/营销仓库未收录，避免凑数；不代表其一定无用。
- GitHub 派生固定提交网页路径多为追溯格式；本次以 contents/commits API 与部分仓库主页访问为准。

## 操作边界
所有产物制作在 box 的 `/workspace/geo-cookbook/`，没有访问或写入用户机器 `/Volumes/my`，没有改其他项目或仓库、没有实际部署/提交 URL/发送消息。复制到用户目标目录由主 Agent/用户处理；尚未复制前不能声称已交付 Mac。
