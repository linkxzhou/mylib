# 抓取、索引与权限

检索基准：2026-11-09（Asia/Shanghai）；抓取权限原则仍以官方文档为准。平台规则以来源库对应原文为准。

## 先画权限矩阵，再动 robots
| 平台 | 搜索用途 | 训练用途 | 用户触发访问 |
|---|---|---|---|
| OpenAI | OAI-SearchBot | GPTBot | ChatGPT-User |
| Anthropic | Claude-SearchBot | ClaudeBot | Claude-User |
| Perplexity | PerplexityBot（官方称不用于基础模型训练） | 不从搜索 Bot 推导训练许可 | Perplexity-User |
| Google | Googlebot + Search Console AI 控制 | Google-Extended 等相关产品控制 | 按具体 fetcher 文档区分 |

OpenAI 搜索与训练控制独立，拒绝搜索 Bot 的站点仍可能出现导航链接。ChatGPT-User 不是搜索收录控制，robots 可能不适用。Anthropic 表示三个 Bot 均遵守 robots；Perplexity-User 通常忽略 robots。因此不能复制一家规则后假设全行业一致。[S04][S07][S08]

Google-Extended 是用途控制 token，没有独立 HTTP UA，不影响 Google Search 收录或排名；其 Gemini 训练/grounding 范围见原文。[S13] Search Console 的 Search generative AI 控制另管 Google Search AI 功能，不能与训练开关混为一谈。[S03]

## Recipe：只审计，不先放行
输入：5 个公开核心 URL、所有相关主机名、当前 robots、响应头、WAF 规则与日志（需站点授权后获取）。
1. 记录正常匿名请求最终状态、跳转链、正文和 canonical。
2. 分别检查 robots、HTML robots meta、X-Robots-Tag。不能因为 robots 允许就判定可索引。
3. 查 CDN/WAF 是否返回 403、429、JS challenge 或地区限制；别只看源站 200。
4. 用官方验证方式确认 Bot 身份。UA 可伪造，不能单凭字符串跳过安全控制。
5. 对每个平台决定搜索、训练、用户访问各自是否允许；让内容权利负责人签字。
6. 保存修改前文件及回滚方案；在测试环境验证后再申请上线。
输出：逐 URL/逐平台的可访问性表和最小变更清单。

## 重要限制
robots 管抓取，不是认证或可靠删除机制。Google 可能仅索引被阻止 URL 的地址；想 noindex 生效，爬虫必须能读到指令。私人数据必须使用认证，不要靠 Disallow 隐藏。[S09]

Google Search 的 nosnippet、data-nosnippet 等展示限制和 Bing 的 NOARCHIVE/NOCACHE 规则不同，不应当作跨平台统一协议。[S01][S05] 把 NOARCHIVE 当作 Google GEO 开关尤其错误。

OpenAI 和 Perplexity 官方文档提及 robots 变更约 24 小时的处理窗口，这是其说明，不是搜索重新收录或引用的 SLA。[S04][S08]

开源审计与日志工具选型见 [第 8 章](08-github-toolbox.md)；推荐阅读顺序见 [第 11 章](11-github-learning-path.md)。

[返回目录](README.md) · [来源与证据等级](sources.md)
