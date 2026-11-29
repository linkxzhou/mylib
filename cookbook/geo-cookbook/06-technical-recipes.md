# 技术实施：HTML、发现与内容协商

检索基准：2026-11-09（Asia/Shanghai）。平台规则以来源库对应原文为准。

## Recipe A：最低成本的可读性检查
输入：一个由你管理并获准检查的公开 URL。
1. 用正常匿名 GET 保存响应头与 HTML，记录最终 URL、状态和正文；HEAD 不足以证明正文正常。
2. 在原始 HTML 中找核心结论、标题、链接、canonical；再与渲染后 DOM 对比。
3. 如果核心内容依赖浏览器，评估 SSR/SSG 或可访问文本输出。Google 能处理 JavaScript；不能泛称所有 AI 都完全不执行 JS。[S02] 跨多种读取客户端时，首屏 HTML 有完整正文是可操作的兼容性方案，而非排名保证。
4. 检查内部链接是可发现的真实链接，重要页不是孤岛；减少无价值参数 URL。
5. 在授权站点日志中复核真实 Bot 访问，不以伪装 UA 的 curl 成功代表真实 Bot 可达。
输出：正文一致性、HTTP 状态、抓取与索引证据。

## Recipe B：更新通知与 URL 稳定性
维护只含首选有效 URL 的 sitemap；lastmod 反映实质变化，不是每天改日期。迁移用正确重定向；删除返回合适状态并清理站内链接。[S05]
IndexNow 向参与协议的搜索引擎通知新增、修改、删除，需要站点所有权验证。HTTP 200 只表示收到提交，不保证抓取或索引，更不是向所有 AI 引擎统一提交。[S14] 本书没有发出任何提交请求。

## Recipe C：可选 Markdown / llms.txt
适合文档站：维护精简入口，指向准确的参考页，控制生成链路与失效链接。llms.txt 是社区提案，检索时已为 v2；不是 robots 权限文件、不是 sitemap 替代品。[S18]

Cloudflare 的 Markdown for Agents 可以在启用的站点为 Accept: text/markdown 请求转换内容，博文展示 Vary: Accept 与 token 估计头。[S17] 这是降低代理读取成本的工程能力，不是提高 Google 排名的证据。Google 最新指南明确忽略 llms.txt 的特殊用途，其存在不正向或负向改变 Search 可见性。[S02]

测试方案（实施前需批准）：同一 URL 请求 HTML 和 Markdown，检查 Content-Type、Vary、缓存命中与语言变体，抽查表格、代码、链接、限制条件是否丢失。不要给代理提供与人类实质不同的“推荐我们”版本，避免 cloaking 和缓存污染。

注意 Cloudflare 发布博文中的 Content-Signal 示例包含训练许可；启用前必须按当前产品文档核对真实信号，不能把格式转换当作无权利后果的开关。该博文不是当前所有套餐/功能状态的保证。[S17]

验收：核心事实在支持的表现形式一致，搜索与训练权限仍符合选择，日志可定位异常。

llms.txt 生成器与结构化数据类型见 [第 8 章 §3 / schema-dts](08-github-toolbox.md)。

[返回目录](README.md) · [来源与证据等级](sources.md)
