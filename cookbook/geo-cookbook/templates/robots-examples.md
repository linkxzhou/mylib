# robots 示例：搜索开放、训练分别选择

**仅为教学示例，不可整文件覆盖生产配置。** 先读第 2 章与 S04/S07/S08/S09/S13。所有主机（含子域）分别检查。下面只演示拒绝指定训练用途，同时允许指定搜索 Bot 抓取非 /private/ 路径；不控制所有 AI、也不代表已移除历史训练数据。

```text
User-agent: *
Disallow: /private/

User-agent: Googlebot
Disallow: /private/

User-agent: bingbot
Disallow: /private/

User-agent: OAI-SearchBot
Disallow: /private/

User-agent: Claude-SearchBot
Disallow: /private/

User-agent: PerplexityBot
Disallow: /private/

User-agent: GPTBot
Disallow: /

User-agent: ClaudeBot
Disallow: /

User-agent: Google-Extended
Disallow: /
```

## 实际效果与陷阱
1. 在遵守该语法与政策的 Bot 中，上述明确搜索组对其他路径没有额外禁止；不是强制索引或引用命令。每个具体组重复 /private/，避免错误假设一定继承星号组。
2. GPTBot/ClaudeBot 被明确拒绝，其搜索组仍单独允许；Google-Extended 控制指定训练/grounding 用途，不是 Google Search AI 开关。
3. 没列 ChatGPT-User/Claude-User/Perplexity-User 的统一拒绝规则，因为各厂商对用户触发访问的 robots 行为不同。按目标单独设计。
4. /private/ 在此只是抓取示意；私人内容必须认证，路径本身可能泄露，robots 不能保密或保证去索引。
5. 不要把 noindex 写入 robots；需要排除索引时使用正确页面 meta/响应头，并允许目标爬虫读到它。不要无脑全站开放为了读取一条 noindex。
6. Google Search AI 的参与另检查 Search Console Include/Exclude/Inherit。Bing 的 NOARCHIVE/NOCACHE 另在页面/响应政策核对，不放 robots 中冒充通用规则。
7. 不硬编码 Bot IP；从对应官方文档取当前地址，结合 UA 验证，不用 UA 字符串关闭所有 WAF 保护。

实施前：备份现有配置 → 列出路径例外 → 测试逐 Bot/逐 URL → 获准上线 → 查看真实日志与传播情况 → 随时回滚。未获站点修改授权时只输出差异草案。
