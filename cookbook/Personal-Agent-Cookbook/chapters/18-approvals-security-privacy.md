# 第 18 章 审批、安全与隐私

<!--p2enrich-->
> **对应原理（上篇）**：第 7 章全章（五道防线：隔离、自动审查、不可信输入、草稿审批、机密通道）

官方对这部分的总体设计是：在完成工作的同时，把**敏感输入**和**有后果的动作**留在你的控制之下——审批、安全交接和清晰的 Bot 边界要一起用。【官方·Approvals】

本章分两部分：18.1–18.8 面向个人用户；18.9–18.12 简述 Enterprise 安全控制，供需要做安全评审的工程师参考。

## 18.1 最强的边界写在请求里

官方 Security 页说得很直接：最强的边界就是请求本身，所以要写清 Bot 可以改什么、必须在哪里停。【官方·Security】官方示例（意译）：

> 对账活动数据，起草一份建议的预算调整。**不要修改活动，也不要联系代理商。**在展示当前值、建议值和预期影响之后，请求我批准。

官方建议以下动作都写明边界：

- 发送消息或邀请；
- 发布内容；
- 购买与资金转移；
- 删除或覆盖数据；
- 修改权限；
- 生产环境变更；
- 接受法律条款。

> **审批控制的是"拟议的动作"，它不会撤销已经完成的工作。**【官方·Approvals】

![官方文档 Approvals, security, and privacy 页："Set a boundary in the request"](../images/sourced/s-docs-approvals-security.png)

*截图 18-1　官方文档 Approvals, security, and privacy 页："Set a boundary in the request"（来源：官方文档 Approvals, security, and privacy 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI）*


## 18.2 审阅一个动作

当某个动作需要审批时，对话会显示拟议操作及其输入。批准前检查**目标、范围和值**：【官方·Approvals】

- **Allow once**：让 Bot 继续执行这一个动作；
- **Always allow**：可以保存一条匹配规则；
- **Deny**：拦下它。

iPhone 上的控件相同。

![审批路径](../images/c18-approval-flow.png)

**过期规则**：来自你正在参与的对话的 Auto Review 审批会一直等你回答；而**由无人值守的工作发起的审批**——比如 Routine、触发器或另一个 Bot 的消息——大约 **10 分钟**后过期，卡片显示 **Expired**，动作**不会执行**。过期卡片可能提供 **Always allow this in the future**，它会把拟议规则加入你的 **Allow automatically** 规则，但不会执行那个已过期的动作；要完成任务，请让 Bot 重试。【官方·Approvals】

> **不要批准一个你无法识别其目标或效果的动作。** 让 Bot 用通俗语言解释，或者先产出草稿。【官方·Approvals】

Flavio 的实践建议：工作流还新的时候用 **Allow once**；只有当你能描述**确切的动作、确切的范围和安全的失败行为**时，才建 always-allow 规则。他还举了一个"规则对照"的例子：允许读 Plausible 看板、打开自己网站的页面、在 `/workspace/blog-pulse/` 下建文件；要求审批的是发邮件、推送仓库、发布或编辑文章、关闭 Issue、购买、删除外部数据。【社区·Flavio】

## 18.3 配置 Auto Review

开启 Auto Review 后，Grok Bot 会在工具调用和电脑操作**执行前**进行评估。打开 **Settings → General → Auto-review** 添加规则：【官方·Approvals】

- **Ask first** 规则：总是为你拦下匹配的动作；
- **Allow automatically** 规则：只有当自动审查没有发现其他需要停下的理由时，匹配的动作才放行；
- 两类规则同时匹配时，**Ask first 胜出**。

写窄规则，围绕一个已知动作和范围。官方示例：

- 发送任何外部邮件前先问我；
- 修改生产看板前先问我；
- 在 `/workspace/reports` 里运行 `git status` 时自动放行。

避免"浏览器里什么都允许"这类宽规则——网站与工具行为会随时间变化。Flavio 的说法很精辟："浏览器不是一种能力，它是通往已登录会话中**所有**能力的通道。"【社区·Flavio】

官方还说明：Auto Review 是**基于模型**的，应当**补充而不是替代**最小权限与明确的审批边界。个人 Auto-review 规则存储在当前桌面上并同步到它的 Grok Bot 电脑，**另一台桌面安装需要单独配置**。【官方·Approvals】

Security 页补充了 Auto Review 的覆盖范围：它是一个独立的审查模型，在风险动作执行前评估，覆盖 shell 命令、插件调用、电脑操作、自动化写入（对 Routine 和事件触发器的修改）以及委派（如 Cloud Agent 与子 Agent 的启动）；它可以放行、要求审批或拒绝。但它**不审查所有副作用**——记忆写入和大多数设置修改就是例子。【官方·Security】

> 来源冲突：Approvals 页写 **Settings → General → Auto-review**；Troubleshooting 页"审批被卡住"一节写 **Settings → General → Bot → Auto-review**。两者可能是同一处设置在不同版本中的层级差异，请以客户端为准。

![社区实录：对话中出现 Auto Review 的 "Always allowed" 规则提示——放宽前请读 18.3 的建议](../images/sourced/s-awesome-04-small-site-promo.png)

*截图 18-2　社区实录：对话中出现 Auto Review 的 "Always allowed" 规则提示——放宽前请读 18.3 的建议（来源：RongleCat/awesome-grok-bot 仓库 assets/article/handover-case（https://github.com/RongleCat/awesome-grok-bot，CC0 1.0））*


## 18.4 密码与验证码：你自己输入

对于密码、Passkey、两步验证码、CAPTCHA 和支付确认，Bot 应当把电脑控制权交给你：【官方·Approvals】

1. 在对话的请求上选 **Take over**，或打开电脑选 **Take control**；
2. 完成敏感步骤；
3. 选 **I'm done**，然后告诉 Bot 继续。

**不要在普通聊天里发送密码或一次性验证码。**

**安全密钥请求（secure secret request）**：对于支持的连接，Bot 可能弹出安全的密钥请求，在那里输入值。官方说明它**不是通用的密码管理器**；输入的值会被遮蔽、从对话记录中排除、**不会显示给模型**。【官方·Approvals】Flavio 补充：如果 Bot 让你把 `.env` 文件或 API Key 贴进聊天，拒绝它，并要求一个 secrets 输入框。【社区·Flavio】

**对话内表单**：当网页需要你亲自输入某些内容（登录、结账地址、电话号码）时，Bot 可以在聊天里显示表单，每一步一个表单，并把你的答案填进页面。【官方·Approvals】

**硬件安全密钥**：如果你用 YubiKey 等硬件密钥登录，在 **Settings → General → Security Key** 打开 **Use hardware security keys** 后，Bot 的浏览器可以使用插在你桌面上的密钥；该设置在 macOS 和 Windows 上默认开启，**Linux 暂不支持**；每次使用都会先请你批准。【官方·Approvals】

安全文档补充了身份模型：Bot **没有自己的身份或凭证**，它以登录的成员身份行动，权限永远不会超过它所属的人；连接器 token 留在 Cursor 后端，Bot 调用工具时拿不到 OAuth token，token 也不会存在电脑上。（团队管理的连接器是例外，可能使用团队或服务账号凭证。）【官方·Security】

## 18.5 控制对你本机的访问

见第 13 章 13.10。这里补充首次请求时的交互：Bot 第一次请求在你电脑上运行命令时，对话会显示 **"Allow Grok Bot and all Bots to run commands on your local computer?"**，选项有 **Always allow**、**Allow once**、**Never**、**Deny once**（Esc）。其中 **Always allow** 和 **Never** 会为**所有 Bot** 设置 Execution on Local Computer；之后可以在 Settings 修改。如果团队管理员设置了更严格的上限，**Always allow** 不可用。这些设置不会阻止 Bot 使用它的云电脑。【官方·Approvals】

## 18.6 共享电脑的边界

你的所有 Bot 共享一台分配给你用户账号的云电脑，文件、浏览器会话和命令行凭证在整个 Bot 名单中可用。官方建议：【官方·Approvals】

- 不要把分开的 Bot 当作安全边界；
- 某个服务不应再可用时，**登出**它；
- 工作完成后删除敏感的临时文件；
- 不再需要访问时，删除连接器或在源服务里**撤销授权**。

分享 Bot 也**不是**安全边界：公开分享链接让别人复制 Bot 的配置，不会共享你的电脑或登录，但仍然不要在要分享的 Bot 里放密钥、客户数据或内部 URL。

## 18.7 账号与数据设置

【官方·Approvals / FAQ / Security】

- Grok Bot 使用 Cursor 认证和账号数据设置；需要数据存储，**不支持 Legacy Privacy Mode**；
- 训练退出（training opt-out）遵循适用的 Cursor 账号与隐私设置；团队成员受团队隐私模式约束，开启 Privacy Mode 时客户数据不用于训练；
- x.ai/bot 产品页称云电脑在传输与静态时加密，并可选择不用于训练；敏感动作可以先经过 Auto Review。【官方·x.ai/bot】
- 模型提供方的零数据保留（ZDR）遵循 Cursor 现有的供应商协议；提供方可能运行滥用与安全分类器，被标记的数据可能被保存用于调查。【官方·Security】

## 18.8 撤除访问与工作数据

当一个项目或登录不应再可用时，按官方顺序：【官方·Approvals】

1. 暂停或删除相关 Routine；
2. 在共享电脑上登出网站；
3. 卸载连接器，并在源服务里撤销授权；
4. 从 `/workspace` 删除敏感项目文件；
5. 隐藏或删除不应再出现的 Bot；
6. 如需删除 Cursor 账号，走账号设置流程。

**删除 Bot 不会删除共享电脑上的文件或浏览器会话。**

### 最小权限清单

【官方·Approvals，结合 Flavio 的安全清单】

- 只连接工作流需要的工具；
- 源系统支持时，使用范围受限的服务账号；
- 从只读任务和草稿输出开始；
- 发送、发布、购买、删除和生产变更始终放在审批后；
- 定期检查已安装的连接器和活跃的 Routine；
- 源系统或预期工作流变化时暂停 Routine；
- 为重要决策保留来源链接和动作日志；
- 项目结束时：登出、断开、撤销、删除临时文件。

![纵深防御](../images/c18-defense-layers.png)

## 18.9 Prompt 注入

Bot 从外部读到的内容——网页、插件结果、命令输出——都可能试图操纵它。官方说明 Grok Bot 采用分层防御：开启强制时，Auto Review 会对照成员的请求检查 Bot 动作；其下还有不依赖任何模型判断的控制，包括网络策略、逐动作审批和按用户隔离；外部内容在呈现给模型时会被标记为不可信数据。**这些控制降低但不能消除恶意内容的风险**，这也是要把有后果的动作放在审批后面的另一个理由。【官方·Security】

## 18.10 Enterprise 安全控制（简述）

以下功能官方标注为 **Enterprise only**：组织级启用开关、Network Controls、Team Setup、Team Secrets、Action Recording、Allow Local Egress Routing、Allow Sudo on Bot Computers、Enforce Auto-review 及团队规则、组织管理员的电脑管理；审计日志、OpenTelemetry Export、MCP allowlist 和 SCIM 也仅限 Enterprise。自助 Teams 看不到这些设置。【官方·Security】

**网络策略**有三种模式：Allow All Network Access（无策略团队的默认）、Defaults + Team Allowlist、Team Allowlist Only。目的地可以是域名，也可以是带端口的 IP 段。目录组可以有自己的策略，成员属于多个组时取最严格的。运行中的电脑约一分钟内自动应用变更，休眠的电脑在下次唤醒时应用。**屏蔽一个插件并不会屏蔽该服务的网站**——连接器策略与网络策略是两层，要同时关两条路径。目前没有专门的 DLP hook。【官方·Security】

**出口 IP**：托管电脑默认通过共享的静态出口 IP 上网，这些地址段在 Grok Bot 客户之间共享，没有每客户专用 IP。【官方·Security】

**日志与审计**：审计日志覆盖管理、安全与认证事件以及 Grok Bot 控制面事件（创建 Bot、成员访问变更、Team Setup 清单、MCP 认证、Slack 账号关联、Routine）；Action Recording 默认关闭，开启后记录 Bot 动作（包括脱敏的 shell 命令），内部保留 90 天；会话内容导出需要管理员显式开启，导出前会尝试脱敏已知凭证形状、PEM 块和邮箱地址，但模式匹配不能捕获所有密钥。【官方·Security】

**托管与驻留**：Grok Bot 只运行在 Cursor 托管的云电脑上，暂不支持本地部署、在你自己的边界内部署或自带镜像；电脑目前运行在美国。【官方·Security】

**认证**：Anysphere（Cursor 背后的公司）持有 ISO/IEC 27001 与 ISO/IEC 42001 认证，Grok Bot 包含在当前 ISO 范围内。【官方·Security】

## 18.11 审批卡速判表（本书整理）

| 卡片上的动作 | 默认反应 | 理由 |
|---|---|---|
| 在 `/workspace/<项目>/` 写文件、只读 `git status`/`git log` | 可考虑窄范围 Allow automatically | 可逆、范围明确 |
| 打开某个只读看板 | Allow once → 稳定后窄规则 | 只读，但注意登录态共享 |
| 发送邮件 / Slack / Teams 消息 | Ask first，逐条看 | 不可撤回 |
| 推送代码、合并 PR、改 CI | Ask first | 影响他人与生产 |
| 付款、订阅、下单 | 逐张审阅商户、金额、是否订阅、取消条款 | Flavio：一次性卡也挡不住"批错了" |
| 删除外部数据、改权限、接受条款 | Ask first，必要时先要草稿 | 不可逆 |
| 看不懂目标或效果 | Deny，并让 Bot 用通俗语言解释 | 官方明确建议 |

---

### 参考来源

- Approvals, security, and privacy：https://docs.x.ai/grok-bot/approvals-security-and-privacy
- Grok Bot security：https://docs.x.ai/grok-bot/security
- Troubleshooting：https://docs.x.ai/grok-bot/troubleshooting
- FAQ：https://docs.x.ai/grok-bot/faq
- 产品页：https://x.ai/bot
- Flavio Copes：https://flaviocopes.com/grok-bot/
