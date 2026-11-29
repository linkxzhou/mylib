# 第 13 章 电脑与应用：共享云电脑、浏览器、连接器与本机

<!--p2enrich-->
> **对应原理（上篇）**：第 2 章 2.6（一切皆电脑）、第 3 章 3.3–3.5（Agent 的电脑可以独立重建）、第 4 章 4.3–4.4（能力阶梯与电脑阅读顺序）

Grok Bot 与普通聊天助手最大的差别，是它有一台**持久的云端电脑**：可以用浏览器、命令行、文件和已连接的工具，而且不依赖你的笔记本保持开机。【官方·Computer and apps】

本章把"它能碰到什么"讲清楚：云电脑本身、浏览器会话、连接器（插件）、X 只读访问、文件、更新与恢复，以及与之完全分开的"你的本机电脑"。

## 13.1 一台电脑，所有 Bot 共享

官方列出了共享的具体内容：【官方·Computer and apps】

- 浏览器 Cookie 与已登录会话是共享的；
- 文件对每个 Bot 可见；
- 命令行凭证是共享的；
- 一个 Bot 可以接着另一个 Bot 保存的工作继续。

由此推出一条硬规则：

> **如果你不希望账号下的某个 Bot 能使用某个凭证或文件，就不要把它放到这台电脑上。**

每个 Bot 在共享电脑上有自己的屏幕，所以多个 Bot 可以并行使用浏览器与桌面工具；但一个 Bot 在自己的屏幕上同一时间只能运行一个 computer-use 任务。这些屏幕是分开的工作面，不是分开的安全边界。

对于工程师读者，可以类比为：**同一个 Linux 用户下开了多个 tmux 会话**——会话互不干扰，但 `~/.ssh`、`~/.config`、浏览器 Profile、`/workspace` 全部共用。若两份工作必须隔离凭证、客户数据或环境，electrify.tw 与 Flavio 都建议用**不同的账号**。【社区·electrify.tw / Flavio】

## 13.2 观看电脑工作

从对话里打开电脑，可以看到共享桌面。预览显示点击、输入、导航和当前状态。你可以离开预览，工作继续；**关闭 Grok Bot App 或合上笔记本都不会停止云端工作**。【官方·Computer and apps】

DataCamp 对"对话视图"和"电脑视图"的分工总结得很清楚：【社区·DataCamp】

- 对话视图显示工具、文件、问题与审批；
- 电脑视图（社区和旧版界面里常称 Agent Computer）显示点击、输入、导航与状态；
- 电脑视图能证明某个页面被访问过，但**不能证明最终答案是对的**——保留对话记录，它能显示 Bot 用了哪些页面、是否中途改变了方向。

![打开 Bot 的电脑：在共享桌面里观看浏览器操作](../images/sourced/s-datacamp-agent-computer.png)

*截图 13-1　打开 Bot 的电脑：在共享桌面里观看浏览器操作（来源：DataCamp 教程（Khalid Abdelaty，https://www.datacamp.com/tutorial/grok-bot-tutorial，原注 "Image by Author"），经 xianyu110/grokbot 仓库转引；版权归原作者）*


## 13.3 敏感步骤：由你接管

Bot 可能会在以下情况请你接管：【官方·Computer and apps】

- 密码或 Passkey；
- 两步验证；
- CAPTCHA；
- 支付或身份核验；
- 网站明确要求真人操作。

做法：打开电脑，取得控制权，**只完成被卡住的那一步**，然后告诉 Bot 继续。不要把密码或一次性验证码贴进聊天。

对于提供**安全密钥请求（secure secret request）**的受支持连接，在那个请求里输入值即可：输入会被遮蔽，不会进入对话。第 18 章会详细讨论。

社区小技巧（【社区·awesome-grok-bot，待核实】）：如果登录任务中 Bot 没有主动把电脑交给你，可以直接对它说 "hand me your computer"；遇到通行密钥流程时选择 "Try another way"。这条来自社区清单的故障汇总，官方文档未见同样表述。

## 13.4 登录一次，所有 Bot 可用

浏览器会话会持久保留，所以通常不必每个任务都登录。由于浏览器是共享的，**为一个 Bot 登录后，这个会话对你的其他 Bot 也可用**。【官方·Computer and apps】

有些网站会让会话过期、设置很短的超时，或要求再次验证。官方建议让 Bot **暂停并通知你**，而不是试图绕过检查。

Flavio 补充了一个现实问题：云电脑通过共享 IP 出网，一些站点会屏蔽数据中心地址，即使登录正确也可能被拦。【社区·Flavio】见 13.9 节"走本机网络"。

## 13.5 连接器（插件）

连接器给 Bot 一种**结构化**地使用受支持服务的方式，它们以插件形式从 **Connect apps** 安装：【官方·Computer and apps】

1. 从侧栏打开 **Connect apps**；
2. 浏览可用插件；
3. 选 **Add**；
4. 如有要求，在浏览器里完成认证；
5. 在对话中输入 `@` 把连接器挂到任务上；输入 `/` 引用已保存的 Skill。

几条要点：

- **能用连接器就优先用连接器**：通常比在网站上点来点去更可靠。没有连接器的服务、或连接器不暴露的可视化流程，再用浏览器。
- **已安装的连接器是账号级的**，不是某个 Bot 私有。
- Flavio 补充：连接器往往**更省用量**——一次调用拿到数据，而浏览器可能需要多次截图、点击和检查才能达到同样结果。【社区·Flavio】
- 安全文档补充：**连接器 token 保存在 Cursor 后端**，Bot 调用工具时拿不到 OAuth token，token 也从不存放在电脑上。【官方·Security】

### 接入应用的默认优先级

![接入优先级](../images/c13-access-ladder.png)

Flavio 给出的默认顺序是"结构化插件 → 官方 API 或 CLI → 云端浏览器 → 本机电脑"，并强调这不是死规则："用能完成任务、并且能给你证据证明它完成了的**最窄接口**。"【社区·Flavio】

对工程师来说，第二层"官方 API / CLI"特别有价值：命令比一串可视点击更容易重复、校验和记录。Flavio 建议优先用服务方自己维护的工具，从一个**只读**操作开始，凭证给最小范围，发送、删除、购买仍放在审批后。

### 多账号与专用账号

Flavio 记录了 Matt Palmer 演示中同时连接工作与个人 Gmail、Notion 的情况：方便，但会让"选哪个账号"变得重要——连了三个 Notion 账号时，"查一下 Notion" 就是含糊的指令。建议：【社区·Flavio】

- 在指令里写明用哪个账号或工作区；
- 应用支持时，为这份工作**创建专用服务账号或邮箱**，只给最小可用角色；
- 专用邮箱还有独立的发件身份与信誉，一个设计糟糕的外联流程不会拖累你的个人邮箱。但要清楚：这只限制了**该应用内**的损害，并不能把一个 Bot 和另一个 Bot 在共享电脑上隔离开。

橙皮书把"给 Bot 发独立邮箱身份"称为养 Bot 军团的第一课。【社区·橙皮书】awesome-grok-bot 收录了一条官方 @bot 公告（2026-10-09）：每个 Grok Bot 可以领取 `@mail.grokbot.com` 邮箱，用于注册服务、联系商家或约时间，团队管理员需为团队开启。【社区转引·待核实：本书所读官方文档页未覆盖此功能】

### 社区记录的连接器生态（转引，非完整清单）

以下条目来自 Flavio 与橙皮书 × Awesome 手册对官方 @bot 公告的转述，本书未逐条打开原帖核对，使用前请在 **Connect apps** 里确认：

| 能力 | 社区记录的要点 |
|---|---|
| Google Docs / Sheets / Slides | 2026-09-22 起原生连接；邮件连接器同时改进了读取附件与挂文件（Flavio） |
| Microsoft Outlook / Calendar / OneDrive | 2026-08-31 公告（awesome-grok-bot） |
| Microsoft Teams | 2026-09-11 公告，可搜索、阅读、发送聊天与频道消息（橙皮书 × Awesome） |
| Salesforce / HubSpot / Gong / Clay / Granola | 2026-09-10 公告，面向销售 / GTM（橙皮书 × Awesome） |
| 1Password | 2026-09-16 公告：在保险库共享条目，每次填充需批准（awesome-grok-bot） |
| Stripe Link | 每笔花费请求都要你批准，批准后获得一次性卡；Flavio 写明当时仅限美国用户 |
| Finance（经 Plaid） | 2026-09-26 公告：只读连接银行、卡与投资账户；Flavio 写明 9-30 时文档尚未覆盖 |
| GitHub / Origin | 2026-09-30 公告：管理 PR，并可把编码任务交给 Cursor（awesome-grok-bot） |

### 自定义 MCP 的限制（待核实）

橙皮书 × Awesome 手册引用社区清单称：可以在聊天里让 Bot 添加 MCP 服务器，但**只支持公网 HTTPS 的远程 MCP（streamable HTTP / SSE），不支持本地 / stdio MCP**。【社区·待核实】这与 awesome-grok-bot 中一条论坛功能请求（"就地编辑自定义 stdio MCP 的 command/args/env"）存在张力，可能随版本变化，请以实际客户端为准。

![Plugins 面板：按类别浏览并 Add 连接器](../images/sourced/s-flavio-plugins.jpg)

*截图 13-2　Plugins 面板：按类别浏览并 Add 连接器（来源：Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者）*

![官方文档 Computer and apps 页](../images/sourced/s-docs-computer-apps.png)

*截图 13-3　官方文档 Computer and apps 页（来源：官方文档 Computer and apps 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI）*



## 13.6 搜索与阅读 X（无需连接账号）

官方文档说明：Bot 可以在**不连接 X 账号**的情况下搜索和阅读 X 上的公开内容——搜索帖子、从链接打开帖子、读某个账号的帖子与提及、查看谁引用或转发了某帖、统计某话题的近期帖子数、查看趋势与新闻。这种访问**只读，且不以你的身份登录**。【官方·Computer and apps】

如果需要你的私信、书签、主页时间线或谁赞了你的帖子，则要从 **Connect apps** 添加 X 插件并用 X 登录。

Flavio 提醒：X 的 API 额度与 Grok Bot 用量是分开的，一个每几分钟轮询一次 X 的监视任务会同时快速消耗两者；X 的发帖、点赞、关注、私信应视为需要审批的动作。【社区·Flavio】

## 13.7 文件与工作区

电脑上有一个共享工作区 `/workspace`。官方建议让 Bot 把持久的项目文件放在那里，并使用清晰的项目文件夹。【官方·Computer and apps】

推荐的目录约定（本书建议，非官方规定）：

```text
/workspace/
├── _shared/            # 各 Bot 共用的约定、名单、输入文件（不放密钥！）
│   ├── roster.md       # Bot 名单：负责什么、如何触发、能碰哪些系统
│   └── conventions.md  # 命名、时区、输出格式约定
├── research-digest/    # 每个工作流一个目录
│   ├── 2026-10-20.md
│   └── sources.yaml
├── repo-scout/
└── weekly-report/
```

社区补充的持久性细节（【社区·awesome-grok-bot / 橙皮书 × Awesome，待核实】）：电脑刷新保留 `/workspace`、浏览器配置和 `~/.config`，但可能丢失 `~/.local/state`；Update Computer 保留文件与登录，但 OS 镜像会重建，**用 apt 装的软件会没**，建议把软件清单写进文件，更新后让 Bot 按清单重装。这与官方"手动安装的软件包应视为可替换"的说法一致。

## 13.8 更新、恢复与重置电脑

【官方·Computer and apps / Troubleshooting】

- **电脑不可达时**：在错误状态里用 **Recover computer**（确认对话框里叫 **Recover Grok Bot's Computer**）。**Recover 只在错误状态里提供，不在 Settings 里。**
- **计划性维护或最后手段**：打开 **Settings → Computer**，在 **Bot's computer** 下：
  - **Update Bot's Computer**：安装电脑上的最新软件，文件保留在原处；
  - **Reset Bot's Computer**：从你最近保存的快照重建电脑，**非常近期的改动可能丢失**。
- 尽可能等进行中的工作结束再做恢复。
- **App 更新与电脑更新是两回事**：更新桌面 App 不会重置云电脑。

![恢复顺序](../images/c13-recovery-order.png)

安全文档补充了数据保留的几个事实：每个成员的电脑在持久盘上保存本地文件、浏览器会话和浏览器内保存的数据；空闲电脑会自动休眠，**休眠不是删除**；系统镜像过旧的电脑会在新镜像上重建并保留成员文件；成员重置会保留已同步的持久数据，近期未同步的工作可能丢失。【官方·Security】

社区记录：Reset 卡在 "Cleaning up" 或 50% 时，多半后台已完成或服务端状态异常，**别反复点 Reset**，彻底退出再开、用 Recover。【社区·awesome-grok-bot，待核实】

## 13.9 走你自己的网络（Route egress）

Flavio 记录：自 2026-09-22 起，可以在桌面 App 的 **Settings → Computer** 打开 **Route egress through this desktop**，让云电脑的网页流量经由这台桌面出网——网站看到的是你桌面的 IP，Bot 也能访问这台桌面能访问的网络（比如局域网里的 staging 服务器）。【社区·Flavio，引用其所见的设置文档】

官方 Security 文档也提到"成员可以通过自己的桌面路由流量，以使用其网络和 IP 地址"，Enterprise 团队还可以用 Team Setup 在每台团队电脑上安装自己的网络客户端（如 Tailscale、Cloudflare Tunnel）。【官方·Security】

需要想清楚的代价（Flavio）：

- 你的 Bot 共享电脑，所以**任何一个 Bot 浏览的内容都会从你的 IP 发出**；
- 你桌面能访问的局域网资源，它们也都能访问；
- 只为需要的工作打开，做完就关；Enterprise 管理员可以为整个团队关闭这个设置。

这与"本机电脑访问"不是一回事：Bot 仍然在云电脑上工作，只是网页流量经过你的桌面。

![社区实录：用户说"已经登录了"，Bot 先核实登录是否真正生效，发现 Grok Build 尚未授权，便用已登录的浏览器重走授权并截图确认 "Connection successful"](../images/sourced/s-awesome-01-grok-build-auth.png)

*截图 13-4　社区实录：用户说"已经登录了"，Bot 先核实登录是否真正生效，发现 Grok Build 尚未授权，便用已登录的浏览器重走授权并截图确认 "Connection successful"（来源：RongleCat/awesome-grok-bot 仓库 assets/article/handover-case（https://github.com/RongleCat/awesome-grok-bot，CC0 1.0））*


## 13.10 你的本机电脑是分开的

Grok Bot 云电脑与你面前的 Mac / Windows 电脑是分开的。**只有当该能力被启用、并且你按本机策略批准时**，Bot 才会在你的本机上运行命令。【官方·Computer and apps】

设置位置：**Settings → General → Bot → Execution on Local Computer**，可选 **Ask every time**（默认）、**Always allow**、**Never allow**；账号注册了电脑后，这个选择会移到 **Settings → Computer → Computers**，每台电脑有自己的 **Execution on this computer** 设置。官方建议：**除非 Bot 有明确理由处理你的本地文件，否则用 Never allow**。【官方·Approvals】

安全文档进一步说明，本机执行可以运行命令、读取文件，并在云电脑与本机之间移动文件；默认按命令逐条审批，审批卡会显示**确切的命令**；本机执行与 Auto Review 是两套控制——Auto Review 管的是云电脑里的工作。【官方·Security】

> 来源冲突：橙皮书 × Awesome 手册的 FAQ 写"你的本地设备不会被控制……想让它触达本地资源，是你主动经 Tailscale 这类工具开的反向通道"。这与官方文档存在差异：官方已提供"本机执行"能力（默认每次询问）。本书以官方为准。

## 13.11 本章检查清单

- [ ] 我清楚：放进云电脑的任何凭证与文件，账号下所有 Bot 都能用。
- [ ] 能用连接器的服务都用连接器；只读起步。
- [ ] 需要密码/2FA/CAPTCHA 时由我接管；密钥只走安全请求。
- [ ] 持久产物放 `/workspace/<项目>/`，最终结果落到真正的记录系统。
- [ ] 遇到故障按 Retry → 重启 → Recover → Update → Reset 的顺序处理。
- [ ] 本机执行保持 Ask every time 或 Never allow；Route egress 用完即关。

---

### 参考来源

- Use the computer and apps：https://docs.x.ai/grok-bot/computer-and-apps
- Troubleshooting：https://docs.x.ai/grok-bot/troubleshooting
- Approvals, security, and privacy：https://docs.x.ai/grok-bot/approvals-security-and-privacy
- Grok Bot security：https://docs.x.ai/grok-bot/security
- Flavio Copes：https://flaviocopes.com/grok-bot/
- DataCamp：https://www.datacamp.com/tutorial/grok-bot-tutorial
- electrify.tw：https://electrify.tw/what-is-grok-bot/
- 橙皮书 × Awesome 手册：https://grokbot.aihuangshu.com/
- awesome-grok-bot：https://github.com/RongleCat/awesome-grok-bot
