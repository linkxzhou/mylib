"""Insert principle boxes and sourced screenshots (with credits) into Part 2 chapters. Idempotent via marker."""
import re,glob,os
CH='chapters'
BOX={
10:"第 1 章（同事而非聊天框，1.2 五个特征）、第 3 章（always-on 的三个部分）、第 9 章 9.6（原则 → Grok Bot 总表）",
11:"第 2 章（harness：模型 + 工具 + 循环）、第 6 章 6.3（示范一次再沉淀）、第 7 章 7.4（不可撤销动作先审批）",
12:"第 3 章 3.8（新消息的处理规则）、第 4 章 4.1（只有一个和你说话的工具，富展示放客户端）、第 8 章 8.7（群聊是涌现用法）",
13:"第 2 章 2.6（一切皆电脑）、第 3 章 3.3–3.5（Agent 的电脑可以独立重建）、第 4 章 4.3–4.4（能力阶梯与电脑阅读顺序）",
14:"第 5 章 5.2（一个主 Agent，许多帮手）、第 5 章 5.6（记忆分层）、第 8 章 8.7（从一个同事到一个团队）",
15:"第 6 章 6.2–6.3（Skill 是写给 Agent 的操作手册；示范一次再沉淀）、第 2 章 2.5（知道的东西都在文件里）",
16:"第 6 章 6.4–6.5（Routine 排班与触发器）、第 3 章 3.1–3.2（睡眠、唤醒与路由）、第 1 章 1.2（知道何时安静）",
17:"第 4 章 4.1（send_to_user 与富展示）、第 5 章 5.4（长输出写文件，主上下文只收结论）",
18:"第 7 章全章（五道防线：隔离、自动审查、不可信输入、草稿审批、机密通道）",
19:"第 1 章 1.3（\"bot\" 之所以成立，是因为大家都在发消息）、第 3 章 3.2（什么会唤醒它）、第 4 章 4.1（瘦客户端）",
20:"第 9 章（十条设计原则与参考架构）；每道菜的\"依据\"即其对应的模式来源",
21:"第 3 章 3.5–3.7（服务器上的 loop、持久化工作流与可重建的电脑）、第 8 章 8.3（产品变化快：\"把产品删掉\"）",
22:"第 8 章 8.3–8.6（为下一代模型而建；新的基础件与生态）",
}
X='x.ai/bot 产品页（https://x.ai/bot），截图取自 xianyu110/grokbot 仓库 docs/assets/09-product-page.png，本书裁切；版权归 xAI'
FL='Flavio Copes《Grok Bot》实机教程（https://flaviocopes.com/grok-bot/）；版权归原作者'
DC='DataCamp 教程（Khalid Abdelaty，https://www.datacamp.com/tutorial/grok-bot-tutorial，原注 "Image by Author"），经 xianyu110/grokbot 仓库转引；版权归原作者'
AW='RongleCat/awesome-grok-bot 仓库 assets/article/handover-case（https://github.com/RongleCat/awesome-grok-bot，CC0 1.0）'
DOC=lambda p:f'官方文档 {p} 页面截图，取自 xianyu110/grokbot 仓库 docs/assets；版权归 xAI'
IMG={
10:[('10.1','s-xai-bot-hero.jpg','x.ai/bot 产品页首屏："Meet Grok Bot"，左侧是多个有名字的 Bot 列表',X),
    ('10.1','s-xai-grokbot-og.jpg','Grok Bot 官方发布图','x.ai 新闻页 Introducing Grok Bot 的分享图（https://x.ai/images/news/introducing-grok-bot-og-2.png）；版权归 xAI'),
    ('10.2','s-xai-bot-features.jpg','产品页"Work with many Bots at once"功能区',X),
    ('10.3','s-appstore-screens.jpg','App Store 官方截图五联：一队 always-on agent、同时与多个 Bot 协作、登录你的工具、到处可用、带着完成的工作回来','Apple App Store 上 Grok Bot 的官方截图（https://apps.apple.com/us/app/grok-bot/id6794501026），本书拼版；版权归 xAI'),
    ('10.4','s-flavio-product-page.jpg','Flavio 实测时的产品页与下载入口',FL),
    ('10.8','s-docs-overview.png','官方文档 Overview 页',DOC('Overview（https://docs.x.ai/grok-bot/overview）'))],
11:[('11.1','s-docs-get-started.png','官方文档 Get started 页',DOC('Get started')),
    ('11.2','s-flavio-macos-installer.jpg','macOS 安装器：把 Grok Bot.app 拖进 Applications',FL),
    ('11.3','s-flavio-sign-in-screen.jpg','桌面端登录屏："Your team of always-on Bots that you can give real work to."',FL),
    ('11.3','s-flavio-account-authorization.jpg','浏览器中的账号授权确认页（Sign in to Grok Bot）',FL),
    ('11.4','s-datacamp-app.png','首次进入后的桌面主界面',DC),
    ('11.5','s-flavio-create-first-bot.jpg','"Create your first Bot"：选头像、颜色、名字，下方有建议模板',FL)],
13:[('13.2','s-datacamp-agent-computer.png','打开 Bot 的电脑：在共享桌面里观看浏览器操作',DC),
    ('13.5','s-flavio-plugins.jpg','Plugins 面板：按类别浏览并 Add 连接器',FL),
    ('13.5','s-docs-computer-apps.png','官方文档 Computer and apps 页',DOC('Computer and apps')),
    ('13.9','s-awesome-01-grok-build-auth.png','社区实录：Bot 在对话中请求完成某个工具的授权登录',AW)],
14:[('14.1','s-flavio-blog-pulse-role.jpg','为 Bot 写职责描述（Flavio 的 "Blog Pulse" 每日审阅 Bot）',FL),
    ('14.1','s-docs-bots.png','官方文档 Create and manage Bots 页："Give each Bot a clear job"',DOC('Bots')),
    ('14.5','s-flavio-primary-bot.jpg','"Introducing Primary Bot" 提示框',FL),
    ('14.6','s-awesome-02-handover.png','社区实录：把一个仓库的维护工作交接给 Bot，Bot 先复述现状再确认下一步',AW)],
15:[('15.3','s-docs-skills-routines.png','官方文档 Skills and routines 页',DOC('Skills and routines')),
    ('15.6','s-awesome-03-keys-and-meetup.png','反面教材（社区实录）：Bot 自行保存令牌并直接推送到 main 分支——这正是第 7 章和第 18 章建议用审批与最小权限防止的情形',AW)],
16:[('16.2','s-flavio-daily-routine.jpg','在对话旁的 Routine 面板里设置每日运行',FL),
    ('16.4','s-datacamp-routine.png','DataCamp 教程中的 Routine 配置与运行结果',DC)],
17:[('17.3','s-flavio-blog-pulse-first-run.jpg','首次手动运行：Bot 列出它检查了什么、哪些数据源读不到',FL),
    ('17.4','s-flavio-blog-pulse-morning-report.jpg','交付物：一份结构化的晨报（Blog Pulse）',FL),
    ('17.8','s-flavio-update-old-posts-bot.jpg','另一个 Bot（Update old posts）的工作记录与可审阅的结果',FL)],
18:[('18.1','s-docs-approvals-security.png','官方文档 Approvals, security, and privacy 页："Set a boundary in the request"',DOC('Approvals, security, and privacy')),
    ('18.3','s-awesome-04-small-site-promo.png','社区实录：对话中出现 Auto Review 的 "Always allowed" 规则提示——放宽前请读 18.3 的建议',AW)],
20:[('通用做法','s-docs-use-cases.png','官方文档 Use cases 页',DOC('Use cases'))],
21:[('21.1','s-docs-troubleshooting.png','官方文档 Troubleshooting 页："Sign-in does not complete"',DOC('Troubleshooting'))],
}
def insert_end_of_section(text,prefix,block):
    lines=text.split('\n')
    idx=None
    for i,l in enumerate(lines):
        if re.match(r'^## '+re.escape(prefix),l): idx=i;break
    assert idx is not None,prefix
    j=idx+1
    in_code=False
    while j<len(lines):
        if lines[j].startswith('```'): in_code=not in_code
        if not in_code and re.match(r'^## ',lines[j]): break
        j+=1
    while j>idx+1 and lines[j-1].strip() in ('','---'): j-=1
    lines[j:j]=['',block]
    return '\n'.join(lines)
total=0
for f in sorted(glob.glob(f'{CH}/1*.md')+glob.glob(f'{CH}/2*.md')):
    n=int(os.path.basename(f)[:2]); t=open(f).read()
    if '<!--p2enrich-->' in t: continue
    k=0
    for sec,img,cap,src in IMG.get(n,[]):
        k+=1;total+=1
        assert os.path.exists(f'images/sourced/{img}'),img
        t=insert_end_of_section(t,sec,f'![{cap}](../images/sourced/{img})\n\n*截图 {n}-{k}　{cap}（来源：{src}）*\n')
    if n in BOX:
        t=re.sub(r'^(# .*\n)',lambda m:m.group(1)+f'\n<!--p2enrich-->\n> **对应原理（上篇）**：{BOX[n]}\n',t,count=1)
    open(f,'w').write(t)
print('inserted',total)
