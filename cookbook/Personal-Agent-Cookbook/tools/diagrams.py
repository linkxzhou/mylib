#!/usr/bin/env python3
"""Generate original diagrams for the book with Graphviz (dot). Output: ../images/*.png"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from theme import render, Y, G, R, B, P, SLEEP, NOTE, PLAIN, CL_INK, CL_TEAL, CL_DASH, CL_WARM, CL_ALERT

render("c10-product-family", '''
label="图 10-1  Grok 产品家族里的三种形态（据官方与社区资料整理）"; labelloc=t;
rankdir=LR;
chat [label="Grok 聊天\\n问答 · 搜索 · 生成\\n结果 = 一段回答", fillcolor="#EEEAE2"];
build [label="Grok Build\\n终端里的编码 Agent\\n结果 = 代码改动", fillcolor="#EEEAE2"];
bot [label="Grok Bot\\n有名字的 AI 队友 + 云端电脑\\n结果 = 在你的工具里做完的活", fillcolor="#E4F2EE", color="#1E7A6B", penwidth=2.2];
you [label="你", shape=circle, fillcolor="#F3EEE4", color="#6B5C45"];
you -> chat [label="提问"];
you -> build [label="写代码"];
you -> bot [label="派活 / 审批"];
bot -> build [label="编码可交接给\\nCursor / Cloud Agent", style=dashed];
''')

render("c10-architecture", '''
label="图 10-2  Grok Bot 运行模型：多个 Bot 共享一台账号级云端电脑"; labelloc=t;
compound=true; newrank=true; nodesep=0.5; ranksep=0.65;
user [label="你（桌面 / 手机 / X 上 @bot）", fillcolor="#F3EEE4", color="#6B5C45"];
subgraph cluster_bots { label="你的 Bot 名单（各自有名字、职责、对话、记忆）"; style="rounded,dashed"; color="#5A6A78";
  b1 [label="Bot A\\n幕僚长", group=a]; b2 [label="Bot B\\n研究", group=b]; b3 [label="Bot C\\n工程复现", group=c];
  {rank=same; b1 -> b2 -> b3 [style=invis, weight=100];}
}
subgraph cluster_pc { label="一台持久云端电脑（属于账号，不属于某个 Bot）"; style="rounded,filled"; fillcolor="#E4F2EE"; color="#1E7A6B";
  s1 [label="屏幕 A", fillcolor="#FFFCF8", group=a]; s2 [label="屏幕 B", fillcolor="#FFFCF8", group=b]; s3 [label="屏幕 C", fillcolor="#FFFCF8", group=c];
  {rank=same; s1 -> s2 -> s3 [style=invis, weight=100];}
  shared [label="共享：浏览器 Cookie / 登录态 · /workspace 文件 · 终端凭证", fillcolor="#B7D6CF", color="#1E7A6B"];
}
conn [label="连接器 / 插件（账号级）\\n结构化访问 Gmail、GitHub、Slack…", fillcolor="#EEEAE2", color="#2F4150"];
local [label="你的本机电脑（可选）\\n默认 Ask every time", fillcolor="#F1E8E3", color="#7A5348"];
user -> b1; user -> b2; user -> b3;
b1 -> s1; b2 -> s2; b3 -> s3;
s1 -> shared [style=dotted, arrowhead=none]; s2 -> shared [style=dotted, arrowhead=none]; s3 -> shared [style=dotted, arrowhead=none];
b3 -> conn [ltail=cluster_bots, label="优先", constraint=false];
shared -> local [label="需开启并审批", style=dashed];
''')

render("c11-onboarding", '''
label="图 11-1  从安装到第一个结果（官方 Get started 流程）"; labelloc=t;
rankdir=LR;
a [label="① 下载桌面端\\nmacOS / Windows / Linux"]; b [label="② Sign in with Cursor\\n浏览器完成认证"];
c [label="隐私检查\\nLegacy Privacy Mode\\n需先改设置", shape=diamond, fillcolor="#F1E8E3", color="#7A5348"];
d [label="③ 首次引导\\n后台准备云电脑"]; e [label="④ Meet a future teammate\\n选建议或 Create your own"];
f [label="⑤ 第一个任务\\n五要素写清楚"]; g [label="⑥ 审阅结果\\n点名长期偏好"]; h [label="Skill / Routine\\n（稳定之后）", fillcolor="#E4F2EE"];
a->b->c; c->d [label="通过"]; d->e->f->g->h;
''')

render("c11-five-elements", '''
label="图 11-2  一个好请求的五要素"; labelloc=t;
rankdir=LR;
task [label="一条任务消息", shape=ellipse, fillcolor="#F3EEE4", color="#6B5C45"];
o [label="Outcome\\n要完成什么"]; s [label="Sources\\n用哪些应用 / 网站 / 文件"]; c [label="Constraints\\n不许做什么、先问什么"];
d [label="Deliverable\\n交付什么格式"]; r [label="Review point\\n在哪里停下等你"];
task -> {o s c d r};
''')

render("c12-group-chat", '''
label="图 12-1  群聊里的分工与交接（示意）"; labelloc=t;
you [label="你：描述共同目标\\n并指定下一步负责人", fillcolor="#F3EEE4", color="#6B5C45"];
subgraph cluster_g { label="群聊（2–6 个 Bot）"; style="rounded,filled"; fillcolor="#EEEAE2"; color="#2F4150";
 r [label="@Researcher\\n收集资料、每条带链接"]; w [label="@Writer\\n写成发布草稿"]; v [label="@Reviewer\\n对照来源，只列阻塞问题"];
}
dm [label="私聊交接（图片等富内容）\\n群内 Bot 交接消息目前仅文本", fillcolor="#F3EEE4", color="#6B5C45"];
out [label="草稿（不发布）", fillcolor="#E4F2EE", color="#1E7A6B"];
you -> r; r -> w [label="交接"]; w -> v [label="交接"]; v -> out; w -> dm [style=dashed]; dm -> v [style=dashed];
note [label="审批卡、密钥/登录请求、邮件与 Slack 草稿\\n不会出现在群聊里", shape=note, fillcolor="#F1EEE6", color="#5A6A78"];
''')

render("c13-access-ladder", '''
label="图 13-1  接入应用的优先顺序（Flavio Copes 建议的默认顺序）"; labelloc=t;
rankdir=LR;
p [label="① 连接器 / 插件\\n结构化、稳定、通常更省用量", fillcolor="#E4F2EE", color="#1E7A6B"];
a [label="② 官方 API / CLI\\n可重复、可校验、易记录"];
b [label="③ 云端浏览器\\n无接口或天然可视的流程"];
l [label="④ 本机电脑\\n仅当数据只在本机", fillcolor="#F1E8E3", color="#7A5348"];
p -> a -> b -> l [label="退而求其次"];
''')

render("c13-recovery-order", '''
label="图 13-2  云电脑出问题时：从破坏性最小的一步开始"; labelloc=t;
rankdir=LR;
r1 [label="Retry / 重开对话"]; r2 [label="重启 App"]; r3 [label="Recover computer\\n（仅在错误态出现）"];
r4 [label="Settings → Computer\\nUpdate Bot's Computer"]; r5 [label="Reset Bot's Computer\\n最后手段：可能丢未同步工作", fillcolor="#F1E8E3", color="#7A5348"];
r1 -> r2 -> r3 -> r4 -> r5;
keep [label="Recover / Update：保留持久文件与登录", shape=note, fillcolor="#E4F2EE", color="#1E7A6B"];
r3 -> keep [style=dotted, arrowhead=none]; r4 -> keep [style=dotted, arrowhead=none];
''')

render("c14-bot-roster", '''
label="图 14-1  从一个 Bot 长成一支小队（示意）"; labelloc=t;
you [label="你", shape=circle, fillcolor="#F3EEE4", color="#6B5C45"];
cos [label="Primary / 幕僚长 Bot\\n接日常请求、分派、追踪", fillcolor="#E4F2EE", color="#1E7A6B", penwidth=2];
i [label="收件箱分拣"]; rsch [label="研究侦察"]; eng [label="工程复现"]; rep [label="周报 / 幻灯片"];
you -> cos [label="一个入口"];
cos -> i; cos -> rsch; cos -> eng; cos -> rep;
rsch -> rep [label="/workspace 文件交接", style=dashed];
eng -> cloud [style=dashed];
cloud [label="Cursor Cloud Agent\\n（编码内循环）", fillcolor="#EEEAE2", color="#2F4150"];
warn [label="同一账号下所有 Bot 共享一台电脑\\n分 Bot ≠ 安全隔离", shape=note, fillcolor="#F1E8E3", color="#7A5348"];
''')

render("c14-context-layers", '''
label="图 14-2  信息放在哪一层？"; labelloc=t;
rankdir=LR;
prof [label="Bot 描述（Profile）\\n长期不变的规则\\n例：未经批准绝不外发"];
msg [label="消息\\n本次任务\\n例：给这 12 个账户写草稿"];
skill [label="Skill\\n怎么做\\n步骤 · 校验 · 输出 · 审批点"];
rout [label="Routine\\n何时做\\n日程 / 事件 · 归属 Bot"];
file [label="/workspace 文件 / 源系统\\n会变的事实\\n例：learner-profile.md", fillcolor="#E4F2EE", color="#1E7A6B"];
mem [label="记忆\\n稳定偏好与摘要\\n不是权威数据源", fillcolor="#F3EEE4", color="#6B5C45"];
prof -> msg [style=invis]; msg -> skill [style=invis]; skill -> rout [style=invis];
file -> mem [style=invis];
''')

render("c15-skill-anatomy", '''
label="图 15-1  一份好 Skill 写清的六件事（官方）"; labelloc=t;
s [label="Skill", shape=doublecircle, fillcolor="#E4F2EE", color="#1E7A6B"];
a [label="1 何时使用"]; b [label="2 需要的输入与权限"]; c [label="3 工作顺序"];
d [label="4 如何校验结果"]; e [label="5 返回什么"]; f [label="6 什么必须审批", fillcolor="#F1E8E3", color="#7A5348"];
s -- {a b c d e f};
''', kind="graph")

render("c15-teach-a-task", '''
label="图 15-2  Teach a task：示范 → 草稿 Skill → 补规则 → 换输入测试"; labelloc=t;
rankdir=LR;
a [label="一对一对话\\n打开电脑视图"]; b [label="Teach a task\\n先说明要演示的结果"];
c [label="做一遍\\n≤10 分钟，只录屏幕不录麦"]; d [label="停止录制\\n得到 Skill 草稿"];
e [label="补充：判断规则\\n失败处理 · 审批边界", fillcolor="#F3EEE4", color="#6B5C45"]; f [label="安全样例测试\\n再考虑排程", fillcolor="#E4F2EE", color="#1E7A6B"];
a->b->c->d->e->f;
''')

render("c16-routine-lifecycle", '''
label="图 16-1  从一次性任务到可信 Routine 的生命周期"; labelloc=t;
rankdir=LR;
t1 [label="一次性任务\\n盯着跑完"]; t2 [label="纠正流程\\n不只改结论"]; t3 [label="存为 Skill"];
t4 [label="换一组输入\\n再测 Skill"]; t5 [label="创建 Routine\\n归属·时区·缺数据策略"]; t6 [label="Test run\\n（会做真事）", fillcolor="#F3EEE4", color="#6B5C45"];
t7 [label="启用并观察\\n前几次人工核对", fillcolor="#E4F2EE", color="#1E7A6B"]; t8 [label="源变化 → 暂停 / 重测"];
t1->t2->t3->t4->t5->t6->t7->t8; t8 -> t6 [style=dashed, label="回归"];
''')

render("c16-schedule-vs-event", '''
label="图 16-2  定时触发 vs 事件触发"; labelloc=t;
subgraph cluster_a { label="定时（Schedule）"; style=rounded; color="#2F4150";
 a1 [label="每个工作日 8:00"]; a2 [label="运行 Skill"]; a3 [label="无变化也会醒来\\n每次都消耗用量", fillcolor="#F3EEE4", color="#6B5C45"]; a1->a2->a3; }
subgraph cluster_b { label="事件（Cursor 账号集成：Slack / GitHub 等）"; style=rounded; color="#2F4150";
 b1 [label="窄匹配规则\\n#频道 + 关键词"]; b2 [label="运行 Skill"]; b3 [label="只在有事时运行\\n避免“每条新消息”", fillcolor="#E4F2EE", color="#1E7A6B"]; b1->b2->b3; }
''')

render("c17-reviewable-result", '''
label="图 17-1  可审查交付物的五段结构"; labelloc=t;
rankdir=LR;
r [label="交付物", shape=folder, fillcolor="#E4F2EE", color="#1E7A6B"];
a [label="1 源系统里查到的事实"]; b [label="2 假设 / 推断"]; c [label="3 已完成的动作"];
d [label="4 等待审批的动作", fillcolor="#F3EEE4", color="#6B5C45"]; e [label="5 未决问题"];
r -> {a b c d e};
ev [label="证据：源链接 · 截图 · 带时区的时间戳\\n输入输出文件名 · 动作日志 · 无法核实清单", shape=note, fillcolor="#F1EEE6", color="#5A6A78"];
''')

render("c18-approval-flow", '''
label="图 18-1  一个动作的审批路径（据官方 Approvals 与 Security 文档整理）"; labelloc=t;
nodesep=0.5; ranksep=0.55; splines=true;
act [label="Bot 拟执行动作\\nshell / 插件调用 / 电脑操作 / 改 Routine / 委派"];
ar [label="Auto Review\\n（独立审查模型）", shape=diamond, fillcolor="#EEEAE2", color="#2F4150", width=2.6, height=1.0];
ask [label="命中 Ask first\\n（与 Allow 同时命中时 Ask first 优先）"];
allow [label="命中 Allow automatically\\n且审查未发现其他理由"];
card [label="审批卡：目标 · 范围 · 参数", fillcolor="#F3EEE4", color="#6B5C45"];
run [label="执行", fillcolor="#E4F2EE", color="#1E7A6B"];
deny [label="Deny：拦下", fillcolor="#F1E8E3", color="#7A5348"];
exp [label="无人值守发起（Routine/触发器/其他 Bot）\\n约 10 分钟未处理 → Expired，不执行", fillcolor="#F1E8E3", color="#7A5348"];
act -> ar;
ar -> allow [label="放行"];
ar -> ask [label="需停"];
ar -> deny [label="拒绝"];
ask -> card;
allow -> run;
card -> run [label="Allow once"];
card -> run [label="Always allow\\n(保存规则)"];
card -> deny [label="Deny"];
card -> exp [style=dashed];
{rank=same; allow; ask;}
{rank=same; run; exp; deny;}
''')

render("c18-defense-layers", '''
label="图 18-2  纵深防御：不要只依赖某一层"; labelloc=t;
node [shape=box, width=6.5];
l1 [label="请求里的边界（最强的一层）：写明可改什么、在哪停", fillcolor="#E4F2EE"];
l2 [label="Bot 描述里的长期禁令 + 窄 Ask first 规则", fillcolor="#E4F2EE"];
l3 [label="Auto Review（基于模型，不审查所有副作用，如记忆写入）", fillcolor="#E4F2EE"];
l4 [label="逐动作审批卡 · 密码/2FA 由你接管 · Secret request", fillcolor="#FFFCF8"];
l5 [label="最小权限：少连工具、先只读、专用服务账号", fillcolor="#FFFCF8"];
l6 [label="Enterprise：网络策略 / Action Recording / 审计日志；用户间严格隔离", fillcolor="#FFFCF8"];
l1 -> l2 -> l3 -> l4 -> l5 -> l6 [arrowhead=none];
''')

render("c19-tag-on-x", '''
label="图 19-1  在 X 上 tag @bot 的数据流"; labelloc=t;
rankdir=LR;
post [label="你在 X 发帖 / 回复\\n“@bot 总结这串讨论…”", fillcolor="#F3EEE4", color="#6B5C45"];
chk [label="条件检查\\nX 已连 Grok 账号 · 有自己的 Bot\\n地区可用 · 无视频/GIF · 未同时 tag @grok", shape=diamond, fillcolor="#EEEAE2", color="#2F4150"];
reply [label="@bot 公开短回复\\n确认已转交"]; main [label="你的主 Bot\\n在云电脑上执行", fillcolor="#E4F2EE", color="#1E7A6B"];
app [label="结果留在 Grok Bot App 对话中", fillcolor="#E4F2EE", color="#1E7A6B"];
quiet [label="@bot 保持沉默\\n= 请求没送达", fillcolor="#F1E8E3", color="#7A5348"];
post -> chk; chk -> reply [label="通过"]; chk -> main [label="通过"]; main -> app; chk -> quiet [label="不满足"];
''')

render("c19-devices", '''
label="图 19-2  桌面端与移动端分工（据官方 Mobile 文档）"; labelloc=t;
rankdir=LR;
cloud [label="同一组 Bot / 对话 / Routine / 连接器\\n同一台云电脑", shape=cylinder, fillcolor="#E4F2EE", color="#1E7A6B"];
desk [label="桌面端\\n编辑与 Test run Routine\\nTeach a task · 完整设置"];
mob [label="手机 / iPad\\n派活 · 口述 · 语音聊天\\n审批 · 接管 · 暂停/恢复 Routine"];
desk -> cloud [dir=both]; mob -> cloud [dir=both];
''')

render("c20-recipe-map", '''
label="图 20-1  本书菜谱地图（按“风险 × 自动化程度”排列）"; labelloc=t;
rankdir=LR;
subgraph cluster_r { label="只读 · 出报告"; style=rounded; color="#1E7A6B";
 r1 [label="R01 研究简报"]; r2 [label="R02 每日 AI 新闻"]; r3 [label="R03 X 话题雷达"]; r4 [label="R04 竞品/文档变更监控"]; r5 [label="R05 GitHub 仓库日报"]; }
subgraph cluster_d { label="出草稿 · 等你点头"; style=rounded; color="#6B5C45";
 d1 [label="R06 收件箱分拣"]; d2 [label="R07 会议纪要跟进"]; d3 [label="R08 周报与幻灯片"]; d4 [label="R09 报销对账"]; d5 [label="R10 订阅断舍离"]; }
subgraph cluster_e { label="工程类"; style=rounded; color="#2F4150";
 e1 [label="R11 Bug 复现包"]; e2 [label="R12 Issue 分诊"]; e3 [label="R13 外循环 → Cloud Agent PR"]; e4 [label="R14 线上性能调查"]; e5 [label="R15 依赖/版本巡检"]; }
subgraph cluster_t { label="团队与运营"; style=rounded; color="#2F4150";
 t1 [label="R16 幕僚长日报"]; t2 [label="R17 多 Bot 写作流水线"]; t3 [label="R18 学习计划 Scout"]; t4 [label="R19 安全官周审计"]; t5 [label="R20 博客/站点巡检"]; }
r1 -> d1 [style=invis]; d1 -> e1 [style=invis]; e1 -> t1 [style=invis];
''')

render("c21-troubleshoot", '''
label="图 21-1  排障速查决策树"; labelloc=t;
rankdir=LR; nodesep=0.35; ranksep=0.9;
q [label="哪里不对？", shape=diamond, fillcolor="#F3EEE4", color="#6B5C45", width=1.6, height=0.9];
s1 [label="登不上\\n保持 App 打开；浏览器确认成功\\n手动切回；查资格 / Legacy Privacy Mode", width=4.4];
s2 [label="电脑一直 Starting / 不可达\\n等待 · Retry · 重启 · Recover · Update\\n最后才 Reset", width=4.4];
s3 [label="Bot 卡住\\n看电脑视图：登录 / 验证码 / 审批 / 密钥？\\n短指令纠偏 · “Stop now”", width=4.4];
s4 [label="插件认证失败\\nConnect apps → Your plugins\\n重新认证 · 必要时删除重连", width=4.4];
s5 [label="Routine 没跑\\n是否启用 · 时区 · 归属 Bot\\n插件认证 · 源可达 · 用量", width=4.4];
s6 [label="@bot 不回复\\n地区 · 视频/GIF · 同时 tag @grok\\n账号未链接 / 用量耗尽", width=4.4];
q -> s1; q -> s2; q -> s3; q -> s4; q -> s5; q -> s6;
{rank=same; s1; s2; s3; s4; s5; s6;}
''')
print("done")
