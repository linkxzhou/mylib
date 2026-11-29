#!/usr/bin/env python3
"""Original diagrams for Part 1 (personal / always-on agent principles) + Grok Bot overview. Graphviz."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from theme import render, Y, G, R, B, P, SLEEP, NOTE, PLAIN, CL_INK, CL_TEAL, CL_DASH, CL_WARM, CL_ALERT

render("c01-four-eras", f'''
label="图 1-1  开发者与 AI 协作的四个时代"; labelloc=t; rankdir=LR;
e1 [label="① 复制粘贴\\n从聊天窗口拷代码\\n到编辑器"];
e2 [label="② 终端里的 Agent\\n能改文件、跑命令\\n简单的 harness"];
e3 [label="③ 专用应用与并行\\n多个 Agent、上云\\n人审每条命令 = 瓶颈", {Y}];
e4 [label="④ Always-on Agent\\n自己的电脑 · 自己的记忆\\n在工作中学技能\\n你睡觉它还在干", {B}];
e1 -> e2 -> e3 -> e4;
h [label="人在循环中的位置：\\n逐条批准 → 随时“引导”(steer)\\n+ 自动审查(auto review)", shape=note, {G}];
e4 -> h [style=dashed, arrowhead=none];
''')

render("c01-chat-vs-colleague", f'''
label="图 1-2  聊天框 vs 同事：always-on agent 的“存在方式”变了"; labelloc=t; rankdir=LR; nodesep=0.3;
subgraph cluster_a {{ label="有问必答的聊天框 / 终端 harness"; style="rounded,dashed"; color="#5A6A78";
  a1 [label="只在你发消息时运行"]; a2 [label="每条消息都立刻回复"]; a3 [label="合上电脑进程就停"]; a4 [label="只被你的输入唤醒"]; a5 [label="会话结束，上下文即丢"];
}}
subgraph cluster_b {{ label="Always-on 同事"; style="rounded,filled"; fillcolor="#EEEAE2"; color="#1E7A6B";
  b1 [label="跑在服务器上，可重启、崩溃后恢复", fillcolor="#FFFCF8"]; b2 [label="知道何时该安静，只报重要进展", fillcolor="#FFFCF8"]; b3 [label="有自己的云端 Linux 电脑", fillcolor="#FFFCF8"]; b4 [label="Slack、邮件、会议、定时任务都能唤醒", fillcolor="#FFFCF8"]; b5 [label="积累记忆，任务可持续数周乃至数月（目标）", fillcolor="#FFFCF8"];
}}
a1 -> b1 [style=invis]; a2 -> b2 [style=invis]; a3 -> b3 [style=invis]; a4 -> b4 [style=invis]; a5 -> b5 [style=invis];
''')

render("c02-agent-loop", f'''
label="图 2-1  最小 agent loop：模型 + 工具 + 循环（本书示意）"; labelloc=t;
ranksep=0.6; nodesep=0.75;
u [label="用户消息 / 触发事件", {Y}];
ctx [label="组装上下文\\n系统提示 · 工具清单 · 历史 · 记忆"];
m [label="模型推理", {B}];
d [label="要调用工具吗？", shape=diamond, fillcolor="#FFFCF8"];
t [label="执行工具\\nread / write / edit / bash …", {G}];
r [label="把工具结果\\n追加进上下文"];
out [label="回复用户 / 结束本轮", {P}];
u -> ctx -> m -> d;
d -> t [label="是"];
d -> out [label="否"];
t -> r;
r -> m [label="循环"];
{{rank=same; t; out;}}
''')

render("c02-six-capabilities", f'''
label="图 2-2  让 always-on agent 成为可能的六个模型能力"; labelloc=t;
ranksep=0.7; nodesep=0.45;
c [label="一切皆电脑\\nEverything is computer", shape=ellipse, {B}, fontsize=16, width=3.6];
k1 [label="① 长时间遵循指令\\n配合压缩可跑数小时/数天"];
k2 [label="② 交给子智能体\\n新鲜上下文 ≈ 无限上下文"];
k3 [label="③ 工具调用可靠\\n幻觉“基本不再被讨论”*"];
k4 [label="④ 强工具：shell、文件、\\n整台 Linux 电脑、computer use"];
k5 [label="⑤ 信息存进文件\\n模型擅长用命令检索"];
k6 [label="⑥ 演示一次\\n→ skill / 记忆 / routine"];
{{rank=same; k1; k2; k3; k4; k5; k6;}}
c -> k1; c -> k2; c -> k3; c -> k4; c -> k5; c -> k6;
note [label="* 这是一种判断，并非已证实的结论", shape=plaintext, fontsize=11, fillcolor="#F6F3EC"];
k3 -> note [style=invis];
''')

render("c03-sleep-wake", f'''
label="图 3-1  “永远在线”其实是“随叫随到”：睡眠与唤醒（† 更具体的细节待核实）"; labelloc=t; rankdir=LR;
nodesep=0.45; ranksep=0.65;
s0 [label="服务器 Agent：睡眠\\n电脑：睡眠", fillcolor="#E8E4DC", color="#6B7380"];
w [label="消息 / 触发器到达", {Y}];
s1 [label="加载该 Agent 全部状态\\n（对话、记忆、routine）\\n启动 agent loop", {B}];
q [label="需要浏览器\\n或点屏幕？", shape=diamond, fillcolor="#FFFCF8"];
s2 [label="需要时才启动电脑\\n（Firecracker VM，可快照）\\n† 快照原地恢复、登录态仍在", {G}];
s3 [label="用完后休眠：快照、停机\\n† 空闲几分钟、不在一轮中途\\n† 文件同步到云存储", fillcolor="#E8E4DC", color="#6B7380"];
db [label="数据库 / 云存储\\n持久化状态", shape=cylinder, {P}];
s0 -> w -> s1 -> q;
q -> s2 [label="是"];
q -> s3 [label="否，完成后"];
s2 -> s3 [label="完成后"];
s3 -> s0 [constraint=false];
s1 -> db [dir=both, style=dashed];
s3 -> db [style=dashed];
{{rank=same; s2; db;}}
''')

render("c03-three-parts", f'''
label="图 3-2  系统的三个部分：触发器 → 服务器 → 电脑"; labelloc=t; rankdir=TB; compound=true;
subgraph cluster_t {{ label="触发器（唤醒来源）"; style="rounded,dashed"; color="#6B5C45";
  t1 [label="你直接发消息", {Y}]; t2 [label="Slack / 邮件", {Y}]; t3 [label="会议 / 电话", {Y}]; t4 [label="Routine / 后台长任务完成", {Y}];
}}
router [label="Router\\n去重 · 放入对话\\n“要不要打扰用户？”", shape=hexagon, fillcolor="#FFFCF8"];
subgraph cluster_s {{ label="服务器（厚服务端）"; style="rounded,filled"; fillcolor="#EEEAE2"; color="#1E7A6B";
  queue [label="队列 / 持久化工作流", fillcolor="#FFFCF8"]; loop [label="Agent loop\\n模型在循环中调用工具", {B}]; store [label="数据库 / 存储", shape=cylinder, fillcolor="#FFFCF8"];
}}
subgraph cluster_c {{ label="电脑（云端 Linux · Firecracker VM，Bot 间共享）"; style="rounded,filled"; fillcolor="#E4F2EE"; color="#1E7A6B";
  f [label="文件", fillcolor="#FFFCF8"]; cmd [label="命令执行", fillcolor="#FFFCF8"]; chrome [label="Chrome 浏览器", fillcolor="#FFFCF8"]; vs [label="多块虚拟屏幕\\n（每个 Bot 一块）", fillcolor="#FFFCF8"];
}}
t1 -> router; t2 -> router; t3 -> router; t4 -> router;
router -> queue -> loop -> store;
loop -> cmd [lhead=cluster_c, label="工具调用"];
''')

render("c03-durable-vs-queue", f'''
label="图 3-3  任务队列 vs 持久化工作流（durable workflow）：崩溃之后从哪里继续？"; labelloc=t; rankdir=LR; nodesep=0.25;
subgraph cluster_q {{ label="普通任务队列"; style="rounded,dashed"; color="#7A5348";
  q1 [label="步骤 1 ✓"]; q2 [label="步骤 2 ✓"]; q3 [label="步骤 3 ✗ 基础设施故障", {R}]; qr [label="重启后：步骤 1、2、3 全部重放\\n（重复发邮件？重复下单？）", {R}];
  q1 -> q2 -> q3 -> qr;
}}
subgraph cluster_w {{ label="持久化工作流（如开源的 Temporal）"; style="rounded,filled"; fillcolor="#E4F2EE"; color="#1E7A6B";
  w1 [label="步骤 1 ✓", fillcolor="#FFFCF8"]; w2 [label="步骤 2 ✓", fillcolor="#FFFCF8"]; w3 [label="步骤 3 ✗ 故障", {R}]; wr [label="安全重试：直接从步骤 3 继续\\n子智能体也各自是持久化工作流", {G}];
  w1 -> w2 -> w3 -> wr;
}}
''')

render("c03-message-priority", f'''
label="图 3-4  新消息的处理规则：你的直接消息可以打断，其余排队、合并"; labelloc=t;
in [label="新消息到达", {Y}];
d [label="来源？", shape=diamond, fillcolor="#FFFCF8"];
a [label="你直接对自己的 Bot 说\\n“把那个活动日期改一下”", {B}];
b [label="群聊 / Slack 线程 /\\n后台 routine 消息"];
stop [label="立即停下当前 agent loop\\n你的消息优先于一切", {R}];
tail [label="排到队尾"]; batch [label="短时间内的 3–4 条\\n合并成一轮处理", {G}];
in -> d; d -> a [label="直接消息"]; d -> b [label="其他"]; a -> stop; b -> tail -> batch;
''')

render("c04-thin-client", f'''
label="图 4-1  薄客户端、厚服务端：客户端与服务器之间只有一个工具 send_to_user"; labelloc=t; rankdir=LR;
subgraph cluster_c {{ label="任意客户端"; style="rounded,dashed"; color="#5A6A78";
  c1 [label="手机 App"]; c2 [label="桌面 App"]; c3 [label="邮件"]; c4 [label="Slack"];
}}
tool [label="send_to_user\\n（唯一的客户端-服务器工具）", shape=cds, {Y}];
subgraph cluster_s {{ label="服务器上的重工具"; style="rounded,filled"; fillcolor="#EEEAE2"; color="#1E7A6B";
  s1 [label="shell 命令", fillcolor="#FFFCF8"]; s2 [label="读写文件", fillcolor="#FFFCF8"]; s3 [label="调用云端编码 Agent", fillcolor="#FFFCF8"]; s4 [label="录屏 / 做演示", fillcolor="#FFFCF8"];
}}
subgraph cluster_ui {{ label="客户端决定如何“富展示”"; style="rounded,filled"; fillcolor="#EEEAE2"; color="#2F4150";
  u1 [label="登录表单 / 对接密码管理器", fillcolor="#FFFCF8"]; u2 [label="支付服务", fillcolor="#FFFCF8"]; u3 [label="不可撤销动作 → 可编辑的草稿待批准", fillcolor="#FFFCF8"]; u4 [label="只需一个表情回应", fillcolor="#FFFCF8"];
}}
c2 -> tool [dir=both, ltail=cluster_c]; tool -> s2 [dir=both, lhead=cluster_s]; tool -> u1 [lhead=cluster_ui, style=dashed];
''')

render("c04-capability-ladder", f'''
label="图 4-2  能力阶梯：先试最便宜、最可靠的办法，再一级级往上爬"; labelloc=t; rankdir=BT; nodesep=0.3;
l1 [label="① 对话里已经知道的", {G}];
l2 [label="② 插件 / MCP 服务器 / API\\n（例：从 Plaid 拉银行信息）", {G}];
l3 [label="③ 网页搜索\\n（例：昨晚的比赛比分）"];
l4 [label="④ 在电脑上打开浏览器"];
l5 [label="⑤ 动用整个桌面\\n写脚本、跑命令、造东西", {Y}];
l6 [label="⑥ 全部失败 → 才去打扰用户\\n请求输入或批准", {R}];
l1 -> l2 -> l3 -> l4 -> l5 -> l6;
cost [label="越往上：越贵、越慢、越不稳定", shape=plaintext, fillcolor="#FFFCF8", fontsize=12];
''')

render("c04-computer-reading", f'''
label="图 4-3  在电脑上“看”页面的三种方式（外加最后手段）"; labelloc=t; rankdir=LR;
a [label="无障碍树\\naccessibility tree\\n大幅省 token，便于找按钮/链接", {G}];
b [label="页面 HTML", {G}];
c [label="截图", {Y}];
d [label="按像素点击\\n（弹窗、对话框）", {Y}];
e [label="2FA / CAPTCHA\\n→ 回头找用户", {R}];
a -> b -> c -> d -> e [label=""];
''')

render("c05-main-helpers", f'''
label="图 5-1  一个主 Agent，许多帮手：主上下文保持稀疏"; labelloc=t;
you [label="你（很长很长的对话）", {Y}];
main [label="主 Agent（编排者）\\n管理待办清单 · 低延迟回复\\n只接收帮手的“结果”", {B}];
subgraph cluster_h {{ label="子智能体（各自新鲜的上下文；各自是持久化工作流）"; style="rounded,filled"; fillcolor="#E4F2EE"; color="#1E7A6B";
  h1 [label="浏览器帮手", fillcolor="#FFFCF8"]; h2 [label="Shell / 数据帮手", fillcolor="#FFFCF8"]; h3 [label="视频 / 截图帮手", fillcolor="#FFFCF8"]; h4 [label="云端编码 Agent", fillcolor="#FFFCF8"];
}}
you -> main [dir=both];
main -> h1 [label="派活"]; main -> h2; main -> h3; main -> h4;
h1 -> main [label="只带回结果", style=dashed]; h2 -> main [style=dashed];
ctl [label="你可以：查看进度 · 发消息 · 停掉某个帮手", shape=note, fillcolor="#FFFCF8"];
main -> ctl [style=dotted, arrowhead=none];
''')

render("c05-memory-layers", f'''
label="图 5-2  记忆的分层：现在相关的留在“脑子里”，其余放在找得到的地方"; labelloc=t;
m1 [label="核心事实（每次提示都带上）\\n例：用户要求全小写", {B}];
m2 [label="按日期记录的对话日志 / 工作日志\\n“我上周做了什么？”→ 自己去翻"];
m3 [label="草稿式笔记（只活 30 分钟到 1 小时）"];
m4 [label="其余一切：文件\\n需要时用命令检索（grep 等）", {G}];
gc [label="事实的“垃圾回收”：\\n决定哪些值得一直带着", shape=note, fillcolor="#FFFCF8"];
m1 -> m2 -> m3 -> m4 [label="越往下越“冷”"];
m1 -> gc [style=dotted, arrowhead=none];
''')

render("c05-warm-compaction", f'''
label="图 5-3  趁缓存还热，先把长对话压缩好"; labelloc=t; rankdir=LR;
a [label="长对话\\n> 100k token"]; b [label="用户离开", {Y}];
c [label="缓存窗口仍热\\n（几分钟到约一小时，\\n依提供商而定）", shape=diamond, fillcolor="#FFFCF8"];
d [label="立即压缩\\n（所有压缩都有损）", {G}];
e [label="30 分钟后用户回来\\n从便宜得多的摘要继续", {B}];
a -> b -> c -> d -> e;
''')

render("c06-show-once", f'''
label="图 6-1  演示一次 → 可复用的 skill / 记忆 / routine"; labelloc=t; rankdir=LR;
demo [label="你演示一遍\\n（或在对话中纠正几次）", {Y}];
skill [label="Skill\\nMarkdown 文件里写清\\n“这件事怎么做才算成功”", {B}];
mem [label="记忆\\n偏好与事实"];
rt [label="Routine\\n像 cron job：\\n按时间表运行某个提示", {G}];
plug [label="插件 = 技能 + 服务器\\n（生态里有大量第三方 skill）", {P}];
demo -> skill; demo -> mem; skill -> rt [label="稳定后定时"]; plug -> skill [style=dashed];
''')

render("c07-safety-layers", f'''
label="图 7-1  让人敢把长任务交出去：安全的几道防线"; labelloc=t;
in [label="输入", {Y}];
u1 [label="来自你的指令", fillcolor="#FFFCF8"]; u2 [label="不可信输入：收件箱邮件、\\n来路不明的 webhook、网页内容", {R}];
p [label="不把不可信输入当作用户指令\\n（防提示注入：行业仍有大量工作）", {R}];
vm [label="独立、隔离的机器\\n不弄脏你的电脑", {G}];
ar [label="Auto review：另一个模型\\n检查每一条要执行的命令", {B}];
irr [label="不可撤销动作（发邮件、发消息）\\n先给你可编辑的草稿", {Y}];
sec [label="密码等机密放在模型对话之外\\n（专用登录表单 / 密码管理器）", {P}];
in -> u1; in -> u2 -> p; u1 -> vm; p -> vm; vm -> ar -> irr; ar -> sec [style=dashed];
''')

render("c08-flywheel", f'''
label="图 8-1  模型与产品互相推动的飞轮：内循环（每天）与外循环（每隔数月）"; labelloc=t;
subgraph cluster_i {{ label="内循环：产品团队每天"; style="rounded,filled"; fillcolor="#EEEAE2"; color="#1E7A6B";
  f [label="Agent 出错", {R}]; e [label="变成一条评测（eval）", fillcolor="#FFFCF8"]; x [label="修 harness / 提示 / 推理", fillcolor="#FFFCF8"]; v [label="在评测中确认修好", fillcolor="#FFFCF8"]; s [label="发布", {G}];
  f -> e -> x -> v -> s;
}}
subgraph cluster_o {{ label="外循环：每隔一个月到数月"; style="rounded,filled"; fillcolor="#E4F2EE"; color="#1E7A6B";
  t [label="训练新模型\\nSFT：见过 harness 与工具\\nRL：遵循指令、选对 skill、点对位置", fillcolor="#FFFCF8"]; c [label="在评测上爬升", fillcolor="#FFFCF8"]; d [label="放进产品\\n带来新的能力跳跃", {B}];
  t -> c -> d;
}}
e -> t [label="失败案例\\n成为训练信号", style=dashed]; d -> f [label="新能力带来新失败", style=dashed];
''')

render("c08-building-blocks", f'''
label="图 8-2  Agent 时代的新基础件——每一块都有大量创业公司"; labelloc=t;
ranksep=0.75; nodesep=0.3;
core [label="Harness\\n（模型 + 工具 + 循环）", shape=ellipse, {B}, width=3.2];
a [label="持久化工作流"]; b [label="沙箱"]; c [label="云端电脑"]; d [label="记忆"]; e [label="技能"]; f [label="连接外部服务"];
g [label="语音"]; h [label="支付"]; i [label="身份"]; j [label="评测"]; k [label="可观测性"];
{{rank=same; a; b; c; d; e; f; g; h; i; j; k;}}
core -> a; core -> b; core -> c; core -> d; core -> e; core -> f;
core -> g; core -> h; core -> i; core -> j; core -> k;
''')

render("c09-blueprint", f'''
label="图 9-1  自己搭一个 personal agent 的参考架构（本书综合整理，非任何产品的实际实现）"; labelloc=t; rankdir=TB; compound=true;
subgraph cluster_in {{ label="入口"; style="rounded,dashed"; color="#6B5C45";
  i1 [label="聊天客户端", {Y}]; i2 [label="Webhook / 邮件 / Slack", {Y}]; i3 [label="Cron（routine）", {Y}];
  {{rank=same; i1 -> i2 -> i3 [style=invis, weight=100];}}
}}
gate [label="输入网关\\n标注来源可信度\\n去重 · 优先级", shape=hexagon, fillcolor="#FFFCF8"];
subgraph cluster_srv {{ label="服务端"; style="rounded,filled"; fillcolor="#EEEAE2"; color="#1E7A6B";
  wf [label="持久化工作流引擎", fillcolor="#FFFCF8"]; loop [label="主 Agent loop\\n（稀疏上下文）", {B}]; sub [label="子智能体池", fillcolor="#FFFCF8"];
  mem [label="记忆：profile.md · logs/ · scratch/", shape=folder, fillcolor="#FFFCF8"]; reg [label="工具注册表\\n只把名字放进提示\\n按需读取 schema", shape=folder, fillcolor="#FFFCF8"];
  rev [label="Auto review + 审批卡", {R}];
}}
vm [label="隔离 VM / 沙箱\\n文件 · shell · 浏览器\\n快照与休眠", {G}];
i1 -> gate [ltail=cluster_in]; gate -> wf -> loop; loop -> sub; loop -> mem [dir=both, style=dashed]; loop -> reg [style=dashed]; sub -> rev -> vm;
''')

render("c10-grokbot-at-a-glance", f'''
label="图 10-0  Grok Bot 一图看懂：把上篇的原则落到产品里（据官方文档整理）"; labelloc=t; rankdir=TB; compound=true; nodesep=0.3; ranksep=0.5;
subgraph cluster_cli {{ label="薄客户端（第 19 章）"; style="rounded,dashed"; color="#6B5C45";
  d [label="桌面：macOS / Windows / Linux", {Y}]; m [label="手机：iOS / Android", {Y}]; x [label="X 上 @bot", {Y}];
}}
subgraph cluster_bots {{ label="有名字的 Bot：各自职责、对话与记忆（第 14 章）"; style="rounded,filled"; fillcolor="#EEEAE2"; color="#1E7A6B";
  b1 [label="幕僚长", fillcolor="#FFFCF8"]; b2 [label="研究", fillcolor="#FFFCF8"]; b3 [label="工程复现", fillcolor="#FFFCF8"]; g [label="群聊 2–6 个 Bot · 交接仅文本", fillcolor="#FFFCF8"];
}}
subgraph cluster_how {{ label="怎么做 / 何时做（第 15、16 章）"; style="rounded,filled"; fillcolor="#EEEAE2"; color="#2F4150";
  sk [label="Skill（/ 调用）· Teach a task ≤10 分钟", fillcolor="#FFFCF8"]; rt [label="Routine：定时（≥5 分钟间隔）/ 事件触发", fillcolor="#FFFCF8"];
}}
subgraph cluster_pc {{ label="账号级共享云电脑——不是安全边界（第 13 章）"; style="rounded,filled"; fillcolor="#E4F2EE"; color="#1E7A6B";
  ws [label="/workspace 文件", fillcolor="#FFFCF8"]; br [label="浏览器与登录态", fillcolor="#FFFCF8"]; sc [label="每个 Bot 一块屏幕", fillcolor="#FFFCF8"];
}}
subgraph cluster_edge {{ label="边界与扩展（第 13、18 章）"; style="rounded,dashed"; color="#5A6A78";
  cn [label="连接器 / 插件（账号级）", {P}]; ap [label="审批卡 · Auto-review · 接管 · 安全密钥请求", {R}]; lc [label="本机执行（可选，默认每次询问）", fillcolor="#FFFCF8"];
}}
m -> b2 [ltail=cluster_cli, lhead=cluster_bots];
b2 -> sk [ltail=cluster_bots, lhead=cluster_how];
sk -> br [ltail=cluster_how, lhead=cluster_pc];
br -> ap [ltail=cluster_pc, lhead=cluster_edge];
''')
print("part1 diagrams done")
