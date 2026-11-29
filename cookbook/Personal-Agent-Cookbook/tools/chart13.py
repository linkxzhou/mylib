#!/usr/bin/env python3
import os, sys
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from theme import setup_mpl, save_fig, font, OUT, INK, INK_MUTED, TEAL, TEAL_DEEP, TEAL_SOFT, TEAL_MID

setup_mpl()
d = [
    ("官方资源", 129),
    ("教程与上手指南", 94),
    ("真实使用案例", 221),
    ("技能、插件与 MCP", 690),
    ("评测与对比", 24),
    ("开源替代", 405),
    ("社区与故障现场", 314),
    ("相关列表", 306),
]
d = sorted(d, key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=160)
# Sequential teal by magnitude
vmax = max(v for _, v in d)
cols = []
for _, v in d:
    t = v / vmax
    # interpolate soft -> deep
    cols.append(TEAL_DEEP if t > 0.7 else (TEAL if t > 0.35 else TEAL_MID if t > 0.15 else TEAL_SOFT))
bars = ax.barh([x[0] for x in d], [x[1] for x in d], color=cols, height=0.62, edgecolor="none")
for r, (n, v) in zip(bars, d):
    ax.text(v + 8, r.get_y() + r.get_height() / 2, str(v), va="center", fontsize=11,
            color=INK, fontproperties=font("regular"))
ax.set_title("awesome-grok-bot 分区条目数（图 22-1，共 2183 条，catalog.json 2026-10-10）",
             fontproperties=font("bold"), fontsize=13, pad=10)
ax.set_xlabel("条目数", fontproperties=font("regular"), color=INK_MUTED)
for lab in ax.get_yticklabels():
    lab.set_fontproperties(font("regular"))
    lab.set_fontsize(10)
    lab.set_color(INK)
save_fig(fig, os.path.join(OUT, "c22-awesome-sections.png"))
print("chart13 ok")
