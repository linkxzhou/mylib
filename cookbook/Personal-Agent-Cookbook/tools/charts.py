#!/usr/bin/env python3
import os, sys
import datetime as dt
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from theme import (
    setup_mpl, save_fig, draw_cover, font, OUT,
    BG, INK, INK_MUTED, LINE, TEAL, TEAL_DEEP, TEAL_MID, TEAL_FILL, TEAL_SOFT,
    SURFACE, BORDER, ALERT_BORDER, ALERT_FILL,
)

setup_mpl()

# --- timeline ---
ev = [
    ("2026-08-11", "Beta 发布", "社区"),
    ("2026-08-21", "扩大资格 + 限量试用", "官方@bot/社区"),
    ("2026-08-26", "SuperGrok / Cursor Pro 纳入", "社区转述"),
    ("2026-08-28", "Bot 模板分享", "Flavio"),
    ("2026-08-29", "X 集成", "官方新闻/Flavio"),
    ("2026-09-02", "Android 上架", "官方@bot"),
    ("2026-09-03", "Enterprise 开放", "官方新闻"),
    ("2026-09-16", "1Password", "官方@bot"),
    ("2026-09-17", "Voice 语音", "官方@bot"),
    ("2026-09-22", "Google 文档三件套 / 走本机网络", "Flavio"),
    ("2026-09-26", "Finance（Plaid 只读）", "Flavio"),
    ("2026-09-28", "Team Bots 公测", "Flavio/官方新闻"),
    ("2026-09-30", "交接 Cursor 写码 / GitHub·Origin PR", "官方@bot"),
    ("2026-10-07", "v0.68.1 幻灯片交付等", "官方更新日志(转引)"),
    ("2026-10-09", "Bot 专属邮箱", "官方@bot(转引)"),
    ("2026-10-12", "The X Subscription", "x.ai/pricing"),
]

fig, ax = plt.subplots(figsize=(13.2, 8.2), dpi=160)
ds = [dt.date.fromisoformat(d) for d, _, _ in ev]
span = (ds[-1] - ds[0]).days or 1

# Greedy lane assignment so nearby labels do not collide
min_gap = 10  # days
lanes_up, lanes_dn = [], []
assigned = []
for i, d in enumerate(ds):
    want_up = (i % 2 == 0)
    def place(lanes):
        for li, last in enumerate(lanes):
            if (d - last).days >= min_gap:
                lanes[li] = d
                return li
        lanes.append(d)
        return len(lanes) - 1
    if want_up:
        lane = place(lanes_up)
        assigned.append((True, lane))
    else:
        lane = place(lanes_dn)
        assigned.append((False, lane))

n_up = max((ln for up, ln in assigned if up), default=0) + 1
n_dn = max((ln for up, ln in assigned if not up), default=0) + 1
step = 0.95
ax.axhline(0, color=TEAL, lw=1.6, zorder=2)
ax.plot([ds[0], ds[-1]], [0, 0], color=TEAL, lw=1.6, zorder=2)
for i, (d, (ds_, t, s), (up, lane)) in enumerate(zip(ds, ev, assigned)):
    h = (lane + 1) * step * (1 if up else -1)
    ax.plot([d, d], [0, h], color=LINE, lw=0.9, zorder=1)
    ax.scatter([d], [0], s=36, color=TEAL_DEEP, zorder=3, linewidths=0)
    ax.text(
        d, h + (0.10 if up else -0.10),
        f"{ds_[5:]}\n{t}\n〔{s}〕",
        ha="center", va="bottom" if up else "top",
        fontsize=8, color=INK, linespacing=1.25,
        fontproperties=font("regular"),
        bbox=dict(boxstyle="round,pad=0.35", facecolor=SURFACE, edgecolor=BORDER, linewidth=0.7),
        zorder=4,
    )
ymax = (n_up + 0.55) * step
ymin = -(n_dn + 0.45) * step
ax.set_ylim(ymin, ymax)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
fig.suptitle("图 10-3  Grok Bot 公开里程碑（2026-08 至 2026-10，按来源标注；以官方为准）",
             fontproperties=font("bold"), fontsize=13, color=INK, y=0.995)
fig.autofmt_xdate()
fig.subplots_adjust(top=0.90)
for label in ax.get_xticklabels():
    label.set_fontproperties(font("regular"))
    label.set_fontsize(8.5)
    label.set_color(INK_MUTED)
save_fig(fig, os.path.join(OUT, "c10-timeline.png"), pad=0.3)

# --- routine frequency ---
fig, ax = plt.subplots(figsize=(9.4, 4.8), dpi=160)
labels = ["每 5 分钟", "每 15 分钟", "每小时", "每天 3 次", "每天 1 次", "每周 1 次"]
runs = [288 * 7, 96 * 7, 24 * 7, 21, 7, 1]
# Sequential teal: darker = more costly / more frequent
cols = [TEAL_DEEP, "#19685C", TEAL, TEAL_MID, TEAL_SOFT, "#D5E6E2"]
bars = ax.barh(labels, runs, color=cols, height=0.62, edgecolor="none")
ax.set_xscale("log")
ax.invert_yaxis()
for b, r in zip(bars, runs):
    ax.text(b.get_width() * 1.08, b.get_y() + b.get_height() / 2,
            f"{r} 次/周", va="center", fontsize=10, color=INK, fontproperties=font("regular"))
ax.set_xlabel("每周运行次数（对数坐标）— 每次运行都会消耗用量，即使什么也没发现",
              fontproperties=font("regular"), fontsize=10, color=INK_MUTED)
ax.set_title("图 16-3  Routine 频率与每周运行次数（算术示意，非账单）",
             fontproperties=font("bold"), fontsize=13, pad=10)
ax.set_xlim(0.8, 6000)
for lab in ax.get_yticklabels():
    lab.set_fontproperties(font("regular"))
    lab.set_fontsize(10)
    lab.set_color(INK)
save_fig(fig, os.path.join(OUT, "c16-frequency.png"))

draw_cover(os.path.join(OUT, "00-cover.png"))
print("charts ok")
