#!/usr/bin/env python3
import os, sys
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from theme import (
    setup_mpl, save_fig, font, OUT,
    BG, INK, INK_MUTED, LINE, TEAL, TEAL_DEEP, TEAL_MID, TEAL_SOFT, TEAL_FILL,
    SURFACE, SURFACE_ALT, BORDER, ALERT_BORDER, COVER_MUTED,
)

setup_mpl()

# --- dynamic tool discovery ---
# Teal scale for schema slices; ink for system prompt; soft paper for remainder
fig, ax = plt.subplots(figsize=(10.2, 5.8), dpi=160)
cols = [
    ("全部塞进去", [
        ("系统提示", 8, INK),
        ("Gmail 工具 schema", 18, TEAL_DEEP),
        ("Drive 工具 schema", 16, TEAL),
        ("YouTube 工具 schema", 14, TEAL_MID),
        ("其他连接器 schema", 14, TEAL_SOFT),
        ("对话与工作空间", 20, "#5A8F86"),
        ("余量", 10, SURFACE_ALT),
    ]),
    ("动态工具发现", [
        ("系统提示", 8, INK),
        ("只放工具名清单", 7, TEAL_DEEP),
        ("按需读取 1 个 schema", 9, TEAL_MID),
        ("对话与工作空间", 56, TEAL),
        ("余量", 20, SURFACE_ALT),
    ]),
]
for x, (name, segs) in enumerate(cols):
    b = 0
    for lab, h, c in segs:
        ax.bar(x, h, bottom=b, color=c, width=0.52, edgecolor=BG, linewidth=0.8)
        light = c.lower() in (SURFACE_ALT.lower(), TEAL_SOFT.lower())
        ax.text(x, b + h / 2, f"{lab}  {h}%", ha="center", va="center", fontsize=9.5,
                color=INK if light else SURFACE, fontproperties=font("regular"))
        b += h
ax.set_xticks([0, 1])
ax.set_xticklabels([c[0] for c in cols], fontproperties=font("bold"), fontsize=12, color=INK)
ax.set_ylim(0, 100)
ax.set_ylabel("上下文窗口占用（示意）", fontproperties=font("regular"), color=INK_MUTED)
ax.set_title("图 4-4  动态工具发现（tool search）为什么省上下文——比例为示意，非实测",
             fontproperties=font("bold"), fontsize=12.5, pad=10)
save_fig(fig, os.path.join(OUT, "c04-dynamic-tools.png"))

# --- prompt caching ---
fig, ax = plt.subplots(figsize=(11.2, 4.6), dpi=160)
turns = ["第 1 轮", "第 2 轮", "第 3 轮", "第 4 轮"]
for i, t in enumerate(turns):
    y = len(turns) - 1 - i
    left = 0
    segs = [
        ("系统提示+工具定义（固定顺序）", 30, TEAL_DEEP),
        ("历史对话", 12 * i, TEAL),
        ("新消息", 12, INK),
    ]
    for lab, w, c in segs:
        if w == 0:
            continue
        ax.barh(y, w, left=left, color=c, height=0.58, edgecolor=BG, linewidth=0.7)
        if w >= 12:
            txt = "历史（已缓存）" if lab == "历史对话" else lab
            ax.text(left + w / 2, y, txt, ha="center", va="center", color=SURFACE,
                    fontsize=9, fontproperties=font("regular"))
        left += w
    ax.text(-1.2, y, t, ha="right", va="center", fontsize=10, color=INK, fontproperties=font("regular"))
ax.set_xlim(-9, 92)
ax.axis("off")
ax.text(0, -0.95,
        "青绿 = 命中缓存（大幅折扣）；深墨 = 只为新增的部分付全价。提示前缀一旦改变（增删工具、打乱段落顺序），后面全部失效——“缓存没命中就是系统里的 bug”。",
        fontsize=9, color=INK_MUTED, fontproperties=font("regular"))
ax.set_title("图 5-4  提示缓存：每轮都重发整段对话，所以要让开头保持不变（示意）",
             fontproperties=font("bold"), fontsize=12.5, pad=8)
save_fig(fig, os.path.join(OUT, "c05-prompt-cache.png"))
print("part1 charts ok")
