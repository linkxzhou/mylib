#!/usr/bin/env python3
"""Visual system for Personal Agent Little Cookbook figures.

Editorial technical-book style:
- warm near-white paper, dark ink-blue type, a single teal accent
- hierarchy from weight, fill intensity and spacing — not a rainbow of hues
- Noto Sans / Serif CJK throughout, consistent stroke and margins
"""
from __future__ import annotations

import os
import subprocess
import textwrap

from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Ellipse
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------
BG = "#F6F3EC"          # warm near-white paper
SURFACE = "#FFFCF8"     # node surface
SURFACE_ALT = "#EEEAE2" # cluster / secondary surface
INK = "#1B2A3A"         # dark ink-blue text
INK_MUTED = "#4E5D6C"   # secondary text
LINE = "#5A6A78"        # default edges / rules
BORDER = "#2F4150"      # default node stroke

TEAL = "#1E7A6B"        # single accent
TEAL_DEEP = "#165E53"
TEAL_MID = "#3E9A8A"
TEAL_SOFT = "#B7D6CF"
TEAL_FILL = "#E4F2EE"

USER_FILL = "#F3EEE4"   # warm paper tint for "you / trigger"
WARM_BORDER = "#6B5C45"
ALERT_FILL = "#F1E8E3"  # muted clay, used sparingly
ALERT_BORDER = "#7A5348"
SLEEP_FILL = "#E8E4DC"
SLEEP_BORDER = "#6B7380"
NOTE_FILL = "#F1EEE6"
COVER_BG = "#17232D"    # ink field for the cover only
COVER_FG = "#F6F3EC"
COVER_MUTED = "#B7C0C8"

FONT = "Noto Sans CJK SC"
FONT_SERIF = "Noto Serif CJK SC"

SANS_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
SANS_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
SERIF_REG = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
SERIF_BOLD = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"

# Graphviz node role shortcuts (attribute fragments)
Y = f'fillcolor="{USER_FILL}", color="{WARM_BORDER}"'
G = f'fillcolor="{TEAL_FILL}", color="{TEAL}"'
R = f'fillcolor="{ALERT_FILL}", color="{ALERT_BORDER}"'
B = f'fillcolor="{TEAL_FILL}", color="{TEAL}", penwidth=2.0'
P = f'fillcolor="{SURFACE_ALT}", color="{BORDER}"'
SLEEP = f'fillcolor="{SLEEP_FILL}", color="{SLEEP_BORDER}"'
NOTE = f'shape=note, fillcolor="{NOTE_FILL}", color="{LINE}"'
PLAIN = f'fillcolor="{SURFACE}", color="{BORDER}"'

CL_INK = f'style="rounded,filled", fillcolor="{SURFACE_ALT}", color="{BORDER}"'
CL_TEAL = f'style="rounded,filled", fillcolor="{TEAL_FILL}", color="{TEAL}"'
CL_DASH = f'style="rounded,dashed", fillcolor="{BG}", color="{LINE}"'
CL_WARM = f'style="rounded,dashed", fillcolor="{USER_FILL}", color="{WARM_BORDER}"'
CL_ALERT = f'style="rounded,dashed", fillcolor="{ALERT_FILL}", color="{ALERT_BORDER}"'

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "images")

HEAD = f'''graph [fontname="{FONT}", fontsize=15, fontcolor="{INK}", bgcolor="{BG}",
  pad=0.55, nodesep=0.55, ranksep=0.7, dpi=160, splines=true,
  outputorder=edgesfirst, labeljust=c, labelloc=t, truecolor=true];
node [fontname="{FONT}", fontsize=12, fontcolor="{INK}", shape=box,
  style="rounded,filled", fillcolor="{SURFACE}", color="{BORDER}",
  penwidth=1.15, margin="0.28,0.16"];
edge [fontname="{FONT}", fontsize=10.5, fontcolor="{INK_MUTED}", color="{LINE}",
  penwidth=1.15, arrowsize=0.7, arrowhead=vee];
'''


def pad_png(path: str, margin: int = 28) -> None:
    """Add a consistent paper margin around a rendered figure."""
    im = Image.open(path).convert("RGBA")
    # Flatten any residual transparency onto paper
    paper = Image.new("RGBA", im.size, BG + "FF")
    paper.alpha_composite(im)
    im = paper.convert("RGB")
    out = ImageOps.expand(im, border=margin, fill=BG)
    out.save(path, "PNG", optimize=True)


def render(name: str, body: str, kind: str = "digraph") -> None:
    os.makedirs(os.path.join(OUT, "src"), exist_ok=True)
    src = f"{kind} G {{\n{HEAD}\n{textwrap.dedent(body)}\n}}\n"
    dot_path = os.path.join(OUT, "src", name + ".dot")
    png_path = os.path.join(OUT, name + ".png")
    with open(dot_path, "w", encoding="utf-8") as f:
        f.write(src)
    p = subprocess.run(
        ["dot", "-Tpng", "-o", png_path],
        input=src.encode("utf-8"),
        capture_output=True,
    )
    if p.returncode:
        print(name, p.stderr.decode())
        raise SystemExit(1)
    pad_png(png_path)
    print("ok", name)


def setup_mpl() -> None:
    for fp in (SANS_REG, SANS_BOLD, SERIF_REG, SERIF_BOLD):
        try:
            fm.fontManager.addfont(fp)
        except Exception:
            pass
    name = fm.FontProperties(fname=SANS_REG).get_name()
    plt.rcParams.update({
        "font.family": name,
        "font.sans-serif": [name, FONT, "Noto Sans CJK JP"],
        "axes.facecolor": BG,
        "figure.facecolor": BG,
        "savefig.facecolor": BG,
        "axes.edgecolor": LINE,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 13,
        "axes.titleweight": "medium",
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def font(weight: str = "regular", serif: bool = False):
    path = {
        ("regular", False): SANS_REG,
        ("bold", False): SANS_BOLD,
        ("regular", True): SERIF_REG,
        ("bold", True): SERIF_BOLD,
    }[(weight, serif)]
    return fm.FontProperties(fname=path)


def save_fig(fig, path: str, pad: float = 0.28) -> None:
    fig.savefig(path, facecolor=BG, edgecolor="none", bbox_inches="tight", pad_inches=pad)
    plt.close(fig)
    pad_png(path, margin=16)
    print("ok", os.path.basename(path))


def draw_cover(path: str | None = None) -> str:
    """A4 cover: typography first, English title dominant, one teal rule."""
    if path is None:
        path = os.path.join(OUT, "00-cover.png")
    setup_mpl()
    fig = plt.figure(figsize=(8.27, 11.69), dpi=180)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=COVER_BG, edgecolor="none"))
    # Teal spine
    ax.add_patch(Rectangle((0, 0), 0.018, 1, facecolor=TEAL, edgecolor="none"))
    # Hairline frame, inset
    ax.add_patch(Rectangle((0.075, 0.055), 0.85, 0.89, fill=False, edgecolor="#2A3A48", linewidth=0.6))

    ax.text(0.12, 0.88, "SECOND EDITION  ·  第二版",
            color=TEAL_MID, ha="left", va="center", fontsize=10,
            fontproperties=font("regular"))

    # Title block — English book name is the cover
    ax.text(0.12, 0.78, "Personal Agent",
            color=COVER_FG, ha="left", va="center", fontsize=36,
            fontproperties=font("bold", serif=True))
    ax.text(0.12, 0.705, "Little Cookbook",
            color=COVER_FG, ha="left", va="center", fontsize=36,
            fontproperties=font("bold", serif=True))
    ax.plot([0.12, 0.48], [0.655, 0.655], color=TEAL, lw=1.6, solid_capstyle="butt")

    ax.text(0.12, 0.59,
            "上篇：always-on agent 的设计原理\n下篇：Grok Bot 实战用例与 20 道菜谱",
            color=COVER_MUTED, ha="left", va="top", fontsize=12.5,
            fontproperties=font("regular"), linespacing=1.7)

    # Lower register: structured "always-on" motif, not decoration
    # Data coords are 0–1 on a tall A4 canvas; scale y so dots read as circles.
    aspect = 8.27 / 11.69
    cy, cx = 0.335, 0.50
    box_w, box_h = 0.34, 0.058
    ax.add_patch(FancyBboxPatch((cx - box_w / 2, cy), box_w, box_h,
                                boxstyle="round,pad=0.008,rounding_size=0.012",
                                facecolor=TEAL, edgecolor="none"))
    ax.text(cx, cy + box_h / 2, "Always-on Agent",
            color=COVER_FG, ha="center", va="center", fontsize=11,
            fontproperties=font("regular"))
    xs = [0.18, 0.306, 0.432, 0.568, 0.694, 0.82]
    y_nodes = 0.205
    rx = 0.024
    for x in xs:
        ax.plot([x, cx], [y_nodes, cy], color=TEAL_MID, lw=0.9, alpha=0.85, zorder=1)
        ax.add_patch(Ellipse((x, y_nodes), width=2 * rx, height=2 * rx * aspect,
                             facecolor=COVER_FG, edgecolor="none", zorder=2))

    ax.text(0.12, 0.09,
            "第二版 2026-10-20  ·  原理部分依据公开技术讨论与转写，产品部分以官方文档为准\n"
            "非官方读物，与 xAI / SpaceXAI / Cursor 无隶属关系",
            color="#7E8B96", ha="left", va="center", fontsize=8,
            fontproperties=font("regular"), linespacing=1.55)

    fig.savefig(path, facecolor=COVER_BG, edgecolor="none")
    plt.close(fig)
    print("ok", os.path.basename(path))
    return path
