#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 ComfyUI 实战 Cookbook 的原创流程图。

输出 images/*.png，Graphviz 源文件保存在 images/src/*.dot。
视觉风格参考 cookbook/Personal-Agent-Cookbook/tools/theme.py：
浅色纸面、墨蓝字、单一蓝色强调、层级靠字重与留白而非多色。

图统一采用 TB 折行布局（rank=same 把长链折成多行），宽度压在 1500px
以内，保证合订 A4 PDF 缩放后中文标签仍可读；补充说明写在章节图注里。

运行：python3 tools/diagrams.py
"""
from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "images"
SRC = OUT / "src"

BG = "#F6F9FD"
SURFACE = "#FFFFFF"
SURFACE_ALT = "#EAF1FA"
INK = "#16294A"
INK_MUTED = "#4E5D6C"
LINE = "#5A6A78"
BORDER = "#2B6CB0"
ACCENT_FILL = "#E4F0FB"
USER_FILL = "#F3F0E8"
USER_BORDER = "#6B5C45"
ALERT_FILL = "#F1E8E3"
ALERT_BORDER = "#7A5348"
FONT = "Hiragino Sans GB"

Y = f'fillcolor="{USER_FILL}", color="{USER_BORDER}"'
G = f'fillcolor="{ACCENT_FILL}", color="{BORDER}"'
B = f'fillcolor="{ACCENT_FILL}", color="{BORDER}", penwidth=2.0'
P = f'fillcolor="{SURFACE_ALT}", color="{BORDER}"'
R = f'fillcolor="{ALERT_FILL}", color="{ALERT_BORDER}"'
DIAMOND = f'shape=diamond, fillcolor="{USER_FILL}", color="{USER_BORDER}"'

HEAD = f'''graph [fontname="{FONT}", fontsize=15, fontcolor="{INK}", bgcolor="{BG}",
  pad=0.42, nodesep=0.42, ranksep=0.58, dpi=150, splines=true,
  rankdir=TB, outputorder=edgesfirst, labeljust=c, labelloc=t];
node [fontname="{FONT}", fontsize=12, fontcolor="{INK}", shape=box,
  style="rounded,filled", fillcolor="{SURFACE}", color="{BORDER}",
  penwidth=1.15, margin="0.22,0.13"];
edge [fontname="{FONT}", fontsize=10, fontcolor="{INK_MUTED}", color="{LINE}",
  penwidth=1.1, arrowsize=0.7, arrowhead=vee];
'''


def pad_png(path: Path, margin: int = 24) -> None:
    im = Image.open(path).convert("RGBA")
    paper = Image.new("RGBA", im.size, BG + "FF")
    paper.alpha_composite(im)
    ImageOps.expand(paper.convert("RGB"), border=margin, fill=BG).save(path, "PNG", optimize=True)


def render(name: str, body: str) -> None:
    SRC.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    src = f"digraph G {{\n{HEAD}\n{textwrap.dedent(body)}\n}}\n"
    dot_path = SRC / f"{name}.dot"
    png_path = OUT / f"{name}.png"
    dot_path.write_text(src, encoding="utf-8")
    proc = subprocess.run(
        ["dot", "-Tpng", "-o", str(png_path)],
        input=src.encode("utf-8"),
        capture_output=True,
    )
    if proc.returncode:
        raise SystemExit(f"{name}: dot 渲染失败\n{proc.stderr.decode('utf-8', 'ignore')}")
    pad_png(png_path)
    print("ok", png_path.relative_to(ROOT), Image.open(png_path).size)


# 图 1-1：四种运行形态决策路径（C01 / R01-01）
render("c01-form-factors", f'''
label="图 1-1　四种运行形态的决策路径（据 S02–S06 整理）"; labelloc=t;
q1 [label="需要托管算力？", {DIAMOND}];
cloud [label="Comfy Cloud\\n托管 RTX 6000 Pro · 固定节点集\\nGPU 运行时消耗积分", {G}];
q2 [label="要图形安装器？", {DIAMOND}];
desktop [label="Comfy Desktop\\nWindows / macOS / Linux\\n默认稳定版通道", {P}];
q3 [label="仅 Windows 免配置？", {DIAMOND}];
portable [label="Windows Portable\\npython_embeded + 启动 .bat", {P}];
manual [label="手动安装\\ngit clone + 独立虚拟环境\\n全后端 / 服务器 / CI", {B}];
{{ rank=same; cloud; q2; }}
{{ rank=same; desktop; q3; }}
{{ rank=same; portable; manual; }}
q1 -> cloud [label="是"];
q1 -> q2 [label="否"];
q2 -> desktop [label="是"];
q2 -> q3 [label="否"];
q3 -> portable [label="是"];
q3 -> manual [label="否"];
''')

# 图 3-1：高级采样原语（C03 / R03-03）
render("c03-sampling-primitives", f'''
label="图 3-1　KSampler 拆解后的五类输入（据 comfy_extras/nodes_custom_sampler.py）"; labelloc=t;
noise [label="RandomNoise\\nNOISE", {P}];
sampler [label="KSamplerSelect\\nSAMPLER", {P}];
sigmas [label="BasicScheduler\\nSIGMAS\\nsteps · scheduler · denoise", {P}];
guider [label="CFGGuider 或 BasicGuider\\nGUIDER", {P}];
latent [label="Empty Latent Image\\nLATENT", {P}];
{{ rank=same; noise; sampler; sigmas; }}
{{ rank=same; guider; latent; }}
sigmas -> guider [style=invis, weight=0];
exec [label="SamplerCustomAdvanced\\n执行器", {B}];
out [label="output / denoised_output (LATENT)\\n→ VAE Decode → IMAGE", {G}];
noise -> exec [label="noise"];
sampler -> exec [label="sampler"];
sigmas -> exec [label="sigmas"];
guider -> exec [label="guider"];
latent -> exec [label="latent_image"];
exec -> out;
''')

# 图 4-1：两种 JSON 格式（C04 / R04-01）
render("c04-json-formats", f'''
label="图 4-1　保存格式与 API 格式的分工（据 S25 / workflow_json v1.0）"; labelloc=t;
ui [label="保存格式（UI 工作流 JSON）\\n文件 → 保存 · Ctrl+S\\n含 pos / size / groups / extra / models\\n可在前端恢复布局", {P}];
api [label="API 格式（Prompt JSON）\\n文件 → 导出工作流 (API)\\n数字节点 ID + class_type + inputs\\n连线写作 节点ID 加输出槽位", {B}];
{{ rank=same; ui; api; }}
ui -> api [label="前端重新导出（权威转换路径）"];
prompt [label="ComfyUI 服务\\nclient_id 关联会话", {G}];
hist [label="GET /history → 输出清单\\nfilename / subfolder / type", {P}];
view [label="GET /view → 取回图片字节", {P}];
api -> prompt [label="POST /prompt"];
prompt -> hist;
hist -> view;
''')

# 图 5-1：Inpaint / Outpaint 遮罩链路（C05 / R05-03、R05-04）
render("c05-inpaint-outpaint", f'''
label="图 5-1　局部重绘与扩图：差别只在遮罩来源（据 S12）"; labelloc=t;
load [label="Load Image\\n输入图 IMAGE", {Y}];
maskA [label="Mask Editor\\nCopy / Paste Clipspace\\nSave → MASK", {P}];
maskB [label="Pad Image for outpainting\\nleft / top / right / bottom\\nfeathering → image + MASK", {P}];
{{ rank=same; maskA; maskB; }}
enc [label="VAE Encoder (for Inpainting)\\npixels + vae + mask + grow_mask_by", {B}];
samp [label="KSampler\\nlatent_image = LATENT", {P}];
out [label="VAE Decode → Save Image", {G}];
load -> maskA [label="局部重绘"];
load -> maskB [label="扩图"];
load -> enc [label="pixels"];
maskA -> enc [label="MASK"];
maskB -> enc [label="image + MASK"];
enc -> samp;
samp -> out;
''')

# 图 10-1：AI 短剧工业化链路（C10）
render("c10-drama-pipeline", f'''
label="图 10-1　AI 短剧从视觉圣经到成片的流水线（本书资产目录约定）"; labelloc=t;
bible [label="00_bible\\n三视图 / 服装 / 表情锚点\\nQwen-Image-Edit-2511 多角度", {Y}];
keys [label="01_keyframes\\n分镜首帧 / 尾帧\\nCreate List 或 batch.py + 固定 seed", {P}];
clips [label="02_clips\\nWan2.2 FLF2V / VACE\\nlength-1 需被 4 整除", {B}];
post [label="03_masks + 04_audio\\nSAM 3.1 文本分割抠像\\nACE-Step 1.5 本地 BGM", {P}];
paid [label="商业闭源 API 对照\\n按次扣积分 · 素材需上传出网\\n仅作客观对照，不承诺一致性成功率", {R}];
{{ rank=same; post; paid; }}
export [label="05_export\\nVHS Video Combine\\nMP4 + repro 归档", {G}];
bible -> keys;
keys -> clips;
clips -> post [label="本地开源链路"];
clips -> paid [style=dashed, label="可选切换"];
post -> export;
''')

# 图 11-1：HTTP / WebSocket 调用时序（C11 / R11-01）
render("c11-http-ws", f'''
label="图 11-1　/prompt + /ws + /history + /view 的最小可靠闭环（据 S27）"; labelloc=t;
client [label="客户端\\n生成 client_id 与 prompt_id", {Y}];
submit [label="① POST /prompt\\n提交 API 格式工作流", {P}];
ws [label="② WS /ws?clientId=...\\n接收 executing 与二进制预览帧", {P}];
done [label="③ executing 且 node 为空\\n表示执行完成", {G}];
hist [label="④ GET /history\\n取输出清单", {P}];
view [label="⑤ GET /view\\n取回图片字节", {P}];
{{ rank=same; submit; ws; }}
{{ rank=same; done; hist; view; }}
client -> submit;
submit -> ws;
ws -> done;
done -> hist;
hist -> view;
''')

print("\n全部完成：", len(list(OUT.glob("c*.png"))), "张原创图")
