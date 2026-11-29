#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 chapters/*.md 合订渲染为 ComfyUI-Cookbook.pdf。

用法：python3 tools/build_pdf.py
依赖：pandoc、weasyprint（CLI）、pypdf（校验）。

HTML 临时文件写在项目根目录，这样章节内的 ../images/ 引用改写成
images/ 后能被 weasyprint 正确解析；渲染完成后删除临时文件。
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHAPTERS = ROOT / "chapters"
OUT_HTML = ROOT / ".comfyui-cookbook.html"
OUT_PDF = ROOT / "ComfyUI-Cookbook.pdf"

files = sorted(CHAPTERS.glob("[0-9][0-9]-*.md")) + [CHAPTERS / "appendix-quick-reference.md"]
assert len(files) == 17, f"期望 17 个文件，实际 {len(files)}"

LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\((?!https?://)([^)]+)\)")
ANGLE_RE = re.compile(r"<([^<>\n]+)>")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
LT = "@@COMLT@@"
GT = "@@COMGT@@"


def protect_line(line: str) -> str:
    """去掉本地 .md 链接，但保留图片引用；尖括号用占位符保护。"""
    line = LINK_RE.sub(r"\1", line)
    return ANGLE_RE.sub(lambda m: LT + m.group(1) + GT, line)


def preprocess(text: str) -> str:
    out: list[str] = []
    in_code = False
    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_code = not in_code
            out.append(line)
            continue
        if in_code:
            out.append(line)
            continue
        out.append(protect_line(line))
    return "\n".join(out)


CSS = r"""
@page {
  size: A4;
  margin: 20mm 17mm 18mm 17mm;
  @top-left {
    content: "ComfyUI 实战 Cookbook";
    font-family: "Hiragino Sans GB", sans-serif;
    font-size: 8pt; color: #8a94a6;
  }
  @top-right {
    content: string(chapter);
    font-family: "Hiragino Sans GB", sans-serif;
    font-size: 8pt; color: #8a94a6;
  }
  @bottom-right {
    content: "第 " counter(page) " 页";
    font-family: "Hiragino Sans GB", sans-serif;
    font-size: 8pt; color: #8a94a6;
  }
}
@page cover {
  margin: 0;
  @top-left { content: none; }
  @top-right { content: none; }
  @bottom-right { content: none; }
}
html { font-family: "Hiragino Sans GB", "Heiti SC", "Arial Unicode MS", sans-serif; }
body { margin: 0; font-size: 9.6pt; line-height: 1.55; color: #20242c; }
.cover {
  page: cover; break-after: page; box-sizing: border-box;
  height: 297mm; padding: 34mm 24mm 20mm 24mm;
  background: linear-gradient(155deg, #101b31 0%, #1d3a63 55%, #2b6cb0 100%);
  color: #ffffff;
}
.cover .kicker { font-size: 10pt; letter-spacing: 2pt; color: #9fc2ee; }
.cover .rule { width: 42mm; height: 2pt; background: #63b3ed; margin: 10mm 0 16mm 0; }
.cover .title { font-size: 34pt; font-weight: 700; line-height: 1.25; }
.cover .subtitle { font-size: 15pt; color: #cfe0f6; margin-top: 8mm; }
.cover .stats { font-size: 10.5pt; color: #dbe8fa; margin-top: 26mm; line-height: 2; }
.cover .note {
  position: absolute; bottom: 22mm; left: 24mm; right: 24mm;
  border-top: 0.5pt solid #6f93c4; padding-top: 5mm;
  font-size: 8.6pt; color: #b9cde8; line-height: 1.7;
}
.toc { break-after: page; }
.toc .toc-title { font-size: 22pt; font-weight: 700; color: #1d3a63; border-bottom: 2pt solid #2b6cb0; padding-bottom: 4mm; }
.toc .toc-sub { font-size: 9.5pt; color: #5a6678; margin: 4mm 0 10mm 0; }
.toc ol { list-style: none; padding: 0; margin: 0; }
.toc li { font-size: 10pt; margin: 3.2mm 0; border-bottom: 0.4pt dotted #d9dee7; padding-bottom: 2mm; }
.toc li a { color: #1d3a63; text-decoration: none; }
.toc li a::after { content: leader('.') target-counter(attr(href), page); color: #6b7688; font-size: 9pt; }
.toc .toc-meta { color: #8a94a6; font-size: 8.5pt; margin-left: 3mm; }
h1 {
  font-size: 19pt; color: #16294a; break-before: page; break-after: avoid;
  border-bottom: 2pt solid #2b6cb0; padding-bottom: 2.5mm; margin: 0 0 5mm 0;
  bookmark-level: 1; string-set: chapter content();
}
h2 {
  font-size: 13pt; color: #1d3a63; margin: 7mm 0 2.5mm 0;
  break-after: avoid; bookmark-level: 2;
}
h3 {
  font-size: 11.2pt; color: #22385c; margin: 6mm 0 2mm 0;
  break-after: avoid; bookmark-level: 3;
}
h4 { font-size: 10pt; color: #31456b; margin: 4mm 0 2mm 0; break-after: avoid; }
p { margin: 1.6mm 0; text-align: justify; }
strong { color: #14294a; }
a { color: #2b6cb0; text-decoration: none; }
blockquote {
  background: #f4f8fd; border-left: 2.5pt solid #8fb3de;
  padding: 2.5mm 4mm; margin: 3mm 0; font-size: 9pt; color: #3a4759;
}
blockquote p { margin: 1.2mm 0; }
ul, ol { margin: 2mm 0 3mm 0; padding-left: 7mm; }
li { margin: 1mm 0; }
hr { border: none; border-top: 0.5pt solid #d9dee7; margin: 5mm 0; }
table {
  width: 100%; border-collapse: collapse; margin: 3mm 0 5mm 0; font-size: 8.3pt;
}
th, td {
  border: 0.5pt solid #cbd5e0; padding: 1.6mm 2mm;
  vertical-align: top; overflow-wrap: anywhere;
}
th { background: #eaf1fa; color: #1d3a63; font-weight: 700; }
tr { break-inside: avoid; }
code {
  font-family: "Menlo", "Hiragino Sans GB", "Heiti SC", "Arial Unicode MS", monospace;
  font-size: 8.4pt; background: #eef1f5; padding: 0 1mm; overflow-wrap: anywhere;
}
pre {
  font-family: "Menlo", "Hiragino Sans GB", "Heiti SC", "Arial Unicode MS", monospace;
  background: #f6f8fa; border: 0.5pt solid #dde2e7; border-left: 2.5pt solid #38a169;
  padding: 2.5mm 3mm; margin: 3mm 0; font-size: 8pt; line-height: 1.45;
  white-space: pre-wrap; overflow-wrap: anywhere; break-inside: avoid;
}
pre code { background: none; padding: 0; font-size: 8pt; }
.img-box {
  text-align: center; margin: 4mm 0 1.5mm 0;
  break-inside: avoid; break-after: avoid;
}
.img-box img { max-width: 100%; max-height: 158mm; height: auto; }
p.img-cap {
  font-size: 8.2pt; line-height: 1.5; color: #5a6678;
  text-align: left; margin: 0 0 5mm 0; break-inside: avoid;
}
p.img-cap em { font-style: normal; }
.cover .note code { background: none; color: #dbe8fa; padding: 0; }
.book-body { page: auto; }
"""


def count_bookmarks(outline) -> int:
    total = 0
    for item in outline:
        if isinstance(item, list):
            total += count_bookmarks(item)
        else:
            total += 1
    return total


def main() -> None:
    parts: list[str] = []
    toc_entries: list[tuple[str, str, int]] = []

    for idx, path in enumerate(files, start=1):
        anchor = f"ch-{idx:02d}"
        text = preprocess(path.read_text(encoding="utf-8"))
        h1 = next((l[2:].strip() for l in text.splitlines() if l.startswith("# ")), path.stem)
        recipe_count = len(re.findall(r"^### R\d{2}-\d{2}", text, flags=re.M))
        toc_entries.append((anchor, h1, recipe_count))
        parts.append(text)

    combined = "\n\n".join(parts)
    md_path = Path("/tmp/comfyui-cookbook.md")
    md_path.write_text(combined, encoding="utf-8")
    result = subprocess.run(
        [
            "pandoc",
            "-f",
            "markdown+header_attributes+pipe_tables+fenced_code_blocks-raw_html-tex_math_dollars-implicit_figures",
            "-t", "html5", "--no-highlight", "--wrap=none", str(md_path),
        ],
        capture_output=True, text=True, check=True,
    )
    body = result.stdout.replace(LT, "&lt;").replace(GT, "&gt;")
    body = body.replace('src="../images/', 'src="images/')
    body = re.sub(r"<p>(<img[^>]*>)</p>", r'<p class="img-box">\1</p>', body)
    body = re.sub(
        r"<p><em>(图\s*\d+-\d+.*?)</em></p>",
        r'<p class="img-cap"><em>\1</em></p>',
        body,
        flags=re.S,
    )

    for src in re.findall(r'<img[^>]*src="([^"]+)"', body):
        image = (ROOT / src).resolve()
        if not image.is_file():
            raise SystemExit(f"图片缺失：{src}")

    h1_counter = [0]

    def stamp_h1(match) -> str:
        h1_counter[0] += 1
        tag = match.group(0)
        ident = f'id="ch-{h1_counter[0]:02d}"'
        if "id=" in tag:
            return re.sub(r'id="[^"]*"', ident, tag)
        return tag.replace("<h1", f"<h1 {ident}", 1)

    body = re.sub(r"<h1[^>]*>", stamp_h1, body)
    assert h1_counter[0] == len(files), f"h1 数量异常: {h1_counter[0]}"

    toc_items = []
    for anchor, title, count in toc_entries:
        meta = f"{count} 个 Recipe" if count else "速查表"
        toc_items.append(
            f'<li><a href="#{anchor}">{title}</a><span class="toc-meta">{meta}</span></li>'
        )
    toc_html = "\n".join(toc_items)

    total_recipes = sum(c for _, _, c in toc_entries)
    cover = f"""
<section class="cover">
  <div class="kicker">COMFYUI · 工程实践手册</div>
  <div class="rule"></div>
  <div class="title">ComfyUI<br/>实战 Cookbook</div>
  <div class="subtitle">从安装选型到 AI 短剧工业化管线</div>
  <div class="stats">
    6 篇 &nbsp;·&nbsp; 16 章 &nbsp;·&nbsp; {total_recipes} 个 Recipe &nbsp;·&nbsp; 附录 A1–A3<br/>
    资料核验基准：2026-11-25<br/>
    基于 ComfyUI 官方中文文档与主仓源码核验
  </div>
  <div class="note">
    阅读边界：本书未运行本地工作流、未生成可运行 JSON 示例；所有 <code>.json</code> 均为占位路径，
    标注「待实机核验」的结论未经真实 GPU / 实例验证。书中界面截图均引自 ComfyUI 官方文档，
    并非本书实机运行结果。模型与代码许可、付费 Partner 节点的成本边界请在各 Recipe 中单独核对。
  </div>
</section>
"""
    toc = f"""
<section class="toc">
  <div class="toc-title">目 录</div>
  <div class="toc-sub">全书 6 篇 · 16 章 · {total_recipes} 个 Recipe · 附录 A1–A3 ｜ 页码由 PDF 自动生成</div>
  <ol>{toc_html}</ol>
</section>
"""
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<title>ComfyUI 实战 Cookbook</title>
<meta name="author" content="mylib cookbook"/>
<style>{CSS}</style></head>
<body>
{cover}
{toc}
<div class="book-body">{body}</div>
</body></html>"""

    OUT_HTML.write_text(doc, encoding="utf-8")
    print(f"HTML: {OUT_HTML} ({OUT_HTML.stat().st_size} bytes)")
    print(f"章节: {len(files)} / Recipe: {total_recipes} / 图片: {body.count('<img ')}")

    weasyprint = shutil.which("weasyprint")
    if not weasyprint:
        raise SystemExit("未找到 weasyprint CLI；请先安装后再运行")
    subprocess.run([weasyprint, str(OUT_HTML), str(OUT_PDF)], check=True)
    OUT_HTML.unlink(missing_ok=True)

    from pypdf import PdfReader

    reader = PdfReader(str(OUT_PDF))
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    print(f"PDF : {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")
    print(f"页数: {len(reader.pages)} / 书签: {count_bookmarks(reader.outline)}")
    print(f"文本层自检: 围栏残留={text.count('```')}, 实体残留={text.count('&lt;')}, 中文乱码标记={text.count('待待待')}")


if __name__ == "__main__":
    main()
