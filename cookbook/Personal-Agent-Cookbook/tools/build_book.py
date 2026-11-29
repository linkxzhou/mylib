import re,glob,markdown,os
os.chdir(os.path.dirname(os.path.abspath(__file__))+'/..')
readme=open('README.md').read()
# keep README up to (not incl.) 目录结构 section; drop links to book files
intro=readme.split('## 目录结构')[0].replace('chapters/','#ch-').replace('另有合并版 [book.md](book.md) 与 PDF 版 [book.pdf](book.pdf)。\n','')
intro=re.sub(r'\(#ch-([0-9]+)[^)]*\.md\)',r'(#ch-\1)',intro)
parts=[intro]
for f in sorted(glob.glob('chapters/*.md')):
    n=os.path.basename(f)[:2]
    t=open(f).read().replace('../images/','images/')
    if n=='01': parts.append('\n\n# 上篇　Personal / Always-on Agent 原理\n\n> 第 1–9 章：讲清楚一个"永远在线的 AI 同事"是怎么被设计出来的。\n')
    if n=='10': parts.append('\n\n# 下篇　Grok Bot 实战用例\n\n> 第 10–22 章：把 Grok Bot 当作上篇原则的真实世界案例。每章开头的"对应原理"指回上篇。\n')
    parts.append(f'\n\n<a id="ch-{n}"></a>\n\n'+t)
book='\n\n---\n'.join(parts)
open('book.md','w').write(book)
html=markdown.markdown(book,extensions=['tables','fenced_code','toc','sane_lists'])
css='''@page{size:A4;margin:18mm 16mm}
body{font-family:"Noto Sans CJK SC","Noto Sans SC",sans-serif;font-size:10.5pt;line-height:1.75;color:#1B2A3A;background:#F6F3EC}
h1{font-size:20pt;page-break-before:always;border-bottom:2px solid #1E7A6B;padding-bottom:4px;color:#1B2A3A}
h1:first-of-type{page-break-before:avoid}
h2{font-size:14pt;color:#1B2A3A;margin-top:1.4em}h3{font-size:12pt;color:#1B2A3A}
img{max-width:100%;max-height:215mm;object-fit:contain;display:block;margin:10px auto;page-break-inside:avoid}
table{border-collapse:collapse;width:100%;font-size:9pt;margin:8px 0;page-break-inside:auto}
th,td{border:1px solid #C9C3B8;padding:3px 6px;vertical-align:top}th{background:#E4F2EE}
pre{background:#EEEAE2;border:1px solid #D9D3C8;padding:8px;font-size:8.5pt;white-space:pre-wrap;word-break:break-all;page-break-inside:avoid}
code{font-family:"Noto Sans Mono CJK SC","DejaVu Sans Mono",monospace;font-size:9pt}
blockquote{border-left:4px solid #1E7A6B;margin:8px 0;padding:2px 12px;color:#4E5D6C;background:#F1EEE6}
hr{border:none;border-top:1px dashed #C9C3B8}
a{color:#1E7A6B;text-decoration:none}'''
open('book.html','w').write(f'<!doctype html><html><head><meta charset="utf-8"><title>Personal Agent Little Cookbook</title><style>{css}</style></head><body>{html}</body></html>')
print('ok',len(book))
