"""R1 中英对照审阅稿：paper_r1/en.md + zh.md -> paper_r1/paper_bilingual_en_zh.html（单文件，图片内嵌）与 paper_bilingual_en_zh.md。
网页主体由共享脚本 build_bilingual_html.py 生成；本脚本只做三件项目专用的后处理：
  1) id 以 tbl- 开头的管道表块渲染为整宽 HTML 表格（取英文块），2) 参考文献块整宽单列显示，3) 图片转 base64 内嵌。
子命令：
  assemble-zh   首次把 /tmp/zhwork/zh_part*.md 的译文按 en.md 顺序拼成 zh.md（zh.md 已存在则拒绝）
  build         生成网页与纯文本稿（不改 .tex、不编译 PDF）
用法: python scripts/paper_bilingual_r1.py build
"""
from __future__ import annotations

import base64
import html
import importlib.util
import re
import subprocess
import sys
import tempfile
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "paper_r1"
SHARED = Path.home() / ".ai-shared/skills/share-sci-write/scripts/build_bilingual_html.py"
TITLE = "TGRS-2026-03866 R1 中英对照审阅稿"
HEAD_FIRST = {"Method", "Scenario", "Variant", "Model"}


def shared():
    spec = importlib.util.spec_from_file_location("bil", SHARED)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def raw_blocks(path):
    return [b.strip() for b in re.split(r"\n\s*\n", Path(path).read_text().strip())]


def bid(b):
    m = re.match(r"<!-- id:([\w.-]+) -->", b)
    return m.group(1) if m else None


def assemble_zh():
    out = P / "zh.md"
    if out.exists():
        raise SystemExit("zh.md exists; it is the source of truth now")
    tr = {}
    for f in sorted(Path("/tmp/zhwork").glob("zh_part*.md")):
        for b in raw_blocks(f):
            tr[bid(b)] = b
    res, miss = [], []
    for b in raw_blocks(P / "en.md"):
        i = bid(b)
        if i is None or re.match(r"(ref\d+|tbl-|h-refs)", i):
            res.append(b if i != "h-refs" else "<!-- id:h-refs -->\n## 参考文献")
        elif i in tr:
            res.append(tr[i])
        else:
            miss.append(i)
    if miss:
        raise SystemExit(f"untranslated blocks: {miss}")
    out.write_text("\n\n".join(res) + "\n")
    print(f"zh.md blocks {len(res)}")


def cell(b, t):
    t = t.strip()
    bold = t.startswith("**") and t.endswith("**") and len(t) > 4
    s = b.inline(t[2:-2] if bold else t)
    return f"<b>{s}</b>" if bold else s


def table_html(b, md):
    rows = [[c for c in ln.strip().strip("|").split(" | ")] for ln in md.splitlines() if ln.startswith("|")]
    rows = [[c.strip() for c in r] for r in rows]
    nh = next(k for k, r in enumerate(rows) if r[0] in HEAD_FIRST) + 1
    out = ['<div class="tblwrap"><table class="tbl">']
    for k, r in enumerate(rows):
        tag = "th" if k < nh else "td"
        if k >= nh and all(not c for c in r[1:]):
            out.append(f'<tr class="grp"><td colspan="{len(r)}">{cell(b, r[0])}</td></tr>'); continue
        tds, j = [], 0
        while j < len(r):
            span = 1
            if k < nh and r[j]:
                while j + span < len(r) and not r[j + span] and k < nh - 1:
                    span += 1
            cs = f' colspan="{span}"' if span > 1 else ""
            tds.append(f"<{tag}{cs}>{cell(b, r[j])}</{tag}>")
            j += span
        out.append(("<tr class=\"hdlast\">" if k == nh - 1 else "<tr>") + "".join(tds) + "</tr>")
    out.append("</table></div>")
    return "".join(out)


CSS_EXTRA = """
.tblwrap{overflow-x:auto;margin:6px 0 14px}.tbl{border-collapse:collapse;font-family:"Times New Roman",serif;font-size:13.5px;margin:auto}
.tbl th,.tbl td{padding:2px 7px;text-align:center;white-space:nowrap}.tbl td:first-child,.tbl th:first-child{text-align:left}
.tbl tr:first-child th{border-top:1.5px solid #222}.tbl tr:last-child td{border-bottom:1.5px solid #222}
.tbl tr.hdlast th{border-bottom:1px solid #222}.tbl tr.grp td{font-style:italic;text-align:left;border-top:1px solid #aaa}
.ref{font-family:"Times New Roman",serif;font-size:13.5px;padding:1px 4px}
"""


def build():
    b = shared()
    en = {bid(x): x for x in raw_blocks(P / "en.md") if bid(x)}
    with tempfile.TemporaryDirectory() as td:
        site = Path(td) / "site"
        r = subprocess.run([sys.executable, str(SHARED), "build", str(P / "zh.md"), str(P / "en.md"), "--base", str(P),
                            "--out", str(site), "--title", TITLE], capture_output=True, text=True)
        print(r.stdout.strip(), r.stderr.strip())
        if r.returncode:
            raise SystemExit(r.returncode)
        page = (site / "index.html").read_text()

        def repl(m):
            i = m.group(1)
            body = en[i].split("\n", 1)[1]
            if i.startswith("tbl-"):
                return f'<section id="{i}">{table_html(b, body)}</section>'
            return f'<section class="ref" id="{i}">{b.inline(body)}</section>'

        page = re.sub(r'<section class="pair[^"]*" id="((?:ref\d+|tbl-[\w-]+))">.*?</section>', repl, page, flags=re.S)
        page = page.replace("</style>", CSS_EXTRA + "</style>", 1)
        for img in sorted((site / "assets").glob("*.jpg")):
            data = base64.b64encode(img.read_bytes()).decode()
            page = page.replace(f'src="assets/{img.name}"', f'src="data:image/jpeg;base64,{data}"')
        page = page.replace('<a href="paper.md">paper.md</a>', '<a href="paper_bilingual_en_zh.md">paper_bilingual_en_zh.md</a>')
        page = page.replace('href="paper.md"', 'href="paper_bilingual_en_zh.md"')
        (P / "paper_bilingual_en_zh.html").write_text(page)
        md = (site / "paper.md").read_text().replace("(assets/figure-", "(figure-")
        (P / "paper_bilingual_en_zh.md").write_text(md)
    assert "assets/" not in page
    print(f"html {len(page.encode()) / 1e6:.1f} MB -> {P / 'paper_bilingual_en_zh.html'}")


if __name__ == "__main__":
    {"assemble-zh": assemble_zh, "build": build}[sys.argv[1]]()
