"""一次性引导：把 R1 正文 paper_r1/main.tex 转成中英对照工作流的英文真源 paper_r1/en.md。
转完以后 en.md / zh.md 才是迭代期真源；不要再从 .tex 反复覆盖（脚本拒绝覆盖已存在的 en.md，除非加 --force）。
块格式见 ~/.ai-shared/skills/share-sci-write/scripts/build_bilingual_html.py：空行分块，<!-- id:名 --> 配对中英。
- 图：一个无 id 的 `@fig 路径 | captions/空文件 | Fig. N` 行（只在 zh.md 生效），后跟 id=cap-figN 的图注块。
- 表：id=cap-tabN 的表注块 + id=tbl-tabN 的管道表块（网页由 paper_bilingual_r1.py 渲染成整宽表格）。
- 引用按 main_clean.bbl 顺序编号为 [n]，文末附参考文献表。交叉引用按 main_clean.aux 解析。
用法: python scripts/paper_tex2md_r1.py [--force]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "paper_r1"


def braced(s, i):
    """s[i] == '{'；返回 (内容, 右括号后位置)。"""
    d = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            d += 1
        elif s[j] == "}":
            d -= 1
            if d == 0:
                return s[i + 1:j], j + 1
    raise ValueError(s[i:i + 80])


def sub_cmd(s, name, fn, nargs=1):
    out, i = [], 0
    pat = re.compile(r"\\" + name + r"(?![A-Za-z])\s*(\[[^\]]*\])?\s*")
    while True:
        m = pat.search(s, i)
        if not m:
            out.append(s[i:]); break
        out.append(s[i:m.start()])
        j, args = m.end(), []
        for _ in range(nargs):
            while s[j] == " ":
                j += 1
            a, j = braced(s, j)
            args.append(a)
        out.append(fn(*args))
        i = j
    return "".join(out)


def load():
    tex = (P / "main.tex").read_text()
    tex = re.sub(r"\\inputtab\{([^}]*)\}", lambda m: (P / m.group(1)).read_text(), tex)
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    labels = {}
    for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{(.*?)\}\{", (P / "main_clean.aux").read_text()):
        labels[m.group(1)] = m.group(2).replace("\\mbox  {", "").replace("}", "")
    bib = re.findall(r"\\bibitem\{([^}]*)\}\n(.*?)(?=\n\n|\n\\end\{thebibliography\})", (P / "main_clean.bbl").read_text(), re.S)
    return tex, labels, bib


def mathfix(m):
    m = m.replace("\\Firm", "\\operatorname{Firm}").replace("\\med", "\\operatorname{med}")
    m = re.sub(r"\\(big|Big|bigg)(?=[()\[\]|])", "", m)
    m = m.replace("\\!", "").replace("~", " ")
    return m


def make_text(cites, labels):
    def text(s):
        s = s.strip()
        s = sub_cmd(s, "rev", lambda a: a)
        s = sub_cmd(s, "IEEEPARstart", lambda a, b: a + b, 2)
        s = sub_cmd(s, "cite", lambda a: "[" + ", ".join(str(cites[k.strip()]) for k in a.split(",")) + "]")
        s = sub_cmd(s, "ref", lambda a: labels[a])
        s = sub_cmd(s, "eqref", lambda a: f"({labels[a]})")
        s = sub_cmd(s, "label", lambda a: "")
        s = sub_cmd(s, "textit", lambda a: a)
        s = sub_cmd(s, "emph", lambda a: a)
        s = sub_cmd(s, "textbf", lambda a: "**" + a + "**")
        for a_, b_ in (("$^\\S$", "§"), ("$^\\P$", "¶"), ("$^\\ddagger$", "‡"), ("$^\\dagger$", "†"), ("$^{*}$", "*"),
                       ("$^{\\dagger}$", "†"), ("$^*$", "*")):
            s = s.replace(a_, b_)
        parts = re.split(r"(\$\$.*?\$\$|\$[^$]*\$)", s, flags=re.S)
        out = []
        for p in parts:
            if p.startswith("$"):
                out.append(mathfix(p)); continue
            p = p.replace("---", "—").replace("--", "–").replace("``", "“").replace("''", "”")
            p = p.replace("~", " ").replace("\\%", "%").replace("\\&", "&").replace("\\_", "_")
            p = p.replace("\\S", "§").replace("\\P", "¶").replace("{\\aa}", "å").replace("\\aa", "å")
            p = p.replace("\\ ", " ").replace("\\,", " ")
            for a_, b_ in (("\\`a", "à"), ("\\^o", "ô"), ("\\'e", "é"), ("\\vs", "š"), ("\\L ", "Ł"), ("\\L", "Ł")):
                p = p.replace(a_, b_)
            p = re.sub(r"\\(footnotesize|centering|raggedright|small)\b\s*", "", p)
            p = re.sub(r"\s+", " ", p)
            out.append(p)
        return "".join(out).strip()
    return text


def tab_rows(body, text):
    body = re.sub(r"\\(toprule|midrule|bottomrule)", "", body)
    body = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", body)
    rows = []
    for r in re.split(r"\\\\", body):
        r = r.strip()
        if not r:
            continue
        cells = []
        for c in re.split(r"(?<!\\)&", r):
            c = c.strip()
            m = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", c, re.S)
            if m:
                cells += [text(m.group(2))] + [""] * (int(m.group(1)) - 1)
            else:
                c = re.sub(r"\\multirow\{[^}]*\}\{[^}]*\}\{(.*)\}$", r"\1", c, flags=re.S)
                cells.append(text(c))
        rows.append(cells)
    return rows


def main():
    out = P / "en.md"
    if out.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{out} exists; en.md is the source of truth now (use --force to overwrite)")
    tex, labels, bib = load()
    cites = {k: n for n, (k, _) in enumerate(bib, 1)}
    text = make_text(cites, labels)
    (P / "captions").mkdir(exist_ok=True)
    (P / "captions" / "empty.txt").write_text(" \n")
    B = []                                          # (id, 内容)

    def add(i, t):
        B.append((i, t))

    title = re.search(r"\\title\{(.*?)\}\n", tex, re.S).group(1)
    add("title", "# " + text(title))
    add("authors", "Yongan Zhang, Zhihan Qiu, Yizheng Li, and Youzhuang Sun (corresponding author)")
    add("h-abstract", "## Abstract")
    add("abstract", text(re.search(r"\\begin\{revblock\}(.*?)\\end\{revblock\}", re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1), re.S).group(1)))
    add("h-keywords", "## Index Terms")
    add("keywords", text(re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", tex, re.S).group(1)))
    body = tex[tex.index("\\section{Introduction}"):tex.index("\\bibliographystyle")]
    body = body.replace("\\begin{revblock}", "").replace("\\end{revblock}", "")
    # 按环境与段落切分
    tok = re.compile(r"(\\begin\{(figure\*?|table\*?|equation|align|enumerate)\}.*?\\end\{\2\}|\\section\*?\{[^}]*\}|\\subsection\{[^}]*\}|\n\s*\n)", re.S)
    pieces, i = [], 0
    for m in tok.finditer(body):
        pieces.append(body[i:m.start()]); pieces.append(m.group(1)); i = m.end()
    pieces.append(body[i:])
    sec, sub, npara, nfig, ntab, neq, eqn = 0, 0, 0, 0, 0, 0, 0
    roman = ["", "I", "II", "III", "IV", "V", "VI", "VII"]
    for p in pieces:
        if not p or not p.strip():
            continue
        ps = p.strip()
        m = re.match(r"\\section(\*?)\{([^}]*)\}", ps)
        if m:
            if m.group(1):
                add("h-data", "## " + text(m.group(2)))
            else:
                sec += 1; sub = 0
                add(f"h-s{sec}", f"## {roman[sec]}. {text(m.group(2))}")
            continue
        m = re.match(r"\\subsection\{([^}]*)\}", ps)
        if m:
            sub += 1
            add(f"h-s{sec}{chr(96 + sub)}", f"### {chr(64 + sub)}. {text(m.group(1))}")
            continue
        m = re.match(r"\\begin\{(figure\*?|table\*?|equation|align|enumerate)\}(.*)\\end\{\1\}", ps, re.S)
        if m:
            env, inner = m.group(1), m.group(2)
            if env.startswith("figure"):
                nfig += 1
                g = re.search(r"\\includegraphics(\[[^\]]*\])?\{([^}]*)\}", inner).group(2)
                cap, _ = braced(inner, inner.index("\\caption") + 8)
                add(None, f"@fig figures/{g}.png | captions/empty.txt | Fig. {nfig}")
                add(f"cap-fig{nfig}", f"Fig. {nfig}. {text(cap)}")
            elif env.startswith("table"):
                ntab += 1
                cap, _ = braced(inner, inner.index("\\caption") + 8)
                add(f"cap-tab{ntab}", f"Table {roman[ntab]}. {text(cap)}")
                tb = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", inner, re.S).group(1)
                rows = tab_rows(tb, text)
                w = max(len(r) for r in rows)
                lines = ["| " + " | ".join(r + [""] * (w - len(r))) + " |" for r in rows]
                note = inner[inner.index("\\end{tabular}") + 13:]
                note = re.sub(r"^\}?\\\\\[2pt\]", "", note.strip()).strip()
                add(f"tbl-tab{ntab}", "\n".join(lines))
                if text(note):
                    add(f"note-tab{ntab}", "Note: " + text(note))
            elif env == "enumerate":
                for k, it in enumerate(re.split(r"\\item", inner)[1:], 1):
                    add(f"p-s{sec}-contrib{k}", f"({k}) {text(it)}")
            else:
                eq = inner.strip()
                lab = re.findall(r"\\label\{([^}]*)\}", eq)
                eq = re.sub(r"\\label\{[^}]*\}", "", eq).strip()
                if env == "align":
                    eq = "\\begin{aligned}" + eq.replace("&=", "&=") + "\\end{aligned}"
                k_ = 2 if env == "align" else 1
                nums = ", ".join(f"({eqn + 1 + q})" for q in range(k_))
                for q, l in enumerate(lab):
                    assert labels[l] == str(eqn + 1 + q), (l, labels[l], eqn)
                eqn += k_
                neq += 1
                add(f"eq{neq}", "$$" + mathfix(eq) + "$$" + (f" {nums}" if nums else ""))
            continue
        if not text(ps):
            continue
        npara += 1
        add(f"p-s{sec}{chr(96 + sub) if sub else ''}-{npara}", text(ps))
    add("h-refs", "## References")
    for n, (k, e) in enumerate(bib, 1):
        e = re.sub(r"\\hskip[^\\]*\\relax", " ", e)
        e = re.sub(r"\\BIBentry\w+", "", e)
        e = sub_cmd(e, "emph", lambda a: a)
        e = sub_cmd(e, "url", lambda a: a)
        e = sub_cmd(e, "bibinfo", lambda a, b: b, 2)
        e = e.replace("\\newblock", "").replace("{", "").replace("}", "")
        add(f"ref{n}", f"[{n}] " + text(e))
    # 段落 id 去重（同节多段）
    seen, items = set(), []
    for i, t in B:
        if i:
            base, k = i, 1
            while i in seen:
                k += 1; i = f"{base}-{k}"
            seen.add(i)
        items.append((i, t))
    out.write_text("\n\n".join((f"<!-- id:{i} -->\n{t}" if i else t) for i, t in items) + "\n")
    print(f"blocks {len(items)}, figures {nfig}, tables {ntab}, equations {neq}, refs {len(bib)}")


if __name__ == "__main__":
    main()
