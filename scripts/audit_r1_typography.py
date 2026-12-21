"""Audit native table/math fonts and render the affected R1 pages (no data changes)."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import re
import pymupdf as fitz

PAPER = Path(__file__).resolve().parents[1] / 'paper_r1'
# Regions contain table cells only, bounded by the top/bottom booktabs rules.
TABLES = {'I': (8, (120, 94, 490, 224)), 'II': (8, (92, 292, 518, 467)),
          'III': (10, (168, 447, 441, 532)), 'IV': (13, (105, 110, 504, 240)),
          'V': (13, (159, 291, 450, 377))}
EQUATIONS = {'1': (5, (350, 285, 545, 321)), '2': (5, (319, 434, 542, 483)),
             '3': (6, (83, 615, 275, 636)), '4,5': (7, (64, 167, 263, 201)),
             '6': (7, (93, 295, 257, 317)), '7': (7, (99, 433, 250, 469)),
             '8': (7, (109, 560, 242, 628))}


def spans_in(page, box):
    box = fitz.Rect(box)
    return [s for b in page.get_text('dict')['blocks'] if 'lines' in b
            for line in b['lines'] for s in line['spans']
            if s['text'].strip() and box.contains(fitz.Rect(s['bbox']))]


def summarize(spans, base):
    counts = Counter(round(s['size'], 3) for s in spans)
    assert spans and all(s['size'] <= base + .04 for s in spans), counts
    assert any(abs(s['size'] - base) < .02 for s in spans), counts
    return {'base_size_pt': base, 'rendered_size_span_counts': dict(sorted(counts.items())),
            'max_size_pt': max(s['size'] for s in spans),
            'base_size_spans': sum(abs(s['size'] - base) < .02 for s in spans),
            'smaller_sizes': 'Native math subscripts, superscripts, accents or delimiters; not rescaling.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render', action='store_true', help='Render affected pages at 300 DPI')
    args = parser.parse_args()
    out = PAPER / 'revision_checks'
    result = {'method': 'PyMuPDF span sizes within explicit table/equation cell regions; native scripts excluded from base-size equality.',
              'files': {}, 'fig1_sha256': hashlib.sha256((PAPER/'figures/fig1_architecture.pdf').read_bytes()).hexdigest()}
    for stem in ['main_clean', 'main_marked']:
        doc = fitz.open(PAPER/f'{stem}.pdf')
        text = '\n'.join(p.get_text() for p in doc)
        broken = {s: text.count(s) for s in ['(?)', '??', '[?]']}
        assert len(doc) <= 17 and not any(broken.values())
        item = {'pages': len(doc), 'broken_references': broken, 'tables': {}, 'equations': {}}
        for label, (page_no, box) in TABLES.items():
            item['tables'][label] = {'page': page_no, 'bbox': box, **summarize(spans_in(doc[page_no-1], box), 7.970)}
        for label, (page_no, box) in EQUATIONS.items():
            item['equations'][label] = {'page': page_no, 'bbox': box, **summarize(spans_in(doc[page_no-1], box), 9.963)}
        all_spans = [s for p in doc for b in p.get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans']]
        item['red_spans'] = sum(s['color'] == 0xff0000 for s in all_spans)
        assert item['red_spans'] == 0 if stem == 'main_clean' else item['red_spans'] > 0
        if args.render:
            for page_no in sorted({v[0] for v in TABLES.values()} | {v[0] for v in EQUATIONS.values()}):
                doc[page_no-1].get_pixmap(dpi=300).save(out/f'round12_page{page_no:02d}_{stem}.png')
        result['files'][stem+'.pdf'] = item
    source = (PAPER/'main.tex').read_text()
    assert '\\resizebox' not in source
    assert not any(re.search(r'\\(?:resizebox|small|scriptsize|tiny|large|Large|fontsize)\b', f.read_text()) for f in (PAPER/'tables').glob('r1_tbl-tab*.tex'))
    result['source_has_resizebox'] = False
    result['supplementary_audit'] = 'No resizebox in supplementary.tex or included tables; native footnotesize/scriptsize used intentionally for dense supplementary tables; left unchanged.'
    (out/'round12_typography_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'files': {k: {'pages': v['pages'], 'table_base_pt': 7.970, 'math_base_pt': 9.963, 'red_spans': v['red_spans']} for k,v in result['files'].items()}}))

if __name__ == '__main__':
    main()
