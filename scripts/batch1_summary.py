"""批 1 验证集汇总（只读 val 10 口井的预测，不读任何测试井）。

用法: .venv/bin/python scripts/batch1_summary.py --cand v6b   [--screen v6a,v6b,v6c,v6d]
输出: reports/eval/batch1_val_metrics.csv（逐模型×场景×目标×井，种子平均）、batch1_val_table.csv（含 Wilcoxon+Holm）、
      batch1_val_screen.csv（筛选阶段：s0、s1 两种子）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rv2 import data, masks  # noqa: E402
from rv2.windows import assemble  # noqa: E402

E = ROOT / "reports" / "eval"
SCEN = ["S0_point", "S1_1m", "S1_3m", "S1_5m", "S1_10m", "S2_20m", "S2_50m", "S2_100m", "S3_natural",
        "S6_onesided_10m", "S6_onesided_50m", "S7_whole", "S1_5m_spiky", "S2_20m_spiky",
        "S2_20m_xn0.1", "S2_20m_xn0.2", "S2_20m_xn0.4", "S2_20m_xn0.8"]
FIXED = {"线性插值": None, "Transformer": "v3_transformer", "SAITS": "v3_saits", "STKF-无任何ST": "v3_STKF_noST",
         "STKF-只保留小波ST": "v5_STKF_w", "STKF-旧版(v5)": "v5_STKF_hw"}


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def per_well(ds, vm, segs, fam: str | None, seeds) -> pd.DataFrame:
    rows = []
    for scen in SCEN:
        base = masks.SCENARIOS[scen].get("base", scen)
        if fam is None:
            preds = [None]
        else:
            fs = [ROOT / "runs" / f"{fam}_s{s}" / "preds" / f"{scen}.npz" for s in seeds]
            fs = [f for f in fs if f.exists()]
            if not fs:
                continue
            preds = [np.load(f) for f in fs]
        for k, P in enumerate(preds):
            acc = {}
            for sid, gap in vm[base].items():
                seg = segs[sid]
                yt = ds.norm.y_inv(seg.y)
                if P is None:
                    if scen.startswith("S7"):
                        continue
                    x = assemble(seg, gap, y=masks.corrupt_y(seg, scen))
                    pr = ds.norm.y_inv(x[:, 10:12])
                else:
                    pr = P[sid]
                for t in range(2):
                    m = gap & seg.y_eval[:, t]
                    if not m.any():
                        continue
                    e = pr[m, t] - yt[m, t]
                    a = acc.setdefault((seg.well, t), [0.0, 0.0, 0])
                    a[0] += float((e ** 2).sum()); a[1] += float(np.abs(e).sum()); a[2] += int(m.sum())
            for (w, t), (sse, sae, n) in acc.items():
                rows.append({"scenario": scen, "target": ["RHOB", "DTC"][t], "well": w, "seed": k,
                             "rmse": np.sqrt(sse / n), "mae": sae / n, "n": n})
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    return d.groupby(["scenario", "target", "well"])[["rmse", "mae", "n"]].mean().reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=None, help="候选族名（5 种子）")
    ap.add_argument("--screen", default=None, help="筛选族名（逗号分隔，用 s0,s1）")
    ap.add_argument("--prefix", default="batch1", help="输出文件前缀")
    ap.add_argument("--ref", default=None, help="筛选时额外列出的参照族（逗号分隔）")
    a = ap.parse_args()
    ds = data.load()
    vm = masks.make_masks(ds, roles=("val",))
    segs = {s.seg_id: s for w in ds.wells("val") for s in ds.segments[w]}
    if a.screen:
        models = {"线性插值": None, "STKF-旧版(v5)": "v5_STKF_hw", "STKF-无任何ST": "v3_STKF_noST",
                  **{f: f for f in (a.ref.split(",") if a.ref else [])}, **{f: f for f in a.screen.split(",")}}
        out = []
        for name, fam in models.items():
            w = per_well(ds, vm, segs, fam, (0, 1))
            w["model"] = name
            out.append(w)
        d = pd.concat(out)
        t = d.groupby(["scenario", "target", "model"]).rmse.mean().unstack("model")
        t.to_csv(E / f"{a.prefix}_val_screen.csv")
        print(t.round(4).to_string())
        return
    models = dict(FIXED)
    if a.cand:
        models["STKF-修复版(v6)"] = a.cand
    out = []
    for name, fam in models.items():
        w = per_well(ds, vm, segs, fam, range(5))
        w["model"] = name
        out.append(w)
    d = pd.concat(out)
    d.to_csv(E / f"{a.prefix}_val_metrics.csv", index=False)
    ref = "STKF-修复版(v6)" if a.cand else "STKF-旧版(v5)"
    rows = []
    for (sc, tg), g in d.groupby(["scenario", "target"]):
        piv = g.pivot_table(index="well", columns="model", values="rmse")
        pm = g.pivot_table(index="well", columns="model", values="mae")
        for mdl in piv.columns:
            r = {"scenario": sc, "target": tg, "model": mdl, "rmse": piv[mdl].mean(), "mae": pm[mdl].mean()}
            if mdl != ref and ref in piv:
                both = piv[[ref, mdl]].dropna()
                diff = both[ref] - both[mdl]
                r["p"] = wilcoxon(diff).pvalue if len(diff) > 1 and np.any(diff != 0) else 1.0
                r["gain_vs_ref_pct"] = 100 * (both[mdl].mean() - both[ref].mean()) / both[mdl].mean()
            rows.append(r)
    t = pd.DataFrame(rows)
    for (sc, tg), g in t[t.p.notna()].groupby(["scenario", "target"]):
        t.loc[g.index, "p_holm"] = holm(g.p.values)
    t.to_csv(E / f"{a.prefix}_val_table.csv", index=False)
    print(t.pivot_table(index=["scenario", "target"], columns="model", values="rmse").round(4).to_string())


if __name__ == "__main__":
    main()
