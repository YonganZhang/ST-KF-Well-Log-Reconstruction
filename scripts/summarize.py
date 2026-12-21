"""汇总：逐井（先对 seed 取平均）→ 均值/中位数、按井 bootstrap 95% CI、seed 间标准差；本文方法 vs 各对比方法逐井配对 Wilcoxon + Holm。

用法: .venv/bin/python scripts/summarize.py --role id_test --proposed "stkf_autoformer|{}|rts_adapt"
方法键 = model|kw|variant。输出 reports/eval/summary_<role>.csv、tests_<role>.csv。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "reports" / "eval"


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="id_test")
    ap.add_argument("--proposed", default='stkf_autoformer|{}|rts_adapt')
    ap.add_argument("--metric", default="rmse")
    a = ap.parse_args()
    d = pd.read_csv(E / "metrics_long.csv")
    d = d[d.role == a.role].copy()
    d["method"] = d.model + "|" + d.kw.fillna("{}") + "|" + d.variant
    # 逐井：seed 平均
    w = d.groupby(["method", "scenario", "target", "well"])[a.metric].mean().reset_index()
    sd = d.groupby(["method", "scenario", "target", "seed"])[a.metric].mean().groupby(["method", "scenario", "target"]).std()
    rng = np.random.default_rng(0)
    rows = []
    for (m, s, t), g in w.groupby(["method", "scenario", "target"]):
        v = g[a.metric].to_numpy()
        bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]
        rows.append({"method": m, "scenario": s, "target": t, "n_wells": len(v), "mean": v.mean(), "median": np.median(v),
                     "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5), "seed_sd": sd.get((m, s, t), np.nan)})
    S = pd.DataFrame(rows)
    S.to_csv(E / f"summary_{a.role}.csv", index=False)
    tests = []
    for (s, t), g in w.groupby(["scenario", "target"]):
        P = g[g.method == a.proposed].set_index("well")[a.metric]
        if P.empty:
            continue
        fam = []
        for m, gm in g[g.method != a.proposed].groupby("method"):
            B = gm.set_index("well")[a.metric]
            common = P.index.intersection(B.index)
            if len(common) < 5:
                continue
            diff = (P[common] - B[common]).to_numpy()
            p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
            fam.append({"scenario": s, "target": t, "baseline": m, "n": len(common), "proposed_mean": P[common].mean(),
                        "baseline_mean": B[common].mean(), "rel_change_pct": 100 * (P[common].mean() / B[common].mean() - 1),
                        "wins": int((diff < 0).sum()), "p": p})
        if fam:
            adj = holm([f["p"] for f in fam])
            for f, pa in zip(fam, adj):
                f["p_holm"] = pa
            tests += fam
    T = pd.DataFrame(tests)
    T.to_csv(E / f"tests_{a.role}.csv", index=False)
    print(S.pivot_table(index=["scenario"], columns=["target", "method"], values="mean").round(4).to_string()[:6000])


if __name__ == "__main__":
    main()
