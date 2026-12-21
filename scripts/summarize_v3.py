"""v3 正式结果汇总：逐井（先对 5 个种子取平均）→ 井均值 + 按井 bootstrap 95% CI；本文方法（STKF）对每个对比方法做逐井配对 Wilcoxon + Holm。

输入 reports/eval/part_v3_*.csv 与 part_base_0.csv 中的 linear；输出 reports/eval/v3_summary_<role>.csv、v3_tests_<role>.csv、v3_tables.md。
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "reports" / "eval"
SCEN = ["S0_point", "S1_1m", "S1_3m", "S1_5m", "S1_10m", "S2_20m", "S2_50m", "S2_100m", "S3_natural",
        "S6_onesided_10m", "S6_onesided_50m", "S7_whole", "S1_5m_spiky", "S2_20m_spiky"]
PROPOSED = "STKF"
BASE = ["linear", "bigru", "bilstm", "unet1d", "transformer", "saits", "autoformer", "origstkf"]
ABL = ["STKF_inSTonly", "STKF_noInST", "STKF_noST", "STKF_noKF", "STKF_AF", "STKF_GRU"]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def load():
    d = pd.concat([pd.read_csv(f) for f in glob.glob(str(E / "part_v3_*.csv"))] +
                  [pd.read_csv(E / "part_base_0.csv").query("run == 'linear'")])
    d["m"] = d.run.str.replace(r"_s\d$", "", regex=True).str.replace(r"^v3_", "", regex=True)
    d = d[d.variant == "net"]
    return d


def main():
    d = load()
    md = []
    for role in ["id_test", "spatial_blind", "official_hidden"]:
        x = d[d.role == role]
        w = x.groupby(["m", "scenario", "target", "well"]).rmse.mean().reset_index()
        seeds = x.groupby("m").run.nunique()
        rng = np.random.default_rng(0)
        rows = []
        for (m, s, t), g in w.groupby(["m", "scenario", "target"]):
            v = g.rmse.to_numpy()
            bs = rng.choice(v, (2000, len(v))).mean(1)
            rows.append({"method": m, "scenario": s, "target": t, "n_wells": len(v), "n_seeds": int(seeds[m]),
                         "mean": v.mean(), "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5)})
        S = pd.DataFrame(rows)
        S.to_csv(E / f"v3_summary_{role}.csv", index=False)
        tests = []
        for (s, t), g in w.groupby(["scenario", "target"]):
            P = g[g.m == PROPOSED].set_index("well").rmse
            fam = []
            for b in BASE + ABL:
                B = g[g.m == b].set_index("well").rmse
                c = P.index.intersection(B.index)
                if len(c) < 5:
                    continue
                diff = (P[c] - B[c]).to_numpy()
                p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
                fam.append({"scenario": s, "target": t, "vs": b, "n": len(c), "stkf": P[c].mean(), "other": B[c].mean(),
                            "rel_pct": 100 * (P[c].mean() / B[c].mean() - 1), "wins": int((diff < 0).sum()), "p": p})
            for f, pa in zip(fam, holm([f["p"] for f in fam])):
                f["p_holm"] = pa
            tests += fam
        T = pd.DataFrame(tests)
        T.to_csv(E / f"v3_tests_{role}.csv", index=False)
        for tg, dec in (("RHOB", 3), ("DTC", 2)):
            piv = S[S.target == tg].pivot(index="scenario", columns="method", values="mean").reindex(SCEN)
            cols = [c for c in BASE + [PROPOSED] + ABL if c in piv.columns]
            md.append(f"\n### {role} — {tg} RMSE（逐井、5 种子平均后取井均值；{'g/cm³' if tg == 'RHOB' else 'µs/ft'}）\n")
            md.append(piv[cols].round(dec).to_markdown())
    (E / "v3_tables.md").write_text("\n".join(md))
    print("\n".join(md)[:6000])


if __name__ == "__main__":
    main()
