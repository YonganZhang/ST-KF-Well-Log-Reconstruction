"""Taranaki 零样本逐井配对检验：STKF 对各对手的逐井 RMSE（种子平均）做 Wilcoxon，场景×曲线内 Holm 校正。
用法: .venv/bin/python scripts/taranaki_tests.py --tag full  → reports/eval/taranaki_<tag>_tests.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

E = Path(__file__).resolve().parents[1] / "reports" / "eval"
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="full"); ap.add_argument("--ref", default="STKF")
a = ap.parse_args()
d = pd.read_csv(E / f"taranaki_{a.tag}_raw.csv")
w = d.groupby(["model", "scenario", "target", "well"])[["sse", "n"]].mean().reset_index()
w["rmse"] = np.sqrt(w.sse / w.n)
P = w.pivot_table(index=["scenario", "target", "well"], columns="model", values="rmse")
rows = []
for (sc, tg), h in P.groupby(level=[0, 1]):
    for o in [c for c in P.columns if c != a.ref]:
        x = h[[a.ref, o]].dropna()
        if len(x) < 5:
            continue
        rows.append(dict(scenario=sc, target=tg, vs=o, n=len(x), wins=int((x[a.ref] < x[o]).sum()),
                         stkf=x[a.ref].mean(), other=x[o].mean(), rel=(x[a.ref].mean() / x[o].mean() - 1) * 100,
                         p=wilcoxon(x[a.ref], x[o]).pvalue))
R = pd.DataFrame(rows)
R["p_holm"] = R.groupby(["scenario", "target"]).p.transform(lambda s: multipletests(s, method="holm")[1])
R.to_csv(E / f"taranaki_{a.tag}_tests.csv", index=False)
print(R.round(4).to_string(index=False))
