"""批 2 推理期敏感性三联图（val 10 井，v6b 5 种子）：φ0、τ_min、推理窗口 L。
纵轴 = 相对冻结配置（φ0 取学到的约 0.95 处、τ_min=1.5、L=1024）的 RMSE 变化（%）。输入 reports/eval/batch2_sensitivity.csv。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S = pd.read_csv(ROOT / "reports" / "eval" / "batch2_sensitivity.csv")
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MK = ["o", "D", "^", "s"]
PANELS = [
    ("phi", 0.95, "φ0 in q = σ²(1 − φ0²)", [("S0_point", "DTC"), ("S0_point", "RHOB"), ("S1_1m", "DTC"), ("S2_20m", "DTC")]),
    ("tau", 1.5, "Hampel floor τ_min (std. units; ∞ = ST off)", [("S0_point", "DTC"), ("S1_5m", "DTC"), ("S1_5m_spiky", "DTC"), ("S2_20m_spiky", "DTC")]),
    ("win", 1024, "Inference window L (samples; trained with 1024)", [("S0_point", "DTC"), ("S2_50m", "DTC"), ("S2_100m", "DTC"), ("S7_whole", "DTC")]),
]
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (grp, ref, xl, series) in zip(axes, PANELS):
    g = S[S.group == grp]
    vals = sorted(g.value.unique())
    pos = np.arange(len(vals)) if grp != "win" else np.log2(vals)
    for i, (sc, tg) in enumerate(series):
        h = g[(g.scenario == sc) & (g.target == tg)].set_index("value").rmse.reindex(vals)
        r = 100 * (h / h.loc[ref] - 1)
        ax.plot(pos, r.values, color=COL[i], lw=2, marker=MK[i], ms=7, label=f"{sc} · {tg}")
    ax.axhline(0, color="#8a8984", lw=0.8)
    lab = ["∞" if np.isinf(v) else (f"{int(v)}" if grp == "win" else f"{v:g}") for v in vals]
    ax.set_xticks(pos)
    ax.set_xticklabels(lab, fontsize=8)
    ax.set_xlabel(xl, fontsize=9)
    ax.set_ylabel("RMSE change vs frozen setting (%)", fontsize=9)
    ax.grid(axis="y", color="#e5e4e0", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5)
fig.suptitle("Inference-time sensitivity of ST-KF v6 (validation wells, mean over 5 seeds; no retraining)", fontsize=9)
fig.tight_layout()
out = ROOT / "reports" / "figures" / "sensitivity_curves.png"
fig.savefig(out, dpi=200)
print(out)
