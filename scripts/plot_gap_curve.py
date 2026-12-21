"""误差随缺失段长度变化（逐井 5 种子平均后的井均值，阴影为按井 bootstrap 95% CI）。用法: plot_gap_curve.py <role>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
role = sys.argv[1] if len(sys.argv) > 1 else "id_test"
S = pd.read_csv(ROOT / "reports" / "eval" / f"v6_summary_{role}.csv")
LEN = {"S0_point": 0.3, "S1_1m": 1, "S1_3m": 3, "S1_5m": 5, "S1_10m": 10, "S2_20m": 20, "S2_50m": 50, "S2_100m": 100}
# 固定类别色序（参考调色板 1–4），并用不同标记做第二编码
M = [("linear", "Linear interpolation", "#eda100", "s"), ("transformer", "Transformer", "#1baf7a", "^"),
     ("saits", "SAITS", "#eb6834", "D"), ("STKF", "ST-KF v6 (proposed)", "#2a78d6", "o")]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (tg, unit) in zip(axes, (("RHOB", "g/cm³"), ("DTC", "µs/ft"))):
    for key, lab, col, mk in M:
        g = S[(S.method == key) & (S.target == tg) & S.scenario.isin(LEN)].copy()
        g["L"] = g.scenario.map(LEN)
        g = g.sort_values("L")
        ax.fill_between(g.L, g.ci_lo, g.ci_hi, color=col, alpha=0.15, lw=0)
        ax.plot(g.L, g["mean"], color=col, lw=2, marker=mk, ms=6, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel("Gap length (m)")
    ax.set_ylabel(f"{tg} RMSE ({unit})")
    ax.grid(axis="y", color="#e5e4e0", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle(f"Reconstruction error vs gap length — {role} wells (mean of per-well RMSE, 5 seeds; band: 95% CI over wells)", fontsize=9)
fig.tight_layout()
out = ROOT / "reports" / "figures" / f"gap_curve_{role}.png"
fig.savefig(out, dpi=150)
print(out)
