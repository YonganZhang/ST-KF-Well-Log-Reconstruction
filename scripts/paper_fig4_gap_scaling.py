"""Fig. 4：重构误差随缺失段长度的变化（三个盲测集 × RHOB/DTC），95% 井级 bootstrap 置信带。

数据：reports/eval/v7_test_summary.csv（mean = 5 种子平均的井均 RMSE；ci_lo/ci_hi = 井级 bootstrap）。
缺失长度：S1/S2 取 masks.SCENARIOS 的 len_m；S0 取 len_pts 区间均值 × STEP_M。
输出 fig4_gap_length_scaling.{pdf,png}（paper_r1/figures 与 reports/figures）与 paper_r1/figures/fig4_values.csv。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from _paper_fig_common import DOUBLE_COL_IN, ROOT, panel_label, plt, save
from paper_fig_common import COLORS as MC
from rv2.data import STEP_M
from rv2.masks import SCENARIOS

SUMMARY = ROOT / "reports" / "eval" / "v7_test_summary.csv"
SCEN = ["S0_point", "S1_1m", "S1_3m", "S1_5m", "S1_10m", "S2_20m", "S2_50m", "S2_100m"]
ROLES = [("id_test", "In-distribution blind"), ("spatial_blind", "Spatially blind"),
         ("official_hidden", "Official hidden")]
TARGETS = [("RHOB", "RHOB RMSE (g/cm$^3$)"), ("DTC", "DTC RMSE (µs/ft)")]
# 内部名 -> (显示名, 颜色, 标记, zorder)。LightGBM/Autoformer/BiLSTM/原稿方法 不画（见报告）
METHODS = {
    "STKF": ("ST-KF", MC["ST-KF"], "o", 6),
    "Transformer": ("Transformer", MC["Transformer"], "s", 4),
    "SAITS": ("SAITS", MC["SAITS"], "D", 4),
    "BiGRU": ("BiGRU", MC["BiGRU"], "^", 4),
    "U-Net": ("U-Net", MC["U-Net"], "v", 4),
    "Linear": ("Linear interpolation", MC["Linear interpolation"], "x", 3),
}


def gap_len_m(sc: str) -> float:
    cfg = SCENARIOS[sc]
    if "len_m" in cfg:
        return float(cfg["len_m"])
    lo, hi = cfg["len_pts"]  # rng.integers(lo, hi + 1)：均匀取 lo..hi 个采样点
    return (lo + hi) / 2 * STEP_M


def main() -> None:
    d = pd.read_csv(SUMMARY)
    d = d[d.scenario.isin(SCEN) & d.method.isin(METHODS)].copy()
    d["gap_m"] = d.scenario.map(gap_len_m)
    d["display"] = d.method.map(lambda m: METHODS[m][0])
    n = d.groupby(["role", "target", "method"]).size()
    assert (n == len(SCEN)).all(), n[n != len(SCEN)]
    out = d.sort_values(["target", "role", "method", "gap_m"])[
        ["role", "target", "method", "display", "scenario", "gap_m", "n_wells", "mean", "ci_lo", "ci_hi"]]
    (ROOT / "paper_r1" / "figures").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "paper_r1" / "figures" / "fig4_values.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE_COL_IN, 4.3), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.885, bottom=0.10, wspace=0.28, hspace=0.16)
    letters = iter("abcdef")
    for i, (tgt, ylab) in enumerate(TARGETS):
        for j, (role, rname) in enumerate(ROLES):
            ax = axes[i, j]
            sub = d[(d.target == tgt) & (d.role == role)]
            # 最强学习型基线：该面板各长度平均 RMSE 最低者（不含 Linear 与本文方法）
            learned = sub[~sub.method.isin(["STKF", "Linear"])].groupby("method")["mean"].mean()
            band = {"STKF", "Linear", learned.idxmin()}
            for m, (lab, c, mk, z) in METHODS.items():
                s = sub[sub.method == m].sort_values("gap_m")
                if m in band:
                    ax.fill_between(s.gap_m, s.ci_lo, s.ci_hi, color=c, alpha=0.18 if m == "STKF" else 0.14,
                                    lw=0, zorder=z - 1)
                ax.plot(s.gap_m, s["mean"], color=c, marker=mk, ms=3.2 if mk != "x" else 3.8,
                        lw=1.4 if m == "STKF" else 0.9, mew=0.8 if mk == "x" else 0.4,
                        mec=c if mk == "x" else "k", label=lab, zorder=z)
            ax.set_xscale("log")
            ax.set_xticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
            ax.set_xlim(0.2, 140)
            ax.set_ylim(0, None)
            ax.grid(lw=0.3, alpha=0.4, which="major")
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 1:
                ax.set_xlabel("Gap length (m)")
            if i == 0:
                n_w = int(sub.n_wells.iloc[0])
                ax.text(0.5, 1.03, f"{rname} ({n_w} wells)", transform=ax.transAxes, ha="center",
                        va="bottom", fontsize=7)
            panel_label(ax, next(letters), dx=-0.04 if j else -0.20, dy=1.02)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=6, handlelength=1.8,
               columnspacing=1.2, handletextpad=0.4, borderaxespad=0.1)
    save(fig, "fig4_gap_length_scaling")


if __name__ == "__main__":
    main()
