"""Fig. 5 多轨测井对比（三套盲测，S2_20m，预测均为 5 种子平均）。
选例规则（脚本化）：候选 = 三套盲测 S2_20m 全部缺口中，缺口两侧各 H=40 点内两条目标曲线均可评估、窗口内 FORCE 岩性标签齐全者。
达标 = ST-KF 缺口 R² ≥ R2_THR（RHOB 与 DTC 均满足；无达标时按 0.05 步长下调并记录）且 ST-KF RMSE 在两条曲线上均低于
Transformer、SAITS、BiGRU、线性插值。达标者中按窗口内岩性类别数、再按岩性转换次数降序；并列时取
ratio = min_targets min_baselines RMSE_b / RMSE_ST-KF 最小者（有说服力而非最极端）。percentile = 该例 ratio 在全部候选中的百分位。
用法: .venv/bin/python scripts/paper_fig5_tracks.py
"""
from __future__ import annotations

import json

import matplotlib.ticker as mt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from paper_fig_common import (C_GAP_ZONE, C_OBS_ZONE, COLORS, DOUBLE, INK, ROOT, UNIT, panel, runs_of, save, setup)
from rv2 import data, masks
from rv2.windows import assemble

ROLES = ("id_test", "spatial_blind", "official_hidden")
SCEN, H, R2_THR = "S2_20m", 40, 0.8
LITHO = {30000: ("Sandstone", "#FFE6B7"), 65030: ("Sandstone/shale", "#FED976"), 65000: ("Shale", "#AADCE0"),
         80000: ("Marl", "#6BAED6"), 74000: ("Dolomite", "#FD8D3C"), 70000: ("Limestone", "#FEB24C"),
         70032: ("Chalk", "#E0E0E0"), 88000: ("Halite", "#FFFFFF"), 86000: ("Anhydrite", "#BFBFBF"),
         99000: ("Tuff", "#8A8984"), 90000: ("Coal", "#1A1A1A"), 93000: ("Basement", "#5A5A5A")}
FAMS = {"ST-KF": "v6b_m14", "Transformer": "v3_transformer", "SAITS": "v3_saits", "BiGRU": "v3_bigru"}
MODELS = ["ST-KF", "Transformer", "SAITS", "BiGRU", "Linear interpolation"]
BASE = MODELS[1:]
_NPZ = {}


def seed_mean(fam, sid):
    out = []
    for s in range(5):
        if (fam, s) not in _NPZ:
            _NPZ[(fam, s)] = dict(np.load(ROOT / "runs" / f"{fam}_s{s}" / "preds" / f"{SCEN}.npz"))
        out.append(_NPZ[(fam, s)][sid])
    return np.mean(out, 0)


def main():
    setup()
    import matplotlib.pyplot as plt
    ds = data.load()
    tm = masks.make_masks(ds, roles=ROLES)
    segs = {s.seg_id: s for w in ds.segments for s in ds.segments[w]}
    cands = []
    for sid, gap in tm[SCEN].items():
        seg = segs[sid]
        Y = ds.norm.y_inv(seg.y)
        P = {m: seed_mean(f, sid) for m, f in FAMS.items()}
        P["Linear interpolation"] = ds.norm.y_inv(assemble(seg, gap)[:, 10:12])
        for a, b in runs_of(gap):
            if a < H or b + H > len(gap) or not seg.y_eval[a - H:b + H].all():
                continue
            lit = seg.litho[a - H:b + H].astype(float)
            if not np.isfinite(lit).all():
                continue
            rm, r2 = {}, {}
            for t, tg in enumerate(("RHOB", "DTC")):
                yt = Y[a:b, t]
                rm[tg] = {m: float(np.sqrt(np.mean((P[m][a:b, t] - yt) ** 2))) for m in MODELS}
                r2[tg] = 1 - float(np.sum((P["ST-KF"][a:b, t] - yt) ** 2) / np.sum((yt - yt.mean()) ** 2))
            best = all(rm[tg]["ST-KF"] < min(rm[tg][m] for m in BASE) for tg in rm)
            ratio = min(min(rm[tg][m] for m in BASE) / rm[tg]["ST-KF"] for tg in rm)
            ncls = len(np.unique(lit)); ntr = int((np.diff(lit) != 0).sum())
            cands.append(dict(sid=sid, well=seg.well, role=ds.roles[seg.well], a=int(a), b=int(b), rmse=rm, r2=r2,
                              best=best, ratio=ratio, ncls=ncls, ntr=ntr))
    thr = R2_THR
    while True:
        q = [c for c in cands if c["best"] and min(c["r2"].values()) >= thr]
        if q or thr <= 0:
            break
        thr = round(thr - 0.05, 2)
    q.sort(key=lambda c: (-c["ncls"], -c["ntr"], c["ratio"]))
    c = q[0]
    pct = float(100 * np.mean([x["ratio"] <= c["ratio"] for x in cands]))
    sid, a, b = c["sid"], c["a"], c["b"]
    seg, gap = segs[sid], tm[SCEN][sid]
    lo, hi = a - H, b + H
    z = seg.depth
    zz = z[lo:hi]
    Y = ds.norm.y_inv(seg.y)
    P = {m: seed_mean(f, sid) for m, f in FAMS.items()}
    P["Linear interpolation"] = ds.norm.y_inv(assemble(seg, gap)[:, 10:12])
    xr = seg.x * ds.norm.x_std + ds.norm.x_mean           # 反标准化输入：0 GR，1 NPHI
    info = {"rule": __doc__.split("\n")[1:5], "scenario": SCEN, "context_samples": H, "r2_threshold_used": thr,
            "n_candidates": len(cands), "n_qualifiers": len(q), "percentile_ratio": pct,
            "well": seg.well, "role": c["role"], "seg_id": sid, "gap_top_m": float(z[a]), "gap_bottom_m": float(z[b - 1]),
            "rmse": c["rmse"], "stkf_r2": c["r2"], "ratio": c["ratio"], "n_litho_classes": c["ncls"], "n_litho_transitions": c["ntr"],
            "top_qualifiers": [{k: x[k] for k in ("well", "role", "ncls", "ntr", "ratio")} | {"top_m": float(segs[x["sid"]].depth[x["a"]])}
                               for x in q[:8]]}

    fig, axes = plt.subplots(1, 5, figsize=(DOUBLE, 5.4), sharey=True,
                             gridspec_kw={"width_ratios": [0.45, 0.8, 0.8, 1.2, 1.2], "wspace": 0.12})
    zt, zb = z[a] - 0.076, z[b - 1] + 0.076
    for i, ax in enumerate(axes):
        if i >= 3:
            ax.axhspan(zz[0] - 0.076, zt, color=C_OBS_ZONE, lw=0, zorder=0)
            ax.axhspan(zb, zz[-1] + 0.076, color=C_OBS_ZONE, lw=0, zorder=0)
            ax.axhspan(zt, zb, color=C_GAP_ZONE, lw=0, zorder=0)
        for zl in (zt, zb):
            ax.axhline(zl, color="#555555", lw=0.6, ls="--", zorder=1)
    # a 岩性
    ax = axes[0]
    lit = seg.litho[lo:hi].astype(int)
    for i_, cde in enumerate(lit):
        ax.fill_betweenx([zz[i_] - 0.0762, zz[i_] + 0.0762], 0, 1, color=LITHO.get(cde, (str(cde), "#FFFFFF"))[1], lw=0)
    ax.set_xlim(0, 1); ax.set_xticks([]); ax.set_xlabel("Lithology")
    for s in ("left", "right", "top", "bottom"):
        ax.spines[s].set_visible(True)
    used = [k for k in LITHO if k in set(lit)]
    info["lithology_codes"] = {LITHO[k][0]: int((lit == k).sum()) for k in used}
    # b GR
    assert seg.x_valid[lo:hi].all()                       # 输入曲线在整个窗口内均为实测
    axes[1].plot(xr[lo:hi, 0], zz, color="#528FAD", lw=0.8)
    axes[1].set_xlabel("GR (gAPI)")
    axes[1].xaxis.set_major_locator(mt.MaxNLocator(3))
    # c NPHI
    axes[2].plot(xr[lo:hi, 1], zz, color="#528FAD", lw=0.8)
    axes[2].set_xlabel("NPHI (v/v)")
    axes[2].xaxis.set_major_locator(mt.MaxNLocator(3))
    g = slice(a, b)
    gg = slice(a - 1, b + 1)
    for t, tg in enumerate(("RHOB", "DTC")):
        ax = axes[3 + t]
        ob = np.where(~gap[lo:hi], Y[lo:hi, t], np.nan)
        ax.plot(ob, zz, color=INK, lw=1.0, zorder=3)
        ax.plot(Y[gg, t], z[gg], color=INK, lw=2.0, ls="--", zorder=6)
        for m in MODELS[::-1]:
            p = np.r_[Y[a - 1, t], P[m][a:b, t], Y[b, t]]
            ax.plot(p, z[gg], color=COLORS[m], lw=1.4 if m == "ST-KF" else 0.9,
                    ls="-." if m.startswith("Linear") else "-", zorder=8 if m == "ST-KF" else 4)
        ax.plot([Y[a - 1, t], Y[b, t]], [z[a - 1], z[b]], "o", color=INK, ms=3.5, zorder=9)
        ax.set_xlabel(f"{tg} ({UNIT[tg]})")
        ax.xaxis.set_major_locator(mt.MaxNLocator(3))
    for i, ax in enumerate(axes):
        for sp in ax.spines.values():                     # 每道四边全框
            sp.set_visible(True)
        ax.xaxis.set_label_position("top")
        ax.xaxis.tick_top()
        panel(ax, "abcde"[i], dx=18 if i else 0, dy=26)
    axes[0].set_ylabel("Depth (m)")
    axes[0].set_ylim(zz[-1] + 0.076, zz[0] - 0.076)
    hh = [Line2D([], [], color=INK, lw=1.0), Line2D([], [], color=INK, lw=2.0, ls="--")]
    ll = ["Observed", "Ground truth"]
    for m in MODELS:
        hh.append(Line2D([], [], color=COLORS[m], lw=1.4 if m == "ST-KF" else 0.9, ls="-." if m.startswith("Linear") else "-"))
        ll.append(m.split()[0])
    fig.legend(hh, ll, loc="lower center", bbox_to_anchor=(0.5, 1.035), ncol=7, handlelength=2.0, columnspacing=1.0)
    fig.legend([Patch(facecolor=LITHO[k][1], edgecolor="#8A8984", lw=0.4) for k in used], [LITHO[k][0] for k in used],
               loc="lower center", bbox_to_anchor=(0.5, 0.995), ncol=len(used), handlelength=2.0, columnspacing=1.0)
    save(fig, "fig5_well_tracks_comparison", info)
    print(json.dumps({k: v for k, v in info.items() if k != "rule"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
