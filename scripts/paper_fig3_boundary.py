"""Fig. 3 短缺口展示例（showcase，按脚本规则选出、选法公开；代表性统计见 Fig. 4 / Table II）。
候选：三套盲测（id_test / spatial_blind / official_hidden），S1_1m、S1_3m、S1_5m，RHOB 与 DTC；缺口两侧各 M=12 点（1.83 m）
      均为已测、可评估且不含其他缺口。预测均为 5 种子平均；线性插值 = 两端实测的线性桥。
筛选：ST-KF 缺口内 R² ≥ 0.8（或 Pearson r ≥ 0.9），且两端边界误差 max(|ŷ_a − y_a|, |ŷ_b − y_b|) ≤ 1.5 × RMSE_ST-KF。
排序：score = min_{Transformer, SAITS, BiGRU, Linear} RMSE_baseline / RMSE_ST-KF；并列时优先真值相对线性桥的最大偏离（峰/谷被线性插值截过）。
选 4 例：RHOB 1 m、RHOB 3–5 m、DTC 1 m、DTC 3–5 m，依次取最高 score，井不重复。percentile = 该例 score 在同场景×曲线全部候选中的百分位。
用法: .venv/bin/python scripts/paper_fig3_boundary.py
"""
from __future__ import annotations

import json

import matplotlib.ticker as mt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch, Rectangle

from paper_fig_common import C_GAP_ZONE, C_OBS_ZONE, COLORS, DOUBLE, ROOT, UNIT, panel, runs_of, save, setup

_NPZ = {}


def seed_mean(fam, scen, sid):
    fs = []
    for s in range(5):
        key = (fam, scen, s)
        if key not in _NPZ:
            _NPZ[key] = dict(np.load(ROOT / "runs" / f"{fam}_s{s}" / "preds" / f"{scen}.npz"))
        fs.append(_NPZ[key][sid])
    return np.mean(fs, 0)
from rv2 import data, masks
from rv2.windows import assemble

ROLES = ("id_test", "spatial_blind", "official_hidden")
SCENS = ("S1_1m", "S1_3m", "S1_5m")
M, CTX = 12, 100                       # 放大图两侧锚点 12 点（1.83 m）；上下文窗口缺口两侧各 100 点（≈ 30 m 总长）
MOD = {"ST-KF": ("v6b_m14", COLORS["ST-KF"], 2.2, "-"), "Transformer": ("v3_transformer", COLORS["Transformer"], 1.1, "-"),
       "SAITS": ("v3_saits", COLORS["SAITS"], 1.1, "-"), "BiGRU": ("v3_bigru", COLORS["BiGRU"], 1.1, "-")}
C_LIN, C_OBS, C_GAP, RED = COLORS["Linear interpolation"], C_OBS_ZONE, C_GAP_ZONE, COLORS["ST-KF"]
SHORT = {"ST-KF": "ST-KF", "Transformer": "Transf.", "SAITS": "SAITS", "BiGRU": "BiGRU", "Linear": "Linear"}


def scan(ds, tm, segs):
    cands = []
    for scen in SCENS:
        for sid, gap in tm[scen].items():
            seg = segs[sid]
            P = {k: seed_mean(f, scen, sid) for k, (f, *_) in MOD.items()}
            P["Linear"] = ds.norm.y_inv(assemble(seg, gap)[:, 10:12])
            Y = ds.norm.y_inv(seg.y)
            for t, tg in enumerate(("RHOB", "DTC")):
                for a, b in runs_of(gap):
                    if a < CTX or b + CTX > len(gap) or not seg.y_eval[a - M:b + M, t].all() \
                            or gap[a - M:a].any() or gap[b:b + M].any():
                        continue
                    yt = Y[a:b, t]
                    rm = {k: float(np.sqrt(np.mean((P[k][a:b, t] - yt) ** 2))) for k in P}
                    ps = P["ST-KF"][a:b, t]
                    sst = float(np.sum((yt - yt.mean()) ** 2))
                    r2 = 1 - float(np.sum((ps - yt) ** 2)) / sst if sst > 0 else -np.inf
                    r = float(np.corrcoef(ps, yt)[0, 1]) if yt.std() > 0 and ps.std() > 0 else 0.0
                    eb = max(abs(ps[0] - yt[0]), abs(ps[-1] - yt[-1]))
                    dev = float(np.max(np.abs(yt - P["Linear"][a:b, t])))
                    score = min(rm[k] / rm["ST-KF"] for k in ("Transformer", "SAITS", "BiGRU", "Linear"))
                    ok = (r2 >= 0.8 or r >= 0.9) and eb <= 1.5 * rm["ST-KF"]
                    cands.append(dict(scen=scen, target=tg, t=t, sid=sid, well=seg.well, role=ds.roles[seg.well],
                                      a=int(a), b=int(b), rmse=rm, r2=r2, r=r, eb=float(eb), dev=dev, score=score, ok=ok))
    return cands


def pick(cands):
    out, used = [], set()
    for tg, group in (("RHOB", ("S1_1m",)), ("RHOB", ("S1_3m", "S1_5m")), ("DTC", ("S1_1m",)), ("DTC", ("S1_3m", "S1_5m"))):
        pool = sorted([c for c in cands if c["ok"] and c["target"] == tg and c["scen"] in group and c["well"] not in used],
                      key=lambda c: (-round(c["score"], 2), -c["dev"]))
        c = pool[0]
        allc = np.array([x["score"] for x in cands if x["target"] == tg and x["scen"] == c["scen"]])
        c["percentile"] = float(100 * np.mean(allc <= c["score"]))
        c["n_candidates"] = int(len(allc))
        c["n_pass_filter"] = int(sum(1 for x in cands if x["ok"] and x["target"] == tg and x["scen"] == c["scen"]))
        used.add(c["well"])
        out.append(c)
    return out


def main():
    setup()
    import matplotlib.pyplot as plt
    ds = data.load()
    tm = masks.make_masks(ds, roles=ROLES)
    segs = {s.seg_id: s for w in ds.segments for s in ds.segments[w]}
    cands = scan(ds, tm, segs)
    sel = pick(cands)
    fig = plt.figure(figsize=(DOUBLE, 8.6))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.0, 1.25], hspace=0.62, wspace=0.16)
    info = {"rule": [l for l in __doc__.split("\n")[1:7]], "n_candidates_total": len(cands), "cases": {}}
    for i, c in enumerate(sel):
        seg, gap, t, tg, a, b, scen = segs[c["sid"]], tm[c["scen"]][c["sid"]], c["t"], c["target"], c["a"], c["b"], c["scen"]
        z = seg.depth
        Y = ds.norm.y_inv(seg.y)[:, t]
        P = {k: seed_mean(f, scen, c["sid"])[:, t] for k, (f, *_) in MOD.items()}
        lin = ds.norm.y_inv(assemble(seg, gap)[:, 10:12])[:, t]
        filled = lambda p: np.r_[Y[a - 1], p[a:b], Y[b]]
        g = slice(a - 1, b + 1)
        # 左：上下文轨
        axc = fig.add_subplot(gs[i, 0])
        lo, hi = a - CTX, b + CTX
        obs = ~gap[lo:hi] & seg.y_eval[lo:hi, t]
        yo = np.where(obs, Y[lo:hi], np.nan)
        axc.plot(z[lo:hi], yo, color="k", lw=0.7)
        axc.plot(z[g], Y[g], color="k", lw=0.9, ls="--")
        axc.plot(z[g], filled(P["ST-KF"]), color=RED, lw=1.0)
        za, zb = z[a - M], z[b + M - 1]
        yz = np.r_[Y[a - M:b + M], [filled(P[k]).min() for k in MOD], [filled(P[k]).max() for k in MOD], lin[g]]
        y0, y1 = np.nanmin(yz), np.nanmax(yz)
        pad = 0.08 * (y1 - y0)
        y0, y1 = y0 - pad, y1 + pad
        xz0, xz1 = za - 0.08, zb + 0.08                       # 与右侧放大轴 xlim/ylim 完全一致
        axc.add_patch(Rectangle((xz0, y0), xz1 - xz0, y1 - y0, transform=axc.transData, fill=False, ec=RED, ls="--", lw=1.2, zorder=6))
        cy = np.r_[yo, y0, y1]
        r0, r1 = np.nanmin(cy), np.nanmax(cy)
        axc.set_ylim(r0 - 0.04 * (r1 - r0), r1 + 0.04 * (r1 - r0))
        axc.set_xlim(z[lo], z[hi - 1])
        axc.set_ylabel(f"{tg} ({UNIT[tg]})")
        axc.xaxis.set_major_locator(mt.MaxNLocator(4))
        axc.yaxis.set_major_locator(mt.MaxNLocator(4))
        axc.set_xlabel("Depth (m)")
        axc.text(0.0, 1.03, f"Well {seg.well}", transform=axc.transAxes, va="bottom", ha="left", fontsize=7)
        panel(axc, "abcd"[i])
        # 右：放大
        ax = fig.add_subplot(gs[i, 1])
        ax.axvspan(za - 0.08, z[a - 1], color=C_OBS, lw=0, zorder=0)
        ax.axvspan(z[b], zb + 0.08, color=C_OBS, lw=0, zorder=0)
        ax.axvspan(z[a - 1], z[b], color=C_GAP, lw=0, zorder=0)
        for zz in (z[a - 1], z[b]):
            ax.axvline(zz, color="#555555", lw=0.6, ls="--", zorder=1)
        lw_ = slice(a - M, a)
        rw_ = slice(b, b + M)
        for s_ in (slice(a - M, a), slice(b, b + M)):
            ax.plot(z[s_], Y[s_], color="k", lw=1.0, marker="o", ms=2.6, mfc="white", mew=0.7, zorder=7)
        ax.plot([z[a - 1], z[b]], [Y[a - 1], Y[b]], "o", ms=4.2, mfc="k", mec="k", zorder=9)
        ax.plot(z[g], Y[g], color="k", lw=2.0, ls="--", zorder=6)
        ax.plot(z[g], lin[g], color=C_LIN, lw=1.1, ls="-.", zorder=3)
        for k in ("BiGRU", "SAITS", "Transformer"):
            ax.plot(z[g], filled(P[k]), color=MOD[k][1], lw=MOD[k][2], zorder=4)
        ax.fill_between(z[g], filled(P["ST-KF"]), Y[g], color=RED, alpha=0.15, lw=0, zorder=2)
        ax.plot(z[g], filled(P["ST-KF"]), color=RED, lw=2.2, zorder=8)
        ax.set_xlim(xz0, xz1)
        ax.set_ylim(y0, y1)
        ax.xaxis.set_major_locator(mt.MaxNLocator(5))
        ax.xaxis.set_major_formatter(mt.FormatStrFormatter("%.1f"))
        ax.yaxis.set_major_locator(mt.MaxNLocator(4))
        ax.set_xlabel("Depth (m)")
        for s in ("top", "right", "left", "bottom"):
            ax.spines[s].set_visible(True)
            ax.spines[s].set_color(RED); ax.spines[s].set_linestyle("--"); ax.spines[s].set_linewidth(1.2)
        rm = c["rmse"]
        gl = {"S1_1m": "1 m", "S1_3m": "3 m", "S1_5m": "5 m"}[scen]
        ax.text(0.0, 1.03, f"{gl} gap", transform=ax.transAxes, va="bottom", ha="left", fontsize=7)
        for yy, yy2 in ((y1, 1), (y0, 0)):
            cp = ConnectionPatch(xyA=(xz1, yy), coordsA=axc.transData, xyB=(0, yy2), coordsB=ax.transAxes,
                                 color=RED, ls="--", lw=0.8, zorder=20, clip_on=False)
            axc.add_artist(cp)
        info["cases"]["abcd"[i]] = {"well": seg.well, "role": c["role"], "seg_id": c["sid"], "scenario": scen, "target": tg,
                                    "gap_top_m": float(z[a]), "gap_bottom_m": float(z[b - 1]), "gap_samples": b - a,
                                    "rmse": rm, "stkf_r2": c["r2"], "stkf_r": c["r"], "boundary_err": c["eb"],
                                    "score_min_ratio": c["score"], "max_true_dev_from_linear": c["dev"],
                                    "percentile": c["percentile"], "n_candidates": c["n_candidates"],
                                    "n_pass_filter": c["n_pass_filter"]}
    hh = [Line2D([], [], color="k", lw=1.0, marker="o", ms=2.6, mfc="white"),
          Line2D([], [], color="k", lw=2.0, ls="--"), Line2D([], [], color=RED, lw=2.2),
          Line2D([], [], color=MOD["Transformer"][1], lw=1.1), Line2D([], [], color=MOD["SAITS"][1], lw=1.1),
          Line2D([], [], color=MOD["BiGRU"][1], lw=1.1), Line2D([], [], color=C_LIN, lw=1.1, ls="-.")]
    ll = ["Observed", "Ground truth", "ST-KF", "Transformer", "SAITS", "BiGRU", "Linear"]
    fig.legend(hh, ll, loc="lower center", bbox_to_anchor=(0.5, 0.905), ncol=7, handlelength=2.0, columnspacing=1.0)
    save(fig, "fig3_short_gap_boundary_zoom", info)
    print(json.dumps(info["cases"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
