"""Fig. 7 不确定度校准、推理期敏感性与门控机制（冻结模型，零训练）。
a：id_test 井 S1_5m + S2_20m 被遮挡可评估点，冻结 ST-KF（v6b_m14）5 种子的骨干 σ_t 与 |y − m|，σ 十分位分箱；
   95% CI = 按井整群 bootstrap（2000 次，井有放回重抽，每井全部样本随之进入）；孪生轴为 σ_t 样本直方图；
   覆盖率 = |y − m| ≤ z·σ_t 的比例（名义 95%）。逐点结果缓存于 reports/eval/fig7_calib_cache.npz（可重算）。
b：φ0、τ_min 推理期敏感性（val 10 井，v6b 5 种子；batch2_sensitivity_wells.csv 逐种子：先逐井 RMSE 对井平均，
   再相对同种子参照值取变化 %，画种子均值 ± 1 SD）。φ0 参照 0.95（模型学到的 φ0 为 0.94–0.96，未在网格上）；τ_min 参照 = 冻结值 1.5。
c：t1 × 输入噪声矩阵（val 10 井，种子 0–2；reports/eval/val_sens_t1off_seed{k}.csv，井均 RMSE 再种子平均）：
   行 = 输入去尖峰关闭（sens_t1_off，x_despike=False，其余同冻结）与 t1 ∈ {2.6,3.2,3.8,4.4,5.0}；列 = S2_20m 干净与 xn0.1–0.8、S7_whole_xn0.4；
   单元 = 相对“关闭”行同列的 ΔRMSE%（逐种子计算再平均），“关闭”行显示绝对 RMSE。
d：左 = 门控 g(d) = σ(k(d − c))，d = log1p(δ)/log1p(100)，δ 为到最近锚点的点数（0.1524 m/点），k、c 读检查点 gate_params()；
   右 = val 种子 0 的 RMSE（reports/eval/val_v7C_fixc_s0_wide.csv）。
用法: CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/paper_fig7_uncertainty.py [--recalib]
"""
from __future__ import annotations

import json
import sys

import matplotlib.ticker as mt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import norm as gauss, spearmanr

from paper_fig_common import C_STKF, DOUBLE, INK, ROOT, UNIT, internals, panel, save, setup
from rv2 import data, masks

EVAL = ROOT / "reports" / "eval"
CACHE = EVAL / "fig7_calib_cache.npz"
SER = ["#E31A1C", "#376795", "#EF8A47", "#72BCD5"]
MK = ["o", "D", "^", "s"]
FLAT = "#EBF5F7"
DIV = ["#3951A2", "#72AACF", "#CAE8F2", "#FFFFFF", "#FDB96B", "#EC5D3B", "#A80326"]   # color-palettes.md SCI No.001 发散（中心改白）
FAMC = {"v6b": ("ST-KF (noisy chords)", C_STKF),
        "v7C": ("Learned gate (cleaned chords)", "#72BCD5"),
        "v7C_fixc": ("Fixed gate (cleaned chords)", "#376795")}


def calib():
    if CACHE.exists() and "--recalib" not in sys.argv:
        z = np.load(CACHE, allow_pickle=True)
        return {t: (z[f"s{t}"], z[f"e{t}"], z[f"w{t}"]) for t in range(2)}
    import torch
    from rv2.runio import load_run_model
    ds = data.load()
    tm = masks.make_masks(ds, roles=("id_test",))
    segs = {s.seg_id: s for w in ds.segments for s in ds.segments[w]}
    sig, res, wel = ({0: [], 1: []} for _ in range(3))
    for seed in range(5):
        model = load_run_model(f"v6b_m14_s{seed}").cuda()
        for scen in ("S1_5m", "S2_20m"):
            for sid, gap in tm[scen].items():
                seg = segs[sid]
                o = internals(model, seg, gap, scen)
                for t in range(2):
                    k = gap & seg.y_eval[:, t]
                    sig[t].append(np.exp(0.5 * o["lv"][k, t]) * ds.norm.y_std[t])
                    res[t].append(np.abs(seg.y[k, t] - o["m"][k, t]) * ds.norm.y_std[t])
                    wel[t].append(np.full(k.sum(), seg.well, dtype=object))
        del model
        torch.cuda.empty_cache()
    out = {t: (np.concatenate(sig[t]), np.concatenate(res[t]), np.concatenate(wel[t])) for t in range(2)}
    np.savez_compressed(CACHE, **{f"{p}{t}": out[t][i] for t in range(2) for i, p in enumerate("sew")})
    return out


def gate_params():
    from rv2.runio import load_run_model
    out = {}
    for fam, seeds in (("v6b", range(5)), ("v7C", range(3)), ("v7C_fixc", range(1))):
        for s in seeds:
            m = load_run_model(f"{fam}_s{s}")
            k, c = m.gate_params()
            out[f"{fam}_s{s}"] = {"k": [float(k[0]), float(k[1])], "c": [float(c[0]), float(c[1])]}
            del m
    return out


def gfun(delta, k, c):
    return 1 / (1 + np.exp(-k * (np.log1p(delta) / np.log1p(100) - c)))


def seed_rel(df, ref, seeds_col="seed"):
    """df: 列 value, seed, rmse（已对井平均）。返回 (values, mean%, sd%)。"""
    piv = df.pivot_table(index="value", columns=seeds_col, values="rmse")
    rel = 100 * (piv / piv.loc[ref] - 1)
    return piv.index.to_numpy(), rel.mean(1).to_numpy(), rel.std(1, ddof=1).to_numpy()


def main():
    setup()
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import Rectangle
    C = calib()
    info = {"rule": __doc__.split("\n")[1:13], "calibration": {}}
    fig = plt.figure(figsize=(DOUBLE, 6.3))
    top = fig.add_gridspec(2, 2, left=0.07, right=0.985, top=0.9, bottom=0.07, hspace=0.45, wspace=0.26,
                           width_ratios=[1, 1.05])
    bot = fig.add_gridspec(2, 2, left=0.07, right=0.985, top=0.9, bottom=0.07, hspace=0.45, wspace=0.2,
                           width_ratios=[1.25, 1])
    rng = np.random.default_rng(0)
    # a
    ga = GridSpecFromSubplotSpec(1, 2, top[0, 0], wspace=0.5)
    for t, tg in enumerate(("RHOB", "DTC")):
        ax = fig.add_subplot(ga[t])
        s, e, w = C[t]
        q = np.quantile(s, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(q, s, side="right") - 1, 0, 9)
        wells, wi = np.unique(w, return_inverse=True)
        S2 = np.zeros((len(wells), 10)); N = np.zeros((len(wells), 10)); SS = np.zeros((len(wells), 10))
        np.add.at(S2, (wi, b), e ** 2); np.add.at(N, (wi, b), 1); np.add.at(SS, (wi, b), s)
        ms, rms = SS.sum(0) / N.sum(0), np.sqrt(S2.sum(0) / N.sum(0))
        boot = []
        for _ in range(2000):
            cnt = np.bincount(rng.integers(0, len(wells), len(wells)), minlength=len(wells))[:, None]
            boot.append(np.sqrt((S2 * cnt).sum(0) / np.maximum((N * cnt).sum(0), 1)))
        lo_, hi_ = np.percentile(boot, [2.5, 97.5], axis=0)
        lim = [0, max(hi_.max(), ms.max()) * 1.1]
        axh = ax.twinx()
        axh.hist(s, bins=40, range=(0, lim[1]), color="#AADCE0", lw=0)
        axh.set_yticks([]); axh.spines["right"].set_visible(False)
        axh.set_ylim(0, axh.get_ylim()[1] * 3.5)
        ax.set_zorder(axh.get_zorder() + 1); ax.patch.set_visible(False)
        ax.plot(lim, lim, color="#8A8984", lw=0.8, ls="--")
        ax.fill_between(ms, lo_, hi_, color="#E31A1C", alpha=0.15, lw=0)
        ax.errorbar(ms, rms, yerr=[rms - lo_, hi_ - rms], color=C_STKF, lw=1.1, marker="o", ms=2.6, capsize=1.5, elinewidth=0.6)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.xaxis.set_major_locator(mt.MaxNLocator(3)); ax.yaxis.set_major_locator(mt.MaxNLocator(3))
        ax.set_xlabel(f"Predicted σ$_t$ ({UNIT[tg]})")
        ax.set_ylabel(f"RMS error ({UNIT[tg]})")
        cov = float(np.mean(e <= gauss.ppf(0.975) * s))
        rho = float(spearmanr(s, e).statistic)
        ax.text(0.97, 0.03, f"{tg}\n95% coverage {100 * cov:.1f}%\nρ = {rho:.2f}", transform=ax.transAxes,
                va="bottom", ha="right", fontsize=7, bbox=dict(fc="white", ec="#BBBBBB", lw=0.4, pad=1.5))
        info["calibration"][tg] = {"n": int(len(s)), "n_wells": int(len(wells)), "coverage95": cov, "spearman": rho,
                                   "decile_sigma": ms.tolist(), "decile_rms": rms.tolist(),
                                   "ci_lo": lo_.tolist(), "ci_hi": hi_.tolist(), "bootstrap": "wells (cluster), 2000"}
        if t == 0:
            panel(ax, "a")
            ha = [Line2D([], [], color="#8A8984", lw=0.8, ls="--"), Line2D([], [], color=C_STKF, marker="o", ms=2.6, lw=1.1),
                  Patch(color="#E31A1C", alpha=0.15), Patch(color="#AADCE0")]
            ax.legend(ha, ["Ideal", "ST-KF deciles", "95% confidence band", "σ$_t$ histogram"],
                      loc="lower left", bbox_to_anchor=(0, 1.03), ncol=2, borderaxespad=0, handlelength=1.5, columnspacing=0.8)
    # b
    W = pd.read_csv(EVAL / "batch2_sensitivity_wells.csv")
    Wm = W.groupby(["group", "value", "seed", "scenario", "target"]).rmse.mean().reset_index()
    gb = GridSpecFromSubplotSpec(1, 2, top[0, 1], wspace=0.1)
    PAN = [("phi", 0.95, "φ$_0$", (0.85, 0.95), "Reference 0.95", [("S0_point", "DTC"), ("S0_point", "RHOB"), ("S1_1m", "DTC"), ("S2_20m", "DTC")]),
           ("tau", 1.5, "Threshold floor τ$_{\\min}$", (1.0, 2.0), "Selected 1.5", [("S0_point", "DTC"), ("S1_5m", "DTC"), ("S1_5m_spiky", "DTC"), ("S2_20m_spiky", "DTC")])]
    LBL = {"S0_point": "Point", "S1_1m": "1 m", "S1_5m": "5 m", "S2_20m": "20 m", "S1_5m_spiky": "5 m spiky", "S2_20m_spiky": "20 m spiky"}
    axb = []
    info["sensitivity_b"] = {}
    for i, (grp, ref, xl, flat, rlab, series) in enumerate(PAN):
        ax = fig.add_subplot(gb[i], sharey=axb[0] if axb else None)
        axb.append(ax)
        vals = sorted(Wm[Wm.group == grp].value.unique())
        pos = {v: j for j, v in enumerate(vals)}
        ax.axvspan(pos[flat[0]] - 0.15, pos[flat[1]] + 0.15, color=FLAT, lw=0, zorder=0)
        for j, (sc, tg) in enumerate(series):
            v, mu, sd = seed_rel(Wm[(Wm.group == grp) & (Wm.scenario == sc) & (Wm.target == tg)], ref)
            x = np.array([pos[a] for a in v])
            ax.fill_between(x, mu - sd, mu + sd, color=SER[j], alpha=0.18, lw=0)
            ax.plot(x, mu, color=SER[j], lw=1.0, marker=MK[j], ms=2.6, label=f"{LBL[sc]} {tg}")
            info["sensitivity_b"][f"{grp}/{sc}/{tg}"] = {f"{a:g}": [float(m_), float(s_)] for a, m_, s_ in zip(v, mu, sd)}
        ax.axhline(0, color="#8A8984", lw=0.5)
        ax.axvline(pos[ref], color=INK, lw=0.7, ls="--")
        ax.text(pos[ref] - 0.12, 13.6, rlab, fontsize=7, va="top", ha="right")
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(["∞" if np.isinf(v) else f"{v:g}" for v in vals], rotation=45 if grp == "phi" else 0)
        ax.set_xlabel(xl)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=2, borderaxespad=0, handlelength=1.4,
                  columnspacing=0.6, labelspacing=0.2)
        if i:
            ax.tick_params(labelleft=False)
    axb[0].set_ylim(-2, 14)
    axb[0].set_yticks([0, 4, 8, 12])
    axb[0].set_ylabel("RMSE change (%)")
    panel(axb[0], "b")
    # c: t1 × noise 矩阵
    cols = ["S2_20m", "S2_20m_xn0.1", "S2_20m_xn0.2", "S2_20m_xn0.4", "S2_20m_xn0.8", "S7_whole_xn0.4"]
    clab = ["0", "0.1", "0.2", "0.4", "0.8", "0.4\nwhole well"]
    rows = ["off", "t2.6", "t3.2", "t3.8", "t4.4", "t5.0"]
    rlab = ["Despiking off", "$t_1$ = 2.6", "$t_1$ = 3.2", "$t_1$ = 3.8", "$t_1$ = 4.4", "$t_1$ = 5.0"]
    D = pd.concat([pd.read_csv(EVAL / f"val_sens_t1off_seed{k}.csv").assign(seed=k) for k in range(3)])
    cmap = LinearSegmentedColormap.from_list("div", DIV)
    gc = GridSpecFromSubplotSpec(1, 2, bot[1, 0], wspace=0.08)
    info["t1_noise_matrix"] = {}
    mats = {}
    for tg in ("RHOB", "DTC"):
        P = D[(D.target == tg) & D.scenario.isin(cols)].pivot_table(index=["model", "seed"], columns="scenario", values="rmse")[cols]
        ref = P.loc["off"]
        rel = {m: 100 * (P.loc[m] / ref - 1) for m in rows[1:]}
        mats[tg] = (ref.mean().to_numpy(), np.array([rel[m].mean().to_numpy() for m in rows[1:]]),
                    np.array([rel[m].std(ddof=1).to_numpy() for m in rows[1:]]))
        info["t1_noise_matrix"][tg] = {"columns": cols, "off_abs_rmse": dict(zip(cols, map(float, mats[tg][0]))),
                                       "delta_pct_mean": {m: dict(zip(cols, map(float, r))) for m, r in zip(rows[1:], mats[tg][1])},
                                       "delta_pct_sd": {m: dict(zip(cols, map(float, r))) for m, r in zip(rows[1:], mats[tg][2])}}
    vmax = max(np.abs(mats[t][1]).max() for t in mats)
    norm = TwoSlopeNorm(0, -vmax, vmax)
    axc = []
    for i, tg in enumerate(("RHOB", "DTC")):
        ax = fig.add_subplot(gc[i])
        axc.append(ax)
        absr, M, _ = mats[tg]
        im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto", extent=(-0.5, len(cols) - 0.5, len(rows) - 0.5, 0.5))
        ax.add_patch(Rectangle((-0.5, -0.5), len(cols), 1, fc="#F2F2F2", ec="none"))
        for j, v in enumerate(absr):
            ax.text(j, 0, f"{v:.3f}" if tg == "RHOB" else f"{v:.2f}", ha="center", va="center", fontsize=7, color=INK)
        for r in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = round(M[r, j], 1) + 0.0
                ax.text(j, r + 1, f"{v:+.1f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.55 * vmax else INK)
        ax.set_xlim(-0.5, len(cols) - 0.5); ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(clab)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels(rlab if i == 0 else [])
        if i == 0:
            ax.get_yticklabels()[3].set_fontweight("bold")          # 冻结值 t1 = 3.8 用粗体标出，不画框
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel(f"{tg} predictor noise")
        ax.axvline(4.5, color="white", lw=1.5)
    panel(axc[0], "c", dx=-34)
    cb = fig.colorbar(im, ax=axc, orientation="horizontal", location="top", fraction=0.06, pad=0.04, aspect=40)
    cb.set_label("ΔRMSE vs. despiking off (%)", fontsize=7)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_linewidth(0.4)
    # d
    gp = gate_params()
    info["gate_params"] = gp
    gd = GridSpecFromSubplotSpec(1, 2, bot[1, 1], wspace=0.55, width_ratios=[0.85, 1.15])
    axg = fig.add_subplot(gd[0])
    delta = np.linspace(0, 40, 400)
    t = 1
    info["g_at_1_sample"] = {}
    for fam, (name, col) in FAMC.items():
        ks = [(v["k"][t], v["c"][t]) for kk, v in gp.items() if kk.rsplit("_s", 1)[0] == fam]
        G = np.array([gfun(delta, k, c) for k, c in ks])
        for g in G:
            axg.plot(delta * 0.1524, g, color=col, lw=0.5, alpha=0.5, ls="--" if fam == "v7C_fixc" else "-")
        axg.plot(delta * 0.1524, G.mean(0), color=col, lw=1.4, ls="--" if fam == "v7C_fixc" else "-")
        g1 = [float(gfun(1.0, k, c)) for k, c in ks]
        g1r = [float(gfun(1.0, v["k"][0], v["c"][0])) for kk, v in gp.items() if kk.rsplit("_s", 1)[0] == fam]
        info["g_at_1_sample"][fam] = {"DTC_mean": float(np.mean(g1)), "DTC_per_seed": g1, "RHOB_mean": float(np.mean(g1r)), "RHOB_per_seed": g1r}
        axg.plot([0.1524], [np.mean(g1)], "o", color=col, ms=3, zorder=5)
    axg.axvline(0.1524, color="#8A8984", lw=0.5, ls=":")
    axg.set_xlim(0, 6); axg.set_ylim(0, 1.02)
    axg.set_xlabel("Distance to anchor (m)")
    axg.set_ylabel("Distance gate g(d)")
    panel(axg, "d")
    axr = fig.add_subplot(gd[1])
    G = pd.read_csv(EVAL / "val_v7C_fixc_s0_wide.csv")
    sc = ["S0_point", "S1_1m", "S1_5m", "S1_5m_spiky", "overall_13"]
    lab = ["Point", "1 m", "5 m", "5 m spiky", "All"]
    info["gate_control"] = {}
    for k, fam in enumerate(FAMC):
        v = [float(G[(G.scenario == s) & (G.target == "DTC")][fam].iloc[0]) for s in sc]
        y = np.arange(len(sc)) + (k - 1) * 0.27
        axr.barh(y, v, 0.27, color=FAMC[fam][1], lw=0, hatch=None)
        for yy, vv in zip(y, v):
            axr.text(vv + 0.08, yy, f"{vv:.2f}", ha="left", va="center", fontsize=7)
        info["gate_control"][fam] = {"DTC": dict(zip(sc, v)),
                                     "RHOB": {s: float(G[(G.scenario == s) & (G.target == "RHOB")][fam].iloc[0]) for s in sc}}
    axr.set_yticks(range(len(sc))); axr.set_yticklabels(lab)
    axr.set_ylim(len(sc) - 0.5, -0.5)
    axr.set_xlim(0, 6.6)
    axr.xaxis.set_major_locator(mt.MultipleLocator(2))
    axr.set_xlabel("DTC RMSE (μs/ft)")
    hd = [Line2D([], [], color=c, lw=1.4, ls="--" if f == "v7C_fixc" else "-") for f, (_, c) in FAMC.items()]
    axg.legend(hd, [n for n, _ in FAMC.values()], loc="lower left", bbox_to_anchor=(0, 1.03), ncol=1, borderaxespad=0,
               handlelength=1.8, labelspacing=0.2)
    save(fig, "fig7_uncertainty_and_sensitivity", info)
    print(json.dumps(info["t1_noise_matrix"], indent=1))
    print({k: v["DTC_mean"] for k, v in info["g_at_1_sample"].items()})


if __name__ == "__main__":
    main()
