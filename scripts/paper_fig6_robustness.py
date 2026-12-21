"""Fig. 6 尖峰与输入噪声稳健性（冻结 ST-KF = v6b_m14，零训练）。
a, b：id_test，S2_20m_spiky，DTC，种子 s0 内部量。选窗规则（同 plot_mechanism.py phi 面板，不手挑）：已测段内含注入尖峰、
      ±40 点内无缺口且全可评估的窗口中，真值最大单步跳变（排除尖峰自身 ±2 点）最大的那个窗口。
c：三套盲测（id_test / spatial_blind / official_hidden）输入噪声等级 RMSE 均值（reports/eval/v7_test_wide.csv；0 = 无噪场景）。
d：Taranaki 零样本逐井 RMSE（reports/eval/taranaki_full_raw.csv；逐井先对种子平均 sse/n，再开方）。
用法: CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/paper_fig6_robustness.py
"""
from __future__ import annotations

import json

import matplotlib.ticker as mt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

from paper_fig_common import (COLORS, C_STKF, DOUBLE, INK, ROOT, UNIT, internals, panel, save, setup)
from rv2 import data, masks

ROLE, SCEN, T, TG, H = "id_test", "S2_20m_spiky", 1, "DTC", 40
EVAL = ROOT / "reports" / "eval"
NOISE_MODELS = [("ST-KF", "STKF", "-"), ("ST-KF w/o inference-time robust modules", "STKF_base", "--"),
                ("Transformer", "Transformer", "-"), ("SAITS", "SAITS", "-"), ("BiGRU", "BiGRU", "-"), ("U-Net", "U-Net", "-")]
TARA_MODELS = [("ST-KF", "STKF"), ("Transformer", "Transformer"), ("SAITS", "SAITS"), ("BiGRU", "BiGRU"),
               ("LightGBM", "LightGBM"), ("Linear interpolation", "Linear")]
TARA_SCEN = [("S1_5m", "5 m"), ("S2_20m", "20 m"), ("S3_natural", "Natural"), ("S7_whole", "Whole log")]


def select_window(ds, tm, segs):
    best = None
    for sid, gap in tm[SCEN].items():
        seg = segs[sid]
        yc = masks.corrupt_y(seg, SCEN)[:, T]
        spikes = np.where((np.abs(yc - seg.y[:, T]) > 1e-6) & ~gap & seg.y_eval[:, T])[0]
        step = np.abs(np.diff(seg.y[:, T]))
        for sp in spikes:
            lo, hi = sp - H, sp + H
            if lo < 0 or hi > len(yc) - 1 or gap[lo:hi].any() or not seg.y_eval[lo:hi, T].all():
                continue
            st = step[lo:hi - 1].copy()
            st[max(0, sp - lo - 2):sp - lo + 2] = 0
            j = int(st.argmax())
            if best is None or st[j] > best[0]:
                best = (st[j], sid, sp, lo + j)
    return best


def main():
    setup()
    import matplotlib.pyplot as plt
    import torch
    from rv2.runio import load_run_model
    ds = data.load()
    tm = masks.make_masks(ds, roles=(ROLE,))
    segs = {s.seg_id: s for w in ds.segments for s in ds.segments[w]}
    stepmax, sid, sp, iface = select_window(ds, tm, segs)
    seg, gap = segs[sid], tm[SCEN][sid]
    model = load_run_model("v6b_m14_s0").to("cuda" if torch.cuda.is_available() else "cpu")
    o = internals(model, seg, gap, SCEN, device="cuda" if torch.cuda.is_available() else "cpu")
    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    sd, mu = ds.norm.y_std[T], ds.norm.y_mean[T]
    lo, hi = sp - H, sp + H
    z = seg.depth[lo:hi]
    ycor = masks.corrupt_y(seg, SCEN)[:, T] * sd + mu
    ytru = seg.y[:, T] * sd + mu
    yh = o["yhat"][:, T] * sd + mu
    spk = np.where(np.abs(masks.corrupt_y(seg, SCEN)[lo:hi, T] - seg.y[lo:hi, T]) > 1e-6)[0] + lo

    fig = plt.figure(figsize=(DOUBLE, 6.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], width_ratios=[1.35, 1], hspace=0.42, wspace=0.42)
    ga = GridSpecFromSubplotSpec(2, 1, gs[0, 0], height_ratios=[2.1, 1], hspace=0.08)
    axa, axo = fig.add_subplot(ga[0]), None
    axo = fig.add_subplot(ga[1], sharex=axa)
    axb = fig.add_subplot(gs[0, 1])
    # a
    axa.plot(z, ycor[lo:hi], color="#8A8984", lw=0.7, marker="o", ms=1.6, label="Observed (spiky)", zorder=2)
    axa.plot(z, ytru[lo:hi], color=INK, lw=1.0, label="Ground truth", zorder=3)
    axa.plot(z, yh[lo:hi], color=C_STKF, lw=1.2, label="ST-KF", zorder=4)
    lo_y = min(ytru[lo:hi].min(), yh[lo:hi].min()); hi_y = max(ytru[lo:hi].max(), yh[lo:hi].max())
    pad = 0.12 * (hi_y - lo_y)
    out_rng = ycor[lo:hi].max() > hi_y + pad or ycor[lo:hi].min() < lo_y - pad
    axa.set_ylabel(f"{TG} ({UNIT[TG]})")
    axa.tick_params(labelbottom=False)
    axa.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, handlelength=1.8, columnspacing=1.0, borderaxespad=0)
    ot = o["o"][lo:hi, T] * sd
    axo.vlines(z, 0, ot, color=C_STKF, lw=1.0)
    axo.axhline(0, color=INK, lw=0.4)
    axo.set_ylabel("$o_t$ (" + UNIT[TG] + ")")
    axo.set_xlabel("Depth (m)")
    axw = axo.twinx()
    axw.spines["right"].set_visible(True)
    axw.plot(z, o["w"][lo:hi, T], color="#376795", lw=0.9, ls="-")
    axw.set_ylim(-0.05, 1.15)
    axw.set_ylabel("IRLS weight")
    axo.legend([Line2D([], [], color=C_STKF, lw=1.0), Line2D([], [], color="#376795", lw=0.9)],
               ["Outlier term $o_t$", "IRLS weight"], loc="lower left", bbox_to_anchor=(0.0, 0.02), ncol=1, handlelength=1.6)
    panel(axa, "a")
    # b
    axb.plot(z, o["phi"][lo:hi, T], color=C_STKF, lw=1.1, marker="o", ms=1.6)
    for s in spk:
        axb.axvline(seg.depth[s], color="#8A8984", lw=0.6, ls=":")
    axb.axvline(seg.depth[iface] + 0.076, color="#376795", lw=0.8, ls="--")
    axb.set_ylim(-0.03, 1.08)
    axb.set_ylabel("Transition coefficient φ$_t$")
    axb.set_xlabel("Depth (m)")
    axb.legend([Line2D([], [], color="#8A8984", lw=0.6, ls=":"), Line2D([], [], color="#376795", lw=0.8, ls="--")],
               ["Injected spike", "Largest true DTC step"], loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2,
               handlelength=1.8, borderaxespad=0)
    panel(axb, "b")
    for ax in (axa, axo, axb):
        ax.xaxis.set_major_locator(mt.MaxNLocator(5))
    info = {"rule": __doc__.split("\n")[1:3], "well": seg.well, "seg_id": sid, "seed": 0,
            "window_m": [float(z[0]), float(z[-1])], "spike_depths_m": [float(seg.depth[s]) for s in spk],
            "spike_amp": [float(ycor[s] - ytru[s]) for s in spk], "o_at_spikes": [float(o["o"][s, T] * sd) for s in spk],
            "irls_w_at_spikes": [float(o["w"][s, T]) for s in spk], "phi_at_spikes": [float(o["phi"][s, T]) for s in spk],
            "iface_depth_m": float(seg.depth[iface]), "iface_true_step": float(stepmax * sd),
            "phi_at_iface_min": float(o["phi"][iface:iface + 2, T].min()), "phi_window_median": float(np.median(o["phi"][lo:hi, T])),
            "stkf_residual_at_spikes": [float(yh[s] - ytru[s]) for s in spk],
            "n_nonzero_o_other": int((np.abs(ot) > 1e-9).sum() - (np.abs(o["o"][spk, T]) > 1e-9).sum()),
            "observed_clipped_in_view": bool(out_rng)}
    if out_rng:     # 尖峰幅值远超曲线范围时裁剪纵轴，尖峰顶端出框（数值见 json / 报告）
        axa.set_ylim(lo_y - 2.5 * pad, hi_y + 2.5 * pad)

    # c: 输入噪声
    W = pd.read_csv(EVAL / "v7_test_wide.csv")
    levels = [0, 0.1, 0.2, 0.4, 0.8]
    gc = GridSpecFromSubplotSpec(2, 1, gs[1, 0], hspace=0.12)
    info["noise"] = {}
    axc = []
    for i, base in enumerate(["S2_20m", "S7_whole"]):
        ax = fig.add_subplot(gc[i], sharex=axc[0] if axc else None)
        axc.append(ax)
        rows = [base] + [f"{base}_xn{l}" for l in levels[1:]]
        for name, col, ls in NOISE_MODELS:
            v = [W[(W.scenario == r) & (W.target == TG)][col].mean() for r in rows]
            ax.plot(levels, v, color=COLORS[name], ls=ls, lw=1.3 if col == "STKF" else 1.0, marker="o", ms=2.5,
                    zorder=5 if col == "STKF" else 2)
            info["noise"][f"{base}/{TG}/{name}"] = dict(zip(map(str, levels), map(float, v)))
            vr = [W[(W.scenario == r) & (W.target == "RHOB")][col].mean() for r in rows]
            info["noise"][f"{base}/RHOB/{name}"] = dict(zip(map(str, levels), map(float, vr)))
        ax.set_ylabel(f"{TG} RMSE ({UNIT[TG]})")
        ax.text(0.02, 0.95, "20 m gap" if base == "S2_20m" else "Whole log missing", transform=ax.transAxes, va="top", ha="left")
        ax.set_xticks(levels)
        ax.yaxis.set_major_locator(mt.MaxNLocator(4))
        ax.grid(axis="y", color="#E5E4E0", lw=0.4)
    axc[0].tick_params(labelbottom=False)
    axc[1].set_xlabel("Predictor noise standard deviation")
    panel(axc[0], "c")

    # d: Taranaki
    R = pd.read_csv(EVAL / "taranaki_full_raw.csv")
    R["mse"] = R.sse / R.n
    pw = R.groupby(["model", "scenario", "target", "well"]).mse.mean().reset_index()
    pw["rmse"] = np.sqrt(pw.mse)
    gd = GridSpecFromSubplotSpec(2, 1, gs[1, 1], hspace=0.12)
    axd = []
    info["taranaki_median"] = {}
    info["taranaki_n_wells"] = {}
    for i, tg in enumerate(["DTC", "RHOB"]):
        ax = fig.add_subplot(gd[i], sharex=axd[0] if axd else None)
        axd.append(ax)
        nm = len(TARA_MODELS)
        wbox = 0.8 / nm
        rng = np.random.default_rng(0)
        for j, (sc, _) in enumerate(TARA_SCEN):
            for k, (name, key) in enumerate(TARA_MODELS):
                v = pw[(pw.model == key) & (pw.scenario == sc) & (pw.target == tg)].rmse.to_numpy()
                if not len(v):
                    continue
                x = j - 0.4 + wbox * (k + 0.5)
                ax.scatter(x + rng.uniform(-0.3, 0.3, len(v)) * wbox, v, s=1.2, color=COLORS[name], alpha=0.35, lw=0, zorder=1)
                bp = ax.boxplot(v, positions=[x], widths=wbox * 0.8, showfliers=False, patch_artist=True, whis=(5, 95),
                                medianprops=dict(color=INK, lw=0.8), boxprops=dict(lw=0.5, edgecolor=INK),
                                whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
                bp["boxes"][0].set_facecolor(COLORS[name]); bp["boxes"][0].set_alpha(0.85)
                if name == "LightGBM":
                    bp["boxes"][0].set_edgecolor("#B8860B")
                info["taranaki_median"][f"{sc}/{tg}/{name}"] = float(np.median(v))
                info["taranaki_n_wells"][f"{sc}/{tg}/{name}"] = int(len(v))
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(mt.NullFormatter())
        ax.set_ylabel(f"{tg} RMSE ({UNIT[tg]})")
        ax.set_xticks(range(len(TARA_SCEN)))
        ax.set_xticklabels([s[1] for s in TARA_SCEN])
        ax.set_xlim(-0.5, len(TARA_SCEN) - 0.5)
        ax.grid(axis="y", color="#E5E4E0", lw=0.4, which="major")
    axd[0].tick_params(labelbottom=False)
    axd[1].set_xlabel("Zero-shot Taranaki scenario")
    panel(axd[0], "d")
    names = ["ST-KF", "ST-KF w/o inference-time robust modules", "Transformer", "SAITS", "BiGRU", "U-Net", "LightGBM",
             "Linear interpolation"]
    hh = [Line2D([], [], color=COLORS[n], lw=1.3, ls="--" if "w/o" in n else "-",
                 marker="s" if n in ("LightGBM", "Linear interpolation") else "o", ms=3) for n in names]
    fig.legend(hh, names, loc="lower center", bbox_to_anchor=(0.5, axc[0].get_position().y1 + 0.012), ncol=4,
               handlelength=2.2, columnspacing=1.2)
    info["noise_note"] = "c 每点为三套盲测均值；U-Net 无 S2_20m Linear 行（Linear 不用输入）；Linear 与 LightGBM 只在 d 中出现"
    save(fig, "fig6_spike_and_xnoise_robustness", info)
    print(json.dumps(info, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
