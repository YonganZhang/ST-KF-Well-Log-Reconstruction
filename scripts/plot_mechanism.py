"""v6 机制图（冻结模型 v6b，id_test 井；示例按事先写定的规则自动挑选，不手挑）：

  short_gap_boundary_zoom.png  短缺口边界放大：真值 / 已测锚点 / 线性插值 / v5 / v6b。
                               示例 = 该场景×曲线下所有缺口中“v5 误差 − v6b 误差”取中位数的那个缺口（代表性，非最佳）。
  uncertainty_calibration.png  骨干不确定度 σ_t 与缺失点真实残差 |y − m| 的分箱校准（S1_5m + S2_20m，5 种子）。
  phi_spike_response.png       S2_20m_spiky 场景 DTC：逐点 φ_t 与 Hampel 离群项 o_t 的剖面。
                               示例 = 已测段内含注入尖峰、且 ±40 点内真值阶跃最大的窗口。
用法: CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/plot_mechanism.py [boundary|calib|phi ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rv2 import data, masks  # noqa: E402
from rv2.models import build_model  # noqa: E402
from rv2.windows import L_WIN, N_CH, assemble  # noqa: E402

FIG = ROOT / "reports" / "figures"
ROLE = "id_test"
INK, MUTED, GRID = "#2b2b2a", "#8a8984", "#e5e4e0"
C_LIN, C_V5, C_V6 = "#eda100", "#eb6834", "#2a78d6"
UNIT = {"RHOB": "g/cm³", "DTC": "µs/ft"}


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def load(run: str):
    meta = json.loads((ROOT / "runs" / run / "meta.json").read_text())
    model = build_model(meta["model"], in_ch=N_CH, **meta.get("kw", {}))
    ck = torch.load(ROOT / "runs" / run / "best.ckpt", map_location="cpu", weights_only=False)
    model.load_state_dict({k[6:]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}, strict=True)
    return model.cuda().eval()


@torch.no_grad()
def internals(model, seg, gap, scen):
    """不重叠滑窗（最后一窗右对齐）前向，返回标准化尺度的 m、logσ²、φ_t、o_t、ŷ，各 (n, 2)。"""
    x = assemble(seg, gap, y=masks.corrupt_y(seg, scen), xin=masks.corrupt_x(seg, scen))
    n = len(x)
    L = min(L_WIN, n)
    starts = list(range(0, n - L + 1, L))
    if starts[-1] != n - L:
        starts.append(n - L)
    out = {k: np.zeros((n, 2), np.float64) for k in ("m", "lv", "phi", "o", "yhat")}
    model.head.keep_internals = True
    for s in starts:
        xb = torch.from_numpy(x[s:s + L])[None].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yh = model(xb).float()
        m, lv = model.aux
        last = model.head.last
        vals = {"m": m.float()[0], "lv": lv.float()[0], "yhat": yh[0],
                "phi": last["phi"].expand_as(last["z"])[0].T, "o": last["o"][0].T}
        for k, v in vals.items():
            out[k][s:s + L] = v.double().cpu().numpy()
    model.head.keep_internals = False
    return out


def runs_of(mask):
    """布尔数组中连续 True 段的 (起, 止) 列表。"""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def fig_boundary(ds, tm, segs):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    for c, scen in enumerate(["S0_point", "S1_1m"]):
        P6 = np.load(ROOT / "runs" / "v6b_s0" / "preds" / f"{scen}.npz")
        P5 = np.load(ROOT / "runs" / "v5_STKF_hw_s0" / "preds" / f"{scen}.npz")
        for r, (t, tg) in enumerate([(0, "RHOB"), (1, "DTC")]):
            cand = []
            for sid, gap in tm[scen].items():
                seg = segs[sid]
                if ds.roles[seg.well] != ROLE:
                    continue
                yt = ds.norm.y_inv(seg.y)[:, t]
                p6, p5 = P6[sid][:, t], P5[sid][:, t]          # preds/*.npz 已是物理单位
                for a, b in runs_of(gap & seg.y_eval[:, t]):
                    if a < 15 or b > len(yt) - 15 or not seg.y_eval[a - 15:b + 15, t].all():
                        continue
                    e6 = np.sqrt(np.mean((p6[a:b] - yt[a:b]) ** 2))
                    e5 = np.sqrt(np.mean((p5[a:b] - yt[a:b]) ** 2))
                    cand.append((e5 - e6, sid, a, b))
            cand.sort(key=lambda z: z[0])
            imp, sid, a, b = cand[len(cand) // 2]
            seg, gap = segs[sid], tm[scen][sid]
            yt = ds.norm.y_inv(seg.y)[:, t]
            lin = ds.norm.y_inv(assemble(seg, gap)[:, 10:12])[:, t]
            p6, p5 = P6[sid][:, t], P5[sid][:, t]          # preds/*.npz 已是物理单位
            lo, hi = a - 12, b + 12
            z = seg.depth[lo:hi]
            ax = axes[r, c]
            ax.axvspan(seg.depth[a] - 0.076, seg.depth[b - 1] + 0.076, color=GRID, lw=0, label="masked")
            ax.plot(z, yt[lo:hi], color=INK, lw=1.4, label="True log")
            ob = ~gap[lo:hi]
            ax.plot(z[ob], yt[lo:hi][ob], "o", color=INK, ms=3, label="Observed anchors")
            ax.plot(z, lin[lo:hi], color=C_LIN, lw=2, ls="--", label="Linear interpolation")
            ax.plot(z, p5[lo:hi], color=C_V5, lw=2, marker="D", ms=3, label="ST-KF v5 (old fusion)")
            ax.plot(z, p6[lo:hi], color=C_V6, lw=2, marker="o", ms=3, label="ST-KF v6 (proposed)")
            ax.set_title(f"{scen} · {tg} · well {seg.well} (gap RMSE v5 − v6 = {imp:+.3g})", fontsize=8)
            ax.set_xlabel("Depth (m)")
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
            ax.set_ylabel(f"{tg} ({UNIT[tg]})")
            style(ax)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, fontsize=8)
    fig.suptitle("Short-gap boundary behaviour (id_test, seed 0; example = median-improvement gap, not hand-picked)", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(FIG / "short_gap_boundary_zoom.png", dpi=200)
    plt.close(fig)


def fig_calib(ds, tm, segs):
    sig, res = {0: [], 1: []}, {0: [], 1: []}
    for seed in range(5):
        model = load(f"v6b_s{seed}")
        for scen in ("S1_5m", "S2_20m"):
            for sid, gap in tm[scen].items():
                seg = segs[sid]
                if ds.roles[seg.well] != ROLE:
                    continue
                o = internals(model, seg, gap, scen)
                for t in range(2):
                    k = gap & seg.y_eval[:, t]
                    sig[t].append(np.exp(0.5 * o["lv"][k, t]) * ds.norm.y_std[t])
                    res[t].append(np.abs(seg.y[k, t] - o["m"][k, t]) * ds.norm.y_std[t])
        del model
        torch.cuda.empty_cache()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    stats = {}
    for t, (ax, tg) in enumerate(zip(axes, ("RHOB", "DTC"))):
        s, e = np.concatenate(sig[t]), np.concatenate(res[t])
        q = np.quantile(s, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(q, s, side="right") - 1, 0, 9)
        ms = np.array([s[b == i].mean() for i in range(10)])
        rms = np.array([np.sqrt(np.mean(e[b == i] ** 2)) for i in range(10)])
        rho = spearmanr(s, e).statistic
        cov = np.mean(e <= 1.96 * s)
        stats[tg] = {"spearman": float(rho), "coverage95": float(cov), "n": int(len(s))}
        lim = [0, max(ms.max(), rms.max()) * 1.08]
        ax.plot(lim, lim, color=MUTED, lw=1, ls="--", label="Perfect calibration")
        ax.plot(ms, rms, color=C_V6, lw=2, marker="o", ms=7, label="ST-KF v6 backbone (10 σ-deciles)")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel(f"Predicted σ_t ({UNIT[tg]})")
        ax.set_ylabel(f"Empirical RMS of y − m ({UNIT[tg]})")
        ax.set_title(f"{tg}: Spearman ρ(σ, |y−m|) = {rho:.2f}; |y−m| ≤ 1.96σ in {100 * cov:.0f}% (n = {len(s)})", fontsize=8)
        style(ax)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Calibration of backbone uncertainty on masked points (id_test, S1_5m + S2_20m, 5 seeds)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "uncertainty_calibration.png", dpi=200)
    plt.close(fig)
    (FIG / "uncertainty_calibration.json").write_text(json.dumps(stats, indent=2))
    print("calib", stats)


def fig_phi(ds, tm, segs):
    scen, t, tg, H = "S2_20m_spiky", 1, "DTC", 40
    best = None
    for sid, gap in tm[scen].items():
        seg = segs[sid]
        if ds.roles[seg.well] != ROLE:
            continue
        yc = masks.corrupt_y(seg, scen)[:, t]
        spikes = np.where((np.abs(yc - seg.y[:, t]) > 1e-6) & ~gap & seg.y_eval[:, t])[0]
        step = np.abs(np.diff(seg.y[:, t]))
        for sp in spikes:
            lo, hi = sp - H, sp + H
            if lo < 0 or hi > len(yc) - 1 or gap[lo:hi].any() or not seg.y_eval[lo:hi, t].all():
                continue
            st = step[lo:hi - 1].copy()
            st[max(0, sp - lo - 2):sp - lo + 2] = 0          # 排除尖峰本身造成的差分
            j = int(st.argmax())
            if best is None or st[j] > best[0]:
                best = (st[j], sid, sp, lo + j)
    _, sid, sp, iface = best
    seg, gap = segs[sid], tm[scen][sid]
    model = load("v6b_s0")
    o = internals(model, seg, gap, scen)
    lo, hi = sp - H, sp + H
    z = seg.depth[lo:hi]
    sd, mu = ds.norm.y_std[t], ds.norm.y_mean[t]
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
    ax = axes[0]
    ax.plot(z, seg.y[lo:hi, t] * sd + mu, color=INK, lw=1.4, label="True log")
    ax.plot(z, masks.corrupt_y(seg, scen)[lo:hi, t] * sd + mu, color=MUTED, lw=1, marker=".", ms=4, label="Observed (with injected spike)")
    ax.plot(z, o["yhat"][lo:hi, t] * sd + mu, color=C_V6, lw=2, label="ST-KF v6 output")
    ax.set_ylabel(f"{tg} ({UNIT[tg]})")
    ax.legend(frameon=False, fontsize=8, loc="best")
    axes[1].plot(z, o["phi"][lo:hi, t], color=C_V6, lw=2, marker="o", ms=3)
    axes[1].set_ylabel("φ_t")
    axes[2].plot(z, o["o"][lo:hi, t] * sd, color=C_V5, lw=2, marker="D", ms=3)
    axes[2].set_ylabel(f"o_t ({UNIT[tg]})")
    axes[2].set_xlabel("Depth (m)")
    for a in axes:
        a.axvline(seg.depth[sp], color=C_V5, lw=1, ls=":")
        a.axvline(seg.depth[iface] + 0.076, color=MUTED, lw=1, ls="--")
        style(a)
    axes[0].set_title(f"well {seg.well}, {scen} ({tg}); dotted = injected spike, dashed = largest true step within ±{H} samples", fontsize=8)
    fig.suptitle("Point-wise transition coefficient φ_t and Hampel outlier term o_t (id_test, seed 0; window chosen by rule)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "phi_spike_response.png", dpi=200)
    plt.close(fig)
    info = {"well": seg.well, "spike_depth": float(seg.depth[sp]), "iface_depth": float(seg.depth[iface]),
            "phi_at_spike": float(o["phi"][sp, t]), "phi_at_iface": float(o["phi"][iface:iface + 2, t].min()),
            "phi_window_median": float(np.median(o["phi"][lo:hi, t])),
            "o_at_spike": float(o["o"][sp, t] * sd), "o_nonzero_other": int((np.abs(o["o"][lo:hi, t]) > 0).sum() - (abs(o["o"][sp, t]) > 0)),
            "spike_amp": float((masks.corrupt_y(seg, scen)[sp, t] - seg.y[sp, t]) * sd)}
    (FIG / "phi_spike_response.json").write_text(json.dumps(info, indent=2))
    print("phi", info)


def fig_tracks(ds, tm, segs):
    """主文多轨对比：id_test、S2_20m；示例 = 两条曲线在缺口±40 点内都可评估、且缺口内 DTC 真值最大单步跳变最大的缺口。
    v6b / Transformer / SAITS 均为 5 种子平均；阴影 = v6b 骨干 ±2σ_t（融合前先验不确定度，5 种子 σ 平均），只画在缺口内。"""
    scen, H = "S2_20m", 40
    best = None
    for sid, gap in tm[scen].items():
        seg = segs[sid]
        if ds.roles[seg.well] != ROLE:
            continue
        for a, b in runs_of(gap):
            if a < H or b + H > len(gap) or not seg.y_eval[a - H:b + H].all():
                continue
            st = np.abs(np.diff(seg.y[a:b, 1])).max() * ds.norm.y_std[1]
            if best is None or st > best[0]:
                best = (st, sid, a, b)
    _, sid, a, b = best
    seg, gap = segs[sid], tm[scen][sid]
    lo, hi = a - H, b + H
    z = seg.depth[lo:hi]
    yt = ds.norm.y_inv(seg.y)
    lin = ds.norm.y_inv(assemble(seg, gap)[:, 10:12])
    fam = {"Transformer": ("v3_transformer", "#1baf7a", "^"), "SAITS": ("v3_saits", C_V5, "D")}
    pred = {k: np.mean([np.load(ROOT / "runs" / f"{f}_s{s}" / "preds" / f"{scen}.npz")[sid] for s in range(5)], 0) for k, (f, _, _) in fam.items()}
    pred["v6"] = np.mean([np.load(ROOT / "runs" / f"v6b_s{s}" / "preds" / f"{scen}.npz")[sid] for s in range(5)], 0)
    sig, phi = [], []
    for s in range(5):
        model = load(f"v6b_s{s}")
        o = internals(model, seg, gap, scen)
        sig.append(np.exp(0.5 * o["lv"]) * ds.norm.y_std)
        phi.append(o["phi"])
        del model
    sig, phi = np.mean(sig, 0), np.mean(phi, 0)
    torch.cuda.empty_cache()
    g = slice(a, b)
    rm = lambda p, t: float(np.sqrt(np.mean((p[g, t] - yt[g, t]) ** 2)))
    fig, axes = plt.subplots(1, 3, figsize=(10, 8.5), sharey=True, gridspec_kw={"width_ratios": [1.3, 1.3, 0.7]})
    info = {"well": seg.well, "gap_top": float(seg.depth[a]), "gap_bottom": float(seg.depth[b - 1])}
    for t, (ax, tg) in enumerate(zip(axes[:2], ("RHOB", "DTC"))):
        ax.axhspan(seg.depth[a], seg.depth[b - 1], color=GRID, lw=0)
        ax.fill_betweenx(z[a - lo:b - lo], pred["v6"][g, t] - 2 * sig[g, t], pred["v6"][g, t] + 2 * sig[g, t], color=C_V6, alpha=0.18, lw=0,
                         label="ST-KF v6 ±2σ_t (backbone)")
        ax.plot(yt[lo:hi, t], z, color=INK, lw=1.6, label="True log (observed outside gap)")
        gg = slice(a - 1, b + 1)                         # 预测只画缺口内（含两端锚点），缺口外即实测值
        zg = seg.depth[gg]
        ax.plot(lin[gg, t], zg, color=C_LIN, lw=1.6, ls="--", label="Linear interpolation")
        for k, (f, c, mk) in fam.items():
            ax.plot(pred[k][gg, t], zg, color=c, lw=1.4, label=k)
        ax.plot(pred["v6"][gg, t], zg, color=C_V6, lw=2, label="ST-KF v6 (proposed)")
        ax.set_xlabel(f"{tg} ({UNIT[tg]})")
        ax.set_title(f"{tg} in-gap RMSE — Linear {rm(lin, t):.3g} · Transformer {rm(pred['Transformer'], t):.3g}\n"
                     f"SAITS {rm(pred['SAITS'], t):.3g} · ST-KF v6 {rm(pred['v6'], t):.3g}", fontsize=8)
        ax.grid(axis="x", color=GRID, lw=0.6)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        info[tg] = {k: rm(pred[k], t) for k in pred} | {"linear": rm(lin, t)}
    axes[2].plot(phi[lo:hi, 1], z, color=C_V6, lw=1.6)
    axes[2].axhspan(seg.depth[a], seg.depth[b - 1], color=GRID, lw=0)
    axes[2].set_xlabel("φ_t (DTC)")
    axes[2].set_xlim(0, 1.02)
    for s_ in ("top", "right"):
        axes[2].spines[s_].set_visible(False)
    axes[0].set_ylabel("Depth (m)")
    axes[0].invert_yaxis()
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"Well {seg.well}, 20 m gap (shaded), id_test; mean of 5 seeds. Gap chosen by rule: largest true DTC step inside the gap", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(FIG / "well_tracks_comparison.png", dpi=200)
    plt.close(fig)
    (FIG / "well_tracks_comparison.json").write_text(json.dumps(info, indent=2))
    print("tracks", info)


def main():
    which = sys.argv[1:] or ["boundary", "calib", "phi", "tracks"]
    ds = data.load()
    tm = masks.make_masks(ds)
    segs = {s.seg_id: s for w in ds.segments for s in ds.segments[w]}
    for k in which:
        {"boundary": fig_boundary, "calib": fig_calib, "phi": fig_phi, "tracks": fig_tracks}[k](ds, tm, segs)
        print("done", k, flush=True)


if __name__ == "__main__":
    main()
