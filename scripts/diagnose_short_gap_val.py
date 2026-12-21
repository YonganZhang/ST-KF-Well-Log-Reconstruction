"""批 1A：验证集（val 10 口井）短缺口根因诊断 + 推理期 head 变体消融（不重训）。

只读取 val 井；不触碰任何测试井。
输出：
  reports/eval/batch1_diag_params.csv   逐运行：R、φ0、κ，缺口/实测点有效 φ_t 分位数，锚点 q_t、R/q_t、√(R/q_t)
  reports/eval/batch1_diag_trigger.csv  逐运行×场景：缺口边界 ≤3 点实测锚点上 Hampel 离群项 o≠0 的比例与平均幅度
  reports/eval/batch1_diag_decomp.csv   逐运行×场景×目标：误差三项分解 RMSE（线性插值 / m 不平滑 / RTS 残差偏差）
  reports/eval/batch1_diag_variants.csv 逐运行×场景×变体×井×目标：sse、n（物理单位），供汇总脚本做逐井检验
用法: CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/diagnose_short_gap_val.py [run ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rv2 import data, masks  # noqa: E402
from rv2.models import build_model  # noqa: E402
from rv2.windows import L_WIN, N_CH, assemble  # noqa: E402

OUT = ROOT / "reports" / "eval"
SCENS = ["S0_point", "S1_1m", "S1_3m", "S1_5m", "S1_5m_spiky", "S2_20m", "S7_whole"]
DEFAULT_RUNS = [f"{f}_s{s}" for f in ("v5_STKF_hw", "v5_STKF_h", "v3_STKF_noST") for s in range(5)]

VARIANTS = {
    "base": {},
    "a_noST": {"use_st": False},
    "b_phi98": {"phi_range": (0.0, 0.98)},
    "b_qbase": {"q_mode": "base", "q_phi_range": (0.85, 0.985)},
    "st_raw_tau": {"st_input": "raw", "tau_min": 1.5},
    "c_msmooth": {"_msmooth": True},
    "qbase+st_raw": {"q_mode": "base", "q_phi_range": (0.85, 0.985), "st_input": "raw", "tau_min": 1.5},
    "qbase+st_raw+msmooth": {"q_mode": "base", "q_phi_range": (0.85, 0.985), "st_input": "raw", "tau_min": 1.5,
                             "_msmooth": True},
}


def dist_to(mask: np.ndarray) -> np.ndarray:
    """每点到最近 mask=True 点的距离（点）；无 True 时为大数。"""
    n = len(mask)
    pos = np.arange(n)
    last = np.maximum.accumulate(np.where(mask, pos, -10 ** 9))
    nxt = np.minimum.accumulate(np.where(mask, pos, 10 ** 9)[::-1])[::-1]
    return np.minimum(pos - last, nxt - pos)


def load_run(run: Path):
    meta = json.loads((run / "meta.json").read_text())
    model = build_model(meta["model"], in_ch=N_CH, **meta.get("kw", {}))
    ck = torch.load(run / "best.ckpt", map_location="cpu", weights_only=False)
    r = model.load_state_dict({k[6:]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}, strict=False)
    assert not r.unexpected_keys and set(r.missing_keys) <= {"head.kappa_raw"}, r
    return model.cuda().eval(), meta


def _lin(v: torch.Tensor, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B,L,C) 只用 obs 点做线性插值（端外保持端值）；同时返回到最近观测点的距离（点）。"""
    B, L, C = v.shape
    pos = torch.arange(L, device=v.device)[None, :, None].expand(B, L, C)
    prev = torch.where(obs > 0, pos, torch.full_like(pos, -1)).cummax(1).values
    nxt = torch.where(obs > 0, pos, torch.full_like(pos, L)).flip(1).cummin(1).values.flip(1)
    hp, hn = prev >= 0, nxt < L
    vp = torch.gather(v, 1, prev.clamp(0, L - 1))
    vn = torch.gather(v, 1, nxt.clamp(0, L - 1))
    w = (pos - prev).to(v.dtype) / (nxt - prev).clamp_min(1).to(v.dtype)
    lin = torch.where(hp & hn, vp + w * (vn - vp), torch.where(hp, vp, torch.where(hn, vn, v)))
    big = torch.full_like(pos, 10 ** 6)
    d = torch.minimum(torch.where(hp, pos - prev, big), torch.where(hn, nxt - pos, big))
    return lin, d


@torch.no_grad()
def window_pass(model, xb: torch.Tensor):
    """返回 dict：每个变体的 ŷ，以及 base 变体的内部量。全部 (B,L,C) float32 标准化单位。"""
    x = model._br_clean(xb) if getattr(model, "br_clean", False) else xb
    x = model._input_wst(x) if model.input_wst else x
    if model.input_st:
        x = model._input_st(x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = model.backbone(x)
    C = model.out_ch
    m = o[..., :C].float()
    lv = (o[..., C:2 * C] + model.logvar_init).float()
    if getattr(model, "m_bridge", False):
        br, dist = x[..., 10:12].float(), x[..., 12:14].float()
        m = br + model.gate(dist) * m
    phi_t = o[..., 2 * C:3 * C].float() if model.adaptive_phi else None
    yo, ob = x[..., 6:8].float(), x[..., 8:10].float()
    head = model.head
    saved = {k: getattr(head, k) for k in ("use_st", "phi_range", "q_mode", "q_phi_range", "st_input", "tau_min")}
    res = {}
    lin_m, d = _lin(m, ob)
    for name, cfg in VARIANTS.items():
        for k, v in cfg.items():
            if not k.startswith("_"):
                setattr(head, k, v)
        mm = m
        if cfg.get("_msmooth"):
            # 推理期跨掩码平滑：缺口内 m ← lin(m) + g(d)(m − lin(m))，g = 1 − exp(−d/5)，d=到最近实测点距离（点）
            g = 1 - torch.exp(-d.float() / 5.0)
            mm = torch.where(ob > 0, m, lin_m + g * (m - lin_m))
        head.keep_internals = name == "base"
        res[name] = head(mm, lv, yo, ob, phi_t).float()
        if name == "base":
            last = head.last
            T = lambda t: t.transpose(1, 2).float()  # noqa: E731
            res["_phi"], res["_q"], res["_o"], res["_e"], res["_z"] = (T(last[k]) for k in ("phi", "q", "o", "e", "z"))
            res["_R"] = last["R"].float().reshape(-1)
        for k, v in saved.items():
            setattr(head, k, v)
        head.keep_internals = False
    res["_m"] = m
    res["_linm"] = lin_m
    res["_lv"] = lv
    return res


def segment_pass(model, seg, gap, scen):
    n = len(seg.depth)
    x = assemble(seg, gap, y=masks.corrupt_y(seg, scen), xin=masks.corrupt_x(seg, scen))
    L = min(L_WIN, n)
    starts = [0] if n <= L_WIN else list(range(0, n - L + 1, 512))
    if starts[-1] != n - L:
        starts.append(n - L)
    w = np.minimum(np.arange(1, L + 1), np.arange(L, 0, -1)).astype(np.float32)
    w = (w / w.max())[:, None]
    acc = np.zeros((n, 1), np.float32)
    out: dict[str, np.ndarray] = {}
    for i in range(0, len(starts), 16):
        st = starts[i:i + 16]
        xb = torch.from_numpy(np.stack([x[s:s + L] for s in st])).cuda()
        r = window_pass(model, xb)
        R = r.pop("_R").cpu().numpy()
        for k, v in r.items():
            v = v.cpu().numpy()
            if k not in out:
                out[k] = np.zeros((n, v.shape[-1]), np.float32)
            for j, s in enumerate(st):
                out[k][s:s + L] += v[j] * w
        for s in st:
            acc[s:s + L] += w
    out = {k: v / np.maximum(acc, 1e-6) for k, v in out.items()}
    out["_R"] = R
    out["_x"] = x
    return out


def main():
    runs = [ROOT / "runs" / r for r in (sys.argv[1:] or DEFAULT_RUNS)]
    ds = data.load()
    vm = masks.make_masks(ds, roles=("val",))
    segs = {s.seg_id: s for w in ds.wells("val") for s in ds.segments[w]}
    ystd = ds.norm.y_std
    P, TR, DC, VA = [], [], [], []
    for run in runs:
        model, meta = load_run(run)
        fam, seed = run.name.rsplit("_s", 1)
        kappa = (1 + torch.nn.functional.softplus(model.head.kappa_raw)).detach().cpu().numpy()
        phi0 = torch.sigmoid(model.head.phi_raw).detach().cpu().numpy()
        # 内部量累积（S0_point + S1_1m 干净场景，作为短缺口代表）
        acc = {t: {"phi_gap": [], "phi_obs": [], "q_anchor": [], "R": None} for t in range(2)}
        for scen in SCENS:
            dec = {t: {"lin": [], "mstep": [], "rts": [], "tot": []} for t in range(2)}
            trig = {t: [0, 0, 0.0] for t in range(2)}
            for sid, gap in vm[scen].items():
                if not gap.any():
                    continue
                seg = segs[sid]
                r = segment_pass(model, seg, gap, scen)
                x = r["_x"]
                for t in range(2):
                    ev = gap & seg.y_eval[:, t]
                    obs = x[:, 8 + t] > 0
                    # 到缺口的距离（点）：只在实测点上有意义
                    dg = dist_to(gap)
                    anchor = obs & (dg <= 3)
                    for vn in VARIANTS:
                        e = (r[vn][:, t] - seg.y[:, t]) * ystd[t]
                        VA.append({"run": run.name, "family": fam, "seed": int(seed), "scenario": scen, "variant": vn,
                                   "well": seg.well, "target": ["RHOB", "DTC"][t], "n": int(ev.sum()),
                                   "sse": float((e[ev] ** 2).sum()), "sae": float(np.abs(e[ev]).sum())})
                    ylin = x[:, 10 + t]
                    dec[t]["lin"].append(((ylin - seg.y[:, t]) * ystd[t])[ev])
                    dec[t]["mstep"].append(((r["_m"][:, t] - r["_linm"][:, t]) * ystd[t])[ev])
                    linz = ylin - r["_linm"][:, t]           # lin(y_obs) − lin(m) = lin(z)
                    dec[t]["rts"].append(((r["_e"][:, t] - linz) * ystd[t])[ev])
                    dec[t]["tot"].append(((r["base"][:, t] - seg.y[:, t]) * ystd[t])[ev])
                    oo = np.abs(r["_o"][:, t])
                    trig[t][0] += int(anchor.sum())
                    trig[t][1] += int((anchor & (oo > 1e-6)).sum())
                    trig[t][2] += float(oo[anchor].sum() * ystd[t])
                    if scen in ("S0_point", "S1_1m"):
                        acc[t]["phi_gap"].append(r["_phi"][gap, t])
                        acc[t]["phi_obs"].append(r["_phi"][obs & (dg > 30), t])
                        acc[t]["q_anchor"].append(r["_q"][anchor, t])
                        acc[t]["R"] = float(r["_R"][t])
            for t in range(2):
                tg = ["RHOB", "DTC"][t]
                rm = {k: float(np.sqrt(np.mean(np.concatenate(v) ** 2))) if v else np.nan for k, v in dec[t].items()}
                DC.append({"run": run.name, "family": fam, "seed": int(seed), "scenario": scen, "target": tg,
                           "rmse_total": rm["tot"], "rmse_lin_err": rm["lin"], "rmse_m_step": rm["mstep"],
                           "rmse_rts_dev": rm["rts"]})
                TR.append({"run": run.name, "family": fam, "seed": int(seed), "scenario": scen, "target": tg,
                           "anchor_pts": trig[t][0], "o_nonzero_rate": trig[t][1] / max(trig[t][0], 1),
                           "mean_abs_o_phys": trig[t][2] / max(trig[t][0], 1)})
        for t in range(2):
            pg = np.concatenate(acc[t]["phi_gap"]); po = np.concatenate(acc[t]["phi_obs"])
            qa = np.concatenate(acc[t]["q_anchor"]); R = acc[t]["R"]
            P.append({"run": run.name, "family": fam, "seed": int(seed), "target": ["RHOB", "DTC"][t],
                      "R": R, "phi0": float(phi0[t]), "kappa": float(kappa[t]),
                      "phi_gap_mean": float(pg.mean()), "phi_gap_p10": float(np.quantile(pg, .1)),
                      "phi_gap_p50": float(np.median(pg)), "phi_gap_p90": float(np.quantile(pg, .9)),
                      "phi_obs_mean": float(po.mean()), "frac_gap_phi_ge_0999": float((pg >= 0.999).mean()),
                      "q_anchor_median": float(np.median(qa)), "R_over_q_anchor_median": float(R / np.median(qa)),
                      "smooth_scale_pts": float(np.sqrt(R / np.median(qa)))})
        print("done", run.name, flush=True)
        del model
        torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(P).to_csv(OUT / "batch1_diag_params.csv", index=False)
    pd.DataFrame(TR).to_csv(OUT / "batch1_diag_trigger.csv", index=False)
    pd.DataFrame(DC).to_csv(OUT / "batch1_diag_decomp.csv", index=False)
    pd.DataFrame(VA).to_csv(OUT / "batch1_diag_variants.csv", index=False)


if __name__ == "__main__":
    main()
