"""批 2C：验证集（val 10 口井）超参敏感性（推理期，不重训），对给定模型族的 5 个种子取平均。

三组：
  tau   Hampel 阈值下界 τ_min ∈ {0, 0.5, 1, 1.5, 2, 3, ∞(关闭 ST)}
  phi   过程方差中的 φ0 固定为 φ_max ∈ {0.85, 0.90, 0.95, 0.985, 0.995, 0.9995}（q = σ²(1−φ_max²)），同时记录锚点处 R/q 与平滑尺度
  win   推理滑窗长度 L ∈ {256, 512, 1024, 2048}（步长 L/2），记录推理耗时
输出: reports/eval/batch2_sensitivity.csv（group, value, scenario, target, rmse, mae, [R_over_q, smooth_pts, seconds]）
用法: CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/sensitivity_val.py v6f
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rv2 import data, masks  # noqa: E402
from rv2.models import build_model  # noqa: E402
from rv2.windows import N_CH, predict_segment  # noqa: E402

OUT = ROOT / "reports" / "eval"
GROUPS = {
    "tau": ([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, float("inf")],
            ["S0_point", "S1_1m", "S1_5m", "S2_20m", "S1_5m_spiky", "S2_20m_spiky"]),
    "phi": ([0.85, 0.90, 0.95, 0.985, 0.995, 0.9995], ["S0_point", "S1_1m", "S1_5m", "S2_20m", "S2_50m"]),
    "win": ([256, 512, 1024, 2048], ["S0_point", "S1_1m", "S1_5m", "S2_20m", "S2_50m", "S2_100m", "S7_whole"]),
}


def load(run: Path):
    meta = json.loads((run / "meta.json").read_text())
    model = build_model(meta["model"], in_ch=N_CH, **meta.get("kw", {}))
    ck = torch.load(run / "best.ckpt", map_location="cpu", weights_only=False)
    r = model.load_state_dict({k[6:]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}, strict=True)
    return model.cuda().eval(), meta


def main():
    fam = sys.argv[1]
    groups = sys.argv[2:] or list(GROUPS)
    ds = data.load()
    vm = masks.make_masks(ds, roles=("val",))
    segs = {s.seg_id: s for w in ds.wells("val") for s in ds.segments[w]}
    rows = []
    for seed in range(5):
        model, meta = load(ROOT / "runs" / f"{fam}_s{seed}")
        head = model.head
        saved = {k: getattr(head, k) for k in ("use_st", "tau_min", "q_phi_range", "keep_internals")}
        rq = []

        def hook(mod, inp, out):
            if mod.keep_internals and mod.last is not None:
                ob = inp[3].transpose(1, 2).to(torch.float64) > 0
                ratio = (mod.last["R"] / mod.last["q"]).expand_as(ob)[ob]
                if ratio.numel():
                    rq.append(float(ratio.median()))
        h = head.register_forward_hook(hook)
        for grp in groups:
            values, scens = GROUPS[grp]
            for v in values:
                L = None
                if grp == "tau":
                    if np.isinf(v):
                        head.use_st = False
                    else:
                        head.tau_min = v
                elif grp == "phi":
                    head.q_phi_range = (v, v)
                    head.keep_internals = True
                else:
                    L = int(v)
                rq.clear()
                for scen in scens:
                    base = masks.SCENARIOS[scen].get("base", scen)
                    acc = {}
                    torch.cuda.synchronize()
                    t0 = time.time()
                    for sid, gap in vm[base].items():
                        seg = segs[sid]
                        p = ds.norm.y_inv(predict_segment(model, seg, gap, torch.device("cuda"), L=L,
                                                          y=masks.corrupt_y(seg, scen), xin=masks.corrupt_x(seg, scen)))
                        yt = ds.norm.y_inv(seg.y)
                        for t in range(2):
                            m = gap & seg.y_eval[:, t]
                            if m.any():
                                e = p[m, t] - yt[m, t]
                                a = acc.setdefault((seg.well, t), [0.0, 0.0, 0])
                                a[0] += float((e ** 2).sum()); a[1] += float(np.abs(e).sum()); a[2] += int(m.sum())
                    torch.cuda.synchronize()
                    sec = time.time() - t0
                    for (w, t), (sse, sae, n) in acc.items():
                        rows.append({"group": grp, "value": v, "seed": seed, "scenario": scen, "target": ["RHOB", "DTC"][t],
                                     "well": w, "rmse": np.sqrt(sse / n), "mae": sae / n, "seconds": sec,
                                     "R_over_q": float(np.median(rq)) if rq else np.nan})
                for k, val in saved.items():
                    setattr(head, k, val)
            print("done", fam, seed, grp, flush=True)
        h.remove()
        del model
        torch.cuda.empty_cache()
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "batch2_sensitivity_wells.csv", index=False)
    # 逐井 → 每种子井平均 → 种子平均
    s = d.groupby(["group", "value", "seed", "scenario", "target"]).agg(
        rmse=("rmse", "mean"), mae=("mae", "mean"), seconds=("seconds", "first"), R_over_q=("R_over_q", "first")).reset_index()
    s = s.groupby(["group", "value", "scenario", "target"]).agg(
        rmse=("rmse", "mean"), rmse_seed_sd=("rmse", "std"), mae=("mae", "mean"), seconds=("seconds", "mean"),
        R_over_q=("R_over_q", "mean")).reset_index()
    s["smooth_pts"] = np.sqrt(s.R_over_q)
    s.to_csv(OUT / "batch2_sensitivity.csv", index=False)
    print(s.to_string())


if __name__ == "__main__":
    main()
