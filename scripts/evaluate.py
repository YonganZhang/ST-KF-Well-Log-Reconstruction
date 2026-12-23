"""评估：逐井、逐场景、逐目标计算缺失点上的 RMSE/MAE/偏差；对每个运行同时评估 网络原始 / +RTS 固定参数 / +RTS 本井自适应。

用法: .venv/bin/python scripts/evaluate.py runs/*_s*   → reports/eval/metrics_long.csv（追加/覆盖同 run 行）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rv2 import data, masks  # noqa: E402
from rv2.rts import estimate_params, linear_bridge, pool_params, rts_smooth  # noqa: E402

OUT = ROOT / "reports" / ("eval" if data.TARGET_SET == "paper" else "other_targets")


def seg_index(ds):
    return {s.seg_id: s for w in ds.segments for s in ds.segments[w]}


def true_y(ds, seg):
    return ds.norm.y_inv(seg.y)


def score_rows(base: dict, seg, yt, pred, gap, t):
    m = gap & seg.y_eval[:, t]
    if not m.any():
        return None
    e = pred[m] - yt[m, t]
    return {**base, "n": int(m.sum()), "sse": float((e ** 2).sum()), "sae": float(np.abs(e).sum()), "se": float(e.sum())}


def evaluate_run(run: Path, ds, segidx, tm, vm) -> list[dict]:
    meta = json.loads((run / "meta.json").read_text())
    rows = []
    CC = np.load(run / "preds" / "S7_whole.npz")  # 跨曲线预测：目标全部遮挡时的输出
    for scen in masks.SCENARIOS:
        if not (run / "preds" / f"{scen}.npz").exists():
            continue
        P = np.load(run / "preds" / f"{scen}.npz")
        # 固定参数：验证井上本场景观测残差估计后取中位数（逐目标）
        fixed = []
        for t in range(2):
            ps = []
            for sid, gap in vm[scen].items():
                seg = segidx[sid]
                obs = seg.y_eval[:, t] & ~gap
                p = estimate_params(true_y(ds, seg)[:, t] - P[sid][:, t], obs)
                if p is not None:
                    ps.append(p)
            fixed.append(pool_params(ps))
        fixed_cc = []
        for t in range(2):
            ps = []
            for sid, gap in vm[scen].items():
                seg = segidx[sid]
                obs = seg.y_eval[:, t] & ~gap
                if sid in CC.files:
                    p = estimate_params(true_y(ds, seg)[:, t] - CC[sid][:, t], obs)
                    if p is not None:
                        ps.append(p)
            fixed_cc.append(pool_params(ps))
        for sid, gap in tm[scen].items():
            seg = segidx[sid]
            role = ds.roles[seg.well]
            yt = true_y(ds, seg)
            yo = ds.norm.y_inv(masks.corrupt_y(seg, scen))   # 输入中可见的“已测值”（spiky 场景含尖峰）
            for t in range(2):
                obs = seg.y_eval[:, t] & ~gap
                pr = P[sid][:, t].astype(float)
                res = yo[:, t] - pr
                variants = {"net": pr}
                if obs.any():
                    ef, _ = rts_smooth(res, obs, fixed[t], use_mu=False)
                    variants["rts_fixed"] = pr + ef
                    pa = estimate_params(res, obs) or fixed[t]
                    ea, _ = rts_smooth(res, obs, pa, use_mu=True)
                    variants["rts_adapt"] = pr + ea
                else:
                    variants["rts_fixed"] = pr
                    variants["rts_adapt"] = pr
                # 跨曲线预测 + 观测锚定 RTS（残差相对跨曲线预测定义，网络在已测点与缺失点上的预测口径一致）
                cc = CC[sid][:, t].astype(float) if sid in CC.files else pr
                variants["cc"] = cc
                if obs.any():
                    rc = yo[:, t] - cc
                    pc = estimate_params(rc, obs) or fixed_cc[t]
                    ec, _ = rts_smooth(rc, obs, pc, use_mu=True)
                    variants["cc_rts"] = cc + ec
                else:
                    variants["cc_rts"] = cc
                for v, pred in variants.items():
                    r = score_rows({"run": run.name, "model": meta["model"], "kw": json.dumps(meta.get("kw", {})),
                                    "seed": meta["seed"], "variant": v, "role": role, "well": seg.well,
                                    "scenario": scen, "target": data.TARGETS[t]}, seg, yt, pred, gap, t)
                    if r:
                        rows.append(r)
    return rows


def linear_rows(ds, segidx, tm) -> list[dict]:
    rows = []
    for scen in masks.SCENARIOS:
        if "_xn" in scen:  # Linear does not use predictors
            continue
        for sid, gap in tm[scen].items():
            seg = segidx[sid]
            yt = true_y(ds, seg)
            yo = ds.norm.y_inv(masks.corrupt_y(seg, scen))
            for t in range(2):
                obs = seg.y_eval[:, t] & ~gap
                pred = linear_bridge(yo[:, t], obs)
                if np.isnan(pred).all():
                    continue
                r = score_rows({"run": "linear", "model": "linear", "kw": "{}", "seed": 0, "variant": "net",
                                "role": ds.roles[seg.well], "well": seg.well, "scenario": scen,
                                "target": data.TARGETS[t]}, seg, yt, pred, gap, t)
                if r:
                    rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="metrics_long.csv")
    ap.add_argument("--no-linear", action="store_true")
    a = ap.parse_args()
    ds = data.load()
    segidx = seg_index(ds)
    tm = masks.make_masks(ds)
    vm = masks.make_masks(ds, roles=("val",))
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / a.out
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    rows = []
    runs = [Path(r) for r in a.runs if (Path(r) / "meta.json").exists()]
    for r in runs:
        rows += evaluate_run(r, ds, segidx, tm, vm)
        print("evaluated", r.name, flush=True)
    if not a.no_linear and (old.empty or "linear" not in set(old.get("run", []))):
        rows += linear_rows(ds, segidx, tm)
    new = pd.DataFrame(rows)
    if not old.empty:
        old = old[~old.run.isin(new.run.unique())]
    allr = pd.concat([old, new], ignore_index=True)
    # 逐井汇总（多段合并）
    allr = allr.groupby(["run", "model", "kw", "seed", "variant", "role", "well", "scenario", "target"], as_index=False)[["n", "sse", "sae", "se"]].sum()
    allr["rmse"] = np.sqrt(allr.sse / allr.n)
    allr["mae"] = allr.sae / allr.n
    allr["bias"] = allr.se / allr.n
    allr.to_csv(f, index=False)
    print("rows", len(allr))


if __name__ == "__main__":
    main()
