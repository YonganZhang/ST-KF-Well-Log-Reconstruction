"""LightGBM 逐点跨曲线基线（只用 5 条输入曲线，不看已测目标；与缺失场景无关）。

用法: .venv/bin/python scripts/train_lgbm.py --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rv2 import data, masks  # noqa: E402


def stack(ds, role, t):
    X, Y = [], []
    for w in ds.wells(role):
        for s in ds.segments[w]:
            m = s.x_valid & s.y_eval[:, t]
            X.append(s.x[m]); Y.append(s.y[m, t])
    return np.concatenate(X), np.concatenate(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ds = data.load()
    out = ROOT / "runs" / f"lgbm_s{a.seed}"
    (out / "preds").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    models = []
    for t in range(2):
        Xtr, ytr = stack(ds, "train", t)
        Xva, yva = stack(ds, "val", t)
        m = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.03, num_leaves=63, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.9, random_state=a.seed, n_jobs=16, verbose=-1)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(100, verbose=False)])
        models.append(m)
    train_s = time.time() - t0
    tm = masks.make_masks(ds)
    vm = masks.make_masks(ds, roles=("val",))
    cache = {}
    for scen in masks.SCENARIOS:
        res = {}
        for mm in (tm, vm):
            for sid in mm[scen]:
                if sid not in cache:
                    seg = next(s for s in ds.segments[sid.split('#')[0]] if s.seg_id == sid)
                    p = np.stack([models[t].predict(seg.x) for t in range(2)], 1)
                    cache[sid] = ds.norm.y_inv(p).astype(np.float32)
                res[sid] = cache[sid]
        np.savez_compressed(out / "preds" / f"{scen}.npz", **res)
    meta = {"model": "lgbm", "seed": a.seed, "train_seconds": train_s, "n_trees": [m.best_iteration_ for m in models]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


if __name__ == "__main__":
    main()
