"""新西兰 Taranaki 盆地跨盆地零样本评测（只读 data/raw/taranaki，不写 data/）。

清洗规则与 FORCE 2020 清洗（clean_force.py v2）一致：深度去重与 >0.5 m 断点切段、占位符/零/非有限、物理范围、
CALI 小值、死曲线、CALI 卡臂、≤2 点孤立尖峰、RHOB 坏井眼（|DRHO|>0.15 或 CALI−BS>2 in）；
另按 audit_raw.py 的单位提示剔除单位异常井×曲线（NPHI 百分数、DTC µs/m、RHOB kg/m³、CALI mm）。
标准化用 FORCE 训练井统计量（零样本：不在 Taranaki 上重新拟合任何东西）。

用法:
  .venv/bin/python scripts/eval_taranaki_zeroshot.py --audit                         # 只做清洗统计
  CUDA_VISIBLE_DEVICES=5 .venv/bin/python scripts/eval_taranaki_zeroshot.py --smoke 6 --fam STKF-v6b=v6b --seeds 0
  Zero-shot Taranaki evaluation with frozen FORCE models:
  .venv/bin/python scripts/eval_taranaki_zeroshot.py --tag full --seeds 0,1,2,3,4 \
      --fam STKF=v6b_m14,STKF-base=v6b,Transformer=v3_transformer,SAITS=v3_saits,BiGRU=v3_bigru,LightGBM=lgbm
输出 reports/eval/taranaki_clean_counts.csv、taranaki_wells.csv、taranaki_<tag>_metrics.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from audit_raw import UNIT_HINT  # noqa: E402
from clean_force import (CALI_FLAT_MIN, DRHO_MAX, FLAT_MIN, FLAT_TOL_REL, PHYS, RAIL_HI, RAIL_LO,  # noqa: E402
                         SEG_BREAK_M, SENTINELS, WASHOUT_IN, ZERO_INVALID, flat_mask, hampel_isolated)

from rv2 import data, masks  # noqa: E402
from rv2.data import MIN_SEG, Dataset, Segment  # noqa: E402
from rv2.windows import assemble  # noqa: E402

CSV = ROOT / "data" / "raw" / "taranaki" / "taranaki-basin-curated-well-logs" / "logs.csv"
E = ROOT / "reports" / "eval"
INPUTS, TARGETS = ["GR", "NPHI", "CALI", "RDEP", "RMED"], ["RHOB", "DTC"]
CURVES = INPUTS + TARGETS + ["BS", "DRHO"]
SCEN = ["S1_5m", "S2_20m", "S3_natural", "S7_whole"]
FLAT_CURVES = ["GR", "RHOB", "DTC", "NPHI", "RDEP", "RMED"]


def load_raw() -> pd.DataFrame:
    cols = {"WELLNAME": "WELL", "DEPT": "DEPTH", "DENS": "RHOB", "NEUT": "NPHI", "RESD": "RDEP", "RESM": "RMED",
            "GR": "GR", "CALI": "CALI", "DTC": "DTC", "BS": "BS", "DRHO": "DRHO"}
    df = pd.read_csv(CSV, usecols=list(cols), low_memory=False).rename(columns=cols)
    return df.sort_values(["WELL", "DEPTH"]).reset_index(drop=True)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    counts = []

    def rec(step, curve, n_nan=0, n_flag=0):
        counts.append({"step": step, "curve": curve, "n_set_nan": int(n_nan), "n_flagged": int(n_flag),
                       "n_valid_after": int(df[curve].notna().sum()) if curve in df else -1})

    for c in CURVES:
        rec("0_raw", c)
    dup = df.duplicated(["WELL", "DEPTH"]).to_numpy()
    df = df.loc[~dup].reset_index(drop=True)
    rec("1_dup_depth_rows_dropped", "WELL", dup.sum())
    brk = (df.groupby("WELL")["DEPTH"].diff().fillna(0) > SEG_BREAK_M).astype(int)
    df["SEG_ID"] = df["WELL"].astype(str) + "#" + brk.groupby(df["WELL"]).cumsum().astype(str)
    for c in CURVES:
        v = pd.to_numeric(df[c], errors="coerce")
        m = ~np.isfinite(v.fillna(0).to_numpy()) | v.isin(SENTINELS + [-999.98999, -999.99]).to_numpy()
        if c in ZERO_INVALID:
            m |= (v == 0).to_numpy()
        df.loc[m, c] = np.nan
        rec("2_sentinel_zero_inf", c, m.sum())
    # 单位异常井×曲线：整条剔除（不做单位换算，避免猜错单位）
    bad_units = []
    for c, hints in UNIT_HINT.items():
        med = df.groupby("WELL")[c].median()
        for (lo, hi), unit in hints:
            for w in med[(med >= lo) & (med <= hi)].index:
                bad_units.append({"well": w, "curve": c, "median": float(med[w]), "suspect_unit": unit})
                n = df.loc[df.WELL == w, c].notna().sum()
                df.loc[df.WELL == w, c] = np.nan
                rec("2b_unit_suspect_well_curve_dropped", c, n)
    for c in CURVES:
        lo, hi = PHYS[c]
        m = (df[c].notna() & ~df[c].between(lo, hi)).to_numpy()
        df.loc[m, c] = np.nan
        rec("3_out_of_phys", c, m.sum())
    m = (df.CALI < np.maximum(5.0, df.BS.fillna(0).to_numpy() - 1.5)).to_numpy()
    df.loc[m, "CALI"] = np.nan
    rec("3b_cali_small", "CALI", m.sum())
    for c in ("RDEP", "RMED"):
        df[c + "_RAIL"] = (df[c] >= RAIL_HI) | (df[c] <= RAIL_LO)
    iqr = {c: float(df[c].quantile(.75) - df[c].quantile(.25)) for c in FLAT_CURVES}
    n_flat = dict.fromkeys(FLAT_CURVES, 0)
    n_spk = dict.fromkeys(INPUTS + TARGETS, 0)
    n_cal = 0
    for _, idx in df.groupby("SEG_ID").groups.items():
        idx = np.asarray(idx)
        for c in FLAT_CURVES:
            x = df.loc[idx, c].to_numpy(float)
            xs = np.log10(x) if c in ("RDEP", "RMED") else x
            mm = flat_mask(xs, FLAT_TOL_REL * (iqr[c] if c not in ("RDEP", "RMED") else 1.0), FLAT_MIN)
            if c in ("RDEP", "RMED"):
                mm &= ~df.loc[idx, c + "_RAIL"].to_numpy()
            n_flat[c] += mm.sum()
            df.loc[idx[mm], c] = np.nan
        mm = flat_mask(df.loc[idx, "CALI"].to_numpy(float), 0.0, CALI_FLAT_MIN)
        n_cal += mm.sum()
        df.loc[idx[mm], "CALI"] = np.nan
        for c in INPUTS + TARGETS:
            s = df.loc[idx, c]
            s = np.log10(s) if c in ("RDEP", "RMED") else s
            mm = hampel_isolated(s.reset_index(drop=True))
            n_spk[c] += mm.sum()
            df.loc[idx[mm], c] = np.nan
    for c in FLAT_CURVES:
        rec("4_dead_curve_flat>=3m", c, n_flat[c])
    rec("4b_cali_stuck>=6m", "CALI", n_cal)
    for c in INPUTS + TARGETS:
        rec("5_isolated_spike<=2pts", c, n_spk[c])
    bad = (df.DRHO.abs() > DRHO_MAX) | ((df.CALI - df.BS) > WASHOUT_IN)
    df["RHOB_BADHOLE"] = bad & df.RHOB.notna()
    rec("6_rhob_badhole_flag", "RHOB", 0, df.RHOB_BADHOLE.sum())
    for c in ("RDEP", "RMED"):
        df["LOG_" + c] = np.log10(df[c])
    df["INPUT_VALID"] = df[INPUTS].notna().all(axis=1)
    df["EVAL_RHOB"] = df.INPUT_VALID & df.RHOB.notna() & ~df.RHOB_BADHOLE
    df["EVAL_DTC"] = df.INPUT_VALID & df.DTC.notna()
    for c in ("INPUT_VALID", "EVAL_RHOB", "EVAL_DTC"):
        counts.append({"step": "9_final_mask", "curve": c, "n_set_nan": 0, "n_flagged": 0, "n_valid_after": int(df[c].sum())})
    return df, pd.DataFrame(counts), pd.DataFrame(bad_units)


def to_segments(df: pd.DataFrame, norm) -> dict[str, list[Segment]]:
    out: dict[str, list[Segment]] = {}
    feats = ["GR", "NPHI", "CALI", "LOG_RDEP", "LOG_RMED"]
    for (w, sid), g in df.groupby(["WELL", "SEG_ID"], sort=True):
        ye = np.stack([g.EVAL_RHOB.to_numpy(), g.EVAL_DTC.to_numpy()], 1)
        if len(g) < MIN_SEG or not ye.any():
            continue
        xv = g.INPUT_VALID.to_numpy()
        x = np.nan_to_num((g[feats].to_numpy(float) - norm.x_mean) / norm.x_std, nan=0.0)
        x[~xv] = 0.0
        y = np.nan_to_num((g[TARGETS].to_numpy(float) - norm.y_mean) / norm.y_std, nan=0.0)
        y[~ye] = 0.0
        n = len(g)
        out.setdefault(w, []).append(Segment(w, "TK:" + sid, g.DEPTH.to_numpy(float), x.astype(np.float32), xv,
                                             y.astype(np.float32), ye, np.full(n, ""), np.zeros(n), g.RHOB_BADHOLE.to_numpy()))
    return out


def load_model(run):
    """训练运行或零训练推理变体（meta_infer.json，如 v6b_m14_s0）。"""
    from rv2.runio import load_run_model
    return load_run_model(run).cuda().eval()


class LGBMModel:
    """LightGBM 逐点跨曲线基线：runs/lgbm_s* 未保存模型文件，按 train_lgbm.py 同一配置与种子在 FORCE 训练井上重训。"""

    def __init__(self, fds, seed):
        import lightgbm as lgb
        from train_lgbm import stack
        self.models = []
        for t in range(2):
            Xtr, ytr = stack(fds, "train", t)
            Xva, yva = stack(fds, "val", t)
            m = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.03, num_leaves=63, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.9, random_state=seed, n_jobs=16, verbose=-1)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(100, verbose=False)])
            self.models.append(m)

    def predict(self, seg):
        return np.stack([m.predict(seg.x) for m in self.models], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true", help="只做清洗统计，不跑模型")
    ap.add_argument("--smoke", type=int, default=0, help="只取 N 口井做烟雾验证（按井名等间隔抽取）")
    ap.add_argument("--fam", default="STKF-v6b=v6b")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--min-pts", type=int, default=2000, help="每口井两条目标合计至少多少个可评估点")
    ap.add_argument("--tag", default="smoke")
    a = ap.parse_args()
    t0 = time.time()
    fds = data.load()
    df, counts, bad_units = clean(load_raw())
    counts.to_csv(E / "taranaki_clean_counts.csv", index=False)
    bad_units.to_csv(E / "taranaki_unit_dropped.csv", index=False)
    segs = to_segments(df, fds.norm)
    wells = pd.DataFrame([{"well": w, "n_seg": len(s), "n_pts": sum(len(x.depth) for x in s),
                           "eval_rhob": int(sum(x.y_eval[:, 0].sum() for x in s)),
                           "eval_dtc": int(sum(x.y_eval[:, 1].sum() for x in s))} for w, s in segs.items()])
    wells["usable"] = (wells.eval_rhob + wells.eval_dtc) >= a.min_pts
    wells.to_csv(E / "taranaki_wells.csv", index=False)
    print(counts[counts.step.str.startswith(("0_", "9_"))].to_string(index=False))
    print(f"单位异常剔除 {len(bad_units)} 井×曲线；可用井 {int(wells.usable.sum())}/{df.WELL.nunique()}，"
          f"耗时 {time.time() - t0:.0f}s")
    if a.audit:
        return
    use = sorted(wells[wells.usable].well)
    if a.smoke:
        use = use[:: max(1, len(use) // a.smoke)][: a.smoke]
    # 伪数据集：Taranaki 井 + FORCE 训练井（S3 天然缺失长度分布只取自 FORCE 训练井）
    roles = {**{w: "taranaki" for w in use}, **{w: "train" for w in fds.wells("train")}}
    tds = Dataset(roles=roles, norm=fds.norm, segments={**{w: segs[w] for w in use},
                                                         **{w: fds.segments[w] for w in fds.wells("train")}})
    tm = masks.make_masks(tds, roles=("taranaki",))
    from rv2.windows import predict_segment
    dev = torch.device("cuda")
    fams = dict(it.split("=") for it in a.fam.split(","))
    rows = []
    for name, fam in [("Linear", None)] + list(fams.items()):
        for sd in ([None] if fam is None else [int(s) for s in a.seeds.split(",")]):
            model = None if fam is None else (LGBMModel(fds, sd) if fam == "lgbm" else load_model(f"{fam}_s{sd}"))
            for scen in SCEN:
                if fam is None and scen == "S7_whole":
                    continue
                for w in use:
                    for seg in segs[w]:
                        gap = tm[scen][seg.seg_id]
                        if not gap.any():
                            continue
                        if model is None:
                            p = assemble(seg, gap)[:, 10:12]
                        elif isinstance(model, LGBMModel):
                            p = model.predict(seg)
                        else:
                            p = predict_segment(model, seg, gap, dev)
                        pr, yt = fds.norm.y_inv(p), fds.norm.y_inv(seg.y)
                        for t, tg in enumerate(TARGETS):
                            m = gap & seg.y_eval[:, t]
                            if m.any():
                                e = pr[m, t] - yt[m, t]
                                rows.append({"model": name, "seed": sd, "scenario": scen, "target": tg, "well": w,
                                             "sse": float((e ** 2).sum()), "sae": float(np.abs(e).sum()), "n": int(m.sum()),
                                             "sum_y": float(yt[m, t].sum()), "sum_y2": float((yt[m, t] ** 2).sum())})
            del model
    d = pd.DataFrame(rows)
    d.to_csv(E / f"taranaki_{a.tag}_raw.csv", index=False)
    w = d.groupby(["model", "scenario", "target", "well"])[["sse", "sae", "n", "sum_y", "sum_y2"]].mean().reset_index()
    w["rmse"] = np.sqrt(w.sse / w.n)
    g = w.groupby(["model", "scenario", "target"])
    T = g.rmse.mean().rename("rmse_wellmean").to_frame()
    T["mae_pooled"] = g.sae.sum() / g.n.sum()
    sst = g.sum_y2.sum() - g.sum_y.sum() ** 2 / g.n.sum()
    T["r2_pooled"] = 1 - g.sse.sum() / sst
    T["n_wells"] = g.size()
    T = T.reset_index()
    T.to_csv(E / f"taranaki_{a.tag}_metrics.csv", index=False)
    print(T.round(4).to_string(index=False))
    print(f"井 {len(use)}，总耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
