"""FORCE 2020 清洗 v2：规则固定、逐步计数、不改原始文件。

v2 根据 DeepSeek 抽查（_reports/_foreign_aid/20261105T152707__deepseek__864026）修订：
  - Hampel 下限 0.1→0.3×全井 MAD，且只删 ≤2 点的孤立尖峰（连续 ≥3 点视为薄层/煤层，保留）
  - 平直段改为“容差+长度”，覆盖 ±0.001 抖动的死曲线；电阻率轨顶/轨底值保留并标记 RAIL，不置缺失
  - CALI：小于 max(5 in, BS−1.5 in) 或 ≥40 点恒值（卡臂）→ 缺失
  - 深度断点（相邻 >0.5 m）切段，所有逐点规则在段内执行，并输出 SEG_ID 供窗口切分
  - RHOB 井眼质量：RHOB_VALID = RHOB 有效且非坏井眼；BS 与 DRHO 都缺时标记 BADHOLE_UNKNOWN
  - 计数表区分“置缺失点数”与“剩余有效点数”

用法: python recon-v2/scripts/clean_force.py
输出:
  data/interim/force2020_clean.parquet
  reports/clean/force2020_step_counts.csv   (step, curve, n_set_nan, n_flagged, n_valid_after)
  reports/clean/force2020_unit_check.csv
  reports/clean/force2020_well_features.csv
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "force2020"
OUT_D = ROOT / "data" / "interim"
OUT_R = ROOT / "reports" / "clean"

INPUTS = ["GR", "NPHI", "CALI", "RDEP", "RMED"]
TARGETS = ["RHOB", "DTC"]
AUX = ["PEF", "BS", "DRHO"]
CURVES = INPUTS + TARGETS + AUX
PHYS = {"GR": (0, 500), "RHOB": (1.0, 3.2), "DTC": (35, 250), "NPHI": (-0.15, 1.0), "PEF": (0, 20),
        "CALI": (3, 40), "BS": (3, 40), "RDEP": (0.01, 1e5), "RMED": (0.01, 1e5), "DRHO": (-1.0, 1.0)}
ZERO_INVALID = ["GR", "RHOB", "DTC", "CALI", "RDEP", "RMED"]
SENTINELS = [-999, -999.25, -999.99, -9999]
FLAT_CURVES = ["GR", "RHOB", "DTC", "NPHI", "RDEP", "RMED", "PEF"]
FLAT_MIN = 20                 # 0.152 m × 20 ≈ 3 m
FLAT_TOL_REL = 1e-3           # 窗口内极差 < 1e-3 × 该曲线全库 IQR 视为死曲线
CALI_FLAT_MIN = 40            # 卡臂：≥40 点（≈6 m）精确恒值
RAIL_HI, RAIL_LO = 1000.0, 0.2  # 电阻率轨顶/轨底
HAMPEL_W, HAMPEL_K, HAMPEL_FLOOR, SPIKE_MAXLEN = 11, 8.0, 0.3, 2
DRHO_MAX, WASHOUT_IN = 0.15, 2.0
SEG_BREAK_M = 0.5


def load() -> pd.DataFrame:
    parts = []
    with zipfile.ZipFile(RAW / "train.zip") as z:
        parts.append(pd.read_csv(z.open("train.csv"), sep=";").assign(SPLIT_FORCE="train"))
    parts.append(pd.read_csv(RAW / "leaderboard_test_features.csv", sep=";").assign(SPLIT_FORCE="leaderboard"))
    parts.append(pd.read_csv(RAW / "hidden_test.csv", sep=";").assign(SPLIT_FORCE="hidden"))
    df = pd.concat(parts, ignore_index=True).rename(columns={"DEPTH_MD": "DEPTH", "X_LOC": "X", "Y_LOC": "Y", "Z_LOC": "Z"})
    keep = ["WELL", "DEPTH", "X", "Y", "Z", "GROUP", "FORMATION", "SPLIT_FORCE", "FORCE_2020_LITHOFACIES_LITHOLOGY"] + CURVES
    return df.loc[:, keep].sort_values(by=["WELL", "DEPTH"]).reset_index(drop=True)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """mask 中连续 True 段的 (start, end_exclusive)。"""
    e = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)))


def flat_mask(x: np.ndarray, tol: float, min_len: int) -> np.ndarray:
    """连续 ≥min_len 点且段内极差 ≤tol 的非缺失段。"""
    out = np.zeros(len(x), bool)
    i, n = 0, len(x)
    while i < n:
        if np.isnan(x[i]):
            i += 1
            continue
        lo = hi = x[i]
        j = i + 1
        while j < n and not np.isnan(x[j]):
            lo2, hi2 = min(lo, x[j]), max(hi, x[j])
            if hi2 - lo2 > tol:
                break
            lo, hi = lo2, hi2
            j += 1
        if j - i >= min_len:
            out[i:j] = True
            i = j
        else:
            i += 1
    return out


def hampel_isolated(x: pd.Series) -> np.ndarray:
    med = x.rolling(HAMPEL_W, center=True, min_periods=5).median()
    mad = (x - med).abs().rolling(HAMPEL_W, center=True, min_periods=5).median() * 1.4826
    v = x.dropna()
    if len(v) < 20:
        return np.zeros(len(x), bool)
    glob = float(np.median(np.abs(v - v.median())) * 1.4826) + 1e-9
    cand = ((x - med).abs() > HAMPEL_K * np.maximum(mad, HAMPEL_FLOOR * glob)).to_numpy()
    out = np.zeros(len(x), bool)
    for a, b in runs(cand):
        if b - a <= SPIKE_MAXLEN:
            out[a:b] = True
    return out


def main() -> None:
    OUT_D.mkdir(parents=True, exist_ok=True)
    OUT_R.mkdir(parents=True, exist_ok=True)
    df = load()
    counts: list[dict] = []

    def rec(step: str, curve: str, n_set_nan: int = 0, n_flagged: int = 0):
        counts.append({"step": step, "curve": curve, "n_set_nan": int(n_set_nan), "n_flagged": int(n_flagged),
                       "n_valid_after": int(df[curve].notna().sum()) if curve in df else -1})

    for c in CURVES:
        rec("0_raw", c)
    # 1 深度去重
    dup = df.duplicated(["WELL", "DEPTH"]).to_numpy()
    df = df.loc[~dup].reset_index(drop=True)
    counts.append({"step": "1_dup_depth_rows_dropped", "curve": "ALL", "n_set_nan": int(dup.sum()), "n_flagged": 0, "n_valid_after": len(df)})
    # 1b 深度断点切段
    brk = (df.groupby("WELL")["DEPTH"].diff().fillna(0) > SEG_BREAK_M).astype(int)
    df["SEG_ID"] = df["WELL"].astype(str) + "#" + brk.groupby(df["WELL"]).cumsum().astype(str)
    counts.append({"step": "1b_depth_breaks>0.5m", "curve": "ALL", "n_set_nan": 0, "n_flagged": int(brk.sum()), "n_valid_after": df.SEG_ID.nunique()})
    # 2 占位符/零/非有限
    for c in CURVES:
        v = pd.to_numeric(df[c], errors="coerce")
        m = ~np.isfinite(v.fillna(0).to_numpy()) | v.isin(SENTINELS).to_numpy()
        if c in ZERO_INVALID:
            m |= (v == 0).to_numpy()
        df.loc[m, c] = np.nan
        rec("2_sentinel_zero_inf", c, m.sum())
    # 3 物理范围
    for c in CURVES:
        lo, hi = PHYS[c]
        v = df[c]
        m = (v.notna() & ~v.between(lo, hi)).to_numpy()
        df.loc[m, c] = np.nan
        rec("3_out_of_phys", c, m.sum())
    # 3b CALI 不可能小值（相对钻头尺寸）
    cal_min = np.maximum(5.0, df.BS.fillna(0).to_numpy() - 1.5)
    m = (df.CALI < cal_min).to_numpy()
    df.loc[m, "CALI"] = np.nan
    rec("3b_cali_below_max(5,BS-1.5)", "CALI", m.sum())

    # 电阻率轨值标记（保留数值）
    for c in ("RDEP", "RMED"):
        df[c + "_RAIL"] = (df[c] >= RAIL_HI) | (df[c] <= RAIL_LO)
        rec("3c_rail_flag_kept", c, 0, df[c + "_RAIL"].sum())

    iqr = {c: float(df[c].quantile(.75) - df[c].quantile(.25)) for c in FLAT_CURVES}
    n_flat = {c: 0 for c in FLAT_CURVES}
    n_calflat = 0
    n_spk = {c: 0 for c in INPUTS + TARGETS}
    for _, idx in df.groupby("SEG_ID").groups.items():
        idx = np.asarray(idx)
        # 4 死曲线（容差平直段）；电阻率轨值段不删
        for c in FLAT_CURVES:
            x = df.loc[idx, c].to_numpy(float)
            xs = np.log10(x) if c in ("RDEP", "RMED") else x
            tol = FLAT_TOL_REL * (iqr[c] if c not in ("RDEP", "RMED") else 1.0)
            m = flat_mask(xs, tol, FLAT_MIN)
            if c in ("RDEP", "RMED"):
                m &= ~df.loc[idx, c + "_RAIL"].to_numpy()
            n_flat[c] += m.sum()
            df.loc[idx[m], c] = np.nan
        # 4b CALI 卡臂
        x = df.loc[idx, "CALI"].to_numpy(float)
        m = flat_mask(x, 0.0, CALI_FLAT_MIN)
        n_calflat += m.sum()
        df.loc[idx[m], "CALI"] = np.nan
        # 5 孤立尖峰
        for c in INPUTS + TARGETS:
            s = df.loc[idx, c]
            s = np.log10(s) if c in ("RDEP", "RMED") else s
            m = hampel_isolated(s.reset_index(drop=True))
            n_spk[c] += m.sum()
            df.loc[idx[m], c] = np.nan
    for c in FLAT_CURVES:
        rec("4_dead_curve_flat>=3m", c, n_flat[c])
    rec("4b_cali_stuck>=6m", "CALI", n_calflat)
    for c in INPUTS + TARGETS:
        rec("5_isolated_spike<=2pts", c, n_spk[c])

    # 6 密度井眼质量
    unknown = df.DRHO.isna() & df.BS.isna()
    bad = (df.DRHO.abs() > DRHO_MAX) | ((df.CALI - df.BS) > WASHOUT_IN)
    df["BADHOLE_UNKNOWN"] = unknown
    df["RHOB_BADHOLE"] = bad & df.RHOB.notna()
    df["RHOB_VALID"] = df.RHOB.notna() & ~df.RHOB_BADHOLE
    rec("6_rhob_badhole_flag", "RHOB", 0, df.RHOB_BADHOLE.sum())
    counts.append({"step": "6b_badhole_unknown(BS&DRHO missing)", "curve": "RHOB", "n_set_nan": 0,
                   "n_flagged": int((unknown & df.RHOB.notna()).sum()), "n_valid_after": -1})
    # 7 NPHI–RHOB 一致性（只标记）
    df["NPHI_RHOB_INCONSISTENT"] = (df.NPHI > 0.6) & (df.RHOB > 2.2)
    rec("7_nphi_rhob_inconsistent_flag", "NPHI", 0, df.NPHI_RHOB_INCONSISTENT.sum())

    for c in ("RDEP", "RMED"):
        df["LOG_" + c] = np.log10(df[c])
    df["INPUT_VALID"] = df[INPUTS].notna().all(axis=1)
    df["CORE_VALID"] = df.INPUT_VALID & df.RHOB.notna() & df.DTC.notna()
    df["EVAL_RHOB"] = df.INPUT_VALID & df.RHOB_VALID          # RHOB 训练/评估掩码
    df["EVAL_DTC"] = df.INPUT_VALID & df.DTC.notna()          # DTC 训练/评估掩码
    for c in CURVES:
        rec("9_final", c)
    for c in ("INPUT_VALID", "CORE_VALID", "EVAL_RHOB", "EVAL_DTC"):
        counts.append({"step": "9_final_mask", "curve": c, "n_set_nan": 0, "n_flagged": 0, "n_valid_after": int(df[c].sum())})
    pd.DataFrame(counts).to_csv(OUT_R / "force2020_step_counts.csv", index=False)

    # 单位一致性：逐井分位数
    rows = []
    for w, g in df.groupby("WELL"):
        for c in CURVES:
            v = g[c].dropna()
            if len(v) < 50:
                continue
            q = np.percentile(v, [1, 25, 50, 75, 99])
            rows.append({"well": w, "curve": c, "n": len(v), "p01": q[0], "p25": q[1], "p50": q[2], "p75": q[3], "p99": q[4]})
    uc = pd.DataFrame(rows)
    med = uc.groupby("curve").p50.transform("median")
    spread = uc.groupby("curve").p50.transform(lambda s: s.quantile(.75) - s.quantile(.25))
    uc["robust_z_of_median"] = (uc.p50 - med) / (spread + 1e-9)
    uc.to_csv(OUT_R / "force2020_unit_check.csv", index=False)

    # 逐井特征（用于划分；只含先验信息与曲线分位数）
    feats = []
    groups = sorted(str(g).strip() for g in df.GROUP.dropna().unique())
    for w, g in df.groupby("WELL"):
        v = g[g.CORE_VALID]
        seg_len = v.groupby("SEG_ID").size()
        f = {"well": w, "base_well": base_name(w), "block": w.split("-")[0], "split_force": g.SPLIT_FORCE.iloc[0],
             "x": g.X.median(), "y": g.Y.median(), "n_core": len(v), "n_eval_rhob": int(g.EVAL_RHOB.sum()),
             "n_eval_dtc": int(g.EVAL_DTC.sum()), "longest_core_seg": int(longest_run(g.CORE_VALID.to_numpy())),
             "depth_top": v.DEPTH.min() if len(v) else np.nan, "depth_base": v.DEPTH.max() if len(v) else np.nan,
             "z_med": v.Z.median() if len(v) else np.nan,
             "badhole_share": float(v.RHOB_BADHOLE.mean()) if len(v) else np.nan,
             "badhole_unknown_share": float(v.BADHOLE_UNKNOWN.mean()) if len(v) else np.nan}
        for c in ["GR", "NPHI", "CALI", "LOG_RDEP", "LOG_RMED", "RHOB", "DTC"]:
            if len(v):
                f[c + "_p10"], f[c + "_p50"], f[c + "_p90"] = np.percentile(v[c], [10, 50, 90])
        share = v.GROUP.astype(str).str.strip().value_counts(normalize=True) if len(v) else pd.Series(dtype=float)
        for gname in groups:
            f["grp_" + gname.replace(" ", "_")] = float(share.get(gname, 0.0))
        f["dominant_group"] = share.index[0] if len(share) else ""
        feats.append(f)
    pd.DataFrame(feats).to_csv(OUT_R / "force2020_well_features.csv", index=False)
    df.to_parquet(OUT_D / "force2020_clean.parquet", index=False)

    ct = pd.DataFrame(counts)
    print(ct.to_string(index=False))
    fe = pd.DataFrame(feats)
    print("wells:", len(fe), " n_core>=1000:", int((fe.n_core >= 1000).sum()),
          " core rows:", int(df.CORE_VALID.sum()), " EVAL_RHOB:", int(df.EVAL_RHOB.sum()), " EVAL_DTC:", int(df.EVAL_DTC.sum()))


def base_name(w: str) -> str:
    import re
    w = re.sub(r"\s+(ST\d*|T\d+)$", "", w.strip())
    return re.sub(r"\s+[A-Z]$", "", w)


def longest_run(m: np.ndarray) -> int:
    r = runs(m)
    return max((b - a for a, b in r), default=0)


if __name__ == "__main__":
    main()
