"""原始开源测井数据的统计审计（只读原始文件，不做任何修改）。

用法:
    python recon-v2/scripts/audit_raw.py --dataset force2020
    python recon-v2/scripts/audit_raw.py --dataset taranaki

输出到 recon-v2/reports/audit/<dataset>/:
    curve_summary.csv      每条曲线全局统计（缺失率、±inf、超物理范围比例、疑似单位异常井数）
    top_values.csv         每条曲线出现次数最多的前 100 个数值（找占位符）
    well_curve_stats.csv   每口井×每条曲线：覆盖率、分位数、众数占比、平直段、尖峰、超范围
    depth_checks.csv       每口井深度：单调性、重复、步长
    flags.csv              全部异常标记（井、曲线、类型、数量、示例行号）
    samples.txt            对每类异常抽样打印原始行
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# 统一曲线名：DEN→RHOB，AC→DTC
CANON = ["GR", "RHOB", "DTC", "NPHI", "PEF", "CALI", "RDEP", "RMED", "RSHA", "SP", "BS", "DRHO"]
# 宽松物理范围（单位：GR API, RHOB g/cc, DTC us/ft, NPHI v/v, PEF b/e, CALI/BS in, R ohm.m, DRHO g/cc）
PHYS = {
    "GR": (0, 500), "RHOB": (1.0, 3.2), "DTC": (35, 250), "NPHI": (-0.15, 1.0), "PEF": (0, 20),
    "CALI": (3, 40), "BS": (3, 40), "RDEP": (0.01, 1e5), "RMED": (0.01, 1e5), "RSHA": (0.01, 1e5),
    "SP": (-1000, 1000), "DRHO": (-1.0, 1.0),
}
# 单井中位数落在这些区间，提示该井单位与其他井不同
UNIT_HINT = {
    "RHOB": [((1000, 3500), "kg/m3")],
    "DTC": [((250, 900), "us/m")],
    "NPHI": [((1.5, 100), "percent")],
    "CALI": [((80, 800), "mm")],
}
SENTINELS = [-999.25, -999.0, -9999.0, -99999.0, -1.0, 0.0, 9999.0, 99999.0, -9.99e2]
FLAT_MIN = 20     # 连续相同值的最短长度（点）
SPIKE_K = 8.0     # 尖峰：|x-滚动中位数| > K*全井 MAD 尺度


def load_force() -> tuple[pd.DataFrame, str]:
    d = RAW / "force2020"
    parts = []
    with zipfile.ZipFile(d / "train.zip") as z:
        parts.append(pd.read_csv(z.open("train.csv"), sep=";").assign(SPLIT="train"))
    parts.append(pd.read_csv(d / "leaderboard_test_features.csv", sep=";").assign(SPLIT="leaderboard"))
    parts.append(pd.read_csv(d / "hidden_test.csv", sep=";").assign(SPLIT="hidden"))
    df = pd.concat(parts, ignore_index=True)
    df = df.rename(columns={"DEPTH_MD": "DEPTH"})
    return df, "DEPTH"


def load_taranaki() -> tuple[pd.DataFrame, str]:
    f = RAW / "taranaki" / "taranaki-basin-curated-well-logs" / "logs.csv"
    df = pd.read_csv(f, low_memory=False)
    df = df.rename(columns={"WELLNAME": "WELL", "DENS": "RHOB", "NEUT": "NPHI", "RESD": "RDEP",
                            "RESM": "RMED", "RESS": "RSHA", "DEPT": "DEPTH"})
    return df, "DEPTH"


def runs_of_equal(x: np.ndarray) -> list[tuple[int, int, float]]:
    """返回 (起点, 长度, 值)，只统计非 NaN 的连续相同值段。"""
    out = []
    n = len(x)
    i = 0
    while i < n:
        if np.isnan(x[i]):
            i += 1
            continue
        j = i + 1
        while j < n and x[j] == x[i]:
            j += 1
        if j - i >= FLAT_MIN:
            out.append((i, j - i, float(x[i])))
        i = j
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["force2020", "taranaki"], required=True)
    args = ap.parse_args()
    df, dcol = {"force2020": load_force, "taranaki": load_taranaki}[args.dataset]()
    out = ROOT / "reports" / "audit" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    curves = [c for c in CANON if c in df.columns]
    print(f"[{args.dataset}] rows={len(df)} wells={df.WELL.nunique()} curves={curves}")
    print("全部列:", list(df.columns))

    # 非数值内容检查（字符串混入数值列）
    for c in curves + [dcol]:
        if df[c].dtype == object:
            bad = pd.to_numeric(df[c], errors="coerce").isna() & df[c].notna()
            print(f"  !! {c} 含非数值字符串 {bad.sum()} 个，示例 {df.loc[bad, c].unique()[:5]}")
            df[c] = pd.to_numeric(df[c], errors="coerce")

    flags: list[dict] = []

    def flag(well, curve, kind, n, rows, note=""):
        flags.append({"well": well, "curve": curve, "kind": kind, "n": int(n),
                      "example_rows": ";".join(map(str, list(rows)[:5])), "note": note})

    # 1) 全局：±inf、前 100 高频值、超范围
    top_rows, summ = [], []
    for c in curves:
        v = df[c].to_numpy(dtype=float)
        ninf = np.isinf(v).sum()
        fin = v[np.isfinite(v)]
        vc = pd.Series(fin).round(6).value_counts()
        for rank, (val, cnt) in enumerate(vc.head(100).items(), 1):
            top_rows.append({"curve": c, "rank": rank, "value": val, "count": cnt,
                             "share_of_valid": cnt / max(len(fin), 1)})
        lo, hi = PHYS[c]
        summ.append({"curve": c, "n_rows": len(v), "nan_pct": np.isnan(v).mean() * 100, "inf": int(ninf),
                     "min": np.nanmin(fin) if len(fin) else np.nan, "p01": np.percentile(fin, 1) if len(fin) else np.nan,
                     "median": np.median(fin) if len(fin) else np.nan,
                     "p99": np.percentile(fin, 99) if len(fin) else np.nan, "max": fin.max() if len(fin) else np.nan,
                     "out_of_phys_pct": ((fin < lo) | (fin > hi)).mean() * 100 if len(fin) else np.nan,
                     "sentinel_hits": {s: int((fin == s).sum()) for s in SENTINELS if (fin == s).sum() > 0},
                     "top1_value": vc.index[0] if len(vc) else np.nan, "top1_share": vc.iloc[0] / len(fin) if len(vc) else np.nan})
        if ninf:
            flag("*", c, "inf", ninf, np.flatnonzero(np.isinf(v)))
    pd.DataFrame(top_rows).to_csv(out / "top_values.csv", index=False)

    # 2) 每井检查
    wstats, dchecks = [], []
    for w, g in df.groupby("WELL", sort=True):
        dep = g[dcol].to_numpy(dtype=float)
        dd = np.diff(dep)
        dchecks.append({"well": w, "n": len(g), "depth_min": np.nanmin(dep), "depth_max": np.nanmax(dep),
                        "step_median": np.nanmedian(dd) if len(dd) else np.nan,
                        "n_nonincreasing": int((dd <= 0).sum()), "n_dup_depth": int(pd.Series(dep).duplicated().sum()),
                        "n_step_jump": int((np.abs(dd - np.nanmedian(dd)) > 0.5 * abs(np.nanmedian(dd))).sum()) if len(dd) else 0,
                        "depth_nan": int(np.isnan(dep).sum())})
        if (dd <= 0).any():
            flag(w, dcol, "depth_nonincreasing", (dd <= 0).sum(), g.index[1:][dd <= 0])
        for c in curves:
            x = g[c].to_numpy(dtype=float)
            ok = np.isfinite(x)
            cov = ok.mean()
            row = {"well": w, "curve": c, "coverage": cov}
            if ok.sum() < 10:
                wstats.append(row)
                continue
            xv = x[ok]
            lo, hi = PHYS[c]
            q = np.percentile(xv, [1, 50, 99])
            vc = pd.Series(xv).round(6).value_counts()
            mode_val, mode_share = vc.index[0], vc.iloc[0] / len(xv)
            oor = (xv < lo) | (xv > hi)
            # 平直段
            flats = runs_of_equal(np.where(ok, x, np.nan))
            flat_pts = sum(L for _, L, _ in flats)
            # 尖峰
            s = pd.Series(np.where(ok, x, np.nan))
            med = s.rolling(11, center=True, min_periods=5).median()
            mad = np.nanmedian(np.abs(xv - np.median(xv))) * 1.4826 + 1e-12
            spike = (np.abs(s - med) > SPIKE_K * mad).to_numpy()
            # 内部缺失段（首末有效点之间）
            idx = np.flatnonzero(ok)
            inner = ~ok[idx[0]: idx[-1] + 1]
            edges = np.diff(np.r_[0, inner.astype(int), 0])
            gap_lens = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
            row.update({"p01": q[0], "median": q[1], "p99": q[2], "mode": mode_val, "mode_share": mode_share,
                        "out_of_phys": int(oor.sum()), "flat_runs": len(flats), "flat_pts": flat_pts,
                        "flat_values": ";".join(f"{v:g}x{L}" for _, L, v in flats[:5]),
                        "spikes": int(spike.sum()), "inner_gaps": len(gap_lens),
                        "inner_gap_pts": int(gap_lens.sum()), "max_inner_gap": int(gap_lens.max()) if len(gap_lens) else 0})
            wstats.append(row)
            gi = g.index.to_numpy()
            if oor.any():
                flag(w, c, "out_of_phys_range", oor.sum(), gi[ok][oor], f"range {lo}-{hi}")
            if mode_share > 0.05 and len(xv) > 200:
                flag(w, c, "dominant_value", round(mode_share * len(xv)),
                     gi[np.flatnonzero(np.isclose(x, mode_val))], f"value={mode_val:g} share={mode_share:.1%}")
            if flat_pts:
                flag(w, c, "flat_run", flat_pts, [gi[st] for st, _, _ in flats], f"values {row['flat_values']}")
            if spike.sum():
                flag(w, c, "spike", spike.sum(), gi[spike])
            for (a, b), unit in UNIT_HINT.get(c, []):
                if a <= q[1] <= b:
                    flag(w, c, "unit_suspect", ok.sum(), gi[ok][:3], f"median={q[1]:g} 疑似 {unit}")
    ws = pd.DataFrame(wstats)
    ws.to_csv(out / "well_curve_stats.csv", index=False)
    pd.DataFrame(dchecks).to_csv(out / "depth_checks.csv", index=False)
    fl = pd.DataFrame(flags)
    fl.to_csv(out / "flags.csv", index=False)
    sm = pd.DataFrame(summ)
    unit_wells = fl[fl.kind == "unit_suspect"].groupby("curve").well.nunique() if len(fl) else pd.Series(dtype=int)
    sm["unit_suspect_wells"] = sm.curve.map(unit_wells).fillna(0).astype(int)
    sm.to_csv(out / "curve_summary.csv", index=False)

    # 3) 抽样打印：每类异常取至多 3 个井，打印示例行附近原始数据
    with open(out / "samples.txt", "w") as fh:
        show = ["WELL", dcol] + curves
        for kind, sub in fl.groupby("kind"):
            fh.write(f"\n===== {kind}: {len(sub)} 条标记，涉及 {sub.well.nunique()} 口井 =====\n")
            for _, r in sub.sort_values("n", ascending=False).head(3).iterrows():
                fh.write(f"\n-- 井 {r.well} 曲线 {r.curve} n={r.n} {r.note}\n")
                rows = [int(i) for i in str(r.example_rows).split(";") if i not in ("", "nan")][:2]
                for i in rows:
                    lo_i = max(i - 3, 0)
                    fh.write(df.loc[lo_i: i + 3, show].to_string() + "\n")
    print(sm.to_string())
    print("\n标记汇总:\n", fl.groupby(["kind", "curve"]).agg(wells=("well", "nunique"), pts=("n", "sum")).to_string() if len(fl) else "无")
    print("\n深度检查: 非递增井数", int((pd.DataFrame(dchecks).n_nonincreasing > 0).sum()),
          " 步长分布", pd.DataFrame(dchecks).step_median.round(4).value_counts().head(5).to_dict())


if __name__ == "__main__":
    main()
