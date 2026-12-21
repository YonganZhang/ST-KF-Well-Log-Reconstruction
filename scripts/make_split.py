"""FORCE 2020 井划分（只用先验信息，训练前一次生成并冻结）。

规则见 docs/experiment-design.md 第 3 节：
  - 防泄漏：井名主干相同或井位 <3 km 的井并为井簇，同簇同集合
  - Official-Hidden：FORCE 官方 10 口隐藏井原样采用；其井簇内的其他井不进 Train
  - Spatial-Blind：机械规则选 10 口（离所有非盲井 8–35 km、n_core≥3500、≥2 个地层组、蒸发岩<5%、输入 RMS-Z≤1、区块互不相同）
  - Train/Val/ID-Test：剩余井按先验特征 KMeans 分层；在 N_TRIALS 个种子中选先验特征（输入分位数+主要地层组+垂深）
    max|SMD|（Train vs ID-Test 与 Train vs Val 取大）最小者
  - 选井全程不使用 RHOB/DTC 和任何模型结果；目标统计只在报告里展示
用法: python recon-v2/scripts/make_split.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "reports" / "clean" / "force2020_well_features.csv"
PARQ = ROOT / "data" / "interim" / "force2020_clean.parquet"
OUT = ROOT / "splits"
SEED = 20261105
N_TRIALS = 2000
N_VAL, N_TEST, N_BLIND = 10, 18, 10
CLUSTER_KM = 3.0
BLIND_MIN_KM, BLIND_MAX_KM = 8.0, 35.0

IN_FEATS = [f"{c}_{q}" for c in ["GR", "NPHI", "CALI", "LOG_RDEP", "LOG_RMED"] for q in ("p10", "p50", "p90")]
MAIN_GROUPS = ["grp_VIKING_GP.", "grp_DUNLIN_GP.", "grp_SHETLAND_GP.", "grp_HORDALAND_GP.", "grp_ROGALAND_GP.",
               "grp_CROMER_KNOLL_GP.", "grp_BAAT_GP.", "grp_VESTLAND_GP."]
EVAP = ["grp_ZECHSTEIN_GP.", "grp_ROTLIEGENDES_GP."]
TARGET_FEATS = [f"{c}_{q}" for c in ["RHOB", "DTC"] for q in ("p10", "p50", "p90")]


def robust_z(df: pd.DataFrame, cols: list[str], ref: pd.DataFrame) -> pd.DataFrame:
    med = ref[cols].median()
    iqr = (ref[cols].quantile(.75) - ref[cols].quantile(.25)).replace(0, 1.0)
    return (df[cols] - med) / iqr


def smd(a: pd.DataFrame, b: pd.DataFrame, cols: list[str]) -> pd.Series:
    s = np.sqrt((a[cols].var() + b[cols].var()) / 2).replace(0, np.nan)
    return ((a[cols].mean() - b[cols].mean()) / s).fillna(0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(FEAT)
    f = f[f.n_core >= 1000].reset_index(drop=True)
    xy = f[["x", "y"]].to_numpy() / 1000.0
    D = cdist(xy, xy)

    # 1 井簇
    adj = (D < CLUSTER_KM) | (f.base_well.to_numpy()[:, None] == f.base_well.to_numpy()[None, :])
    _, lab = connected_components(adj, directed=False)
    f["cluster"] = lab

    role = pd.Series("", index=f.index)
    role[f.split_force == "hidden"] = "official_hidden"
    hidden_clusters = set(f.loc[role == "official_hidden", "cluster"])
    forced_nontrain = f.index[f.cluster.isin(hidden_clusters) & (role == "")]

    # 2 盲井
    zin = robust_z(f, IN_FEATS, f[role == ""])
    f["rmsz_in"] = np.sqrt((zin ** 2).mean(axis=1))
    f["n_groups5"] = (f[[c for c in f.columns if c.startswith("grp_")]] >= 0.05).sum(axis=1)
    f["evap"] = f[EVAP].sum(axis=1)
    cand = f[(role == "") & (f.n_core >= 3500) & (f.n_groups5 >= 2) & (f.evap < 0.05) & (f.rmsz_in <= 1.0)
             & ~f.index.isin(forced_nontrain)].copy()
    # 单井簇才可作盲井（簇内有其他井则必然 <3 km）
    csize = f.cluster.value_counts()
    cand = cand[cand.cluster.map(csize) == 1]
    blind: list[int] = []
    pool_nonhidden = f.index[role != "official_hidden"]
    while len(blind) < N_BLIND:
        others = [i for i in pool_nonhidden if i not in blind]
        best, best_d = None, -1.0
        for i in cand.index:
            if i in blind or f.block[i] in {f.block[j] for j in blind}:
                continue
            dmin = D[i, [j for j in others if j != i]].min()
            # 已选盲井不能因新盲井而变近（盲井互相不算训练井，无影响），只看与非盲井距离
            if BLIND_MIN_KM <= dmin <= BLIND_MAX_KM and dmin > best_d:
                best, best_d = i, dmin
        if best is None:
            break
        blind.append(best)
    role[blind] = "spatial_blind"

    # 3 Train/Val/ID-Test 分层
    rest = f.index[role == ""]
    Z = pd.concat([robust_z(f.loc[rest], IN_FEATS, f.loc[rest]), f.loc[rest, MAIN_GROUPS] * 2,
                   robust_z(f.loc[rest], ["z_med"], f.loc[rest]), np.log10(f.loc[rest, ["n_core"]])], axis=1).fillna(0)
    strata = KMeans(n_clusters=6, n_init=20, random_state=0).fit_predict(Z.to_numpy())
    st = pd.Series(strata, index=rest)
    # 以井簇为单位抽样；簇的层 = 簇内第一口井的层
    clus = f.loc[rest].groupby("cluster").apply(lambda g: list(g.index), include_groups=False)
    clus_stratum = {c: st[idx[0]] for c, idx in clus.items()}
    eligible = {c for c, idx in clus.items() if all(f.n_core[i] >= 3000 for i in idx)}
    forced = {f.cluster[i] for i in forced_nontrain}
    rng = np.random.default_rng(SEED)
    best = None
    for trial in range(N_TRIALS):
        order = list(clus.index)
        rng.shuffle(order)
        test, val = [], []
        # 先放强制非训练簇（官方隐藏井的邻井），按层交替进 test/val
        for c in order:
            if c in forced:
                (test if len(test) <= len(val) * 2 else val).extend(clus[c])
        quota_t = {s: round(N_TEST * (st == s).mean()) for s in range(6)}
        quota_v = {s: round(N_VAL * (st == s).mean()) for s in range(6)}
        for c in order:
            if c in forced or c not in eligible:
                continue
            s = clus_stratum[c]
            nt = sum(st[i] == s for i in test)
            nv = sum(st[i] == s for i in val)
            if nt < quota_t[s] and len(test) + len(clus[c]) <= N_TEST:
                test.extend(clus[c])
            elif nv < quota_v[s] and len(val) + len(clus[c]) <= N_VAL:
                val.extend(clus[c])
        train = [i for i in rest if i not in test and i not in val]
        bal_cols = IN_FEATS + MAIN_GROUPS + ["z_med"]
        score = max(smd(f.loc[train], f.loc[test], bal_cols).abs().max(),
                    smd(f.loc[train], f.loc[val], bal_cols).abs().max())
        if best is None or score < best[0]:
            best = (score, trial, train, val, test)
    score, trial, train, val, test = best
    role[train], role[val], role[test] = "train", "val", "id_test"
    f["role"] = role

    # 4 冻结文件
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        commit = "unknown"
    meta = {
        "created": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "code_commit_before_split": commit, "seed": SEED, "n_trials": N_TRIALS, "chosen_trial": int(trial),
        "selection_score_max_abs_smd_prior_train_vs_idtest_val": float(score),
        "input_sha256": {"well_features": sha(FEAT), "clean_parquet": sha(PARQ)},
        "rules": {"cluster_km": CLUSTER_KM, "blind_km": [BLIND_MIN_KM, BLIND_MAX_KM], "blind_n_core_min": 3500,
                  "blind_groups_min": 2, "blind_evap_max": 0.05, "blind_rmsz_in_max": 1.0, "testval_n_core_min": 3000},
        "note": "Generated before any model training; selection used only coordinates, group composition, input-log quantiles, depth and interval length. No target statistics or model outputs were consulted.",
        "excluded_wells_n_core_lt_1000": sorted(set(pd.read_csv(FEAT).well) - set(f.well)),
        "roles": dict(zip(f.well, f.role)),
    }
    (OUT / "force2020_split_v1.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))

    # 5 报告
    others_xy = {r: xy[f.role.isin(["train"]).to_numpy()] for r in ["train"]}
    trxy = xy[(f.role == "train").to_numpy()]
    f["dist_nearest_train_km"] = cdist(xy, trxy).min(axis=1)
    f.loc[f.role == "train", "dist_nearest_train_km"] = np.nan
    lines = [f"# FORCE 2020 井划分报告 v1\n", f"生成时间 {meta['created']}，seed {SEED}，第 {trial} 次尝试（{N_TRIALS} 次中先验特征 max|SMD| 最小）。\n",
             "选井只用先验信息；目标曲线统计仅在下表展示，未参与选择。\n", "## 各集合井数\n",
             f.role.value_counts().to_frame("井数").to_markdown(), "\n## 平衡表（相对 Train 的标准化均值差 SMD）\n"]
    tr = f[f.role == "train"]
    rows = {}
    for r in ["val", "id_test", "spatial_blind", "official_hidden"]:
        rows[r] = smd(f[f.role == r], tr, IN_FEATS + ["z_med"] + MAIN_GROUPS + TARGET_FEATS)
    bal = pd.DataFrame(rows).round(3)
    lines += [bal.to_markdown(), "\n\n各集合 max|SMD|（仅输入特征 / 仅目标特征，目标未参与选择）：\n"]
    for r in rows:
        lines.append(f"- {r}: 输入 {rows[r][IN_FEATS].abs().max():.3f}，目标 {rows[r][TARGET_FEATS].abs().max():.3f}\n")
    lines += ["\n## 逐井清单\n", f.sort_values(["role", "well"])[["well", "role", "block", "cluster", "split_force", "n_core",
              "dominant_group", "dist_nearest_train_km", "rmsz_in", "badhole_share"]].round(2).to_markdown(index=False)]
    (OUT / "force2020_split_v1_report.md").write_text("\n".join(lines))
    f.to_csv(OUT / "force2020_split_v1_wells.csv", index=False)
    plot(f)
    print(f.role.value_counts().to_string())
    print("score", round(score, 3), "trial", trial)
    print(bal.abs().max().round(3).to_string())
    print("blind:", f.loc[f.role == "spatial_blind", ["well", "dist_nearest_train_km", "rmsz_in"]].round(2).to_string(index=False))


def plot(f: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    colors = {"train": "#9e9e9e", "val": "#1f77b4", "id_test": "#2ca02c", "spatial_blind": "#d62728", "official_hidden": "#9467bd"}
    marks = {"train": "o", "val": "s", "id_test": "^", "spatial_blind": "*", "official_hidden": "D"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    Z = robust_z(f, IN_FEATS, f[f.role == "train"]).fillna(0)
    pc = PCA(2, random_state=0).fit(Z[f.role == "train"]).transform(Z)
    for r in colors:
        m = (f.role == r).to_numpy()
        ax[0].scatter(f.x[m] / 1000, f.y[m] / 1000, c=colors[r], marker=marks[r], s=60 if r != "train" else 25, label=r, edgecolors="k", linewidths=.3)
        ax[1].scatter(pc[m, 0], pc[m, 1], c=colors[r], marker=marks[r], s=60 if r != "train" else 25, label=r, edgecolors="k", linewidths=.3)
    for i in f.index[f.role == "spatial_blind"]:
        ax[0].add_patch(plt.Circle((f.x[i] / 1000, f.y[i] / 1000), 8, fill=False, ls="--", color=colors["spatial_blind"], lw=.8))
    ax[0].set(xlabel="UTM X (km)", ylabel="UTM Y (km)", title="Well locations (dashed: 8 km)")
    ax[0].set_aspect("equal")
    ax[1].set(xlabel="PC1 (input-log quantiles)", ylabel="PC2", title="Prior feature space (PCA fit on train)")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "force2020_split_v1_map_pca.png", dpi=150)


if __name__ == "__main__":
    main()
