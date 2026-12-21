"""数据：读清洗后 parquet 与冻结划分，按井组织为连续深度段数组；标准化只在 Train 井上拟合。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PARQ = ROOT / "data" / "interim" / "force2020_clean.parquet"
SPLIT = ROOT / "splits" / "force2020_split_v1.json"
import os

# 目标/输入配置开关：环境变量 RV2_TARGETS。缺省 "paper" = 论文 RHOB/DTC 原行为（逐位不变）。
# "nphi_pef" = 泛化实验：目标 NPHI/PEF，DTC 占 NPHI 的输入槽位（通道 2=CALI、3/4=电阻率 的下标约定不变），
#   RHOB 不作输入（与 PEF 同一贴井壁极板）。可评估点（只在内存中派生，不写回 parquet）：
#   EVAL_NPHI = 新 5 输入全有效 & NPHI 实测且在物理范围 [-0.15, 1.0]（清洗时已置缺失越界值）
#   EVAL_PEF  = 新 5 输入全有效 & PEF 实测且 0 < PEF <= 20 & 非坏井眼
#               坏井眼沿用 RHOB 规则：|DRHO| > 0.15 或 CALI − BS > 2 in（DRHO 与 BS 都缺时不判坏，同 RHOB）
TARGET_SET = os.environ.get("RV2_TARGETS", "paper")
if TARGET_SET == "paper":
    INPUTS = ["GR", "NPHI", "CALI", "LOG_RDEP", "LOG_RMED"]
    TARGETS = ["RHOB", "DTC"]
elif TARGET_SET == "nphi_pef":
    INPUTS = ["GR", "DTC", "CALI", "LOG_RDEP", "LOG_RMED"]
    TARGETS = ["NPHI", "PEF"]
else:
    raise ValueError(f"未知 RV2_TARGETS={TARGET_SET!r}（可选 paper / nphi_pef）")
DRHO_MAX, WASHOUT_IN = 0.15, 2.0   # 与 scripts/clean_force.py 相同
STEP_M = 0.1524
MIN_SEG = 128  # 短于 ~20 m 的深度段不用


@dataclass
class Segment:
    well: str
    seg_id: str
    depth: np.ndarray          # (n,)
    x: np.ndarray              # (n, 5) 标准化输入，缺失为 0
    x_valid: np.ndarray        # (n,) 5 条输入全有效
    y: np.ndarray              # (n, 2) 标准化目标，缺失为 0
    y_eval: np.ndarray         # (n, 2) bool，可作为监督/评估的点（RHOB 已排除坏井眼）
    group: np.ndarray          # (n,) 地层组名
    litho: np.ndarray          # (n,) 岩性代码
    badhole: np.ndarray        # (n,) RHOB 坏井眼


@dataclass
class Norm:
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray

    def y_inv(self, y: np.ndarray) -> np.ndarray:
        return y * self.y_std + self.y_mean


@dataclass
class Dataset:
    roles: dict[str, str]
    norm: Norm
    segments: dict[str, list[Segment]] = field(default_factory=dict)  # well -> segments

    def wells(self, role: str) -> list[str]:
        return sorted(w for w, r in self.roles.items() if r == role and w in self.segments)


def _derive_nphi_pef(df: pd.DataFrame) -> pd.DataFrame:
    """nphi_pef 配置的派生标志（内存副本）；INPUT_VALID 按新 5 输入重算。"""
    df = df.copy()
    bad = (df.DRHO.abs() > DRHO_MAX) | ((df.CALI - df.BS) > WASHOUT_IN)
    df["INPUT_VALID"] = df[INPUTS].notna().all(axis=1)
    df["PEF_BADHOLE"] = bad & df.PEF.notna()
    df["EVAL_NPHI"] = df.INPUT_VALID & df.NPHI.between(-0.15, 1.0)
    df["EVAL_PEF"] = df.INPUT_VALID & (df.PEF > 0) & (df.PEF <= 20) & ~df.PEF_BADHOLE
    return df


def load(min_seg: int = MIN_SEG) -> Dataset:
    split = json.loads(SPLIT.read_text())
    roles: dict[str, str] = split["roles"]
    df = pd.read_parquet(PARQ)
    df = df[df.WELL.isin(roles)]
    if TARGET_SET == "paper":
        ev = ["EVAL_RHOB", "EVAL_DTC"]
        bh = "RHOB_BADHOLE"
    else:
        df = _derive_nphi_pef(df)
        ev = ["EVAL_NPHI", "EVAL_PEF"]
        bh = "PEF_BADHOLE"
    tr = df[df.WELL.map(roles) == "train"]
    xm = np.array([tr.loc[tr.INPUT_VALID, c].mean() for c in INPUTS])
    xs = np.array([tr.loc[tr.INPUT_VALID, c].std() for c in INPUTS])
    ym = np.array([tr.loc[tr[e], t].mean() for e, t in zip(ev, TARGETS)])
    ys = np.array([tr.loc[tr[e], t].std() for e, t in zip(ev, TARGETS)])
    norm = Norm(xm, xs, ym, ys)
    ds = Dataset(roles=roles, norm=norm)
    for (w, sid), g in df.groupby(["WELL", "SEG_ID"], sort=True):
        if len(g) < min_seg:
            continue
        xr = g[INPUTS].to_numpy(float)
        xv = g.INPUT_VALID.to_numpy()
        x = np.nan_to_num((xr - xm) / xs, nan=0.0)
        x[~xv] = 0.0
        yr = g[TARGETS].to_numpy(float)
        ye = np.stack([g[ev[0]].to_numpy(), g[ev[1]].to_numpy()], 1)
        y = np.nan_to_num((yr - ym) / ys, nan=0.0)
        y[~ye] = 0.0
        seg = Segment(w, sid, g.DEPTH.to_numpy(float), x.astype(np.float32), xv, y.astype(np.float32), ye,
                      g.GROUP.astype(str).to_numpy(), g.FORCE_2020_LITHOFACIES_LITHOLOGY.to_numpy(), g[bh].to_numpy())
        ds.segments.setdefault(w, []).append(seg)
    return ds
