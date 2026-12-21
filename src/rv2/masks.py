"""测试缺失场景：在测试井上按固定种子生成连续段掩码，所有模型共用（common random numbers）。

掩码 True = 目标被遮挡（RHOB 与 DTC 同时遮挡）。评估点 = 掩码 ∩ y_eval（逐目标）。
"""
from __future__ import annotations

import zlib

import numpy as np

from .data import STEP_M, Dataset, Segment

CTX = int(round(30 / STEP_M))  # 双侧场景每侧至少 30 m 实测上下文
SCENARIOS: dict[str, dict] = {
    "S0_point": {"len_pts": (1, 3), "n_max": 40, "two_sided": True},
    "S1_1m": {"len_m": 1, "n_max": 20, "two_sided": True},
    "S1_3m": {"len_m": 3, "n_max": 20, "two_sided": True},
    "S1_5m": {"len_m": 5, "n_max": 20, "two_sided": True},
    "S1_10m": {"len_m": 10, "n_max": 20, "two_sided": True},
    "S2_20m": {"len_m": 20, "n_max": 12, "two_sided": True},
    "S2_50m": {"len_m": 50, "n_max": 8, "two_sided": True},
    "S2_100m": {"len_m": 100, "n_max": 5, "two_sided": True},
    "S3_natural": {"natural": True, "frac": 0.2},
    "S6_onesided_10m": {"len_m": 10, "one_sided": True},
    "S6_onesided_50m": {"len_m": 50, "one_sided": True},
    "S7_whole": {"whole": True},
    # 观测含尖峰：缺失段与对应基础场景相同，但已测目标值中 2% 的点被 ±3–6σ 的 1–3 点尖峰污染（模拟原始测井噪声）
    "S1_5m_spiky": {"base": "S1_5m"},
    "S2_20m_spiky": {"base": "S2_20m"},
    # 输入曲线含噪声：缺失段同基础场景，5 条输入曲线加高斯噪声（0.2σ）与 1% 的 ±3–6σ 尖峰（压力测试，模拟未经处理的原始测井）
    "S2_20m_xnoise": {"base": "S2_20m"},
    "S7_whole_xnoise": {"base": "S7_whole"},
}
# 输入噪声强度敏感性（训练未见过的噪声水平）：高斯噪声 σ = 0.1/0.2/0.4/0.8（标准化单位），尖峰比例 1%
NOISE_LEVELS = [0.1, 0.2, 0.4, 0.8]
for _lv in NOISE_LEVELS:
    for _b in ("S2_20m", "S7_whole"):
        SCENARIOS[f"{_b}_xn{_lv}"] = {"base": _b}


def corrupt_x(seg, scen: str, seed: int = 20261105) -> np.ndarray | None:
    """xnoise 场景返回（标准化尺度）加噪的输入曲线；其余返回 None（用原值）。"""
    if scen.endswith("_xnoise"):
        lv = 0.2
    elif "_xn" in scen:
        lv = float(scen.rsplit("_xn", 1)[1])
    else:
        return None
    rng = np.random.default_rng([seed, 77, zlib.crc32(seg.seg_id.encode())])
    x = seg.x.copy()
    n = len(x)
    x += rng.normal(0, lv, x.shape).astype(np.float32)
    k = int(0.01 * n)
    idx = rng.integers(0, n, (k, 5))
    for c in range(5):
        x[idx[:, c], c] += rng.choice([-1, 1], k) * rng.uniform(3, 6, k)
    x[~seg.x_valid] = 0.0
    return x.astype(np.float32)


def corrupt_y(seg, scen: str, seed: int = 20261105) -> np.ndarray:
    """返回（标准化尺度）可能被尖峰污染的目标曲线；非 spiky 场景返回原值。只用于模型输入与基线的“已测值”，评估真值不变。"""
    if not scen.endswith("_spiky"):
        return seg.y
    rng = np.random.default_rng([seed, 99, zlib.crc32(seg.seg_id.encode())])
    y = seg.y.copy()
    n = len(y)
    for t in range(y.shape[1]):
        k = int(0.02 * n / 2)
        for s in rng.integers(0, max(1, n - 3), k):
            L = int(rng.integers(1, 4))
            y[s:s + L, t] += rng.choice([-1, 1]) * rng.uniform(3, 6)
    return y.astype(np.float32)


def _usable(seg: Segment) -> np.ndarray:
    return seg.x_valid & seg.y_eval.any(1)


def _runs(m: np.ndarray) -> list[tuple[int, int]]:
    e = np.diff(np.r_[0, m.astype(np.int8), 0])
    return list(zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)))


def natural_gap_lengths(ds: Dataset) -> np.ndarray:
    """训练井目标曲线天然内部缺失段长度（点），用于 S3。"""
    out = []
    for w in ds.wells("train"):
        for seg in ds.segments[w]:
            for t in range(2):
                ok = seg.y_eval[:, t]
                idx = np.flatnonzero(ok)
                if len(idx) < 2:
                    continue
                inner = ~ok[idx[0]: idx[-1] + 1]
                out += [b - a for a, b in _runs(inner)]
    return np.array(out)


def place_two_sided(usable: np.ndarray, L: int, n_max: int, rng) -> np.ndarray:
    """在 usable 连续区内放 n_max 个长度 L 的不重叠缺失段，两侧各留 CTX 个可用点。"""
    n = len(usable)
    m = np.zeros(n, bool)
    blocked = ~usable.copy()
    cands = []
    for a, b in _runs(usable):
        lo, hi = a + CTX, b - CTX - L
        if hi >= lo:
            cands.append((lo, hi))
    if not cands:
        return m
    tries, placed = 0, 0
    weights = np.array([hi - lo + 1 for lo, hi in cands], float)
    while placed < n_max and tries < n_max * 50:
        tries += 1
        k = rng.choice(len(cands), p=weights / weights.sum())
        lo, hi = cands[k]
        s = int(rng.integers(lo, hi + 1))
        # 段与已放段之间至少隔 CTX 个点（保证每个段两侧都有实测上下文）
        if blocked[max(0, s - CTX): min(n, s + L + CTX)].any():
            continue
        m[s:s + L] = True
        blocked[s:s + L] = True
        placed += 1
    return m


def make_masks(ds: Dataset, roles=("id_test", "spatial_blind", "official_hidden"), seed: int = 20261105) -> dict:
    nat = natural_gap_lengths(ds)
    nat = nat[nat >= 2]
    out: dict[str, dict[str, np.ndarray]] = {s: {} for s in SCENARIOS}
    for si, (name, cfg) in enumerate(SCENARIOS.items()):
        if "base" in cfg:
            out[name] = out[cfg["base"]]
            continue
        for role in roles:
            for wi, w in enumerate(ds.wells(role)):
                for seg in ds.segments[w]:
                    rng = np.random.default_rng([seed, si, zlib.crc32(seg.seg_id.encode())])
                    u = _usable(seg)
                    n = len(u)
                    if cfg.get("whole"):
                        m = u.copy()
                    elif cfg.get("natural"):
                        m = np.zeros(n, bool)
                        budget = int(cfg["frac"] * u.sum())
                        tries = 0
                        while m[u].sum() < budget and tries < 500:
                            tries += 1
                            L = int(rng.choice(nat))
                            s = int(rng.integers(0, max(1, n - L)))
                            if u[s:s + L].all() and not m[max(0, s - 20):s + L + 20].any():
                                m[s:s + L] = True
                    elif cfg.get("one_sided"):
                        L = int(round(cfg["len_m"] / STEP_M))
                        m = np.zeros(n, bool)
                        for a, b in _runs(u):
                            if b - a >= L + CTX:  # 段末端缺失，只有上侧有实测
                                m[b - L:b] = True
                    else:
                        if "len_pts" in cfg:
                            m = np.zeros(n, bool)
                            for _ in range(cfg["n_max"]):
                                L = int(rng.integers(cfg["len_pts"][0], cfg["len_pts"][1] + 1))
                                m |= place_two_sided(u & ~m, L, 1, rng)
                        else:
                            L = int(round(cfg["len_m"] / STEP_M))
                            m = place_two_sided(u, L, cfg["n_max"], rng)
                    out[name][seg.seg_id] = m
    return out
