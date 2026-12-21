"""观测锚定的 RTS 平滑（论文“推理期卡尔曼后验估计”的改进版）。

把网络预测残差 e_t = y_t - ŷ_t 视为隐状态：
    e_t - μ = φ (e_{t-1} - μ) + w_t,  w_t ~ N(0, q)        （AR(1)，平稳方差 s² = q/(1-φ²)）
    z_t = e_t + v_t,                   v_t ~ N(0, R)        （只在目标已观测处有观测）
前向卡尔曼滤波 + 后向 RTS 平滑得到缺失段内残差的后验均值与方差，修正后 ŷ' = ŷ + ê。
- 缺失段很短：ê 由两端实测残差决定，修正量大；
- 缺失段很长：ê → μ（mode='zero' 时 μ=0，退化为纯网络预测；mode='well' 时 μ=本井已测段平均残差，即井级偏差校正）；
- 整井缺失：没有观测，ê ≡ μ_prior（=0），与网络预测完全相同。
参数 (φ, q, R, μ) 可由本井已测段残差自适应估计（adaptive），或用验证井统一估计的固定值（fixed）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass
class ARParams:
    phi: float
    q: float
    R: float
    mu: float = 0.0


def estimate_params(res: np.ndarray, obs: np.ndarray, min_pairs: int = 200) -> ARParams | None:
    """由观测到的残差估计 AR(1)+噪声参数（lag1/lag2 自协方差矩估计）。数据不足返回 None。"""
    r = np.where(obs, res, np.nan)
    mu = float(np.nanmean(r)) if obs.any() else 0.0
    c = r - mu
    p1 = obs[:-1] & obs[1:]
    p2 = obs[:-2] & obs[2:]
    if p1.sum() < min_pairs or p2.sum() < min_pairs:
        return None
    g0 = float(np.nanmean(c[obs] ** 2))
    g1 = float(np.mean(c[:-1][p1] * c[1:][p1]))
    g2 = float(np.mean(c[:-2][p2] * c[2:][p2]))
    if g1 <= 0 or g0 <= 0:
        return ARParams(phi=0.0, q=1e-12, R=max(g0, 1e-12), mu=mu)
    phi = float(np.clip(g2 / g1, 0.0, 0.9995))
    s2 = min(g1 / max(phi, 1e-6), g0)
    R = max(g0 - s2, 1e-4 * g0)
    q = max(s2 * (1 - phi ** 2), 1e-12)
    return ARParams(phi=phi, q=q, R=R, mu=mu)


def pool_params(params: list[ARParams]) -> ARParams:
    """多口井参数的稳健汇总（中位数），μ 置 0。"""
    return ARParams(phi=float(np.median([p.phi for p in params])), q=float(np.median([p.q for p in params])),
                    R=float(np.median([p.R for p in params])), mu=0.0)


def rts_smooth(res: np.ndarray, obs: np.ndarray, p: ARParams, use_mu: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """返回残差后验均值与方差。res 在 obs=False 处的值不会被使用。"""
    mu = p.mu if use_mu else 0.0
    ms, Ps = _rts(np.asarray(res, np.float64) - mu, np.asarray(obs, np.bool_), float(p.phi), float(p.q), float(p.R))
    return ms + mu, Ps


@njit(cache=True)
def _rts(z, obs, phi, q, R):
    n = len(z)
    s2 = q / max(1.0 - phi * phi, 1e-12)
    mf = np.empty(n); Pf = np.empty(n); mp = np.empty(n); Pp = np.empty(n)
    x = 0.0
    P = s2
    for t in range(n):
        x = phi * x
        P = phi * phi * P + q
        mp[t] = x
        Pp[t] = P
        if obs[t]:
            k = P / (P + R)
            x = x + k * (z[t] - x)
            P = (1.0 - k) * P
        mf[t] = x
        Pf[t] = P
    ms = mf.copy()
    Ps = Pf.copy()
    for t in range(n - 2, -1, -1):
        J = Pf[t] * phi / Pp[t + 1]
        ms[t] = mf[t] + J * (ms[t + 1] - mp[t + 1])
        Ps[t] = Pf[t] + J * J * (Ps[t + 1] - Pp[t + 1])
    return ms, Ps


def rts_fuse(res_obs: np.ndarray, obs: np.ndarray, res_net: np.ndarray, use_net: np.ndarray, p: ARParams,
             r_net: float, use_mu: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """双源融合：已测点用实测残差（噪声 R），缺失段内把上下文网络给出的残差当作噪声更大的观测（噪声 r_net）。"""
    mu = p.mu if use_mu else 0.0
    z = np.where(obs, res_obs, res_net) - mu
    o = obs | use_net
    Rv = np.where(obs, p.R, r_net).astype(np.float64)
    ms, Ps = _rts_var(z.astype(np.float64), o.astype(np.bool_), float(p.phi), float(p.q), Rv)
    return ms + mu, Ps


@njit(cache=True)
def _rts_var(z, obs, phi, q, Rv):
    n = len(z)
    s2 = q / max(1.0 - phi * phi, 1e-12)
    mf = np.empty(n); Pf = np.empty(n); mp = np.empty(n); Pp = np.empty(n)
    x = 0.0
    P = s2
    for t in range(n):
        x = phi * x
        P = phi * phi * P + q
        mp[t] = x
        Pp[t] = P
        if obs[t]:
            k = P / (P + Rv[t])
            x = x + k * (z[t] - x)
            P = (1.0 - k) * P
        mf[t] = x
        Pf[t] = P
    ms = mf.copy()
    Ps = Pf.copy()
    for t in range(n - 2, -1, -1):
        J = Pf[t] * phi / Pp[t + 1]
        ms[t] = mf[t] + J * (ms[t + 1] - mp[t + 1])
        Ps[t] = Pf[t] + J * J * (Ps[t + 1] - Pp[t + 1])
    return ms, Ps


def linear_bridge(y: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """平凡基线：缺失段两端实测值线性插值；单侧缺失用最近实测值保持；无实测返回 NaN。"""
    idx = np.flatnonzero(obs)
    if len(idx) == 0:
        return np.full(len(y), np.nan)
    return np.interp(np.arange(len(y)), idx, y[idx])
