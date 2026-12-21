"""ST-KF 头：软阈值（稀疏离群）+ 卡尔曼（状态空间平滑）作为同一个优化问题的两个交替步骤，可微、端到端训练。

设网络给出逐点预测 m_t 与不确定度 σ²_t。目标真值 x_t = m_t + e_t，残差 e_t 服从 AR(1) 先验：
    e_t = φ e_{t-1} + w_t,  w_t ~ N(0, q_t),  q_t = σ²_t (1-φ²)          （平稳方差 ≈ 网络自身不确定度）
已测点的实测值 y_t = x_t + o_t + v_t,  v_t ~ N(0, R)，o_t 为稀疏离群（尖峰、坏井眼读数）。
求 MAP：
    min_{e,o}  Σ_obs (z_t - e_t - o_t)² / R  +  Σ_t (e_t - φ e_{t-1})² / q_t  +  e_0² / σ²_0  +  λ Σ |o_t|,   z_t = y_t - m_t
交替求解（展开 K 步）：
    e-步（KF）：o 固定时是线性高斯状态空间平滑，解等于 RTS 平滑后验均值；这里用三对角线性方程的并行循环约化（PCR）求解，O(L log L) 且可并行；
    o-步（ST）：e 固定时 o = S_λ(z - e)，即软阈值算子。
输出 ŷ = m + e。缺失段很短时 e 由两端实测锚定；很长时 e→0 即网络预测；无实测时 ŷ = m。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def pcr_solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """批量三对角方程 a_i x_{i-1} + b_i x_i + c_i x_{i+1} = d_i（最后一维为序列），并行循环约化。"""
    L = b.shape[-1]
    s = 1
    while s < L:
        pad = lambda t, v: F.pad(t, (s, s), value=v)
        ap, bp, cp, dp = pad(a, 0.0), pad(b, 1.0), pad(c, 0.0), pad(d, 0.0)
        a_m, b_m, c_m, d_m = ap[..., :L], bp[..., :L], cp[..., :L], dp[..., :L]            # i-s
        a_p, b_p, c_p, d_p = ap[..., 2 * s:], bp[..., 2 * s:], cp[..., 2 * s:], dp[..., 2 * s:]  # i+s
        al = -a / b_m
        ga = -c / b_p
        a, b, c, d = al * a_m, b + al * c_m + ga * a_p, ga * c_p, d + al * d_m + ga * d_p
        s *= 2
    return d / b


def ar1_smooth(z: torch.Tensor, w_obs: torch.Tensor, phi: torch.Tensor, q: torch.Tensor, p0: torch.Tensor) -> torch.Tensor:
    """AR(1) 先验 + 加权观测的 MAP 平滑（= RTS 后验均值）。张量形状 (..., L)；w_obs = 观测精度（未观测为 0）。"""
    phi = phi.expand_as(q) if phi.shape[-1] == 1 else phi   # 支持逐点 φ_t（e_t = φ_t e_{t-1} + w_t）
    iq = 1.0 / q                                  # 1/q_t，t=1..L-1 有效
    iq_next = F.pad(iq[..., 1:], (0, 1), value=0.0)
    phi_next = F.pad(phi[..., 1:], (0, 1), value=0.0)
    diag = w_obs + iq_next * phi_next ** 2
    diag = diag + torch.cat([1.0 / p0[..., :1], iq[..., 1:]], dim=-1)
    off = -phi[..., 1:] * iq[..., 1:]            # 连接 (t-1, t)
    a = F.pad(off, (1, 0), value=0.0)
    c = F.pad(off, (0, 1), value=0.0)
    return pcr_solve(a, diag, c, w_obs * z)


def _local_nanmedian(x: torch.Tensor, k: int) -> torch.Tensor:
    pad = F.pad(x, (k // 2, k // 2), value=float("nan"))
    return pad.unfold(-1, k, 1).nanmedian(-1).values


def firm_threshold(h: torch.Tensor, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
    """Firm（半软）阈值：|h|≤t1 → 0；t1<|h|<t2 → sign(h)·t2(|h|−t1)/(t2−t1)；|h|≥t2 → h（大幅值零偏置全额保留为离群）。"""
    a = h.abs()
    mid = t2 * (a - t1) / (t2 - t1).clamp_min(1e-6)
    return torch.sign(h) * torch.where(a <= t1, torch.zeros_like(a), torch.where(a >= t2, a, mid))


def hampel_outliers(r: torch.Tensor, obs: torch.Tensor, kappa: torch.Tensor, k_med: int = 31, k_scale: int = 65,
                    max_run: int = 3, tau_min: float = 0.0, shrink: str = "soft", firm_ratio: float = 1.8,
                    return_h: bool = False):
    """Hampel 型稀疏离群项（软阈值版）：
    只在已测点上，先减去局部中位数（≈4.7 m，代表稠密/低频偏差，例如真实薄层或系统偏移），
    对剩下的高通新息 h 以 κ×局部稳健标准差（1.4826×MAD，≈10 m）为阈值做软阈值，
    并只接受长度 ≤3 点的孤立超阈段（形状门控：尖峰而非地层）。阈值与 R 解耦，干净数据上 o≈0。"""
    with torch.no_grad():
        rn = torch.where(obs > 0, r, torch.full_like(r, float("nan"))).float()
        b = _local_nanmedian(rn, k_med)
        h0 = rn - b
        s = 1.4826 * _local_nanmedian(h0.abs(), k_scale)
        s = s.nan_to_num(1.0).clamp_min(1e-3).to(r.dtype)
        b = b.nan_to_num(0.0).to(r.dtype)
    h = (r - b) * obs
    thr = (kappa * s).clamp_min(tau_min)
    cand = (h.abs() > thr).to(r.dtype) * obs
    # 形状门控：以 7 点窗口内超阈点数 ≤ max_run 近似“孤立短尖峰”
    cnt = F.avg_pool1d(cand, 7, stride=1, padding=3, count_include_pad=True) * 7
    cand = cand * (cnt <= max_run + 0.5).to(r.dtype)
    if shrink == "firm":
        o = firm_threshold(h, thr, firm_ratio * thr) * cand
    else:
        o = torch.sign(h) * torch.relu(h.abs() - thr) * cand
    return (o, h) if return_h else o


class STKFHead(nn.Module):
    keep_internals = False   # 诊断用：置 True 时 forward 把 φ_t、q_t、R、o、e、z 存进 self.last

    """网络输出 (m, logσ²) 后接的 ST-KF 融合层。

    use_st=False 时去掉稀疏离群项（纯 KF）；use_kf=False 时直接输出 m（纯网络）。
    """

    def __init__(self, n_targets: int = 2, iters: int = 3, use_st: bool = True, use_kf: bool = True,
                 phi_init: float = 0.97, r_init: float = 1e-3, lam_init: float = 3.0, st_mode: str = "plain",
                 phi_range: tuple = (0.0, 0.9995), q_mode: str = "pointwise", q_phi_range: tuple = (0.0, 1.0),
                 r_range: tuple | None = None, st_input: str = "smoothed", tau_min: float = 0.0,
                 shrink: str = "soft", firm_ratio: float = 1.8, irls: bool = False):
        super().__init__()
        self.iters, self.use_st, self.use_kf = iters, use_st, use_kf
        self.st_mode = st_mode
        # v6 选项（默认值 = v5 行为）：
        #   phi_range   逐点 φ_t 的取值范围；
        #   q_mode      "pointwise": q_t = σ²_t(1-φ_t²)（v5）；"base": q_t = σ²_t(1-φ0²)，φ0 = 全局 φ 限制在 q_phi_range，
        #               使锚点处观测精度 1/R 与过程精度 1/q 的竞争不随 φ_t→1 失衡；
        #   r_range     观测噪声 R 的物理范围（标准化单位方差）；
        #   st_input    Hampel-ST 作用于 "smoothed" 残差 z-e（v5）或 "raw" 预平滑残差 z = y-m；
        #   tau_min     Hampel 阈值绝对下界（标准化单位），thr = max(κ s, τ_min)。
        self.phi_range, self.q_mode, self.q_phi_range = tuple(phi_range), q_mode, tuple(q_phi_range)
        self.r_range = tuple(r_range) if r_range is not None else None
        self.st_input, self.tau_min = st_input, tau_min
        # v7 选项：shrink="firm" 用 Firm 阈值（大尖峰全额剥离）；irls=True 时检出尖峰点的观测精度乘
        # (1 − |o|/(|h|+ε))²（全额剥离的点权重为 0，等同剔除），阻断残留尖峰经 1/R 拉偏邻近缺口。
        self.shrink, self.firm_ratio, self.irls = shrink, firm_ratio, irls
        # Hampel-ST：阈值 κ = 1 + softplus(raw) ≥ 1（局部稳健标准差的倍数），初值 2.5
        self.kappa_raw = nn.Parameter(torch.full((n_targets,), math.log(math.exp(1.5) - 1)))
        self.phi_raw = nn.Parameter(torch.full((n_targets,), math.log(phi_init / (1 - phi_init))))
        self.r_raw = nn.Parameter(torch.full((n_targets,), math.log(r_init)))
        self.lam_raw = nn.Parameter(torch.full((n_targets,), math.log(lam_init)))

    def params(self):
        return torch.sigmoid(self.phi_raw), self.r_raw.exp(), self.lam_raw.exp()

    def forward(self, m: torch.Tensor, logvar: torch.Tensor, y_obs: torch.Tensor, obs: torch.Tensor,
                phi_raw_t: torch.Tensor | None = None, r_scale: torch.Tensor | None = None) -> torch.Tensor:
        """m, logvar, y_obs, obs: (B, L, C)；phi_raw_t 可选 (B, L, C)，给出逐点相关系数的 logit 偏移；
        r_scale 可选 (B, L, C)，逐点观测噪声倍数 R_t = R·r_scale（v7 井径异方差）。返回融合后的 ŷ。"""
        if not self.use_kf:
            return m
        dt = torch.float64
        phi, R, lam = (p.to(dt)[None, :, None] for p in self.params())     # (1, C, 1)
        if self.r_range is not None:
            R = R.clamp(*self.r_range)
        phi0 = phi
        lo, hi = self.phi_range
        if phi_raw_t is not None:
            phi = torch.sigmoid(self.phi_raw.to(dt)[None, :, None] + phi_raw_t.transpose(1, 2).to(dt)).clamp(lo, hi)
        else:
            phi = phi.clamp(lo, hi)
        mm, var = m.transpose(1, 2).to(dt), logvar.clamp(-12, 6).exp().transpose(1, 2).to(dt)
        z = (y_obs.transpose(1, 2).to(dt) - mm)
        if r_scale is not None:
            R = R * r_scale.transpose(1, 2).to(dt)
        w = obs.transpose(1, 2).to(dt) / R
        if self.q_mode == "base":
            q = var * (1 - phi0.clamp(*self.q_phi_range) ** 2)
        else:
            q = var * (1 - phi ** 2)
        o = torch.zeros_like(z)
        e = ar1_smooth(z, w, phi, q, var)
        if self.use_st and self.st_mode == "hampel":
            ob = obs.transpose(1, 2).to(dt)
            kappa = (1 + F.softplus(self.kappa_raw.to(dt)))[None, :, None]
            if self.st_input == "raw":
                # 预平滑残差上一次性检测离群：不受缺口两侧平滑松弛的影响
                o, h = hampel_outliers(z, ob, kappa, tau_min=self.tau_min, shrink=self.shrink,
                                       firm_ratio=self.firm_ratio, return_h=True)
                if self.irls:
                    w = w * (1 - o.abs() / (h.abs() + 1e-6)).clamp(0, 1) ** 2
                e = ar1_smooth(z - o, w, phi, q, var)
            else:
                for _ in range(self.iters):
                    o = hampel_outliers(z - e, ob, kappa, tau_min=self.tau_min)
                    e = ar1_smooth(z - o, w, phi, q, var)
        elif self.use_st:
            thr = lam * R.sqrt()
            for _ in range(self.iters):
                r = (z - e) * obs.transpose(1, 2).to(dt)
                o = torch.sign(r) * torch.relu(r.abs() - thr)               # 软阈值：稀疏离群
                e = ar1_smooth(z - o, w, phi, q, var)
        self.last = {"phi": phi, "q": q, "R": R, "o": o, "e": e, "z": z} if self.keep_internals else None
        return (mm + e).transpose(1, 2).to(m.dtype)
