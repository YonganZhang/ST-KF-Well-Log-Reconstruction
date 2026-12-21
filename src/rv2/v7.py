"""v7（STKF-DecompFormer）：零相位输入去噪（M1）+ 解耦纯跨曲线地层序列分解骨干（M2）
+ 调和桥距离有理门控先验（M3）+ 物理残差 Firm 去尖峰 / IRLS / 井径异方差（M4）。

输入通道约定同 windows.assemble（14 通道）：0:5 输入曲线、5 有效、6:8 已测目标、8:10 观测掩码、10:12 线性插值先验、12:14 距离。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .stkf_head import STKFHead, _local_nanmedian, firm_threshold, hampel_outliers

B3 = (1 / 16, 1 / 4, 3 / 8, 1 / 4, 1 / 16)


# ---------------------------------------------------------------- M1 输入去噪

@torch.no_grad()
def despike_inputs(x: torch.Tensor, v: torch.Tensor, k_med: int = 15, k_scale: int = 49, t1: float = 3.8,
                   t2: float = 6.0, max_run: int = 3, floor1: float = 1.8, floor2: float = 3.0) -> torch.Tensor:
    """孤立输入尖峰 Firm 预剥离。x (B,C,L)，v (B,1,L) 有效标记。只处理 7 点邻域内超阈点数 ≤ max_run 的孤立段；
    |h| ≤ t1·s 不动（保护真实薄层），|h| ≥ t2·s 全额剥离。s = 1.4826·局部 MAD。
    阈值另设绝对下限 floor1/floor2（标准化单位）：平静井段局部 MAD 很小，不设下限时干净数据上 2.5–4% 的点会被改动
    （val 实测）。默认 t1=3.8、floor1=1.8、floor2=3.0（冻结配置，val 选定）：平静泥岩段 1.0–1.8 个标准化单位的
    真实薄层不再被误缩；旧值 (t1=3.2, floor1=1.0, floor2=2.0) 用于 v7m1/v7m1f/v7A–C 训练，复现旧检查点时须显式传入。"""
    xn = torch.where(v > 0, x, torch.full_like(x, float("nan"))).float()
    b = _local_nanmedian(xn, k_med)
    s = 1.4826 * _local_nanmedian((xn - b).abs(), k_scale)
    s = s.nan_to_num(1.0).clamp_min(1e-3)
    b = b.nan_to_num(0.0)
    h = (x.float() - b) * v
    T1, T2 = (t1 * s).clamp_min(floor1), (t2 * s).clamp_min(floor2)
    cand = ((h.abs() > T1) & (v > 0)).float()
    cnt = F.avg_pool1d(cand, 7, stride=1, padding=3, count_include_pad=True) * 7
    cand = cand * (cnt <= max_run + 0.5).float()
    o = firm_threshold(h, T1, T2) * cand
    return (x.float() - o).to(x.dtype)


def b3_atrous(x: torch.Tensor, levels: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """零相位对称 B3 样条 à trous 分解。x (B,C,L) → (c_J, [w_1..w_J])，x = c_J + Σ w_j 严格成立。"""
    C = x.shape[1]
    k = torch.tensor(B3, dtype=x.dtype, device=x.device).view(1, 1, 5).expand(C, 1, 5)
    c, ws = x, []
    for j in range(levels):
        dil = 2 ** j
        pad = 2 * dil
        mode = "reflect" if c.shape[-1] > pad else "replicate"
        c2 = F.conv1d(F.pad(c, (pad, pad), mode=mode), k, dilation=dil, groups=C)
        ws.append(c - c2)
        c = c2
    return c, ws


def haar_atrous(x: torch.Tensor, levels: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """v6b 原版单侧 Haar à trous（有 0.5·2^j 点的单侧偏移），只用于对照测试。"""
    a, ws = x, []
    for j in range(levels):
        dil = 2 ** j
        nxt = torch.cat([a[..., dil:], a[..., -1:].expand(-1, -1, dil)], dim=-1)
        a2 = 0.5 * (a + nxt)
        ws.append(a - a2)
        a = a2
    return a, ws


class InputDenoise(nn.Module):
    """M1：孤立尖峰 Firm 预剥离 + 零相位 B3 à trous 小波软阈值（τ_jc = softplus(θ_jc)·σ_jc，σ 为 Donoho MAD）。"""

    def __init__(self, levels: int = 3, despike: bool = True, kind: str = "b3", n_in: int = 5):
        super().__init__()
        self.levels, self.despike, self.kind = levels, despike, kind
        self.theta = nn.Parameter(torch.full((levels, n_in), math.log(math.e - 1)))

    def forward(self, x5: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """x5 (B,L,5)，v (B,L,1) → 去噪后 (B,L,5)（只在有效点替换）。"""
        a = x5.float().transpose(1, 2)
        vv = v.float().transpose(1, 2)
        if self.despike:
            a = despike_inputs(a, vv)
        c, ws = (b3_atrous if self.kind == "b3" else haar_atrous)(a, self.levels)
        rec = c
        for j, d in enumerate(ws):
            with torch.no_grad():
                sig = 1.4826 * d.abs().median(-1, keepdim=True).values.clamp_min(1e-4)
            tau = F.softplus(self.theta[j])[None, :, None] * sig
            rec = rec + torch.sign(d) * torch.relu(d.abs() - tau)
        return torch.where(v > 0, rec.transpose(1, 2).to(x5.dtype), x5)


# ---------------------------------------------------------------- 骨干部件

def rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """旋转位置编码，x (B,H,L,D)。"""
    L, D = x.shape[-2], x.shape[-1]
    half = D // 2
    f = base ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    ang = torch.arange(L, device=x.device, dtype=torch.float32)[:, None] * f[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RoPEAttention(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float = 0.05):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.p = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(rope(q), rope(k), v, dropout_p=self.p if self.training else 0.0)
        return self.out(o.transpose(1, 2).reshape(B, L, D))


class ConvFFN(nn.Module):
    def __init__(self, d: int, mult: int = 4, k: int = 5, dropout: float = 0.05):
        super().__init__()
        self.fc1 = nn.Linear(d, mult * d)
        self.dw = nn.Conv1d(mult * d, mult * d, k, padding=k // 2, groups=mult * d)
        self.fc2 = nn.Linear(mult * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = F.gelu(self.dw(h.transpose(1, 2)).transpose(1, 2))
        return self.fc2(self.drop(h))


class MSDecomp(nn.Module):
    """零相位多尺度移动平均序列分解：trend = mean_k AvgPool_k(x)（对称核、边界复制延拓），seasonal = x − trend。
    实现：多个对称盒式核取平均后合并成一个长度 max(k) 的对称核，一次 depthwise 卷积完成（与逐个 AvgPool 再平均严格等价）。"""

    def __init__(self, ks=(17, 65)):
        super().__init__()
        self.ks = ks
        K = max(ks)
        w = torch.zeros(K)
        for k in ks:
            w[(K - k) // 2:(K - k) // 2 + k] += 1.0 / (k * len(ks))
        self.register_buffer("w", w.view(1, 1, K), persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = x.transpose(1, 2)
        D, p = h.shape[1], self.w.shape[-1] // 2
        tr = F.conv1d(F.pad(h, (p, p), mode="replicate"), self.w.to(h.dtype).expand(D, 1, -1), groups=D)
        tr = tr.transpose(1, 2)
        return x - tr, tr


class MSStem(nn.Module):
    """多尺度深度可分离卷积嵌入：Linear → 并联 dwconv(k=1,3,7,15) → 拼接 → Linear。"""

    def __init__(self, cin: int, d: int, ks=(1, 3, 7, 15), dropout: float = 0.05):
        super().__init__()
        self.proj = nn.Linear(cin, d)
        self.dw = nn.ModuleList(nn.Conv1d(d, d, k, padding=k // 2, groups=d) for k in ks)
        self.mix = nn.Linear(len(ks) * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x).transpose(1, 2)
        h = torch.cat([c(h) for c in self.dw], 1).transpose(1, 2)
        return self.drop(self.mix(F.gelu(h)))


class Block(nn.Module):
    def __init__(self, d: int, heads: int, decomp: MSDecomp | None, dropout: float = 0.05):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = RoPEAttention(d, heads, dropout)
        self.ffn = ConvFFN(d, dropout=dropout)
        self.decomp = decomp
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.att(self.n1(x)))
        t1 = 0
        if self.decomp is not None:
            x, t1 = self.decomp(x)
        x = x + self.drop(self.ffn(self.n2(x)))
        t2 = 0
        if self.decomp is not None:
            x, t2 = self.decomp(x)
        return x, t1 + t2


class DecompFormer(nn.Module):
    """多尺度卷积嵌入 + RoPE 注意力 + ConvFFN 编码器，带零相位多尺度地层序列分解。decomp 取值：
      "strip"（或 True）：Autoformer 式——每个子层后剥离移动平均趋势，季节项走注意力，累积趋势经线性头输出；
      "input"：输入端无损多尺度分解 [f − MA17, MA17 − MA65, MA65]（细节/中频/压实趋势三通道组），编码器不剥离；
      "dual" ：同 "strip"，但输出头为 MLP([LN(季节项), LN(累积趋势)])，趋势项可非线性映射；
      "none"（或 False）：不分解。"""

    def __init__(self, cin: int, cout: int, d: int, layers: int, heads: int = 4, decomp="strip", ks=(17, 65),
                 dropout: float = 0.05, backbone: str = "decomp", anchor: str = "m"):
        super().__init__()
        mode = {True: "strip", False: "none"}.get(decomp, decomp)
        self.mode = mode
        self.in_dec = [MSDecomp((k,)) for k in ks] if mode == "input" else None
        if self.in_dec:
            for k, m in zip(ks, self.in_dec):
                self.add_module(f"in_dec{k}", m)
        self.stem = MSStem(cin * (len(ks) + 1) if mode == "input" else cin, d, dropout=dropout)
        self.dec = MSDecomp(ks) if mode in ("strip", "dual") else None
        self.blocks = nn.ModuleList(Block(d, heads, self.dec, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        if mode == "dual":
            self.tnorm = nn.LayerNorm(d)
            self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, cout))
        else:
            self.head = nn.Linear(d, cout)
        self.trend_head = nn.Linear(d, cout) if mode == "strip" else None

    def forward(self, x):
        if self.in_dec:
            parts, cur = [], x
            for m in self.in_dec:
                s, t = m(cur)
                parts.append(s)
                cur = t
            x = torch.cat(parts + [cur], -1)
        h = self.stem(x)
        tr = 0
        if self.dec is not None:
            h, tr = self.dec(h)
        for b in self.blocks:
            h, t = b(h)
            tr = tr + t
        if self.mode == "dual":
            return self.head(torch.cat([self.norm(h), self.tnorm(tr)], -1))
        out = self.head(self.norm(h))
        if self.trend_head is not None:
            out = out + self.trend_head(tr)
        return out


# ---------------------------------------------------------------- M3 桥距离与插值

def bridge_index(obs: torch.Tensor):
    """obs (B,L,C) → (prev, nxt, has_p, has_n)；prev/nxt 为左右最近已测点下标。"""
    B, L, C = obs.shape
    pos = torch.arange(L, device=obs.device)[None, :, None].expand(B, L, C)
    prev = torch.where(obs > 0, pos, torch.full_like(pos, -1)).cummax(1).values
    nxt = torch.where(obs > 0, pos, torch.full_like(pos, L)).flip(1).cummin(1).values.flip(1)
    return pos, prev, nxt, prev >= 0, nxt < L


def harmonic_dist(obs: torch.Tensor, inf: float = 1e4) -> torch.Tensor:
    """布朗桥调和距离：双侧 d_L d_R/(d_L+d_R)，单侧取到唯一锚点的距离，无锚点取 inf；已测点恒为 0。"""
    pos, prev, nxt, hp, hn = bridge_index(obs)
    dl = (pos - prev).float()
    dr = (nxt - pos).float()
    two = dl * dr / (dl + dr).clamp_min(1)
    d = torch.where(hp & hn, two, torch.where(hp, dl, torch.where(hn, dr, torch.full_like(dl, inf))))
    return torch.where(obs > 0, torch.zeros_like(d), d)


def bridge_interp(v: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """用已测点上的 v 值做线性插值（单侧常数外推，无锚点返回 v 本身）。"""
    pos, prev, nxt, hp, hn = bridge_index(obs)
    L = v.shape[1]
    vp = torch.gather(v, 1, prev.clamp(0, L - 1))
    vn = torch.gather(v, 1, nxt.clamp(0, L - 1))
    w = (pos - prev).float() / (nxt - prev).clamp_min(1).float()
    return torch.where(hp & hn, vp + w * (vn - vp), torch.where(hp, vp, torch.where(hn, vn, v)))


def rational_gate(d: torch.Tensor, d0: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """g(d) = d^γ/(d^γ + d0^γ)，g(0) ≡ 0。以 log 形式计算避免溢出：g = sigmoid(γ(ln d − ln d0))。"""
    return torch.sigmoid(gamma * (torch.log(d.clamp_min(1e-6)) - torch.log(d0))) * (d > 0).to(d.dtype)


def clean_anchor_bridge(y: torch.Tensor, ob: torch.Tensor, head: STKFHead) -> tuple[torch.Tensor, torch.Tensor]:
    """锚定实测：用融合层同一 κ、τ_min 的 Hampel 识别已测目标上的孤立尖峰，剔除后返回
    (by, ob_c)：by = 清洗后实测值的线性桥（单侧常数外推），ob_c = 剔除尖峰后的锚点掩码。y/ob 为 (B,L,C)。"""
    kappa = (1 + F.softplus(head.kappa_raw.float()))[None, :, None]
    o = hampel_outliers(y.transpose(1, 2), ob.transpose(1, 2), kappa, tau_min=head.tau_min).transpose(1, 2)
    ob_c = ob * (o.detach() == 0).float()
    return bridge_interp(y * ob_c, ob_c), ob_c


def harm_anchor_prior(m_net: torch.Tensor, by: torch.Tensor, ob_c: torch.Tensor, ob: torch.Tensor, alpha_fn):
    """预测-校正零偏置桥接先验：m = B(y_clean) + α(d_h)·(m_net − B(m_net))（B 在清洗后锚点上桥接）。
    d_h=0（已测点）α=0 → m = 清洗后实测桥（尖峰点上 = 两侧桥接值，残差即尖峰，交给 Hampel）；
    缺口内 m_net − B(m_net) 只补岩石物理曲率、不引入端点偏置；整窗无锚点时 by = bm = m_net → m = m_net。
    by、ob_c 来自 clean_anchor_bridge；d_h 用原观测掩码 ob（尖峰点仍算已测，α=0）。"""
    bm = bridge_interp(m_net, ob_c)
    full = ob_c.sum(1, keepdim=True) < 0.5
    by = torch.where(full, m_net, by)
    bm = torch.where(full, m_net, bm)
    return by + alpha_fn(harmonic_dist(ob)) * (m_net - bm)


def cali_r_scale(x: torch.Tensor, b_raw: torch.Tensor, c0: torch.Tensor) -> torch.Tensor:
    """井径异方差：R_t 倍数 = exp(β1·relu(CALI − c0) + β2·|∇CALI|)，β = softplus(b_raw) ≥ 0。"""
    cal = x[..., 2:3].float()
    g = F.pad(cal.transpose(1, 2), (1, 1), mode="replicate").transpose(1, 2)
    g = 0.5 * (g[:, 2:] - g[:, :-2]).abs()
    b = F.softplus(b_raw)
    return torch.exp((b[0] * F.relu(cal - c0) + b[1] * g).clamp(max=10.0))


def _softplus_inv(v: float) -> float:
    return math.log(math.expm1(v))


# ---------------------------------------------------------------- v7 网络

class STKFDecompNet(nn.Module):
    """v7：f_phys（只看输入曲线）给出 m_phys 与 logσ²；上下文流给出局部残差 Δ_ctx 与 φ_t 偏移；
    prior="harm"：m = B(m_phys) + α(d_h)(m_phys − B(m_phys)) + g_ctx(d_h)Δ_ctx（B 为已测点线性桥，d_h 调和距离；
                   整窗无观测时 m = m_phys）；
    prior="v6"  ：m = br + sigmoid(k(dist−c))·(m_phys − br + Δ_ctx)（v6b 门控，用于 M2 单独消融）。
    再经 STKFHead（AR(1) MAP/RTS + Hampel 离群）与已测值融合。"""

    def __init__(self, in_ch: int = 14, out_ch: int = 2, d_phys: int = 112, phys_layers: int = 3,
                 d_ctx: int = 56, ctx_layers: int = 2, heads: int = 4, decomp="input", ks=(17, 65),
                 denoise: bool = True, despike: bool = True, wst_kind: str = "b3", wst_levels: int = 3,
                 prior: str = "harm", alpha_d0: float = 2.0, ctx_d0: float = 2.0, gamma_init: float = 2.0,
                 ctx_s7: bool = False, r_cali: bool = False, head_kw: dict | None = None, use_kf: bool = True,
                 adaptive_phi: bool = True, logvar_init: float = -2.0, w_dense: float = 0.5, w_grad: float = 0.15,
                 w_nll: float = 0.1, phys_detach_ctx: bool = True, arch: str = "dual", ctx_feed: str = "phys",
                 dropout: float = 0.05, backbone: str = "decomp", anchor: str = "m"):
        super().__init__()
        self.out_ch, self.prior, self.ctx_s7, self.r_cali = out_ch, prior, ctx_s7, r_cali
        self.adaptive_phi, self.logvar_init = adaptive_phi, logvar_init
        self.w_dense, self.w_grad, self.w_nll = w_dense, w_grad, w_nll
        self.phys_detach_ctx = phys_detach_ctx
        # arch="dual"：解耦双流（f_phys 只看输入曲线 + 上下文流）；arch="single"：单流——同一个分解骨干同时看输入曲线特征
        # 与已测目标/掩码/插值先验/距离通道，输出 m、logσ²、φ_t（无上下文流；aux 只在被遮挡点监督，避免抄已测值）。
        # ctx_feed="phys"：上下文流输入含 m_phys 与 δ=y−m_phys；"none"：不喂 m_phys（避免训练井上 m_phys 过拟合造成的堆叠泄漏）。
        self.arch, self.ctx_feed = arch, ctx_feed
        # anchor="y"（修正版）：prior=harm 时基底取 Hampel 清洗后实测值的线性桥 B(y_clean)，网络输入的 10:12 通道
        # 也换成清洗后的桥；anchor="m"：旧版基底 B(m_phys)（仅为复现旧检查点保留）
        self.anchor = anchor
        self.aux_w = 1.0                       # train.py 读取：aux_loss 内部已含各项权重
        self.denoise = InputDenoise(wst_levels, despike, wst_kind) if denoise else None
        n_phys_in = 5 + 1 + 5 + 5 + 1         # X、ΔlogR、∇X、∇²X、有效标记
        if arch == "single" and backbone == "transformer":
            # 对照：单流 + v6b 同款逐点线性嵌入 + 正弦位置编码 Transformer 骨干（d=128、3 层），其余（M1/M3/M4）不变
            from .models import TransformerModel
            self.phys = TransformerModel(n_phys_in + (in_ch - 6) + out_ch, 3 * out_ch, 128, n_layers=3)
            self.ctx = None
        elif arch == "single":
            self.phys = DecompFormer(n_phys_in + (in_ch - 6) + out_ch, 3 * out_ch, d_phys, phys_layers, heads, decomp, ks,
                                     dropout)
            self.ctx = None
        else:
            self.phys = DecompFormer(n_phys_in, 2 * out_ch, d_phys, phys_layers, heads, decomp, ks, dropout)
            n_ctx_in = in_ch + (3 if ctx_feed == "phys" else 1) * out_ch   # 14 通道 [+ m_phys + δ] + 调和距离
            self.ctx = DecompFormer(n_ctx_in, 2 * out_ch, d_ctx, ctx_layers, heads, False, dropout=dropout)
        hk = dict(head_kw or {})
        self.head = STKFHead(out_ch, use_kf=use_kf, **hk)
        C = out_ch
        if prior == "harm":
            self.a_d0_raw = nn.Parameter(torch.full((C,), math.log(alpha_d0)))
            self.c_d0_raw = nn.Parameter(torch.full((C,), math.log(ctx_d0)))
            self.a_g_raw = nn.Parameter(torch.full((C,), _softplus_inv(max(gamma_init - 1.0, 1e-3))))
            self.c_g_raw = nn.Parameter(torch.full((C,), _softplus_inv(max(gamma_init - 1.0, 1e-3))))
        else:
            self.gate_k_raw = nn.Parameter(torch.full((C,), math.log(10.0)))
            self.gate_c = nn.Parameter(torch.full((C,), 0.35))
        if r_cali:
            # R_t = R·exp(β1·relu(CALI − c0) + β2·|∇CALI|)，β ≥ 0，初值 ≈ 0（与 v6b 相同）
            self.cali_b_raw = nn.Parameter(torch.full((2, C), -4.0))
            self.cali_c0 = nn.Parameter(torch.full((C,), 1.0))
        self.aux = None

    # ---- 门控参数
    def gate_alpha(self, d):
        return rational_gate(d, self.a_d0_raw.exp(), 1.0 + F.softplus(self.a_g_raw))

    def gate_ctx(self, d):
        return rational_gate(d, self.c_d0_raw.exp(), 1.0 + F.softplus(self.c_g_raw))

    @staticmethod
    def phys_features(xd: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """xd (B,L,5) 去噪输入，v (B,L,1)。ΔlogR、一阶/二阶中心差分（三点均有效才保留）。"""
        dlr = xd[..., 3:4] - xd[..., 4:5]
        xp = F.pad(xd.transpose(1, 2), (1, 1), mode="replicate").transpose(1, 2)
        vp = F.pad(v.transpose(1, 2), (1, 1)).transpose(1, 2)
        ok = vp[:, :-2] * v * vp[:, 2:]
        g1 = 0.5 * (xp[:, 2:] - xp[:, :-2]) * ok
        g2 = (xp[:, 2:] - 2 * xd + xp[:, :-2]) * ok
        return torch.cat([xd, dlr * v, g1, g2, v], -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C = self.out_ch
        x = x.clone()
        v = x[..., 5:6]
        if self.denoise is not None:
            x[..., :5] = self.denoise(x[..., :5], v)
        feats = self.phys_features(x[..., :5].float(), v.float()).to(x.dtype)
        y_obs, obs = x[..., 6:8].float(), x[..., 8:10].float()
        if self.anchor == "y":
            by, ob_c = clean_anchor_bridge(y_obs, obs, self.head)
            x = torch.cat([x[..., :10], by.to(x.dtype), x[..., 12:]], -1)   # 非原位：x[..., :5] 已被 feats 引用
        dh = harmonic_dist(obs)
        has = (obs.sum(1, keepdim=True) > 0).float()
        dfeat = torch.log1p(dh.clamp(max=4096)) / math.log1p(100.0)
        if self.arch == "single":
            po = self.phys(torch.cat([feats, x[..., 6:], dfeat.to(x.dtype)], -1))
            m_phys, logvar = po[..., :C].float(), po[..., C:2 * C].float() + self.logvar_init
            phi_t, dctx = po[..., 2 * C:3 * C].float(), torch.zeros_like(m_phys)
        else:
            po = self.phys(feats)
            m_phys, logvar = po[..., :C].float(), po[..., C:2 * C].float() + self.logvar_init
            mp_in = m_phys.detach() if self.phys_detach_ctx else m_phys
            if self.ctx_feed == "phys":
                dl = (y_obs - mp_in) * obs
                cin = torch.cat([x, mp_in.to(x.dtype), dl.to(x.dtype), dfeat.to(x.dtype)], -1)
            else:
                cin = torch.cat([x, dfeat.to(x.dtype)], -1)
            co = self.ctx(cin)
            dctx, phi_t = co[..., :C].float(), co[..., C:2 * C].float()
        if self.prior == "harm":
            g_ctx = self.gate_ctx(dh)
            if not self.ctx_s7:
                g_ctx = g_ctx * has
            if self.anchor == "y":
                m = harm_anchor_prior(m_phys, by, ob_c, obs, self.gate_alpha) + g_ctx * dctx
            else:
                bm = bridge_interp(m_phys, obs)
                m = bm + self.gate_alpha(dh) * (m_phys - bm) + g_ctx * dctx
                m = torch.where(has > 0, m, m_phys + g_ctx * dctx)
        else:
            br, dist = x[..., 10:12].float(), x[..., 12:14].float()
            g = torch.sigmoid(self.gate_k_raw.exp() * (dist - self.gate_c))
            m = br + g * (m_phys - br + dctx)
        r_scale = None
        if self.r_cali:
            r_scale = cali_r_scale(x, self.cali_b_raw, self.cali_c0)
        self.aux = (m_phys, logvar)
        self._obs = obs
        self._m_prior = m
        return self.head(m, logvar, y_obs, obs, phi_t if self.adaptive_phi else None, r_scale=r_scale)

    def aux_loss(self, y: torch.Tensor, lm: torch.Tensor) -> torch.Tensor:
        """f_phys 全点稠密监督（所有有效目标点 = 已测 ∪ 被遮挡；f_phys 不看目标值，零泄漏）：
        w_nll·高斯 NLL + w_dense·MSE + w_grad·|∇m − ∇y|₁。y 为干净真值（训练尖峰只污染输入）。"""
        m, lv = self.aux
        dense = lm if self.arch == "single" else ((self._obs + lm) > 0).float()
        lv = lv.clamp(-12, 6)
        r2 = (y - m) ** 2
        nll = 0.5 * (lv + r2 / lv.exp())
        n = dense.sum(1)
        has = n > 0
        wmean = lambda t, w: ((t * w).sum(1)[has] / w.sum(1)[has].clamp_min(1)).mean()
        out = self.w_nll * wmean(nll, dense) + self.w_dense * wmean(r2, dense)
        if self.w_grad > 0:
            gm = m[:, 1:] - m[:, :-1]
            gy = y[:, 1:] - y[:, :-1]
            gw = dense[:, 1:] * dense[:, :-1]
            hg = gw.sum(1) > 0
            out = out + self.w_grad * (((gm - gy).abs() * gw).sum(1)[hg] / gw.sum(1)[hg]).mean()
        return out
