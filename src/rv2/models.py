"""模型库：测井曲线逐点重构（缺失段填补 + 跨曲线预测）。

统一接口：``build_model(name, in_ch=10, out_ch=2, d_model=128, **kw)``，
``forward(x: (B, L, in_ch)) -> (B, L, out_ch)``，L 任意（≤2048 已验证）。

输入通道约定（in_ch=10，SAITS/BRITS 适配依赖此顺序）：
    0:5  标准化输入曲线 GR, NPHI, CALI, LOG_RDEP, LOG_RMED（缺失为 0）
    5    输入有效标记（1 = 5 条输入全有效）
    6:8  已观测目标值 RHOB, DTC（标准化值 × 观测掩码）
    8:10 观测掩码 RHOB, DTC（1 = 该点目标已观测）
输出通道：RHOB, DTC 标准化预测。

模型名：bigru, bilstm, unet1d, transformer, autoformer, stkf_autoformer, saits, brits。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IDX_X = slice(0, 5)
IDX_VALID = 5
IDX_YOBS = slice(6, 8)
IDX_YMASK = slice(8, 10)


def count_params(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 8192):
        super().__init__()
        pos = torch.arange(max_len).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)].to(x.dtype)


class LinearPosEmbedding(nn.Module):
    """线性嵌入 + 正弦位置编码。"""

    def __init__(self, in_ch: int, d_model: int, dropout: float = 0.05):
        super().__init__()
        self.proj = nn.Linear(in_ch, d_model)
        self.pe = SinusoidalPE(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.pe(self.proj(x)))


# ---------------------------------------------------------------- RNN

class BiRNN(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, d_model: int, cell: str = "gru", num_layers: int = 2,
                 dropout: float = 0.05):
        super().__init__()
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(in_ch, d_model, num_layers=num_layers, batch_first=True, bidirectional=True,
                       dropout=dropout)
        self.head = nn.Linear(2 * d_model, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(x)
        return self.head(h)


# ---------------------------------------------------------------- U-Net

def _conv_block(cin: int, cout: int, k: int = 5, groups: int = 8) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(cin, cout, k, padding=k // 2), nn.GroupNorm(groups, cout), nn.GELU(),
        nn.Conv1d(cout, cout, k, padding=k // 2), nn.GroupNorm(groups, cout), nn.GELU(),
    )


class UNet1D(nn.Module):
    """4 级 1D U-Net（conv-GN-GELU，kernel 5；3 次下采样）。L 不能被 8 整除时右侧零填充再裁回。

    用 GroupNorm 而非 BatchNorm：窗口内掩码比例差异大，BN 的 batch 统计在训练/推理间不稳定。
    """

    def __init__(self, in_ch: int, out_ch: int, d_model: int = 128, levels: int = 4, k: int = 5):
        super().__init__()
        base = max(d_model // 4, 8)
        chs = [base * 2 ** i for i in range(levels)]
        self.down_factor = 2 ** (levels - 1)
        self.enc = nn.ModuleList()
        cin = in_ch
        for c in chs:
            self.enc.append(_conv_block(cin, c, k))
            cin = c
        self.pool = nn.MaxPool1d(2)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(levels - 1, 0, -1):
            self.up.append(nn.ConvTranspose1d(chs[i], chs[i - 1], 2, stride=2))
            self.dec.append(_conv_block(2 * chs[i - 1], chs[i - 1], k))
        self.head = nn.Conv1d(chs[0], out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.size(1)
        pad = (-L) % self.down_factor
        h = F.pad(x.transpose(1, 2), (0, pad))
        skips = []
        for i, blk in enumerate(self.enc):
            h = blk(h)
            if i < len(self.enc) - 1:
                skips.append(h)
                h = self.pool(h)
        for up, dec in zip(self.up, self.dec):
            h = dec(torch.cat([up(h), skips.pop()], dim=1))
        return self.head(h)[:, :, :L].transpose(1, 2)


# ---------------------------------------------------------------- Transformer

class TransformerModel(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 3,
                 dropout: float = 0.05):
        super().__init__()
        self.emb = LinearPosEmbedding(in_ch, d_model, dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        self.head = nn.Linear(d_model, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.enc(self.emb(x)))


# ---------------------------------------------------------------- Autoformer encoder
# 按 thuml/Autoformer 官方 layers/AutoCorrelation.py 与 layers/Autoformer_EncDec.py 移植。
# 差异：(1) irfft 显式传 n=L，官方默认 n=2*(L//2) 在 L 为奇数时与 values 长度不一致；
#       (2) FFT 与时延聚合强制 float32（AMP 下 cuFFT 半精度只支持 2 的幂长度）；
#       (3) 推理分支的 init_index 用输入所在 device 而非写死 .cuda()。

class AutoCorrelation(nn.Module):
    def __init__(self, factor: int = 1, attention_dropout: float = 0.05):
        super().__init__()
        self.factor = factor
        self.dropout = nn.Dropout(attention_dropout)  # 官方定义但未使用，保留以对齐

    def time_delay_agg_training(self, values: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
        head, channel, length = values.shape[1], values.shape[2], values.shape[3]
        top_k = int(self.factor * math.log(length))
        mean_value = torch.mean(torch.mean(corr, dim=1), dim=1)  # (B, L)
        index = torch.topk(torch.mean(mean_value, dim=0), top_k, dim=-1)[1]
        weights = torch.stack([mean_value[:, index[i]] for i in range(top_k)], dim=-1)
        tmp_corr = torch.softmax(weights, dim=-1)
        delays_agg = torch.zeros_like(values)
        for i in range(top_k):
            pattern = torch.roll(values, -int(index[i]), -1)
            delays_agg = delays_agg + pattern * tmp_corr[:, i].view(-1, 1, 1, 1)
        return delays_agg

    def time_delay_agg_inference(self, values: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
        batch, head, channel, length = values.shape
        init_index = torch.arange(length, device=values.device).view(1, 1, 1, -1).expand(batch, head, channel, -1)
        top_k = int(self.factor * math.log(length))
        mean_value = torch.mean(torch.mean(corr, dim=1), dim=1)
        weights, delay = torch.topk(mean_value, top_k, dim=-1)
        tmp_corr = torch.softmax(weights, dim=-1)
        tmp_values = values.repeat(1, 1, 1, 2)
        delays_agg = torch.zeros_like(values)
        for i in range(top_k):
            tmp_delay = init_index + delay[:, i].view(-1, 1, 1, 1)
            pattern = torch.gather(tmp_values, dim=-1, index=tmp_delay)
            delays_agg = delays_agg + pattern * tmp_corr[:, i].view(-1, 1, 1, 1)
        return delays_agg

    def forward(self, queries, keys, values):
        B, L, H, E = queries.shape
        with torch.autocast(device_type=queries.device.type, enabled=False):
            q = queries.float().permute(0, 2, 3, 1).contiguous()
            k = keys.float().permute(0, 2, 3, 1).contiguous()
            v = values.float().permute(0, 2, 3, 1).contiguous()
            res = torch.fft.rfft(q, dim=-1) * torch.conj(torch.fft.rfft(k, dim=-1))
            corr = torch.fft.irfft(res, n=L, dim=-1)
            if self.training:
                V = self.time_delay_agg_training(v, corr)
            else:
                V = self.time_delay_agg_inference(v, corr)
        return V.permute(0, 3, 1, 2).contiguous().to(queries.dtype)


class AutoCorrelationLayer(nn.Module):
    def __init__(self, correlation: AutoCorrelation, d_model: int, n_heads: int):
        super().__init__()
        d_keys = d_model // n_heads
        self.inner_correlation = correlation
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        H = self.n_heads
        q = self.query_projection(x).view(B, L, H, -1)
        k = self.key_projection(x).view(B, L, H, -1)
        v = self.value_projection(x).view(B, L, H, -1)
        out = self.inner_correlation(q, k, v).view(B, L, -1)
        return self.out_projection(out)


class MovingAvg(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = (self.kernel_size - 1) // 2
        front = x[:, 0:1, :].repeat(1, n, 1)
        end = x[:, -1:, :].repeat(1, n, 1)
        x = torch.cat([front, x, end], dim=1)
        return self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)


class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size)

    def forward(self, x: torch.Tensor):
        mean = self.moving_avg(x)
        return x - mean, mean


class MyLayernorm(nn.Module):
    """官方 my_Layernorm：LayerNorm 后减去沿时间的均值（季节分量专用）。"""

    def __init__(self, channels: int):
        super().__init__()
        self.layernorm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_hat = self.layernorm(x)
        return x_hat - torch.mean(x_hat, dim=1, keepdim=True)


class FullAttentionLayer(nn.Module):
    """标准多头自注意力（替换 AutoCorrelation 的消融/改进选项）。"""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mha(x, x, x, need_weights=False)[0]


class AutoformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int | None = None, moving_avg: int = 25,
                 dropout: float = 0.05, factor: int = 1, activation: str = "gelu", attn: str = "autocorr"):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = (AutoCorrelationLayer(AutoCorrelation(factor, dropout), d_model, n_heads) if attn == "autocorr"
                          else FullAttentionLayer(d_model, n_heads, dropout))
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1, bias=False)
        self.decomp1 = SeriesDecomp(moving_avg)
        self.decomp2 = SeriesDecomp(moving_avg)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x: torch.Tensor, return_trend: bool = False):
        x = x + self.dropout(self.attention(x))
        x, t1 = self.decomp1(x)
        y = self.dropout(self.activation(self.conv1(x.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        res, t2 = self.decomp2(x + y)
        return (res, t1 + t2) if return_trend else res


class AutoformerEncoder(nn.Module):
    """官方 Autoformer encoder；trend_path=True 时为本文的“趋势保持”改进：

    官方 encoder 每层用滑动平均分解后只把季节项往下传，最后 my_Layernorm 还减去序列均值，
    因此测井的低频成分（压实趋势、岩性基线）在 encoder 输出中被丢弃——这对“预测目标曲线绝对值”的重构任务是致命的。
    改进：仿照 Autoformer decoder 的趋势累加，把输入嵌入的初始趋势和每层两次分解得到的趋势（经 kernel=3 卷积投影）
    累加，与季节项输出相加。
    """

    def __init__(self, d_model: int = 128, n_heads: int = 4, n_layers: int = 3, moving_avg: int = 25,
                 dropout: float = 0.05, factor: int = 1, d_ff: int | None = None, trend_path: bool = False,
                 attn: str = "autocorr"):
        super().__init__()
        self.layers = nn.ModuleList([
            AutoformerEncoderLayer(d_model, n_heads, d_ff, moving_avg, dropout, factor, attn=attn) for _ in range(n_layers)
        ])
        self.norm = MyLayernorm(d_model)
        self.trend_path = trend_path
        if trend_path:
            self.decomp0 = SeriesDecomp(moving_avg)
            self.trend_proj = nn.ModuleList([
                nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, padding_mode="replicate", bias=False)
                for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.trend_path:
            for layer in self.layers:
                x = layer(x)
            return self.norm(x)
        x, trend = self.decomp0(x)
        for layer, proj in zip(self.layers, self.trend_proj):
            x, t = layer(x, return_trend=True)
            trend = trend + proj(t.transpose(1, 2)).transpose(1, 2)
        return self.norm(x) + trend


class AutoformerModel(nn.Module):
    """线性嵌入 + 正弦位置编码 → Autoformer encoder → 线性头（官方 embedding 为 TokenEmbedding 卷积，此处按任务约定换线性）。"""

    def __init__(self, in_ch: int, out_ch: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 3,
                 moving_avg: int = 25, dropout: float = 0.05, factor: int = 1, trend_path: bool = False):
        super().__init__()
        self.emb = LinearPosEmbedding(in_ch, d_model, dropout)
        self.encoder = AutoformerEncoder(d_model, n_heads, n_layers, moving_avg, dropout, factor, trend_path=trend_path)
        self.head = nn.Linear(d_model, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(self.emb(x)))


# ---------------------------------------------------------------- ST-KF

class SoftThreshold(nn.Module):
    """S_tau(h) = sign(h)·max(|h|-tau, 0)，tau = softplus(raw)+1e-8 逐通道可学习。"""

    def __init__(self, dim: int, tau_init: float = -2.0):
        super().__init__()
        self.raw_tau = nn.Parameter(torch.full((dim,), float(tau_init)))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        tau = F.softplus(self.raw_tau) + 1e-8
        return torch.sign(h) * torch.relu(torch.abs(h) - tau)


class KalmanFilter1D(nn.Module):
    """潜空间逐通道一维卡尔曼滤波（随机游走状态模型），沿序列维 (dim=1) 递推。

    递推定义（x0=z0, p0=1；t=1..L-1）：p=p+q; k=p/(p+r); x=x+k(z-x); p=(1-k)p。
    q, r = softplus(raw)+1e-8，逐通道可学习。

    关键事实：方差/增益序列 p_t, k_t 只依赖 (q, r, t)，与观测 z 无关，于是
      1) 增益用 Riccati 方程的 Möbius 闭式解一次性算出（float64，可微）；
      2) 状态递推 x_t = (1-k_t) x_{t-1} + k_t z_t 是线性时变一阶递推，用分块并行扫描精确求解
         （块内下三角衰减矩阵，块间串行传递 carry，块数 = L/chunk）。
    kf_mode:
      "recursive"（默认）：上述精确递推，结果与逐步循环一致（单测对齐到 1e-5）；
      "loop"：逐步 Python 循环参考实现（慢，仅供核对）；
      "steady"：从 t=1 起用稳态增益 k_inf 的一阶 IIR 近似。
    bidirectional=True：前向滤波与反向滤波（翻转序列）结果取平均，消除单向滤波的深度滞后。
    """

    def __init__(self, dim: int, q_init: float = 1e-3, r_init: float = 1e-2, p0: float = 1.0,
                 kf_mode: str = "recursive", bidirectional: bool = False, chunk: int = 64):
        super().__init__()
        if kf_mode not in ("recursive", "loop", "steady"):
            raise ValueError(f"unknown kf_mode {kf_mode!r}")
        self.raw_q = nn.Parameter(torch.full((dim,), float(q_init)))
        self.raw_r = nn.Parameter(torch.full((dim,), float(r_init)))
        self.p0 = float(p0)
        self.kf_mode = kf_mode
        self.bidirectional = bidirectional
        self.chunk = chunk

    def qr(self):
        return F.softplus(self.raw_q) + 1e-8, F.softplus(self.raw_r) + 1e-8

    def prior_var(self, L: int) -> torch.Tensor:
        """返回 (L, d) float64 先验方差 P_t（= 递推中 p+q 之后的 p）；t=0 位置为占位（x0=z0 与之无关）。

        Riccati 映射 P_{t+1} = q + P_t r/(P_t+r) 是 Möbius 变换，不动点 P± = (q ± sqrt(q²+4qr))/2，
        W_t = (P_t-P+)/(P_t-P-) = W_1 κ^{t-1}，κ = (P-+r)/(P++r) ∈ (0,1)，P_1 = p0+q。
        """
        q, r = (v.double() for v in self.qr())
        s = torch.sqrt(q * q + 4 * q * r)
        p_pos = (q + s) / 2          # 稳定不动点（稳态先验方差）
        if self.kf_mode == "steady":
            return p_pos.expand(L, -1)
        p_neg = (q - s) / 2          # 另一不动点（<0）
        log_kappa = torch.log(p_neg + r) - torch.log(p_pos + r)
        P1 = self.p0 + q
        W1 = (P1 - p_pos) / (P1 - p_neg)
        t = torch.arange(L, device=q.device, dtype=q.dtype).unsqueeze(1)
        W = W1 * torch.exp((t - 1).clamp_min(0) * log_kappa)
        return (p_pos - p_neg * W) / (1 - W)

    def gains(self, L: int) -> torch.Tensor:
        P = self.prior_var(L)
        return P / (P + self.qr()[1].double())

    def _filter_loop(self, z: torch.Tensor) -> torch.Tensor:
        q, r = (v.to(z.dtype) for v in self.qr())
        x = z[:, 0]
        p = torch.full_like(x, self.p0)
        out = [x]
        for i in range(1, z.size(1)):
            p = p + q
            k = p / (p + r)
            x = x + k * (z[:, i] - x)
            p = (1 - k) * p
            out.append(x)
        return torch.stack(out, dim=1)

    def _filter_scan(self, z: torch.Tensor) -> torch.Tensor:
        B, L, d = z.shape
        C = min(self.chunk, L)
        nC = -(-L // C)
        Lp = nC * C
        r64 = self.qr()[1].double()
        P = self.prior_var(Lp)
        k64 = P / (P + r64)
        log_a64 = torch.log(r64) - torch.log(P + r64)                     # log(1-k)，避免 1-k 相消
        k = k64.float().view(nC, C, d)
        cum = log_a64.float().view(nC, C, d).cumsum(dim=1)                # (nC, C, d)
        diff = cum.unsqueeze(2) - cum.unsqueeze(1)                        # [c, j, i, d] = cum_j - cum_i
        tri = torch.ones(C, C, dtype=torch.bool, device=z.device).tril().view(1, C, C, 1)
        M = torch.exp(diff.masked_fill(~tri, float("-inf")))
        zf = F.pad(z.float(), (0, 0, 0, Lp - L)).view(B, nC, C, d)
        local = torch.einsum("cjid,bcid->bcjd", M, k.unsqueeze(0) * zf)  # 零初值下的块内响应
        decay = torch.exp(cum)                                            # 块起点 carry 的衰减
        carry = zf[:, 0, 0]                                               # x_{-1}:=z0 ⇒ x0=z0
        carries = []
        for c in range(nC):
            carries.append(carry)
            carry = decay[c, -1] * carry + local[:, c, -1]
        carries = torch.stack(carries, dim=1)                             # (B, nC, d)
        x = decay.unsqueeze(0) * carries.unsqueeze(2) + local
        return x.reshape(B, Lp, d)[:, :L].to(z.dtype)

    def _filter(self, z: torch.Tensor) -> torch.Tensor:
        if self.kf_mode == "loop":
            return self._filter_loop(z)
        with torch.autocast(device_type=z.device.type, enabled=False):
            return self._filter_scan(z)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        xf = self._filter(z)
        if not self.bidirectional:
            return xf
        xb = self._filter(z.flip(1)).flip(1)
        return 0.5 * (xf + xb)


class STKFAutoformer(nn.Module):
    """论文原方法：embedding → Autoformer encoder → [软阈值] → [卡尔曼滤波] → LayerNorm → MLP(GELU, 2d)
    → 与 encoder 输出残差相加 → 线性头。

    消融：use_st / use_kf 关掉对应模块（恒等）；两者都 False 即 “Autoformer + 残差 MLP”。
    kf_bidirectional=True 为改进项（前向+反向滤波取平均）。
    """

    def __init__(self, in_ch: int, out_ch: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 3,
                 moving_avg: int = 25, dropout: float = 0.05, factor: int = 1,
                 use_st: bool = True, use_kf: bool = True, kf_bidirectional: bool = False,
                 kf_mode: str = "recursive", tau_init: float = -2.0, q_init: float = 1e-3, r_init: float = 1e-2,
                 trend_path: bool = True, attn: str = "autocorr"):
        super().__init__()
        self.emb = LinearPosEmbedding(in_ch, d_model, dropout)
        self.encoder = AutoformerEncoder(d_model, n_heads, n_layers, moving_avg, dropout, factor, trend_path=trend_path,
                                         attn=attn)
        self.st = SoftThreshold(d_model, tau_init) if use_st else nn.Identity()
        self.kf = (KalmanFilter1D(d_model, q_init, r_init, kf_mode=kf_mode, bidirectional=kf_bidirectional)
                   if use_kf else nn.Identity())
        self.norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model))
        self.head = nn.Linear(d_model, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.emb(x))
        z = self.mlp(self.norm(self.kf(self.st(h))))
        return self.head(h + z)


# ---------------------------------------------------------------- PyPOTS 适配

def _pypots_inputs(x: torch.Tensor):
    """(B,L,10) → PyPOTS 的 X (B,L,7) 与 missing_mask (B,L,7)：[5 输入, RHOB, DTC]。"""
    valid = x[..., IDX_VALID:IDX_VALID + 1]
    ymask = x[..., IDX_YMASK]
    mask = torch.cat([valid.expand(-1, -1, 5), ymask], dim=-1)
    X = torch.cat([x[..., IDX_X], x[..., IDX_YOBS]], dim=-1) * mask
    return X, mask


class SAITSAdapter(nn.Module):
    """SAITS 骨干：``pypots.nn.modules.saits.BackboneSAITS``（PyPOTS 1.5）。

    签名：BackboneSAITS(n_steps, n_features, n_layers, d_model, n_heads, d_k, d_v, d_ffn, dropout, attn_dropout)
          .forward(X, missing_mask, attn_mask=None) -> (X_tilde_1, X_tilde_2, X_tilde_3, attn1, attn2, combining_weights)

    适配：7 特征 [5 输入, RHOB, DTC]；missing_mask = [输入有效×5, RHOB 观测掩码, DTC 观测掩码]。
    输出取官方 imputation = mask·X + (1-mask)·X_tilde_3 的最后两通道（output="reconstruction" 时取 X_tilde_3）。
    attn_mask 同 PyPOTS _SAITS：训练与推理都用对角掩码（diagonal_attention_mask=True 的默认行为）。

    与官方训练协议的差异：
      - 官方 loss = ORT（X̃1/X̃2/X̃3 在观测点上的重构）+ MIT（人为遮挡点上的插补）；这里只取前向结果，
        训练 loss 由外部统一 masked MSE 负责（等价于只保留 MIT 项，且只作用于目标通道）。
      - 骨干的 weight_combine 层输入维度依赖 n_steps（注意力权重行长度），SAITS 只能处理固定长度：
        L<n_steps 时右侧零填充（mask=0）并在 attn_mask 中屏蔽填充的 key，再裁回；
        L>n_steps 时按 n_steps 窗口、步长 n_steps/2 滑窗推理，重叠区取平均。
    """

    def __init__(self, in_ch: int = 10, out_ch: int = 2, d_model: int = 128, n_layers: int = 2, n_heads: int = 4,
                 d_ffn: int = 256, dropout: float = 0.1, attn_dropout: float = 0.0, n_steps: int = 1024,
                 output: str = "imputation"):
        super().__init__()
        from pypots.nn.modules.saits import BackboneSAITS
        assert in_ch >= 10 and out_ch == 2, "SAITS 适配依赖 10 通道输入约定"
        self.n_steps = n_steps
        self.output = output
        dk = d_model // n_heads
        self.backbone = BackboneSAITS(n_steps, 7, n_layers, d_model, n_heads, dk, dk, d_ffn, dropout, attn_dropout)

    def _forward_fixed(self, X, mask):
        B, L, _ = X.shape
        N = self.n_steps
        pad = N - L
        key_ok = torch.ones(B, N, device=X.device)
        if pad:
            X = F.pad(X, (0, 0, 0, pad))
            mask = F.pad(mask, (0, 0, 0, pad))
            key_ok[:, L:] = 0
        attn_mask = (1 - torch.eye(N, device=X.device)).unsqueeze(0) * key_ok.unsqueeze(1)
        out = self.backbone(X, mask, attn_mask)
        rec = out[2]
        y = rec if self.output == "reconstruction" else mask * X + (1 - mask) * rec
        return y[:, :L, 5:7]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        X, mask = _pypots_inputs(x)
        L, N = X.size(1), self.n_steps
        if L <= N:
            return self._forward_fixed(X, mask)
        stride = N // 2
        starts = list(range(0, L - N + 1, stride))
        if starts[-1] != L - N:
            starts.append(L - N)
        acc = X.new_zeros(X.size(0), L, 2)
        cnt = X.new_zeros(1, L, 1)
        for s in starts:
            acc[:, s:s + N] += self._forward_fixed(X[:, s:s + N], mask[:, s:s + N])
            cnt[:, s:s + N] += 1
        return acc / cnt


class _ZeroLoss(nn.Module):
    """替换 BackboneRITS 每步内部的 training_loss（外部统一 loss，不需要内部重构损失，省掉 3L 次计算）。"""

    def forward(self, *args, **kwargs):
        return 0.0


def _deltas(mask: torch.Tensor) -> torch.Tensor:
    """PyPOTS parse_delta 的向量化等价：d_0=0，d_t = 1 + (1-m_{t-1})·d_{t-1}（单位：采样步）。"""
    B, L, F_ = mask.shape
    t = torch.arange(L, device=mask.device, dtype=mask.dtype).view(1, L, 1)
    obs_idx = torch.where(mask > 0, t, torch.zeros_like(t)).cummax(dim=1).values  # 最近观测位置（含当前）
    prev = F.pad(obs_idx, (0, 0, 1, 0))[:, :L]                                     # t-1 及之前最近观测
    return t - prev


class BRITSAdapter(nn.Module):
    """BRITS 骨干：``pypots.nn.modules.brits.BackboneBRITS``（PyPOTS 1.5）。

    签名：BackboneBRITS(n_steps, n_features, rnn_hidden_size, training_loss=MAE())
          .forward(inputs: dict) -> (imputed_data, f_reconstruction, b_reconstruction,
                                     f_hidden_states, b_hidden_states, consistency_loss, reconstruction_loss)
          inputs = {"forward": {"X", "missing_mask", "deltas"}, "backward": {同上，时间翻转}}

    适配：7 特征同 SAITS；deltas 按 PyPOTS parse_delta 定义向量化计算（反向用翻转后的掩码重算）。
    RITS 循环长度取 backbone.n_steps，参数与 n_steps 无关，故每次 forward 前设为当前 L，支持任意长度。
    输出取官方 imputed_data（前后向 imputation 平均）的最后两通道（output="reconstruction" 时取前后向 reconstruction 平均）。

    与官方训练协议的差异：官方 loss = 每步 hist/feat/combined 三项重构损失 + 前后向一致性损失 ×0.1；
    这里把内部 training_loss 换成零（不计算），训练 loss 由外部统一 masked MSE 负责。
    RITS 为逐步 LSTMCell 循环（L 步 × 2 方向），速度远慢于其他模型。
    """

    def __init__(self, in_ch: int = 10, out_ch: int = 2, d_model: int = 128, rnn_hidden_size: int | None = None,
                 output: str = "imputation"):
        super().__init__()
        from pypots.nn.modules.brits import BackboneBRITS
        assert in_ch >= 10 and out_ch == 2, "BRITS 适配依赖 10 通道输入约定"
        self.output = output
        self.backbone = BackboneBRITS(1024, 7, rnn_hidden_size or d_model)
        self.backbone.rits_f.training_loss = _ZeroLoss()
        self.backbone.rits_b.training_loss = _ZeroLoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        X, mask = _pypots_inputs(x)
        L = X.size(1)
        self.backbone.n_steps = self.backbone.rits_f.n_steps = self.backbone.rits_b.n_steps = L
        Xb, mb = X.flip(1), mask.flip(1)
        inputs = {
            "forward": {"X": X, "missing_mask": mask, "deltas": _deltas(mask)},
            "backward": {"X": Xb, "missing_mask": mb, "deltas": _deltas(mb)},
        }
        out = self.backbone(inputs)
        y = (out[1] + out[2]) / 2 if self.output == "reconstruction" else out[0]
        return y[..., 5:7]


# ---------------------------------------------------------------- 工厂

MODEL_NAMES = ("bigru", "bilstm", "unet1d", "transformer", "autoformer", "stkf_autoformer", "saits", "brits")


def build_model(name: str, in_ch: int = 10, out_ch: int = 2, d_model: int = 128, **kw) -> nn.Module:
    if name == "bigru":
        return BiRNN(in_ch, out_ch, d_model, "gru", **kw)
    if name == "bilstm":
        return BiRNN(in_ch, out_ch, d_model, "lstm", **kw)
    if name == "unet1d":
        return UNet1D(in_ch, out_ch, d_model, **kw)
    if name == "transformer":
        return TransformerModel(in_ch, out_ch, d_model, **kw)
    if name == "autoformer":
        return AutoformerModel(in_ch, out_ch, d_model, **kw)
    if name == "stkf_autoformer":
        return STKFAutoformer(in_ch, out_ch, d_model, **kw)
    if name == "saits":
        return SAITSAdapter(in_ch, out_ch, d_model, **kw)
    if name == "brits":
        return BRITSAdapter(in_ch, out_ch, d_model, **kw)
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


# ---------------------------------------------------------------- ST-KF 融合网络（v2 方法）

def _softplus_inv(v: float) -> float:
    return math.log(math.expm1(v))


def _win_bridge(y: torch.Tensor, ob: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """窗口内已测点线性桥（单侧常数外推，无锚点为 0），返回 (br, 是否双侧)。y/ob 为 (B,L,C)。"""
    B, L, C = y.shape
    yc = y * ob
    pos = torch.arange(L, device=y.device)[None, :, None].expand(B, L, C)
    prev = torch.where(ob > 0, pos, torch.full_like(pos, -1)).cummax(1).values
    nxt = torch.where(ob > 0, pos, torch.full_like(pos, L)).flip(1).cummin(1).values.flip(1)
    hp, hn = prev >= 0, nxt < L
    vp = torch.gather(yc, 1, prev.clamp(0, L - 1))
    vn = torch.gather(yc, 1, nxt.clamp(0, L - 1))
    w = (pos - prev).float() / (nxt - prev).clamp_min(1).float()
    br = torch.where(hp & hn, vp + w * (vn - vp), torch.where(hp, vp, torch.where(hn, vn, torch.zeros_like(vp))))
    return br, hp & hn


class STKFNet(nn.Module):
    """骨干网络输出逐点预测 m 与不确定度 logσ²，再经 ST-KF 头（软阈值稀疏离群 + 卡尔曼状态空间平滑）
    与已测目标值融合。forward 返回融合结果 (B,L,2)；self.aux 保存 (m, logvar) 供辅助 NLL 损失。

    kw：backbone ∈ {transformer, bigru, autoformer, stkf_autoformer}，backbone_kw（dict），use_st、use_kf、iters。
    输入通道约定：6:8 为已观测目标值（标准化，缺失为 0），8:10 为观测掩码。
    """

    def __init__(self, in_ch: int, out_ch: int = 2, d_model: int = 128, backbone: str = "transformer",
                 backbone_kw: dict | None = None, use_st: bool = True, use_kf: bool = True, iters: int = 3,
                 logvar_init: float = -2.0, adaptive_phi: bool = False, input_st: bool = False, st_k: int = 9,
                 st_mode: str = "plain", input_wst: bool = False, wst_levels: int = 3, head_kw: dict | None = None,
                 m_bridge: bool = False, aux_all: bool = False, gate_cmin: float | None = None,
                 gate_kmin: float | None = None, br_clean: bool = False, wst_kind: str = "haar",
                 x_despike: bool = False, harm_prior: bool = False, alpha_d0: float = 2.0, gamma_init: float = 2.0,
                 r_cali: bool = False, gate_c_fixed: list | None = None, despike_kw: dict | None = None):
        super().__init__()
        from .stkf_head import STKFHead
        self.adaptive_phi = adaptive_phi
        self.input_st, self.st_k = input_st, st_k
        if input_st:
            self.in_lam_raw = nn.Parameter(torch.full((out_ch,), math.log(1.0)))
        k = 3 if adaptive_phi else 2
        self.backbone = build_model(backbone, in_ch=in_ch, out_ch=k * out_ch, d_model=d_model, **(backbone_kw or {}))
        self.head = STKFHead(out_ch, iters=iters, use_st=use_st, use_kf=use_kf, st_mode=st_mode, **(head_kw or {}))
        # v6 插值先验残差参数化：m = br + g(dist)·Δ，g = sigmoid(k(dist − c))。
        # 单点/极短缺口处 g≈0，m 退化为两端实测的线性桥（RTS 严格退化为线性插值，再由 Δ 小幅修正）；
        # 长缺口/整井缺失 g→1，保留骨干的非线性预测。k、c 可学习，初值使 1 点缺口 g≈0.12、20 点缺口 g≈0.96。
        self.m_bridge, self.aux_all = m_bridge, aux_all
        # v6 批2：gate_cmin / gate_kmin 给门控中心与陡度加下界（c = c_min + softplus(·)，k = k_min + softplus(·)），
        # 防止训练把 c 推到 0 以下（g(0)≈0.55、g(1点)≈0.8，极短缺口不再退化为线性桥）；初值仍为 c=0.35、k=10。
        # br_clean：用 Hampel-ST 识别的已测尖峰清洗后重算插值先验 br，阻止锚点尖峰经 br 进入缺口。
        self.gate_cmin, self.gate_kmin, self.br_clean = gate_cmin, gate_kmin, br_clean
        if m_bridge:
            if gate_kmin is None:
                self.gate_k_raw = nn.Parameter(torch.full((out_ch,), math.log(10.0)))
            else:
                self.gate_k_raw = nn.Parameter(torch.full((out_ch,), _softplus_inv(10.0 - gate_kmin)))
            if gate_cmin is None:
                self.gate_c = nn.Parameter(torch.full((out_ch,), 0.35))
            else:
                self.gate_c_raw = nn.Parameter(torch.full((out_ch,), _softplus_inv(0.35 - gate_cmin)))
        self.input_wst, self.wst_levels = input_wst, wst_levels
        # v7-M1 选项：wst_kind="b3" 用零相位对称 B3 样条 à trous（默认 "haar" = v6b 原版单侧核）；
        # x_despike=True 时先对输入曲线做孤立尖峰 Firm 预剥离
        self.wst_kind, self.x_despike = wst_kind, x_despike
        self.despike_kw = dict(despike_kw or {})        # 覆盖 despike_inputs 默认阈值（复现旧设置用）
        if input_wst:
            # 每层每条输入曲线一个阈值倍数 τ = softplus(θ)×σ_jc，初值 τ = 1.0σ
            self.wst_theta = nn.Parameter(torch.full((wst_levels, 5), math.log(math.e - 1)))
        # 因果对照：gate_c_fixed 给定时门控中心固定为该值、不参与训练（只用于 m_bridge 且 gate_cmin=None）
        if gate_c_fixed is not None:
            assert m_bridge and gate_cmin is None
            self.gate_c.data = torch.tensor(gate_c_fixed, dtype=torch.float32)
            self.gate_c.requires_grad_(False)
        # v7 线 A：harm_prior=True 用预测-校正零偏置桥接先验 m = B(y_clean) + α(d_h)(m_net − B(m_net))
        # 代替 m_bridge（两者互斥）；r_cali=True 加井径异方差观测噪声。默认关闭，v5/v6b 不变。
        assert not (harm_prior and m_bridge), "harm_prior 与 m_bridge 互斥"
        self.harm_prior, self.r_cali = harm_prior, r_cali
        if harm_prior:
            self.a_d0_raw = nn.Parameter(torch.full((out_ch,), math.log(alpha_d0)))
            self.a_g_raw = nn.Parameter(torch.full((out_ch,), _softplus_inv(max(gamma_init - 1.0, 1e-3))))
        if r_cali:
            self.cali_b_raw = nn.Parameter(torch.full((2, out_ch), -4.0))
            self.cali_c0 = nn.Parameter(torch.full((out_ch,), 1.0))
        self.out_ch = out_ch
        self.logvar_init = logvar_init
        self.aux = None

    def gate_alpha(self, d: torch.Tensor) -> torch.Tensor:
        from .v7 import rational_gate
        return rational_gate(d, self.a_d0_raw.exp(), 1.0 + F.softplus(self.a_g_raw))

    def _input_st(self, x: torch.Tensor) -> torch.Tensor:
        """输入端软阈值去尖峰：已测目标值相对局部中位数（只用已测点）的偏离 d，减去 S_λ(d)（即把超出 λ 的部分收缩掉），
        再用清洗后的已测值重算插值先验通道。λ 逐目标可学习（标准化单位）。"""
        C, k = self.out_ch, self.st_k
        y, m = x[..., 6:8].float(), x[..., 8:10].float()
        yy = torch.where(m > 0, y, torch.full_like(y, float("nan"))).transpose(1, 2)          # (B,C,L)
        pad = F.pad(yy, (k // 2, k // 2), value=float("nan"))
        med = pad.unfold(-1, k, 1).nanmedian(-1).values.nan_to_num(0.0)                     # 局部中位数
        d = yy.nan_to_num(0.0) - med
        lam = self.in_lam_raw.exp()[None, :, None]
        yc = (yy.nan_to_num(0.0) - torch.sign(d) * torch.relu(d.abs() - lam)) * m.transpose(1, 2)
        yc = yc.transpose(1, 2)
        # 重算插值先验（线性插值已测点）
        B, L, _ = y.shape
        pos = torch.arange(L, device=x.device)[None, :, None].expand(B, L, C)
        prev = torch.where(m > 0, pos, torch.full_like(pos, -1)).cummax(1).values
        nxt = torch.where(m > 0, pos, torch.full_like(pos, L)).flip(1).cummin(1).values.flip(1)
        has_p, has_n = prev >= 0, nxt < L
        vp = torch.gather(yc, 1, prev.clamp(0, L - 1))
        vn = torch.gather(yc, 1, nxt.clamp(0, L - 1))
        w = ((pos - prev).float() / (nxt - prev).clamp_min(1).float())
        br = torch.where(has_p & has_n, vp + w * (vn - vp), torch.where(has_p, vp, torch.where(has_n, vn, torch.zeros_like(vp))))
        x = x.clone()
        x[..., 6:8] = yc.to(x.dtype)
        x[..., 10:12] = br.to(x.dtype)
        return x

    def _input_wst(self, x: torch.Tensor) -> torch.Tensor:
        """5 条输入曲线的平移不变（à trous Haar）多尺度小波软阈值去噪。
        a_0 = x；a_j = (a_{j-1}(t) + a_{j-1}(t+2^{j-1}))/2；细节 d_j = a_{j-1} − a_j；
        σ_jc = 1.4826×median|d_j|（每窗口每曲线，Donoho 稳健噪声估计）；d_j ← S_τ(d_j)，τ = softplus(θ_jc)σ_jc；
        重构 x̂ = a_J + Σ_j S_τ(d_j)。低频近似（压实趋势、岩性基线）不收缩，只在有效输入点替换。"""
        from .v7 import b3_atrous, despike_inputs, haar_atrous
        v = x[..., 5:6]
        a = x[..., :5].float().transpose(1, 2)                 # (B,5,L)
        if self.x_despike:
            a = despike_inputs(a, v.float().transpose(1, 2), **getattr(self, "despike_kw", {}))
        a, details = (b3_atrous if self.wst_kind == "b3" else haar_atrous)(a, self.wst_levels)
        rec = a
        for j, d in enumerate(details):
            with torch.no_grad():
                sig = 1.4826 * d.abs().median(-1, keepdim=True).values.clamp_min(1e-4)
            tau = F.softplus(self.wst_theta[j])[None, :, None] * sig
            rec = rec + torch.sign(d) * torch.relu(d.abs() - tau)
        x = x.clone()
        x[..., :5] = torch.where(v > 0, rec.transpose(1, 2).to(x.dtype), x[..., :5])
        return x

    def gate_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        k = self.gate_k_raw.exp() if self.gate_kmin is None else self.gate_kmin + F.softplus(self.gate_k_raw)
        c = self.gate_c if self.gate_cmin is None else self.gate_cmin + F.softplus(self.gate_c_raw)
        return k, c

    def gate(self, dist: torch.Tensor) -> torch.Tensor:
        k, c = self.gate_params()
        return torch.sigmoid(k * (dist - c))

    def _br_clean(self, x: torch.Tensor) -> torch.Tensor:
        """用 Hampel-ST（与融合层同一 κ、τ_min）识别已测目标值上的孤立尖峰，剔除后重算线性插值先验通道 10:12。"""
        from .stkf_head import hampel_outliers
        y, ob = x[..., 6:8].float(), x[..., 8:10].float()
        kappa = (1 + F.softplus(self.head.kappa_raw.float()))[None, :, None]
        if getattr(self.head, "shrink", "soft") == "firm":
            # 与融合层统一的 Firm 规则，且保持 assemble 在整段上算好的跨窗口双侧桥：
            # 只剔除全额剥离的大尖峰（|o| = |h|，即 |h| ≥ firm_ratio·thr），不收缩其余已测值；
            # 用窗口内“清洗后桥 − 原始桥”的增量修正 10:12 通道，干净窗口增量恒为 0（零代价）。
            o, h = hampel_outliers(y.transpose(1, 2), ob.transpose(1, 2), kappa, tau_min=self.head.tau_min,
                                   shrink="firm", firm_ratio=self.head.firm_ratio, return_h=True)
            o, h = o.detach().transpose(1, 2), h.detach().transpose(1, 2)
            full = (h.abs() > 0) & (o.abs() >= 0.99 * h.abs())
            br_raw, two_raw = _win_bridge(y, ob)
            br_c, two_c = _win_bridge(y, ob * (~full).float())
            delta = torch.where(two_c | ~two_raw, br_c - br_raw, torch.zeros_like(br_c))
            x = x.clone()
            x[..., 10:12] = (x[..., 10:12].float() + delta).to(x.dtype)
            return x
        else:
            o = hampel_outliers(y.transpose(1, 2), ob.transpose(1, 2), kappa, tau_min=self.head.tau_min).transpose(1, 2)
            # 被识别为尖峰的已测点在插值先验中视为缺失（Hampel 识别 + 剔除），由两侧正常实测点线性桥接
            ob = ob * (o.detach() == 0).float()
            yc = y * ob
        B, L, C = y.shape
        pos = torch.arange(L, device=x.device)[None, :, None].expand(B, L, C)
        prev = torch.where(ob > 0, pos, torch.full_like(pos, -1)).cummax(1).values
        nxt = torch.where(ob > 0, pos, torch.full_like(pos, L)).flip(1).cummin(1).values.flip(1)
        hp, hn = prev >= 0, nxt < L
        vp = torch.gather(yc, 1, prev.clamp(0, L - 1))
        vn = torch.gather(yc, 1, nxt.clamp(0, L - 1))
        w = (pos - prev).float() / (nxt - prev).clamp_min(1).float()
        br = torch.where(hp & hn, vp + w * (vn - vp), torch.where(hp, vp, torch.where(hn, vn, torch.zeros_like(vp))))
        x = x.clone()
        x[..., 10:12] = br.to(x.dtype)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.harm_prior:
            from .v7 import clean_anchor_bridge, harm_anchor_prior
            by, ob_c = clean_anchor_bridge(x[..., 6:8].float(), x[..., 8:10].float(), self.head)
            x = x.clone()
            x[..., 10:12] = by.to(x.dtype)
        elif self.br_clean:
            x = self._br_clean(x)
        if self.input_wst:
            x = self._input_wst(x)
        if self.input_st:
            x = self._input_st(x)
        o = self.backbone(x)
        C = self.out_ch
        m, logvar = o[..., :C], o[..., C:2 * C] + self.logvar_init
        if self.m_bridge:
            br, dist = x[..., 10:12].float(), x[..., 12:14].float()
            m = br + self.gate(dist) * m.float()
        elif self.harm_prior:
            m = harm_anchor_prior(m.float(), by, ob_c, x[..., 8:10].float(), self.gate_alpha)
        self.aux = (m, logvar)
        self._obs = x[..., 8:10].float()
        phi_t = o[..., 2 * C:3 * C].float() if self.adaptive_phi else None
        kw = {}
        if self.r_cali:
            from .v7 import cali_r_scale
            kw["r_scale"] = cali_r_scale(x, self.cali_b_raw, self.cali_c0)
        return self.head(m.float(), logvar.float(), x[..., 6:8].float(), x[..., 8:10].float(), phi_t, **kw)

    def aux_loss(self, y: torch.Tensor, lm: torch.Tensor) -> torch.Tensor:
        """骨干预测的高斯 NLL（只在被遮挡点），使 σ² 学成网络自身误差方差。"""
        m, lv = self.aux
        lv = lv.float().clamp(-12, 6)
        nll = 0.5 * (lv + (y - m.float()) ** 2 / lv.exp())
        n = lm.sum(1)
        has = n > 0
        out = ((nll * lm).sum(1)[has] / n[has]).mean()
        if self.aux_all:
            # 已测点上也监督 m（只用 MSE，不约束 σ²，避免已测点 σ²→0 使锚点处 q_t 坍缩），消除掩码边界处 m 的阶跃
            ob = self._obs
            no = ob.sum(1)
            ho = no > 0
            out = out + ((((y - m.float()) ** 2) * ob).sum(1)[ho] / no[ho]).mean()
        return out


_build_base = build_model


def build_model(name: str, in_ch: int = 10, out_ch: int = 2, d_model: int = 128, **kw) -> nn.Module:  # noqa: F811
    if name == "stkf_net":
        return STKFNet(in_ch, out_ch, d_model, **kw)
    if name == "stkf_v7":
        from .v7 import STKFDecompNet
        return STKFDecompNet(in_ch, out_ch, **kw)   # d_model 等由 kw 给定，缺省用 v7 自身默认值
    return _build_base(name, in_ch, out_ch, d_model, **kw)
