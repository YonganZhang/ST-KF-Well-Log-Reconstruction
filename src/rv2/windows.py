"""训练窗口采样与训练期随机连续段遮挡；推理期滑窗拼接。"""
from __future__ import annotations

import numpy as np
import torch

from .data import Dataset, Segment

L_WIN = 1024


N_CH = 14
DIST_SCALE = 100.0  # 距离通道：log1p(点数)/log1p(100)


def _bridge_dist(y: np.ndarray, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """只用已观测值构造的插值先验与到最近观测点的距离（无观测时插值为 0、距离取上限）。"""
    n = len(y)
    idx = np.flatnonzero(obs)
    if len(idx) == 0:
        return np.zeros(n, np.float32), np.full(n, np.log1p(4096) / np.log1p(DIST_SCALE), np.float32)
    br = np.interp(np.arange(n), idx, y[idx]).astype(np.float32)
    pos = np.arange(n)
    last = np.where(obs, pos, -10**9)
    last = np.maximum.accumulate(last)
    nxt = np.where(obs, pos, 10**9)
    nxt = np.minimum.accumulate(nxt[::-1])[::-1]
    d = np.minimum(pos - last, nxt - pos).clip(0, 4096)
    return br, (np.log1p(d) / np.log1p(DIST_SCALE)).astype(np.float32)


def assemble(seg: Segment, gap: np.ndarray, a: int = 0, b: int | None = None, y: np.ndarray | None = None,
             xin: np.ndarray | None = None) -> np.ndarray:
    """构造 14 通道输入：5 输入 + 输入有效 + 2 观测目标 + 2 观测掩码 + 2 插值先验 + 2 观测距离。

    前 10 通道顺序固定（SAITS/BRITS 适配依赖）；插值先验与距离只由已观测目标值计算，测试时同样可得。
    """
    b = len(seg.depth) if b is None else b
    obs = seg.y_eval[a:b] & ~gap[a:b, None]
    yy = (seg.y if y is None else y)[a:b]
    extra = [_bridge_dist(yy[:, t], obs[:, t]) for t in range(2)]
    x = np.concatenate([(seg.x if xin is None else xin)[a:b], seg.x_valid[a:b, None].astype(np.float32),
                        yy * obs, obs.astype(np.float32),
                        np.stack([e[0] for e in extra], 1), np.stack([e[1] for e in extra], 1)], axis=1)
    return x.astype(np.float32)


def train_gap(n: int, rng: np.random.Generator) -> np.ndarray:
    """训练遮挡：20% 整窗缺失；其余放 1–4 个连续段，段长对数均匀 1–700 点（短段与长段机会均等）。"""
    g = np.zeros(n, bool)
    if rng.random() < 0.2:
        g[:] = True
        return g
    for _ in range(int(rng.integers(1, 5))):
        L = int(np.exp(rng.uniform(0, np.log(700))))
        s = int(rng.integers(0, max(1, n - L)))
        g[s:s + L] = True
    return g


def augment(x: np.ndarray, rng: np.random.Generator, noise: float, shift: float) -> np.ndarray:
    """输入曲线增强（只作用于 5 条输入曲线的有效点）：高斯噪声 + 每窗口每曲线常数偏移（模拟井间刻度差）。"""
    v = x[:, 5:6]
    x = x.copy()
    x[:, :5] += (rng.normal(0, noise, x[:, :5].shape) + rng.normal(0, shift, (1, 5))).astype(np.float32) * v
    return x


class TrainWindows(torch.utils.data.Dataset):
    def __init__(self, ds: Dataset, role: str = "train", n_samples: int = 6400, seed: int = 0,
                 aug_noise: float = 0.0, aug_shift: float = 0.0, spike_p: float = 0.0, xnoise_p: float = 0.0,
                 win: int | None = None):
        self.win = win or L_WIN
        self.segs = [s for w in ds.wells(role) for s in ds.segments[w]]
        lens = np.array([len(s.depth) for s in self.segs], float)
        self.p = lens / lens.sum()
        self.n = n_samples
        self.seed = seed
        self.epoch = 0
        self.aug_noise, self.aug_shift = aug_noise, aug_shift
        self.spike_p = spike_p
        self.xnoise_p = xnoise_p

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        seg = self.segs[rng.choice(len(self.segs), p=self.p)]
        n = len(seg.depth)
        a = int(rng.integers(0, max(1, n - self.win + 1)))
        b = min(n, a + self.win)
        gap = np.zeros(n, bool)
        gap[a:b] = train_gap(b - a, rng)
        yin = None
        if self.spike_p and rng.random() < self.spike_p:
            # 观测尖峰增强：只污染输入中的“已测目标值”（loss 仍用干净真值），与测试 spiky 场景同分布（2%、±3–6σ、1–3 点）
            yin = seg.y.copy()
            for t in range(2):
                for s0 in rng.integers(a, max(a + 1, b - 3), int(0.01 * (b - a))):
                    yin[s0:s0 + int(rng.integers(1, 4)), t] += rng.choice([-1, 1]) * rng.uniform(3, 6)
        x = assemble(seg, gap, a, b, y=yin)
        if self.xnoise_p and rng.random() < self.xnoise_p:
            # 输入曲线噪声增强（所有模型相同）：高斯噪声 σ~U(0.05,0.3) + 1% 尖峰，只加在有效输入点
            n0 = b - a
            v = x[:, 5:6]
            noise = rng.normal(0, rng.uniform(0.05, 0.3), (n0, 5))
            k = int(0.01 * n0)
            sp = np.zeros((n0, 5))
            sp[rng.integers(0, n0, (k, 5)), np.arange(5)] = rng.choice([-1, 1], (k, 5)) * rng.uniform(3, 6, (k, 5))
            x[:, :5] += ((noise + sp) * v).astype(np.float32)
        if self.aug_noise or self.aug_shift:
            x = augment(x, rng, self.aug_noise, self.aug_shift)
        y = seg.y[a:b]
        lm = (gap[a:b, None] & seg.y_eval[a:b]).astype(np.float32)
        pad = self.win - (b - a)
        if pad:
            x = np.pad(x, ((0, pad), (0, 0)))
            y = np.pad(y, ((0, pad), (0, 0)))
            lm = np.pad(lm, ((0, pad), (0, 0)))
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(lm)


@torch.no_grad()
def predict_segment(model, seg: Segment, gap: np.ndarray, device, L: int | None = None, stride: int | None = None,
                    y: np.ndarray | None = None, xin: np.ndarray | None = None) -> np.ndarray:
    """整段滑窗推理，重叠部分按三角权重平均。返回标准化预测 (n, 2)。"""
    L = L or L_WIN
    stride = stride or L // 2
    n = len(seg.depth)
    x = assemble(seg, gap, y=y, xin=xin)
    if n <= L:
        starts = [0]
        L = n
    else:
        starts = list(range(0, n - L + 1, stride))
        if starts[-1] != n - L:
            starts.append(n - L)
    w = np.minimum(np.arange(1, L + 1), np.arange(L, 0, -1)).astype(np.float32)
    w = w / w.max()
    out = np.zeros((n, 2), np.float32)
    acc = np.zeros((n, 1), np.float32)
    batch = np.stack([x[s:s + L] for s in starts])
    preds = []
    for i in range(0, len(batch), 16):
        xb = torch.from_numpy(batch[i:i + 16]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            preds.append(model(xb).float().cpu().numpy())
    preds = np.concatenate(preds)
    for k, s in enumerate(starts):
        out[s:s + L] += preds[k] * w[:, None]
        acc[s:s + L] += w[:, None]
    return out / np.maximum(acc, 1e-6)
