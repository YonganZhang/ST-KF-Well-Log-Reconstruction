"""诊断（只用 train 训练、val 评估）：纯跨曲线分支（不看目标值）在整井缺失上的泛化。
对比若干骨干/特征/监督组合，短训练（--epochs）后报 val S7_whole 的标准化 MSE（与 train.py 的 val_S7_whole 同口径）。
用法: CUDA_VISIBLE_DEVICES=5 .venv/bin/python scripts/diag_phys_branch.py --variant full --epochs 20
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rv2 import data, masks  # noqa: E402
from rv2.models import TransformerModel, count_params  # noqa: E402
from rv2.v7 import DecompFormer, InputDenoise, STKFDecompNet  # noqa: E402
from rv2.windows import TrainWindows, predict_segment  # noqa: E402


class Phys(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.v = v
        self.den = InputDenoise() if v.get("denoise", True) else None
        cin = 17 if v.get("feats", True) else 6
        if v["bb"] == "tf":
            self.net = TransformerModel(cin, 2, v.get("d", 128), n_layers=v.get("layers", 3))
        else:
            self.net = DecompFormer(cin, 2, v.get("d", 112), v.get("layers", 3), 4, v.get("decomp", "strip"))

    def forward(self, x):
        x = x.clone()
        v = x[..., 5:6]
        if self.den is not None:
            x[..., :5] = self.den(x[..., :5], v)
        f = STKFDecompNet.phys_features(x[..., :5].float(), v.float()) if self.v.get("feats", True) else x[..., :6].float()
        return self.net(f.to(x.dtype)).float()


VARIANTS = {
    "tf_raw": {"bb": "tf", "feats": False, "denoise": False, "d": 128},
    "tf_feats": {"bb": "tf", "feats": True, "d": 128},
    "full": {"bb": "df"},
    "nodecomp": {"bb": "df", "decomp": False},
    "nofeats": {"bb": "df", "feats": False},
    "small": {"bb": "df", "d": 64, "layers": 2},
    "dec_input": {"bb": "df", "decomp": "input"},
    "dec_dual": {"bb": "df", "decomp": "dual"},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--loss", default="dense", choices=["dense", "masked"])
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--drop", type=float, default=None)
    a = ap.parse_args()
    torch.manual_seed(0)
    ds = data.load()
    vm = masks.make_masks(ds, roles=("val",))
    vsegs = [s for w in ds.wells("val") for s in ds.segments[w]]
    model = Phys(VARIANTS[a.variant]).cuda()
    tw = TrainWindows(ds, "train", n_samples=6400, seed=0, spike_p=0.5)
    tl = torch.utils.data.DataLoader(tw, batch_size=32, shuffle=False, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=a.wd)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=a.epochs * len(tl), pct_start=0.05)
    hist = []
    t0 = time.time()
    for ep in range(a.epochs):
        tw.epoch = ep
        model.train()
        tr = []
        for x, y, lm in tl:
            x, y, lm = x.cuda(), y.cuda(), lm.cuda()
            w = ((x[..., 8:10] + lm) > 0).float() if a.loss == "dense" else lm
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(x)
            se = ((p - y) ** 2 * w).sum(1)
            n = w.sum(1)
            loss = (se[n > 0] / n[n > 0]).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
            tr.append(float(loss))
        model.eval()
        se, n = np.zeros(2), np.zeros(2)
        for s in vsegs:
            g = vm["S7_whole"][s.seg_id]
            if not g.any():
                continue
            p = predict_segment(model, s, g, torch.device("cuda"))
            m = g[:, None] & s.y_eval
            se += (((p - s.y) ** 2) * m).sum(0); n += m.sum(0)
        v = float((se / n).mean())
        hist.append({"ep": ep, "train": float(np.mean(tr)), "val_S7": v})
        print(f"{a.variant} ep{ep} train={np.mean(tr):.4f} val_S7={v:.4f} t={time.time() - t0:.0f}s", flush=True)
    out = ROOT / "reports" / "eval" / "diag_phys_branch.jsonl"
    with open(out, "a") as f:
        f.write(json.dumps({"variant": a.variant, "loss": a.loss, "wd": a.wd, "epochs": a.epochs,
                            "params": count_params(model), "best_val_S7": min(h["val_S7"] for h in hist),
                            "final_val_S7": hist[-1]["val_S7"], "final_train": hist[-1]["train"]}) + "\n")


if __name__ == "__main__":
    main()
