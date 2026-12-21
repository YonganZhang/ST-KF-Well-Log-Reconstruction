"""统一训练与推理入口（PyTorch Lightning，CUDA 必需）。

用法: CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/train.py --model stkf_autoformer --seed 0 [--kw use_kf=0]
输出: runs/<tag>/  best.ckpt, train_log.csv, preds/<scenario>.npz（键=seg_id，值=反标准化预测 (n,2)），meta.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import lightning as L  # noqa: E402
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint  # noqa: E402
from lightning.pytorch.loggers import CSVLogger  # noqa: E402

from rv2 import data, masks  # noqa: E402
from rv2.models import build_model, count_params  # noqa: E402
from rv2.windows import TrainWindows, predict_segment  # noqa: E402

VAL_SCEN = ["S1_1m", "S1_5m", "S2_20m", "S2_50m", "S7_whole"]


def parse_kw(items):
    kw = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        kw[k] = v
    return kw


class SegList(torch.utils.data.Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


class Lit(L.LightningModule):
    def __init__(self, model, ds, val_segs, val_masks, lr, wd, epochs, win=None):
        super().__init__()
        self.win = win
        self.model, self.ds, self.val_segs, self.val_masks = model, ds, val_segs, val_masks
        self.lr, self.wd, self.epochs = lr, wd, epochs
        self.aux_w = getattr(model, "aux_w", 0.1)   # v7 的 aux_loss 内部已加权，aux_w=1
        self._se = np.zeros((len(VAL_SCEN), 2))
        self._n = np.zeros((len(VAL_SCEN), 2))

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, _):
        x, y, lm = batch
        p = self.model(x)
        # 每个窗口×目标先在被遮挡点上取平均，再对窗口平均：长缺失段不再主导 loss
        se = (((p.float() - y) ** 2) * lm).sum(1)
        n = lm.sum(1)
        has = n > 0
        loss = (se[has] / n[has]).mean()
        if hasattr(self.model, "aux_loss") and self.aux_w > 0:
            aux = self.model.aux_loss(y, lm)
            self.log("train_aux", aux, on_step=False, on_epoch=True)
            loss = loss + self.aux_w * aux
        self.log("train_mse", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def on_train_epoch_start(self):
        self.trainer.train_dataloader.dataset.epoch = self.current_epoch

    def validation_step(self, idx, _):
        seg = self.val_segs[int(idx[0])]
        for s in VAL_SCEN:
            gap = self.val_masks[s][seg.seg_id]
            if not gap.any():
                continue
            p = predict_segment(self.model, seg, gap, self.device, L=self.win)
            m = gap[:, None] & seg.y_eval
            k = VAL_SCEN.index(s)
            self._se[k] += (((p - seg.y) ** 2) * m).sum(0)
            self._n[k] += m.sum(0)

    def on_validation_epoch_end(self):
        per = self._se / np.maximum(self._n, 1)          # (场景, 目标)
        mse = float(per.mean())                           # 各场景、各目标等权
        for k, s in enumerate(VAL_SCEN):
            self.log(f"val_{s}", float(per[k].mean()))
        self._se[:] = 0
        self._n[:] = 0
        self.log("val_mse", mse, prog_bar=True)

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.wd)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.trainer.estimated_stepping_batches, pct_start=0.05)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--kw", nargs="*")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--aug-noise", type=float, default=0.0)
    ap.add_argument("--aug-shift", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--spike-p", type=float, default=0.0)
    ap.add_argument("--xnoise-p", type=float, default=0.0)
    ap.add_argument("--samples", type=int, default=6400)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--win", type=int, default=None, help="窗口长度（缺省 1024）；给定时样本数与批大小按 1024/win 缩放，保持每步点数不变")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--val-only", action="store_true", help="只对 val 井推理落盘（盲测集冻结前用；不生成任何测试井预测）")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA_REQUIRED")
    kw = parse_kw(a.kw)
    if a.win:
        a.samples = int(a.samples * 1024 / a.win)
        a.batch = max(1, int(a.batch * 1024 / a.win))
    tag = a.tag or f"{a.model}{'_' + '_'.join(f'{k}{v}' for k, v in kw.items()) if kw else ''}_s{a.seed}"
    if data.TARGET_SET != "paper" and not tag.startswith("ot_"):
        sys.exit("RV2_TARGETS 非 paper 时运行名必须以 ot_ 开头（与论文运行隔离）")
    out = ROOT / "runs" / tag
    out.mkdir(parents=True, exist_ok=True)
    L.seed_everything(a.seed, workers=True)
    torch.set_float32_matmul_precision("high")

    ds = data.load()
    val_segs = [s for w in ds.wells("val") for s in ds.segments[w]]
    vm = masks.make_masks(ds, roles=("val",))
    from rv2.windows import N_CH
    model = build_model(a.model, in_ch=N_CH, **kw)
    lit = Lit(model, ds, val_segs, vm, a.lr, a.wd, a.epochs, win=a.win)
    tw = TrainWindows(ds, "train", n_samples=a.samples if not a.smoke else 256, seed=a.seed,
                      aug_noise=a.aug_noise, aug_shift=a.aug_shift, spike_p=a.spike_p,
                      xnoise_p=a.xnoise_p, win=a.win)
    tl = torch.utils.data.DataLoader(tw, batch_size=a.batch, shuffle=False, num_workers=0)
    vl = torch.utils.data.DataLoader(SegList(len(val_segs)), batch_size=1)
    ck = ModelCheckpoint(dirpath=out, filename="best", monitor="val_mse", mode="min", save_top_k=1)
    cbs = [ck, EarlyStopping("val_mse", patience=a.patience, mode="min")]
    if a.ema > 0:
        from lightning.pytorch.callbacks import EMAWeightAveraging
        cbs.append(EMAWeightAveraging(decay=a.ema, use_buffers=True))
    tr = L.Trainer(accelerator="gpu", devices=1, precision="bf16-mixed", max_epochs=2 if a.smoke else a.epochs,
                   callbacks=cbs,
                   logger=CSVLogger(out, name="", version=""), gradient_clip_val=1.0, enable_progress_bar=False,
                   num_sanity_val_steps=0, limit_val_batches=3 if a.smoke else 1.0)
    t0 = time.time()
    tr.fit(lit, tl, vl)
    train_s = time.time() - t0
    lit = Lit.load_from_checkpoint(ck.best_model_path, model=build_model(a.model, in_ch=N_CH, **kw), ds=ds, val_segs=val_segs,
                                   val_masks=vm, lr=a.lr, wd=a.wd, epochs=a.epochs, win=a.win, weights_only=False)
    lit.to("cuda").eval()
    dev = torch.device("cuda")
    # strict reload 核对：重新计算验证指标，应与选点时一致
    for i in range(len(val_segs)):
        lit.validation_step(torch.tensor([i]), i)
    per = lit._se / np.maximum(lit._n, 1)
    reload_val = float(per.mean())

    # 推理：测试井全部场景 + 验证井全部场景（验证井用于估计固定 RTS 参数）
    tm = {k: {} for k in masks.SCENARIOS} if a.val_only else masks.make_masks(ds)
    vm_all = masks.make_masks(ds, roles=("val",))
    (out / "preds").mkdir(exist_ok=True)
    t1 = time.time(); npts = 0
    for scen in masks.SCENARIOS:
        res = {}
        for role, mm in (("test", tm), ("val", vm_all)):
            for sid, gap in mm[scen].items():
                w = sid.split("#")[0]
                seg = next(s for s in ds.segments[w] if s.seg_id == sid)
                p = predict_segment(lit.model, seg, gap, dev, L=a.win, y=masks.corrupt_y(seg, scen), xin=masks.corrupt_x(seg, scen))
                res[sid] = ds.norm.y_inv(p).astype(np.float32)
                npts += len(gap)
        np.savez_compressed(out / "preds" / f"{scen}.npz", **res)
    infer_s = time.time() - t1
    meta = {"model": a.model, "kw": kw, "seed": a.seed, "params": count_params(lit.model), "train_seconds": train_s,
            "best_val_mse": float(ck.best_model_score), "best_epoch_ckpt": ck.best_model_path,
            "infer_seconds_all_scenarios": infer_s, "infer_points": npts,
            "gpu": torch.cuda.get_device_name(0), "batch": a.batch, "lr": a.lr, "epochs_max": a.epochs,
            "wd": a.wd, "spike_p": a.spike_p, "xnoise_p": a.xnoise_p, "aug_noise": a.aug_noise, "aug_shift": a.aug_shift, "ema": a.ema, "patience": a.patience, "win": a.win, "samples": a.samples,
            "protocol": "v2", "reload_val_mse_check": reload_val, "val_only": a.val_only,
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
