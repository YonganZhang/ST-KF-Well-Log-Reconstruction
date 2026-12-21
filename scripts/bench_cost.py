"""计算开销对比：参数量（meta）、训练耗时（5 种子 meta.train_seconds 均值，注意多作业共享 GPU 时只作量级参考）、
推理延迟（同一张 GPU 上依次测量：id_test 全部井 S2_20m 场景整井滑窗推理，预热 1 次后重复 3 次取中位数，按井平均）。
另测 v6b 关闭融合层（head.use_kf=False）与关闭小波输入 ST 时的延迟，拆出各部件开销。
输出 reports/eval/cost_table.csv。用法: CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/bench_cost.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rv2 import data, masks  # noqa: E402
from rv2.models import build_model  # noqa: E402
from rv2.windows import N_CH, predict_segment  # noqa: E402

FAM = {"STKF (v6b)": "v6b", "Transformer": "v3_transformer", "SAITS": "v3_saits", "BiGRU": "v3_bigru",
       "BiLSTM": "v3_bilstm", "U-Net": "v3_unet1d"}


def load(run):
    meta = json.loads((ROOT / "runs" / run / "meta.json").read_text())
    model = build_model(meta["model"], in_ch=N_CH, **meta.get("kw", {}))
    ck = torch.load(ROOT / "runs" / run / "best.ckpt", map_location="cpu", weights_only=False)
    model.load_state_dict({k[6:]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}, strict=True)
    return model.cuda().eval(), meta


def latency(model, segs, gaps):
    dev = torch.device("cuda")
    ts = []
    for rep in range(4):
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            for s in segs:
                predict_segment(model, s, gaps[s.seg_id], dev)
        torch.cuda.synchronize()
        if rep:
            ts.append(time.time() - t0)
    return float(np.median(ts))


def main():
    ds = data.load()
    tm = masks.make_masks(ds, roles=("id_test",))
    wells = ds.wells("id_test")
    segs = [s for w in wells for s in ds.segments[w]]
    gaps = tm["S2_20m"]
    npts = sum(len(s.depth) for s in segs)
    rows = []
    for name, fam in FAM.items():
        model, meta = load(f"{fam}_s0")
        tr = [json.loads((ROOT / "runs" / f"{fam}_s{k}" / "meta.json").read_text())["train_seconds"] for k in range(5)]
        sec = latency(model, segs, gaps)
        rows.append({"model": name, "params": meta["params"], "train_min_mean": np.mean(tr) / 60, "train_min_sd": np.std(tr) / 60,
                     "infer_ms_per_well": 1000 * sec / len(wells), "infer_us_per_sample": 1e6 * sec / npts})
        if fam == "v6b":
            for lab, attr, obj in (("STKF (v6b) w/o fusion layer (backbone + m_bridge only)", "use_kf", model.head),
                                   ("STKF (v6b) w/o input wavelet ST", "input_wst", model)):
                old = getattr(obj, attr); setattr(obj, attr, False)
                s2 = latency(model, segs, gaps)
                setattr(obj, attr, old)
                rows.append({"model": lab, "params": np.nan, "infer_ms_per_well": 1000 * s2 / len(wells), "infer_us_per_sample": 1e6 * s2 / npts})
        del model; torch.cuda.empty_cache()
        print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.attrs["note"] = f"{len(wells)} id_test wells, {npts} samples, GPU {torch.cuda.get_device_name()}"
    d.to_csv(ROOT / "reports" / "eval" / "cost_table.csv", index=False)
    print(d.round(2).to_string(), "\n", d.attrs["note"])


if __name__ == "__main__":
    main()
