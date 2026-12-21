"""R1 延迟补测：冻结 ST-KF（v6b_m14，推理期模块全开）与同权重关闭推理期模块（v6b）、Transformer 同一会话依次测量，
口径同 bench_cost.py（id_test 全部井 S2_20m 整井滑窗推理，预热 1 次后重复 3 次取中位数，按井平均）。
输出 reports/eval/cost_table_r1.csv。用法: CUDA_VISIBLE_DEVICES=5 .venv/bin/python scripts/bench_cost_r1.py
"""
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from bench_cost import latency  # noqa: E402
from rv2 import data, masks  # noqa: E402
from rv2.runio import load_run_model  # noqa: E402

ds = data.load()
tm = masks.make_masks(ds, roles=("id_test",))
wells = ds.wells("id_test")
segs = [s for w in wells for s in ds.segments[w]]
npts = sum(len(s.depth) for s in segs)
rows = []
for name, run in (("ST-KF (frozen, inference-time modules on)", "v6b_m14_s0"),
                  ("ST-KF w/o inference-time modules", "v6b_s0"), ("Transformer", "v3_transformer_s0")):
    m = load_run_model(run).cuda()
    sec = latency(m, segs, tm["S2_20m"])
    rows.append({"model": name, "params": sum(p.numel() for p in m.parameters() if p.requires_grad),
                 "infer_ms_per_well": 1000 * sec / len(wells), "infer_us_per_sample": 1e6 * sec / npts})
    print(rows[-1], flush=True)
    del m; torch.cuda.empty_cache()
d = pd.DataFrame(rows)
d["gpu"] = torch.cuda.get_device_name()
d.to_csv(ROOT / "reports" / "eval" / "cost_table_r1.csv", index=False)
print(d.round(2).to_string())
