"""零训练推理变体：加载已训练运行的 best.ckpt，按 attr=value 切换推理期选项后重新推理，
写 runs/<out>/preds/<scen>.npz、meta_infer.json；--roles 默认只含 val。
Test cohorts (id_test / spatial_blind / official_hidden) require an explicit --frozen confirmation string.
带测试井时另写 meta.json（供 scripts/evaluate.py 使用）。

用法:
  CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/infer_val_variant.py v6b_s0 v6b_m14_s0 \
      x_despike=True br_clean=True head.shrink=firm head.irls=True
  ... --roles val,id_test,spatial_blind,official_hidden --frozen "Frozen ST-KF configuration v6b_m14"
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from rv2 import data, masks  # noqa: E402
from rv2.runio import load_run_model  # noqa: E402
from rv2.windows import predict_segment  # noqa: E402
from train import VAL_SCEN  # noqa: E402

TEST = ("id_test", "spatial_blind", "official_hidden")
ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("toggles", nargs="*")
ap.add_argument("--roles", default="val")
ap.add_argument("--frozen", default="", help="含测试井时必填：冻结依据")
a = ap.parse_args()
roles = a.roles.split(",")
if data.TARGET_SET != "paper" and not (a.out.startswith("ot_") and a.src.startswith("ot_")):
    sys.exit("RV2_TARGETS 非 paper 时源与输出运行名都必须以 ot_ 开头")
if a.out == a.src:
    sys.exit("输出运行名不能与源运行相同")
if set(roles) & set(TEST) and not a.frozen:
    sys.exit("拒绝：测试井推理需 --frozen 给出冻结配置标识")
model = load_run_model(a.src, a.toggles).cuda()
dev = torch.device("cuda")
ds = data.load()
mm = {r: masks.make_masks(ds, roles=(r,)) for r in roles}
segs = {s.seg_id: s for w in ds.segments for s in ds.segments[w]}

se = np.zeros((len(VAL_SCEN), 2)); n = np.zeros((len(VAL_SCEN), 2))
out = ROOT / "runs" / a.out
(out / "preds").mkdir(parents=True, exist_ok=True)
t0 = time.time()
for scen in masks.SCENARIOS:
    res = {}
    for r in roles:
        for sid, gap in mm[r][scen].items():
            seg = segs[sid]
            p = predict_segment(model, seg, gap, dev, y=masks.corrupt_y(seg, scen), xin=masks.corrupt_x(seg, scen))
            res[sid] = ds.norm.y_inv(p).astype(np.float32)
            if r == "val" and scen in VAL_SCEN:
                k = VAL_SCEN.index(scen)
                m = gap[:, None] & seg.y_eval
                se[k] += (((p - seg.y) ** 2) * m).sum(0); n[k] += m.sum(0)
    np.savez_compressed(out / "preds" / f"{scen}.npz", **res)
val_mse = float((se / np.maximum(n, 1)).mean()) if "val" in roles else None
src_meta = json.loads((ROOT / "runs" / a.src / "meta.json").read_text())
info = {"source_run": a.src, "toggles": a.toggles, "roles": roles, "frozen": a.frozen, "zero_training": True,
        "val_mse": val_mse, "infer_seconds": time.time() - t0, "model": src_meta["model"], "kw": src_meta["kw"],
        "seed": src_meta["seed"]}
(out / "meta_infer.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
if set(roles) & set(TEST):
    (out / "meta.json").write_text(json.dumps({**info, "params": sum(p.numel() for p in model.parameters() if p.requires_grad)},
                                              indent=1, ensure_ascii=False))
print(json.dumps(info, ensure_ascii=False))
