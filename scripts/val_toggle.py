"""推理期开关诊断（只用 val）：加载已训练运行，切换融合层/先验选项后重算 train.py 同口径的 val_mse（5 个选模场景）。
用法: CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/val_toggle.py v7xS_s0 "head.shrink=soft" "head.irls=False" "r_cali=False"
"""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from rv2 import data, masks
from rv2.models import build_model
from rv2.windows import N_CH, predict_segment
from train import VAL_SCEN

run = sys.argv[1]
meta = json.loads((ROOT / "runs" / run / "meta.json").read_text())
model = build_model(meta["model"], in_ch=N_CH, **meta["kw"])
ck = torch.load(ROOT / "runs" / run / "best.ckpt", map_location="cpu", weights_only=False)
model.load_state_dict({k[6:]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}, strict=True)
model.cuda().eval()
ds = data.load(); vm = masks.make_masks(ds, roles=("val",)); segs = [s for w in ds.wells("val") for s in ds.segments[w]]

def score():
    se = np.zeros((len(VAL_SCEN), 2)); n = np.zeros((len(VAL_SCEN), 2))
    for seg in segs:
        for k, s in enumerate(VAL_SCEN):
            g = vm[s][seg.seg_id]
            if g.any():
                p = predict_segment(model, seg, g, torch.device("cuda")); m = g[:, None] & seg.y_eval
                se[k] += (((p - seg.y) ** 2) * m).sum(0); n[k] += m.sum(0)
    per = se / np.maximum(n, 1)
    return float(per.mean()), per.mean(1).round(4).tolist()

print("baseline", score())
for t in sys.argv[2:]:
    path, val = t.split("=")
    obj = model
    *parents, attr = path.split(".")
    for p in parents: obj = getattr(obj, p)
    old = getattr(obj, attr); setattr(obj, attr, eval(val) if val not in ("soft", "firm") else val)
    print(t, score())
    setattr(obj, attr, old)
