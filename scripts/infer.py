"""对已训练运行补做指定场景的推理（不重新训练）：infer.py run_dir [场景名...]（缺省=所有尚无预测的场景）。"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rv2 import data, masks  # noqa: E402
from rv2.models import build_model  # noqa: E402
from rv2.windows import N_CH, predict_segment  # noqa: E402

run = Path(sys.argv[1])
if data.TARGET_SET != "paper" and not run.name.startswith("ot_"):
    sys.exit("RV2_TARGETS 非 paper 时只能推理 ot_ 运行")
meta = json.loads((run / "meta.json").read_text())
scens = sys.argv[2:] or [s for s in masks.SCENARIOS if not (run / "preds" / f"{s}.npz").exists()]
ds = data.load()
model = build_model(meta["model"], in_ch=N_CH, **meta.get("kw", {}))
ck = torch.load(run / "best.ckpt", map_location="cpu", weights_only=True)
res_ = model.load_state_dict({k[6:]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}, strict=False)
# 旧 v3 检查点早于 Hampel-ST 参数 head.kappa_raw；该参数在 st_mode="plain" 下不参与计算，只允许缺这一项
assert not res_.unexpected_keys and set(res_.missing_keys) <= {"head.kappa_raw"}, res_
model.cuda().eval()
(run / "preds").mkdir(exist_ok=True)
tm = masks.make_masks(ds)
vm = masks.make_masks(ds, roles=("val",))
segs = {s.seg_id: s for w in ds.segments for s in ds.segments[w]}
for scen in scens:
    res = {}
    for mm in (tm, vm):
        for sid, gap in mm[scen].items():
            seg = segs[sid]
            p = predict_segment(model, seg, gap, torch.device("cuda"), L=meta.get("win"), y=masks.corrupt_y(seg, scen), xin=masks.corrupt_x(seg, scen))
            res[sid] = ds.norm.y_inv(p).astype(np.float32)
    np.savez_compressed(run / "preds" / f"{scen}.npz", **res)
    print("done", run.name, scen, flush=True)
