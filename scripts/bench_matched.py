"""Measure the seven frozen configurations on one CUDA device."""
from pathlib import Path
import pandas as pd
import torch
from bench_cost import latency
from rv2 import data, masks
from rv2.runio import load_run_model

root = Path(__file__).resolve().parents[1]
ds = data.load()
assert data.TARGET_SET == "paper"
wells = ds.wells("id_test")
segments = [s for w in wells for s in ds.segments[w]]
gaps = masks.make_masks(ds, roles=("id_test",))["S2_20m"]
rows = []
for model, run in pd.read_csv(root/"results/latency_matched_7models.csv")[["model","run"]].values:
    net = load_run_model(run).cuda()
    sec = latency(net, segments, gaps)
    rows.append(dict(model=model, run=run, infer_ms_per_well=1000*sec/len(wells),
                     gpu=torch.cuda.get_device_name(), wells=len(wells), torch_version=torch.__version__))
    del net
    torch.cuda.empty_cache()
out = root/"reports/eval"
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out/"latency_matched_7models.csv", index=False)
print(pd.DataFrame(rows))
