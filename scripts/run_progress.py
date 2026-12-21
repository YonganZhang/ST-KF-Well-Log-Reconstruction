"""训练进度（只读 runs/<tag>/metrics.csv）：已完成 epoch 数、当前最优 val_mse 及其 epoch。用法: python scripts/run_progress.py v7m1 v6b_s0 ..."""
import sys
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "runs"
pats = sys.argv[1:] or ["v7"]
for d in sorted(p for p in R.iterdir() if p.is_dir() and any(p.name.startswith(x) for x in pats)):
    f = d / "metrics.csv"
    if not f.exists():
        continue
    m = pd.read_csv(f)
    v = m.dropna(subset=["val_mse"])
    if v.empty:
        continue
    b = v.loc[v.val_mse.idxmin()]
    print(f"{d.name:28s} ep={int(v.epoch.max()):3d} best={b.val_mse:.5f}@{int(b.epoch):3d} S7={b.get('val_S7_whole', float('nan')):.4f} "
          f"S1_1m={b.get('val_S1_1m', float('nan')):.4f} done={(d / 'meta.json').exists()}")
