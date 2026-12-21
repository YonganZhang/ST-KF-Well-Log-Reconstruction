"""按验证集（seed 0）在学习率网格中为每个模型选 lr，并生成 5 种子正式运行清单 runs_final.txt。只看 val，不看测试。"""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
grid = [l.strip() for l in open(ROOT / "runs_grid.txt") if l.strip()]
best = {}
for j in grid:
    tag = j.split("--tag ")[1].split()[0]
    key = re.sub(r"_lr[^_]+_s0$", "", tag)[2:]
    meta = json.loads((ROOT / "runs" / tag / "meta.json").read_text())
    v = meta["best_val_mse"]
    if key not in best or v < best[key][0]:
        best[key] = (v, j, tag)
out = []
sel = {}
for key, (v, j, tag) in best.items():
    lr = j.split("--lr ")[1].split()[0]
    sel[key] = {"lr": lr, "val_mse": v, "seed0_run": tag}
    base = j.split(" --seed")[0]
    for s in range(1, 5):
        out.append(f"{base} --seed {s} --lr {lr} --tag f_{key}_s{s}")
(ROOT / "runs_final.txt").write_text("\n".join(out) + "\n")
(ROOT / "reports" / "lr_selection.json").write_text(json.dumps(sel, indent=1))
for k, d in sorted(sel.items(), key=lambda x: x[1]["val_mse"]):
    print(f"{k:12s} lr={d['lr']:5s} val={d['val_mse']:.4f}")
print(len(out), "final runs")
