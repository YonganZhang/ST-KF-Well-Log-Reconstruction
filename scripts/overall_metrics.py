"""总指标：把所有测试场景的被遮挡点合在一起，按测试集×曲线计算整体 R²、整体 RMSE、整体 MAE，以及 168 项评估的平均名次与夺冠率。"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rv2 import data, masks  # noqa: E402

MODELS = ["STKF", "linear", "lgbm", "bigru", "bilstm", "unet1d", "transformer", "saits", "autoformer", "origstkf"]
ds = data.load()
tm = masks.make_masks(ds)
seg = {s.seg_id: s for w in ds.segments for s in ds.segments[w]}
# 各 (测试集, 场景, 曲线) 被遮挡可评估点的真值，用于总平方和
sst = {}
for scen, mm in tm.items():
    vals = {}
    for sid, gap in mm.items():
        s = seg[sid]
        role = ds.roles[s.well]
        yt = ds.norm.y_inv(s.y)
        for t, tg in enumerate(data.TARGETS):
            m = gap & s.y_eval[:, t]
            vals.setdefault((role, tg), []).append(yt[m, t])
    for (role, tg), v in vals.items():
        v = np.concatenate(v)
        sst[(role, scen, tg)] = (((v - v.mean()) ** 2).sum(), len(v))

d = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "reports/eval/part_v3_*.csv"))] +
              [pd.read_csv(f).query("run=='linear' or run.str.startswith('lgbm')") for f in glob.glob(str(ROOT / "reports/eval/part_base_*.csv"))])
d["m"] = d.run.str.replace(r"_s\d$", "", regex=True).str.replace(r"^v3_", "", regex=True)
d = d[(d.variant == "net") & d.m.isin(MODELS)]
# 每个运行在 (测试集, 场景, 曲线) 上的 SSE、SAE、N，再对种子平均
g = d.groupby(["m", "run", "role", "scenario", "target"])[["sse", "sae", "n"]].sum().reset_index()
g = g.groupby(["m", "role", "scenario", "target"])[["sse", "sae", "n"]].mean().reset_index()
g["sst"] = [sst[(r, s, t)][0] for r, s, t in zip(g.role, g.scenario, g.target)]
rows = []
for scope, filt in [("全部场景（不含整井缺失，线性插值可比）", g.scenario != "S7_whole"), ("全部场景（含整井缺失，不含线性插值）", g.m != "linear")]:
    x = g[filt]
    for (role, tg), h in x.groupby(["role", "target"]):
        for m, k in h.groupby("m"):
            rows.append({"scope": scope, "role": role, "target": tg, "model": m, "R2": 1 - k.sse.sum() / k.sst.sum(),
                         "RMSE": np.sqrt(k.sse.sum() / k.n.sum()), "MAE": k.sae.sum() / k.n.sum()})
O = pd.DataFrame(rows)
O.to_csv(ROOT / "reports/eval/v3_overall.csv", index=False)
for scope in O.scope.unique():
    print("\n##", scope)
    for met in ["R2", "RMSE", "MAE"]:
        p = O[O.scope == scope].pivot_table(index="model", columns=["role", "target"], values=met)
        p = p.sort_values(p.columns[0], ascending=(met != "R2"))
        print(f"\n{met}"); print(p.round(4 if met == "R2" else 3).to_string())
