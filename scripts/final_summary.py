"""最终汇总（v6 冻结）：主对比排名、总指标、输入噪声敏感性、消融。输出 reports/eval/final_*.csv 与 final_summary.md。

方法映射：STKF = v6b（冻结：插值先验距离门控残差 m_bridge + q 解耦 q=σ²(1−φ0²) + 预平滑残差 Hampel-ST(τ_min) + 小波输入 ST，Transformer 骨干）；
消融链：v6a（无残差桥）→ v5_STKF_hw（旧版融合层）→ v5_STKF_w / v5_STKF_h / v3_STKF_noST / v3_STKF_noKF；
对比模型来自 v3（同一训练协议：尖峰增强、无输入噪声增强）；linear、lgbm 来自 part_base。
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "reports" / "eval"
MAP = {"v6b": "STKF", "v6a": "STKF-无残差桥(v6a)", "v5_STKF_hw": "STKF-旧版融合(v5)", "v5_STKF_w": "STKF-只保留小波ST",
       "v5_STKF_h": "STKF-无小波ST", "v3_STKF_noST": "STKF-无任何ST", "v3_STKF_noKF": "STKF-无KF(旧ST)",
       "v3_transformer": "Transformer", "v3_saits": "SAITS", "v3_bigru": "BiGRU", "v3_bilstm": "BiLSTM", "v3_unet1d": "U-Net",
       "v3_autoformer": "Autoformer", "v3_origstkf": "原稿方法", "linear": "线性插值", "lgbm": "LightGBM"}
MAIN = ["STKF", "Transformer", "SAITS", "BiGRU", "BiLSTM", "U-Net", "Autoformer", "原稿方法", "线性插值", "LightGBM"]
BASE_SCEN = ["S0_point", "S1_1m", "S1_3m", "S1_5m", "S1_10m", "S2_20m", "S2_50m", "S2_100m", "S3_natural",
             "S6_onesided_10m", "S6_onesided_50m", "S7_whole", "S1_5m_spiky", "S2_20m_spiky"]

d = pd.concat([pd.read_csv(f) for f in glob.glob(str(E / "part_*.csv"))])
d = d[d.variant == "net"].drop_duplicates(["run", "role", "well", "scenario", "target"])
d["key"] = d.run.str.replace(r"_s\d$", "", regex=True)
d["m"] = d.key.map(MAP)
d = d[d.m.notna()]
w = d.groupby(["m", "role", "scenario", "target", "well"])[["rmse", "mae"]].mean().reset_index()
cell = w.groupby(["role", "scenario", "target", "m"])[["rmse", "mae"]].mean().reset_index()
out = []

# 1 主对比排名
rows = []
for (role, sc, tg), g in cell[cell.scenario.isin(BASE_SCEN) & cell.m.isin(MAIN)].groupby(["role", "scenario", "target"]):
    for met in ("rmse", "mae"):
        s = g.set_index("m")[met].dropna().sort_values()
        sec = s.drop("STKF").idxmin()
        rows.append({"role": role, "scenario": sc, "target": tg, "metric": met, "rank": list(s.index).index("STKF") + 1,
                     "best_other": sec, "stkf": s["STKF"], "other": s[sec], "gain_pct": 100 * (1 - s["STKF"] / s[sec])})
R = pd.DataFrame(rows)
R.to_csv(E / "final_ranking.csv", index=False)
first = R[R["rank"] == 1]
out.append(f"## 1 主对比：{len(R)} 项中第一 {len(first)} 项（{100*len(first)/len(R):.0f}%）；夺冠项比第二名平均好 {first.gain_pct.mean():.1f}%（中位 {first.gain_pct.median():.1f}%，最大 {first.gain_pct.max():.1f}%）")
out.append("各测试集第一项数：" + str(first.groupby("role").size().to_dict()) + "，每组共 " + str(R.groupby("role").size().iloc[0]))
out.append("第二名构成：" + str(first.best_other.value_counts().to_dict()))
out.append("未夺冠项：\n" + R[R["rank"] > 1][["role", "scenario", "target", "metric", "rank", "best_other", "gain_pct"]].round(1).to_markdown(index=False))

# 2 总指标（所有场景被遮挡点合并的 R²/RMSE/MAE）
import sys
sys.path.insert(0, str(ROOT / "src"))
from rv2 import data, masks  # noqa: E402
ds = data.load(); tm = masks.make_masks(ds)
seg = {s.seg_id: s for w_ in ds.segments for s in ds.segments[w_]}
sst = {}
for scen in BASE_SCEN:
    vals = {}
    for sid, gap in tm[scen].items():
        s = seg[sid]; yt = ds.norm.y_inv(s.y)
        for t, tg in enumerate(data.TARGETS):
            vals.setdefault((ds.roles[s.well], tg), []).append(yt[gap & s.y_eval[:, t], t])
    for k, v in vals.items():
        v = np.concatenate(v); sst[(k[0], scen, k[1])] = ((v - v.mean()) ** 2).sum()
g = d[d.scenario.isin(BASE_SCEN) & d.m.isin(MAIN)].groupby(["m", "run", "role", "scenario", "target"])[["sse", "sae", "n"]].sum().reset_index()
g = g.groupby(["m", "role", "scenario", "target"])[["sse", "sae", "n"]].mean().reset_index()
g["sst"] = [sst[(r, s, t)] for r, s, t in zip(g.role, g.scenario, g.target)]
O = []
for scope, f in (("不含整井缺失（10 个模型）", g.scenario != "S7_whole"), ("含整井缺失（不含线性插值）", g.m != "线性插值")):
    for (role, tg, m), h in g[f].groupby(["role", "target", "m"]):
        O.append({"scope": scope, "role": role, "target": tg, "model": m, "R2": 1 - h.sse.sum() / h.sst.sum(),
                  "RMSE": np.sqrt(h.sse.sum() / h.n.sum()), "MAE": h.sae.sum() / h.n.sum()})
O = pd.DataFrame(O); O.to_csv(E / "final_overall.csv", index=False)
out.append("\n## 2 总指标")
for scope in O.scope.unique():
    for met in ("R2", "RMSE", "MAE"):
        p = O[O.scope == scope].pivot_table(index="model", columns=["role", "target"], values=met)
        p = p.sort_values(p.columns[0], ascending=(met != "R2"))
        out.append(f"\n### {scope} — {met}\n" + p.round(4 if met == "R2" else 3).to_markdown())

# 3 输入噪声敏感性（训练未见过的噪声）
NS = [s for s in cell.scenario.unique() if "_xn" in s and not s.endswith("_xnoise")]
nm = ["STKF", "STKF-无残差桥(v6a)", "STKF-旧版融合(v5)", "STKF-只保留小波ST", "STKF-无小波ST", "STKF-无任何ST", "Transformer", "SAITS", "BiGRU", "U-Net"]
N = cell[cell.scenario.isin(NS) & cell.m.isin(nm)]
N.to_csv(E / "final_noise.csv", index=False)
out.append("\n## 3 输入噪声敏感性（RMSE）")
for role in ["id_test", "spatial_blind", "official_hidden"]:
    for tg in ["DTC", "RHOB"]:
        p = N[(N.role == role) & (N.target == tg)].pivot(index="scenario", columns="m", values="rmse")
        p = p.reindex(sorted(p.index, key=lambda s: (s.split("_xn")[0], float(s.split("_xn")[1]))))[[c for c in nm if c in p.columns]]
        out.append(f"\n### {role} {tg}\n" + p.round(3).to_markdown())

# 4 消融（缺失段场景平均 RMSE 及相对完整模型的变化）
ab = ["STKF", "STKF-无残差桥(v6a)", "STKF-旧版融合(v5)", "STKF-只保留小波ST", "STKF-无小波ST", "STKF-无任何ST", "STKF-无KF(旧ST)"]
A = cell[cell.m.isin(ab) & cell.scenario.isin(BASE_SCEN + NS)].copy()
A["group"] = np.where(A.scenario.isin(["S0_point", "S1_1m"]), "极短(≤1m)", np.where(A.scenario.str.contains("_xn"), "输入含噪(4档×2)",
             np.where(A.scenario == "S7_whole", "整井缺失", np.where(A.scenario.str.contains("spiky"), "观测含尖峰", "3–100m 缺失段"))))
T = A.groupby(["role", "target", "group", "m"]).rmse.mean().unstack("m")[ab]
for c in ab[1:]:
    T[c + "(Δ%)"] = 100 * (T[c] / T["STKF"] - 1)
T.to_csv(E / "final_ablation.csv")
out.append("\n## 4 消融（各组场景平均 RMSE；Δ% = 相对完整模型，正数表示去掉后变差）\n" + T.round(3).to_markdown())
(E / "final_summary.md").write_text("\n".join(out))
print("\n".join(out)[:12000])
