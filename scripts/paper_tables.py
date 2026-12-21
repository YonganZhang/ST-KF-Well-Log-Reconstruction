"""论文主表草稿（Markdown），全部由已落盘的评测结果生成：
  Table I-a  总体 R²/RMSE/MAE（final_overall.csv，不含整井缺失）
  Table I-b  代表性场景逐井 RMSE 均值（v6_summary_<role>.csv）；* = STKF 对该格最强基线的 Holm 校正 Wilcoxon p<0.05 且更优；
             粗体 = 该格最低
  Table II   消融（final_ablation.csv，三测试集平均的 Δ%）
  Table III  计算开销（cost_table.csv）
输出 reports/eval/paper_tables.md
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "reports" / "eval"
ROLES = ["id_test", "spatial_blind", "official_hidden"]
md = []

O = pd.read_csv(E / "final_overall.csv")
O = O[O.scope.str.startswith("不含")]
models = ["STKF", "Transformer", "SAITS", "BiGRU", "U-Net", "BiLSTM", "线性插值", "LightGBM"]
md.append("## Table I-a 总体指标（所有场景被遮挡点合并，不含整井缺失；5 种子平均）\n")
for met, dec in (("R2", 4), ("RMSE", 3), ("MAE", 3)):
    p = O.pivot_table(index="model", columns=["role", "target"], values=met).reindex(models)
    p = p[[(r, t) for r in ROLES for t in ("DTC", "RHOB")]]
    best = p.max() if met == "R2" else p.min()
    s = p.round(dec).astype(str)
    for c in p.columns:
        s.loc[p[c] == best[c], c] = "**" + s.loc[p[c] == best[c], c] + "**"
    s.columns = [f"{r} {t}" for r, t in s.columns]
    md.append(f"\n**{met}**\n\n" + s.to_markdown())

SC = ["S0_point", "S1_1m", "S1_5m", "S2_20m", "S2_100m", "S6_onesided_50m", "S7_whole", "S2_20m_spiky", "S2_20m_xn0.4"]
BL = ["linear", "transformer", "saits", "bigru", "unet1d"]
NAME = {"linear": "Linear", "transformer": "Transformer", "saits": "SAITS", "bigru": "BiGRU", "unet1d": "U-Net", "STKF": "ST-KF v6"}
md.append("\n## Table I-b 代表性场景逐井 RMSE（井均值；* = 对该格最强基线 Holm p<0.05；粗体 = 最低）\n")
for role in ROLES:
    S = pd.read_csv(E / f"v6_summary_{role}.csv")
    T = pd.read_csv(E / f"v6_tests_{role}.csv")
    for tg, dec in (("DTC", 2), ("RHOB", 4)):
        rows = []
        for sc in SC:
            g = S[(S.scenario == sc) & (S.target == tg)].set_index("method")["mean"]
            r = {"scenario": sc}
            vals = {m: g.get(m, np.nan) for m in BL + ["STKF"]}
            lo = np.nanmin(list(vals.values()))
            bb = min((m for m in BL if not np.isnan(vals[m])), key=lambda m: vals[m])
            t = T[(T.scenario == sc) & (T.target == tg) & (T.vs == bb)]
            star = "*" if len(t) and t.p_holm.iloc[0] < 0.05 and t.rel_pct.iloc[0] < 0 else ""
            for m, v in vals.items():
                txt = "—" if np.isnan(v) else f"{v:.{dec}f}"
                if not np.isnan(v) and v == lo:
                    txt = f"**{txt}**"
                r[NAME[m]] = txt + (star if m == "STKF" else "")
            r["vs best baseline"] = f"{NAME[bb]} {t.rel_pct.iloc[0]:+.1f}% ({int(t.wins.iloc[0])}/{int(t.n.iloc[0])} wells)" if len(t) else ""
            rows.append(r)
        md.append(f"\n**{role} — {tg}**\n\n" + pd.DataFrame(rows).to_markdown(index=False))

A = pd.read_csv(E / "final_ablation.csv")
dcols = [c for c in A.columns if c.endswith("(Δ%)")]
G = A.groupby(["target", "group"])[dcols].mean()
G.columns = [c.replace("(Δ%)", "") for c in G.columns]
md.append("\n## Table II 消融（各组场景平均 RMSE 相对完整模型的变化 %，三测试集平均；正数 = 去掉后变差）\n")
md.append(G.round(1).to_markdown())

C = pd.read_csv(E / "cost_table.csv")
md.append("\n## Table III 计算开销（参数量；训练时长为 5 种子均值±标准差，多作业共享 GPU，只作量级参考；"
          "推理延迟在同一张 RTX 5080 上依次测量，id_test 18 井 S2_20m 整井滑窗，按井平均）\n")
md.append(C.round(2).to_markdown(index=False))
(E / "paper_tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md)[:3000])
