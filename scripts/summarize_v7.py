"""v7 冻结（v6b_m14）三测试集一次性评测汇总。

STKF = v6b_m14（v6b 冻结权重 + 推理期 M1 + M4 + 跨窗保持锚点清洗，5 种子）；
消融行：v6b（无 M1/M4）、v6b_m1h（+M1）、v6b_m14nb（+M1+M4 不含锚点清洗）；基线沿用批 3 的 5 种子结果。
逐井 RMSE 先对种子平均 → 井均值 + 按井 bootstrap 95% CI；STKF 对每个对比方法做逐井配对 Wilcoxon（双侧）与配对 t 检验，
同一场景×曲线内 Holm 校正；另给池化总指标（R²/RMSE/MAE）与名次统计。

输入 reports/eval/part_*.csv（variant=net）；输出 reports/eval/v7_test_*.csv 与 v7_test_tables.md。
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "reports" / "eval"
sys.path.insert(0, str(ROOT / "src"))
SCEN14 = ["S0_point", "S1_1m", "S1_3m", "S1_5m", "S1_10m", "S2_20m", "S2_50m", "S2_100m", "S3_natural",
          "S6_onesided_10m", "S6_onesided_50m", "S7_whole", "S1_5m_spiky", "S2_20m_spiky"]
XN = [f"S2_20m_xn{v}" for v in ("0.1", "0.2", "0.4", "0.8")] + [f"S7_whole_xn{v}" for v in ("0.1", "0.2", "0.4", "0.8")]
SCEN = SCEN14 + XN
KEY = {"v6b_m14": "STKF", "v6b": "STKF_base", "v6b_m1h": "STKF_base+M1", "v6b_m14nb": "STKF_base+M1+M4(无锚点清洗)",
       "linear": "Linear", "lgbm": "LightGBM", "v3_bigru": "BiGRU", "v3_bilstm": "BiLSTM", "v3_unet1d": "U-Net",
       "v3_transformer": "Transformer", "v3_saits": "SAITS", "v3_autoformer": "Autoformer", "v3_origstkf": "原稿方法"}
PROPOSED = "STKF"
BASE = ["Linear", "LightGBM", "BiGRU", "BiLSTM", "U-Net", "Transformer", "SAITS", "Autoformer", "原稿方法"]
ABL = ["STKF_base", "STKF_base+M1", "STKF_base+M1+M4(无锚点清洗)"]
ROLES = ["id_test", "spatial_blind", "official_hidden"]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def load() -> pd.DataFrame:
    d = pd.concat([pd.read_csv(f) for f in glob.glob(str(E / "part_*.csv"))])
    d = d[(d.variant == "net") & d.role.isin(ROLES)].drop_duplicates(["run", "role", "well", "scenario", "target"])
    d["m"] = d.run.str.replace(r"_s\d$", "", regex=True).map(KEY)
    return d[d.m.notna() & d.scenario.isin(SCEN)]


def sst_table():
    from rv2 import data, masks
    ds = data.load(); tm = masks.make_masks(ds)
    seg = {s.seg_id: s for w in ds.segments for s in ds.segments[w]}
    sst = {}
    for scen in SCEN14:
        vals = {}
        for sid, gap in tm[scen].items():
            s = seg[sid]; yt = ds.norm.y_inv(s.y)
            for t, tg in enumerate(data.TARGETS):
                vals.setdefault((ds.roles[s.well], tg), []).append(yt[gap & s.y_eval[:, t], t])
        for k, v in vals.items():
            v = np.concatenate(v); sst[(k[0], scen, k[1])] = ((v - v.mean()) ** 2).sum()
    return sst


def main():
    d = load()
    seeds = d.groupby("m").run.nunique().to_dict()
    md = ["# v7 冻结模型（STKF = v6b_m14）三测试集一次性评测\n",
          f"种子数：{seeds}。逐井 RMSE 先对种子平均，再取井均值；显著性为逐井配对 Wilcoxon（双侧）与配对 t 检验，"
          "同一场景×曲线内 Holm 校正。xnoise 场景只有部分基线有预测（见各表空格）。"]
    allS, allT = [], []
    rng = np.random.default_rng(0)
    for role in ROLES:
        x = d[d.role == role]
        w = x.groupby(["m", "scenario", "target", "well"]).rmse.mean().reset_index()
        rows = []
        for (m, s, t), g in w.groupby(["m", "scenario", "target"]):
            v = g.rmse.to_numpy()
            bs = rng.choice(v, (2000, len(v))).mean(1)
            rows.append({"role": role, "method": m, "scenario": s, "target": t, "n_wells": len(v),
                         "mean": v.mean(), "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5)})
        S = pd.DataFrame(rows); allS.append(S)
        tests = []
        for (s, t), g in w.groupby(["scenario", "target"]):
            P = g[g.m == PROPOSED].set_index("well").rmse
            if P.empty:
                continue
            fam = []
            for b in BASE + ABL:
                B = g[g.m == b].set_index("well").rmse
                c = P.index.intersection(B.index)
                if len(c) < 5:
                    continue
                diff = (P[c] - B[c]).to_numpy()
                pw = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
                pt = ttest_rel(P[c], B[c]).pvalue if np.any(diff != 0) else 1.0
                fam.append({"role": role, "scenario": s, "target": t, "vs": b, "n": len(c), "stkf": P[c].mean(),
                            "other": B[c].mean(), "rel_pct": 100 * (P[c].mean() / B[c].mean() - 1),
                            "wins": int((diff < 0).sum()), "p_wilcoxon": pw, "p_ttest": pt})
            for f, pa, pb in zip(fam, holm([f["p_wilcoxon"] for f in fam]), holm([f["p_ttest"] for f in fam])):
                f["p_wilcoxon_holm"], f["p_ttest_holm"] = pa, pb
            tests += fam
        T = pd.DataFrame(tests); allT.append(T)
        md.append(f"\n## {role}（{x.well.nunique()} 口井）\n")
        for grp, scs in (("14 个标准场景", SCEN14), ("8 个输入噪声场景", XN)):
            tb = T[T.vs.isin(BASE) & T.scenario.isin(scs)]
            ta = T[T.vs.isin(ABL) & T.scenario.isin(scs)]
            md.append(f"- {grp}，对基线：{len(tb)} 个比较中 STKF 均值更低 {int((tb.rel_pct < 0).sum())} 个，"
                      f"Wilcoxon-Holm p<0.05 更好 {int(((tb.rel_pct < 0) & (tb.p_wilcoxon_holm < 0.05)).sum())} 个、"
                      f"更差 {int(((tb.rel_pct > 0) & (tb.p_wilcoxon_holm < 0.05)).sum())} 个；"
                      f"t-Holm 更好 {int(((tb.rel_pct < 0) & (tb.p_ttest_holm < 0.05)).sum())} 个、"
                      f"更差 {int(((tb.rel_pct > 0) & (tb.p_ttest_holm < 0.05)).sum())} 个。")
            for ab in ABL:
                tt = ta[ta.vs == ab]
                md.append(f"  - 对 {ab}：{len(tt)} 个比较中更低 {int((tt.rel_pct < 0).sum())} 个，"
                          f"平均相对变化 {tt.rel_pct.mean():+.2f}%，Wilcoxon-Holm 显著更好 "
                          f"{int(((tt.rel_pct < 0) & (tt.p_wilcoxon_holm < 0.05)).sum())} / 更差 "
                          f"{int(((tt.rel_pct > 0) & (tt.p_wilcoxon_holm < 0.05)).sum())}。")
        sig = T[(T.rel_pct > 0) & (T.p_wilcoxon_holm < 0.05)]
        if len(sig):
            md.append("- STKF 显著更差（Wilcoxon-Holm）的比较：\n\n" + sig[["scenario", "target", "vs", "stkf", "other",
                      "rel_pct", "wins", "n", "p_wilcoxon_holm"]].round(4).to_markdown(index=False))
        for tg, dec in (("RHOB", 4), ("DTC", 3)):
            piv = S[S.target == tg].pivot(index="scenario", columns="method", values="mean").reindex(SCEN)
            cols = [c for c in [PROPOSED] + ABL + BASE if c in piv.columns]
            md.append(f"\n### {role} — {tg} RMSE（{'g/cm³' if tg == 'RHOB' else 'µs/ft'}）\n")
            md.append(piv[cols].round(dec).to_markdown())
    S = pd.concat(allS); T = pd.concat(allT)
    S.to_csv(E / "v7_test_summary.csv", index=False)
    T.to_csv(E / "v7_test_tests.csv", index=False)
    # 名次（14 标准场景，主对比 = STKF + 9 基线，RMSE 与 MAE）
    cell = d.groupby(["m", "role", "scenario", "target", "well"])[["rmse", "mae"]].mean().reset_index() \
        .groupby(["role", "scenario", "target", "m"])[["rmse", "mae"]].mean().reset_index()
    R = []
    for (role, sc, tg), g in cell[cell.scenario.isin(SCEN14) & cell.m.isin([PROPOSED] + BASE)].groupby(["role", "scenario", "target"]):
        for met in ("rmse", "mae"):
            s = g.set_index("m")[met].dropna().sort_values()
            sec = s.drop(PROPOSED).idxmin()
            R.append({"role": role, "scenario": sc, "target": tg, "metric": met, "rank": list(s.index).index(PROPOSED) + 1,
                      "best_other": sec, "stkf": s[PROPOSED], "other": s[sec], "gain_pct": 100 * (1 - s[PROPOSED] / s[sec])})
    R = pd.DataFrame(R); R.to_csv(E / "v7_test_ranking.csv", index=False)
    first = R[R["rank"] == 1]
    md.insert(2, f"\n**名次**：14 标准场景 × 2 曲线 × RMSE/MAE × 3 测试集 共 {len(R)} 项，STKF 第一 {len(first)} 项"
                 f"（{100 * len(first) / len(R):.0f}%），按测试集 {first.groupby('role').size().to_dict()}；"
                 f"夺冠项比第二名平均好 {first.gain_pct.mean():.1f}%。未夺冠项见 v7_test_ranking.csv。")
    # 池化总指标
    sst = sst_table()
    g = d[d.scenario.isin(SCEN14)].groupby(["m", "run", "role", "scenario", "target"])[["sse", "sae", "n"]].sum().reset_index()
    g = g.groupby(["m", "role", "scenario", "target"])[["sse", "sae", "n"]].mean().reset_index()
    g["sst"] = [sst[(r, s, t)] for r, s, t in zip(g.role, g.scenario, g.target)]
    O = []
    for scope, f in (("13 场景（不含整井缺失）", g.scenario != "S7_whole"), ("14 场景（含整井缺失，不含 Linear）", g.m != "Linear")):
        for (role, tg, m), h in g[f].groupby(["role", "target", "m"]):
            if h.scenario.nunique() < (13 if "13" in scope else 14):
                continue
            O.append({"scope": scope, "role": role, "target": tg, "model": m, "R2": 1 - h.sse.sum() / h.sst.sum(),
                      "RMSE": np.sqrt(h.sse.sum() / h.n.sum()), "MAE": h.sae.sum() / h.n.sum()})
    O = pd.DataFrame(O); O.to_csv(E / "v7_test_overall.csv", index=False)
    md.insert(3, "\n## 池化总指标\n")
    blocks = []
    for scope in O.scope.unique():
        for met in ("R2", "RMSE"):
            p = O[O.scope == scope].pivot_table(index="model", columns=["role", "target"], values=met)
            p = p.sort_values(p.columns[0], ascending=(met != "R2"))
            dec = {c: (4 if met == "R2" or c[1] == "RHOB" else 3) for c in p.columns}
            p = p.round(dec); p.columns = [f"{r} {t}" for r, t in p.columns]
            blocks.append(f"\n### {scope} — {met}\n" + p.to_markdown())
    md[4:4] = blocks
    # 宽表
    wide = S.pivot_table(index=["role", "scenario", "target"], columns="method", values="mean")
    wide = wide[[c for c in [PROPOSED] + ABL + BASE if c in wide.columns]]
    wide.to_csv(E / "v7_test_wide.csv")
    (E / "v7_test_tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md)[:6000])


if __name__ == "__main__":
    main()
