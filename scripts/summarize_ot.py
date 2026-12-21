"""泛化实验（目标 NPHI/PEF，RV2_TARGETS=nphi_pef）三测试集一次性评测汇总，统计口径同 scripts/summarize_v7.py。

逐井 RMSE 先对种子平均 → 井均值；STKF 对每个对比方法逐井配对 Wilcoxon（双侧）与配对 t，同一场景×曲线内 Holm 校正；
池化 R²/RMSE/MAE（13 个有锚点场景，不含整井缺失）；名次（14 标准场景 × 2 曲线 × RMSE/MAE）。
输入 reports/other_targets/part_*.csv（variant=net）；输出 reports/other_targets/ot_*.csv 与 RESULTS_tables.md。
用法: RV2_TARGETS=nphi_pef .venv/bin/python scripts/summarize_ot.py
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rv2 import data, masks  # noqa: E402

assert os.environ.get("RV2_TARGETS") == "nphi_pef", "需 RV2_TARGETS=nphi_pef"
E = ROOT / "reports" / "other_targets"
SCEN14 = ["S0_point", "S1_1m", "S1_3m", "S1_5m", "S1_10m", "S2_20m", "S2_50m", "S2_100m", "S3_natural",
          "S6_onesided_10m", "S6_onesided_50m", "S7_whole", "S1_5m_spiky", "S2_20m_spiky"]
KEY = {"ot_stkf_m14": "STKF", "ot_transformer_frz": "Transformer", "ot_saits_frz": "SAITS", "ot_bigru_frz": "BiGRU", "linear": "Linear"}
PROPOSED = "STKF"
BASE = ["Transformer", "SAITS", "BiGRU", "Linear"]
ROLES = ["id_test", "spatial_blind", "official_hidden"]
TG = data.TARGETS


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def load() -> pd.DataFrame:
    d = pd.concat([pd.read_csv(f) for f in glob.glob(str(E / "part_*.csv"))])
    d = d[(d.variant == "net") & d.role.isin(ROLES)].drop_duplicates(["run", "role", "well", "scenario", "target"])
    d["m"] = d.run.str.replace(r"_s\d$", "", regex=True).map(KEY)
    return d[d.m.notna() & d.scenario.isin(SCEN14)]


def main():
    d = load()
    ds = data.load(); tm = masks.make_masks(ds)
    seg = {s.seg_id: s for w in ds.segments for s in ds.segments[w]}
    sst, cnt = {}, []
    for scen in SCEN14:
        vals = {}
        for sid, gap in tm[scen].items():
            s = seg[sid]; yt = ds.norm.y_inv(s.y)
            for t, tg in enumerate(TG):
                vals.setdefault((ds.roles[s.well], tg), []).append((s.well, yt[gap & s.y_eval[:, t], t]))
        for (r, tg), v in vals.items():
            a = np.concatenate([x for _, x in v]); sst[(r, scen, tg)] = ((a - a.mean()) ** 2).sum()
            cnt.append({"role": r, "scenario": scen, "target": tg, "n_points": len(a),
                        "n_wells": len({w for w, x in v if len(x)})})
    C = pd.DataFrame(cnt); C.to_csv(E / "ot_counts_masked.csv", index=False)
    # 测试井全部可评估点（不依赖场景）
    base_cnt = []
    for r in ROLES:
        for t, tg in enumerate(TG):
            n = {w: int(sum(s.y_eval[:, t].sum() for s in ds.segments[w])) for w in ds.wells(r)}
            base_cnt.append({"role": r, "target": tg, "n_wells_in_set": len(n), "n_wells_evaluable": sum(v > 0 for v in n.values()),
                             "n_eval_points": sum(n.values())})
    B = pd.DataFrame(base_cnt); B.to_csv(E / "ot_counts_evaluable.csv", index=False)

    allS, allT = [], []
    for role in ROLES:
        w = d[d.role == role].groupby(["m", "scenario", "target", "well"])[["rmse", "mae"]].mean().reset_index()
        for (m, s, t), g in w.groupby(["m", "scenario", "target"]):
            allS.append({"role": role, "method": m, "scenario": s, "target": t, "n_wells": len(g),
                         "rmse_wellmean": g.rmse.mean(), "mae_wellmean": g.mae.mean()})
        for (s, t), g in w.groupby(["scenario", "target"]):
            P = g[g.m == PROPOSED].set_index("well").rmse
            if P.empty:
                continue
            fam = []
            for b in BASE:
                Bm = g[g.m == b].set_index("well").rmse
                c = P.index.intersection(Bm.index)
                if len(c) < 5:
                    continue
                diff = (P[c] - Bm[c]).to_numpy()
                pw = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
                pt = ttest_rel(P[c], Bm[c]).pvalue if np.any(diff != 0) else 1.0
                fam.append({"role": role, "scenario": s, "target": t, "vs": b, "n": len(c), "stkf": P[c].mean(),
                            "other": Bm[c].mean(), "rel_pct": 100 * (P[c].mean() / Bm[c].mean() - 1),
                            "wins": int((diff < 0).sum()), "p_wilcoxon": pw, "p_ttest": pt})
            for f, pa, pb in zip(fam, holm([f["p_wilcoxon"] for f in fam]), holm([f["p_ttest"] for f in fam])):
                f["p_wilcoxon_holm"], f["p_ttest_holm"] = pa, pb
            allT += fam
    S = pd.DataFrame(allS); T = pd.DataFrame(allT)
    S.to_csv(E / "ot_summary.csv", index=False); T.to_csv(E / "ot_tests.csv", index=False)

    cell = d.groupby(["m", "role", "scenario", "target", "well"])[["rmse", "mae"]].mean().reset_index() \
        .groupby(["role", "scenario", "target", "m"])[["rmse", "mae"]].mean().reset_index()
    R = []
    for (role, sc, tg), g in cell.groupby(["role", "scenario", "target"]):
        for met in ("rmse", "mae"):
            s = g.set_index("m")[met].dropna().sort_values()
            if PROPOSED not in s.index:
                continue
            sec = s.drop(PROPOSED).idxmin()
            R.append({"role": role, "scenario": sc, "target": tg, "metric": met, "n_methods": len(s),
                      "rank": list(s.index).index(PROPOSED) + 1, "best_other": sec, "stkf": s[PROPOSED],
                      "other": s[sec], "gain_pct": 100 * (1 - s[PROPOSED] / s[sec])})
    R = pd.DataFrame(R); R.to_csv(E / "ot_ranking.csv", index=False)

    g = d.groupby(["m", "run", "role", "scenario", "target"])[["sse", "sae", "n"]].sum().reset_index()
    g = g.groupby(["m", "role", "scenario", "target"])[["sse", "sae", "n"]].mean().reset_index()
    g["sst"] = [sst[(r, s, t)] for r, s, t in zip(g.role, g.scenario, g.target)]
    O = []
    for scope, f in (("13 anchored scenarios (excl. whole-well)", g.scenario != "S7_whole"),
                     ("14 scenarios (incl. whole-well, excl. Linear)", g.m != "Linear")):
        for (role, tg, m), h in g[f].groupby(["role", "target", "m"]):
            O.append({"scope": scope, "role": role, "target": tg, "model": m, "n_scenarios": h.scenario.nunique(),
                      "R2": 1 - h.sse.sum() / h.sst.sum(), "RMSE": np.sqrt(h.sse.sum() / h.n.sum()), "MAE": h.sae.sum() / h.n.sum()})
    O = pd.DataFrame(O); O.to_csv(E / "ot_overall.csv", index=False)

    # 全部数字合并为一个长表 CSV
    allnum = pd.concat([O.assign(table="overall"), S.assign(table="scenario_wellmean"), T.assign(table="tests"),
                        R.assign(table="ranking"), B.assign(table="counts_evaluable"), C.assign(table="counts_masked")],
                       ignore_index=True)
    allnum.to_csv(E / "RESULTS_all_numbers.csv", index=False)
    print(O.to_string()); print(R.groupby(["role"])["rank"].apply(lambda x: (x == 1).sum()))


if __name__ == "__main__":
    main()
