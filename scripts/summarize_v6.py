"""v6 正式结果汇总（冻结 v6b 为 STKF）：逐井（先对 5 个种子取平均）→ 井均值 + 按井 bootstrap 95% CI；
STKF 对每个基线与消融变体做逐井配对 Wilcoxon（双侧）+ 同一场景×曲线内 Holm 校正。

输入 reports/eval/part_*.csv（只取 variant=net）；输出 reports/eval/v6_summary_<role>.csv、v6_tests_<role>.csv、v6_tables.md。
v3_* 文件保留为 v3 阶段的历史结果，不覆盖。
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "reports" / "eval"
SCEN = ["S0_point", "S1_1m", "S1_3m", "S1_5m", "S1_10m", "S2_20m", "S2_50m", "S2_100m", "S3_natural",
        "S6_onesided_10m", "S6_onesided_50m", "S7_whole", "S1_5m_spiky", "S2_20m_spiky",
        "S2_20m_xn0.1", "S2_20m_xn0.2", "S2_20m_xn0.4", "S2_20m_xn0.8"]
KEY = {"v6b": "STKF", "v6a": "STKF_v6a", "v5_STKF_hw": "STKF_v5", "v5_STKF_w": "STKF_wstOnly", "v5_STKF_h": "STKF_noWST",
       "v3_STKF_noST": "STKF_noST", "v3_STKF_noKF": "STKF_noKF", "linear": "linear", "lgbm": "lgbm",
       "v3_bigru": "bigru", "v3_bilstm": "bilstm", "v3_unet1d": "unet1d", "v3_transformer": "transformer",
       "v3_saits": "saits", "v3_autoformer": "autoformer", "v3_origstkf": "origstkf"}
PROPOSED = "STKF"
BASE = ["linear", "lgbm", "bigru", "bilstm", "unet1d", "transformer", "saits", "autoformer", "origstkf"]
ABL = ["STKF_v6a", "STKF_v5", "STKF_wstOnly", "STKF_noWST", "STKF_noST", "STKF_noKF"]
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


def main():
    d = load()
    md = ["# v6 正式结果（STKF = v6b，5 种子；逐井 RMSE 先对种子平均，再取井均值）\n",
          "列名：STKF_v6a = 无残差桥；STKF_v5 = 旧版融合层；STKF_wstOnly = 只保留小波 ST；STKF_noWST = 无小波 ST；"
          "STKF_noST = 无任何 ST；STKF_noKF = 无 KF（旧 ST）。显著性见 v6_tests_<role>.csv。"]
    for role in ROLES:
        x = d[d.role == role]
        w = x.groupby(["m", "scenario", "target", "well"]).rmse.mean().reset_index()
        seeds = x.groupby("m").run.nunique()
        rng = np.random.default_rng(0)
        rows = []
        for (m, s, t), g in w.groupby(["m", "scenario", "target"]):
            v = g.rmse.to_numpy()
            bs = rng.choice(v, (2000, len(v))).mean(1)
            rows.append({"method": m, "scenario": s, "target": t, "n_wells": len(v), "n_seeds": int(seeds[m]),
                         "mean": v.mean(), "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5)})
        S = pd.DataFrame(rows)
        S.to_csv(E / f"v6_summary_{role}.csv", index=False)
        tests = []
        for (s, t), g in w.groupby(["scenario", "target"]):
            P = g[g.m == PROPOSED].set_index("well").rmse
            fam = []
            for b in BASE + ABL:
                B = g[g.m == b].set_index("well").rmse
                c = P.index.intersection(B.index)
                if len(c) < 5:
                    continue
                diff = (P[c] - B[c]).to_numpy()
                p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
                fam.append({"scenario": s, "target": t, "vs": b, "n": len(c), "stkf": P[c].mean(), "other": B[c].mean(),
                            "rel_pct": 100 * (P[c].mean() / B[c].mean() - 1), "wins": int((diff < 0).sum()), "p": p})
            for f, pa in zip(fam, holm([f["p"] for f in fam])):
                f["p_holm"] = pa
            tests += fam
        T = pd.DataFrame(tests)
        T.to_csv(E / f"v6_tests_{role}.csv", index=False)
        tb = T[T.vs.isin(BASE)]
        tb_ = T[T.vs.isin(ABL)]
        md.append(f"\n## {role}\n")
        md.append(f"- 对 {len(BASE)} 个基线：{len(tb)} 个比较中 STKF 均值更低 {int((tb.rel_pct < 0).sum())} 个，"
                  f"其中 Holm p<0.05 {int(((tb.rel_pct < 0) & (tb.p_holm < 0.05)).sum())} 个；"
                  f"STKF 显著更差 {int(((tb.rel_pct > 0) & (tb.p_holm < 0.05)).sum())} 个。")
        md.append(f"- 对 {len(ABL)} 个消融变体：{len(tb_)} 个比较中更低 {int((tb_.rel_pct < 0).sum())} 个，"
                  f"Holm 显著更好 {int(((tb_.rel_pct < 0) & (tb_.p_holm < 0.05)).sum())} 个，"
                  f"显著更差 {int(((tb_.rel_pct > 0) & (tb_.p_holm < 0.05)).sum())} 个。")
        sig_worse = T[(T.rel_pct > 0) & (T.p_holm < 0.05)]
        if len(sig_worse):
            md.append("- STKF 显著更差的比较：\n\n" + sig_worse[["scenario", "target", "vs", "stkf", "other", "rel_pct", "wins", "n", "p_holm"]]
                      .round(4).to_markdown(index=False))
        for tg, dec in (("RHOB", 4), ("DTC", 3)):
            piv = S[S.target == tg].pivot(index="scenario", columns="method", values="mean").reindex(SCEN)
            cols = [c for c in BASE + [PROPOSED] + ABL if c in piv.columns]
            md.append(f"\n### {role} — {tg} RMSE（{'g/cm³' if tg == 'RHOB' else 'µs/ft'}）\n")
            md.append(piv[cols].round(dec).to_markdown())
    (E / "v6_tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md)[:5000])


if __name__ == "__main__":
    main()
