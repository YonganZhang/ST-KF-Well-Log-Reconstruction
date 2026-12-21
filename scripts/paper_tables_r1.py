"""R1 稿件表格（LaTeX 片段）：全部数字读自 reports/eval 下的冻结评测文件，不手抄。
输出 paper_r1/tables/*.tex 与 paper_r1/tables/supp_*.tex。用法: .venv/bin/python scripts/paper_tables_r1.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "reports" / "eval"
OUT = ROOT / "paper_r1" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

DISP = {"STKF": "ST-KF", "Transformer": "Transformer", "SAITS": "SAITS", "BiGRU": "BiGRU", "U-Net": "U-Net",
        "BiLSTM": "BiLSTM", "Linear": "Linear interp.", "LightGBM": "LightGBM", "Autoformer": "Autoformer",
        "原稿方法": "ST-KF-Autoformer$^\\ddagger$"}
MAIN = list(DISP)
ROLES = [("id_test", "In-distribution (18)"), ("spatial_blind", "Spatially blind (10)"),
         ("official_hidden", "Official hidden (10)")]
SCN = {"S0_point": "Point (1--3 samples)", "S1_1m": "1 m", "S1_3m": "3 m", "S1_5m": "5 m", "S1_10m": "10 m",
       "S2_20m": "20 m", "S2_50m": "50 m", "S2_100m": "100 m", "S3_natural": "Natural pattern",
       "S6_onesided_10m": "One-sided 10 m", "S6_onesided_50m": "One-sided 50 m", "S7_whole": "Whole well",
       "S1_5m_spiky": "5 m, spiky anchors", "S2_20m_spiky": "20 m, spiky anchors"}
XN = [f"{b}_xn{v}" for b in ("S2_20m", "S7_whole") for v in ("0.1", "0.2", "0.4", "0.8")]
XNAME = {f"{b}_xn{v}": f"{'20 m' if b == 'S2_20m' else 'Whole well'}, noise {v}" for b in ("S2_20m", "S7_whole")
         for v in ("0.1", "0.2", "0.4", "0.8")}


def fmt(v, tg):
    return "--" if pd.isna(v) else (f"{v:.4f}" if tg == "RHOB" else f"{v:.3f}")


def table_overall():
    O = pd.read_csv(E / "v7_test_overall.csv")
    O = O[O.scope.str.startswith("13")]
    lines = []
    for m in MAIN:
        cells = []
        for r, _ in ROLES:
            for tg in ("RHOB", "DTC"):
                h = O[(O.role == r) & (O.target == tg)].set_index("model")
                h = h.loc[[k for k in MAIN if k in h.index]]
                rm, r2 = h.loc[m, "RMSE"], h.loc[m, "R2"]
                b1, b2 = h.RMSE.idxmin() == m, h.R2.idxmax() == m
                s1 = fmt(rm, tg); s2 = f"{r2:.3f}"
                cells += [f"\\textbf{{{s1}}}" if b1 else s1, f"\\textbf{{{s2}}}" if b2 else s2]
        lines.append(DISP[m] + " & " + " & ".join(cells) + r" \\")
    (OUT / "tab1_overall.tex").write_text("\n".join(lines) + "\n")


def table_scen(role, out, scen):
    W = pd.read_csv(E / "v7_test_wide.csv")
    T = pd.read_csv(E / "v7_test_tests.csv")
    cols = ["STKF", "Transformer", "SAITS", "BiGRU", "U-Net", "Linear"]
    lines = []
    for sc in scen:
        cells = []
        for tg in ("RHOB", "DTC"):
            row = W[(W.role == role) & (W.scenario == sc) & (W.target == tg)]
            if row.empty:
                cells += ["--"] * len(cols); continue
            row = row.iloc[0]
            vals = {c: row.get(c, np.nan) for c in cols}
            best = min((v, c) for c, v in vals.items() if not pd.isna(v))[1]
            for c in cols:
                s = fmt(vals[c], tg)
                if c != "STKF" and not pd.isna(vals[c]):
                    t = T[(T.role == role) & (T.scenario == sc) & (T.target == tg) & (T.vs == c)]
                    if not t.empty and t.p_wilcoxon_holm.iloc[0] < 0.05:
                        s += "$^{*}$" if t.stkf.iloc[0] < t.other.iloc[0] else "$^{\\dagger}$"
                cells.append(f"\\textbf{{{s}}}" if c == best else s)
        lines.append((SCN.get(sc) or XNAME[sc]) + " & " + " & ".join(cells) + r" \\")
    (OUT / out).write_text("\n".join(lines) + "\n")


def table_ablation():
    W = pd.read_csv(E / "v7_test_wide.csv")
    grp = lambda s: ("le1" if s in ("S0_point", "S1_1m") else "xn" if "_xn" in s else "whole" if s == "S7_whole"
                     else "spiky" if "spiky" in s else "mid")
    W["g"] = W.scenario.map(grp)
    var = [("STKF_base+M1+M4(无锚点清洗)", "w/o anchor bridge cleaning"),
           ("STKF_base+M1", "w/o anchor cleaning and Firm-IRLS"),
           ("STKF_base", "w/o all inference-time modules")]
    G = W.groupby(["role", "target", "g"])[["STKF"] + [v for v, _ in var]].mean()
    lines = []
    for v, name in var:
        d = (100 * (G[v] / G["STKF"] - 1)).groupby(["target", "g"]).mean()
        cells = [f"{d.loc[(tg, g)]:+.1f}" for g in ("le1", "mid", "whole", "spiky", "xn") for tg in ("RHOB", "DTC")]
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    (OUT / "tab3a_ablation_inference.tex").write_text("\n".join(lines) + "\n")
    A = pd.read_csv(E / "final_ablation.csv")
    gm = {"极短(≤1m)": "le1", "3–100m 缺失段": "mid", "整井缺失": "whole", "观测含尖峰": "spiky", "输入含噪(4档×2)": "xn"}
    A["g"] = A.group.map(gm)
    rows = [("STKF-无残差桥(v6a)", "w/o distance-gated bridge"),
            ("STKF-旧版融合(v5)", "coupled $q_t$ and smoothed-residual outlier test"),
            ("STKF-只保留小波ST", "w/o innovation shrinkage (wavelet only)"),
            ("STKF-无小波ST", "w/o input wavelet shrinkage$^\\S$"),
            ("STKF-无任何ST", "w/o any shrinkage"),
            ("STKF-无KF(旧ST)", "w/o Kalman fusion$^\\S$")]
    lines = []
    for c, name in rows:
        d = A.groupby(["target", "g"])[c + "(Δ%)"].mean()
        cells = [("--" if pd.isna(d.get((tg, g), np.nan)) else f"{d.loc[(tg, g)]:+.1f}")
                 for g in ("le1", "mid", "whole", "spiky", "xn") for tg in ("RHOB", "DTC")]
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    (OUT / "tab3b_ablation_training.tex").write_text("\n".join(lines) + "\n")


def table_cost():
    C = pd.read_csv(E / "cost_table.csv")
    R1 = pd.read_csv(E / "cost_table_r1.csv").set_index("model")
    name = {"STKF (v6b)": "ST-KF w/o inference-time modules", "Transformer": "Transformer", "SAITS": "SAITS",
            "BiGRU": "BiGRU", "BiLSTM": "BiLSTM", "U-Net": "U-Net"}
    O = pd.read_csv(E / "v7_test_overall.csv")
    o = O[O.scope.str.startswith("13") & (O.target == "DTC")].groupby("model").RMSE.mean()
    lines = [f"ST-KF (frozen) & {int(R1.loc['ST-KF (frozen, inference-time modules on)', 'params']):,} & "
             f"{C.loc[C.model == 'STKF (v6b)', 'train_min_mean'].iloc[0]:.1f} & "
             f"{R1.loc['ST-KF (frozen, inference-time modules on)', 'infer_ms_per_well']:.1f}$^\\P$ & {o['STKF']:.3f}" + r" \\"]
    for k, v in name.items():
        r = C[C.model == k].iloc[0]
        rm = o["STKF_base"] if k == "STKF (v6b)" else o[k]
        lines.append(f"{v} & {int(r.params):,} & {r.train_min_mean:.1f} $\\pm$ {r.train_min_sd:.1f} & "
                     f"{r.infer_ms_per_well:.1f} & {rm:.3f}" + r" \\")
    (OUT / "tab4_cost.tex").write_text("\n".join(lines) + "\n")
    note = (f"% session-2 latencies: ST-KF frozen {R1.iloc[0].infer_ms_per_well:.2f} ms, same weights w/o modules "
            f"{R1.iloc[1].infer_ms_per_well:.2f} ms, Transformer {R1.iloc[2].infer_ms_per_well:.2f} ms\n")
    (OUT / "tab4_cost_note.tex").write_text(note)


def table_taranaki():
    M = pd.read_csv(E / "taranaki_full_metrics.csv")
    T = pd.read_csv(E / "taranaki_full_tests.csv")
    mods = [("STKF", "ST-KF"), ("Transformer", "Transformer"), ("SAITS", "SAITS"), ("BiGRU", "BiGRU"),
            ("Linear", "Linear interp."), ("LightGBM", "LightGBM")]
    sc = ["S1_5m", "S2_20m", "S3_natural", "S7_whole"]
    lines = []
    for m, nm in mods:
        cells = []
        for s in sc:
            for tg in ("RHOB", "DTC"):
                h = M[(M.scenario == s) & (M.target == tg)].set_index("model")
                h = h.loc[[k for k, _ in mods if k in h.index]]
                if m not in h.index:
                    cells.append("--"); continue
                v = fmt(h.loc[m, "rmse_wellmean"], tg)
                if m != "STKF":
                    t = T[(T.scenario == s) & (T.target == tg) & (T.vs == m)]
                    if not t.empty and t.p_holm.iloc[0] < 0.05:
                        v += "$^{*}$" if t.stkf.iloc[0] < t.other.iloc[0] else "$^{\\dagger}$"
                cells.append(f"\\textbf{{{v}}}" if h.rmse_wellmean.idxmin() == m else v)
        lines.append(nm + " & " + " & ".join(cells) + r" \\")
    (OUT / "tab5_taranaki.tex").write_text("\n".join(lines) + "\n")


def supp_full():
    W = pd.read_csv(E / "v7_test_wide.csv")
    S = pd.read_csv(E / "v7_test_summary.csv")
    cols = ["STKF", "STKF_base", "STKF_base+M1", "STKF_base+M1+M4(无锚点清洗)", "Linear", "LightGBM", "BiGRU",
            "BiLSTM", "U-Net", "Transformer", "SAITS", "Autoformer", "原稿方法"]
    for r, _ in ROLES:
        for tg in ("RHOB", "DTC"):
            lines = []
            for sc in list(SCN) + XN:
                row = W[(W.role == r) & (W.scenario == sc) & (W.target == tg)]
                if row.empty:
                    continue
                row = row.iloc[0]
                vals = [row.get(c, np.nan) for c in cols]
                best = np.nanmin([v for c, v in zip(cols, vals) if c in MAIN])
                cells = [("\\textbf{" + fmt(v, tg) + "}") if (c in MAIN and v == best) else fmt(v, tg)
                         for c, v in zip(cols, vals)]
                lines.append((SCN.get(sc) or XNAME[sc]) + " & " + " & ".join(cells) + r" \\")
            (OUT / f"supp_full_{r}_{tg}.tex").write_text("\n".join(lines) + "\n")
    # ST-KF 与 95% bootstrap CI
    for r, _ in ROLES:
        lines = []
        for sc in list(SCN) + XN:
            cells = []
            for tg in ("RHOB", "DTC"):
                h = S[(S.role == r) & (S.method == "STKF") & (S.scenario == sc) & (S.target == tg)]
                cells.append("--" if h.empty else f"{fmt(h['mean'].iloc[0], tg)} [{fmt(h.ci_lo.iloc[0], tg)}, {fmt(h.ci_hi.iloc[0], tg)}]")
            lines.append((SCN.get(sc) or XNAME[sc]) + " & " + " & ".join(cells) + r" \\")
        (OUT / f"supp_ci_{r}.tex").write_text("\n".join(lines) + "\n")
    # 配对检验
    T = pd.read_csv(E / "v7_test_tests.csv")
    T = T[T.vs.isin(MAIN)]
    for r, _ in ROLES:
        lines = []
        for _, x in T[T.role == r].iterrows():
            nm = SCN.get(x.scenario) or XNAME.get(x.scenario, x.scenario)
            lines.append(f"{nm} & {x.target} & {DISP[x.vs]} & {x.rel_pct:+.1f} & {int(x.wins)}/{int(x.n)} & "
                         f"{x.p_wilcoxon_holm:.2g} & {x.p_ttest_holm:.2g}" + r" \\")
        (OUT / f"supp_tests_{r}.tex").write_text("\n".join(lines) + "\n")
    TT = pd.read_csv(E / "taranaki_full_tests.csv")
    lines = [f"{x.scenario.replace('_', ' ')} & {x.target} & {DISP.get(x.vs, x.vs.replace('STKF-base', 'ST-KF w/o inf. modules'))} & "
             f"{x.rel:+.1f} & {int(x.wins)}/{int(x.n)} & {x.p_holm:.2g}" + r" \\" for _, x in TT.iterrows()]
    (OUT / "supp_taranaki_tests.tex").write_text("\n".join(lines) + "\n")


table_overall()
table_scen("official_hidden", "tab2_official_hidden.tex", list(SCN) + ["S2_20m_xn0.4", "S7_whole_xn0.4"])
for r in ("id_test", "spatial_blind"):
    table_scen(r, f"supp_tab2_{r}.tex", list(SCN) + ["S2_20m_xn0.4", "S7_whole_xn0.4"])
table_ablation()
table_cost()
table_taranaki()
supp_full()
print(sorted(p.name for p in OUT.iterdir()))


def supp_taranaki_meta():
    M = pd.read_csv(E / "taranaki_full_metrics.csv")
    m = M[M.model == "STKF"]
    lines = [f"{SCN.get(x.scenario, x.scenario)} & {x.target} & {int(x.n_wells)} & {fmt(x.rmse_wellmean, x.target)} & "
             f"{fmt(x.mae_pooled, x.target)} & {x.r2_pooled:.3f}" + r" \\" for _, x in m.iterrows()]
    (OUT / "supp_taranaki_meta.tex").write_text("\n".join(lines) + "\n")


supp_taranaki_meta()
