"""Recompute pooled metrics and paired tests from published well aggregates."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from statsmodels.stats.multitest import multipletests

import summarize_v7 as force

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"
KEY = ["role", "scenario", "target"]
OT = {"ot_stkf_m14": "STKF", "ot_transformer_frz": "Transformer",
      "ot_saits_frz": "SAITS", "ot_bigru_frz": "BiGRU", "linear": "Linear"}


def read(name):
    return pd.read_csv(DATA / name, float_precision="round_trip")


def check_frame(actual, filename, keys):
    ref = read(filename).set_index(keys).sort_index()
    got = actual.set_index(keys).sort_index()
    assert ref.index.is_unique and got.index.is_unique
    pd.testing.assert_frame_equal(got[ref.columns], ref, atol=1e-10, rtol=1e-10, check_dtype=False)
    print("OK", filename, len(ref))


def check(prefix, names):
    stem = "ot" if prefix == "ot" else "v7_test"
    d = read(prefix + "_per_well.csv.gz")
    d["model"] = d.run.str.replace(r"_s\d+$", "", regex=True).map(names)
    d = d.dropna(subset=["model"])
    assert not d.duplicated(KEY + ["well", "run"]).any()
    np.testing.assert_allclose(np.sqrt(d.sse/d.n), d.rmse, atol=1e-12)
    wells = d.groupby(KEY + ["well", "model"]).rmse.mean().unstack()
    cells = wells.groupby(level=KEY).mean().reset_index()
    if stem == "v7_test":
        # The bootstrap generator is shared in the original cohort order.
        rng = np.random.default_rng(0)
        ci = []
        for role in force.ROLES:
            block = wells.xs(role, level="role")
            for method in sorted(block.columns):
                for (scenario, target), group in block.groupby(level=["scenario","target"]):
                    values = group[method].dropna().to_numpy()
                    if not len(values):
                        continue
                    lo, hi = np.percentile(rng.choice(values, (2000,len(values))).mean(1), [2.5,97.5])
                    ci.append(dict(role=role, method=method, scenario=scenario, target=target,
                                   n_wells=len(values), mean=values.mean(), ci_lo=lo, ci_hi=hi))
        check_frame(pd.DataFrame(ci), "v7_test_summary.csv", KEY+["method"])
        cells.columns.name = None
        check_frame(cells, "v7_test_wide.csv", KEY)
    else:
        summary = (d.groupby(KEY + ["well", "model"])[["rmse","mae"]].mean()
                   .groupby(level=KEY+["model"]).agg(n_wells=("rmse","size"),
                   rmse_wellmean=("rmse","mean"),mae_wellmean=("mae","mean")).reset_index())
        check_frame(summary.rename(columns={"model":"method"}), "ot_summary.csv", KEY+["method"])
        counts = d[d.model=="STKF"].groupby(KEY+["well"]).n.mean().groupby(level=KEY)
        check_frame(counts.agg(n_points="sum", n_wells="size").reset_index(), "ot_counts_masked.csv", KEY)

    tests = []
    for key, group in wells.groupby(level=KEY):
        family = []
        for name in group.columns.drop("STKF"):
            pair = group[["STKF", name]].dropna()
            if len(pair) < 5:
                continue
            a, b = pair.values.T
            delta = a - b
            family.append(dict(zip(KEY, key), vs=name, n=len(pair), stkf=a.mean(),
                               other=b.mean(), rel_pct=100*(a.mean()/b.mean()-1),
                               wins=int((a < b).sum()),
                               p_wilcoxon=wilcoxon(delta).pvalue if delta.any() else 1.,
                               p_ttest=ttest_rel(a,b).pvalue if delta.any() else 1.))
        for col in ("p_wilcoxon", "p_ttest"):
            adjusted = multipletests([r[col] for r in family], method="holm")[1]
            for row, value in zip(family, adjusted):
                row[col + "_holm"] = value
        tests.extend(family)
    tests = pd.DataFrame(tests)
    check_frame(tests, stem + "_tests.csv", KEY + ["vs"])
    if prefix == "force":
        external = tests[tests.vs.isin(force.BASE)]
        check_frame(external, "tests_942.csv", KEY + ["vs"])
        sig = external[external.p_wilcoxon_holm < .05]
        assert (len(tests),len(external),sum(sig.rel_pct<0),sum(sig.rel_pct>0)) == (1338,942,794,1)
    else:
        assert len(tests[tests.scenario != "S7_whole"]) == 312

    # Sum errors within a seed, average seeds, then pool across scenarios.
    g = (d[d.scenario.isin(force.SCEN14)].groupby(KEY+["model","run"])[["sse","sae","n"]]
         .sum().groupby(level=KEY+["model"]).mean().reset_index())
    g = g.merge(read(prefix+"_sst.csv"),on=KEY,validate="many_to_one")
    overall = read(stem+"_overall.csv")
    rebuilt = []
    for scope in overall.scope.unique():
        count = int(scope[:2])
        used = g[g.scenario!="S7_whole"] if count == 13 else g[g.model!="Linear"]
        for (role,t,m), h in used.groupby(["role","target","model"]):
            if h.scenario.nunique() != count:
                continue
            rebuilt.append(dict(scope=scope, role=role, target=t, model=m, n_scenarios=count,
                                R2=1-h.sse.sum()/h.sst.sum(), RMSE=np.sqrt(h.sse.sum()/h.n.sum()),
                                MAE=h.sae.sum()/h.n.sum()))
    check_frame(pd.DataFrame(rebuilt), stem+"_overall.csv", ["scope","role","target","model"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable checks.")
    check("force", force.KEY)
    check("ot", OT)
    subprocess.run([sys.executable, str(ROOT/"third_continent_kansas/verify.py"), "--tables-only"], check=True)
