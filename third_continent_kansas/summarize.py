"""Compile only complete KGS cohorts. Primary aggregation matches the R1 Taranaki implementation."""

from infer import D, FAMS, SC, data, inputs, norm
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, ttest_rel
from statsmodels.stats.multitest import multipletests
import argparse


def evaluate(lgb):
    fams = list(FAMS) + (["LightGBM"] if lgb else [])
    rows = []
    wells = pd.read_csv(D / "wells.csv", dtype={"well": str}).query("use")
    cov = pd.read_csv(D / "coverage.csv", dtype={"well": str}).set_index(["well", "scenario", "target"]).n
    for w in wells.well:
        s = inputs(w)
        yt = norm.y_inv(s.y)
        for f in fams:
            for sd in [0] if f == "Linear" else range(5):
                file = D / "pred" / f"{f}_{sd}_{w}.npz"
                with np.load(file) as preds:
                    expected = set()
                    for sc in SC:
                        if sc == "S7_whole" and f == "Linear":
                            continue
                        for j, t in enumerate(data.TARGETS):
                            m = getattr(s, sc) & s.y_eval[:, j]
                            n = m.sum()
                            assert n == cov.loc[(w, sc, t)]
                            if not n:
                                continue
                            key = sc + "_" + t
                            expected.add(key)
                            y = yt[m, j]
                            p = preds[key]
                            assert p.shape == y.shape and np.isfinite(p).all()
                            e = p - y
                            rows.append(
                                dict(
                                    well=w,
                                    scenario=sc,
                                    target=t,
                                    model=f,
                                    seed=sd,
                                    n=n,
                                    sse=e @ e,
                                    sae=np.abs(e).sum(),
                                    sy=y.sum(),
                                    sy2=y @ y,
                                    rmse=np.sqrt(e @ e / n),
                                    mae=np.abs(e).mean(),
                                )
                            )
                    assert set(preds.files) == expected
    d = pd.DataFrame(rows)
    d.to_csv(D / "raw_scores.csv", index=False)
    ix = ["well", "scenario", "target", "model"]
    g = d.groupby(ix)
    a = (
        g[["n", "sse", "sae", "sy", "sy2", "rmse", "mae"]]
        .mean()
        .rename(columns={"rmse": "mean_seed_rmse", "mae": "mean_seed_mae"})
    )
    a["seeds"] = g.size()
    a["rmse"] = np.sqrt(a.sse / a.n)
    a = a.reset_index()
    assert (a.seeds == np.where(a.model == "Linear", 1, 5)).all()
    a.to_csv(D / "well_scores.csv", index=False)
    tests = []
    metrics = []
    rng = np.random.default_rng(0)
    for (sc, t), b in a.groupby(["scenario", "target"]):
        for f, x in b.groupby("model"):
            v = x.rmse.values
            lo, hi = np.percentile(rng.choice(v, (2000, len(v))).mean(axis=1), [2.5, 97.5])
            metrics.append(
                dict(
                    scenario=sc,
                    target=t,
                    model=f,
                    wells=len(x),
                    points=int(x.n.sum()),
                    rmse=v.mean(),
                    ci025=lo,
                    ci975=hi,
                    mean_seed_rmse=x.mean_seed_rmse.mean(),
                    mae_well=x.mean_seed_mae.mean(),
                    mae_pooled=x.sae.sum() / x.n.sum(),
                    r2_pooled=1 - x.sse.sum() / (x.sy2.sum() - x.sy.sum() ** 2 / x.n.sum()),
                )
            )
        z = b.pivot(index="well", columns="model", values="rmse")
        assert not z.isna().any().any()
        for f in z.columns.drop("STKF"):
            p = z.STKF.to_numpy()
            q = z[f].to_numpy()
            delta = p - q
            lo, hi = np.percentile(rng.choice(delta, (2000, len(delta))).mean(axis=1), [2.5, 97.5])
            tests.append(
                dict(
                    scenario=sc,
                    target=t,
                    vs=f,
                    n=len(p),
                    STKF=p.mean(),
                    other=q.mean(),
                    delta=delta.mean(),
                    delta_ci025=lo,
                    delta_ci975=hi,
                    STKF_gain_pct=100 * (1 - p.mean() / q.mean()),
                    wins=(p < q).sum(),
                    p_wilcoxon=wilcoxon(p, q, alternative="two-sided").pvalue,
                    p_t=ttest_rel(p, q).pvalue,
                )
            )
    T = pd.DataFrame(tests)
    for col in ["p_wilcoxon", "p_t"]:
        T[col + "_holm"] = T.groupby(["scenario", "target"])[col].transform(
            lambda x: multipletests(x, method="holm")[1]
        )
    T.to_csv(D / "tests.csv", index=False)
    A = pd.DataFrame(metrics)
    A.to_csv(D / "metrics.csv", index=False)
    print(A.pivot(index=["scenario", "target"], columns="model", values="rmse").to_string())
    print(
        T[["scenario", "target", "vs", "n", "wins", "STKF_gain_pct", "p_wilcoxon_holm"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-lgb", action="store_true")
    evaluate(ap.parse_args().include_lgb)
