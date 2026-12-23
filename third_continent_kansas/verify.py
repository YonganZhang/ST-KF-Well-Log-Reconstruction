"""Check paired tables, full coverage, exact data IDs, target masking, per-seed SSE and reference Linear."""

from pathlib import Path
import pandas as pd, numpy as np, json, hashlib
from scipy.stats import wilcoxon
from scipy.spatial.distance import pdist
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from statsmodels.stats.multitest import multipletests

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--tables-only", action="store_true", help="Check published statistics without local LAS or predictions")
tables_only = parser.parse_args().tables_only
D = Path(__file__).resolve().parent
w = pd.read_csv(D / "linkage.csv", dtype={"well": str})
assert (
    len(w)
    == w.KGS_ID.nunique()
    == w.well.nunique()
    == len(w[["Latitude", "Longitude"]].drop_duplicates())
    == 66
)
assert w.match.all()
x, y = np.deg2rad(w.Longitude), np.deg2rad(w.Latitude)
p = np.c_[np.cos(x) * np.cos(y), np.sin(x) * np.cos(y), np.sin(y)]
km = 12742 * np.arcsin(pdist(p) * 0.5)
nclusters, cluster = connected_components(squareform(km) < 3, directed=False)
print("Min spacing km, <3 km pairs, connected clusters", km.min(), (km < 3).sum(), nclusters)
cl = dict(zip(w.well, cluster))
for line in (D / "frozen.sha256").read_text().splitlines():
    h, f = line.split("  ")
    assert hashlib.sha256((D.parent / f).read_bytes()).hexdigest() == h
print("Frozen hashes pass")
q = pd.read_csv(D / "coverage.csv", dtype={"well": str}).query("n>0")
r = pd.read_csv(D / "raw_scores.csv", dtype={"well": str})
a = pd.read_csv(D / "metrics.csv")
z = pd.read_csv(D / "tests.csv")
norm = json.loads((D / "norm.json").read_text())
expected = {"Linear", "STKF", "Transformer", "SAITS", "BiGRU", "UNet"}
if "LightGBM" in r.model.unique():
    expected.add("LightGBM")
assert set(r.model) == expected
assert not r.duplicated(["well", "model", "seed", "scenario", "target"]).any()
for f, g in r.groupby("model"):
    for sd, rows in g.groupby("seed"):
        ix = ["well", "scenario", "target", "n"]
        ref = q[q.scenario != "S7_whole"] if f == "Linear" else q
        assert set(rows[ix].itertuples(index=False, name=None)) == set(
            ref[ix].itertuples(index=False, name=None)
        )
    assert set(g.seed) == ({0} if f == "Linear" else set(range(5)))
if not tables_only:
    assert len(list((D / "pred").glob("*.npz"))) == len(w) * (5 * (len(expected) - 1) + 1)
    for ww, g in r.groupby("well"):
        with np.load(D / "inputs" / f"{ww}.npz") as vals:
            u = {k: vals[k] for k in vals.files}
        y = u["y"] * norm["y_std"] + norm["y_mean"]
        assert np.array_equal(u["S7_whole"], u["y_eval"].any(1))
        for (f, i), group in g.groupby(["model", "seed"]):
            with np.load(D / "pred" / f"{f}_{i}_{ww}.npz") as arr:
                for v in group.itertuples():
                    j = ["RHOB", "DTC"].index(v.target)
                    m = u[v.scenario] & u["y_eval"][:, j]
                    obs = ~u[v.scenario] & u["y_eval"][:, j]
                    pred = arr[v.scenario + "_" + v.target]
                    assert len(pred) == m.sum()
                    assert np.isfinite(pred).all()
                    if f == "Linear":
                        est = np.interp(np.where(m)[0], np.where(obs)[0], y[obs, j])
                        np.testing.assert_allclose(pred, est, atol=1e-5, rtol=1e-6)
                    e = pred - y[m, j]
                    np.testing.assert_allclose(
                        [np.mean(e**2) ** 0.5, np.abs(e).mean(), np.sum(e**2)],
                        [v.rmse, v.mae, v.sse],
                        rtol=1e-10,
                        atol=1e-12,
                    )
    print("validated", len(r), "models × seeds × nonempty well/scenario/target rows")
    print("squared/absolute errors, Linear from physical anchors and shared masks pass")
wr = (
    r.groupby(["scenario", "target", "model", "well"])
    .rmse.agg(lambda x: np.linalg.norm(x) / np.sqrt(len(x)))
    .unstack("model")
)
effects = []
for (sc, tg), b in wr.groupby(level=[0, 1]):
    b = b.droplevel([0, 1]).dropna(axis=1, how="all")
    assert b.notna().all().all()
    m = a[(a.scenario == sc) & (a.target == tg)].set_index("model")
    np.testing.assert_allclose(b.mean(), m.loc[b.columns, "rmse"], atol=1e-12)
    s = z[(z.scenario == sc) & (z.target == tg)].set_index("vs")
    p = [wilcoxon(b.STKF, b[f]).pvalue for f in s.index]
    np.testing.assert_allclose(multipletests(p, method="holm")[1], s.p_wilcoxon_holm, atol=1e-14)
    # Spatial dependence diagnostic only: use equal weights for connected well clusters.
    c = b.groupby([cl[k] for k in b.index]).mean()
    pc = [wilcoxon(c.STKF, c[f]).pvalue for f in s.index]
    for f, ph in zip(s.index, multipletests(pc, method="holm")[1]):
        effects.append(
            dict(scenario=sc, target=tg, vs=f, clusters=len(c), delta=c.STKF.mean() - c[f].mean(), p_holm=ph)
        )
if tables_only:
    pd.testing.assert_frame_equal(pd.DataFrame(effects), pd.read_csv(D / "spatial_sensitivity.csv"), atol=1e-12, rtol=1e-10)
    pooled = r.groupby(["scenario", "target", "model", "well"])[["sy", "sy2", "n", "sse"]].mean().groupby(level=[0,1,2]).sum()
    r2 = 1 - pooled.sse / (pooled.sy2 - pooled.sy**2 / pooled.n)
    np.testing.assert_allclose(r2, a.set_index(["scenario","target","model"]).loc[r2.index, "r2_pooled"], atol=1e-12)
else:
    pd.DataFrame(effects).to_csv(D / "spatial_sensitivity.csv", index=False)
print("paired inference and ranking inputs verified", len(a), len(z))
assert "LightGBM" in expected
assert len(z) == 46 and len(a) == 54 and len(r) == 16174
assert z.groupby(["scenario", "target"]).size().eq([6, 6, 6, 6, 6, 6, 5, 5]).all()
assert z[z.vs == "LightGBM"].shape[0] == 8
if tables_only:
    print("Published Kansas tables verified (no per-depth inputs or predictions read)")
    raise SystemExit(0)
old = D / "pre_lgb"
if (old / "raw_scores.csv").exists():
    original = pd.read_csv(old / "raw_scores.csv", dtype={"well": str})
    pd.testing.assert_frame_equal(original, r[r.model != "LightGBM"].reset_index(drop=True), check_exact=True)
    print("Unchanged: all original 13544 model/seed/well/target/scenario rows")
# Pointwise predictors cannot depend on the artificial gap pattern.
for well in w.well:
    with np.load(D / "inputs" / f"{well}.npz") as vals:
        yy = vals["y_eval"]
        for sd in range(5):
            with np.load(D / "pred" / f"LightGBM_{sd}_{well}.npz") as preds:
                for j, tg in enumerate(["RHOB", "DTC"]):
                    full = preds["S7_whole_" + tg]
                    for sc in ["S1_5m", "S2_20m", "S3_natural"]:
                        mask = vals[sc][yy[:, j]]
                        if mask.any():
                            np.testing.assert_array_equal(full[mask], preds[sc + "_" + tg])
print("LightGBM cross-mask consistency passed for every well, seed and target")
