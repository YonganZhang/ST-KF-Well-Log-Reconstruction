"""Apply already-verified frozen trees to KGS predictors; no targets used for prediction."""

from pathlib import Path
import json, hashlib
import numpy as np, lightgbm as lgb
import pandas as pd

D = Path(__file__).resolve().parent
out = D / "source_lgb"
for line in (out / "models.sha256").read_text().splitlines():
    digest, f = line.split("  ")
    assert hashlib.sha256((out / f).read_bytes()).hexdigest() == digest
checks = json.loads((out / "verification.json").read_text())
assert len(checks) == 5 and all(
    v["trees"] == v["original"] and np.all(np.array(v["valid_max_abs"]) < [1e-5, 1e-4]) for v in checks
)
wells = pd.read_csv(D / "wells.csv", dtype={"well": str}).query("use").well.tolist()
assert len(wells) == 66
norm = json.loads((D / "norm.json").read_text())
targets = ["RHOB", "DTC"]
scenarios = ["S1_5m", "S2_20m", "S3_natural", "S7_whole"]
for sd in range(5):
    assert checks[sd]["booster_sha256"] == [
        hashlib.sha256((out / f"{t}_s{sd}.txt").read_bytes()).hexdigest() for t in targets
    ]
    models = [lgb.Booster(model_file=str(out / f"{t}_s{sd}.txt")) for t in targets]
    for w in wells:
        with np.load(D / "inputs" / f"{w}.npz") as s:
            yhat = np.stack([m.predict(s["x"], num_threads=5) for m in models], 1)
            physical = yhat * norm["y_std"] + norm["y_mean"]
            assert np.isfinite(physical).all()
            arrays = {}
            for sc in scenarios:
                for j, t in enumerate(targets):
                    sel = s[sc] & s["y_eval"][:, j]
                    if sel.any():
                        arrays[sc + "_" + t] = physical[sel, j]
            file = D / "pred" / f"LightGBM_{sd}_{w}.npz"
            with file.with_suffix(".tmp").open("wb") as tmp:
                np.savez(tmp, **arrays)
            file.with_suffix(".tmp").replace(file)
    print(sd, len(wells), [m.num_trees() for m in models], flush=True)
