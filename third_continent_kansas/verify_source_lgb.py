"""Check reloaded source models against archived FORCE predictions, with no transfer data access."""

import json, hashlib, sys
from pathlib import Path
import numpy as np, lightgbm as lgb

D = Path(__file__).resolve().parent
R = D.parent
sys.path.insert(0, str(R / "src"))
from rv2 import data

out = D / "source_lgb"
if "--packaged" in sys.argv:
    checks = json.loads((out / "verification.json").read_text())
    assert len(checks) == 5
    for seed, row in enumerate(checks):
        assert row["seed"] == seed
        for j, target in enumerate(data.TARGETS):
            f = out / f"{target}_s{seed}.txt"
            assert hashlib.sha256(f.read_bytes()).hexdigest() == row["booster_sha256"][j]
            assert lgb.Booster(model_file=str(f)).num_trees() == row["original"][j]
    print("All ten archived LightGBM booster hashes and tree counts verified")
    raise SystemExit(0)
ds = data.load()
assert data.TARGET_SET == "paper"
segs = {s.seg_id: s for ss in ds.segments.values() for s in ss}
manifest = json.loads((out / "manifest.json").read_text())
rows = []
for sd in range(5):
    run = R / f"runs/lgbm_s{sd}"
    ref = run / "preds/S1_5m.npz"
    expected = json.loads((run / "meta.json").read_text())["n_trees"]
    models = [lgb.Booster(model_file=str(out / f"{tg}_s{sd}.txt")) for tg in data.TARGETS]
    nt = [m.num_trees() for m in models]
    report = dict(
        seed=sd, trees=nt, original=expected, reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest()
    )
    with np.load(ref) as z:
        ids = z.files
        assert set(ids) == {k for k, s in segs.items() if ds.roles[s.well] != "train"}
        X = np.concatenate([segs[k].x for k in ids])
        old = np.concatenate([z[k] for k in ids])
        new = ds.norm.y_inv(np.stack([m.predict(X, num_threads=6) for m in models], 1)).astype(np.float32)
        valid = np.concatenate([segs[k].x_valid for k in ids])
        report.update(
            valid_inputs=int(valid.sum()),
            valid_mismatch=(new[valid] != old[valid]).sum(0).tolist(),
            valid_max_abs=np.abs(new[valid] - old[valid]).max(0).tolist(),
            valid_mae=np.abs(new[valid] - old[valid]).mean(0).tolist(),
            booster_sha256=[
                hashlib.sha256((out / f"{tg}_s{sd}.txt").read_bytes()).hexdigest() for tg in data.TARGETS
            ],
            segments=len(ids),
            points=len(X),
            mismatch_count=(new != old).sum(0).tolist(),
            max_absolute_error=np.abs(new - old).max(0).tolist(),
        )
    rows.append(report)
    print(report, flush=True)
(out / "verification.json").write_text(json.dumps(rows, indent=2))
assert all(r["trees"] == r["original"] for r in rows)
assert all(np.all(np.array(r["valid_max_abs"]) < [1e-5, 1e-4]) for r in rows)
print("Exact full arrays:", sum(e == 0 for r in rows for e in r["mismatch_count"]), "/10")
print("Exact on valid inputs:", sum(e == 0 for r in rows for e in r["valid_mismatch"]), "/10")
print("All source tree counts verified; valid-input discrepancies within 1e-5 g/cm3 and 1e-4 us/ft.")
