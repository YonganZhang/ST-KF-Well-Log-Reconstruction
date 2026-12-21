"""Replay only the same source configuration to match archived FORCE validation fingerprints."""

import hashlib, sys, json
from pathlib import Path
import numpy as np, lightgbm as lgb

D = Path(__file__).resolve().parent
R = D.parents[1] / "recon-v2"
sys.path.insert(0, str(R / "scripts"))
from train_lgbm import stack, data

out = D / "source_lgb"
meta = json.loads((out / "manifest.json").read_text())
assert data.TARGET_SET == "paper" and meta["package"] == lgb.__version__
ds = data.load()


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


ss = [s for w in ds.wells("val") for s in ds.segments[w]]
X = np.concatenate([s.x for s in ss])
print("Validation positions", len(X), flush=True)
for row in meta["models"]:
    j = data.TARGETS.index(row["target"])
    sd = row["seed"]
    f = out / row["file"]
    with np.load(R / f"runs/lgbm_s{sd}/preds/S1_5m.npz") as ref:
        old = np.concatenate([ref[s.seg_id][:, j] for s in ss])

    def err(m):
        v = (m.predict(X, num_threads=5) * ds.norm.y_std[j] + ds.norm.y_mean[j]).astype(np.float32)
        return int((v != old).sum())

    delta = err(lgb.Booster(model_file=str(f)))
    print(sd, j, "initial", delta, flush=True)
    if not delta:
        continue
    tr, va = stack(ds, "train", j), stack(ds, "val", j)
    for i in range(3):
        m = lgb.LGBMRegressor(random_state=sd, **meta["params"])
        m.fit(*tr, eval_set=[va], callbacks=[lgb.early_stopping(100, verbose=False)])
        delta = err(m.booster_)
        print(sd, j, "identical param replay", i + 1, delta, flush=True)
        if delta == 0 and m.best_iteration_ == row["trees"]:
            m.booster_.save_model(str(f), num_iteration=m.best_iteration_)
            row["sha256"] = sha(f)
            break
(out / "manifest.json").write_text(json.dumps(meta, indent=2))
(out / "models.sha256").write_text(
    "".join(f"{sha(f)}  {f.name}\n" for f in sorted(out.glob("*.txt")) + [out / "manifest.json"])
)
