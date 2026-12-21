"""Source-only reconstruction. This module neither imports target-domain code nor reads target data."""

from pathlib import Path
import sys, json, hashlib
import lightgbm as lgb

D = Path(__file__).resolve().parent
R = D.parents[1] / "recon-v2"
sys.path.insert(0, str(R / "scripts"))
from train_lgbm import stack, data

assert data.TARGET_SET == "paper" and lgb.__version__ == "4.7.0"
out = D / "source_lgb"
out.mkdir(exist_ok=True)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


ds = data.load()
assert len(ds.wells("train")) == 66 and len(ds.wells("val")) == 10
train = [stack(ds, "train", j) for j in range(2)]
val = [stack(ds, "val", j) for j in range(2)]
params = dict(
    n_estimators=3000,
    learning_rate=0.03,
    num_leaves=63,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.9,
    n_jobs=16,
    verbose=-1,
)
rec = dict(
    package=lgb.__version__,
    params=params,
    early_stopping_rounds=100,
    roles={k: ds.wells(k) for k in ["train", "val"]},
    source_hashes={f.name: sha(f) for f in [data.SPLIT, data.PARQ, R / "scripts/train_lgbm.py"]},
    models=[],
)
for seed in range(5):
    for j, t in enumerate(data.TARGETS):
        m = lgb.LGBMRegressor(random_state=seed, **params)
        m.fit(*train[j], eval_set=[val[j]], callbacks=[lgb.early_stopping(100, verbose=False)])
        f = out / f"{t}_s{seed}.txt"
        m.booster_.save_model(str(f), num_iteration=m.best_iteration_)
        row = dict(
            seed=seed,
            target=t,
            n_train=len(train[j][1]),
            n_val=len(val[j][1]),
            trees=m.best_iteration_,
            file=f.name,
            sha256=sha(f),
        )
        rec["models"].append(row)
        print(row, flush=True)
(out / "manifest.json").write_text(json.dumps(rec, indent=2))
(out / "models.sha256").write_text(
    "".join(f"{sha(f)}  {f.name}\n" for f in sorted(out.glob("*.txt")) + [out / "manifest.json"])
)
