"""Record inference artifacts and check for transferable LightGBM boosters. Read-only."""

from pathlib import Path
from zipfile import ZipFile
import json, hashlib

D = Path(__file__).resolve().parent
R = D.parents[1] / "recon-v2"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


fixed = [R / "splits/force2020_split_v1.json", R / "data/interim/force2020_clean.parquet"]
fixed += list((R / "src/rv2").glob("*.py")) + [
    R / "scripts" / f
    for f in [
        "train_lgbm.py",
        "clean_force.py",
        "eval_taranaki_zeroshot.py",
        "audit_raw.py",
        "taranaki_tests.py",
    ]
]
for seed in range(5):
    for model in ["v6b", "v3_transformer", "v3_bigru", "v3_unet1d", "v3_saits"]:
        p = R / f"runs/{model}_s{seed}"
        assert json.loads((p / "meta.json").read_text())["seed"] == seed
        fixed.extend([p / "meta.json", p / "best.ckpt"])
    mi = R / f"runs/v6b_m14_s{seed}/meta_infer.json"
    meta = json.loads(mi.read_text())
    assert (
        meta["zero_training"]
        and meta["source_run"] == f"v6b_s{seed}"
        and meta["toggles"] == ["x_despike=True", "br_clean=True", "head.shrink=firm", "head.irls=True"]
    )
    fixed.append(mi)
    p = R / f"runs/lgbm_s{seed}"
    print(
        "LightGBM",
        seed,
        sorted(str(f.relative_to(p)) for f in p.rglob("*") if f.is_file() and not f.suffix == ".npz"),
    )
    for f in p.rglob("*.npz"):
        with ZipFile(f) as z:
            assert all(name.endswith(".npy") for name in z.namelist())
    fixed.append(p / "meta.json")
for f in (R / "paper_r1").glob("*supplementary*.zip"):
    with ZipFile(f) as z:
        print(f.name, z.namelist()[:15])
fixed += sorted((D / "raw").glob("*.zip")) + [
    D / f for f in ["headers.csv", "coverage.csv", "wells.csv", "norm.json", "archive.json"]
]
(D / "frozen.sha256").write_text("".join(f"{digest(f)}  {f.relative_to(R.parent)}\n" for f in fixed))
print("hashed", len(fixed))
