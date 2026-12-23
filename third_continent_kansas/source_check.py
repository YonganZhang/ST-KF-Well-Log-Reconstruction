"""Verify public inference assets, metadata and frozen source checksums."""

from pathlib import Path
import json, hashlib

D = Path(__file__).resolve().parent
R = D.parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


for line in (D / "frozen.sha256").read_text().splitlines():
    expected, name = line.split("  ", 1)
    if digest(R / name) != expected:
        raise ValueError(name)
print("Public source hashes passed")
for line in (D / "models.sha256").read_text().splitlines():
    expected, name = line.split("  ", 1)
    if digest(R / name) != expected:
        raise ValueError(name)
print("Frozen inference packages verified")
for seed in range(5):
    for model in ["v6b", "v3_transformer", "v3_bigru", "v3_unet1d", "v3_saits"]:
        p = R / f"runs/{model}_s{seed}"
        assert json.loads((p / "meta.json").read_text())["seed"] == seed
    mi = R / f"runs/v6b_m14_s{seed}/meta_infer.json"
    meta = json.loads(mi.read_text())
    assert (
        meta["zero_training"]
        and meta["source_run"] == f"v6b_s{seed}"
        and meta["toggles"] == ["x_despike=True", "br_clean=True", "head.shrink=firm", "head.irls=True"]
    )
