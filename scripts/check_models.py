"""CPU smoke checks for the public inference packages. No log data required."""
import argparse
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rv2.runio import load_run_model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="Also load baselines, gate controls and cross-modal runs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    x = torch.zeros(1, 1024, 14)
    x[:, :, :5] = torch.randn(1, 1024, 5)
    x[:, :, 5] = 1
    x[:, :, 12:] = 1.80233869
    for seed in range(5):
        model = load_run_model(f"v6b_m14_s{seed}")
        assert model.br_clean and model.x_despike and model.head.irls and model.head.shrink == "firm"
        with torch.inference_mode():
            y = model(x.clone())
        assert y.shape == (1,1024,2) and torch.isfinite(y).all()
        print("ST-KF forward OK", seed, tuple(y.shape))
    if args.all:
        paths = sorted((ROOT / "runs").glob("*/best.ckpt"))
        if len(paths) < 64:
            raise ValueError("Extract all public model packages first")
        for path in paths:
            model = load_run_model(path.parent.name)
            assert all(torch.isfinite(t).all() for t in model.state_dict().values())
        print("Strict checkpoint loads OK", len(paths))

if __name__ == "__main__":
    main()
