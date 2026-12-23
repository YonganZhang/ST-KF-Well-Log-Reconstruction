"""Generate FORCE predictions with released models only. No fitting."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rv2 import data, masks, windows
from rv2.runio import load_run_model
from summarize_v7 import SCEN14, XN, KEY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--figures-only", action="store_true", help="Only the neural predictions used by Figures 3 and 5")
    args = ap.parse_args()
    if data.TARGET_SET != "paper":
        ap.error("Set RV2_TARGETS=paper")
    ds = data.load()
    segs = {s.seg_id: s for ss in ds.segments.values() for s in ss}
    tests = masks.make_masks(ds)
    val = masks.make_masks(ds, roles=("val",))
    families = ["v6b_m14","v3_transformer","v3_saits","v3_bigru"] if args.figures_only else [m for m in KEY if m != "linear"]
    for family in families:
        scenarios = list(SCEN14)
        if args.figures_only:
            scenarios = ["S1_1m","S1_3m","S1_5m","S2_20m"]
        elif family.startswith("v6b") or family in ("v3_transformer","v3_unet1d","v3_bigru","v3_saits"):
            scenarios += XN
        for seed in range(5):
            run = f"{family}_s{seed}"
            out = ROOT / "runs" / run / "preds"
            out.mkdir(parents=True, exist_ok=True)
            if family == "lgbm":
                import lightgbm as lgb
                folder = ROOT/"third_continent_kansas"/"source_lgb"
                models = [lgb.Booster(model_file=str(folder/f"{target}_s{seed}.txt")) for target in data.TARGETS]
                cache = {}
            else:
                net = load_run_model(run).to(args.device)
            for scenario in scenarios:
                predictions = {}
                for sid, gap in {**val[scenario], **tests[scenario]}.items():
                    s = segs[sid]
                    if family == "lgbm":
                        if sid not in cache:
                            pred = np.column_stack([m.predict(s.x, num_threads=4) for m in models])
                            cache[sid] = ds.norm.y_inv(pred).astype(np.float32)
                        predictions[sid] = cache[sid]
                    else:
                        pred = windows.predict_segment(net, s, gap, torch.device(args.device),
                                                       y=masks.corrupt_y(s,scenario), xin=masks.corrupt_x(s,scenario))
                        predictions[sid] = ds.norm.y_inv(pred).astype(np.float32)
                np.savez_compressed(out / (scenario + ".npz"), **predictions)
            print(run, len(scenarios), flush=True)


if __name__ == "__main__":
    main()
