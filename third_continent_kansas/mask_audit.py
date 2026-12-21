"""Verify the common masks, window assembly and source statistics without viewing predictions."""

from infer import D, data, inputs, norm, windows, SC
import numpy as np
import pandas as pd
from rv2 import masks


def audit():
    fds = data.load()
    for k in vars(norm):
        np.testing.assert_array_equal(getattr(norm, k), getattr(fds.norm, k))
    wells = pd.read_csv(D / "wells.csv", dtype={"well": str}).query("use").well
    ks = {}
    for w in wells:
        s = inputs(w)
        s.well = w
        s.seg_id = "KS:" + w + "#0"
        ks[w] = [s]
    ds = data.Dataset(
        {**dict.fromkeys(fds.wells("train"), "train"), **dict.fromkeys(wells, "kgs")},
        fds.norm,
        {**{w: fds.segments[w] for w in fds.wells("train")}, **ks},
    )
    tm = masks.make_masks(ds, roles=("kgs",))
    records = []
    for w in wells:
        s = ks[w][0]
        for sc in SC:
            g = getattr(s, sc)
            assert np.array_equal(tm[sc][s.seg_id], g)
            x = windows.assemble(s, g)
            assert np.array_equal(x, windows.assemble(s, g, y=s.y - 99 * g[:, None]))
            assert (x[g, 6:10] == 0).all()
            if sc == "S7_whole":
                assert (x[:, 6:12] == 0).all()
            if sc not in SC[:2]:
                continue
            for a, b in masks._runs(g):
                assert b - a == {"S1_5m": 33, "S2_20m": 131}[sc]
                for j, t in enumerate(data.TARGETS):
                    valid = s.y_eval[:, j]
                    records.append(
                        dict(
                            well=w,
                            scenario=sc,
                            target=t,
                            start_idx=a,
                            stop_exclusive=b,
                            scored=valid[a:b].sum(),
                            complete=valid[a:b].all(),
                            both_adjacent=valid[a - 1] and valid[b],
                        )
                    )
    df = pd.DataFrame(records)
    df.to_csv(D / "intervals.csv", index=False)
    print(
        df.groupby(["scenario", "target"]).agg(
            placed=("well", "size"),
            at_least_one=("scored", lambda v: (v > 0).sum()),
            complete=("complete", "sum"),
            both_adjacent=("both_adjacent", "sum"),
            scored=("scored", "sum"),
        )
    )
    print("Source normalization, masks, hidden target perturbation and zero whole-well observations PASS")


if __name__ == "__main__":
    audit()
