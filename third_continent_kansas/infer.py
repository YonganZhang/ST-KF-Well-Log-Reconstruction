"""KGS inference only. Outputs physical predictions on masked points; supports interrupted runs."""

from pathlib import Path
from types import SimpleNamespace
import os, sys, json, functools, time, multiprocessing as mp
import torch, numpy as np, pandas as pd

D = Path(__file__).resolve().parent
R = D.parents[1] / "recon-v2"
sys.path[:0] = [str(R / "src")]
from rv2 import windows, runio, data

assert data.TARGET_SET == "paper"
torch.set_num_threads(1)
FAMS = {
    "SAITS": "v3_saits",
    "STKF": "v6b_m14",
    "Transformer": "v3_transformer",
    "BiGRU": "v3_bigru",
    "UNet": "v3_unet1d",
    "Linear": None,
}
SC = ["S1_5m", "S2_20m", "S3_natural", "S7_whole"]
norm = data.Norm(**{k: np.array(v) for k, v in json.loads((D / "norm.json").read_text()).items()})


def inputs(w):
    with np.load(D / "inputs" / f"{w}.npz") as z:
        return SimpleNamespace(**dict(z))


@functools.lru_cache(maxsize=4)
def model(fam, sd):
    return runio.load_run_model(f"{FAMS[fam]}_s{sd}")


@torch.inference_mode()
def predict(net, s, g):
    # Keep exactly the original grid and weights; windows with no scoring points have zero contribution.
    x = windows.assemble(s, g)
    if net is None:
        return x[:, 10:12]
    n = len(x)
    L = min(1024, n)
    st = list(range(0, n - L + 1, 512))
    if st[-1] != n - L:
        st.append(n - L)
    st = [i for i in st if g[i : i + L].any()]
    w = np.minimum(np.arange(1, L + 1), np.arange(L, 0, -1)).astype("f")
    w = (w / w.max())[:, None]
    out = np.zeros((n, 2), "f")
    acc = np.zeros((n, 1), "f")
    for i in range(0, len(st), 2):
        ii = st[i : i + 2]
        p = net(torch.from_numpy(np.stack([x[j : j + L] for j in ii]))).float().numpy()
        for j, p1 in zip(ii, p):
            out[j : j + L] += p1 * w
            acc[j : j + L] += w
    assert (acc[g] > 0).all()
    return out / np.maximum(acc, 1e-6)


def work(task):
    fam, sd, w = task
    p = D / "pred" / f"{fam}_{sd}_{w}.npz"
    if p.exists():
        return
    s = inputs(w)
    net = None if fam == "Linear" else model(fam, sd)
    result = {}
    for sc in SC:
        if sc == "S7_whole" and net is None:
            continue
        g = getattr(s, sc)
        if not g.any():
            continue
        yp = norm.y_inv(predict(net, s, g))
        for j, t in enumerate(data.TARGETS):
            m = g & s.y_eval[:, j]
            if m.any():
                assert np.isfinite(yp[m, j]).all()
                result[f"{sc}_{t}"] = yp[m, j]
    with p.with_suffix(".tmp").open("wb") as out:
        np.savez(out, **result)
    p.with_suffix(".tmp").replace(p)
    return fam


if __name__ == "__main__":
    (D / "pred").mkdir(exist_ok=True)
    W = pd.read_csv(D / "wells.csv", dtype={"well": str}).query("use")
    tasks = [(f, i, w) for i in range(5) for f in FAMS if f != "Linear" or i == 0 for w in W.well]
    # Spread memory-intensive jobs across the worker pool.
    import random

    random.Random(20261105).shuffle(tasks)
    start = time.time()
    with mp.get_context("fork").Pool(int(os.environ.get("WORKERS", "8"))) as pool:
        for i, f in enumerate(pool.imap_unordered(work, tasks), 1):
            if i % 10 == 0 or i == len(tasks):
                print(i, len(tasks), round(time.time() - start, 1), flush=True)
