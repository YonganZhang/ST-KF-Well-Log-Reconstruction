"""Build a locked KGS cohort from the official 2022 LAS collection. No fitting."""

from pathlib import Path
import re, sys, hashlib, zipfile, json, io
import numpy as np, pandas as pd
from scan import header

D = Path(__file__).resolve().parent
R = D.parent
_previous_path = sys.path.copy()
sys.path[:0] = [str(R / "scripts"), str(R / "src")]
import eval_taranaki_zeroshot as tk
from rv2 import data, masks, windows
sys.path[:] = _previous_path  # Avoid shadowing the Kansas inference module.

assert data.TARGET_SET == "paper"
URL = "https://www.kgs.ku.edu/PRS/Scans/Log_Summary/2022.zip"
Z = D / "raw/2022.zip"
suite = "DEPT.FT GR.GAPI CNPOR.PU DCAL.IN RILD.OHM-M RILM.OHM-M RHOB.G/CC DT.USEC/FT RHOC.G/CC".split()


def parse(b, h):
    cols = h["curves"].split()
    if not set(suite) <= set(cols):
        return "suite_or_units"
    if h["wrap"] != "NO" or abs(float(h["step"])) != 0.5:
        return "sampling"
    ids = {re.sub("[^0-9]", "", h[k])[:10] for k in ["api", "uwi"] if h[k]}
    if len(ids) != 1 or not re.fullmatch(r"15\d{8}", next(iter(ids))):
        return "identity"
    h["WELL"] = ids.pop()
    txt = b.decode("latin1")
    body = re.split(r"(?im)^\s*~A[^\n]*\n", txt, 1)[1]
    v = np.loadtxt(io.StringIO(body))
    assert v.shape[1] == len(cols) and all(cols.count(key) == 1 for key in suite)
    null = float(re.search(r"(?im)^\s*NULL\s*\.\s+([-0-9.]+)", txt).group(1))
    v[v == null] = np.nan
    x = pd.DataFrame(
        v[:, [cols.index(key) for key in suite]],
        columns=["DEPTH", "GR", "NPHI", "CALI", "RDEP", "RMED", "RHOB", "DTC", "DRHO"],
    )
    x = x.sort_values("DEPTH")
    assert np.isfinite(x.DEPTH).all() and np.allclose(np.diff(np.unique(x.DEPTH)), 0.5)
    h["samples"] = len(x)
    h["null"] = null
    x["DEPTH"] *= 0.3048
    x["NPHI"] /= 100.0
    x["BS"] = np.nan
    x["WELL"] = h["WELL"]
    return x


def main():
    assert (
        hashlib.sha256(Z.read_bytes()).hexdigest()
        == "251b2732ceb32be4845a13232000712b6fc7476cc0ff3e992ae061ab63809eea"
    )
    manifest = []
    selected = {}
    with zipfile.ZipFile(Z) as z:
        assert z.testzip() is None
        for f in sorted(z.namelist()):
            if not f.lower().endswith(".las"):
                continue
            b = z.read(f)
            h = dict(file=f, sha256=hashlib.sha256(b).hexdigest(), **header(b))
            manifest.append(h)
            try:
                x = parse(b, h)
            except Exception as e:
                h["reason"] = "parse_" + type(e).__name__
                print(f, repr(e))
                continue
            if isinstance(x, str):
                h["reason"] = x
                continue
            w = h["WELL"]
            if w in selected and len(selected[w][1]) >= len(x):
                h["reason"] = "duplicate"
                continue
            if w in selected:
                selected[w][0]["reason"] = "duplicate"
            selected[w] = (h, x)
            h["reason"] = "selected"
    mh = pd.DataFrame(manifest)
    mh.to_csv(D / "headers.csv", index=False)
    print(mh.reason.value_counts(), flush=True)
    raw = (
        pd.concat([x for h, x in selected.values()], ignore_index=True)
        .sort_values(["WELL", "DEPTH"])
        .reset_index(drop=True)
    )
    print("raw", raw.shape, raw.describe().T.to_string(), flush=True)
    df, qc, units = tk.clean(raw)
    qc.to_csv(D / "qc.csv", index=False)
    units.reindex(columns=["well", "curve", "median", "suspect_unit"]).to_csv(
        D / "units_dropped.csv", index=False
    )
    fds = data.load()
    segs = tk.to_segments(df, fds.norm)
    ws = []
    for w, (h, x) in selected.items():
        ss = segs.get(w, [])
        n1, n2 = np.sum([s.y_eval.sum(0) for s in ss], axis=0) if ss else [0, 0]
        joint = sum(s.y_eval.all(1).sum() for s in ss)
        ws.append(
            dict(
                well=w,
                name=h["well"],
                county=h["county"],
                file=h["file"],
                sha256=h["sha256"],
                nraw=len(x),
                nseg=len(ss),
                rhob=n1,
                dtc=n2,
                joint=joint,
                use=(n1 + n2 >= 2000 and min(n1, n2) > 0),
            )
        )
    W = pd.DataFrame(ws)
    W.to_csv(D / "wells.csv", index=False)
    use = sorted(W[W.use].well)
    print("included", len(use), W[W.use].sum(numeric_only=True), flush=True)
    assert len(use) >= 5 and not set(use) & set(fds.roles)
    assert all(len(segs[w]) == 1 for w in use)
    for w in use:
        segs[w][0].seg_id = "KS:" + w + "#0"
    ds = data.Dataset(
        {**{k: "train" for k in fds.wells("train")}, **dict.fromkeys(use, "kgs")},
        fds.norm,
        {**{k: fds.segments[k] for k in fds.wells("train")}, **{w: segs[w] for w in use}},
    )
    tm = masks.make_masks(ds, roles=("kgs",))
    folder = D / "inputs"
    folder.mkdir(exist_ok=True)
    inventory = []
    for w in use:
        s = segs[w][0]
        store = dict(x=s.x, x_valid=s.x_valid, y=s.y, y_eval=s.y_eval, depth=s.depth)
        for sc in tk.SCEN:
            g = tm[sc][s.seg_id]
            store[sc] = g
            assert np.array_equal(windows.assemble(s, g), windows.assemble(s, g, y=s.y + 100 * g[:, None]))
            for j, t in enumerate(data.TARGETS):
                m = g & s.y_eval[:, j]
                inventory.append(
                    dict(
                        well=w,
                        scenario=sc,
                        target=t,
                        n=int(m.sum()),
                        runs=len(masks._runs(m)),
                        anchors=int((~g & s.y_eval[:, j]).sum()),
                    )
                )
        np.savez_compressed(folder / (w + ".npz"), **store)
    inv = pd.DataFrame(inventory)
    inv.to_csv(D / "coverage.csv", index=False)
    print(inv[inv.n > 0].groupby(["scenario", "target"]).n.agg(["size", "sum"]))
    (D / "norm.json").write_text(json.dumps({k: v.tolist() for k, v in vars(fds.norm).items()}, indent=2))
    (D / "archive.json").write_text(
        json.dumps(
            dict(url=URL, sha256=hashlib.sha256(Z.read_bytes()).hexdigest(), files=len(mh), suite=suite),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
