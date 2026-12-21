"""Independent linkage via KGS master well index and LAS physical values."""

import pandas as pd, numpy as np, hashlib, zipfile, io, json, lasio
from pathlib import Path

D = Path(__file__).resolve().parent
a = pd.read_csv(D / "wells.csv", dtype={"well": str})
q = pd.read_csv(D / "raw/ks_las_files.zip", encoding="latin1", dtype=str)
q["file"] = q.URL.str.split("/").str[-1].str.lower()
b = a.merge(q, on="file", how="left", validate="1:m")
b["match"] = b.well == b.API_NUM_NODASH.str[:10]
b.to_csv(D / "linkage.csv", index=False)
print(len(b), b.KGS_ID.nunique(), b.match.sum(), b[["Latitude", "Longitude"]].drop_duplicates().shape)
print(b[~b.match][["file", "well", "name", "API", "Lease", "KGS_ID"]].to_string(index=False))
print(b[["Latitude", "Longitude"]].astype(float).agg(["min", "max"]))
print("distinct counties", a.county.nunique())
print(b[b.duplicated("KGS_ID", False)][["well", "KGS_ID", "Lease"]])
norm = json.loads((D / "norm.json").read_text())
with zipfile.ZipFile(D / "raw/2022.zip") as z:
    for r in a.itertuples():
        raw = z.read(r.file)
        assert hashlib.sha256(raw).hexdigest() == r.sha256
        las = lasio.read(io.StringIO(raw.decode("latin1")), engine="numpy", use_normal_engine_for_nan=True)
        s = np.load(D / "inputs" / f"{r.well}.npz")
        dep = las.index * 0.3048
        assert np.allclose(dep, s["depth"])
        x = s["x"] * norm["x_std"] + norm["x_mean"]
        y = s["y"] * norm["y_std"] + norm["y_mean"]
        for j, c in enumerate(["GR", "CNPOR", "DCAL", "RILD", "RILM"]):
            v = s["x_valid"]
            u = las[c][v]
            if c == "CNPOR":
                u = u / 100
            if c.startswith("RI"):
                u = np.log10(u)
            np.testing.assert_allclose(x[v, j], u, rtol=1e-5, atol=1e-5)
        for j, c in enumerate(["RHOB", "DT"]):
            v = s["y_eval"][:, j]
            np.testing.assert_allclose(y[v, j], las[c][v], rtol=1e-6, atol=1e-5)
print("All LAS measurements checked")
