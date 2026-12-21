"""验证集（val 10 井）全场景评测：只读 runs/<fam>_s<k>/preds/<scen>.npz 中 val 段的预测，不读任何测试井。

指标（每个模型族取各种子平均）：
  - 逐井 RMSE / MAE 的井均值（rmse / mae），逐井胜负用于对比；
  - 池化 R²（r2）：该场景全部被遮挡可评估点合并，1 − SSE/SST（SSE 取种子平均）；
  - 观测尖峰剥离率（spiky 场景，spike_removal）：在被注入尖峰的已测点上 1 − Σ|ŷ − y真| / Σ|y污染 − y真|，
    100% = 输出完全回到真值，0% = 原样保留尖峰；large_spike_removal 只统计 |尖峰| ≥ 4σ 的点。
另输出 val 总指标（13 个非整井场景合并，overall 行）与 vs 参照模型的逐井胜率（wins_vs_<ref>）。

用法:
  .venv/bin/python scripts/eval_val_all14.py --out val_v6b_baseline            # Step 0：v6b + 基线
  .venv/bin/python scripts/eval_val_all14.py --fam v7a=v7a,v7b=v7b --seeds 0,1,2 --out val_v7_screen
输出 reports/eval/<out>.csv（长表）与 <out>_wide.csv（场景×目标 RMSE 宽表）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rv2 import data, masks  # noqa: E402
from rv2.windows import assemble  # noqa: E402

E = ROOT / "reports" / "eval"
SCEN14 = ["S0_point", "S1_1m", "S1_3m", "S1_5m", "S1_10m", "S2_20m", "S2_50m", "S2_100m", "S3_natural",
          "S6_onesided_10m", "S6_onesided_50m", "S7_whole", "S1_5m_spiky", "S2_20m_spiky"]
XNOISE = ["S2_20m_xnoise", "S7_whole_xnoise", "S2_20m_xn0.1", "S2_20m_xn0.2", "S2_20m_xn0.4", "S2_20m_xn0.8",
          "S7_whole_xn0.4"]
BASE_FAMS = {"STKF-v6b": "v6b", "Linear": None, "Transformer": "v3_transformer", "BiGRU": "v3_bigru",
             "SAITS": "v3_saits"}
TG = data.TARGETS


def load_preds(fam, scen, seeds):
    fs = [ROOT / "runs" / f"{fam}_s{s}" / "preds" / f"{scen}.npz" for s in seeds]
    return [np.load(f) for f in fs if f.exists()]


def eval_model(ds, vm, segs, fam, seeds, scens):
    """返回逐井行（scenario, target, well, sse, sae, n, rmse, mae）与尖峰行。"""
    rows, sp_rows = [], []
    for scen in scens:
        base = masks.SCENARIOS[scen].get("base", scen)
        if fam is None:
            if scen.startswith("S7"):
                continue
            P = [None]
        else:
            P = load_preds(fam, scen, seeds)
            if not P:
                continue
        # 尖峰剥离率只对融合型（STKF 系）有意义：纯网络基线在已测点上的输出不是重构结果
        spiky = scen.endswith("_spiky") and fam is not None and fam.startswith(("v5", "v6", "v7"))
        for k, pr_all in enumerate(P):
            acc, sp = {}, {}
            for sid, gap in vm[base].items():
                seg = segs[sid]
                yt = ds.norm.y_inv(seg.y)
                yc = masks.corrupt_y(seg, scen)
                if pr_all is None:
                    pr = ds.norm.y_inv(assemble(seg, gap, y=yc)[:, 10:12])
                else:
                    pr = pr_all[sid]
                for t in range(2):
                    m = gap & seg.y_eval[:, t]
                    if m.any():
                        e = pr[m, t] - yt[m, t]
                        a = acc.setdefault((seg.well, t), [0.0, 0.0, 0])
                        a[0] += float((e ** 2).sum()); a[1] += float(np.abs(e).sum()); a[2] += int(m.sum())
                    if spiky:
                        amp = (yc[:, t] - seg.y[:, t])                       # 标准化单位的尖峰幅度
                        sm = (amp != 0) & seg.y_eval[:, t] & ~gap
                        if sm.any():
                            res = np.abs(pr[sm, t] - yt[sm, t]) / ds.norm.y_std[t]
                            big = np.abs(amp[sm]) >= 4
                            s = sp.setdefault(t, [0.0, 0.0, 0.0, 0.0])
                            s[0] += res.sum(); s[1] += np.abs(amp[sm]).sum()
                            s[2] += res[big].sum(); s[3] += np.abs(amp[sm][big]).sum()
            for (w, t), (sse, sae, n) in acc.items():
                rows.append({"scenario": scen, "target": TG[t], "well": w, "seed": k, "sse": sse, "sae": sae, "n": n})
            for t, s in sp.items():
                sp_rows.append({"scenario": scen, "target": TG[t], "seed": k, "spike_removal": 1 - s[0] / s[1],
                                "large_spike_removal": 1 - s[2] / max(s[3], 1e-9)})
    d = pd.DataFrame(rows)
    if not d.empty:
        d = d.groupby(["scenario", "target", "well"])[["sse", "sae", "n"]].mean().reset_index()
        d["rmse"] = np.sqrt(d.sse / d.n)
        d["mae"] = d.sae / d.n
    s = pd.DataFrame(sp_rows)
    if not s.empty:
        s = s.groupby(["scenario", "target"])[["spike_removal", "large_spike_removal"]].mean().reset_index()
    return d, s


def sst_table(ds, vm, segs, scens):
    out = {}
    for scen in scens:
        base = masks.SCENARIOS[scen].get("base", scen)
        for t in range(2):
            v = [ds.norm.y_inv(segs[sid].y)[gap & segs[sid].y_eval[:, t], t] for sid, gap in vm[base].items()]
            v = np.concatenate(v)
            out[(scen, TG[t])] = float(((v - v.mean()) ** 2).sum())
    return out


def summarize(models: dict, seeds, scens, refs=("Linear",)):
    ds = data.load()
    vm = masks.make_masks(ds, roles=("val",))
    segs = {s.seg_id: s for w in ds.wells("val") for s in ds.segments[w]}
    sst = sst_table(ds, vm, segs, scens)
    W, SP = [], []
    for name, fam in models.items():
        d, s = eval_model(ds, vm, segs, fam, seeds, scens)
        if d.empty:
            print("skip (no preds):", name, fam)
            continue
        d["model"] = name; W.append(d)
        if not s.empty:
            s["model"] = name; SP.append(s)
    W = pd.concat(W)
    rows = []
    for (m, sc, tg), g in W.groupby(["model", "scenario", "target"]):
        rows.append({"model": m, "scenario": sc, "target": tg, "rmse": g.rmse.mean(), "mae": g.mae.mean(),
                     "r2": 1 - g.sse.sum() / sst[(sc, tg)], "n_wells": len(g)})
    T = pd.DataFrame(rows)
    # 逐井胜率（对参照模型）
    piv = W.pivot_table(index=["scenario", "target", "well"], columns="model", values="rmse")
    for ref in refs:
        if ref not in piv:
            continue
        for m in piv.columns:
            if m == ref:
                continue
            for (sc, tg), g in piv[[m, ref]].dropna().groupby(level=[0, 1]):
                T.loc[(T.model == m) & (T.scenario == sc) & (T.target == tg), f"wins_vs_{ref}"] = \
                    f"{int((g[m] < g[ref]).sum())}/{len(g)}"
    if SP:
        T = T.merge(pd.concat(SP), on=["model", "scenario", "target"], how="left")
    # val 总指标：13 个非整井主场景合并
    ov = []
    main13 = [s for s in SCEN14 if s != "S7_whole" and s in scens]
    for m, g in W[W.scenario.isin(main13)].groupby("model"):
        for tg, h in g.groupby("target"):
            sc_have = h.scenario.unique()
            if len(sc_have) < len(main13):
                continue
            ov.append({"model": m, "scenario": "overall_13", "target": tg,
                       "rmse": np.sqrt(h.sse.sum() / h.n.sum()), "mae": h.sae.sum() / h.n.sum(),
                       "r2": 1 - h.sse.sum() / sum(sst[(s, tg)] for s in main13)})
    T = pd.concat([T, pd.DataFrame(ov)], ignore_index=True)
    return T, W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fam", default=None, help="额外模型族 name=fam,...（追加到基线之后）")
    ap.add_argument("--only", action="store_true", help="只评 --fam 指定的模型（不含默认基线）")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--refs", default="Linear,STKF-v6b")
    ap.add_argument("--out", default="val_v6b_baseline")
    a = ap.parse_args()
    if a.out.startswith(("v3_", "v6_")):
        sys.exit("拒绝覆盖 v3_/v6_ 报告")
    models = {} if a.only else dict(BASE_FAMS)
    if a.fam:
        for it in a.fam.split(","):
            k, v = it.split("=")
            models[k] = None if v == "linear" else v
    seeds = [int(s) for s in a.seeds.split(",")]
    T, W = summarize(models, seeds, SCEN14 + XNOISE, refs=a.refs.split(","))
    T.to_csv(E / f"{a.out}.csv", index=False)
    W.to_csv(E / f"{a.out}_wells.csv", index=False)
    order = list(models)
    wide = T.pivot_table(index=["scenario", "target"], columns="model", values="rmse")
    wide = wide[[m for m in order if m in wide]]
    wide = wide.reindex([(s, t) for s in ["overall_13"] + SCEN14 + XNOISE for t in TG if (s, t) in wide.index])
    wide.to_csv(E / f"{a.out}_wide.csv")
    pd.set_option("display.width", 250)
    print(wide.round(4).to_string())
    r2 = T.pivot_table(index=["scenario", "target"], columns="model", values="r2")
    print("\nR2 overall_13 / S7_whole:\n", r2.loc[[i for i in r2.index if i[0] in ("overall_13", "S7_whole")]].round(4).to_string())
    if "spike_removal" in T:
        print("\n尖峰剥离率:\n", T.dropna(subset=["spike_removal"]).pivot_table(
            index=["scenario", "target"], columns="model", values=["spike_removal", "large_spike_removal"]).round(3).to_string())


if __name__ == "__main__":
    main()
