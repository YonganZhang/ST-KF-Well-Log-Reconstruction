"""快速对比表：逐井（种子平均）RMSE 的井平均。用法: table.py role [methods...]，方法写作 model|variant（model 去掉 f_ 前缀与 _s 种子后缀）。"""
import glob, sys
import pandas as pd
role = sys.argv[1]
cols = [tuple(c.split("|")) for c in sys.argv[2:]]
d = pd.concat([pd.read_csv(f) for f in glob.glob("reports/eval/part_*.csv")])
d["m"] = d.run.str.replace(r"_s\d$", "", regex=True).str.replace(r"^f_", "", regex=True)
x = d[d.role == role]
w = x.groupby(["m", "variant", "scenario", "target", "well"]).rmse.mean().reset_index()
t = w.groupby(["scenario", "target", "m", "variant"]).rmse.mean()
ns = x.groupby(["m"]).run.nunique()
sc = ["S0_point", "S1_1m", "S1_5m", "S1_10m", "S2_20m", "S2_50m", "S2_100m", "S3_natural", "S6_onesided_50m", "S7_whole", "S1_5m_spiky", "S2_20m_spiky"]
print("seeds:", {a: int(ns.get(a, 0)) for a, _ in cols})
for tg in ["RHOB", "DTC"]:
    T = pd.DataFrame({f"{a}|{b}": t.xs((a, b), level=("m", "variant")).xs(tg, level="target") for a, b in cols}).reindex(sc)
    print(tg)
    print(T.round(3 if tg == "RHOB" else 2).to_string())
