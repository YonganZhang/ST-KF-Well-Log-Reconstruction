"""按运行名比较（不做种子平均）：table_runs.py role run1 run2 ...（run 名对应 part_*.csv 中的 run 列；linear 可直接写）。"""
import glob, sys
import pandas as pd
role, runs = sys.argv[1], sys.argv[2:]
d = pd.concat([pd.read_csv(f) for f in glob.glob("reports/eval/part_*.csv")])
d = d[(d.role == role) & (d.variant == "net") & d.run.isin(runs)].drop_duplicates(["run", "well", "scenario", "target"])
t = d.groupby(["scenario", "target", "run"]).rmse.mean().unstack("run")[runs]
sc = ["S0_point", "S1_1m", "S1_5m", "S2_20m", "S2_50m", "S2_100m", "S3_natural", "S7_whole", "S1_5m_spiky", "S2_20m_spiky", "S2_20m_xnoise", "S7_whole_xnoise"]
for tg, dec in (("RHOB", 3), ("DTC", 2)):
    print(tg); print(t.xs(tg, level="target").reindex(sc).round(dec).to_string())
