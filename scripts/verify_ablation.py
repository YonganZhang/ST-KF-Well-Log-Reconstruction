"""Check the six historical trained-component contrasts from seed-level scores."""
import numpy as np
import pandas as pd
from verify_results import read, check_frame

def main():
    d = read("force_per_well.csv.gz")
    columns = read("final_ablation.csv").columns[3:10]
    families = ["v6b","v6a","v5_STKF_hw","v5_STKF_w","v5_STKF_h","v3_STKF_noST","v3_STKF_noKF"]
    d["method"] = d.run.str.replace(r"_s\d+$", "", regex=True).map(dict(zip(families,columns)))
    keys = ["role","target","scenario","method"]
    cell = (d.dropna(subset=["method"]).groupby(keys+["well"]).rmse.mean()
            .groupby(level=keys).mean().reset_index())
    sc = cell.scenario
    cell["group"] = np.select([sc.isin(["S0_point","S1_1m"]), sc.str.contains("_xn"),
                                sc.eq("S7_whole"), sc.str.contains("spiky")],
                               ["极短(≤1m)","输入含噪(4档×2)","整井缺失","观测含尖峰"],"3–100m 缺失段")
    by = ["role","target","group"]
    a = cell.groupby(by+["method"]).rmse.mean().unstack()
    a.columns.name = None
    for col in columns[1:]:
        a[col+"(Δ%)"] = 100*(a[col]/a["STKF"]-1)
    check_frame(a.reset_index(), "final_ablation.csv", by)

if __name__ == "__main__":
    main()
