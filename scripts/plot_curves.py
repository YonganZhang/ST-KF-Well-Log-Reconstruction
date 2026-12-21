"""画训练/验证损失曲线（每个运行一张子图），用于判断欠拟合/过拟合。用法: plot_curves.py out.png run1 run2 ..."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

out, runs = sys.argv[1], sys.argv[2:]
n = len(runs)
cols = min(4, n)
rows = (n + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
for ax, r in zip(axes.flat, runs):
    m = pd.read_csv(f"runs/{r}/metrics.csv")
    tm = m.dropna(subset=["train_mse"]).set_index("epoch")
    tr = tm.train_mse - (0.1 * tm.train_aux if "train_aux" in tm else 0)   # 去掉 ST-KF 网络的辅助 NLL 项，只画 MSE
    va = m.dropna(subset=["val_mse"]).set_index("epoch").val_mse
    ax.plot(tr.index, tr.values, label="train (masked MSE)", color="#4c72b0")
    ax.plot(va.index, va.values, label="val (5 scenarios)", color="#dd8452")
    b = va.idxmin()
    ax.axvline(b, ls="--", color="gray", lw=0.8)
    ax.set_title(f"{r}\nbest ep {b}, val {va.min():.3f}", fontsize=8)
    ax.set_ylim(0, max(0.3, float(va.iloc[2:].max()) * 1.2) if len(va) > 3 else None)
    ax.set_xlabel("epoch")
for ax in list(axes.flat)[n:]:
    ax.axis("off")
axes.flat[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(out, dpi=130)
