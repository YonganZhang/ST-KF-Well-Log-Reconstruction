"""论文图公用：Times New Roman 注册、IEEE 尺寸、配色、双目录保存（PDF 矢量 + PNG 600 dpi）。"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_SK = Path.home() / ".ai-shared" / "skills" / "share-sci-plot"
sys.path.insert(0, str(_SK / "references"))
import figure_standards as fs  # noqa: E402  (references 版含 normalize_fonts / assert_no_caption_text)

for p in sorted((Path.home() / ".local/share/fonts/msttcorefonts").glob("Times*.TTF")):
    fm.fontManager.addfont(str(p))
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.5, "lines.linewidth": 1.0, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
})

DOUBLE_COL_IN = 7.16
PROPOSED = "#E31A1C"
# SCI 固定配色（color-palettes.md 当前默认），本文方法独占红色
SOFT = ["#6BAED6", "#FEB24C", "#800026", "#FD8D3C", "#FED976"]
GREY = "#8C8C8C"
OUT_DIRS = [ROOT / "paper_r1" / "figures", ROOT / "reports" / "figures"]


def panel_label(ax, s: str, dx: float = -0.02, dy: float = 1.02) -> None:
    ax.text(dx, dy, s, transform=ax.transAxes, ha="right", va="bottom", fontsize=10, fontweight="bold")


def save(fig, stem: str) -> None:
    fs.assert_no_caption_text(fig)
    fs.normalize_fonts(fig)
    for t in fig.findobj(matplotlib.text.Text):
        t.set_fontfamily("Times New Roman")
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03, facecolor="white")
        fig.savefig(d / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.03, facecolor="white")
        print("saved", d / f"{stem}.pdf", d / f"{stem}.png")
    plt.close(fig)
