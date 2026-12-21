"""返修稿论文图（Fig. 3/5/6/7）共用：Times New Roman 字体注册、IEEE 栏宽、配色与显示名、panel 字母、
双目录保存（paper_r1/figures 与 reports/figures，PDF + 600 dpi PNG），以及冻结 ST-KF 的逐点内部量提取。
只读数据与冻结检查点，不训练、不改 src/rv2。"""
from __future__ import annotations

import glob
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT_DIRS = [ROOT / "paper_r1" / "figures", ROOT / "reports" / "figures"]
SINGLE, DOUBLE = 3.5, 7.16

C_STKF = "#E31A1C"
# 全文统一模型配色（Fig. 3–7 唯一真源）：取自 color-palettes.md 浮世绘 10 色 + SCI 固定配色红 #E31A1C
COLORS = {"ST-KF": C_STKF, "Transformer": "#376795", "SAITS": "#EF8A47", "BiGRU": "#528FAD", "U-Net": "#1E466E",
          "LightGBM": "#FFD06F", "Linear interpolation": "#666666", "BiLSTM": "#72BCD5",
          "ST-KF w/o inference-time robust modules": C_STKF}
EDGE = {"LightGBM": "#B8860B"}
C_OBS_ZONE, C_GAP_ZONE = "#EBF3F9", "#FFF4E0"
INK, GRIDC, SHADE = "#1A1A1A", "#E5E4E0", "#EDEDED"
UNIT = {"RHOB": "g/cm³", "DTC": "μs/ft"}
FAM = {"ST-KF": "v6b_m14", "Transformer": "v3_transformer", "SAITS": "v3_saits", "BiGRU": "v3_bigru", "U-Net": "v3_unet1d"}


def setup():
    for d in [os.path.expanduser("~/.local/share/fonts/msttcorefonts"), os.environ.get("MSTTCOREFONTS_DIR", "")]:
        for p in glob.glob(os.path.join(d, "Times*.TTF")) + glob.glob(os.path.join(d, "times*.ttf")):
            fm.fontManager.addfont(p)
    assert any(f.name == "Times New Roman" for f in fm.fontManager.ttflist), "Times New Roman 未注册"
    plt.rcParams.update({
        "font.family": "Times New Roman", "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold", "mathtext.sf": "Times New Roman",
        "axes.unicode_minus": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "font.size": 7,
        "lines.linewidth": 1.0, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False, "axes.spines.top": False,
        "axes.spines.right": False,
    })


def panel(ax, letter, dx=-0.0, dy=4):
    """粗体小写 panel 字母，放在子图外框左上角上方（以 points 偏移，跨子图对齐）。"""
    from matplotlib.transforms import offset_copy
    t = offset_copy(ax.transAxes, fig=ax.figure, x=-28 + dx, y=dy, units="points")
    ax.text(0, 1, letter, transform=t, fontsize=10, fontweight="bold", va="bottom", ha="left")


def check_fonts(fig):
    bad = set()
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text() and t.get_fontname() != "Times New Roman":
            bad.add(t.get_fontname())
        if t.get_text() and t.get_fontsize() < 7 - 1e-6:
            raise AssertionError(f"字号 < 7 pt: {t.get_text()!r} {t.get_fontsize()}")
    assert not bad, f"非 Times New Roman 字体: {bad}"
    for ax in fig.axes:
        assert not ax.get_title(), "禁止子图标题"
    assert fig._suptitle is None, "禁止 suptitle"


def save(fig, stem, info=None):
    check_fonts(fig)
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
        fig.savefig(d / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
        if info is not None:
            (d / f"{stem}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print("saved", stem)


def runs_of(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def seed_mean(fam, scen, sid, seeds=range(5)):
    return np.mean([np.load(ROOT / "runs" / f"{fam}_s{s}" / "preds" / f"{scen}.npz")[sid] for s in seeds], 0)


def internals(model, seg, gap, scen, device="cuda"):
    """与 rv2.windows.predict_segment 相同的滑窗（步长 L/2、三角权重平均）逐窗前向，返回标准化尺度的
    yhat、m、lv（骨干 logσ²）、phi（逐点 φ_t）、o（Firm 离群项）、w（IRLS 观测权重倍数，非观测点为 nan），各 (n, 2)。"""
    import torch
    from rv2 import masks
    from rv2.stkf_head import hampel_outliers
    from rv2.windows import L_WIN, assemble
    x = assemble(seg, gap, y=masks.corrupt_y(seg, scen), xin=masks.corrupt_x(seg, scen))
    n = len(x)
    L = min(L_WIN, n)
    starts = [0] if n <= L else list(range(0, n - L + 1, L // 2))
    if starts[-1] != n - L:
        starts.append(n - L)
    tw = np.minimum(np.arange(1, L + 1), np.arange(L, 0, -1)).astype(np.float64)
    tw = (tw / tw.max())[:, None]
    keys = ("yhat", "m", "lv", "phi", "o", "w")
    out = {k: np.zeros((n, 2)) for k in keys}
    acc = np.zeros((n, 1))
    head = model.head
    head.keep_internals = True
    with torch.no_grad():
        for s in starts:
            xb = torch.from_numpy(x[s:s + L])[None].to(device)
            ctx = torch.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") else nullcontext()
            with ctx:
                yh = model(xb).float()
            m, lv = model.aux
            last = head.last
            ob = model._obs.transpose(1, 2).double()
            kappa = (1 + torch.nn.functional.softplus(head.kappa_raw.double()))[None, :, None]
            o2, h = hampel_outliers(last["z"], ob, kappa, tau_min=head.tau_min, shrink=head.shrink,
                                    firm_ratio=head.firm_ratio, return_h=True)
            w = (1 - o2.abs() / (h.abs() + 1e-6)).clamp(0, 1) ** 2 if head.irls else torch.ones_like(h)
            vals = {"yhat": yh[0], "m": m.float()[0], "lv": lv.float()[0],
                    "phi": last["phi"].expand_as(last["z"])[0].T, "o": last["o"][0].T, "w": w[0].T}
            for k, v in vals.items():
                out[k][s:s + L] += v.double().cpu().numpy() * tw
            acc[s:s + L] += tw
    head.keep_internals = False
    out = {k: v / acc for k, v in out.items()}
    out["w"][~(x[:, 8:10] > 0)] = np.nan
    return out
