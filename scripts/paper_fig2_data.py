import os
"""Fig. 2：数据来源与井划分。a FORCE 2020 井位按划分着色；b Taranaki 零样本井位（可用/排除）；
c FORCE 地层组深度范围（中位顶底 + 四分位）与岩性占比；d 一个验证段上由 make_masks 生成的真实缺失场景区间。

只读 data/interim/force2020_clean.parquet、splits/、data/raw/taranaki 与 reports/eval/taranaki_wells.csv。
输出 paper_r1/figures/ 与 reports/figures/ 下 fig2_basin_map_and_protocols.{pdf,png}。
a/b 底图：Natural Earth 10m land / coastline / admin-0（缓存于 ~/.cache/naturalearth，脚本外下载，只读）。
FORCE X/Y 按 ED50 / UTM 31N（EPSG:23031）转 WGS84 经纬度（31N 下全部井落在海上；32N 下 110 口落在陆上）。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
import geopandas as gpd
from pyproj import Transformer
from pathlib import Path

from _paper_fig_common import DOUBLE_COL_IN, GREY, PROPOSED, ROOT, SOFT, panel_label, plt, save
from rv2 import data, masks

PARQ = ROOT / "data" / "interim" / "force2020_clean.parquet"
SPLIT = ROOT / "splits" / "force2020_split_v1.json"
TARA = ROOT / "data" / "raw" / "taranaki" / "taranaki-basin-curated-well-logs" / "coords.csv"
TARA_W = ROOT / "reports" / "eval" / "taranaki_wells.csv"
NE = Path(os.environ.get("NATURALEARTH_DIR", "data/naturalearth"))
FORCE_CRS = "EPSG:23031"  # ED50 / UTM zone 31N
LAND, SEA, COAST = "#EFECE6", "#DCEBF7", "#4D4D4D"


def _ne(name: str) -> gpd.GeoDataFrame:
    return gpd.read_file(NE / name / f"{name}.shp")


def basemap(ax, land, coast, countries, ext) -> None:
    x0, x1, y0, y1 = ext
    ax.set_facecolor(SEA)
    gpd.clip(land, (x0 - 1, y0 - 1, x1 + 1, y1 + 1)).plot(ax=ax, color=LAND, lw=0, zorder=0)
    gpd.clip(countries.boundary, (x0 - 1, y0 - 1, x1 + 1, y1 + 1)).plot(ax=ax, color="#A6A6A6", lw=0.3, zorder=0.5)
    gpd.clip(coast, (x0 - 1, y0 - 1, x1 + 1, y1 + 1)).plot(ax=ax, color=COAST, lw=0.35, zorder=1)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(1.0 / np.cos(np.deg2rad((y0 + y1) / 2)), adjustable="box")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):g}°{'E' if v >= 0 else 'W'}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):g}°{'N' if v >= 0 else 'S'}"))
    ax.grid(lw=0.3, color="#9E9E9E", alpha=0.5, ls=":", zorder=1.5)
    for sp in ax.spines.values():
        sp.set_visible(True)


def locator(ax, land, coast, ext_big, ext_box, rect) -> None:
    ia = ax.inset_axes(rect)
    x0, x1, y0, y1 = ext_big
    ia.set_facecolor(SEA)
    gpd.clip(land, (x0 - 1, y0 - 1, x1 + 1, y1 + 1)).simplify(0.02).plot(ax=ia, color=LAND, lw=0)
    gpd.clip(coast, (x0 - 1, y0 - 1, x1 + 1, y1 + 1)).simplify(0.02).plot(ax=ia, color=COAST, lw=0.25)
    bx0, bx1, by0, by1 = ext_box
    ia.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=PROPOSED, lw=0.9, zorder=5))
    ia.set_xlim(x0, x1)
    ia.set_ylim(y0, y1)
    ia.set_aspect(1.0 / np.cos(np.deg2rad((y0 + y1) / 2)), adjustable="box")
    ia.set_xticks([])
    ia.set_yticks([])
    for sp in ia.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)


def north_arrow(ax, x, y, h=0.075) -> None:
    """两色指北针（轴坐标）：左半黑、右半白。"""
    w = h * 0.38
    kw = dict(transform=ax.transAxes, ec="k", lw=0.5, zorder=8)
    ax.add_patch(Polygon([(x, y + h), (x - w, y), (x, y + 0.25 * h)], fc="k", **kw))
    ax.add_patch(Polygon([(x, y + h), (x + w, y), (x, y + 0.25 * h)], fc="white", **kw))
    ax.text(x, y + h + 0.01, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=7, zorder=8)


def scale_bar(ax, lon0, lat0, km_steps, h_deg) -> None:
    """分段黑白比例尺（数据坐标）：在纬度 lat0 处按 111.32·cos(lat) km/° 换算经度长度。"""
    kpd = 111.32 * np.cos(np.deg2rad(lat0))
    for i, (a, b) in enumerate(zip(km_steps[:-1], km_steps[1:])):
        ax.add_patch(Rectangle((lon0 + a / kpd, lat0), (b - a) / kpd, h_deg, fc="k" if i % 2 == 0 else "white",
                               ec="k", lw=0.5, zorder=8))
    for k in km_steps:
        ax.text(lon0 + k / kpd, lat0 + 1.6 * h_deg, f"{k:g}", ha="center", va="bottom", fontsize=7, zorder=8)
    ax.text(lon0 + km_steps[-1] / kpd + 0.025 * (ax.get_xlim()[1] - ax.get_xlim()[0]), lat0 + h_deg / 2,
            "km", ha="left", va="center", fontsize=7, zorder=8)

ROLE_STYLE = {  # role: (display, color, marker)
    "train": ("Train", SOFT[0], "o"),
    "val": ("Validation", SOFT[1], "s"),
    "id_test": ("In-distribution blind", PROPOSED, "D"),
    "spatial_blind": ("Spatially blind", SOFT[2], "^"),
    "official_hidden": ("Official hidden", SOFT[3], "v"),
}
# 地层组按年代从新到老（北海挪威段岩石地层表）；只画数据中出现的组
GROUP_ORDER = ["NORDLAND GP.", "HORDALAND GP.", "ROGALAND GP.", "SHETLAND GP.", "CROMER KNOLL GP.",
               "TYNE GP.", "VIKING GP.", "BOKNFJORD GP.", "VESTLAND GP.", "DUNLIN GP.", "BAAT GP.",
               "HEGRE GP.", "ZECHSTEIN GP.", "ROTLIEGENDES GP."]
# FORCE 2020 岩性代码 -> 合并类别
LITHO = {30000: "Sandstone", 65030: "Sandstone–shale", 65000: "Shale", 80000: "Marl",
         70000: "Carbonate", 70032: "Carbonate", 74000: "Carbonate",
         88000: "Evaporite", 86000: "Evaporite", 99000: "Other", 90000: "Other", 93000: "Other"}
LITHO_COL = {"Sandstone": "#FED976", "Sandstone–shale": "#FEB24C", "Shale": "#6BAED6", "Marl": "#FD8D3C",
             "Carbonate": "#800026", "Evaporite": PROPOSED, "Other": GREY}
SCEN_SHOW = [("S0_point", "Point (0.15–0.46 m)"), ("S1_1m", "1 m gap"), ("S1_3m", "3 m gap"), ("S1_5m", "5 m gap"),
             ("S1_10m", "10 m gap"), ("S2_20m", "20 m gap"), ("S2_50m", "50 m gap"), ("S2_100m", "100 m gap"),
             ("S3_natural", "Natural gaps"), ("S6_onesided_10m", "One-sided 10 m"),
             ("S6_onesided_50m", "One-sided 50 m"), ("S7_whole", "Whole well")]


def group_name(g: str) -> str:
    return g.replace(" GP.", "").title()


def main() -> None:
    split = json.loads(SPLIT.read_text())
    roles = pd.Series(split["roles"])
    excluded = list(split["excluded_wells_n_core_lt_1000"])
    df = pd.read_parquet(PARQ, columns=["WELL", "DEPTH", "X", "Y", "GROUP", "FORCE_2020_LITHOFACIES_LITHOLOGY"])
    loc = df.groupby("WELL")[["X", "Y"]].median()
    loc["X"], loc["Y"] = Transformer.from_crs(FORCE_CRS, "EPSG:4326", always_xy=True).transform(
        loc.X.to_numpy(), loc.Y.to_numpy())  # X = lon, Y = lat
    counts = roles.value_counts()
    print("split counts:", counts.to_dict(), "total", int(counts.sum()), "excluded", len(excluded))

    # Taranaki
    tc = pd.read_csv(TARA).drop_duplicates("WELL_NAME")
    tw = pd.read_csv(TARA_W)
    usable = set(tw.loc[tw.usable, "well"])
    tc["usable"] = tc.WELL_NAME.isin(usable)
    print("taranaki wells with coords:", len(tc), "usable:", int(tc.usable.sum()))

    # 地层组顶底（每井每组的最浅/最深采样深度），只统计划分内井
    d = df[df.WELL.isin(roles.index) & df.GROUP.notna()]
    tb = d.groupby(["GROUP", "WELL"]).DEPTH.agg(["min", "max"]).reset_index()
    groups = [g for g in GROUP_ORDER if g in set(tb.GROUP)]
    missing = sorted(set(tb.GROUP) - set(groups))
    assert not missing, f"unordered groups: {missing}"
    print("groups:", [group_name(g) for g in groups])
    lith = d.dropna(subset=["FORCE_2020_LITHOFACIES_LITHOLOGY"]).copy()
    lith["L"] = lith.FORCE_2020_LITHOFACIES_LITHOLOGY.astype(int).map(LITHO)
    assert lith.L.notna().all()
    frac = pd.crosstab(lith.GROUP, lith.L, normalize="index").reindex(groups).fillna(0)

    # 真实掩码：验证井中最长的段
    ds = data.load()
    segs = [s for w in ds.wells("val") for s in ds.segments[w]]
    seg = max(segs, key=lambda s: len(s.depth))
    mk = masks.make_masks(ds, roles=("val",))
    rhob = ds.norm.y_inv(seg.y)[:, 0].astype(float)
    rhob[~seg.y_eval[:, 0]] = np.nan
    print("panel d segment:", seg.seg_id, f"{seg.depth[0]:.1f}-{seg.depth[-1]:.1f} m")

    # ---------------- layout ----------------
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.9))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.0], hspace=0.36, left=0.07, right=0.99,
                              top=0.93, bottom=0.07)
    top = gridspec.GridSpecFromSubplotSpec(1, 2, outer[0], width_ratios=[1.0, 1.0], wspace=0.34)
    bot = gridspec.GridSpecFromSubplotSpec(1, 2, outer[1], width_ratios=[1.0, 1.1], wspace=0.40)

    land, coast, ctry = _ne("ne_10m_land"), _ne("ne_10m_coastline"), _ne("ne_10m_admin_0_countries")
    onland = int(land.cx[-5:15, 50:65].union_all().contains(gpd.points_from_xy(loc.X, loc.Y)).sum())
    print(f"FORCE wells on land after {FORCE_CRS}: {onland}; 16/10-1 at", loc.loc["16/10-1"].round(3).tolist()
          if "16/10-1" in loc.index else "absent")
    assert onland == 0

    # a FORCE map (WGS84 lon/lat)
    ax = fig.add_subplot(top[0])
    ext_a = (-1.2, 9.6, 57.3, 62.4)
    basemap(ax, land, coast, ctry, ext_a)
    for r, (lab, c, m) in ROLE_STYLE.items():
        w = roles.index[roles == r]
        ax.scatter(loc.loc[w, "X"], loc.loc[w, "Y"], s=14, c=c, marker=m, edgecolors="k", linewidths=0.3,
                   label=f"{lab} ({len(w)} wells)", zorder=3)
    ex = [w for w in excluded if w in loc.index]
    ax.scatter(loc.loc[ex, "X"], loc.loc[ex, "Y"], s=14, marker="x", c="#555555", linewidths=0.7,
               label=f"Excluded ({len(ex)} wells)", zorder=2)
    ax.set_xticks(range(0, 10, 2))
    ax.set_yticks(range(58, 63))
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handletextpad=0.2, columnspacing=0.35,
              borderaxespad=0.2, fontsize=7, title=f"Norwegian North Sea (FORCE 2020, {len(roles)} wells)",
              title_fontsize=7, alignment="left")
    locator(ax, land, coast, (-10, 15, 50, 65), ext_a, [0.70, 0.70, 0.29, 0.29])
    north_arrow(ax, 0.08, 0.84)
    scale_bar(ax, -0.8, 57.55, [0, 50, 100], 0.07)
    panel_label(ax, "a", dx=-0.13, dy=1.17)

    # b Taranaki map (WGS84 lon/lat)
    ax = fig.add_subplot(top[1])
    ext_b = (171.3, 176.3, -41.6, -37.4)
    basemap(ax, land, coast, ctry, ext_b)
    ex_t = tc[~tc.usable]
    us_t = tc[tc.usable]
    ax.scatter(ex_t.LONG, ex_t.LAT, s=7, marker="x", c="#555555", linewidths=0.5,
               label=f"Excluded ({len(ex_t)} wells)", zorder=2)
    ax.scatter(us_t.LONG, us_t.LAT, s=12, c=SOFT[0], edgecolors="k", linewidths=0.3,
               label=f"Zero-shot test ({len(us_t)} wells)", zorder=3)
    ax.set_xticks(range(172, 177))
    ax.set_yticks(range(-41, -37))
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.2, columnspacing=0.8,
              borderaxespad=0.2, title=f"Taranaki Basin, New Zealand ({len(us_t)} zero-shot wells)",
              title_fontsize=7, alignment="left")
    locator(ax, land, coast, (166, 179, -47, -34), ext_b, [0.70, 0.70, 0.29, 0.29])
    north_arrow(ax, 0.08, 0.84)
    scale_bar(ax, 175.0, -41.35, [0, 25, 50], 0.05)
    panel_label(ax, "b", dx=-0.15, dy=1.17)

    # c stratigraphy: depth bars + lithology fraction
    cg = gridspec.GridSpecFromSubplotSpec(1, 2, bot[0], width_ratios=[1.35, 1.0], wspace=0.06)
    ax = fig.add_subplot(cg[0])
    ax_c = ax
    y = np.arange(len(groups))
    for i, g in enumerate(groups):
        t = tb[tb.GROUP == g]
        q_top = t["min"].quantile([0.25, 0.5, 0.75]).to_numpy()
        q_bot = t["max"].quantile([0.25, 0.5, 0.75]).to_numpy()
        ax.barh(i, q_bot[1] - q_top[1], left=q_top[1], height=0.6, color=SOFT[0], edgecolor="k", lw=0.3)
        ax.errorbar([q_top[1], q_bot[1]], [i, i], xerr=[[q_top[1] - q_top[0], q_bot[1] - q_bot[0]],
                    [q_top[2] - q_top[1], q_bot[2] - q_bot[1]]], fmt="none", ecolor="k", elinewidth=0.6,
                    capsize=1.5, capthick=0.6)
        ax.text(q_bot[2] + 40, i, f"{t.WELL.nunique()}", va="center", ha="left", fontsize=7)
    ax.set_yticks(y, [group_name(g) for g in groups])
    ax.invert_yaxis()
    ax.set_xlabel("Depth (m)")
    ax.set_xlim(0, None)
    ax.grid(axis="x", lw=0.3, alpha=0.4)
    c_handles = [Patch(fc=SOFT[0], ec="k", lw=0.3, label="Median top–base"),
                 Line2D([], [], color="k", lw=0.6, marker="|", label="IQR")]
    panel_label(ax, "c", dx=-0.42, dy=1.13)
    axl = fig.add_subplot(cg[1], sharey=ax)
    left = np.zeros(len(groups))
    for L, col in LITHO_COL.items():
        v = frac[L].to_numpy() if L in frac else np.zeros(len(groups))
        axl.barh(y, v, left=left, height=0.6, color=col, edgecolor="k", lw=0.2, label=L)
        left += v
    axl.set_xlim(0, 1)
    axl.set_xlabel("Lithology fraction")
    axl.tick_params(axis="y", left=False, labelleft=False)
    lh, ll = axl.get_legend_handles_labels()
    ax.legend(handles=c_handles + lh, labels=[h.get_label() for h in c_handles] + ll, loc="lower left",
              bbox_to_anchor=(-0.02, 1.0), ncol=5, handlelength=1.0, handletextpad=0.3, columnspacing=0.6,
              borderaxespad=0.2)

    # d gap scenarios on real masks
    dg = gridspec.GridSpecFromSubplotSpec(2, 1, bot[1], height_ratios=[1.0, 3.2], hspace=0.08)
    axc = fig.add_subplot(dg[0])
    axc.plot(seg.depth, rhob, color="k", lw=0.5)
    axc.set_ylabel("RHOB\n(g/cm$^3$)")
    axc.tick_params(axis="x", labelbottom=False)
    from matplotlib.transforms import blended_transform_factory
    axc.text(-0.25, 1.13, "d", transform=blended_transform_factory(axc.transAxes, ax_c.transAxes),
             ha="right", va="bottom", fontsize=10, fontweight="bold")
    axd = fig.add_subplot(dg[1], sharex=axc)
    span = seg.depth[-1] - seg.depth[0]
    for i, (sc, lab) in enumerate(SCEN_SHOW):
        m = mk[sc][seg.seg_id]
        color = PROPOSED if sc.startswith(("S0", "S1", "S2")) else SOFT[2]
        for a, b in masks._runs(m):
            d0, d1 = seg.depth[a], seg.depth[b - 1] + data.STEP_M
            axd.broken_barh([(d0, d1 - d0)], (i - 0.32, 0.64), facecolors=color, edgecolor="none")
            if d1 - d0 < 0.004 * span:  # 太短在全段尺度上看不见：叠一个竖线标记位置
                axd.plot([(d0 + d1) / 2] * 2, [i - 0.32, i + 0.32], color=color, lw=0.5)
    axd.set_yticks(range(len(SCEN_SHOW)), [s[1] for s in SCEN_SHOW])
    axd.set_ylim(len(SCEN_SHOW) - 0.5, -0.5)
    ok = np.flatnonzero(masks._usable(seg))
    axd.set_xlim(seg.depth[ok[0]] - 20, seg.depth[ok[-1]] + 20)
    axd.set_xlabel("Measured depth (m)")
    axd.grid(axis="x", lw=0.3, alpha=0.4)
    for ax_ in (axc, axd):
        ax_.spines["right"].set_visible(True)
        ax_.spines["top"].set_visible(True)

    save(fig, "fig2_basin_map_and_protocols")


if __name__ == "__main__":
    main()
