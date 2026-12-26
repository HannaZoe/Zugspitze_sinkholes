"""Long axes of the final Aug 2025 rims against candidate reference directions.

Description only (results); no genesis. Replaces the scattered axis tests of
geology_vs_dolines.py (faults, 134 dolines), morphometry.py (contour) and
nested_depressions.py (ice-flow proxy, 65 rims) with one run on the final
inventory. EPSG:32632.

Axis: long side of the minimum rotated rectangle of the rim (azimuth 0-180,
from north), elongation L/W; elongated rims L/W >= ELONG_MIN (sensitivity
ELONG_SENS). Multi rims (composite outlines of several pits) are reported
separately: their axis is the arrangement of the pits.

References per doline:
- local contour: DGM1 smoothed with a CONTOUR_SIGMA Gaussian, downslope + 90;
- ice-flow proxy: downslope of the DGM1 smoothed with FLOW_SIGMAS (a terrain
  proxy, not a reconstruction; see nested_depressions.py);
- nearest dGK25 fault segment (strike from faults_segments.gpkg) and the
  length-weighted mean fault strike in the window;
- bedding strike 024 deg (s0 114/32 at one shaft on the plateau, Engelbrecht;
  a single measurement);
- hillshade light: the Aug 2025 rims were drawn on the LiDAR hillshade lit
  from 315 deg (and the multidirectional one); an axis along 135-315 deg would
  point to a mapping artefact.

Statistics (axial data, doubled angles): mean axis and resultant length R,
Rayleigh test; per reference the angle difference (0-90 deg), its median and
share < 30 deg, and the alignment index mean cos(2 * difference) (1 parallel,
0 unrelated, -1 perpendicular) with a spatial block bootstrap (BLOCK_M blocks,
N_BOOT draws) because neighbouring dolines share their reference directions.
Separating correlated references: subsets where two references differ by
>= SPLIT_DEG. Geometric check: alignment with the contour by regional slope
class (a hillslope cutting a closed hollow stretches it along the contour, so
that effect should grow with slope).

Outputs (Master_Thesis): outputs/figures/doline_orientation_20250820{.csv,
_summary.csv, _splits.csv, .png}

    uv run python scripts/doline_orientation.py
"""

import sys

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from master_thesis.paths import FIGURES, MANUAL, PROCESSED

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import nested_depressions as nd  # noqa: E402

CRS = "EPSG:32632"
EPOCH, TAG = "2025-08-20", "20250820"
ELONG_MIN, ELONG_SENS = 1.3, (1.2, 1.5)
CONTOUR_SIGMA = 25.0
FLOW_SIGMAS = (250.0, 500.0)
BEDDING_STRIKE = 24.0
LIGHT_AXIS = 135.0  # 315 deg light, as an axis
SPLIT_DEG = 30.0
SLOPE_CLASSES = (0, 10, 15, 20, 90)
BLOCK_M = 200.0
N_BOOT = 2000
SEED = 20261226
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREY, TEXT, TEXT2 = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#9c9c9c",
    "#191919",
    "#666666",
)
rng = np.random.default_rng(SEED)


def load() -> pd.DataFrame:
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg")
    pg = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    pg = pg[(pg.epoch == EPOCH) & (pg.sub_pit != "yes") & pg.id.isin(pts.id)].copy()
    pg["id"] = pg.id.astype(int)
    pg[["elongation", "axis_deg"]] = [nd.axis(g) for g in pg.geometry]
    xy = np.c_[pg.centroid.x, pg.centroid.y]
    pg["x"], pg["y"] = xy[:, 0], xy[:, 1]

    z, tf = nd.load_dgm_1m()
    z2, tf2 = nd.coarsen(z, tf, 2)
    down = nd.downslope_azimuth(z2, 2.0, CONTOUR_SIGMA)
    pg["contour_deg"] = (nd.sample(down, tf2, xy) + 90) % 180
    zs = nd.smooth(z2, CONTOUR_SIGMA / 2.0)
    gy, gx = np.gradient(zs, 2.0)
    pg["reg_slope_deg"] = nd.sample(np.degrees(np.arctan(np.hypot(gx, gy))), tf2, xy)
    z5, tf5 = nd.coarsen(z, tf, 5)
    for s in FLOW_SIGMAS:
        pg[f"flow{s:g}_deg"] = nd.sample(nd.downslope_azimuth(z5, 5.0, s), tf5, xy) % 180

    seg = gpd.read_file(PROCESSED / "geology" / "faults_segments.gpkg").to_crs(CRS)
    j = gpd.sjoin_nearest(
        gpd.GeoDataFrame(geometry=gpd.points_from_xy(*xy.T), crs=CRS),
        seg[["strike_deg", "geometry"]],
        distance_col="fault_dist_m",
    )
    j = j[~j.index.duplicated()]
    pg["fault_deg"] = j.strike_deg.to_numpy() % 180
    pg["fault_dist_m"] = j.fault_dist_m.to_numpy()
    fp = gpd.read_file(PROCESSED / "uav_footprints.gpkg", layer="footprints").to_crs(CRS)
    win = fp[fp.flight.str.startswith("Aug 2025")].geometry.iloc[0]
    inw = seg.clip(win.buffer(200))
    pg.attrs["fault_set_deg"], pg.attrs["fault_set_R"] = nd.axial_mean(
        inw.strike_deg.to_numpy(), inw.length.to_numpy()
    )
    pg["fault_set_deg"] = pg.attrs["fault_set_deg"]
    pg["fault_set_R"] = pg.attrs["fault_set_R"]
    pg["bedding_deg"] = BEDDING_STRIKE
    pg["light_deg"] = LIGHT_AXIS
    sig = pd.read_csv(FIGURES / f"doline_signatures_{TAG}.csv")[["id", "confidence", "diam_m"]]
    sig = sig.rename(columns={"confidence": "extent_confidence"})
    pg = pg.merge(sig, on="id", how="left")
    pg["block"] = (np.floor(pg.x / BLOCK_M) * 1e5 + np.floor(pg.y / BLOCK_M)).astype(int)
    return pd.DataFrame(pg.drop(columns="geometry"))


REFS = {
    "contour": "contour_deg",
    "ice-flow proxy 250 m": "flow250_deg",
    "ice-flow proxy 500 m": "flow500_deg",
    "nearest fault": "fault_deg",
    "fault set mean": "fault_set_deg",
    "bedding strike": "bedding_deg",
    "hillshade light (315)": "light_deg",
}


def rayleigh(az: np.ndarray) -> tuple[float, float, float]:
    mean, r = nd.axial_mean(az)
    n = len(az)
    z = n * r**2
    p = np.exp(np.sqrt(1 + 4 * n + 4 * (n**2 - n * z)) - (1 + 2 * n))  # Zar 2010, eq. 27.4
    return mean, r, float(min(p, 1.0))


def block_boot(df: pd.DataFrame, fn) -> tuple[float, float, float]:
    est = fn(df)
    blocks = df.block.unique()
    groups = {b: df[df.block == b] for b in blocks}
    vals = []
    for _ in range(N_BOOT):
        s = pd.concat([groups[b] for b in rng.choice(blocks, len(blocks))])
        vals.append(fn(s))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return est, lo, hi


def align(col: str):
    return lambda s: float(np.mean(np.cos(np.radians(2 * nd.axial_diff(s.axis_deg, s[col])))))


def summary(df: pd.DataFrame, label: str) -> list[dict]:
    rows = []
    mean, r, p = rayleigh(df.axis_deg.to_numpy())
    rows.append(
        {
            "set": label,
            "reference": "(axis distribution)",
            "n": len(df),
            "mean_axis_deg": round(mean, 0),
            "R": round(r, 3),
            "p_rayleigh": round(p, 4),
        }
    )
    for ref, col in REFS.items():
        dd = nd.axial_diff(df.axis_deg, df[col])
        t = nd.angle_test(dd)
        a, lo, hi = block_boot(df, align(col))
        rows.append(
            {
                "set": label,
                "reference": ref,
                "n": t["n"],
                "median_diff_deg": t["median_deg"],
                "share_lt_30": t["share_lt_30"],
                "p_wilcoxon": round(t["p_wilcoxon"], 4),
                "alignment": round(a, 3),
                "align_ci_lo": round(lo, 3),
                "align_ci_hi": round(hi, 3),
            }
        )
    return rows


def splits(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pairs = [
        ("contour", "nearest fault"),
        ("contour", "ice-flow proxy 250 m"),
        ("contour", "fault set mean"),
        ("nearest fault", "ice-flow proxy 250 m"),
    ]
    for a, b in pairs:
        sub = df[nd.axial_diff(df[REFS[a]], df[REFS[b]]) >= SPLIT_DEG]
        if len(sub) < 8:
            rows.append({"pair": f"{a} vs {b}", "n": len(sub)})
            continue
        row = {"pair": f"{a} vs {b}", "n": len(sub)}
        for ref in (a, b):
            v, lo, hi = block_boot(sub, align(REFS[ref]))
            row[f"align_{ref}"] = f"{v:.2f} [{lo:.2f}, {hi:.2f}]"
            row[f"median_{ref}"] = round(
                float(np.median(nd.axial_diff(sub.axis_deg, sub[REFS[ref]]))), 1
            )
        rows.append(row)
    for lo_s, hi_s in zip(SLOPE_CLASSES[:-1], SLOPE_CLASSES[1:], strict=True):
        sub = df[(df.reg_slope_deg >= lo_s) & (df.reg_slope_deg < hi_s)]
        if len(sub) < 8:
            continue
        v, lo, hi = block_boot(sub, align("contour_deg"))
        rows.append(
            {
                "pair": f"contour, regional slope {lo_s}-{hi_s} deg",
                "n": len(sub),
                "align_contour": f"{v:.2f} [{lo:.2f}, {hi:.2f}]",
                "median_contour": round(
                    float(np.median(nd.axial_diff(sub.axis_deg, sub.contour_deg))), 1
                ),
            }
        )
    return pd.DataFrame(rows)


def figure(df: pd.DataFrame, summ: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.edgecolor": GREY,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
        }
    )
    fig = plt.figure(figsize=(12, 4.4))
    a = fig.add_subplot(1, 3, 1, projection="polar")
    el = df[(df.multi != "yes") & (df.elongation >= ELONG_MIN)]
    bins = np.radians(np.arange(0, 361, 10))
    ax2 = np.r_[el.axis_deg, el.axis_deg + 180]
    cnt, _ = np.histogram(np.radians(ax2), bins)
    a.bar(bins[:-1], cnt, width=np.radians(10), align="edge", color=BLUE, edgecolor="white", lw=0.8)
    a.set_theta_zero_location("N")
    a.set_theta_direction(-1)
    rmax = cnt.max() * 1.15
    refs = [
        (df.fault_set_deg.iloc[0], ORANGE, "fault set"),
        (BEDDING_STRIKE, AQUA, "bedding"),
        (LIGHT_AXIS, MAGENTA, "hillshade light"),
    ]
    for ang, col, lab in refs:
        for t in (ang, ang + 180):
            a.plot(
                [np.radians(t)] * 2, [0, rmax], color=col, lw=1.6, label=lab if t == ang else None
            )
    a.set_ylim(0, rmax)
    a.set_yticklabels([])
    a.set_title(
        f"a  Long axes, L/W >= {ELONG_MIN} (n = {len(el)})",
        loc="left",
        color=TEXT,
        fontsize=9.5,
        pad=14,
    )
    a.legend(loc="lower left", bbox_to_anchor=(-0.3, -0.12), frameon=False, fontsize=7.5)

    b = fig.add_subplot(1, 3, 2)
    s = summ[
        (summ.set == f"elongated (L/W >= {ELONG_MIN}), no multi")
        & (summ.reference != "(axis distribution)")
    ].reset_index(drop=True)
    y = np.arange(len(s))[::-1]
    b.errorbar(
        s.alignment,
        y,
        xerr=[s.alignment - s.align_ci_lo, s.align_ci_hi - s.alignment],
        fmt="o",
        color=BLUE,
        ecolor=TEXT2,
        ms=5,
        capsize=2,
        lw=1,
    )
    b.axvline(0, color=TEXT2, lw=0.8, ls=":")
    b.set_yticks(y, s.reference)
    b.set(xlim=(-0.6, 0.6), xlabel="alignment index (-1 perpendicular, 0 unrelated, 1 parallel)")
    b.grid(axis="x", color="#e6e6e6", lw=0.6)
    b.set_title("b  Alignment with each reference", loc="left", color=TEXT, fontsize=9.5)

    c = fig.add_subplot(1, 3, 3)
    dd = nd.axial_diff(el.axis_deg, el.contour_deg)
    c.hist(dd, bins=np.arange(0, 91, 10), color=BLUE, edgecolor="white", lw=0.8)
    c.axhline(len(dd) / 9, color=TEXT2, lw=0.8, ls=":")
    c.text(89, len(dd) / 9 + 0.3, "unrelated", ha="right", va="bottom", color=TEXT2, fontsize=7.5)
    c.set(xlabel="long axis vs local contour (deg)", ylabel="rims", xlim=(0, 90))
    c.set_title("c  Difference to the contour", loc="left", color=TEXT, fontsize=9.5)
    c.grid(axis="y", color="#e6e6e6", lw=0.6)
    for ax in (b, c):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / f"doline_orientation_{TAG}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = load()
    df.round(3).to_csv(FIGURES / f"doline_orientation_{TAG}.csv", index=False)
    single = df[df.multi != "yes"]
    print(
        f"{len(df)} rims, {len(single)} single; elongation median "
        f"{single.elongation.median():.2f}; fault set {df.fault_set_deg.iloc[0]:.0f} deg "
        f"(R {df.fault_set_R.iloc[0]:.2f})"
    )
    rows = []
    for e in (ELONG_MIN, *ELONG_SENS):
        rows += summary(single[single.elongation >= e], f"elongated (L/W >= {e}), no multi")
    rows += summary(
        single[(single.elongation >= ELONG_MIN) & (single.extent_confidence < 3)],
        f"elongated (L/W >= {ELONG_MIN}), extent confidence 1-2",
    )
    rows += summary(df[df.multi == "yes"], "multi rims")
    summ = pd.DataFrame(rows)
    summ.to_csv(FIGURES / f"doline_orientation_{TAG}_summary.csv", index=False)
    print(summ.to_string(index=False))
    sp = splits(single[single.elongation >= ELONG_MIN])
    sp.to_csv(FIGURES / f"doline_orientation_{TAG}_splits.csv", index=False)
    print(sp.to_string(index=False))
    figure(df, summ)


if __name__ == "__main__":
    main()
