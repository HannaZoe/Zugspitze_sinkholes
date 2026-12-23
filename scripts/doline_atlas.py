"""Atlas of the mapped dolines: one row per doline, to check the signatures by eye.

Per doline (Aug 2025, EPSG:32632, 20 cm grid): LiDAR multidirectional hillshade
and RGB ortho with the mapped rim (and the deepest point below the lid), the
radial depth profile in metres below a lid plane fitted through the rim heights
(median of N_RAYS rays from the deepest LiDAR point, s = 0 there, s = 1 at the
rim), for the LiDAR DSM and the RGB-SfM DSM each with its own lid, and the main
numbers of doline_signatures.py. The deepest point comes from the RGB-SfM DSM
where it reaches SFM_DEEPER deeper than the LiDAR DSM (deep shafts that the
LiDAR DSM bridges over, e.g. 24 and 25, confirmed in the field). Six dolines
per page, sorted by id.

Input: Master_Thesis/data/processed/doline_signatures_20250820.gpkg
Output: Master_Thesis/outputs/figures/doline_atlas_20250820.pdf
"""

import sys

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from matplotlib.backends.backend_pdf import PdfPages
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from scipy import ndimage

from master_thesis.paths import FIGURES, INTERIM, PROCESSED

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import doline_signatures as sig  # noqa: E402

GRID = INTERIM / "coregistered_20cm"
HILLSHADE = GRID / "hillshade" / "20250820_terra_ppk_lidar_dsm_hillshade_multi.tif"
ORTHO = GRID / "20250820_terra_ppk_rgb_om.tif"
DSMS = {"LiDAR DSM": (sig.LIDAR, "#257de0"), "RGB-SfM DSM": (sig.RGBDSM, "#f47230")}
INK, INK2, GRIDC = "#191919", "#666666", "#e0e0e0"
PER_PAGE = 6
SFM_DEEPER = 0.5  # m
OUT = FIGURES / "doline_atlas_20250820.pdf"


def window(src, g, half):
    cx, cy = g.centroid.x, g.centroid.y
    b = (cx - half, cy - half, cx + half, cy + half)
    w = from_bounds(*b, src.transform)
    return src.read(window=w, boundless=True, fill_value=0), b


def depth_profile(src, g, x0, y0) -> np.ndarray | None:
    """Median depth below the lid (m) along normalised radius sig.S."""
    win = from_bounds(*g.buffer(sig.PROFILE_OUT * np.sqrt(g.area) + 3).bounds, src.transform)
    win = win.round_offsets().round_lengths()
    z = src.read(1, window=win, boundless=True, masked=True).astype("f8").filled(np.nan)
    tf = src.window_transform(win)
    ring = g.exterior
    p = np.array([ring.interpolate(t).coords[0] for t in np.arange(0, ring.length, sig.RES)])
    pr, pc = rasterio.transform.rowcol(tf, p[:, 0], p[:, 1])
    zr = z[np.clip(pr, 0, z.shape[0] - 1), np.clip(pc, 0, z.shape[1] - 1)]
    ok = np.isfinite(zr)
    if ok.sum() < 6:
        return None
    med = np.median(zr[ok])
    mad = 1.4826 * np.median(np.abs(zr[ok] - med)) or 0.01
    keep = ok & (np.abs(zr - med) <= 3 * mad)
    coef, *_ = np.linalg.lstsq(np.c_[np.ones(keep.sum()), p[keep]], zr[keep], rcond=None)
    prof = []
    for ang in np.linspace(0, 2 * np.pi, sig.N_RAYS, endpoint=False):
        d = sig.ray_rim_distance(g, x0, y0, ang)
        if not np.isfinite(d) or d < 2 * sig.RES:
            continue
        xs, ys = x0 + sig.S * d * np.cos(ang), y0 + sig.S * d * np.sin(ang)
        cols, rows = ~tf * (xs, ys)
        v = ndimage.map_coordinates(z, [rows - 0.5, cols - 0.5], order=1, cval=np.nan)
        prof.append(coef[0] + coef[1] * xs + coef[2] * ys - v)
    return np.nanmedian(np.array(prof), axis=0) if len(prof) >= 6 else None


def deepest_point(src, g) -> tuple[float, float, float]:
    win = from_bounds(*g.buffer(1).bounds, src.transform).round_offsets().round_lengths()
    z = src.read(1, window=win, masked=True).astype("f8").filled(np.nan)
    tf = src.window_transform(win)
    ins = ~geometry_mask([g], z.shape, tf, all_touched=True) & np.isfinite(z)
    ring = g.exterior
    p = np.array([ring.interpolate(t).coords[0] for t in np.arange(0, ring.length, sig.RES)])
    pr, pc = rasterio.transform.rowcol(tf, p[:, 0], p[:, 1])
    zr = z[np.clip(pr, 0, z.shape[0] - 1), np.clip(pc, 0, z.shape[1] - 1)]
    ok = np.isfinite(zr)
    coef, *_ = np.linalg.lstsq(np.c_[np.ones(ok.sum()), p[ok]], zr[ok], rcond=None)
    yy, xx = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
    gx, gy = rasterio.transform.xy(tf, yy.ravel(), xx.ravel())
    lid = (coef[0] + coef[1] * np.asarray(gx) + coef[2] * np.asarray(gy)).reshape(z.shape)
    dep = np.where(ins, lid - z, -np.inf)
    r, c = np.unravel_index(np.argmax(dep), z.shape)
    return (*(tf * (c + 0.5, r + 0.5)), float(dep[r, c]))


def fmt(v, f="{:.2f}"):
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f.format(v)


def row(axs, r, srcs) -> None:
    g = r.geometry
    half = max(5.0, 1.4 * np.sqrt(g.area / np.pi) + 2)
    # deepest point from the LiDAR DSM, unless the RGB-SfM DSM reaches SFM_DEEPER deeper
    # (deep shafts the LiDAR DSM bridges over)
    xl, yl, dl = deepest_point(srcs["LiDAR DSM"], g)
    xs, ys, ds = deepest_point(srcs["RGB-SfM DSM"], g)
    from_sfm = ds - dl > SFM_DEEPER
    x0, y0 = (xs, ys) if from_sfm else (xl, yl)
    for a, src, gray in ((axs[0], srcs["hs"], True), (axs[1], srcs["rgb"], False)):
        img, b = window(src, g, half)
        img = img[0] if gray else np.moveaxis(img[:3], 0, -1).clip(0, 255).astype(np.uint8)
        a.imshow(img, extent=(b[0], b[2], b[1], b[3]), cmap="gray" if gray else None)
        gpd.GeoSeries([g]).boundary.plot(ax=a, color="#ee7fac" if gray else "#00e5ff", lw=0.9)
        a.plot([x0], [y0], marker="+", color="#ee7fac" if gray else "#00e5ff", ms=6, mew=1)
        a.set_xlim(b[0], b[2])
        a.set_ylim(b[1], b[3])
        a.set_xticks([])
        a.set_yticks([])
    note = "  centre from RGB-SfM DSM" if from_sfm else ""
    axs[0].set_title(f"#{r.id}  ({2 * half:.0f} m){note}", fontsize=8, loc="left", color=INK)
    a = axs[2]
    for name, (_, col) in DSMS.items():
        p = depth_profile(srcs[name], g, x0, y0)
        if p is not None:
            a.plot(sig.S, -p, color=col, lw=1.6, label=name)
    a.axvline(1.0, color=INK2, lw=0.6, ls=":")
    a.axhline(0, color=GRIDC, lw=0.6)
    a.set_xlim(0, sig.PROFILE_OUT)
    a.tick_params(labelsize=6, colors=INK2)
    a.set_xlabel("normalised radius (1 = rim)", fontsize=6, color=INK2)
    a.set_ylabel("height below lid (m)", fontsize=6, color=INK2)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.grid(axis="y", color=GRIDC, lw=0.5)
    txt = (
        f"type {r.get('type', '-')}   multi {r.multi}   conf. {r.confidence}\n"
        f"D {fmt(r.diam_m, '{:.1f}')} m   depth {fmt(r.prof_depth_m)} m   "
        f"d/D {fmt(r.d_over_D)}\n"
        f"RGB-SfM below ring {fmt(r.rgbdsm_depth_below_ring)} m "
        f"(LiDAR {fmt(r.lidar_depth_below_ring)})\n"
        f"profile exp. {fmt(r.prof_exponent)}   edge {fmt(r.prof_edge_sharpness_deg, '{:.0f}')}"
        f" deg   max slope {fmt(r.prof_max_slope_deg, '{:.0f}')} deg\n"
        f"closure {fmt(r.prof_closure_share)}   offset {fmt(r.prof_offset_share)}   "
        f"sub-pits {fmt(r.prof_n_subpits, '{:.0f}')}   "
        f"rim tilt {fmt(r.prof_rim_tilt_deg, '{:.0f}')} deg\n"
        f"elong. {fmt(r.elongation)}   circ. {fmt(r.circularity)}   "
        f"reg. slope {fmt(r.reg_slope_deg, '{:.0f}')} deg\n"
        f"vis. LiDAR {fmt(r.vis_lidar, '{:.1f}')}   "
        f"RGB bright. {fmt(r.vis_rgb_brightness, '{:.1f}')}   "
        f"colour {fmt(r.vis_rgb_colour, '{:.1f}')}\n"
        f"RGB core {fmt(r.rgb_gray_core)}   wall {fmt(r.rgb_gray_wall)}   "
        f"shadow {fmt(r.rgb_shadow_share)}"
    )
    axs[3].set_axis_off()
    axs[3].text(0, 0.95, txt, fontsize=6.2, va="top", ha="left", color=INK, family="monospace")


def main() -> None:
    d = gpd.read_file(PROCESSED / "doline_signatures_20250820.gpkg").sort_values("id")
    d = d.reset_index(drop=True)
    srcs = {k: rasterio.open(p) for k, (p, _) in DSMS.items()}
    srcs["hs"], srcs["rgb"] = rasterio.open(HILLSHADE), rasterio.open(ORTHO)
    with PdfPages(OUT) as pdf:
        for start in range(0, len(d), PER_PAGE):
            fig, ax = plt.subplots(PER_PAGE, 4, figsize=(8.27, 11.69),
                                   gridspec_kw={"width_ratios": [1, 1, 1.3, 1.5]})  # fmt: skip
            for a in ax.flat:
                a.set_axis_off()
            for k, (_, r) in enumerate(d.iloc[start : start + PER_PAGE].iterrows()):
                for a in ax[k, :3]:
                    a.set_axis_on()
                row(ax[k], r, srcs)
            h, lab = ax[0, 2].get_legend_handles_labels()
            fig.legend(h, lab, loc="upper right", fontsize=7, frameon=False, ncol=2)
            fig.suptitle(
                "Doline atlas, Aug 2025 (left: LiDAR hillshade, pink = mapped rim, + = deepest "
                "point below the lid; middle: RGB)",
                fontsize=7.5, x=0.02, ha="left", color=INK,
            )  # fmt: skip
            fig.tight_layout(rect=(0, 0, 1, 0.975))
            pdf.savefig(fig, dpi=150)
            plt.close(fig)
            print(f"page {start // PER_PAGE + 1}", flush=True)
    for s in srcs.values():
        s.close()
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
