"""Multi-scale closed depressions from the DGM1, and doline axes vs an ice-flow proxy.

Part 1 - nesting. Do the dolines sit inside larger closed hollows (10-500 m)?
- DGM1 (Bavaria, 1 m, EPSG:25832, all local tiles, ~5 x 4 km so that hollows of
  a few hundred metres are not cut by the frame), reprojected to EPSG:32632.
- The mapped dolines are removed first: inside each final Aug 2025 rim (+1 m)
  the surface is set to the lowest height on the ring around it (its spill
  level), so a doline can never find itself as a hollow.
- Scales: Gaussian low-pass with sigma 2, 5, 10, 25 m on a 2 m grid, then sink
  fill by morphological reconstruction (frame and nodata drain, as in
  make_depressions.py). A hollow = depth >= DEPTH_MIN and equivalent diameter
  >= MIN_DIAM_M. Smoothing removes forms much smaller than ~2-3 sigma, so each
  scale keeps hollows from about its own size upwards.
- Size classes: hollows >= 10, >= 30 and >= 100 m equivalent diameter.
- Test: share of doline centroids inside a hollow vs random points in the Aug
  2025 footprint (Monte Carlo, N_SIM sets of the same size), once for the whole
  footprint and once for Wettersteinkalk only (dolines are 91-92 % on it).

Part 2 - orientation. Long axes of elongated rims (L/W >= 1.3, min rotated
rectangle, as morphometry.py) against
- an ice-flow proxy: steepest descent of the DGM1 smoothed with sigma 250 m and
  500 m (ice flows down its surface slope; at plateau scale the surface follows
  the bed). This is a terrain proxy, not a reconstruction.
- the axes of the larger elongated hollows (sigma 10 m scale), a second proxy
  for glacial streamlining,
- the local contour (sigma 25 m) as the known control (log 2026-11-19: axes run
  along the contour).
Angles are axial (0-90 deg); 45 deg = unrelated. Because the plateau dips E,
regional flow and local slope are similar almost everywhere; the subset where
they differ by >= 30 deg is reported separately, because only there the two
explanations predict different axes.

Outputs: data/processed/depressions/multiscale_depressions.gpkg (layer per
scale), nesting_per_doline.csv, nesting_summary.csv, axes_per_doline.csv,
axes_summary.csv, nested_depressions.png
"""

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize, shapes
from rasterio.merge import merge
from rasterio.warp import reproject
from scipy import ndimage, stats
from shapely.geometry import shape
from skimage.morphology import reconstruction

from master_thesis.paths import MANUAL, PROCESSED, RAW

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CRS = "EPSG:32632"
EPOCH = "2025-08-20"
OUT = PROCESSED / "depressions"
RES = 2.0
SIGMAS = [2.0, 5.0, 10.0, 25.0]
DEPTH_MIN = 0.2
MIN_DIAM_M = 10.0
# (depth, min eq. diameter): base, depth sensitivity, and size classes. Hollows of
# 10-30 m are often the outer funnel of a single doline (wider than its mapped rim),
# so only >= 30 m counts as a host independent of the doline itself.
VARIANTS = [(0.2, 10.0), (0.5, 10.0), (0.2, 30.0), (0.2, 100.0)]
FLOW_SIGMAS = [250.0, 500.0]
CONTOUR_SIGMA = 25.0
ELONG_MIN = 1.3
N_SIM = 999
RNG = np.random.default_rng(7)


def load_dgm_1m() -> tuple[np.ndarray, rasterio.Affine]:
    """All local DGM1 tiles reprojected to a 1 m EPSG:32632 grid."""
    srcs = [rasterio.open(f) for f in sorted((RAW / "bavaria_dgm1").glob("*.tif"))]
    z, tf = merge(srcs, res=1.0, resampling=Resampling.bilinear)
    src_crs = srcs[0].crs
    for s in srcs:
        s.close()
    z = z[0].astype("f4")
    z[z < -1000] = np.nan
    h, w = z.shape
    dst_tf, dw, dh = rasterio.warp.calculate_default_transform(
        src_crs, CRS, w, h, *rasterio.transform.array_bounds(h, w, tf), resolution=1.0
    )
    out = np.full((dh, dw), np.nan, "f4")
    reproject(z, out, src_transform=tf, src_crs=src_crs, dst_transform=dst_tf, dst_crs=CRS,
              resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)  # fmt: skip
    return out, dst_tf


def remove_dolines(z: np.ndarray, tf, rims: gpd.GeoSeries) -> np.ndarray:
    """Fill each rim (+1 m) to the lowest height on a 2 m ring around it."""
    inner = rasterize([(g.buffer(1.0), i + 1) for i, g in enumerate(rims)], z.shape,
                      transform=tf, dtype="int32")  # fmt: skip
    outer = rasterize([(g.buffer(3.0), i + 1) for i, g in enumerate(rims)], z.shape,
                      transform=tf, dtype="int32")  # fmt: skip
    ring = np.where(inner == 0, outer, 0)
    idx = np.arange(1, len(rims) + 1)
    spill = ndimage.minimum(np.nan_to_num(z, nan=np.inf), ring, idx)
    lid = np.concatenate([[np.nan], spill]).astype("f4")
    out = z.copy()
    m = inner > 0
    out[m] = np.fmax(z[m], lid[inner[m]])  # never lower the surface
    return out


def coarsen(z: np.ndarray, tf, f: int) -> tuple[np.ndarray, rasterio.Affine]:
    h, w = (z.shape[0] // f) * f, (z.shape[1] // f) * f
    blocks = z[:h, :w].reshape(h // f, f, w // f, f)
    with np.errstate(invalid="ignore"):
        zc = np.nanmean(blocks, axis=(1, 3))
    return zc.astype("f4"), tf * tf.scale(f)


def smooth(z: np.ndarray, sigma_px: float) -> np.ndarray:
    valid = np.isfinite(z)
    if sigma_px <= 0:
        return z
    wsum = ndimage.gaussian_filter(valid.astype("f4"), sigma_px)
    zs = ndimage.gaussian_filter(np.where(valid, z, 0).astype("f4"), sigma_px)
    return np.where(valid & (wsum > 0.5), zs / np.maximum(wsum, 1e-6), np.nan).astype("f4")


def sink_depth(z: np.ndarray) -> np.ndarray:
    valid = np.isfinite(z)
    outlet = ~valid
    outlet[[0, -1], :] = outlet[:, [0, -1]] = True
    surface = np.where(valid, z, np.nanmin(z) - 1).astype("f8")
    seed = np.where(outlet, surface, surface.max())
    filled = reconstruction(seed, surface, method="erosion")
    return np.where(valid, filled - surface, np.nan).astype("f4")


def hollows(depth: np.ndarray, dmin: float, px_area: float, min_diam: float = MIN_DIAM_M
            ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Label image of hollows (depth >= dmin, eq. diameter >= min_diam) and their areas."""
    lab, n = ndimage.label(np.nan_to_num(depth) >= dmin)
    area = ndimage.sum_labels(np.ones_like(depth), lab, np.arange(1, n + 1)) * px_area
    keep = np.concatenate([[False], 2 * np.sqrt(area / np.pi) >= min_diam])
    lab = np.where(keep[lab], lab, 0)
    return lab, np.concatenate([[0.0], area])


def sample(arr: np.ndarray, tf, xy: np.ndarray) -> np.ndarray:
    r, c = rasterio.transform.rowcol(tf, xy[:, 0], xy[:, 1])
    r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < arr.shape[0]) & (c >= 0) & (c < arr.shape[1])
    out = np.full(len(xy), np.nan)
    out[ok] = arr[r[ok], c[ok]]
    return out


def random_points(domain, n: int) -> np.ndarray:
    x0, y0, x1, y1 = domain.bounds
    out: list = []
    while len(out) < n:
        xy = RNG.uniform([x0, y0], [x1, y1], size=(n * 3, 2))
        out.extend(xy[gpd.GeoSeries(gpd.points_from_xy(*xy.T)).within(domain).to_numpy()])
    return np.asarray(out[:n])


def axis(geom) -> tuple[float, float]:
    """Elongation L/W and azimuth (0-180) of the long side of the min rotated rectangle."""
    c = np.asarray(geom.minimum_rotated_rectangle.exterior.coords)[:4]
    e = np.diff(np.vstack([c, c[:1]]), axis=0)[:2]
    lens = np.hypot(e[:, 0], e[:, 1])
    i = int(np.argmax(lens))
    az = np.degrees(np.arctan2(e[i, 0], e[i, 1])) % 180
    return float(lens.max() / max(lens.min(), 1e-6)), float(az)


def downslope_azimuth(z: np.ndarray, res: float, sigma_m: float) -> np.ndarray:
    zs = smooth(z, sigma_m / res)
    dzdy, dzdx = np.gradient(zs, -res, res)
    return (np.degrees(np.arctan2(-dzdx, -dzdy)) % 360).astype("f4")


def axial_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between two axes, 0-90 deg."""
    d = np.abs((np.asarray(a) - np.asarray(b)) % 180)
    return np.minimum(d, 180 - d)


def axial_mean(az: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float]:
    """Mean axis (0-180) and resultant length R of doubled angles."""
    t = np.radians(2 * np.asarray(az))
    w = np.ones_like(t) if w is None else np.asarray(w)
    c, s = np.sum(w * np.cos(t)) / w.sum(), np.sum(w * np.sin(t)) / w.sum()
    return float(np.degrees(np.arctan2(s, c)) / 2 % 180), float(np.hypot(c, s))


def angle_test(d: np.ndarray) -> dict:
    d = d[np.isfinite(d)]
    if len(d) < 5:
        return {"n": len(d), "median_deg": np.nan, "share_lt_30": np.nan, "p_wilcoxon": np.nan}
    return {"n": len(d), "median_deg": round(float(np.median(d)), 1),
            "share_lt_30": round(float(np.mean(d < 30)), 2),
            "p_wilcoxon": float(stats.wilcoxon(d - 45).pvalue)}  # fmt: skip


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pg = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    pg = pg[(pg.epoch == EPOCH) & (pg.sub_pit != "yes")].reset_index(drop=True)
    pg["id"] = pg.id.astype(int)
    fp = gpd.read_file(PROCESSED / "uav_footprints.gpkg", layer="footprints").to_crs(CRS)
    domain = fp[fp.flight.str.startswith("Aug 2025")].geometry.iloc[0]
    units = gpd.read_file(PROCESSED / "geology" / "dgk25_vector.gpkg", layer="units").to_crs(CRS)
    wk = units[units.unit.str.contains("Wettersteinkalk")].geometry.union_all()
    bedrock_domain = domain.intersection(wk)

    z1, tf1 = load_dgm_1m()
    z1 = remove_dolines(z1, tf1, pg.geometry)
    f = int(RES)
    z, tf = coarsen(z1, tf1, f)
    del z1
    px_area = RES * RES

    cen = np.c_[pg.geometry.centroid.x, pg.geometry.centroid.y]
    pg["bedrock"] = gpd.GeoSeries(gpd.points_from_xy(*cen.T), crs=CRS).within(wk).to_numpy()
    rnd_all = random_points(domain, 20000)
    rnd_bed = random_points(bedrock_domain, 20000)

    layers, rows, depth_by_sigma = {}, [], {}
    for sigma in SIGMAS:
        depth = sink_depth(smooth(z, sigma / RES))
        depth_by_sigma[sigma] = depth
        for dmin, min_diam in VARIANTS:
            lab, area = hollows(depth, dmin, px_area, min_diam)
            inside = sample(lab, tf, cen) > 0
            host_area = area[np.nan_to_num(sample(lab, tf, cen)).astype(int)]
            tag = f"s{int(sigma)}_d{dmin}_D{int(min_diam)}"
            pg[f"in_{tag}"] = inside
            pg[f"host_diam_{tag}"] = np.where(inside, 2 * np.sqrt(host_area / np.pi), np.nan).round(
                1
            )
            for name, ref, sel in (("all", rnd_all, np.ones(len(pg), bool)),
                                   ("bedrock", rnd_bed, pg.bedrock.to_numpy())):  # fmt: skip
                ref_in = sample(lab, tf, ref) > 0
                obs = float(inside[sel].mean())
                n = int(sel.sum())
                sims = np.array([RNG.choice(ref_in, n, replace=False).mean() for _ in range(N_SIM)])
                dom = domain if name == "all" else bedrock_domain
                dom_mask = rasterize([dom], lab.shape, transform=tf).astype(bool)
                rows.append({
                    "sigma_m": sigma, "depth_min_m": dmin, "min_diam_m": min_diam,
                    "domain": name, "n_dolines": n,
                    "share_dolines_inside": round(obs, 3),
                    "share_random_inside": round(float(ref_in.mean()), 3),
                    "sim_q05": round(float(np.quantile(sims, 0.05)), 3),
                    "sim_q95": round(float(np.quantile(sims, 0.95)), 3),
                    "p_greater": (np.sum(sims >= obs) + 1) / (N_SIM + 1),
                    "ratio": round(obs / max(float(ref_in.mean()), 1e-9), 2),
                    "n_hollows_in_domain": int(len(np.unique(lab[dom_mask & (lab > 0)]))),
                    "median_host_diam_m": round(float(np.nanmedian(
                        pg.loc[sel, f"host_diam_{tag}"])), 1) if inside[sel].any() else np.nan,
                })  # fmt: skip
            if (dmin, min_diam) == VARIANTS[0]:
                lab32 = lab.astype("int32")
                geoms = [(shape(g), int(v)) for g, v in shapes(lab32, mask=lab32 > 0, transform=tf)]
                gdf = gpd.GeoDataFrame({"label": [v for _, v in geoms]},
                                       geometry=[g for g, _ in geoms], crs=CRS)  # fmt: skip
                gdf = gdf.dissolve("label").reset_index()
                gdf["area_m2"] = gdf.area.round(0)
                gdf["eq_diam_m"] = (2 * np.sqrt(gdf.area / np.pi)).round(1)
                gdf["max_depth_m"] = ndimage.maximum(
                    np.nan_to_num(depth), lab32, gdf.label.to_numpy()
                )
                el = np.array([axis(g) for g in gdf.geometry])
                gdf["elongation"], gdf["axis_deg"] = el[:, 0].round(2), el[:, 1].round(1)
                gdf["n_dolines"] = [int(np.sum(pg[f"in_{tag}"] & (sample(lab32, tf, cen) == v)))
                                    for v in gdf.label]  # fmt: skip
                layers[f"sigma_{int(sigma)}m"] = gdf
    nest = pd.DataFrame(rows)
    for name, gdf in layers.items():
        gdf.to_file(OUT / "multiscale_depressions.gpkg", layer=name, driver="GPKG")

    # Part 2: orientation
    el = np.array([axis(g) for g in pg.geometry])
    pg["elongation"], pg["axis_deg"] = el[:, 0].round(2), el[:, 1].round(1)
    contour = (downslope_azimuth(z, RES, CONTOUR_SIGMA) + 90) % 180
    pg["contour_deg"] = sample(contour, tf, cen).round(1)
    for s in FLOW_SIGMAS:
        pg[f"flow{int(s)}_deg"] = sample(downslope_azimuth(z, RES, s), tf, cen).round(1)
    big = layers["sigma_10m"]
    big = big[(big.elongation >= ELONG_MIN) & (big.eq_diam_m >= 30)]
    big_axis, big_r = axial_mean(big.axis_deg.to_numpy(), big.area.to_numpy())
    el_ok = (pg.elongation >= ELONG_MIN).to_numpy()
    ax = pg.loc[el_ok].copy()
    ax["vs_contour"] = axial_diff(ax.axis_deg, ax.contour_deg)
    arows = [{"reference": "local contour (sigma 25 m)", **angle_test(ax.vs_contour.to_numpy())}]
    for s in FLOW_SIGMAS:
        ax[f"vs_flow{int(s)}"] = axial_diff(ax.axis_deg, ax[f"flow{int(s)}_deg"])
        arows.append({"reference": f"ice-flow proxy (sigma {int(s)} m)",
                      **angle_test(ax[f"vs_flow{int(s)}"].to_numpy())})  # fmt: skip
    ax["vs_big_hollows"] = axial_diff(ax.axis_deg, big_axis)
    arows.append({"reference": f"mean axis of elongated hollows (sigma 10 m, {big_axis:.0f} deg)",
                  **angle_test(ax.vs_big_hollows.to_numpy())})  # fmt: skip
    # where regional flow and local slope direction differ, the two predictions separate
    sep = axial_diff(ax.flow250_deg, (ax.contour_deg + 90) % 180) >= 30
    for col, lab_ in (("vs_contour", "local contour"), ("vs_flow250", "ice-flow proxy 250 m")):
        arows.append({"reference": f"{lab_} | flow vs slope differ >= 30 deg",
                      **angle_test(ax.loc[sep, col].to_numpy())})  # fmt: skip
    mean_axis, r_axis = axial_mean(ax.axis_deg.to_numpy())
    axes = pd.DataFrame(arows)
    axes["doline_mean_axis_deg"], axes["doline_axis_R"] = round(mean_axis, 1), round(r_axis, 2)
    axes["flow250_mean_deg"] = round(float(np.degrees(np.angle(np.mean(np.exp(
        1j * np.radians(ax.flow250_deg))))) % 360), 1)  # fmt: skip
    axes["big_hollow_axis_R"] = round(big_r, 2)
    axes["n_big_hollows"] = len(big)

    keep = ["id", "bedrock"] + [c for c in pg.columns if c.startswith(("in_", "host_diam_"))]
    pg[keep].to_csv(OUT / "nesting_per_doline.csv", index=False)
    nest.to_csv(OUT / "nesting_summary.csv", index=False)
    ax_cols = ["id", "elongation", "axis_deg", "contour_deg", "flow250_deg", "flow500_deg",
               "vs_contour", "vs_flow250", "vs_flow500", "vs_big_hollows"]  # fmt: skip
    ax[ax_cols].to_csv(OUT / "axes_per_doline.csv", index=False)
    axes.to_csv(OUT / "axes_summary.csv", index=False)

    # figure
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2))
    x0, y0, x1, y1 = domain.buffer(150).bounds
    win = rasterio.windows.from_bounds(x0, y0, x1, y1, tf).round_offsets().round_lengths()
    sl = np.s_[win.row_off : win.row_off + win.height, win.col_off : win.col_off + win.width]
    ext = (x0, x0 + win.width * RES, y1 - win.height * RES, y1)
    for a, sigma in zip(axs[:2], (5.0, 25.0), strict=True):
        d = depth_by_sigma[sigma][sl]
        a.imshow(np.where(d >= DEPTH_MIN, d, np.nan), extent=ext, cmap="Blues", vmin=0, vmax=5)
        gpd.GeoSeries([domain]).boundary.plot(ax=a, color="k", lw=0.6)
        a.scatter(*cen.T, s=4, c="r")
        a.set_title(f"closed hollows, sigma {int(sigma)} m (depth >= {DEPTH_MIN} m), dolines red")
        a.set_xlim(x0, x1), a.set_ylim(y0, y1)
        a.set_xticks([]), a.set_yticks([])
    b = nest[(nest.depth_min_m == DEPTH_MIN) & (nest.domain == "bedrock")]
    for dmn, mk in ((10.0, "o"), (30.0, "s"), (100.0, "^")):
        s_ = b[b.min_diam_m == dmn]
        axs[2].plot(
            s_.sigma_m, s_.share_dolines_inside, mk + "-", label=f"dolines, hollows >= {int(dmn)} m"
        )
        axs[2].fill_between(s_.sigma_m, s_.sim_q05, s_.sim_q95, alpha=0.15,
                            label=f"random 5-95 %, >= {int(dmn)} m")  # fmt: skip
    axs[2].set_title("Wettersteinkalk only")
    axs[2].set_xscale("log"), axs[2].set_xlabel("smoothing sigma (m)")
    axs[2].set_ylabel("share inside a closed hollow"), axs[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "nested_depressions.png", dpi=150)

    pd.set_option("display.width", 200)
    print(nest.to_string(index=False))
    print(axes.to_string(index=False))
    print("elongated dolines:", int(el_ok.sum()), "| big hollows used:", len(big))
    print("hollows per scale:", {k: len(v) for k, v in layers.items()})


if __name__ == "__main__":
    main()
