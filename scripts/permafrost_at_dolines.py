"""Alpine Permafrost Index Map (APIM) at the mapped dolines, against the background.

Data:
- APIM, Boeckli et al. (2012, The Cryosphere 6, 807-820; data: PANGAEA,
  doi:10.1594/PANGAEA.784450, CC BY 3.0). The PANGAEA files are coloured PNGs,
  so the index values come from the same raster served by the UZH WCS
  (geoserver.geo.uzh.ch/cryogis, coverage Permafrost-Alps-APIM), clipped to
  10.90-11.10 E / 47.36-47.46 N: data/raw/permafrost/apim_wcs/. Grid: 1 arc
  second (ASTER GDEM), EPSG:4326, ~31 m N-S x ~21 m E-W here. Values: 0.1-1 =
  index, 2 = glacier, nodata = no signature (index < 0.1, set to 0 here).
  Same grid, same mask and colours as the PANGAEA tile (checked once by hand).
- APIM surface types (same source): 0 = debris (slope <= 35 deg), 1 = steep
  bedrock (>= 55 deg), in between fuzzy, 2 = vegetation.
- dolines: final Aug 2025 rims (data/manual/sinkhole_polygons.gpkg, epoch
  2025-08-20, no sub-pits, n = 188), EPSG:32632; type from sinkhole_points.gpkg,
  morphometric group from doline_groups.py
- setting: Bavarian DGM1 tiles (EPSG:25832, merged at 2 m) for elevation and
  aspect (25 m Gaussian, as morphometry.py), local dGK25 units
  (vectorise_dgk25.py), LIA outline (Reinthaler & Paul 2025, make_glacier_outlines.py)
- background domain: the Aug 2025 UAV footprint

Per doline: index at the rim centroid, max over all touched pixels, and the
area-weighted mean (pixel coverage from a 10x finer rasterisation). Most rims
are far smaller than one APIM pixel, so max/mean mostly repeat the centroid.

Background: 5000 random points in the domain. Tests: Mann-Whitney (doline
centroids vs random points), Monte Carlo median (999 draws of n random points),
an elevation-matched percentile per doline (rank among random points within
+-25 m elevation), and rigidly shifted rims for the polygon max (199 sims).
APIM is smooth over hundreds of metres and the dolines are clustered, so the
samples are not independent; p-values are optimistic, effect sizes matter more.

Outputs: data/processed/permafrost/ permafrost_at_dolines.csv (per doline),
permafrost_summary.csv (tests, plausibility), permafrost_breakdown.csv,
permafrost_at_dolines.png
"""

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, rasterize
from rasterio.merge import merge
from rasterio.warp import reproject
from rasterio.windows import Window
from scipy import ndimage, stats
from shapely.affinity import translate

from master_thesis.paths import FIGURES, MANUAL, PROCESSED, RAW

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CRS = "EPSG:32632"
EPOCH = "2025-08-20"
APIM_DIR = RAW / "permafrost" / "apim_wcs"
APIM = APIM_DIR / "apim_index_zugspitze_wgs84.tif"
SURF = APIM_DIR / "apim_surface_types_zugspitze_wgs84.tif"
OUT = PROCESSED / "permafrost"
N_RANDOM, N_SIM, N_SHIFT = 5000, 999, 199
DGM_RES = 2.0
SMOOTH_M = 25.0
SUPER = 10  # subdivisions per APIM pixel for coverage fractions
RNG = np.random.default_rng(42)


def read_apim() -> tuple[np.ndarray, np.ndarray, rasterio.Affine]:
    """Index (0 where no signature, NaN on glacier), glacier mask, transform."""
    with rasterio.open(APIM) as src:
        a, tf = src.read(1), src.transform
    glacier = a == 2
    idx = np.where(a < 0, 0.0, a).astype("f8")  # nodata = index < 0.1
    idx[glacier] = np.nan
    return idx, glacier, tf


def sample(arr: np.ndarray, tf, xy: np.ndarray) -> np.ndarray:
    rows, cols = rasterio.transform.rowcol(tf, xy[:, 0], xy[:, 1])
    rows, cols = np.asarray(rows), np.asarray(cols)
    ok = (rows >= 0) & (rows < arr.shape[0]) & (cols >= 0) & (cols < arr.shape[1])
    out = np.full(len(xy), np.nan)
    out[ok] = arr[rows[ok], cols[ok]]
    return out


def polygon_stats(geom, idx: np.ndarray, tf) -> tuple[float, float, int, float]:
    """Max over touched pixels, area-weighted mean, n touched, max coverage fraction."""
    x0, y0, x1, y1 = geom.bounds
    (ra, rb), (ca, cb) = rasterio.transform.rowcol(tf, [x0, x1], [y1, y0])
    r0, c0 = ra - 1, ca - 1
    h, w = rb - ra + 3, cb - ca + 3
    win = Window(c0, r0, w, h)
    v = idx[r0 : r0 + h, c0 : c0 + w]
    wtf = rasterio.windows.transform(win, tf)
    touched = geometry_mask([geom], (h, w), wtf, all_touched=True, invert=True)
    fine = rasterize([geom], (h * SUPER, w * SUPER), transform=wtf * wtf.scale(1 / SUPER))
    frac = fine.reshape(h, SUPER, w, SUPER).mean(axis=(1, 3))
    vmax = float(np.nanmax(v[touched])) if np.isfinite(v[touched]).any() else np.nan
    ok = np.isfinite(v) & (frac > 0)
    vmean = float(np.sum(v[ok] * frac[ok]) / frac[ok].sum()) if ok.any() else np.nan
    return vmax, vmean, int(touched.sum()), float(frac.max())


def pixel_area_m2(tf, lon: float, lat: float) -> tuple[float, float]:
    """Width and height (m) of one APIM pixel near lon/lat, in EPSG:32632."""
    corners = gpd.GeoSeries(gpd.points_from_xy([lon, lon + tf.a, lon], [lat, lat, lat - tf.e]),
                            crs="EPSG:4326").to_crs(CRS)  # fmt: skip
    p = np.c_[corners.x, corners.y]
    return float(np.hypot(*(p[1] - p[0]))), float(np.hypot(*(p[2] - p[0])))


def load_dgm() -> tuple[np.ndarray, rasterio.Affine]:
    srcs = [rasterio.open(f) for f in sorted((RAW / "bavaria_dgm1").glob("*.tif"))]
    z, tf = merge(srcs, res=DGM_RES, resampling=Resampling.average)
    for s in srcs:
        s.close()
    z = z[0].astype("f8")
    z[z < -1000] = np.nan
    return z, tf


def slope_aspect(z: np.ndarray, res: float, sigma_m: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Slope and aspect (azimuth of steepest descent) on a north-up grid."""
    if sigma_m:
        valid = np.isfinite(z)
        wsum = ndimage.gaussian_filter(valid.astype(float), sigma_m / res)
        z = ndimage.gaussian_filter(np.where(valid, z, 0), sigma_m / res)
        z = z / np.where(wsum > 0.2, wsum, np.nan)
    dzdy, dzdx = np.gradient(z, -res, res)
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy))), np.degrees(np.arctan2(-dzdx, -dzdy)) % 360


def random_points(domain, n: int) -> np.ndarray:
    x0, y0, x1, y1 = domain.bounds
    out = []
    while len(out) < n:
        xy = RNG.uniform([x0, y0], [x1, y1], size=(n * 3, 2))
        out.extend(xy[gpd.GeoSeries(gpd.points_from_xy(*xy.T)).within(domain).to_numpy()])
    return np.asarray(out[:n])


def to_wgs(xy: np.ndarray) -> np.ndarray:
    g = gpd.GeoSeries(gpd.points_from_xy(*xy.T), crs=CRS).to_crs("EPSG:4326")
    return np.c_[g.x, g.y]


def setting(xy: np.ndarray, ctx: dict) -> pd.DataFrame:
    """Elevation, aspect, unit, LIA for points in EPSG:32632."""
    g25 = gpd.GeoSeries(gpd.points_from_xy(*xy.T), crs=CRS).to_crs("EPSG:25832")
    p25 = np.c_[g25.x, g25.y]
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(*xy.T), crs=CRS)
    unit = gpd.sjoin(pts, ctx["units"][["unit", "geometry"]], how="left", predicate="within")
    unit = unit[~unit.index.duplicated()].unit
    asp = sample(ctx["aspect"], ctx["dgm_tf"], p25)
    return pd.DataFrame({
        "elev_m": sample(ctx["dgm"], ctx["dgm_tf"], p25).round(1),
        "reg_slope_deg": sample(ctx["slope"], ctx["dgm_tf"], p25).round(1),
        "aspect_deg": asp.round(1),
        "aspect_sector": pd.cut((asp + 45) % 360, [0, 90, 180, 270, 360], right=False,
                                labels=["N", "E", "S", "W"]).astype(str),
        "unit": unit.fillna("(none)").to_numpy(),
        "inside_lia": pts.within(ctx["lia"]).to_numpy(),
    })  # fmt: skip


def apim_class(v: pd.Series) -> pd.Series:
    return pd.cut(v, [-0.01, 0.0999, 0.4999, 0.8999, 1.0],
                  labels=["<0.1", "0.1-0.5", "0.5-0.9", ">=0.9"]).astype(str)  # fmt: skip


def describe(v: pd.Series) -> dict:
    v = v.dropna()
    return {"n": len(v), "median": v.median(), "q25": v.quantile(0.25),
            "q75": v.quantile(0.75), "mean": v.mean(), "share_ge_0.5": (v >= 0.5).mean(),
            "share_lt_0.1": (v < 0.1).mean()}  # fmt: skip


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    idx, glacier, tf = read_apim()
    with rasterio.open(SURF) as src:
        surf, stf = src.read(1).astype("f8"), src.transform
    surf[surf < 0] = np.nan

    pg = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    pg = pg[(pg.epoch == EPOCH) & (pg.sub_pit != "yes")].copy()
    pg["id"] = pg.id.astype(int)
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg")
    pg = pg.merge(pts[["id", "type"]], on="id", how="left").reset_index(drop=True)
    groups = pd.read_csv(FIGURES / "doline_groups_20250820.csv")
    pg = pg.merge(groups[["id", "group"]], on="id", how="left")
    fp = gpd.read_file(PROCESSED / "uav_footprints.gpkg", layer="footprints")
    domain = fp[fp.flight.str.startswith("Aug 2025")].geometry.iloc[0]
    gl = gpd.read_file(PROCESSED / "glacial" / "glacier_outlines.gpkg").to_crs(CRS)
    lia = gl[gl.glacier.str.contains("LIA")].geometry.union_all()

    dgm, dgm_tf = load_dgm()
    slope, aspect = slope_aspect(dgm, DGM_RES, SMOOTH_M)
    units = gpd.read_file(PROCESSED / "geology" / "dgk25_vector.gpkg", layer="units").to_crs(CRS)
    ctx = {"dgm": dgm, "dgm_tf": dgm_tf, "slope": slope, "aspect": aspect, "units": units,
           "lia": lia}  # fmt: skip

    # per doline
    cen = np.c_[pg.geometry.centroid.x, pg.geometry.centroid.y]
    cen_w = to_wgs(cen)
    pg_w = pg.to_crs("EPSG:4326")
    pw, ph = pixel_area_m2(tf, *cen_w.mean(axis=0))
    px_area = pw * ph
    pg["area_m2"] = pg.area
    pg["apim_centroid"] = sample(idx, tf, cen_w)
    pg["glacier_px"] = sample(glacier.astype(float), tf, cen_w) == 1
    ps = np.array([polygon_stats(g, idx, tf) for g in pg_w.geometry])
    pg["apim_max"], pg["apim_mean"] = ps[:, 0], ps[:, 1]
    pg["n_px_touched"], pg["max_px_cover"] = ps[:, 2].astype(int), ps[:, 3]
    pg["subpixel"] = pg.area_m2 < px_area
    pg["surface_type"] = sample(surf, stf, cen_w)
    pg = pd.concat([pg, setting(cen, ctx)], axis=1)
    pg["bedrock"] = pg.unit.str.contains("Wettersteinkalk")
    pg["apim_class"] = apim_class(pg.apim_centroid)
    pg["elev_band"] = (pg.elev_m // 50 * 50).astype("Int64").astype(str)

    # background
    rxy = random_points(domain, N_RANDOM)
    bg = setting(rxy, ctx)
    bg["apim"] = sample(idx, tf, to_wgs(rxy))
    bg["bedrock"] = bg.unit.str.contains("Wettersteinkalk")
    bg["elev_band"] = (bg.elev_m // 50 * 50).astype("Int64").astype(str)
    bg = bg[bg.apim.notna()].reset_index(drop=True)
    d = pg.apim_centroid.dropna()
    mw = stats.mannwhitneyu(d, bg.apim)
    auc = mw.statistic / (len(d) * len(bg))
    sims = np.array([np.median(RNG.choice(bg.apim, len(d), replace=False)) for _ in range(N_SIM)])
    p_hi = (np.sum(sims >= d.median()) + 1) / (N_SIM + 1)
    p_lo = (np.sum(sims <= d.median()) + 1) / (N_SIM + 1)

    # elevation-matched percentile
    pct = []
    for v, z in zip(pg.apim_centroid, pg.elev_m, strict=True):
        ref = bg.apim[(bg.elev_m - z).abs() <= 25]
        pct.append(stats.percentileofscore(ref, v, kind="mean") if len(ref) >= 30 else np.nan)
    pg["elev_matched_pct"] = np.round(pct, 1)
    pe = pg.elev_matched_pct.dropna()
    p_pct = stats.wilcoxon(pe - 50).pvalue

    # rigidly shifted rims for the polygon max
    pool = bg.index.to_numpy()
    shift_med = []
    for _ in range(N_SHIFT):
        tgt = rxy[RNG.choice(pool, len(pg))]
        moved = [translate(g, *(t - c)) for g, c, t in zip(pg.geometry, cen, tgt, strict=True)]
        mw_geoms = gpd.GeoSeries(moved, crs=CRS).to_crs("EPSG:4326")
        shift_med.append(np.nanmedian([polygon_stats(g, idx, tf)[0] for g in mw_geoms]))
    shift_med = np.asarray(shift_med)
    p_shift = (np.sum(shift_med >= pg.apim_max.median()) + 1) / (N_SHIFT + 1)

    # plausibility over the whole DGM1 coverage, on the APIM grid
    sl_m, as_m = slope_aspect(dgm, DGM_RES, 15.0)  # slope/aspect on the metric grid first

    def to_apim_grid(arr: np.ndarray) -> np.ndarray:
        out = np.full(idx.shape, np.nan)
        reproject(arr, out, src_transform=dgm_tf, src_crs="EPSG:25832", dst_transform=tf,
                  dst_crs="EPSG:4326", resampling=Resampling.average, src_nodata=np.nan,
                  dst_nodata=np.nan)  # fmt: skip
        return out

    zc, slc, cos_asp = to_apim_grid(dgm), to_apim_grid(sl_m), to_apim_grid(np.cos(np.radians(as_m)))
    ok = np.isfinite(zc) & np.isfinite(idx)
    rho = stats.spearmanr(zc[ok], idx[ok])
    steep = ok & (slc >= 35)
    north, south = steep & (cos_asp > 0.7), steep & (cos_asp < -0.7)
    bands = pd.Series(idx[ok]).groupby((zc[ok] // 100 * 100).astype(int)).agg(["count", "median"])

    rows = [
        ["dolines (rims, no sub-pits)", len(pg), ""],
        ["APIM pixel size here [m]", f"{pw:.1f} x {ph:.1f}", f"{px_area:.0f} m2"],
        ["dolines smaller than one pixel", int(pg.subpixel.sum()),
         f"{pg.subpixel.mean():.0%}; median rim area {pg.area_m2.median():.1f} m2"],
        ["dolines touching 1 / 2 / >=3 pixels",
         " / ".join(str(int(n)) for n in [(pg.n_px_touched == 1).sum(),
                                          (pg.n_px_touched == 2).sum(),
                                          (pg.n_px_touched >= 3).sum()]), ""],
        ["max differs from centroid by > 0.05",
         int((pg.apim_max - pg.apim_centroid > 0.05).sum()), ""],
        ["dolines on an APIM glacier pixel", int(pg.glacier_px.sum()), ""],
        ["background points (domain, APIM valid)", len(bg),
         f"glacier pixels in domain: {int(bg.apim.isna().sum())}"],
        ["Mann-Whitney centroid vs random", f"U = {mw.statistic:.0f}",
         f"p = {mw.pvalue:.2g}, AUC = {auc:.2f} (0.5 = no difference)"],
        ["Monte Carlo median (n random points)", round(float(np.median(sims)), 3),
         f"5-95 %: {np.percentile(sims, 5):.3f}-{np.percentile(sims, 95):.3f}; "
         f"P(sim >= obs) = {p_hi:.3f}, P(sim <= obs) = {p_lo:.3f}"],
        ["elevation-matched percentile, median", round(float(pe.median()), 1),
         f"mean {pe.mean():.1f}, n = {len(pe)}, 50 = like random points at the same "
         f"elevation; Wilcoxon p = {p_pct:.2g}"],
        ["rim max: shifted-rim median", round(float(np.median(shift_med)), 3),
         f"observed {pg.apim_max.median():.3f}; 5-95 %: {np.percentile(shift_med, 5):.3f}-"
         f"{np.percentile(shift_med, 95):.3f}; P(sim >= obs) = {p_shift:.3f}"],
        ["plausibility: Spearman APIM vs elevation (DGM1 coverage)", round(float(rho.statistic), 2),
         f"n = {ok.sum()} pixels"],
        ["plausibility: slopes >= 35 deg, N-facing vs S-facing median",
         f"{np.median(idx[north]):.2f} vs {np.median(idx[south]):.2f}",
         f"n = {north.sum()} / {south.sum()} pixels"],
    ]  # fmt: skip
    for k, s in [("dolines, centroid", pg.apim_centroid), ("dolines, rim max", pg.apim_max),
                 ("dolines, rim mean", pg.apim_mean), ("random points", bg.apim)]:  # fmt: skip
        dsc = describe(s)
        rows.append([f"{k}: median (IQR)", round(dsc["median"], 3),
                     f"IQR {dsc['q25']:.3f}-{dsc['q75']:.3f}, mean {dsc['mean']:.3f}, "
                     f">= 0.5: {dsc['share_ge_0.5']:.0%}, "
                     f"< 0.1: {dsc['share_lt_0.1']:.0%}"])  # fmt: skip
    for b, r in bands.iterrows():
        rows.append([f"plausibility: APIM median at {b}-{b + 100} m", round(float(r["median"]), 2),
                     f"n = {int(r['count'])} pixels"])  # fmt: skip
    summary = pd.DataFrame(rows, columns=["item", "value", "detail"])

    # breakdowns, dolines next to the background where the attribute exists there too
    pg["type"] = pg["type"].fillna("(none)")
    pg["group"] = pg["group"].astype("Int64").astype(str)
    brk = []
    by = ["bedrock", "inside_lia", "elev_band", "aspect_sector", "type", "group", "apim_class"]
    for var in by:
        for val, g in pg.groupby(var):
            r = {"variable": var, "value": val,
                 **{f"dol_{k}": v for k, v in describe(g.apim_centroid).items()},
                 "dol_max_median": g.apim_max.median()}  # fmt: skip
            if var in bg:
                r.update({f"bg_{k}": v for k, v in describe(bg.apim[bg[var] == val]).items()})
            brk.append(r)
    brk = pd.DataFrame(brk).round(3)

    cols = ["id", "type", "group", "area_m2", "subpixel", "n_px_touched", "max_px_cover",
            "apim_centroid", "apim_max", "apim_mean", "apim_class", "elev_matched_pct",
            "glacier_px", "surface_type", "elev_m", "reg_slope_deg", "aspect_deg",
            "aspect_sector", "unit", "bedrock", "inside_lia"]  # fmt: skip
    pg[cols].round(3).to_csv(OUT / "permafrost_at_dolines.csv", index=False)
    summary.to_csv(OUT / "permafrost_summary.csv", index=False)
    brk.to_csv(OUT / "permafrost_breakdown.csv", index=False)
    print(summary.to_string(index=False))
    show = ["variable", "value", "dol_n", "dol_median", "dol_share_ge_0.5", "bg_n", "bg_median",
            "bg_share_ge_0.5"]  # fmt: skip
    print(brk[show].to_string(index=False))

    # figure
    fig, axs = plt.subplots(2, 2, figsize=(13, 10))
    ax = axs[0, 0]
    x0, y0, x1, y1 = gpd.GeoSeries([domain.buffer(600)], crs=CRS).to_crs("EPSG:4326").total_bounds
    ext = (tf.c, tf.c + tf.a * idx.shape[1], tf.f + tf.e * idx.shape[0], tf.f)
    ax.imshow(np.ma.masked_where(idx < 0.1, idx), cmap="Purples", vmin=0, vmax=1, extent=ext,
              interpolation="nearest")  # fmt: skip
    ax.imshow(np.ma.masked_equal(glacier, 0), cmap="Blues", vmin=0, vmax=3, extent=ext,
              interpolation="nearest")  # fmt: skip
    gpd.GeoSeries([domain], crs=CRS).to_crs("EPSG:4326").boundary.plot(ax=ax, color="0.3", lw=0.8)
    ax.scatter(*cen_w.T, s=6, color="#d95f02", label=f"dolines (n = {len(pg)})")
    ax.set_xlim(x0, x1), ax.set_ylim(y0, y1)
    ax.set_aspect(1 / np.cos(np.radians(cen_w[:, 1].mean())))
    ax.set_title("APIM index (white: < 0.1, light blue: glacier), Aug 2025 footprint", fontsize=9)
    ax.legend(fontsize=8, loc="lower left")
    ax.tick_params(labelsize=7)
    ax = axs[0, 1]
    ecdf = [
        (bg.apim, f"random points in footprint (n = {len(bg)})", "0.55"),
        (pg.apim_centroid, f"doline centroids (n = {len(d)})", "#d95f02"),
    ]
    for s, lab, c in ecdf:
        v = np.sort(s.dropna())
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", lw=2, color=c, label=lab)
    ax.set_xlabel("APIM index (0 = no signature, < 0.1)")
    ax.set_ylabel("cumulative share")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(f"AUC = {auc:.2f}, Mann-Whitney p = {mw.pvalue:.2g} (not independent samples)",
                 fontsize=9)  # fmt: skip
    ax = axs[1, 0]
    ax.scatter(bg.elev_m, bg.apim, s=3, color="0.7", label="random points")
    ax.scatter(pg.elev_m, pg.apim_centroid, s=10, color="#d95f02", label="doline centroids")
    ax.set_xlabel("elevation (DGM1) [m]")
    ax.set_ylabel("APIM index")
    ax.legend(fontsize=8)
    ax = axs[1, 1]
    ax.hist(pe, bins=np.arange(0, 101, 10), color="#d95f02", edgecolor="white")
    ax.axhline(len(pe) / 10, color="k", ls="--", lw=0.8)
    ax.set_xlabel("percentile among random points within +-25 m elevation")
    ax.set_ylabel("dolines")
    ax.set_title(f"elevation-matched: median {pe.median():.0f} (50 = no difference)", fontsize=9)
    fig.suptitle("Alpine Permafrost Index Map (Boeckli et al. 2012) at the Aug 2025 dolines")
    fig.tight_layout()
    fig.savefig(OUT / "permafrost_at_dolines.png", dpi=110)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
