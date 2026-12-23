"""Signature of every mapped doline from LiDAR and RGB (Aug 2025): what they look like.

Description only (results); no genesis. Units: final Aug 2025 rims (sub-pits
left out, multi rims kept and flagged), Aug 2025 LiDAR DSM and RGB ortho on the
20 cm common grid (EPSG:32632).

1. Feature groups of the detection model computed on the mapped rims instead of
   candidates (detection_model.py, detection_model_v2.py): LiDAR and RGB-SfM
   terrain (relief inside vs a 2 m ring, slope), ortho (brightness, dark share,
   ExG), form (cone fit, edge convexity, slope jump, openness, roughness),
   centre (core / wall darkness, colour distance, texture, wall shading),
   glacio (thin-ridge share, long axis vs fall line), context.
2. Radial profiles (LiDAR DSM): a lid plane is fitted through the rim heights
   (as morphometry.py; on sloping ground a tilted lid). From the deepest point
   below the lid, N_RAYS rays run out to PROFILE_OUT x the distance to the rim
   on that ray; depth below the lid at normalised radius s (0 = deepest point,
   1 = rim), as a share q of the maximum depth.
   - profile exponent p of 1 - q = s**p: ~1 cone, ~2 bowl (paraboloid),
     >> 2 steep walls and a flat floor (shaft, pan), < 1 a narrow pit in a
     shallow surround
   - edge sharpness: mean radial slope on s 0.8-1.0 minus on s 1.0-1.2 (deg)
   - maximum radial slope (deg); flat-floor share (inside pixels deeper than
     90 % of the maximum)
   - closure on the real heights: depth of the deepest point below the lowest
     rim point (spill) and its share of the depth below the median rim height
     (1 = closed all round, 0 = open side as low as the floor); azimuth of the
     spill point relative to the regional downslope direction (0 = downhill)
   - offset of the deepest point from the centroid (share of the equivalent
     radius) and its direction relative to downslope; tilt of the lid
   - sub-pits: minima inside at least SUBPIT_H deep (h-minima)
3. RGB radial profile: median brightness and ExG on s bins (core 0-0.33, wall
   0.33-1, ring 1-1.5), shadow share (inside pixels darker than the ring's 10th
   percentile).
4. Visibility per sensor: LiDAR = depth below the lid / roughness of the
   ring (std of the detrended relief); RGB = |core - ring brightness| / ring
   brightness std, and the chromaticity distance core-ring / ring spread.
   Continuous; shares above 2 and 3 are reported as description only.

Outputs: Master_Thesis/data/processed/doline_signatures_20250820.gpkg (rims +
all columns), outputs/figures/doline_signatures_20250820.csv
"""

import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from scipy import ndimage
from shapely.geometry import LineString
from skimage.morphology import h_minima

from master_thesis.paths import FIGURES, MANUAL, PROCESSED

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import detection_model as dm  # noqa: E402
import detection_model_v2 as v2  # noqa: E402

CRS = dm.CRS
EPOCH = dm.EPOCH
RES = dm.RES
LIDAR = dm.SOURCES["uav"]["dems"]["lidar"]
RGBDSM = dm.SOURCES["uav"]["dems"]["rgbdsm"]
N_RAYS = 36
PROFILE_OUT = 1.5
S = np.linspace(0, PROFILE_OUT, 31)
SUBPIT_H = 0.1  # m
REGIONAL_SIGMA_M = 25.0 / 4  # m, as the fall line of the glacio features
OUT = PROCESSED / "doline_signatures_20250820.gpkg"
CSV = FIGURES / "doline_signatures_20250820.csv"


def rims() -> gpd.GeoDataFrame:
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(CRS)
    r = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    r = r[(r.epoch == EPOCH) & (r.sub_pit != "yes") & r.id.isin(pts.id)].copy()
    r["id"] = r.id.astype(int)
    return r[["id", "multi", "confidence", "geometry"]].sort_values("id").reset_index(drop=True)


def ray_rim_distance(g, x0, y0, ang) -> float:
    """Distance from (x0, y0) to the outline along direction ang (last crossing)."""
    far = 4 * np.sqrt(g.area) + 5
    hit = LineString([(x0, y0), (x0 + far * np.cos(ang), y0 + far * np.sin(ang))]).intersection(
        g.exterior
    )
    if hit.is_empty:
        return np.nan
    pts = [hit] if hit.geom_type == "Point" else list(getattr(hit, "geoms", [hit]))
    return max(np.hypot(p.x - x0, p.y - y0) for p in pts if p.geom_type == "Point")


def profile_features(c: gpd.GeoDataFrame) -> pd.DataFrame:
    z, tf = dm.read_band(LIDAR)
    zf = ndimage.gaussian_filter(
        np.nan_to_num(z, nan=float(np.nanmedian(z))), REGIONAL_SIGMA_M / RES
    )
    fy, fx = np.gradient(zf, RES)  # regional fall line (as the glacio features)
    del zf
    rows = []
    for g in c.geometry:
        out = {}
        win = from_bounds(*g.buffer(PROFILE_OUT * np.sqrt(g.area) + 3).bounds, tf)
        win = win.round_offsets().round_lengths()
        r0, c0 = max(int(win.row_off), 0), max(int(win.col_off), 0)
        r1 = min(int(win.row_off + win.height), z.shape[0])
        c1 = min(int(win.col_off + win.width), z.shape[1])
        zw = z[r0:r1, c0:c1].astype("float64")
        wtf = tf * rasterio.Affine.translation(c0, r0)
        ins = ~geometry_mask([g], zw.shape, wtf, all_touched=True) & np.isfinite(zw)
        # rim heights along the outline, lid plane through them (morphometry.py)
        ring = g.exterior
        p = np.array([ring.interpolate(t).coords[0] for t in np.arange(0, ring.length, RES)])
        pr, pc = rasterio.transform.rowcol(wtf, p[:, 0], p[:, 1])
        pr, pc = np.clip(pr, 0, zw.shape[0] - 1), np.clip(pc, 0, zw.shape[1] - 1)
        zrim = zw[pr, pc]
        okr = np.isfinite(zrim)
        if ins.sum() < 4 or okr.sum() < 6:
            rows.append(out)
            continue
        med = np.median(zrim[okr])
        keep = okr & (
            np.abs(zrim - med) <= 3 * (1.4826 * np.median(np.abs(zrim[okr] - med)) or 0.01)
        )
        coef, *_ = np.linalg.lstsq(np.c_[np.ones(keep.sum()), p[keep]], zrim[keep], rcond=None)
        yy, xx = np.mgrid[0 : zw.shape[0], 0 : zw.shape[1]]
        gx_, gy_ = rasterio.transform.xy(wtf, yy.ravel(), xx.ravel())
        lid = (coef[0] + coef[1] * np.asarray(gx_) + coef[2] * np.asarray(gy_)).reshape(zw.shape)
        rel = zw - lid  # < 0 below the lid
        dep = np.where(ins, -rel, -np.inf)
        lr, lc = np.unravel_index(np.argmax(dep), dep.shape)
        dmax = float(dep[lr, lc])
        x0, y0 = wtf * (lc + 0.5, lr + 0.5)
        # closure on the real heights: water spills at the lowest rim point
        zdeep = zw[lr, lc]
        k = int(np.nanargmin(np.where(okr, zrim, np.inf)))
        rc, cc = rasterio.transform.rowcol(tf, g.centroid.x, g.centroid.y)
        down = np.degrees(np.arctan2(fy[rc, cc], -fx[rc, cc]))  # rows run south: y = -row

        def rel_az(dx, dy, down=down):
            a = np.degrees(np.arctan2(dy, dx))
            return float(abs((a - down + 180) % 360 - 180))

        full = float(np.median(zrim[okr]) - zdeep)
        out.update({
            "prof_depth_m": dmax,
            "prof_closure_m": float(zrim[k] - zdeep),
            "prof_closure_share": float(zrim[k] - zdeep) / full if full > 0.02 else np.nan,
            "prof_spill_vs_downslope_deg": rel_az(p[k, 0] - x0, p[k, 1] - y0),
            "prof_rim_tilt_deg": float(np.degrees(np.arctan(np.hypot(coef[1], coef[2])))),
        })  # fmt: skip
        cx, cy = g.centroid.x, g.centroid.y
        req = np.sqrt(g.area / np.pi)
        out["prof_offset_share"] = np.hypot(x0 - cx, y0 - cy) / req
        out["prof_offset_vs_downslope_deg"] = (
            rel_az(x0 - cx, y0 - cy) if out["prof_offset_share"] > 0.1 else np.nan
        )
        # rays in normalised radius, depth below the lid
        prof, slope_in, slope_out, smax = [], [], [], []
        for ang in np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False):
            d = ray_rim_distance(g, x0, y0, ang)
            if not np.isfinite(d) or d < 2 * RES:
                continue
            xs, ys = x0 + S * d * np.cos(ang), y0 + S * d * np.sin(ang)
            cols, rws = ~wtf * (xs, ys)
            v = ndimage.map_coordinates(rel, [rws - 0.5, cols - 0.5], order=1, cval=np.nan)
            prof.append(-v)
            sl = np.degrees(np.arctan(np.gradient(v, (S[1] - S[0]) * d)))
            slope_in.append(np.nanmean(sl[(S >= 0.8) & (S <= 1.0)]))
            slope_out.append(np.nanmean(sl[(S > 1.0) & (S <= 1.2)]))
            smax.append(np.nanmax(sl[S <= 1.0]))
        if len(prof) >= 6 and dmax > 0.02:
            q = np.nanmedian(np.array(prof), axis=0) / dmax  # 1 at the bottom, 0 at the lid
            m = (S > 0.05) & (S < 0.95)
            y = np.clip(1 - q[m], 1e-3, 1)
            out["prof_exponent"] = float(
                np.sum(np.log(y) * np.log(S[m])) / np.sum(np.log(S[m]) ** 2)
            )
            out["prof_edge_sharpness_deg"] = float(np.nanmedian(slope_in) - np.nanmedian(slope_out))
            out["prof_max_slope_deg"] = float(np.nanmedian(smax))
            for i in range(0, len(S), 2):  # s = 0, 0.1, ... 1.5
                out[f"prof_s{S[i]:.1f}"] = float(q[i])
        dd = -rel[ins]
        out["prof_flat_floor_share"] = float(np.mean(dd >= 0.9 * dmax)) if dmax > 0.02 else np.nan
        f = np.where(ins, zw, np.nanmax(zw) + 1)
        out["prof_n_subpits"] = int(ndimage.label(h_minima(f, SUBPIT_H).astype(bool) & ins)[1])
        # LiDAR visibility: depth below the lid vs roughness of the 2 m ring (detrended)
        rg = ~geometry_mask([g.buffer(2.0)], zw.shape, wtf) & ~ins & np.isfinite(zw)
        hp = zw - ndimage.uniform_filter(np.nan_to_num(zw, nan=float(np.nanmedian(zw))), 11)
        out["vis_lidar"] = dmax / max(float(np.std(hp[rg])), 0.01) if rg.sum() > 4 else np.nan
        rows.append(out)
    return pd.DataFrame(rows, index=c.index)


def rgb_profile_features(c: gpd.GeoDataFrame) -> pd.DataFrame:
    with rasterio.open(dm.ORTHO) as src:
        rgb = src.read([1, 2, 3]).astype("float32")
        alpha = src.read(4) if src.count >= 4 else np.full(rgb.shape[1:], 255)
        tf = src.transform
    rgb[:, alpha == 0] = np.nan
    s = np.maximum(rgb.sum(axis=0), 1.0)
    cr, cg = rgb[0] / s, rgb[1] / s
    gray = rgb.mean(axis=0)
    exg = 2 * cg - cr - rgb[2] / s
    del rgb, alpha, s
    rows = []
    for g in c.geometry:
        out = {}
        req = np.sqrt(g.area / np.pi)
        win = from_bounds(*g.buffer(req + 1).bounds, tf).round_offsets().round_lengths()
        r0, c0 = max(int(win.row_off), 0), max(int(win.col_off), 0)
        r1 = min(int(win.row_off + win.height), gray.shape[0])
        c1 = min(int(win.col_off + win.width), gray.shape[1])
        wtf = tf * rasterio.Affine.translation(c0, r0)
        G, E = gray[r0:r1, c0:c1], exg[r0:r1, c0:c1]
        R, Gc = cr[r0:r1, c0:c1], cg[r0:r1, c0:c1]
        ins = ~geometry_mask([g], G.shape, wtf, all_touched=True)
        if not np.isfinite(G[ins]).any():
            out["rgb_missing"] = 1
            rows.append(out)
            continue
        # normalised radius by distance to the outline: s = 1 - dist_inside / max (core = 0)
        din = ndimage.distance_transform_edt(ins) * RES
        dout = ndimage.distance_transform_edt(~ins) * RES
        sr = np.where(ins, 1 - din / max(din.max(), RES), 1 + dout / max(req, RES))
        zones = {
            "core": (sr <= 0.33) & ins,
            "wall": (sr > 0.33) & ins,
            "ring": (sr > 1) & (sr <= 1.5),
        }
        ok = np.isfinite(G)
        med = {
            k: float(np.median(G[m & ok])) if (m & ok).sum() > 2 else np.nan
            for k, m in zones.items()
        }
        ring = zones["ring"] & ok
        if ring.sum() < 5:
            rows.append(out)
            continue
        ref = max(med["ring"], 1.0)
        out.update({f"rgb_gray_{k}": v / ref for k, v in med.items() if k != "ring"})
        out.update({f"rgb_exg_{k}": float(np.median(E[m & ok])) - float(np.median(E[ring]))
                    for k, m in zones.items() if k != "ring" and (m & ok).sum() > 2})  # fmt: skip
        out["rgb_shadow_share"] = float(np.mean(G[ins & ok] < np.percentile(G[ring], 10)))
        out["rgb_missing"] = float(np.mean(~ok[ins]))
        core = zones["core"] & ok
        if core.sum() > 2:
            out["vis_rgb_brightness"] = abs(med["core"] - med["ring"]) / max(
                float(np.std(G[ring])), 1.0
            )
            dc_ = np.hypot(
                np.median(R[core]) - np.median(R[ring]), np.median(Gc[core]) - np.median(Gc[ring])
            )
            spread = np.hypot(np.std(R[ring]), np.std(Gc[ring]))
            out["vis_rgb_colour"] = float(dc_ / max(spread, 1e-4))
        rows.append(out)
    return pd.DataFrame(rows, index=c.index)


def main() -> None:
    c = rims()
    print(f"{len(c)} dolines (Aug 2025, sub-pits left out)", flush=True)
    c["elongation"] = [dm.elongation(g) for g in c.geometry]
    parts = [
        dm.terrain_features(c, LIDAR, "lidar"),
        dm.terrain_features(c, RGBDSM, "rgbdsm"),
        dm.image_features(c, dm.ORTHO, "ortho"),
        dm.context_features(c, LIDAR),
        v2.form_features(c, LIDAR, "form"),
        v2.centre_features(c, dm.ORTHO, "centre"),
        v2.glacio_features(c, LIDAR),
    ]
    print("detection feature groups done", flush=True)
    parts.append(profile_features(c))
    print("profiles done", flush=True)
    parts.append(rgb_profile_features(c))
    out = pd.concat([c] + parts, axis=1)
    morph = gpd.read_file(PROCESSED / "morphometry_20250820.gpkg").drop(columns="geometry")
    morph = morph[morph.sub_pit != "yes"].assign(id=lambda m: m.id.astype(int))
    keep = [k for k in ("type", "diam_m", "circularity", "axis_deg", "max_depth_m",
                        "mean_depth_m", "volume_m3", "d_over_D", "rim_relief_m", "rim_tilt_deg",
                        "slope_med_deg", "slope_p90_deg", "reg_slope_deg", "aspect_deg",
                        "axis_vs_contour_deg", "unit", "fault_dist_m") if k in morph]  # fmt: skip
    out = out.merge(morph[["id"] + keep], on="id", how="left")
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=CRS)
    out.to_file(OUT, layer="signatures", driver="GPKG")
    out.drop(columns="geometry").round(4).to_csv(CSV, index=False)
    print(f"{len(out)} dolines, {out.shape[1] - 1} columns -> {OUT.name}, {CSV.name}")
    for k in ("vis_lidar", "vis_rgb_brightness", "vis_rgb_colour"):
        v = out[k]
        print(f"{k}: median {v.median():.2f}, > 2: {(v > 2).mean():.2f}, "
              f"> 3: {(v > 3).mean():.2f}, "
              f"n = {v.notna().sum()}")  # fmt: skip


if __name__ == "__main__":
    main()
