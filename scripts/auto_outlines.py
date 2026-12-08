"""Point-seeded doline outlines from the Aug 2025 LiDAR DSM (prototype).

The mapped points say where a doline is; the outline comes from fixed rules on
the DSM, so it is reproducible (and can later run on other LiDAR epochs).
Two outlines per point:

- **Rim (break of slope)**: the DSM is lightly smoothed (SMOOTH_M) and the
  regional slope removed as a tilted plane (gradient of a strongly smoothed
  DSM, REGIONAL_M, at the seed), so a hollow on a slope looks like one on flat
  ground. A plane, not a low-pass: subtracting a low-pass (local relief model)
  puts an artificial raised halo around every hollow and pushes the rim out
  (first prototype run, rims ~6x the hand rims).
  From the lowest point within CENTRE_M of the seed, N_RAYS profiles run
  outward. Walking out along each, the wall is where the relief rises
  (slope >= MIN_WALL); the rim is the first point after it where the slope
  stays below DROP x the steepest wall slope so far for SUSTAIN_M: the wall
  flattens out = break of slope. Rays without a break are filled from their
  neighbours; the outline is clipped to the point's Voronoi cell (half-way to
  the next doline).
- **Closed outline (spill level)**: the largest closed depression of the
  sink-filled DSM (make_depressions.py depth raster, levels every LEVEL_STEP)
  around the seed that contains no other mapped point. Points split basins.
  None for open dolines.

Prototype: runs on PROTO_N dolines per case of compare_rims_lidar.py (plus a
cave and a multi) and compares with the hand rims. EPSG:32632, 20 cm grid.
Output: Master_Thesis/data/processed/review/outline_prototype_20250820.gpkg
(rim_auto, closed_auto, rays, hand).
"""

import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from rasterio.windows import Window
from rasterio.windows import transform as win_transform
from scipy import ndimage
from shapely import voronoi_polygons
from shapely.geometry import LineString, MultiPoint, Point, Polygon, shape

from master_thesis.paths import INTERIM, MANUAL, PROCESSED

CRS = "EPSG:32632"
EPOCH, DATE = "2025-08-20", "20250820"
DSM = INTERIM / "coregistered_20cm" / f"{DATE}_terra_ppk_lidar_dsm.tif"
DEPTH = PROCESSED / "depressions" / f"{DATE}_depth.tif"
REVIEW = PROCESSED / "review"
OUT = REVIEW / f"outline_prototype_{DATE}.gpkg"

# m, Gaussian sigma against boulder noise; sweep 0.1-0.4 m: more smoothing smears small rims out
SMOOTH_M = 0.15
REGIONAL_M = 10.0  # m, sigma of the surface whose gradient gives the regional slope
HALF_M = 45.0  # m, half width of the processing window
N_RAYS = 36
R_MAX = 20.0  # m, longest profile
STEP = 0.2  # m, sample spacing along a profile
CENTRE_M = 0.5  # m, the centre is the lowest point this close to the mapped point
MIN_R = 0.4  # m, no rim closer to the centre than this
OUTLIER = (0.4, 2.0)  # a ray outside this x the median of its 7 neighbours is replaced
MIN_WALL = 0.15  # relief slope (m/m, ~8.5 deg) that counts as a wall
EDGE_SLOPE = np.tan(np.radians(25))  # ... but at the latest where it is below 25 deg
DROP = 0.5  # rim where the slope has fallen to half the steepest wall slope
RIM_AT = "edge"  # "bend": strongest bend, "fade": bend run out, "edge": end of steep band
SHAPE = "fourier"  # "median": median filters; "fourier": smooth fit of HARMONICS
HARMONICS = 4  # Fourier terms of the radius around the centre (shape prior)
FADE = 0.25  # the knick has run out when the curvature is below this share
SUSTAIN_M = 0.4  # m, ... and stays there this long (boulder noise)
LEVEL_STEP = 0.05  # m, levels for the closed outline
PROTO_N = 4  # dolines per case in the prototype


def smooth(z: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian low-pass that ignores NaN (normalised convolution)."""
    valid = np.isfinite(z)
    num = ndimage.gaussian_filter(np.where(valid, z, 0.0), sigma_px)
    den = ndimage.gaussian_filter(valid.astype(float), sigma_px)
    return np.where(valid & (den > 0.2), num / np.where(den > 0, den, 1), np.nan)


def read_window(src, x: float, y: float, half: float):
    row, col = src.index(x, y)
    n = int(half / src.res[0])
    win = Window(col - n, row - n, 2 * n + 1, 2 * n + 1)
    a = src.read(1, window=win, boundless=True, fill_value=src.nodata).astype(float)
    a[a == src.nodata] = np.nan
    return a, win_transform(win, src.transform)


def rim_radius(prof: np.ndarray) -> float:
    """Distance of the break of slope along one relief profile (NaN if none).

    Walking out: the first wall is where the slope reaches MIN_WALL; after its
    steepest point the slope decreases. The knick is the strongest convex bend
    (steepest drop of the slope); the rim is where that bend has run out (the
    curvature is back below FADE of its peak), or earlier where the slope has
    halved (DROP) for SUSTAIN_M, or where the slope starts rising again (the
    next wall, e.g. of an enclosing basin)."""
    if not np.isfinite(prof[0]):
        return np.nan
    g = np.gradient(prof, STEP)
    c = np.gradient(g, STEP)
    n = max(int(SUSTAIN_M / STEP), 1)
    gmax, k_peak, k_conv = 0.0, None, None
    for k in range(1, len(g) - n):  # k = 0: edge of the gradient
        if not np.isfinite(prof[k + n]):
            return np.nan
        if k * STEP < MIN_R:
            gmax = max(gmax, g[k])
            continue
        if g[k] >= gmax:  # still climbing the wall
            gmax = g[k]
            if gmax >= MIN_WALL:
                k_peak, k_conv = k, k
            continue
        if k_peak is None and gmax >= MIN_WALL:  # steepest part was inside MIN_R
            k_peak, k_conv = k, k
        if k_peak is None:
            continue
        if c[k] < c[k_conv]:
            k_conv = k
        thr = min(DROP * gmax, EDGE_SLOPE)  # steep shaft walls: the band ends at 25 deg
        halved = np.all(g[k : k + n] < thr)
        faded = c[k_conv] < 0 and k > k_conv and c[k] > FADE * c[k_conv]
        if faded and RIM_AT == "bend":
            return k_conv * STEP
        if RIM_AT == "edge":  # outer edge of the steep band (the dark ring)
            faded = False
        rising = g[k] > g[k - 1] + 0.02 and g[k - 1] < 1.3 * thr  # next wall, not a wiggle
        if halved or faded or rising:
            return k * STEP
    return np.nan


def fill_circular(r: np.ndarray) -> np.ndarray:
    """Fill NaN radii from the neighbouring rays, replace outliers (single rays far
    off their neighbours: spikes in or out) by the median of 7, then a median of 3."""
    ok = np.isfinite(r)
    if ok.sum() < 3:
        return r
    idx = np.arange(len(r))
    r = np.interp(idx, idx[ok], r[ok], period=len(r))
    for _ in range(3):
        local = np.median(np.stack([np.roll(r, k) for k in range(-3, 4)]), axis=0)
        bad = (r < OUTLIER[0] * local) | (r > OUTLIER[1] * local)
        if not bad.any():
            break
        r = np.where(bad, local, r)
    return np.median(np.stack([np.roll(r, -1), r, np.roll(r, 1)]), axis=0)


def fourier_fit(r: np.ndarray) -> np.ndarray:
    """Smooth closed shape through the radii: least-squares Fourier series of
    HARMONICS terms, refitted without rays more than 2.5 MAD off (spikes)."""
    ang = np.linspace(0, 2 * np.pi, len(r), endpoint=False)
    cols = [np.ones_like(ang)]
    for h in range(1, HARMONICS + 1):
        cols += [np.cos(h * ang), np.sin(h * ang)]
    a = np.stack(cols, axis=1)
    keep = np.isfinite(r)
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(a[keep], r[keep], rcond=None)
        fit = a @ coef
        res = np.where(np.isfinite(r), r - fit, np.inf)
        mad = np.median(np.abs(res[keep])) * 1.4826 + 0.05
        new = np.abs(res) < 2.5 * mad
        if (new == keep).all() or new.sum() < 2 * HARMONICS + 3:
            break
        keep = new
    return np.maximum(fit, MIN_R)


def auto_rim(z, tf, seed: Point):
    res = tf.a
    zs = smooth(z, SMOOTH_M / res)
    gy, gx = np.gradient(smooth(z, REGIONAL_M / res), res)  # per m, rows run south
    c0, r0 = ~tf * (seed.x, seed.y)
    yy, xx = np.mgrid[0 : zs.shape[0], 0 : zs.shape[1]]
    i, j = int(r0), int(c0)
    rel = zs - (gx[i, j] * (xx - j) + gy[i, j] * (yy - i)) * res  # regional plane removed
    # centre: lowest point within CENTRE_M of the mapped point (the points sit
    # 0.2-0.4 m from the hand-rim centroid; a wider search jumps out of small
    # dolines on steep slopes, the point itself can sit on the inner wall)
    near = np.hypot(xx + 0.5 - c0, yy + 0.5 - r0) <= CENTRE_M / res
    rc, cc = np.unravel_index(np.argmin(np.where(near & np.isfinite(rel), rel, np.inf)), rel.shape)
    s = np.arange(0, R_MAX, STEP) / res
    radii, rays = [], []
    for ang in np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False):
        cols, rows = cc + s * np.cos(ang), rc - s * np.sin(ang)
        prof = ndimage.map_coordinates(rel, [rows, cols], order=1, cval=np.nan)
        radii.append(rim_radius(prof))
    radii = np.array(radii)
    n_ok = int(np.isfinite(radii).sum())
    r = (
        fourier_fit(radii)
        if SHAPE == "fourier" and n_ok >= 2 * HARMONICS + 3
        else fill_circular(radii)
    )
    cx, cy = tf * (cc + 0.5, rc + 0.5)
    angs = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)
    for a, rr, raw in zip(angs, r, radii, strict=True):
        end = (cx + rr * np.cos(a), cy + rr * np.sin(a))
        rays.append({"found": bool(np.isfinite(raw)), "geometry": LineString([(cx, cy), end])})
    if not np.all(np.isfinite(r)):
        return None, Point(cx, cy), n_ok, rays
    poly = Polygon(
        [(cx + rr * np.cos(a), cy + rr * np.sin(a)) for a, rr in zip(angs, r, strict=True)]
    )
    return poly.buffer(0), Point(cx, cy), n_ok, rays


def closed_outline(d, tf, seed: Point, others: list[Point]):
    """Largest closed depression around the seed without another point inside."""
    res = tf.a
    c0, r0 = (int(v) for v in ~tf * (seed.x, seed.y))
    yy, xx = np.mgrid[0 : d.shape[0], 0 : d.shape[1]]
    near = np.hypot(xx - c0, yy - r0) <= CENTRE_M / res
    opx = [tuple(int(v) for v in ~tf * (p.x, p.y)) for p in others]
    opx = [(r, c) for c, r in opx if 0 <= r < d.shape[0] and 0 <= c < d.shape[1]]
    dd = np.nan_to_num(d)
    top = dd[near].max() if near.any() else 0
    for level in np.arange(LEVEL_STEP, top, LEVEL_STEP):
        lab, _ = ndimage.label(dd >= level)
        ids = lab[near & (dd >= level)]
        if not ids.size:
            return None
        comp = lab == np.bincount(ids).argmax()
        edge = comp[0].any() or comp[-1].any() or comp[:, 0].any() or comp[:, -1].any()
        if edge or any(comp[r, c] for r, c in opx):
            continue
        geoms = [shape(g) for g, v in shapes(comp.astype("uint8"), mask=comp, transform=tf) if v]
        poly = max(geoms, key=lambda g: g.area)
        return (
            poly,
            float(level),
            float(dd[comp].max() - level),
            float(((dd - level)[comp]).sum() * res * res),
        )
    return None


def main() -> None:
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(CRS)
    cases = gpd.read_file(REVIEW / f"rim_vs_lidar_{DATE}.gpkg", layer="rims")
    hand = cases.set_index("id")
    pick = cases.groupby("case").sample(PROTO_N, random_state=1).id.tolist()
    if "--all" in sys.argv:  # evaluation on every doline
        pick = cases.id.tolist()
    for extra in [cases[cases["type"] == "cave"], cases[cases.multi == "yes"]]:
        if not set(extra.id) & set(pick):
            pick.append(int(extra.id.iloc[0]))
    cells = voronoi_polygons(MultiPoint(list(pts.geometry)), extend_to=pts.union_all().buffer(200))
    cell_of = {}
    for cell in cells.geoms:
        hit = pts[pts.within(cell)]
        if len(hit):
            cell_of[int(hit.id.iloc[0])] = cell
    rims, closed, rays, rows = [], [], [], []
    with rasterio.open(DSM) as zs, rasterio.open(DEPTH) as ds:
        for pid in pick:
            seed = pts[pts.id == pid].geometry.iloc[0]
            z, tf = read_window(zs, seed.x, seed.y, HALF_M)
            poly, centre, n_ok, ray_list = auto_rim(z, tf, seed)
            rays += [{"id": pid, **r} for r in ray_list]
            if poly is not None:
                poly = poly.intersection(cell_of[pid])
                rims.append({"id": pid, "rays_found": n_ok, "area_m2": poly.area, "geometry": poly})
            d, tfd = read_window(ds, seed.x, seed.y, HALF_M)
            others = [g for i, g in zip(pts.id, pts.geometry, strict=True) if i != pid]
            co = closed_outline(d, tfd, seed, others)
            if co:
                closed.append({"id": pid, "level_m": co[1], "depth_m": co[2], "volume_m3": co[3],
                               "area_m2": co[0].area, "geometry": co[0]})  # fmt: skip
            h = hand.geometry[pid]
            iou = poly.intersection(h).area / poly.union(h).area if poly is not None else np.nan
            rows.append({"id": pid, "case": hand.case[pid], "conf": hand.confidence[pid],
                         "multi": hand.multi[pid], "hand_m2": h.area,
                         "auto_m2": poly.area if poly is not None else np.nan,
                         "iou_rim": iou, "rays_found": n_ok,
                         "closed_m2": co[0].area if co else np.nan})  # fmt: skip
    t = pd.DataFrame(rows).sort_values(["case", "id"])
    t["ratio"] = t.auto_m2 / t.hand_m2
    REVIEW.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(rims, crs=CRS).merge(t[["id", "case", "iou_rim"]], on="id").to_file(
        OUT, layer="rim_auto", driver="GPKG")  # fmt: skip
    gpd.GeoDataFrame(closed, crs=CRS).to_file(OUT, layer="closed_auto", driver="GPKG")
    gpd.GeoDataFrame(rays, crs=CRS).to_file(OUT, layer="rays", driver="GPKG")
    cases[cases.id.isin(pick)].to_file(OUT, layer="hand", driver="GPKG")
    if len(t) <= 30:
        print(t.round(2).to_string(index=False))
    else:
        conf1 = t[t.conf == 1]
        print(f"confidence 1 (n={len(conf1)}): median IoU {conf1.iou_rim.median():.2f}, "
              f"ratio {conf1.ratio.median():.2f}")  # fmt: skip
    print(
        "\nmedian per case:\n",
        t.groupby("case")[["iou_rim", "ratio", "rays_found"]].median().round(2),
    )
    print(f"\nall: median IoU {t.iou_rim.median():.2f}, area ratio {t.ratio.median():.2f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
