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
  The centre is the lowest point within CENTRE_M of the mapped point, the end
  of a downhill walk from there (DESCENT_M; points often sit on the inner
  wall) or the bottom of the closed depression below the point, whichever
  gives the most rays with a wall, as long as the rim contains the point.
  N_RAYS profiles run outward. Walking out along each, the wall is where the
  relief rises (slope >= MIN_WALL); the rim is the outer edge of the steep
  band: the slope stays below DROP x the steepest wall slope (at the latest
  below EDGE_SLOPE) for SUSTAIN_M, or the next wall starts. A ray that sinks
  below the centre or meets no wall within WALL_GAP leaves through an open
  side, as does one that jumps beyond JUMP x the median radius (a weak wall
  missed, the next hollow found): no rim there, the outline closes with a
  straight chord, as a hand rim would. The radii are smoothed by a robust
  Fourier fit (HARMONICS); the outline is clipped to the point's Voronoi
  cell (half-way to the next doline). rays_found < RIM_CLEAR: the hillshade
  shows no clear rim on a third of the circumference, check by eye.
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
DROP = 0.65  # rim where the slope has fallen to 65 % of the steepest wall slope
RIM_AT = "edge"  # "bend": strongest bend, "fade": bend run out, "edge": end of steep band
SHAPE = "fourier"  # "median": median filters; "fourier": smooth fit of HARMONICS
HARMONICS = 3  # Fourier terms of the radius around the centre (shape prior)
OUT_MAD = 1.5  # rays further out than this x MAD off the fit are dropped
FADE = 0.25  # the knick has run out when the curvature is below this share
SUSTAIN_M = 0.4  # m, ... and stays there this long (boulder noise)
OPEN_DROP = 0.1  # m, a ray sinking this far below the centre before a wall: open side
WALL_GAP = 3.0  # m, ... as does one that has not met a wall by then
DESCENT_M = 2.5  # m, farthest the centre walks downhill from the mapped point
BOTTOM_M = 8.0  # m, farthest the centre may move to the bottom of the hollow
RIM_CLEAR = 24  # rays with a wall (of N_RAYS) for a clear rim
JUMP = 2.0  # rays beyond this x the median radius jumped to the next hollow: no rim
RES = 0.2  # m, DSM grid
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
        if (
            k_peak is None
            and gmax < MIN_WALL
            and (prof[k] < prof[0] - OPEN_DROP or k * STEP > WALL_GAP)
        ):
            return np.nan  # open side: downhill / no wall, the outline closes with a chord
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


def fourier_fit(r: np.ndarray) -> np.ndarray:
    """Smooth closed shape through the radii: least-squares Fourier series of
    HARMONICS terms, refitted without rays more than 2.5 MAD inside or OUT_MAD
    outside the fit (spikes; outward is stricter: a ray that missed a weak wall
    runs on to the next hollow, the reverse hardly happens)."""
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
        new = (res > -2.5 * mad) & (res < OUT_MAD * mad)
        if (new == keep).all() or new.sum() < 2 * HARMONICS + 3:
            break
        keep = new
    return np.maximum(fit, MIN_R)


def shape_radii(r: np.ndarray) -> np.ndarray:
    """Smooth the found radii; rays without a rim (open sides) stay NaN, so the
    outline closes with a straight chord across the gap, like a hand rim does."""
    r = np.where(r > JUMP * np.nanmedian(r), np.nan, r) if np.isfinite(r).any() else r
    ok = np.isfinite(r)
    if ok.sum() < 3:
        return r
    angs = np.linspace(0, 2 * np.pi, len(r), endpoint=False)
    gaps = np.diff(np.r_[angs[ok], angs[ok][0] + 2 * np.pi])
    if SHAPE == "fourier" and ok.sum() >= 2 * HARMONICS + 3 and gaps.max() <= np.pi / 2:
        return np.where(ok, fourier_fit(r), np.nan)
    v = r[ok]  # few rays or wide gaps: robust running median over the found ones
    for _ in range(3):
        local = np.median(np.stack([np.roll(v, k) for k in range(-2, 3)]), axis=0)
        v = np.where((v < OUTLIER[0] * local) | (v > OUTLIER[1] * local), local, v)
    out = np.full_like(r, np.nan)
    out[ok] = np.median(np.stack([np.roll(v, -1), v, np.roll(v, 1)]), axis=0) if len(v) >= 3 else v
    return out


def depression_bottom(d, near) -> tuple[int, int] | None:
    """Deepest pixel of the part of the closed depression that lies below the
    mapped point (sink-fill depth >= the point's depth - 0.1 m, connected)."""
    dd = np.nan_to_num(d)
    d0 = dd[near].max()
    if d0 < LEVEL_STEP:
        return None
    m = dd >= max(d0 - 0.1, 0.02)
    lab, _ = ndimage.label(m)
    comp = lab == np.bincount(lab[near & m]).argmax()
    return np.unravel_index(np.argmax(np.where(comp, dd, -1)), dd.shape)


def descend(rel, rc: int, cc: int) -> tuple[int, int]:
    """Steepest descent from (rc, cc) to the local minimum, at most DESCENT_M away:
    the points are often set on the inner wall, not at the bottom."""
    r0, c0 = rc, cc
    while True:
        win = rel[rc - 1 : rc + 2, cc - 1 : cc + 2]
        dr, dc = np.unravel_index(np.nanargmin(win), win.shape)
        if (dr, dc) == (1, 1) or np.hypot(rc + dr - 1 - r0, cc + dc - 1 - c0) * RES > DESCENT_M:
            return rc, cc
        rc, cc = rc + dr - 1, cc + dc - 1


def radial_rim(rel, rc: int, cc: int) -> np.ndarray:
    s = np.arange(0, R_MAX, STEP)
    out = []
    for ang in np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False):
        cols, rows = cc + s * np.cos(ang) / RES, rc - s * np.sin(ang) / RES
        prof = ndimage.map_coordinates(rel, [rows, cols], order=1, cval=np.nan)
        out.append(rim_radius(prof))
    return np.array(out)


def auto_rim(z, d, tf, seed: Point):
    """Rim around the mapped point; z (DSM) and d (sink-fill depth) on the same grid."""
    zs = smooth(z, SMOOTH_M / RES)
    gy, gx = np.gradient(smooth(z, REGIONAL_M / RES), RES)  # per m, rows run south
    c0, r0 = ~tf * (seed.x, seed.y)
    yy, xx = np.mgrid[0 : zs.shape[0], 0 : zs.shape[1]]
    i, j = int(r0), int(c0)
    rel = zs - (gx[i, j] * (xx - j) + gy[i, j] * (yy - i)) * RES  # regional plane removed
    # centre candidates: the lowest point within CENTRE_M of the mapped point,
    # the end of a downhill walk from there (points are often set on the inner
    # wall) and the bottom of the closed depression below the point. The rim
    # with the most rays that meet a wall wins, among those that contain the
    # mapped point (else the centre has slipped into a neighbouring hollow).
    near = np.hypot(xx + 0.5 - c0, yy + 0.5 - r0) <= CENTRE_M / RES
    rc, cc = np.unravel_index(np.argmin(np.where(near & np.isfinite(rel), rel, np.inf)), rel.shape)
    cands = [(rc, cc), descend(rel, rc, cc)]
    bottom = depression_bottom(d, near)
    if bottom is not None and np.hypot(bottom[0] - rc, bottom[1] - cc) * RES <= BOTTOM_M:
        cands.append(bottom)
    best = None
    for k, ctr in enumerate(dict.fromkeys((int(r), int(c)) for r, c in cands)):
        res = outline(radial_rim(rel, *ctr), tf, *ctr)
        if k and (res[0] is None or not res[0].contains(seed)):
            continue
        if best is None or res[2] > best[2]:
            best = res
    return best


def outline(radii: np.ndarray, tf, rc: int, cc: int):
    """Polygon from the rim radii around pixel (rc, cc); open sides close with chords."""
    cx, cy = tf * (cc + 0.5, rc + 0.5)
    angs = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)
    r = shape_radii(radii)
    n_ok = int(np.isfinite(r).sum())  # rays with a usable rim
    rays = []
    for a, rr, raw in zip(angs, r, radii, strict=True):
        rr = rr if np.isfinite(rr) else 0.0
        end = (cx + rr * np.cos(a), cy + rr * np.sin(a))
        rays.append({"found": bool(np.isfinite(raw)), "geometry": LineString([(cx, cy), end])})
    ok = np.isfinite(r)
    if ok.sum() < 3:
        return None, Point(cx, cy), n_ok, rays
    verts = [(cx + rr * np.cos(a), cy + rr * np.sin(a))
             for a, rr in zip(angs[ok], r[ok], strict=True)]  # fmt: skip
    gaps = np.diff(np.r_[angs[ok], angs[ok][0] + 2 * np.pi])
    if gaps.max() > np.pi:  # open over more than half: the centre is on the outline
        verts.insert(int(gaps.argmax()) + 1, (cx, cy))
    return Polygon(verts).buffer(0), Point(cx, cy), n_ok, rays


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
            d, tfd = read_window(ds, seed.x, seed.y, HALF_M)
            poly, centre, n_ok, ray_list = auto_rim(z, d, tf, seed)
            rays += [{"id": pid, **r} for r in ray_list]
            if poly is not None:
                poly = poly.intersection(cell_of[pid])
                rims.append({"id": pid, "rays_found": n_ok, "rim_clear": n_ok >= RIM_CLEAR,
                             "area_m2": poly.area, "geometry": poly})  # fmt: skip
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
