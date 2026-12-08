"""Point-seeded doline outlines from the Aug 2025 LiDAR DSM (prototype).

The mapped points say where a doline is; the outline comes from fixed rules on
the DSM, so it is reproducible (and can later run on other LiDAR epochs).
Two outlines per point:

- **Rim (upper break of slope)**: the outer edge of the inward-facing walls,
  i.e. what the multidirectional hillshade shows. That hillshade is the mean
  of 6 equally spaced sun azimuths, so the aspect terms cancel and its
  brightness is ~cos(slope): a slope map. Hand tracings on it
  (Master_Thesis/data/manual/rim_tracings.gpkg) sit where the wall ends and
  the slope reaches the level of the ground outside. Slope magnitude is a poor
  signal for that (rough ground at 20 cm has 11-22 deg of "background" slope,
  rays run off into boulder fields); the *radial* slope is a good one: walls
  rise away from the centre, roughness has random aspect and averages out. At
  the traced lines the radial slope angle falls through 15-16 deg in all 7
  tracings (outside 4-8 deg), for steep shafts and gentle funnels alike.
  The regional slope is removed as a tilted plane (gradient of a strongly
  smoothed DSM, REGIONAL_M, at the seed), so a hollow on a slope looks like
  one on flat ground (a plane, not a low-pass: subtracting a low-pass puts a
  raised halo around every hollow, first prototype run). N_RAYS profiles run
  out from the centre. Along each, the wall starts where the radial slope
  angle exceeds WALL_ANGLE; a CUSUM of (angle - WALL_ANGLE) runs from there
  and the rim is where it peaks before dropping by more than TOLERANCE (a
  change-point detector: a ledge or a boulder gap does not end the wall, what
  lies beyond the first clear end of it is ignored). A ray that sinks below
  the centre (OPEN_DROP) or meets no wall within WALL_GAP leaves through an
  open side, as does one beyond JUMP x the median radius (next hollow): no rim
  there, the outline closes with a chord. The radii are smoothed by a robust
  (Tukey) Fourier fit of HARMONICS terms (the tracings are near-elliptic,
  circularity 0.93-0.96).
  Centre: the lowest point within CENTRE_M of the mapped point, the end of a
  downhill walk from there (DESCENT_M; points often sit on the inner wall) or
  the bottom of the closed depression below the point, whichever gives the
  most rays with a rim, as long as the rim contains the mapped point. The
  outline is clipped to the point's Voronoi cell (half-way to the next
  doline). rays_found < RIM_CLEAR: no clear rim on a third of the circle.
  WALL_ANGLE, TOLERANCE and HARMONICS: leave-one-out over the 7 tracings
  (experiment log, iteration 9).
- **Closed outline (spill level)**: the largest closed depression of the
  sink-filled DSM (make_depressions.py depth raster, levels every LEVEL_STEP)
  around the seed that contains no other mapped point. Points split basins.
  None for open dolines.

Evaluation: boundary distance (mean of the distances between the two
outlines, both ways), IoU and area ratio against the hillshade tracings
(the reference) and the hand rims of sinkhole_polygons.gpkg. Tracings come in
two sets: CALIBRATION (the rule was designed on these) and the stratified
random validation sample, traced blind after the method was frozen (b6c527f);
DEV_EXPOSED validation dolines shaped earlier rules and are reported apart.

    uv run python scripts/auto_outlines.py          # tracings + a sample per case
    uv run python scripts/auto_outlines.py --all    # every doline

EPSG:32632, 20 cm grid. Output: Master_Thesis/data/processed/review/
outline_prototype_20250820.gpkg (rim_auto, closed_auto, rays, hand).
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
TRACINGS = MANUAL / "rim_tracings.gpkg"
REVIEW = PROCESSED / "review"
OUT = REVIEW / f"outline_prototype_{DATE}.gpkg"

RES = 0.2  # m, DSM grid
REGIONAL_M = 10.0  # m, sigma of the surface whose gradient gives the regional slope
HALF_M = 45.0  # m, half width of the processing window
N_RAYS = 36
R_MAX = 20.0  # m, longest profile
STEP = 0.1  # m, sample spacing along a profile (bilinear on the 20 cm grid)
WALL_ANGLE = 16.0  # deg, radial slope angle that counts as wall (tracings: 15-16 deg at the line)
TOLERANCE = 2.0  # deg m, CUSUM drawdown: shorter / shallower gaps do not end the wall
MIN_R = 0.4  # m, no rim closer to the centre than this
OPEN_DROP = 0.1  # m, a ray sinking this far below the centre before a wall: open side
WALL_GAP = 3.0  # m, ... as does one that has not met a wall by then
JUMP = 2.0  # rays beyond this x the median radius jumped to the next hollow: no rim
HARMONICS = 3  # Fourier terms of the radius around the centre (shape prior)
TUKEY_C = 2.0  # robust fit: rays further off than this x MAD get no weight
OUTLIER = (0.4, 2.0)  # wide gaps: a ray outside this x the median of its neighbours is replaced
CENTRE_M = 0.5  # m, the centre is the lowest point this close to the mapped point ...
DESCENT_M = 2.5  # m, ... or the end of a downhill walk of at most this length ...
BOTTOM_M = 8.0  # m, ... or the bottom of the closed depression, at most this far
RIM_CLEAR = 24  # rays with a rim (of N_RAYS) for a clear rim
LEVEL_STEP = 0.05  # m, levels for the closed outline
PROTO_N = 4  # dolines per case in the default run
CALIBRATION = [5, 8, 65, 68, 100, 120, 177]  # first tracings, the rule was designed on them
DEV_EXPOSED = [103, 118, 138]  # validation dolines that shaped iteration-8 rules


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
    """Distance of the rim along one relief profile from the centre (NaN: open
    side or no wall): the end of the inward-facing wall. The wall starts where
    the radial slope angle first exceeds WALL_ANGLE; a CUSUM of (angle -
    WALL_ANGLE) runs from there, and the rim is where it peaks before dropping
    by more than TOLERANCE (a change-point detector: short dips inside the
    wall, a ledge or a boulder gap, do not end it; what comes after the first
    clear end of the wall is ignored)."""
    valid = np.isfinite(prof)
    n = len(prof) if valid.all() else int(np.argmin(valid))
    if n < 5:
        return np.nan
    deg = np.degrees(np.arctan(np.gradient(prof[:n], STEP)))
    k0 = None
    for k in range(1, n):
        if prof[k] < prof[0] - OPEN_DROP or k * STEP > WALL_GAP:
            return np.nan  # open side: downhill / no wall, the outline closes with a chord
        if deg[k] > WALL_ANGLE:
            k0 = k
            break
    if k0 is None:
        return np.nan
    c = c_max = 0.0
    k_max = k0
    for k in range(k0, n):
        c += (deg[k] - WALL_ANGLE) * STEP
        if c > c_max:
            c_max, k_max = c, k
        elif c_max - c > TOLERANCE:
            break
    return max((k_max + 0.5) * STEP, MIN_R)


def fourier_fit(r: np.ndarray) -> np.ndarray:
    """Smooth closed shape through the radii: Fourier series of HARMONICS terms,
    iteratively reweighted (Tukey biweight), so rays that ran into a
    neighbouring feature or stopped on a boulder carry no weight."""
    ang = np.linspace(0, 2 * np.pi, len(r), endpoint=False)
    a = np.stack([np.ones_like(ang)] + [f(h * ang) for h in range(1, HARMONICS + 1)
                                        for f in (np.cos, np.sin)], axis=1)  # fmt: skip
    ok = np.isfinite(r)
    rr, w = np.where(ok, r, 0.0), ok.astype(float)
    for _ in range(10):
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(a * sw[:, None], rr * sw, rcond=None)
        res = rr - a @ coef
        u = res / (TUKEY_C * (1.4826 * np.median(np.abs(res[ok])) + 0.05))
        w = np.where(ok & (np.abs(u) < 1), (1 - u**2) ** 2, 0.0)
    return np.maximum(a @ coef, MIN_R)


def shape_radii(r: np.ndarray) -> np.ndarray:
    """Smooth the found radii; rays without a rim (open sides) stay NaN, so the
    outline closes with a straight chord across the gap, like a hand rim does."""
    r = np.where(r > JUMP * np.nanmedian(r), np.nan, r) if np.isfinite(r).any() else r
    ok = np.isfinite(r)
    if ok.sum() < 3:
        return r
    angs = np.linspace(0, 2 * np.pi, len(r), endpoint=False)
    gaps = np.diff(np.r_[angs[ok], angs[ok][0] + 2 * np.pi])
    if ok.sum() >= 2 * HARMONICS + 3 and gaps.max() <= np.pi / 2:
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
    gy, gx = np.gradient(smooth(z, REGIONAL_M / RES), RES)  # per m, rows run south
    c0, r0 = ~tf * (seed.x, seed.y)
    yy, xx = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
    i, j = int(r0), int(c0)
    rel = z - (gx[i, j] * (xx - j) + gy[i, j] * (yy - i)) * RES  # regional plane removed
    # centre candidates: the lowest point within CENTRE_M of the mapped point,
    # the end of a downhill walk from there and the bottom of the closed
    # depression below the point. The rim with the most rays that find one wins,
    # among those that contain the mapped point (else the centre has slipped
    # into a neighbouring hollow).
    near = np.hypot(xx + 0.5 - c0, yy + 0.5 - r0) <= CENTRE_M / RES
    rc, cc = np.unravel_index(np.argmin(np.where(near & np.isfinite(rel), rel, np.inf)), rel.shape)
    cands = [(rc, cc), descend(rel, rc, cc)]
    bottom = depression_bottom(d, near)
    if bottom is not None and np.hypot(bottom[0] - rc, bottom[1] - cc) * RES <= BOTTOM_M:
        cands.append(bottom)
    results = []
    for k, ctr in enumerate(dict.fromkeys((int(r), int(c)) for r, c in cands)):
        res = outline(radial_rim(rel, *ctr), tf, *ctr)
        if k == 0 or (res[0] is not None and res[0].contains(seed)):
            results.append(res)
    return max(results, key=lambda r: r[2])  # first one wins ties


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


def boundary_distance(a, b, step: float = 0.1) -> float:
    """Mean distance between two outlines (m), averaged both ways."""

    def one_way(p, q):
        line = p.boundary
        return np.mean([q.boundary.distance(line.interpolate(t))
                        for t in np.arange(0, line.length, step)])  # fmt: skip

    return 0.5 * (one_way(a, b) + one_way(b, a))


def compare(auto: dict, ref: gpd.GeoSeries) -> pd.DataFrame:
    """Boundary distance, IoU and area ratio of the auto rims against reference outlines."""
    rows = []
    for i, h in ref.items():
        a = auto.get(i)
        if a is None or a.is_empty:
            rows.append({"id": i, "bd_m": np.nan, "iou": 0.0, "ratio": np.nan})
            continue
        rows.append({"id": i, "bd_m": boundary_distance(a, h),
                     "iou": a.intersection(h).area / a.union(h).area,
                     "ratio": a.area / h.area})  # fmt: skip
    return pd.DataFrame(rows)


def run(pick: list[int], pts) -> tuple[dict, list, list, list]:
    cells = voronoi_polygons(MultiPoint(list(pts.geometry)), extend_to=pts.union_all().buffer(200))
    cell_of = {}
    for cell in cells.geoms:
        hit = pts[pts.within(cell)]
        if len(hit):
            cell_of[int(hit.id.iloc[0])] = cell
    rims, closed, rays = {}, [], []
    with rasterio.open(DSM) as zs, rasterio.open(DEPTH) as ds:
        for pid in pick:
            seed = pts[pts.id == pid].geometry.iloc[0]
            z, tf = read_window(zs, seed.x, seed.y, HALF_M)
            d, tfd = read_window(ds, seed.x, seed.y, HALF_M)
            poly, centre, n_ok, ray_list = auto_rim(z, d, tf, seed)
            rays += [{"id": pid, **r} for r in ray_list]
            if poly is not None:
                rims[pid] = (poly.intersection(cell_of[pid]), n_ok)
            others = [g for i, g in zip(pts.id, pts.geometry, strict=True) if i != pid]
            co = closed_outline(d, tfd, seed, others)
            if co:
                closed.append({"id": pid, "level_m": co[1], "depth_m": co[2], "volume_m3": co[3],
                               "area_m2": co[0].area, "geometry": co[0]})  # fmt: skip
    return rims, closed, rays, pick


def main() -> None:
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(CRS)
    cases = gpd.read_file(REVIEW / f"rim_vs_lidar_{DATE}.gpkg", layer="rims")
    hand = cases.set_index("id")
    tr = gpd.read_file(TRACINGS, layer="tracings").to_crs(CRS).set_index("id").geometry
    if "--all" in sys.argv:  # every doline
        pick = cases.id.tolist()
    else:
        pick = cases.groupby("case").sample(PROTO_N, random_state=1).id.tolist()
        pick += [i for i in tr.index if i not in pick]
    have = set(pts.id)
    pick = [i for i in pick if i in have]  # points deleted after the rim mapping
    rims, closed, rays, pick = run(pick, pts)
    auto = {i: g for i, (g, _) in rims.items()}

    ev = compare(auto, tr).set_index("id")
    ev_hand = compare({i: hand.geometry[i] for i in tr.index}, tr).set_index("id")
    print(f"against the {len(tr)} hillshade tracings (boundary distance m, IoU, area ratio):")
    print(pd.concat({"auto": ev, "hand rim": ev_hand}, axis=1).round(2).to_string())
    val = [i for i in tr.index if i not in CALIBRATION]
    groups = {"calibration": [i for i in tr.index if i in CALIBRATION], "validation": val,
              "validation, primary": [i for i in val if i not in DEV_EXPOSED]}  # fmt: skip
    for name, ids in groups.items():
        for label, e in [("auto", ev.loc[ids]), ("hand rim", ev_hand.loc[ids])]:
            print(f"{name:20s} {label:8s} n={len(e)} (no rim {e.bd_m.isna().sum()}): boundary "
                  f"distance mean {e.bd_m.mean():.2f} median {e.bd_m.median():.2f} "
                  f"max {e.bd_m.max():.2f} m, median IoU {e.iou.median():.2f}, "
                  f"median ratio {e.ratio.median():.2f}")  # fmt: skip

    vs_hand = compare(auto, hand.geometry[hand.index.isin(pick)]).merge(
        cases[["id", "case", "confidence"]], on="id")  # fmt: skip
    print(f"\nagainst the hand rims ({len(vs_hand)}): median boundary distance "
          f"{vs_hand.bd_m.median():.2f} m, IoU {vs_hand.iou.median():.2f}, "
          f"ratio {vs_hand.ratio.median():.2f}")  # fmt: skip
    print(vs_hand.groupby("case")[["bd_m", "iou", "ratio"]].median().round(2).to_string())

    out = gpd.GeoDataFrame(
        [{"id": i, "rays_found": n, "rim_clear": n >= RIM_CLEAR, "area_m2": g.area, "geometry": g}
         for i, (g, n) in rims.items()], crs=CRS)  # fmt: skip
    out = out.merge(vs_hand[["id", "case", "bd_m", "iou"]], on="id", how="left")
    out = out.merge(ev[["bd_m", "iou"]].add_suffix("_trace"), left_on="id", right_index=True,
                    how="left")  # fmt: skip
    REVIEW.mkdir(parents=True, exist_ok=True)
    out.to_file(OUT, layer="rim_auto", driver="GPKG")
    gpd.GeoDataFrame(closed, crs=CRS).to_file(OUT, layer="closed_auto", driver="GPKG")
    gpd.GeoDataFrame(rays, crs=CRS).to_file(OUT, layer="rays", driver="GPKG")
    cases[cases.id.isin(pick)].to_file(OUT, layer="hand", driver="GPKG")
    n_unclear = int((~out.rim_clear).sum())
    print(f"{len(out)} rims of {len(pick)} points, {n_unclear} unclear; wrote {OUT}")


if __name__ == "__main__":
    main()
