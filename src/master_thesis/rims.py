"""Doline rim from a DSM around a seed point: the end of the inward-facing wall.

Derived from hand tracings on the multidirectional hillshade (mean of 6 equally
spaced sun azimuths, so the aspect terms cancel and brightness is ~cos(slope):
a slope map). The tracings sit where the wall ends and the slope drops to the
level of the ground outside. Slope magnitude is a poor signal for that (rough
ground at 20 cm has 11-22 deg of "background" slope, rays run off into boulder
fields); the *radial* slope is a good one: walls rise away from the centre,
roughness has random aspect and averages out. At the traced lines the radial
slope angle falls through 15-16 deg (outside 4-8 deg), for steep shafts and
gentle funnels alike.

The regional slope is removed as a tilted plane (gradient of a strongly
smoothed DSM, REGIONAL_M, at the seed), so a hollow on a slope looks like one
on flat ground (a plane, not a low-pass: subtracting a low-pass puts a raised
halo around every hollow). N_RAYS profiles run out from the centre. Along each,
the wall starts where the radial slope angle exceeds WALL_ANGLE; a CUSUM of
(angle - WALL_ANGLE) runs from there and the rim is where it peaks before
dropping by more than TOLERANCE (a change-point detector: a ledge or a boulder
gap does not end the wall, what lies beyond the first clear end of it is
ignored). A ray that sinks below the centre (OPEN_DROP) or meets no wall within
WALL_GAP leaves through an open side, as does one beyond JUMP x the median
radius (next hollow): no rim there, the outline closes with a chord. The radii
are smoothed by a robust (Tukey) Fourier fit of HARMONICS terms.

Centre: the lowest point within CENTRE_M of the seed, the end of a downhill
walk from there (DESCENT_M; mapped points often sit on the inner wall) or the
bottom of the closed depression below the seed (BOTTOM_M), whichever gives the
most rays with a rim, as long as the rim contains the seed. rays_found <
RIM_CLEAR: no clear rim on a third of the circle.

WALL_ANGLE, TOLERANCE and HARMONICS: leave-one-out over 7 tracings. Blind
validation on 16 more (Master_Thesis experiment log, 2026-12-08): median
boundary distance 0.40 m, about as far from the tracings as the hand rims
(0.38 m), but outlines run into neighbouring steep ground (up to 2x too large)
and compound hollows are only partly found. Grid: 20 cm, metres.
"""

import numpy as np
from affine import Affine
from rasterio.io import DatasetReader
from rasterio.windows import Window
from rasterio.windows import transform as win_transform
from scipy import ndimage
from shapely.geometry import LineString, Point, Polygon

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
CENTRE_M = 0.5  # m, the centre is the lowest point this close to the seed ...
DESCENT_M = 2.5  # m, ... or the end of a downhill walk of at most this length ...
BOTTOM_M = 8.0  # m, ... or the bottom of the closed depression, at most this far
RIM_CLEAR = 24  # rays with a rim (of N_RAYS) for a clear rim
LEVEL_STEP = 0.05  # m, depth step of the closed depressions


def smooth(z: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian low-pass that ignores NaN (normalised convolution)."""
    valid = np.isfinite(z)
    num = ndimage.gaussian_filter(np.where(valid, z, 0.0), sigma_px)
    den = ndimage.gaussian_filter(valid.astype(float), sigma_px)
    return np.where(valid & (den > 0.2), num / np.where(den > 0, den, 1), np.nan)


def read_window(src: DatasetReader, x: float, y: float, half: float) -> tuple[np.ndarray, Affine]:
    """Square window of band 1 around (x, y), nodata as NaN, with its transform."""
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


def depression_bottom(d: np.ndarray, near: np.ndarray) -> tuple[int, int] | None:
    """Deepest pixel of the part of the closed depression that lies below the
    seed (sink-fill depth >= the seed's depth - 0.1 m, connected)."""
    dd = np.nan_to_num(d)
    d0 = dd[near].max()
    if d0 < LEVEL_STEP:
        return None
    m = dd >= max(d0 - 0.1, 0.02)
    lab, _ = ndimage.label(m)
    comp = lab == np.bincount(lab[near & m]).argmax()
    return np.unravel_index(np.argmax(np.where(comp, dd, -1)), dd.shape)


def descend(rel: np.ndarray, rc: int, cc: int) -> tuple[int, int]:
    """Steepest descent from (rc, cc) to the local minimum, at most DESCENT_M away:
    the points are often set on the inner wall, not at the bottom."""
    r0, c0 = rc, cc
    while True:
        win = rel[rc - 1 : rc + 2, cc - 1 : cc + 2]
        dr, dc = np.unravel_index(np.nanargmin(win), win.shape)
        if (dr, dc) == (1, 1) or np.hypot(rc + dr - 1 - r0, cc + dc - 1 - c0) * RES > DESCENT_M:
            return rc, cc
        rc, cc = rc + dr - 1, cc + dc - 1


def radial_rim(rel: np.ndarray, rc: int, cc: int) -> np.ndarray:
    """Rim radius (m) on each of N_RAYS profiles around pixel (rc, cc)."""
    s = np.arange(0, R_MAX, STEP)
    out = []
    for ang in np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False):
        cols, rows = cc + s * np.cos(ang) / RES, rc - s * np.sin(ang) / RES
        prof = ndimage.map_coordinates(rel, [rows, cols], order=1, cval=np.nan)
        out.append(rim_radius(prof))
    return np.array(out)


def auto_rim(
    z: np.ndarray, d: np.ndarray, tf: Affine, seed: Point
) -> tuple[Polygon | None, Point, int, list[dict]]:
    """Rim around the seed; z (DSM) and d (sink-fill depth) on the same grid.
    Returns the outline (None if fewer than 3 rays find a rim), the centre, the
    number of rays with a rim and the rays themselves."""
    gy, gx = np.gradient(smooth(z, REGIONAL_M / RES), RES)  # per m, rows run south
    c0, r0 = ~tf * (seed.x, seed.y)
    yy, xx = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
    i, j = int(r0), int(c0)
    rel = z - (gx[i, j] * (xx - j) + gy[i, j] * (yy - i)) * RES  # regional plane removed
    # centre candidates: the lowest point within CENTRE_M of the seed, the end
    # of a downhill walk from there and the bottom of the closed depression
    # below the seed. The rim with the most rays that find one wins, among those
    # that contain the seed (else the centre has slipped into a neighbouring hollow).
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


def outline(
    radii: np.ndarray, tf: Affine, rc: int, cc: int
) -> tuple[Polygon | None, Point, int, list[dict]]:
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


def boundary_distance(a: Polygon, b: Polygon, step: float = 0.1) -> float:
    """Mean distance between two outlines (m), averaged both ways."""

    def one_way(p, q):
        line = p.boundary
        return np.mean([q.boundary.distance(line.interpolate(t))
                        for t in np.arange(0, line.length, step)])  # fmt: skip

    return 0.5 * (one_way(a, b) + one_way(b, a))
