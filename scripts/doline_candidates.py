"""Terrain-only doline candidates, Aug 2025: every hollow outlined like the hand tracings.

A reference layer for checking the manual inventory, built without the mapped
points: hollows of the LiDAR DSM are outlined with the rim rule derived from
the hillshade tracings (master_thesis.rims) and described by how doline-like
they are. The mapped dolines are only used afterwards, to note which
candidate matches one (mapped_id) and to report what the layer catches.

1. Hollows: the regional relief is removed (DSM minus a Gaussian low-pass,
   sigma REGIONAL_M, computed on a 1 m grid), so hollows on slopes count too
   (open dolines). Every regional minimum at least SEED_H deep on its own
   (h-minima, data gaps drain) is a seed; nested minima each get one.
2. Outline: the rim rule around each seed (end of the inward-facing wall),
   without a Voronoi clip, as there are no points. An outline lying mostly
   (NESTED) inside a larger one is the same hollow and is dropped.
3. Measures: depth_m (median residual relief on the outline minus the lowest
   point inside), walls (of the 36 rays, those that find a wall), roundness
   (4 pi area / perimeter^2), area_m2, closed_m (deepest closed-depression
   depth inside, sink fill of the DSM; 0: open hollow). Outlines within EDGE_M
   of a data gap are dropped: a hollow cut by the gap cannot be judged.
4. Class: minimum values in CLASSES, round numbers at the low end of the same
   measures for the mapped dolines; hollows below "moeglich" are not written.

Bare alpine karst has about ten times more hollows than dolines (experiment
log 2026-08-11), so this is a shortlist to look at, not an inventory: many
candidates are karren, gaps between blocks or DSM artefacts. Outlines carry the
rim rule's errors (runs into neighbouring steep ground, compound hollows only
partly; experiment log 2026-12-08).

    uv run python scripts/doline_candidates.py

EPSG:32632, 20 cm grid. Output: Master_Thesis/data/processed/review/
doline_candidates_20250820.gpkg (layer candidates).
"""

from concurrent.futures import ProcessPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.features import geometry_mask
from rasterio.transform import rowcol, xy
from rasterio.windows import from_bounds
from scipy import ndimage
from shapely.geometry import Point
from skimage.morphology import h_minima

from master_thesis.paths import INTERIM, MANUAL, PROCESSED
from master_thesis.rims import HALF_M, REGIONAL_M, RES, auto_rim, read_window

CRS = "EPSG:32632"
EPOCH, DATE = "2025-08-20", "20250820"
DSM = INTERIM / "coregistered_20cm" / f"{DATE}_terra_ppk_lidar_dsm.tif"
DEPTH = PROCESSED / "depressions" / f"{DATE}_depth.tif"
REVIEW = PROCESSED / "review"
OUT = REVIEW / f"doline_candidates_{DATE}.gpkg"

COARSE = 5  # px, the low-pass runs on a 1 m grid
SEED_H = 0.1  # m, a minimum this deep on its own is a seed
NESTED = 0.8  # share of an outline inside a larger one: the same hollow
EDGE_M = 0.6  # m, outlines this close to a data gap are dropped (hollow cut by the gap)
CLASSES = {  # minimum depth_m, walls, roundness, area_m2; strictest first
    "deutlich": (0.7, 27, 0.7, 3.0),
    "moeglich": (0.4, 24, 0.6, 2.0),
}
MATCH_IOU = 0.25  # a candidate matches a mapped rim from this IoU on, or if it holds its point
WORKERS = 10


def residual_relief(z: np.ndarray) -> np.ndarray:
    """DSM minus a Gaussian low-pass of sigma REGIONAL_M (on a 1 m grid, NaN-aware)."""
    valid = np.isfinite(z)
    h, w = (s // COARSE * COARSE for s in z.shape)

    def blocks(a):
        return a[:h, :w].reshape(h // COARSE, COARSE, w // COARSE, COARSE).sum(axis=(1, 3))

    n = blocks(valid.astype("float32"))
    has = (n > 0).astype("float32")
    zm = blocks(np.where(valid, z, 0)) / np.maximum(n, 1)
    sigma = REGIONAL_M / (COARSE * RES)
    low = ndimage.gaussian_filter(zm * has, sigma) / np.maximum(
        ndimage.gaussian_filter(has, sigma), 1e-6
    )
    rel = np.full(z.shape, np.nan, "float32")
    rel[:h, :w] = z[:h, :w] - ndimage.zoom(low, COARSE, order=1)
    return rel


def seeds(rel: np.ndarray, tf) -> list[tuple[float, float]]:
    """Lowest pixel of every regional minimum at least SEED_H deep."""
    f = np.where(np.isfinite(rel), rel, np.nanmin(rel) - 100.0).astype("float64")
    minima = h_minima(f, SEED_H).astype(bool) & np.isfinite(rel)
    lab, n = ndimage.label(minima, structure=np.ones((3, 3)))
    rows, cols = np.array(ndimage.minimum_position(f, lab, np.arange(1, n + 1))).T
    return list(zip(*xy(tf, rows, cols), strict=True))


def outline_chunk(chunk: list[tuple[float, float]]) -> list[tuple]:
    """Rim rule around each seed (runs in a worker process)."""
    out = []
    with rasterio.open(DSM) as zs, rasterio.open(DEPTH) as ds:
        for x, y in chunk:
            z, tf = read_window(zs, x, y, HALF_M)
            d, _ = read_window(ds, x, y, HALF_M)
            poly, _, walls, _ = auto_rim(z, d, tf, Point(x, y))
            if poly is not None and not poly.is_empty:
                out.append((x, y, walls, poly))
    return out


def drop_nested(c: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Largest first; an outline mostly inside a kept larger one is the same hollow."""
    c = c.assign(area_m2=c.area).sort_values("area_m2", ascending=False).reset_index(drop=True)
    pairs = gpd.sjoin(c[["geometry"]], c[["geometry"]], predicate="intersects")
    pairs = pairs[pairs.index < pairs.index_right]
    drop = set()
    for big, small in sorted(zip(pairs.index, pairs.index_right, strict=True)):
        inter = c.geometry[big].intersection(c.geometry[small]).area
        if big not in drop and small not in drop and inter >= NESTED * c.area_m2[small]:
            drop.add(small)
    return c.drop(index=list(drop)).reset_index(drop=True)


def measure(c: gpd.GeoDataFrame, rel: np.ndarray, depth: np.ndarray, tf) -> gpd.GeoDataFrame:
    """depth_m, closed_m and roundness of each outline; outlines at a data gap are dropped."""
    h, w = rel.shape
    dep, closed, gap = [], [], []
    for g in c.geometry:
        win = from_bounds(*g.buffer(EDGE_M + RES).bounds, tf).round_offsets().round_lengths()
        r0, c0 = max(int(win.row_off), 0), max(int(win.col_off), 0)  # clipped to the raster
        r1, c1 = min(int(win.row_off + win.height), h), min(int(win.col_off + win.width), w)
        wtf, shp = tf * Affine.translation(c0, r0), (r1 - r0, c1 - c0)
        inside = ~geometry_mask([g], shp, wtf)
        near = ~geometry_mask([g.buffer(EDGE_M)], shp, wtf)
        gap.append(bool(np.isnan(rel[r0:r1, c0:c1])[near].any()))
        ring = g.exterior
        p = np.array([ring.interpolate(t).coords[0] for t in np.arange(0, ring.length, RES)])
        rr, cc = rowcol(tf, p[:, 0], p[:, 1])
        rr, cc = np.clip(rr, 0, h - 1), np.clip(cc, 0, w - 1)
        low = np.nanmin(np.where(inside, rel[r0:r1, c0:c1], np.nan))
        dep.append(np.nanmedian(rel[rr, cc]) - low)
        closed.append(np.nanmax(np.where(inside, depth[r0:r1, c0:c1], 0.0)))
    c = c.assign(
        depth_m=dep, closed_m=np.maximum(closed, 0.0), roundness=4 * np.pi * c.area / c.length**2
    )
    return c[~np.array(gap)].reset_index(drop=True)


def classify(c: gpd.GeoDataFrame) -> pd.Series:
    cls = pd.Series(None, index=c.index, dtype=object)
    for name, (dep, walls, rnd, area) in reversed(CLASSES.items()):  # strictest last
        ok = (c.depth_m >= dep) & (c.walls >= walls) & (c.roundness >= rnd) & (c.area_m2 >= area)
        cls[ok] = name
    return cls


def match_mapped(c: gpd.GeoDataFrame, rims: gpd.GeoDataFrame, pts: gpd.GeoSeries) -> pd.Series:
    """Id of the mapped rim each candidate matches (IoU >= MATCH_IOU or holds its point)."""
    out = []
    for g in c.geometry:
        best, hit = 0.0, pd.NA
        for i, r in rims.geometry[rims.intersects(g)].items():
            s = max(r.intersection(g).area / r.union(g).area, MATCH_IOU * g.contains(pts[i]))
            if s >= MATCH_IOU and s > best:
                best, hit = s, i
        out.append(hit)
    return pd.Series(out, index=c.index, dtype="Int64")


def main() -> None:
    with rasterio.open(DSM) as src:
        z = src.read(1, masked=True).astype("float32").filled(np.nan)
        tf = src.transform
    rel = residual_relief(z)
    del z
    with rasterio.open(DEPTH) as src:
        depth = src.read(1, masked=True).astype("float32").filled(0.0)
    s = seeds(rel, tf)
    with ProcessPoolExecutor(WORKERS) as ex:
        found = [r for part in ex.map(outline_chunk, [s[i::WORKERS] for i in range(WORKERS)])
                 for r in part]  # fmt: skip
    c = gpd.GeoDataFrame([{"seed_x": x, "seed_y": y, "walls": w, "geometry": p}
                          for x, y, w, p in found], crs=CRS)  # fmt: skip
    c = drop_nested(c)
    n_hollows = len(c)
    c = measure(c, rel, depth, tf)
    print(f"{len(s)} seeds, {len(found)} outlines, {n_hollows} hollows after dropping nested "
          f"ones, {n_hollows - len(c)} of them at a data gap")  # fmt: skip
    c["class"] = classify(c)
    c = c[c["class"].notna()].reset_index(drop=True)

    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(CRS).set_index("id").geometry
    rims = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    rims = rims[(rims.epoch == EPOCH) & rims.id.isin(pts.index)].set_index("id")
    c["mapped_id"] = match_mapped(c, rims, pts)
    for name in CLASSES:
        k = c[c["class"] == name]
        print(f"{name}: {len(k)} candidates, {k.mapped_id.notna().sum()} on a mapped doline, "
              f"{k.mapped_id.isna().sum()} not")  # fmt: skip
    caught = set(c.mapped_id.dropna())
    cases = gpd.read_file(REVIEW / f"rim_vs_lidar_{DATE}.gpkg", layer="rims").set_index("id").case
    missed = cases[cases.index.isin(rims.index) & ~cases.index.isin(caught)]
    print(f"mapped dolines caught: {len(caught)}/{len(rims)} "
          f"(deutlich {c.mapped_id[c['class'] == 'deutlich'].nunique()}); "
          f"missed by LiDAR case: {missed.value_counts().to_dict()}")  # fmt: skip

    cols = ["class", "depth_m", "walls", "roundness", "area_m2", "closed_m", "mapped_id"]
    out = c[cols + ["seed_x", "seed_y", "geometry"]].round(2)
    REVIEW.mkdir(parents=True, exist_ok=True)
    out.to_file(OUT, layer="candidates", driver="GPKG")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
