"""Stage 1 of the RQ1 detection model: every hollow as a candidate, UAV or public terrain.

The same candidate generator as doline_candidates.py (residual-relief h-minima
seeds, rim rule of master_thesis.rims, nested outlines dropped, outlines at a
data gap dropped), but without the class filter: all hollows are kept, the
model in detection_model.py ranks them. Run once per terrain source:

    uv run python scripts/detection_candidates.py uav     # Aug 2025 Terra LiDAR DSM
    uv run python scripts/detection_candidates.py public  # Bavarian DGM1 (1 m)
    uv run python scripts/detection_candidates.py lidar_1m  # resolution sweep
    uv run python scripts/detection_candidates.py uav --v2  # version 2

Version 2 (--v2, 2026-12-21, from the failure analysis):
- a second seed type for hollows without closure (open dolines): minima of a
  bowl filter (Gaussian 0.3 m minus Gaussian 2 m of the DSM) at least BOWL_H
  deep, outside the hollows the h-minima seeds already give
- nested hollows are kept (a pit inside a doline is a candidate of its own);
  only near-identical outlines (IoU >= DUP_IOU) are merged
- matching: as before (IoU >= 0.25 or holding the point), or the candidate lies
  to >= PART_SHARE inside a mapped rim (a part of the doline, e.g. its pit);
  the old match is kept as mapped_id_v1
Output: candidates_<source>_v2.gpkg (also seed_type).

Version 3 (--v3, 2026-12-23, from the dolines that v2 does not reach): the v2
candidates plus the closed-depression hierarchy (level-set idea after Wu et al.
2019): the areas with sink-fill depth >= t at the levels LEVELS, each connected
area an outline (holes filled, LEVEL_AREA m2). A compound hollow splits into its
sub-basins as t rises, and a shaft gets the outline of its closed part, where
the rim rule stopped at a ledge or ran on into the next hollow. walls of a level
outline: rays with a rim (rim rule) from its lowest point. Outlines nearly
identical to a v2 candidate (IoU >= DUP_IOU) are dropped. seed_type "level".
Output: candidates_<source>_v3.gpkg.

Re-matching (--rematch, 2026-12-23): after the inventory changes, the stored
candidates are matched to the current rims again; the hollows themselves do not
depend on the labels, so they are not regenerated (e.g. ... uav --v2 --rematch).

Resolution sweep (lidar_0.5m, lidar_1m, lidar_2m): the LiDAR DSM block-averaged
to that cell size and bilinearly resampled back to the 20 cm grid, the same way
the DGM1 reached it. Same sensor and date as "uav", same cell size as "public":
the sweep separates the effect of resolution from sensor, date and processing.

Both on the common 20 cm grid (EPSG:32632; the DGM1 is the co-registered,
bilinearly resampled copy in interim/coregistered_20cm), so the public run uses
exactly the same code and parameters; it only sees what a 1 m DEM can show.
For the DGM1 the sink-fill depth is computed here (as make_depressions.py).

Output: Master_Thesis/data/processed/detection/candidates_<source>.gpkg (layer
candidates: walls, depth_m, closed_m, roundness, area_m2, mapped_id = id of
the mapped Aug 2025 doline it matches, IoU >= 0.25 or holding its point).
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from affine import Affine
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds
from scipy import ndimage
from shapely.geometry import Point, Polygon
from skimage.morphology import reconstruction

from master_thesis.paths import INTERIM, MANUAL, PROCESSED
from master_thesis.rims import HALF_M, auto_rim, read_window

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import doline_candidates as dc  # noqa: E402

CRS = "EPSG:32632"
EPOCH = "2025-08-20"
GRID = INTERIM / "coregistered_20cm"
OUT = PROCESSED / "detection"
SOURCES = {
    "uav": (
        GRID / "20250820_terra_ppk_lidar_dsm.tif",
        PROCESSED / "depressions" / "20250820_depth.tif",
    ),
    "public": (GRID / "bavaria_dgm1.tif", OUT / "dgm1_depth.tif"),
}
SWEEP = {"lidar_0.5m": 0.5, "lidar_1m": 1.0, "lidar_2m": 2.0}  # m, cell size
for _k in SWEEP:
    SOURCES[_k] = (OUT / f"{_k}_dsm.tif", OUT / f"{_k}_depth.tif")
BOWL_SIGMAS = (0.3, 2.0)  # m
BOWL_H = 0.2  # m, minimum depth of a bowl seed below its 2 m surroundings
BOWL_SPACING = 2.2  # m, window of the minimum filter
DUP_IOU = 0.8
LEVELS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)  # m, sink-fill depth
LEVEL_AREA = (0.3, 3000.0)  # m2, outlines kept
PART_SHARE = 0.8
WORKERS = int(__import__("os").environ.get("DET_WORKERS", 10))


def sink_depth_raster(dsm, out) -> None:
    """Closed-depression depth (filled - surface), frame and nodata drain."""
    with rasterio.open(dsm) as src:
        z = src.read(1, masked=True).astype("float32").filled(np.nan)
        prof = src.profile
    valid = np.isfinite(z)
    outlet = ~valid
    outlet[[0, -1], :] = outlet[:, [0, -1]] = True
    surface = np.where(valid, z, np.nanmin(z) - 1).astype("float64")
    del z
    seed = np.where(outlet, surface, surface.max())
    filled = reconstruction(seed, surface, method="erosion")
    d = np.where(valid, filled - surface, -9999.0).astype("float32")
    prof.update(dtype="float32", nodata=-9999.0, compress="deflate", predictor=3)
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(d, 1)


def coarsened_dsm(cell: float, out) -> None:
    """LiDAR DSM averaged to `cell` m, then bilinear back onto the 20 cm grid."""
    with rasterio.open(SOURCES["uav"][0]) as src:
        z = src.read(1, masked=True).astype("float32").filled(np.nan)
        prof, tf, crs = src.profile, src.transform, src.crs
    k = cell / tf.a
    shp = (int(np.ceil(z.shape[0] / k)), int(np.ceil(z.shape[1] / k)))
    ctf = tf * Affine.scale(k)
    zc = np.full(shp, np.nan, "float32")
    reproject(z, zc, src_transform=tf, src_crs=crs, dst_transform=ctf, dst_crs=crs,
              src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.average)  # fmt: skip
    back = np.full(z.shape, np.nan, "float32")
    reproject(zc, back, src_transform=ctf, src_crs=crs, dst_transform=tf, dst_crs=crs,
              src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)  # fmt: skip
    back[~np.isfinite(z)] = np.nan  # no data where the original had none
    prof.update(dtype="float32", nodata=np.nan, compress="deflate", predictor=3)
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(back, 1)


def outline_chunk(args) -> list[tuple]:
    dsm, depth, chunk = args
    out = []
    with rasterio.open(dsm) as zs, rasterio.open(depth) as ds:
        for x, y in chunk:
            z, tf = read_window(zs, x, y, HALF_M)
            d, _ = read_window(ds, x, y, HALF_M)
            try:
                poly, _, walls, _ = auto_rim(z, d, tf, Point(x, y))
            except ValueError:  # window without valid centre pixels (frame, data gap)
                continue
            if poly is not None and not poly.is_empty:
                out.append((x, y, walls, poly))
    return out


def bowl_seeds(z: np.ndarray, tf, res: float = 0.2) -> list[tuple[float, float]]:
    """Minima of a bowl filter: concave hollows whether or not they are closed."""
    valid = np.isfinite(z)
    zf = np.where(valid, z, np.nanmedian(z)).astype("float32")
    bowl = ndimage.gaussian_filter(zf, BOWL_SIGMAS[0] / res)
    bowl -= ndimage.gaussian_filter(zf, BOWL_SIGMAS[1] / res)
    del zf
    m = (bowl == ndimage.minimum_filter(bowl, size=int(round(BOWL_SPACING / res)))) & valid
    m &= bowl < -BOWL_H
    lab, n = ndimage.label(m, np.ones((3, 3)))
    rows, cols = np.array(ndimage.minimum_position(bowl, lab, np.arange(1, n + 1))).T
    return list(zip(*rasterio.transform.xy(tf, rows, cols), strict=True))


def drop_duplicates(c: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Largest first; an outline nearly identical to a kept one (IoU >= DUP_IOU) goes."""
    c = c.assign(area_m2=c.area).sort_values("area_m2", ascending=False).reset_index(drop=True)
    pairs = gpd.sjoin(c[["geometry"]], c[["geometry"]], predicate="intersects")
    pairs = pairs[pairs.index < pairs.index_right]
    drop = set()
    for a, b in sorted(zip(pairs.index, pairs.index_right, strict=True)):
        if a in drop or b in drop:
            continue
        ga, gb = c.geometry[a], c.geometry[b]
        if ga.intersection(gb).area >= DUP_IOU * ga.union(gb).area:
            drop.add(b)
    return c.drop(index=list(drop)).reset_index(drop=True)


def match_v2(c: gpd.GeoDataFrame, rims: gpd.GeoDataFrame, pts) -> pd.Series:
    """Old match, else the rim that holds >= PART_SHARE of the candidate."""
    m = dc.match_mapped(c, rims, pts).astype("Int64")
    for i in np.flatnonzero(m.isna().to_numpy()):
        g = c.geometry.iloc[i]
        near = rims.geometry[rims.intersects(g)]
        if len(near):
            share = near.intersection(g).area / g.area
            if share.max() >= PART_SHARE:
                m.iloc[i] = share.idxmax()
    return m


def main(source: str, v2: bool = False) -> None:
    dsm, depth_path = SOURCES[source]
    OUT.mkdir(parents=True, exist_ok=True)
    if source in SWEEP and not dsm.exists():
        coarsened_dsm(SWEEP[source], dsm)
    if not depth_path.exists():
        sink_depth_raster(dsm, depth_path)
    with rasterio.open(dsm) as src:
        z = src.read(1, masked=True).astype("float32").filled(np.nan)
        tf = src.transform
    b = bowl_seeds(z, tf) if v2 else []
    rel = dc.residual_relief(z)
    del z
    s = dc.seeds(rel, tf)
    del rel  # free memory before the workers start
    kind = ["hminima"] * len(s) + ["bowl"] * len(b)
    s = s + b
    tagged = [(x, y) for x, y in s]
    seed_kind = dict(zip(tagged, kind, strict=True))
    with ProcessPoolExecutor(WORKERS) as ex:
        parts = ex.map(outline_chunk, [(dsm, depth_path, s[i::WORKERS]) for i in range(WORKERS)])
        found = [r for part in parts for r in part]
    c = gpd.GeoDataFrame([{"seed_x": x, "seed_y": y, "walls": w, "geometry": p}
                          for x, y, w, p in found], crs=CRS)  # fmt: skip
    c["seed_type"] = [seed_kind.get((x, y), "hminima") for x, y in zip(c.seed_x, c.seed_y,
                                                                       strict=True)]  # fmt: skip
    c = drop_duplicates(c) if v2 else dc.drop_nested(c)
    n_hollows = len(c)
    with rasterio.open(dsm) as src:
        rel = dc.residual_relief(src.read(1, masked=True).astype("float32").filled(np.nan))
    with rasterio.open(depth_path) as src:
        depth = src.read(1, masked=True).astype("float32").filled(0.0)
    c = dc.measure(c, rel, depth, tf)
    print(f"{source}: {len(s)} seeds, {len(found)} outlines, {n_hollows} hollows, "
          f"{n_hollows - len(c)} dropped at a data gap -> {len(c)} candidates")  # fmt: skip

    write(match_all(c, v2), source, v2)


def out_path(source: str, v2: bool | str):
    suffix = {False: "", True: "_v2"}.get(v2, f"_{v2}")
    return OUT / f"candidates_{source}{suffix}.gpkg"


def level_outlines(depth_path) -> gpd.GeoDataFrame:
    """Connected areas of sink-fill depth >= t for each t in LEVELS, holes filled."""
    with rasterio.open(depth_path) as src:
        d = src.read(1, masked=True).astype("float32").filled(0.0)
        tf = src.transform
    rows = []
    for t in LEVELS:
        lab, n = ndimage.label(d >= t, np.ones((3, 3)))
        area = ndimage.sum(lab > 0, lab, np.arange(1, n + 1)) * abs(tf.a * tf.e)
        keep = np.zeros(n + 1, bool)
        keep[1:] = (area >= LEVEL_AREA[0]) & (area <= LEVEL_AREA[1])
        for g, _ in rasterio.features.shapes(lab.astype("int32"), mask=keep[lab], transform=tf):
            rows.append({"level": t, "geometry": Polygon(g["coordinates"][0])})
    return gpd.GeoDataFrame(rows, crs=CRS)


def lowest_points(c: gpd.GeoDataFrame, dsm) -> list[tuple[float, float]]:
    out = []
    with rasterio.open(dsm) as src:
        for g in c.geometry:
            w = from_bounds(*g.bounds, src.transform).round_offsets().round_lengths()
            z = src.read(1, window=w, masked=True).astype("float32").filled(np.nan)
            wt = src.window_transform(w)
            ins = ~geometry_mask([g], z.shape, wt, all_touched=True) & np.isfinite(z)
            if not ins.any():
                out.append((g.centroid.x, g.centroid.y))
                continue
            r, col = np.unravel_index(np.argmin(np.where(ins, z, np.inf)), z.shape)
            out.append(wt * (col + 0.5, r + 0.5))
    return out


def walls_chunk(args) -> list[int]:
    dsm, depth, chunk = args
    out = []
    with rasterio.open(dsm) as zs, rasterio.open(depth) as ds:
        for x, y in chunk:
            z, tf = read_window(zs, x, y, HALF_M)
            d, _ = read_window(ds, x, y, HALF_M)
            try:
                out.append(int(auto_rim(z, d, tf, Point(x, y))[2]))
            except ValueError:
                out.append(0)
    return out


def v3(source: str) -> None:
    """v2 candidates plus the outlines of the closed-depression hierarchy."""
    dsm, depth_path = SOURCES[source]
    c2 = gpd.read_file(out_path(source, True), layer="candidates")
    lv = level_outlines(depth_path)
    n_lv = len(lv)
    # drop level outlines nearly identical to a v2 candidate or to a kept level outline
    j = gpd.sjoin(lv, c2[["geometry"]], predicate="intersects")
    a = lv.geometry.loc[j.index].to_numpy()
    b = c2.geometry.loc[j["index_right"]].to_numpy()
    iou = shapely.area(shapely.intersection(a, b)) / shapely.area(shapely.union(a, b))
    lv = lv.drop(index=np.unique(j.index[iou >= DUP_IOU])).reset_index(drop=True)
    lv = drop_duplicates(lv).reset_index(drop=True)
    seeds = lowest_points(lv, dsm)
    with ProcessPoolExecutor(WORKERS) as ex:
        idx = [list(range(i, len(seeds), WORKERS)) for i in range(WORKERS)]
        parts = list(ex.map(walls_chunk, [(dsm, depth_path, [seeds[k] for k in ix]) for ix in idx]))
    walls = np.zeros(len(seeds), int)
    for ix, w in zip(idx, parts, strict=True):
        walls[ix] = w
    lv = lv.assign(seed_x=[x for x, _ in seeds], seed_y=[y for _, y in seeds], walls=walls,
                   seed_type="level")  # fmt: skip
    with rasterio.open(dsm) as src:
        rel = dc.residual_relief(src.read(1, masked=True).astype("float32").filled(np.nan))
        tf = src.transform
    with rasterio.open(depth_path) as src:
        depth = src.read(1, masked=True).astype("float32").filled(0.0)
    lv = dc.measure(lv, rel, depth, tf)
    del rel, depth
    print(f"{source} v3: {n_lv} level outlines, {len(lv)} new after dropping duplicates "
          f"of v2 and each other -> {len(c2) + len(lv)} candidates")  # fmt: skip
    keep = ["walls", "depth_m", "closed_m", "roundness", "area_m2", "seed_type", "seed_x",
            "seed_y", "geometry"]  # fmt: skip
    c = pd.concat([c2[keep], lv[keep]], ignore_index=True)
    c = gpd.GeoDataFrame(c, geometry="geometry", crs=CRS)
    write(match_all(c, True), source, "v3")


def match_all(c: gpd.GeoDataFrame, v2: bool | str) -> gpd.GeoDataFrame:
    """mapped_id (and for v2 mapped_id_v1) from the current Aug 2025 inventory."""
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(CRS).set_index("id").geometry
    rims = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    rims = rims[(rims.epoch == EPOCH) & (rims.sub_pit != "yes") & rims.id.isin(pts.index)]
    rims = rims.set_index("id")
    if v2:
        c["mapped_id_v1"] = dc.match_mapped(c, rims, pts)
        c["mapped_id"] = match_v2(c, rims, pts)
        print(f"  v1 rule: {c.mapped_id_v1.nunique()} dolines caught; by seed type: "
              f"{c[c.mapped_id.notna()].seed_type.value_counts().to_dict()}")  # fmt: skip
    else:
        c["mapped_id"] = dc.match_mapped(c, rims, pts)
    print(f"  candidates on a mapped doline: {c.mapped_id.notna().sum()}, "
          f"dolines caught: {c.mapped_id.nunique()}/{len(rims)}")  # fmt: skip
    return c


def write(c: gpd.GeoDataFrame, source: str, v2: bool | str) -> None:
    cols = ["walls", "depth_m", "closed_m", "roundness", "area_m2", "mapped_id"]
    cols += ["mapped_id_v1", "seed_type"] if v2 else []
    c[cols + ["seed_x", "seed_y", "geometry"]].round(3).to_file(
        out_path(source, v2), layer="candidates", driver="GPKG"
    )


def rematch(source: str, v2: bool | str) -> None:
    c = gpd.read_file(out_path(source, v2), layer="candidates")
    before = c.mapped_id.nunique()
    c = match_all(c.drop(columns=["mapped_id", "mapped_id_v1"], errors="ignore"), v2)
    print(f"{source}{' v2' if v2 else ''}: {len(c)} candidates, dolines caught {before} -> "
          f"{c.mapped_id.nunique()}")  # fmt: skip
    write(c, source, v2)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src = args[0] if args else "uav"
    ver = "v3" if "--v3" in sys.argv else "--v2" in sys.argv
    if "--rematch" in sys.argv:
        rematch(src, ver)
    elif ver == "v3":
        v3(src)
    else:
        main(src, v2=ver)
