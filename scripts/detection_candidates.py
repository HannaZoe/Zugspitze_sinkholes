"""Stage 1 of the RQ1 detection model: every hollow as a candidate, UAV or public terrain.

The same candidate generator as doline_candidates.py (residual-relief h-minima
seeds, rim rule of master_thesis.rims, nested outlines dropped, outlines at a
data gap dropped), but without the class filter: all hollows are kept, the
model in detection_model.py ranks them. Run once per terrain source:

    uv run python scripts/detection_candidates.py uav     # Aug 2025 Terra LiDAR DSM
    uv run python scripts/detection_candidates.py public  # Bavarian DGM1 (1 m)
    uv run python scripts/detection_candidates.py lidar_1m  # resolution sweep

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
import rasterio
from affine import Affine
from rasterio.warp import Resampling, reproject
from shapely.geometry import Point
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


def main(source: str) -> None:
    dsm, depth_path = SOURCES[source]
    OUT.mkdir(parents=True, exist_ok=True)
    if source in SWEEP and not dsm.exists():
        coarsened_dsm(SWEEP[source], dsm)
    if not depth_path.exists():
        sink_depth_raster(dsm, depth_path)
    with rasterio.open(dsm) as src:
        z = src.read(1, masked=True).astype("float32").filled(np.nan)
        tf = src.transform
    rel = dc.residual_relief(z)
    del z
    s = dc.seeds(rel, tf)
    del rel  # free memory before the workers start
    with ProcessPoolExecutor(WORKERS) as ex:
        parts = ex.map(outline_chunk, [(dsm, depth_path, s[i::WORKERS]) for i in range(WORKERS)])
        found = [r for part in parts for r in part]
    c = gpd.GeoDataFrame([{"seed_x": x, "seed_y": y, "walls": w, "geometry": p}
                          for x, y, w, p in found], crs=CRS)  # fmt: skip
    c = dc.drop_nested(c)
    n_hollows = len(c)
    with rasterio.open(dsm) as src:
        rel = dc.residual_relief(src.read(1, masked=True).astype("float32").filled(np.nan))
    with rasterio.open(depth_path) as src:
        depth = src.read(1, masked=True).astype("float32").filled(0.0)
    c = dc.measure(c, rel, depth, tf)
    print(f"{source}: {len(s)} seeds, {len(found)} outlines, {n_hollows} hollows, "
          f"{n_hollows - len(c)} dropped at a data gap -> {len(c)} candidates")  # fmt: skip

    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(CRS).set_index("id").geometry
    rims = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    rims = rims[(rims.epoch == EPOCH) & (rims.sub_pit != "yes") & rims.id.isin(pts.index)]
    rims = rims.set_index("id")
    c["mapped_id"] = dc.match_mapped(c, rims, pts)
    print(f"  candidates on a mapped doline: {c.mapped_id.notna().sum()}, "
          f"dolines caught: {c.mapped_id.nunique()}/{len(rims)}")  # fmt: skip
    cols = ["walls", "depth_m", "closed_m", "roundness", "area_m2", "mapped_id"]
    c[cols + ["seed_x", "seed_y", "geometry"]].round(3).to_file(
        OUT / f"candidates_{source}.gpkg", layer="candidates", driver="GPKG"
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "uav")
