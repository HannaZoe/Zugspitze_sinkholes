"""Point-seeded doline outlines from the Aug 2025 LiDAR DSM (prototype).

The mapped points say where a doline is; the outline comes from fixed rules on
the DSM, so it is reproducible (and can later run on other LiDAR epochs).
Two outlines per point:

- **Rim (upper break of slope)**: the end of the inward-facing wall, as on the
  multidirectional hillshade (master_thesis.rims: radial slope angle, CUSUM
  change point, robust Fourier shape). The rim has to keep the mapped point
  inside, and it is clipped to the point's Voronoi cell (half-way to the next
  doline). rays_found < RIM_CLEAR: no clear rim on a third of the circle.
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
from scipy import ndimage
from shapely import voronoi_polygons
from shapely.geometry import MultiPoint, Point, shape

from master_thesis.paths import INTERIM, MANUAL, PROCESSED
from master_thesis.rims import (
    CENTRE_M,
    HALF_M,
    LEVEL_STEP,
    RIM_CLEAR,
    auto_rim,
    boundary_distance,
    read_window,
)

CRS = "EPSG:32632"
EPOCH, DATE = "2025-08-20", "20250820"
DSM = INTERIM / "coregistered_20cm" / f"{DATE}_terra_ppk_lidar_dsm.tif"
DEPTH = PROCESSED / "depressions" / f"{DATE}_depth.tif"
TRACINGS = MANUAL / "rim_tracings.gpkg"
REVIEW = PROCESSED / "review"
OUT = REVIEW / f"outline_prototype_{DATE}.gpkg"

PROTO_N = 4  # dolines per case in the default run
CALIBRATION = [5, 8, 65, 68, 100, 120, 177]  # first tracings, the rule was designed on them
DEV_EXPOSED = [103, 118, 138]  # validation dolines that shaped iteration-8 rules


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
