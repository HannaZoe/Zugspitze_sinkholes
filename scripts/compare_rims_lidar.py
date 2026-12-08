"""Hand-drawn Aug 2025 rims vs closed depressions of the Aug 2025 LiDAR DSM.

Basis for the outline concept: per doline, how the morphological rim (break
of slope, drawn by hand) relates to the closed depression (spill level, from
sink-filling the DSM, scripts/make_depressions.py), plus closed depressions
that no rim covers (possible misses).

Per rim: closed_frac (share of the rim area inside the 0.1 m spill outline),
max depth and volume below spill level inside the rim, the best-overlapping
0.1 m outline (IoU, share of it outside the rim), and the DSM relief between
the lowest point of the rim line and the lowest point inside ("rim depth",
defined for open dolines too). Case:
  open    no closed depression inside the rim (closed_frac < 5 %)
  basin   rim sits in a much larger closed depression (> 2x rim, > 50 % outside)
  agree   IoU >= 0.5
  smaller closed part covers < 50 % of the rim (slope, low lip, partly open)
  partial anything else
Candidates: 0.1 m outlines >= 0.3 m deep and >= 2 m2, more than 1 m from any rim.

EPSG:32632, 20 cm grid. Output: Master_Thesis/data/processed/review/
rim_vs_lidar_20250820.gpkg (layers rims, candidates).
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask

from master_thesis.paths import INTERIM, MANUAL, PROCESSED

CRS = "EPSG:32632"
EPOCH, DATE = "2025-08-20", "20250820"
DEPTH = PROCESSED / "depressions" / f"{DATE}_depth.tif"
DSM = INTERIM / "coregistered_20cm" / f"{DATE}_terra_ppk_lidar_dsm.tif"
OUT = PROCESSED / "review" / f"rim_vs_lidar_{DATE}.gpkg"
CAND_DEPTH, CAND_AREA = 0.3, 2.0


def zonal(src, geom) -> np.ndarray:
    arr, _ = mask(src, [geom], crop=True, filled=False)
    return arr[0].compressed()


def rim_line_min(src, geom, step: float = 0.2) -> float:
    line = geom.exterior
    pts = [line.interpolate(d) for d in np.arange(0, line.length, step)]
    z = np.array([v[0] for v in src.sample([(p.x, p.y) for p in pts])], dtype=float)
    z = z[z != src.nodata]
    return float(z.min()) if z.size else np.nan


def case(r) -> str:
    if r.closed_frac < 0.05:
        return "open"
    if r.dep_outside > 0.5 and r.dep_area > 2 * r.area_m2:
        return "basin"
    if r.iou >= 0.5:
        return "agree"
    return "smaller" if r.closed_frac < 0.5 else "partial"


def main() -> None:
    rims = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    rims = rims[rims.epoch == EPOCH][["id", "multi", "type", "confidence", "geometry"]].copy()
    dep = gpd.read_file(PROCESSED / "depressions" / "depressions.gpkg", layer=DATE).to_crs(CRS)
    d01 = dep[dep.level_m == 0.1].reset_index(drop=True)
    px = 0.2 * 0.2
    rows = []
    with rasterio.open(DEPTH) as ds, rasterio.open(DSM) as zs:
        for r in rims.itertuples():
            g = r.geometry
            depth = zonal(ds, g)
            z = zonal(zs, g)
            hits = d01[d01.intersects(g)]
            if len(hits):
                inter = hits.intersection(g).area
                best = hits.geometry[inter.idxmax()]
                iou = inter.max() / best.union(g).area
                outside = best.difference(g).area / best.area
                dep_area = best.area
            else:
                iou = outside = dep_area = 0.0
            rows.append({
                "id": r.id, "area_m2": g.area,
                "closed_frac": float((depth >= 0.1).mean()) if depth.size else 0.0,
                "max_depth_m": float(depth.max()) if depth.size else 0.0,
                "volume_m3": float(depth[depth > 0].sum() * px),
                "rim_depth_m": rim_line_min(zs, g) - float(z.min()) if z.size else np.nan,
                "iou": iou, "dep_outside": outside, "dep_area": dep_area,
            })  # fmt: skip
    m = rims.merge(pd.DataFrame(rows), on="id")
    m["case"] = m.apply(case, axis=1)
    m = m.round(3)

    covered = rims.geometry.buffer(1.0).union_all()
    cand = d01[(d01.max_depth_m >= CAND_DEPTH) & (d01.area_m2 >= CAND_AREA)
               & ~d01.intersects(covered)].copy()  # fmt: skip
    cand["circularity"] = (4 * np.pi * cand.area / cand.length**2).round(2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    m.to_file(OUT, layer="rims", driver="GPKG")
    cand.to_file(OUT, layer="candidates", driver="GPKG")

    print(f"{len(m)} rims: {m.case.value_counts().to_dict()}")
    print(m.groupby("case")[["area_m2", "closed_frac", "iou", "max_depth_m", "rim_depth_m"]]
          .median().round(2).to_string())  # fmt: skip
    print("case x multi:", pd.crosstab(m.case, m.multi).to_dict())
    print("case x confidence:", pd.crosstab(m.case, m.confidence).to_dict())
    print(f"{len(cand)} candidate depressions without a rim (>= {CAND_DEPTH} m, "
          f">= {CAND_AREA} m2); depth median {cand.max_depth_m.median():.2f} m, "
          f"area median {cand.area_m2.median():.1f} m2, circularity median "
          f"{cand.circularity.median():.2f}")  # fmt: skip
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
