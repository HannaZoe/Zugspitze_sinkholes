"""Link the Aug 2025 re-mapping: rim ids from points, missing points, openings.

The re-mapping (Dec 2026, LiDAR hillshade + RGB ortho) was drawn with rims in
a layer whose id default looked for points in an empty layer, so every rim
came out without an id. This script links them and fills the gaps. EPSG:32632.

Ids of dolines that Hanna deleted and re-placed under a new id are set back to
the first-round id (RESTORE_IDS), so they stay linked to the other epochs.

Rules (one point per doline; a rim belongs to the point it contains):
- a rim noted "part of a multi" is a sub-pit: it takes the id of the multi
  rim it lies in, and gets `sub_pit` = yes;
- every other rim takes the id of the point whose smallest containing rim it
  is (dolines nested inside a multi rim keep their own rim);
- a rim without a point gets a new point at its lowest DSM cell (next free id,
  existence confidence 1: in the Dec 2026 mapping all such rims had field
  doline points at them, checked visually);
- point `multi` / `water_filled` follow the rim (the rim is the later edit);
- a multi rim without confidence gets 3 (all multi rims are 3);
- `source` is "UAV RGB + LiDAR hillshade" where the Aug 2025 ortho covers the
  feature, "LiDAR hillshade" where it does not;
- openings take the id of the smallest rim containing them; an opening outside
  every rim (in practice: crossing its edge) takes the nearest rim's id and the
  note "crosses rim edge".

    uv run python scripts/link_remap_ids.py POINTS RIMS OPENINGS OUT_DIR
"""

import argparse
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.errors import NodataShadowWarning
from rasterio.mask import mask

from master_thesis.paths import INTERIM

CRS = "EPSG:32632"
DSM = INTERIM / "coregistered_20cm" / "20250820_terra_ppk_lidar_dsm.tif"
ORTHO = INTERIM / "coregistered_20cm" / "20250820_terra_ppk_rgb_om.tif"
BOTH, LIDAR = "UAV RGB + LiDAR hillshade", "LiDAR hillshade"
SUB_NOTE = "part of a multi"
EPOCH, YEAR = "2025-08-20", 2025
ADDED = "point added from rim; existence confirmed by field doline point(s)"
# same doline as in the first round, re-placed under a new id: give the old id back
RESTORE_IDS = {215: 94}
warnings.filterwarnings("ignore", category=NodataShadowWarning)  # ortho: nodata + alpha


def ortho_cover(geom, src) -> float:
    """Fraction of a geometry (buffered to >= 1 m2) with valid ortho data."""
    g = geom if geom.area >= 1 else geom.buffer(0.6)
    valid, _ = mask(src, [g], indexes=1, filled=False, crop=True)
    return float((~valid.mask).mean()) if valid.size else 0.0


def lowest_cell(geom, src):
    z, tf = mask(src, [geom], indexes=1, filled=False, crop=True)
    r, c = np.unravel_index(np.ma.argmin(z), z.shape)
    return gpd.points_from_xy(*rasterio.transform.xy(tf, [r], [c]))[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    for a in ("points", "rims", "openings", "out_dir"):
        ap.add_argument(a, type=Path)
    a = ap.parse_args()
    pts = gpd.read_file(a.points).to_crs(CRS)
    rims = gpd.read_file(a.rims).to_crs(CRS).reset_index(drop=True)
    ops = gpd.read_file(a.openings).to_crs(CRS)
    pts["id"] = pts.id.replace(RESTORE_IDS)
    rims["area"] = rims.area
    rims["sub_pit"] = np.where(rims.notes.fillna("").str.strip() == SUB_NOTE, "yes", "no")
    main_rims = rims[rims.sub_pit == "no"]

    # own rim of each point = smallest non-sub rim containing it
    j = gpd.sjoin(pts[["id", "geometry"]], main_rims[["area", "geometry"]], predicate="within")
    own = j.sort_values("area").groupby("id").index_right.first()
    clash = own[own.duplicated(keep=False)]
    if len(clash):
        raise SystemExit(f"several points own the same rim: {clash.to_dict()}")
    rims["id"] = pd.Series(own.index, index=own.values).reindex(rims.index)

    # sub-pits: id of the multi rim they lie in (largest overlap)
    for i in rims.index[rims.sub_pit == "yes"]:
        multi = main_rims[main_rims.multi == "yes"]
        ov = multi.intersection(rims.geometry[i]).area
        rims.loc[i, "id"] = rims.id[ov.idxmax()]
    print("sub-pits:", rims.loc[rims.sub_pit == "yes", "id"].tolist())

    # rims without a point: new point at the lowest DSM cell
    new = []
    next_id = int(pts.id.max()) + 1
    with rasterio.open(DSM) as dsm:
        for i in rims.index[rims.id.isna()]:
            rims.loc[i, "id"] = next_id
            new.append({"id": next_id, "geometry": lowest_cell(rims.geometry[i], dsm)})
            next_id += 1
    if new:
        add = gpd.GeoDataFrame(new, crs=CRS)
        add = add.assign(epoch=EPOCH, year=YEAR, type="no cave", notes=ADDED, confidence=1)
        pts = pd.concat([pts, add], ignore_index=True)
        print("new points:", add.id.tolist())
    rims["id"] = rims.id.astype(int)

    no_rim = sorted(set(pts.id) - set(rims.id))
    print("points without a rim:", no_rim)

    # sync point attributes from the rim, fill missing values
    main_by_id = rims[rims.sub_pit == "no"].set_index("id")
    has = pts.id.isin(main_by_id.index)
    for col in ("multi", "water_filled"):
        pts.loc[has, col] = pts.loc[has, "id"].map(main_by_id[col]).values
    pts["water_filled"] = pts.water_filled.fillna("no")
    pts["multi"] = pts.multi.fillna("no")
    fill = rims.confidence.isna() & (rims.multi == "yes")
    print("multi rims given confidence 3:", rims.loc[fill, "id"].tolist())
    rims.loc[fill, "confidence"] = 3
    pts["confidence"] = pts.confidence.astype("Int64")
    rims["confidence"] = rims.confidence.astype("Int64")

    with rasterio.open(ORTHO) as om:

        def src(g) -> str:
            return BOTH if ortho_cover(g, om) >= 0.5 else LIDAR

        rims["source"] = rims.geometry.map(src)
        pts["source"] = pts.geometry.buffer(0.3).map(src)
    print("rim sources:", rims.source.value_counts().to_dict())
    print("point sources:", pts.source.value_counts().to_dict())

    # openings: id of the smallest rim containing them
    if len(ops):
        jo = gpd.sjoin(ops.reset_index(), rims[["id", "area", "geometry"]], predicate="within")
        jo = jo.sort_values("area").groupby("index").first()
        ops["id"] = jo.id_right.reindex(ops.index)
        out = ops.id.isna()
        if out.any():
            near = gpd.sjoin_nearest(ops[out], rims[["id", "geometry"]], distance_col="d")
            near = near[~near.index.duplicated()]
            print("openings not within a rim (id, m):", near[["id_right", "d"]].values.tolist())
            ops.loc[out, "id"] = near.id_right
            ops.loc[out, "notes"] = "crosses rim edge"
        ops["id"] = ops.id.astype(int)
        ops["source"] = BOTH

    rims = rims.drop(columns="area").sort_values(["id", "sub_pit"])
    pts = pts.sort_values("id")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    pts.to_file(a.out_dir / "sinkhole_points.gpkg", layer="sinkhole_points", driver="GPKG")
    rims.to_file(a.out_dir / "sinkhole_polygons.gpkg", layer="sinkholes", driver="GPKG")
    ops.to_file(a.out_dir / "sinkhole_openings.gpkg", layer="openings", driver="GPKG")
    print(f"written: {len(pts)} points, {len(rims)} rims, {len(ops)} openings")


if __name__ == "__main__":
    main()
