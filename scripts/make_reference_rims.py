"""LiDAR-only reference outline for every doline point, per LiDAR epoch (viewing aid).

For each point of the inventory (data/manual/sinkhole_points.gpkg) the closed
depression around it from that epoch's sink-filled LiDAR DSM
(scripts/make_depressions.py), picked with master_thesis.doline_detection.
depression_at: the 0.1 m outline, stepping down to 0.3 / 1.0 m if the 0.1 m
outline is a whole basin (> 30 m). Not a mapping input and not edited: it shows
where the topography closes, to compare with the hand-drawn rim.

Caveats: the outline follows the spill level, so on a slope or with a low
saddle it sits inside the morphological rim (break of slope); snow in the
dolines (Jun 2025, partly Oct 2024) fills them and shrinks or hides the
outline. Points without a depression within 2 m are reported.

EPSG:32632. Output: Master_Thesis/data/processed/reference_rims_lidar.gpkg,
one layer per epoch (id, level_m, depth_m, diam_m, n_subpits).
"""

import geopandas as gpd

from master_thesis.doline_detection import depression_at
from master_thesis.paths import MANUAL, PROCESSED

CRS = "EPSG:32632"
EPOCHS = ["20250820", "20241025", "20250604"]
DEPR = PROCESSED / "depressions" / "depressions.gpkg"
OUT = PROCESSED / "reference_rims_lidar.gpkg"


def main() -> None:
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(CRS)
    for epoch in EPOCHS:
        dep = gpd.read_file(DEPR, layer=epoch).to_crs(CRS)
        rows, missing = [], []
        for pid, pt in zip(pts.id.astype(int), pts.geometry, strict=True):
            hit = depression_at(pt, dep)
            if hit is None:
                missing.append(pid)
                continue
            geom, depth, diam, n_sub = hit
            level = float(dep.loc[dep.geometry.geom_equals(geom), "level_m"].iloc[0])
            rows.append({"id": pid, "level_m": level, "depth_m": round(depth, 2),
                         "diam_m": round(diam, 1), "n_subpits": n_sub,
                         "geometry": geom})  # fmt: skip
        out = gpd.GeoDataFrame(rows, crs=CRS)
        out.to_file(OUT, layer=epoch, driver="GPKG")
        print(f"{epoch}: {len(out)} of {len(pts)} points with a depression; "
              f"none within 2 m: {missing}")  # fmt: skip


if __name__ == "__main__":
    main()
