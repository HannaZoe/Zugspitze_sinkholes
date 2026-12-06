"""100 m helper grid for the systematic doline search (Aug 2025 reference epoch).

Cells cover the valid area of the Aug 2025 LiDAR DSM, aligned to round 100 m
coordinates. They are numbered in strips, north to south, snaking west-east /
east-west, so working through them in order covers everything once. `done`
(0/1) is ticked off in QGIS. Never overwrites an existing grid (it holds the
ticks). EPSG:32632. Output: Master_Thesis/data/manual/mapping_grid.gpkg.
"""

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from shapely.geometry import box

from master_thesis.paths import INTERIM, MANUAL

CELL = 100.0  # m
MIN_COVER = 0.05  # keep cells with at least 5 % valid DSM
DSM = INTERIM / "coregistered_20cm" / "20250820_terra_ppk_lidar_dsm.tif"
OUT = MANUAL / "mapping_grid.gpkg"


def main() -> None:
    if OUT.exists():
        print(f"{OUT} exists, left untouched (it holds the ticks)")
        return
    with rasterio.open(DSM) as src:
        f = 50  # 20 cm -> 10 m is plenty for a coverage mask
        shape = (src.height // f, src.width // f)
        valid = src.read_masks(1, out_shape=shape, resampling=Resampling.average) > 0
        tf = src.transform * src.transform.scale(src.width / shape[1], src.height / shape[0])
        left, bottom, right, top = src.bounds
    x0, y1 = np.floor(left / CELL) * CELL, np.ceil(top / CELL) * CELL
    xs = np.arange(x0, right, CELL)
    ys = np.arange(y1, bottom, -CELL)
    rows, cells = [], []
    for r, y in enumerate(ys):
        cols = xs if r % 2 == 0 else xs[::-1]  # snake
        for x in cols:
            c0, r0 = ~tf * (x, y)
            c1, r1 = ~tf * (x + CELL, y - CELL)
            sub = valid[max(int(r0), 0) : max(int(r1), 0), max(int(c0), 0) : max(int(c1), 0)]
            if sub.size and sub.mean() >= MIN_COVER:
                cells.append(box(x, y - CELL, x + CELL, y))
                rows.append(r)
    grid = gpd.GeoDataFrame(
        {"cell": np.arange(1, len(cells) + 1), "strip": np.array(rows) + 1, "done": 0},
        geometry=cells,
        crs="EPSG:32632",
    )
    grid.to_file(OUT, layer="grid", driver="GPKG")
    print(f"wrote {OUT}: {len(grid)} cells in {grid.strip.nunique()} strips")


if __name__ == "__main__":
    main()
