"""The study extent: the bounding box of the Aug 2025 campaign.

Every raster and vector layer is cut to this box so all datasets cover the
same area. It is the union of the Aug 2025 LiDAR DSM and RGB ortho extents
(EPSG:32632), snapped outward to the 20 cm common grid.
"""

import math
from pathlib import Path

import rasterio
from shapely.geometry import box

GRID_ORIGIN = (649510.6, 5253793.2)  # top-left of the common 20 cm grid
GRID_RES = 0.2


def reference_bounds(raw: Path) -> tuple[float, float, float, float]:
    """(left, bottom, right, top) of the Aug 2025 campaign on the 20 cm grid."""
    names = ["20250820_terra_ppk_lidar_dsm.tif", "20250820_terra_ppk_rgb_om.tif"]
    bounds = []
    for name in names:
        with rasterio.open(raw / "20250820" / name) as src:
            bounds.append(src.bounds)
    x0, y1 = GRID_ORIGIN

    def snap(v: float, origin: float, up: bool) -> float:
        n = (v - origin) / GRID_RES
        return round(origin + (math.ceil(n) if up else math.floor(n)) * GRID_RES, 2)

    return (
        snap(min(b.left for b in bounds), x0, up=False),
        snap(min(b.bottom for b in bounds), y1, up=False),
        snap(max(b.right for b in bounds), x0, up=True),
        snap(max(b.top for b in bounds), y1, up=True),
    )


def reference_box(raw: Path):
    """The extent as a shapely polygon (EPSG:32632)."""
    return box(*reference_bounds(raw))
