"""Empty copy of the doline mapping layers, for re-mapping Aug 2025 from the LiDAR.

Same files, layers and fields as the first mapping (sinkhole_points.gpkg,
sinkhole_polygons.gpkg, sinkhole_openings.gpkg; schemas copied as they are)
plus a fresh search grid (mapping_grid.gpkg, every cell done = 0), in
Master_Thesis/data/manual/lidar_remap/. With the structure unchanged, the
mapping scripts can later run on the new mapping by pointing them at that
folder. Never overwrites an existing file: once mapping has started, it holds
the new inventory. build_mapping_project.py adds the layers with the usual
forms (group "0 Neukartierung LiDAR (Aug 2025)"). EPSG:32632.

    uv run python scripts/make_lidar_remap.py
"""

import fiona
import geopandas as gpd

from master_thesis.paths import MANUAL

REMAP = MANUAL / "lidar_remap"
LAYERS = {
    "sinkhole_points.gpkg": "sinkhole_points",
    "sinkhole_polygons.gpkg": "sinkholes",
    "sinkhole_openings.gpkg": "openings",
}


def main() -> None:
    REMAP.mkdir(exist_ok=True)
    for name, layer in LAYERS.items():
        out = REMAP / name
        if out.exists():
            print(f"exists, left alone: {out}")
            continue
        with fiona.open(MANUAL / name, layer=layer) as src:
            schema, crs = src.schema, src.crs
        with fiona.open(out, "w", driver="GPKG", layer=layer, schema=schema, crs=crs):
            pass  # empty layer, same fields
        print(f"wrote {out} (layer {layer}, empty)")
    grid = REMAP / "mapping_grid.gpkg"
    if grid.exists():
        print(f"exists, left alone: {grid}")
    else:
        cells = gpd.read_file(MANUAL / "mapping_grid.gpkg", layer="grid").to_crs("EPSG:32632")
        cells.assign(done=0).to_file(grid, layer="grid", driver="GPKG")
        print(f"wrote {grid} ({len(cells)} cells, none done)")


if __name__ == "__main__":
    main()
