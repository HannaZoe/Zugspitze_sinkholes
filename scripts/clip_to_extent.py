"""Cut every derived raster and vector layer to the Aug 2025 campaign extent.

Run after any script that writes to interim/ or processed/ (resample,
coregistration, hillshades, uncertainty, change, depressions, glacial).
Rasters larger than the box are rewritten in place (same grid, same profile,
overviews rebuilt); vectors are clipped in place. raw/ is never touched: the
dGK25 vectors there get a clipped copy in processed/geology/. Manual mapping,
field data and the flight outlines (uav_footprints.gpkg) are deliberately left
whole. CRS: EPSG:32632 throughout.

    uv run python scripts/clip_to_extent.py [--dry-run]
"""

import argparse
import os
from pathlib import Path

import fiona
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds

from master_thesis.extent import reference_bounds, reference_box
from master_thesis.paths import INTERIM, PROCESSED, RAW

RASTER_DIRS = [
    INTERIM / "common_grid_20cm",
    INTERIM / "coregistered_20cm",
    INTERIM / "coregistered_20cm" / "hillshade",
    PROCESSED / "change_20cm",
    PROCESSED / "depressions",
    PROCESSED / "glacial",
    PROCESSED / "uncertainty_1m",
]
VECTORS = [
    PROCESSED / "depressions" / "depressions.gpkg",
    PROCESSED / "glacial" / "glacier_outlines.gpkg",
    PROCESSED / "mapping_review.gpkg",
]
RAW_VECTORS = {
    RAW / "dgk25" / "dgk25_vector.gpkg": PROCESSED / "geology" / "dgk25_vector.gpkg",
    RAW / "dgk25" / "faults_segments.gpkg": PROCESSED / "geology" / "faults_segments.gpkg",
}
TOL = 1e-6


def clip_raster(path: Path, bounds: tuple, dry: bool) -> str:
    with rasterio.open(path) as src:
        win = from_bounds(*bounds, transform=src.transform)
        win = win.round_offsets(op="floor").round_lengths(op="ceil")
        win = win.intersection(Window(0, 0, src.width, src.height))
        if (
            win.col_off == 0
            and win.row_off == 0
            and (win.width, win.height)
            == (
                src.width,
                src.height,
            )
        ):
            return "fits"
        if dry:
            return f"{src.width}x{src.height} -> {win.width}x{win.height}"
        profile = src.profile | {
            "width": win.width,
            "height": win.height,
            "transform": src.window_transform(win),
        }
        if profile.get("tiled") and (win.width < 256 or win.height < 256):
            profile["tiled"] = False
        levels = src.overviews(1)
        tags = src.tags()
        descriptions = src.descriptions
        tmp = path.with_suffix(".clip.tif")
        with rasterio.open(tmp, "w", **profile) as dst:
            for _, w in dst.block_windows(1):
                src_w = Window(w.col_off + win.col_off, w.row_off + win.row_off, w.width, w.height)
                dst.write(src.read(window=src_w), window=w)
            dst.update_tags(**tags)
            for i, d in enumerate(descriptions, 1):
                if d:
                    dst.set_band_description(i, d)
            if levels:
                dst.build_overviews(levels, Resampling.average)
    os.replace(tmp, path)
    for side in (path.with_name(path.name + ".aux.xml"), path.with_name(path.name + ".ovr")):
        side.unlink(missing_ok=True)
    return f"clipped to {win.width}x{win.height}"


def clip_vector(src: Path, dst: Path, bx, dry: bool) -> list[str]:
    report, layers, changed = [], {}, src != dst
    for layer in fiona.listlayers(src):
        g = gpd.read_file(src, layer=layer)
        if g.empty or g.crs is None:
            layers[layer] = g
            continue
        g32 = g.to_crs(32632)
        outside = int((~g32.within(bx.buffer(TOL))).sum())
        report.append(f"{layer}: {outside}/{len(g)} outside or crossing")
        layers[layer] = gpd.clip(g32, bx).to_crs(g.crs) if outside else g
        changed |= outside > 0
    if dry or not changed:
        return report
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".clip.gpkg")
    tmp.unlink(missing_ok=True)
    for layer, g in layers.items():
        g.to_file(tmp, layer=layer, driver="GPKG")
    os.replace(tmp, dst)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    bounds, bx = reference_bounds(RAW), reference_box(RAW)
    print("extent (EPSG:32632):", bounds)
    for d in RASTER_DIRS:
        for f in sorted(d.glob("*.tif")):
            if f.name.endswith(".clip.tif"):
                continue
            print(f"{f.relative_to(f.parents[2])}: {clip_raster(f, bounds, a.dry_run)}")
    for f in VECTORS:
        print(f.name, clip_vector(f, f, bx, a.dry_run))
    for s, t in RAW_VECTORS.items():
        print(s.name, "->", t.relative_to(PROCESSED), clip_vector(s, t, bx, a.dry_run))


if __name__ == "__main__":
    main()
