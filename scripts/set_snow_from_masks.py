"""Set `snow` (and the dependent `changed` / `confidence`) on the epoch rim copies
from the snow masks (make_snow_masks.py). EPSG:32632.

Per rim and epoch: snow share = snow pixels / pixels with a mask value (0 or 1;
255 = no ortho there). For Jun 2025 a pixel also counts as snow where the
LiDAR says so (June surface above both Oct 2024 and Aug 2025, bit 1 of
change_lidar/lidar_snow_evidence.tif): that catches shaded snow in pits, which
the image mask misses.

    share < NONE_MAX            -> snow = none
    NONE_MAX <= share < FILLED  -> snow = partial
    share >= FILLED             -> snow = filled, changed = n.a., confidence = 3
    < MIN_VALID of the rim with a mask value -> snow left empty (not assessable)

The thresholds are fixed here, not tuned: "filled" = most of the rim under
snow, so the outline cannot be checked. Hanna's own first-round Jun 2025
assessment (data/manual/first_round) is used only to report agreement.
Aug 2025 (reference) is not touched. Only empty `snow` values are set unless
--overwrite is given, so later hand edits survive a re-run.

    uv run python scripts/set_snow_from_masks.py [--dry-run] [--overwrite]
"""

import argparse
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask

from master_thesis.paths import MANUAL, PROCESSED

CRS = "EPSG:32632"
EPOCHS = {"2024-10-25": "20241025", "2025-06-04": "20250604", "2026-08-27": "20260827"}
NONE_MAX, FILLED, MIN_VALID = 0.10, 0.50, 0.5
EVIDENCE = PROCESSED / "change_lidar" / "lidar_snow_evidence.tif"
JUN_HIGH = 1


def shares(rims: gpd.GeoDataFrame, date: str) -> pd.DataFrame:
    rows = []
    ev = rasterio.open(EVIDENCE) if date == "20250604" and EVIDENCE.exists() else None
    with rasterio.open(PROCESSED / "snow" / f"snow_{date}.tif") as src:
        for i, g in rims.geometry.items():
            g = g if g.area >= 1 else g.buffer(0.4)
            m, _ = mask(src, [g], crop=True, filled=True, nodata=254, indexes=1)
            inside = m != 254
            valid = inside & (m != 255)
            snow = valid & (m == 1)
            if ev is not None:
                e, _ = mask(ev, [g], crop=True, filled=True, nodata=0, indexes=1)
                snow |= valid & ((e & JUN_HIGH) > 0)
            n_in, n_valid = inside.sum(), valid.sum()
            rows.append({"i": i, "valid": n_valid / max(n_in, 1),
                         "share": snow.sum() / n_valid if n_valid else np.nan})  # fmt: skip
    if ev is not None:
        ev.close()
    return pd.DataFrame(rows).set_index("i")


def classify(s: pd.DataFrame) -> pd.Series:
    out = pd.Series(None, index=s.index, dtype=object)
    ok = s.valid >= MIN_VALID
    out[ok & (s.share < NONE_MAX)] = "none"
    out[ok & (s.share >= NONE_MAX) & (s.share < FILLED)] = "partial"
    out[ok & (s.share >= FILLED)] = "filled"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    path = MANUAL / "sinkhole_polygons.gpkg"
    rims = gpd.read_file(path, layer="sinkholes").to_crs(CRS)
    for ep, date in EPOCHS.items():
        sel = rims.index[rims.epoch == ep]
        s = shares(rims.loc[sel], date)
        cls = classify(s)
        todo = cls.index if a.overwrite else cls.index[rims.loc[cls.index, "snow"].isna()]
        cls = cls[todo].dropna()
        rims.loc[cls.index, "snow"] = cls
        filled = cls.index[cls == "filled"]
        rims.loc[filled, "changed"] = "n.a."
        rims.loc[filled, "confidence"] = 3
        print(f"{ep}: {cls.value_counts().to_dict()}, not assessable "
              f"{int((s.valid < MIN_VALID).sum())}")  # fmt: skip
        if ep == "2025-06-04":  # agreement with Hanna's first-round Jun 2025 check
            old = gpd.read_file(MANUAL / "first_round" / "sinkhole_polygons.gpkg")
            old = old[old.epoch == ep].drop_duplicates("id").set_index("id").snow
            new = rims.loc[sel].assign(auto=classify(s)).query("sub_pit != 'yes'")
            both = new.set_index("id").auto.dropna().to_frame().join(old.rename("hanna"),
                                                                     how="inner")  # fmt: skip
            print("  vs Hanna (first round, same id), rows auto / cols Hanna:")
            print(pd.crosstab(both.auto, both.hanna).to_string())
    if a.dry_run:
        return
    rims["confidence"] = rims.confidence.astype("Int64")
    tmp = path.with_suffix(".tmp.gpkg")
    tmp.unlink(missing_ok=True)
    rims.to_file(tmp, layer="sinkholes", driver="GPKG")
    os.replace(tmp, path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
