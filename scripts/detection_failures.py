"""Where does the RQ1 detection lose the dolines? Failure analysis of the UAV model.

Every mapped Aug 2025 doline (189) falls in one class:
- found: a matching candidate is in the top 2x (378) of the best UAV model
- ranked low: matched by a candidate, but below the 2x budget
- outline mismatch: a candidate overlaps the rim, but IoU < 0.25 and it does
  not hold the doline point (merged into a larger hollow, or only a part)
- no candidate: no candidate touches the rim; split by the closed-depression
  depth inside the rim (sink-fill depth of the LiDAR DSM): below the seed depth
  (0.1 m: no closed hollow in the DSM), or deeper (seeded but lost in the rim
  rule, nesting or the data-gap filter)

Per class: diameter, sink depth, and the features of the matched candidate.
Also compares the highest-ranked unmapped candidates with the found dolines
(are they separable at all, or do they look like dolines?).

Input: detection_model.py outputs (oof_scores_uav.csv, features cache).
Output: Master_Thesis/data/processed/detection/failures_per_doline.csv,
failures_summary.csv, top_unknown_vs_found.csv
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask

from master_thesis.paths import INTERIM, MANUAL, PROCESSED

CRS = "EPSG:32632"
EPOCH = "2025-08-20"
DET = PROCESSED / "detection"
DEPTH = PROCESSED / "depressions" / "20250820_depth.tif"
MODEL = "shape + LiDAR + RGB DSM + ortho"
SEED_H = 0.1
COMPARE = ["depth_m", "closed_m", "walls", "roundness", "area_m2", "elongation",
           "lidar_depth_below_ring", "lidar_rel_contrast", "ortho_gray_contrast",
           "ortho_dark_share", "ortho_exg_contrast", "ctx_reg_slope"]  # fmt: skip


def main() -> None:
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(CRS).set_index("id")
    rims = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    rims = rims[(rims.epoch == EPOCH) & (rims.sub_pit != "yes") & rims.id.isin(pts.index)]
    rims = rims.set_index("id")
    n_inv = len(rims)
    c, _ = pd.read_pickle(INTERIM / "detection_features" / "features_uav.pkl")
    c["score"] = pd.read_csv(DET / "oof_scores_uav.csv")[MODEL].to_numpy()
    c["rank"] = (-c.score).argsort().argsort() + 1
    c = gpd.GeoDataFrame(c, geometry="geometry", crs=CRS)

    rows = []
    with rasterio.open(DEPTH) as src:
        for i, r in rims.iterrows():
            d, _ = mask(src, [r.geometry], crop=True, filled=True, nodata=-9999)
            d = d[0][d[0] > -9999]
            hit = c[c.mapped_id == i]
            touch = c[c.intersects(r.geometry)]
            row = {"id": i, "diam_m": 2 * np.sqrt(r.geometry.area / np.pi),
                   "sink_depth_max": float(d.max()) if d.size else np.nan,
                   "n_touching": len(touch)}  # fmt: skip
            if len(hit):
                best = hit.sort_values("rank").iloc[0]
                row["cls"] = "found" if best["rank"] <= 2 * n_inv else "ranked low"
                row["rank"] = int(best["rank"])
                row["area_ratio"] = best.geometry.area / r.geometry.area
                row.update({f: best[f] for f in COMPARE})
            elif len(touch):
                big = touch.iloc[np.argmax(touch.geometry.intersection(r.geometry).area)]
                row["cls"] = "outline mismatch"
                row["area_ratio"] = big.geometry.area / r.geometry.area
                row["iou"] = (big.geometry.intersection(r.geometry).area
                              / big.geometry.union(r.geometry).area)  # fmt: skip
            else:
                row["cls"] = ("no candidate, no closed hollow"
                              if row["sink_depth_max"] < SEED_H
                              else "no candidate, closed hollow")  # fmt: skip
            rows.append(row)
    f = pd.DataFrame(rows)
    f.round(3).to_csv(DET / "failures_per_doline.csv", index=False)

    summ = f.groupby("cls").agg(
        n=("id", "size"), diam_med=("diam_m", "median"),
        sink_depth_med=("sink_depth_max", "median"), area_ratio_med=("area_ratio", "median"),
        depth_m_med=("depth_m", "median"), walls_med=("walls", "median"),
        roundness_med=("roundness", "median"), ortho_contrast_med=("ortho_gray_contrast",
                                                                    "median"),
    ).round(2)  # fmt: skip
    summ.to_csv(DET / "failures_summary.csv")
    print(summ.to_string())
    om = f[f.cls == "outline mismatch"]
    print(f"\noutline mismatch: candidate larger than the rim (area ratio > 2): "
          f"{(om.area_ratio > 2).sum()}/{len(om)}, "
          f"smaller (< 0.5): {(om.area_ratio < 0.5).sum()}")  # fmt: skip

    # top unmapped vs found dolines: do the top unknowns look like dolines?
    top_unk = c[(c.label == 0) & (c["rank"] <= 2 * n_inv)]
    found = c[(c.label == 1) & (c["rank"] <= 2 * n_inv)]
    low_pos = c[(c.label == 1) & (c["rank"] > 2 * n_inv)]
    rest = c[(c.label == 0) & (c["rank"] > 2 * n_inv)]
    cmp = pd.DataFrame({
        "found dolines (top 2x)": found[COMPARE].median(),
        "unmapped, top 2x": top_unk[COMPARE].median(),
        "dolines ranked low": low_pos[COMPARE].median(),
        "unmapped, below 2x": rest[COMPARE].median(),
    }).round(3)  # fmt: skip
    cmp.loc["n"] = [len(found), len(top_unk), len(low_pos), len(rest)]
    cmp.to_csv(DET / "top_unknown_vs_found.csv")
    print("\n" + cmp.to_string())


if __name__ == "__main__":
    main()
