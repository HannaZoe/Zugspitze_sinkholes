"""Compare the two Aug 2025 mapping rounds: first round vs the final re-mapping.

First round: data/manual/first_round/ (Nov-Dec 2026, rims drawn mainly on the
RGB ortho). Final: data/manual/ (Dec 2026, LiDAR hillshade + RGB ortho).
Rims are matched by overlap, not by id (ids are only partly shared): two rims
belong together when their intersection covers >= MIN_SHARE of the smaller one,
or when they share an id and overlap at all.
Sub-pits of the final round are left out (the first round had none).
EPSG:32632.

Status per doline:
  same     one rim in each round
  merged   one final rim covering several first-round rims
  split    one first-round rim covering several final rims
  new      final rim with no first-round counterpart
  dropped  first-round rim with no final counterpart

    uv run python scripts/compare_mapping_rounds.py
"""

import geopandas as gpd
import numpy as np
import pandas as pd

from master_thesis.paths import FIELD_DATA, FIGURES, MANUAL, PROCESSED
from master_thesis.rims import boundary_distance

CRS = "EPSG:32632"
REF = "2025-08-20"
MIN_SHARE = 0.3
FIELD_FAR_M = 5.0  # field doline points farther than this from every final rim
OUT = PROCESSED / "review" / "mapping_rounds_20250820.gpkg"


def load() -> tuple[gpd.GeoDataFrame, ...]:
    old = gpd.read_file(MANUAL / "first_round" / "sinkhole_polygons.gpkg").to_crs(CRS)
    old = old[old.epoch == REF].reset_index(drop=True)
    new = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg").to_crs(CRS)
    new = new[new.sub_pit != "yes"].reset_index(drop=True)
    old_pts = gpd.read_file(MANUAL / "first_round" / "sinkhole_points.gpkg").to_crs(CRS)
    new_pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(CRS)
    return old, new, old_pts, new_pts


def links(old: gpd.GeoDataFrame, new: gpd.GeoDataFrame) -> pd.DataFrame:
    j = gpd.sjoin(new[["geometry"]], old[["geometry"]], predicate="intersects")
    j = j.reset_index().rename(columns={"index": "n", "index_right": "o"})
    inter = (
        new.geometry[j.n]
        .reset_index(drop=True)
        .intersection(old.geometry[j.o].reset_index(drop=True))
        .area
    )
    small = np.minimum(new.area[j.n].values, old.area[j.o].values)
    j["share"] = inter.values / small
    same_id = new.id[j.n].values == old.id[j.o].values
    return j[(j.share >= MIN_SHARE) | (same_id & (j.share > 0))]


def main() -> None:
    old, new, old_pts, new_pts = load()
    lk = links(old, new)
    n_per_old = lk.groupby("o").n.nunique()
    rows = []
    for n in new.index:
        os_ = lk.o[lk.n == n].tolist()
        a = new.geometry[n]
        if not os_:
            status = "new"
        elif len(os_) > 1:
            status = "merged"
        elif n_per_old[os_[0]] > 1:
            status = "split"
        else:
            status = "same"
        row = {"id": new.id[n], "status": status,
               "old_ids": ",".join(str(old.id[o]) for o in os_), "area_new": a.area,
               "conf_new": new.confidence[n], "multi_new": new.multi[n]}  # fmt: skip
        if os_:
            b = old.geometry[os_].union_all()
            row |= {"area_old": b.area, "iou": a.intersection(b).area / a.union(b).area,
                    "area_ratio": a.area / b.area, "bd_m": boundary_distance(a, b),
                    "conf_old": old.confidence[os_[0]] if len(os_) == 1 else np.nan,
                    "same_id": len(os_) == 1 and old.id[os_[0]] == new.id[n]}  # fmt: skip
        rows.append(row | {"geometry": a})
    res = gpd.GeoDataFrame(rows, crs=CRS)
    dropped = old[~old.index.isin(n_per_old.index)].copy()
    dropped["status"] = "dropped"
    dropped["point_kept"] = dropped.id.isin(new_pts.id)

    # summary
    print(f"first round: {len(old_pts)} points, {len(old)} rims | "
          f"final: {len(new_pts)} points, {len(new)} rims (+ sub-pits)")  # fmt: skip
    print("final rims by status:", res.status.value_counts().to_dict())
    print("first-round rims dropped:", len(dropped), sorted(dropped.id.tolist()))
    same = res[res.status == "same"]
    diff = same.loc[~same.same_id.astype(bool), ["old_ids", "id"]].values.tolist()
    print(f"same: {len(same)}, same id {len(same) - len(diff)}, id differs (old, new): {diff}")
    q = same[["iou", "area_ratio", "bd_m"]].describe(percentiles=[0.25, 0.5, 0.75]).round(2)
    print(q.to_string())
    print("area ratio > 1.5:", int((same.area_ratio > 1.5).sum()),
          "| < 0.67:", int((same.area_ratio < 1 / 1.5).sum()))  # fmt: skip
    print("median by final confidence:")
    print(same.groupby("conf_new")[["iou", "area_ratio", "bd_m"]].median().round(2).to_string())
    tot_old, tot_new = old.area.sum(), new.area.sum()
    print(f"total rim area: first {tot_old:.0f} m2, final {tot_new:.0f} m2 "
          f"({tot_new / tot_old:.2f}x)")  # fmt: skip
    print("new:", sorted(res.id[res.status == "new"].tolist()))
    for s in ("merged", "split"):
        print(f"{s}:", res.loc[res.status == s, ["id", "old_ids"]].values.tolist())
    ptc = old_pts.merge(new_pts[["id", "confidence"]], on="id", suffixes=("_old", "_new"))
    print("point confidence old -> new (kept ids):")
    print(pd.crosstab(ptc.confidence_old, ptc.confidence_new).to_string())

    f = gpd.read_file(FIELD_DATA / "fieldwork_annotations.gpkg").to_crs(CRS)
    f = f[(f.geom_type == "Point") & f["type"].str.contains("Doline", na=False)].copy()
    f["dist_m"] = [new.distance(g).min() for g in f.geometry]
    f["nearest_id"] = [int(new.id[new.distance(g).idxmin()]) for g in f.geometry]
    far = f[f.dist_m > FIELD_FAR_M]
    print(f"field dolines > {FIELD_FAR_M:g} m from every final rim: {len(far)} of {len(f)}")
    print(far[["type", "depth_m", "width_m", "dist_m", "nearest_id"]].round(1).to_string())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    far.to_file(OUT, layer="field_far", driver="GPKG")
    res.to_file(OUT, layer="final_vs_first", driver="GPKG")
    dropped[["id", "status", "point_kept", "confidence", "multi", "geometry"]].to_file(
        OUT, layer="dropped", driver="GPKG"
    )
    cols = ["id", "status", "old_ids", "area_old", "area_new", "area_ratio", "iou", "bd_m",
            "conf_old", "conf_new", "multi_new", "same_id"]  # fmt: skip
    res[cols].round(3).to_csv(FIGURES / "mapping_rounds_20250820.csv", index=False)
    print(f"wrote {OUT} and mapping_rounds_20250820.csv")


if __name__ == "__main__":
    main()
