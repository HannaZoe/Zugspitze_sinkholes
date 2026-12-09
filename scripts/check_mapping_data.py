"""Consistency check of the manual doline mapping (points, rims per epoch, openings).

Run before starting a new epoch and after editing the Aug 2025 reference:

    uv run python scripts/check_mapping_data.py

Read-only; prints every problem it finds. Sub-pit rims (`sub_pit` = yes, final
Aug 2025 mapping) share the id of their multi rim and are only checked for that.
EPSG:32632 throughout. Checks:
ids (unique, every rim/opening has a point, every point a rim in every
epoch), cave and multi flags equal to the point's, geometry validity, Aug 2025
fields (changed = n.a., snow set), snow-filled rims (changed = n.a.,
confidence 3), and copy-epoch rims whose shape differs from Aug 2025 while
`changed` is not `yes`: either a stale copy (Aug 2025 redrawn after copying)
or a real change without the flag.
"""

import geopandas as gpd

from master_thesis.paths import MANUAL

CRS = "EPSG:32632"
REF = "2025-08-20"


def report(title: str, items) -> None:
    items = list(items)
    print(f"{'OK  ' if not items else 'FIX '} {title}" + (f": {items}" if items else ""))


def main() -> None:
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(CRS)
    rims = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    if "sub_pit" in rims:  # sub-pits share their multi rim's id; checked separately
        subs = rims[rims.sub_pit == "yes"]
        rims = rims[rims.sub_pit != "yes"]
        multi_ids = set(rims.id[rims.multi == "yes"])
        report("sub-pits not under a multi rim", sorted(set(subs.id) - multi_ids))
    opn = gpd.read_file(MANUAL / "sinkhole_openings.gpkg", layer="openings").to_crs(CRS)
    p = pts.set_index("id")
    print(f"{len(pts)} points, rims per epoch {rims.epoch.value_counts().sort_index().to_dict()}, "
          f"{len(opn)} openings")  # fmt: skip

    report("duplicate point ids", pts.id[pts.id.duplicated()])
    report("rims without id", rims.index[rims.id.isna()])
    report("rims with duplicate id in an epoch",
           rims[rims.duplicated(["epoch", "id"])][["id", "epoch"]].values.tolist())  # fmt: skip
    report("rims without point", sorted(set(rims.id) - set(p.index)))
    for ep, e in rims.groupby("epoch"):
        report(f"points without rim in {ep}", sorted(set(p.index) - set(e.id)))
    report("rims < 0.5 m2", rims.loc[rims.area < 0.5, ["id", "epoch"]].values.tolist())
    for col in [c for c in ("type", "multi") if c in rims]:
        bad = rims[rims[col] != rims.id.map(p[col])]
        report(f"rim {col} differs from point", bad[["id", "epoch"]].values.tolist())
    bad = rims[~rims.is_valid | (rims.geom_type != "Polygon")]
    report("invalid / multipart rims", bad[["id", "epoch"]].values.tolist())

    ref = rims[rims.epoch == REF].set_index("id")
    report("Aug 2025 changed not n.a.", ref.index[ref.changed != "n.a."])
    report("Aug 2025 snow empty", ref.index[ref.snow.isna()])
    near = {i: ref.geometry[i].buffer(0.5) for i in ref.index}
    outside = [i for i in p.index if i in near and not near[i].contains(p.geometry[i])]
    report("points outside their Aug 2025 rim", outside)

    copies = rims[rims.epoch != REF]
    filled = copies[copies.snow == "filled"]
    bad = filled[(filled.changed != "n.a.") | (filled.confidence != 3)]
    report("snow filled but changed not n.a. or confidence not 3",
           bad[["id", "epoch"]].values.tolist())  # fmt: skip
    differs = [(int(r.id), r.epoch) for r in copies.itertuples()
               if r.changed != "yes" and r.id in ref.index
               and not r.geometry.equals_exact(ref.geometry[r.id], 1e-6)]  # fmt: skip
    report("shape differs from Aug 2025 but changed != yes (stale copy or missing flag)", differs)

    report("openings without id / point", opn.index[opn.id.isna() | ~opn.id.isin(p.index)])
    o_ref = opn[opn.epoch == REF]
    report("Aug 2025 openings outside their own rim",
           [int(i) for i, g in zip(o_ref.id, o_ref.geometry, strict=True)
            if i in ref.index and g.difference(ref.geometry[i]).area > 0.5 * g.area])  # fmt: skip


if __name__ == "__main__":
    main()
