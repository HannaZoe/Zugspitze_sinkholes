"""Evidence per shape class for the genetic types discussed (discussion material, no labels).

The shape classes (doline_classes.py) are the result. This script only counts,
per class, the measurable criteria the glaciokarst literature uses to tell
genetic types apart (Veress 2017, Earth-Sci. Rev.; Veress et al. 2019,
Glaciokarsts; Zebre & Stepisnik 2015, 2016; see Master_Thesis/docs/thesis/
lit_glaciokarst.md, Sect. 3.2-3.3, and lit_dolines_vs_kettles.md). It assigns
no genetic type to any doline. EPSG:32632 (DGM1 sampled in EPSG:25832).

Criteria per doline:
- proportion bands of Veress (2017, pp. 43-44): D/d 1.27-1.50 schachtdoline,
  2-5 small solution doline, 5-21.3 "temperate" (shallow) dolines;
- wall slope P90 inside the rim (LiDAR) against 41.5-65 deg (small solution)
  and 60-90 deg (schachtdoline);
- opening mapped inside the rim (sinkhole_openings.gpkg, Aug 2025), cave,
  central pit (form factor < 0.25), sub-pits, flat-floor share;
- substrate: dGK25 lithology (bedrock vs moraine / debris), vegetation in the
  core (ExG of the RGB ortho, core minus wall);
- early-summer snow frequency of the surroundings (doline_groups_context.py);
- inside the LIA maximum (Reinthaler & Paul 2025 outline) or the 1892 outline;
  elevation (DGM1);
- inside a larger closed hollow (DGM1, sigma 2 m, >= 0.2 m deep, >= 10 m;
  nested_depressions.py; 188-rim inventory, later rims missing);
- DBSCAN group member; elongated (L/W >= 1.5) and, if so, the axis within
  30 deg of the contour, the nearest fault or the 250 m ice-flow proxy
  (doline_orientation.py).
Check for the dishes on slopes: d/D against regional slope and rim tilt
(is the dish class partly a lid-on-a-slope effect?).

Outputs (Master_Thesis/outputs/figures):
doline_genesis_criteria_20250820{.csv (per class), _dolines.csv}

    uv run python scripts/doline_genesis_criteria.py
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy import stats

from master_thesis.paths import FIGURES, MANUAL, PROCESSED

CRS = "EPSG:32632"
TAG = "20250820"
ORDER = ("dish", "funnel", "steep funnel", "compound")
ALIGN_DEG = 30


def axial_diff(a: pd.Series, b: pd.Series) -> pd.Series:
    d = (a - b).abs() % 180
    return np.minimum(d, 180 - d)


def load() -> gpd.GeoDataFrame:
    c = gpd.read_file(PROCESSED / "classes" / f"doline_classes_{TAG}.gpkg", layer="rims")
    c = c.to_crs(CRS)
    s = gpd.read_file(PROCESSED / f"doline_signatures_{TAG}.gpkg")
    cols = [
        "id",
        "type",
        "lidar_slope_p90_in",
        "rim_tilt_deg",
        "prof_flat_floor_share",
        "prof_n_subpits",
        "rgb_exg_core",
        "rgb_exg_wall",
    ]
    d = c.merge(pd.DataFrame(s[cols]), on="id", how="left")
    d["cave"] = d["type"] == "cave"
    d["D_over_d"] = 1 / d.d_over_D
    d["band"] = pd.cut(
        d.D_over_d,
        [0, 1.27, 1.5, 2, 5, 21.3, np.inf],
        right=False,
        labels=[
            "< 1.27",
            "1.27-1.5 schacht",
            "1.5-2",
            "2-5 small solution",
            "5-21.3 temperate",
            "> 21.3",
        ],
    )
    d["exg_core_minus_wall"] = d.rgb_exg_core - d.rgb_exg_wall

    o = gpd.read_file(MANUAL / "sinkhole_openings.gpkg").to_crs(CRS)
    j = gpd.sjoin(d[["id", "geometry"]], o[["geometry"]], predicate="intersects")
    d["opening"] = d.id.isin(j.id)

    ctx = pd.read_csv(FIGURES / f"doline_groups_context_{TAG}_dolines.csv").set_index("id")
    d["snow"] = d.id.map(ctx.snow)
    d["tpi"] = d.id.map(ctx.tpi)

    gl = gpd.read_file(PROCESSED / "glacial" / "glacier_outlines.gpkg").to_crs(CRS)
    pts = d.geometry.representative_point()
    for key, name in (("lia", "LIA"), ("ice_1892", "1892")):
        poly = gl[gl.glacier.str.contains(name) | (gl.year.astype(str) == name)]
        d[f"in_{key}"] = pts.within(poly.geometry.union_all())
    with rasterio.open(PROCESSED / "glacial" / "dgm1_mosaic.tif") as r:
        xy = gpd.GeoSeries(pts, crs=CRS).to_crs(r.crs)
        d["elev_m"] = [v[0] for v in r.sample(zip(xy.x, xy.y, strict=True))]

    nest = pd.read_csv(PROCESSED / "depressions" / "nesting_per_doline.csv").set_index("id")
    d["in_hollow"] = d.id.map(nest["in_s2_d0.2_D10"]).astype("boolean")

    orient = pd.read_csv(FIGURES / f"doline_orientation_{TAG}.csv").set_index("id")
    for ref, col in (("contour", "contour_deg"), ("fault", "fault_deg"), ("flow", "flow250_deg")):
        diff = axial_diff(d.id.map(orient.axis_deg), d.id.map(orient[col]))
        d[f"along_{ref}"] = (diff < ALIGN_DEG).where(d.elongated & diff.notna())
    return d


def per_class(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("cls")

    def share(col):
        return g[col].apply(lambda x: x.dropna().astype(float).mean())

    t = pd.DataFrame(
        {
            "n": g.size(),
            "D_med_m": g.diam_m.median(),
            "depth_med_m": g.max_depth_m.median(),
            "D_over_d_med": g.D_over_d.median(),
            "D_over_d_2_5_share": g.D_over_d.apply(lambda x: x.between(2, 5).mean()),
            "D_over_d_le_1_5_share": g.D_over_d.apply(lambda x: (x <= 1.5).mean()),
            "D_over_d_gt_5_share": g.D_over_d.apply(lambda x: (x > 5).mean()),
            "wall_p90_med_deg": g.lidar_slope_p90_in.median(),
            "wall_p90_41_65_share": g.lidar_slope_p90_in.apply(
                lambda x: x.between(41.5, 65).mean()
            ),
            "wall_p90_ge_60_share": g.lidar_slope_p90_in.apply(lambda x: (x >= 60).mean()),
            "opening_share": share("opening"),
            "cave_n": g.cave.sum(),
            "central_pit_share": share("central_pit"),
            "subpits_med": g.prof_n_subpits.median(),
            "flat_floor_med": g.prof_flat_floor_share.median(),
            "bedrock_share": g.litho.apply(lambda x: (x == "bedrock").mean()),
            "exg_core_minus_wall_med": g.exg_core_minus_wall.median(),
            "snow_med": g.snow.median(),
            "tpi_med_m": g.tpi.median(),
            "in_lia_share": share("in_lia"),
            "in_1892_share": share("in_ice_1892"),
            "elev_med_m": g.elev_m.median(),
            "in_larger_hollow_share": share("in_hollow"),
            "grouped_share": share("grouped"),
            "elongated_share": share("elongated"),
            "n_elongated": g.elongated.sum(),
            "along_contour_share": share("along_contour"),
            "along_fault_share": share("along_fault"),
            "along_flow_share": share("along_flow"),
            "reg_slope_med_deg": g.reg_slope_deg.median(),
            "rim_tilt_med_deg": g.rim_tilt_deg.median(),
            "depth_lower_bound_n": g.depth_lower_bound.sum(),
        }
    )
    return t.reindex(ORDER)


def tests(d: pd.DataFrame) -> None:
    two = d[d.cls.isin(["dish", "funnel"])]
    for col in ("opening", "central_pit", "in_lia", "in_hollow", "grouped"):
        tab = pd.crosstab(two.cls, two[col].astype("boolean").fillna(False))
        if tab.shape == (2, 2):
            print(f"dish vs funnel, {col}: Fisher p {stats.fisher_exact(tab)[1]:.3f}")
    for col in ("snow", "elev_m", "exg_core_minus_wall", "rim_tilt_deg", "reg_slope_deg"):
        a, b = two[two.cls == "dish"][col].dropna(), two[two.cls == "funnel"][col].dropna()
        print(
            f"dish vs funnel, {col}: median {a.median():.3f} vs {b.median():.3f}, "
            f"Mann-Whitney p {stats.mannwhitneyu(a, b).pvalue:.4f}"
        )

    s = d[~d.compound & ~d.too_shallow]
    for col in ("reg_slope_deg", "rim_tilt_deg"):
        r = stats.spearmanr(s.d_over_D, s[col], nan_policy="omit")
        print(f"d/D vs {col} (n {len(s)}): rho {r.statistic:.2f}, p {r.pvalue:.4f}")
    for lo, hi in ((0, 10), (10, 20), (20, 90)):
        m = s.reg_slope_deg.between(lo, hi, inclusive="left")
        print(
            f"regional slope {lo}-{hi} deg: n {m.sum()}, dish share "
            f"{(s.cls[m] == 'dish').mean():.2f}, median d/D {s.d_over_D[m].median():.3f}"
        )


def main() -> None:
    d = load()
    t = per_class(d)
    with pd.option_context("display.width", 200):
        print(t.round(2).T.to_string())
    print(f"\nD/d bands, all rims:\n{d.band.value_counts().sort_index().to_string()}")
    print(pd.crosstab(d.band, d.cls).reindex(columns=list(ORDER)).to_string())
    print(
        f"\nopenings in rims: {int(d.opening.sum())} rims; caves {int(d.cave.sum())}; "
        f"on moraine/debris {int((d.litho != 'bedrock').sum())}: "
        f"{d.loc[d.litho != 'bedrock', 'cls'].value_counts().to_dict()}"
    )
    print(
        f"inside LIA {int(d.in_lia.sum())}, inside 1892 {int(d.in_ice_1892.sum())}; "
        f"nesting known for {int(d.in_hollow.notna().sum())}"
    )
    tests(d)
    t.round(3).to_csv(FIGURES / f"doline_genesis_criteria_{TAG}.csv")
    cols = [
        "id",
        "cls",
        "label",
        "band",
        "diam_m",
        "max_depth_m",
        "D_over_d",
        "lidar_slope_p90_in",
        "opening",
        "cave",
        "central_pit",
        "depth_lower_bound",
        "litho",
        "exg_core_minus_wall",
        "snow",
        "tpi",
        "in_lia",
        "in_ice_1892",
        "elev_m",
        "in_hollow",
        "grouped",
        "elongated",
        "along_contour",
        "along_fault",
        "along_flow",
        "reg_slope_deg",
        "rim_tilt_deg",
    ]
    pd.DataFrame(d[cols]).round(3).to_csv(
        FIGURES / f"doline_genesis_criteria_{TAG}_dolines.csv", index=False
    )


if __name__ == "__main__":
    main()
