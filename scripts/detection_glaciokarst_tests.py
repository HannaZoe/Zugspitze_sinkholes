"""Do classic-karst false-positive filters carry over to the glaciokarst of the Zugspitzplatt?

Filters found in open sinkhole/crater code (2026-12-22): Sink_Scout (kase1111-hash,
GitHub) thin-dam test (grey opening removes ridges thinner than a width, refill;
flag if < 0.5 of the depth survives) and elongation penalty (> 2); crater
pipelines after Liu et al. (2017) reject strip-shaped (elongated) regions.
Here each is measured on the mapped dolines (found / ranked low by the v1 UAV
model) and on the blind-check verdict groups, before any of them is used:
elongation, surviving depth share after removing 1 m and 2 m ridges, and the
angle between the long axis and the regional fall line (0 = along the fall
line, as a choked mini valley; 90 = along the contour).

Output: printed tables (see experiment log 2026-12-22).
"""

import detection_model as dm
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from scipy import ndimage
from skimage.morphology import reconstruction

from master_thesis.paths import MANUAL

D = dm.DET
c, _ = pd.read_pickle(dm.CACHE / "features_v2_uav.pkl")
c = c.reset_index(drop=True)
sc = gpd.read_file(D / "scored_uav.gpkg", layer="scored")
c["rank"] = sc["rank"].to_numpy()
key = pd.read_csv(D / "blind_key.csv")
chk = gpd.read_file(MANUAL / "detection_blind_check.gpkg", layer="check")
k = key.merge(chk[["check_no", "verdict"]], on="check_no")
k = k[(k.stratum == "top2x") & k.verdict.notna()]
c = c.merge(k[["rank", "verdict"]], on="rank", how="left")
c.loc[(c.label == 1) & (c["rank"] <= 378), "verdict"] = "mapped doline (top 2x)"
c.loc[(c.label == 1) & (c["rank"] > 378), "verdict"] = "mapped doline (ranked low)"
s = gpd.GeoDataFrame(c[c.verdict.notna()].copy(), geometry="geometry", crs=dm.CRS)
lidar = dm.SOURCES["uav"]["dems"]["lidar"]
with rasterio.open(lidar) as src:
    tf = src.transform
    z = src.read(1, masked=True).astype("float32").filled(np.nan)
zs_reg = ndimage.gaussian_filter(
    np.nan_to_num(z, nan=float(np.nanmedian(z))), 25 / 0.2 / 4
)  # ~ regional surface
gy, gx = np.gradient(zs_reg, 0.2)


def fill_depth(a):
    seed = a.copy()
    seed[1:-1, 1:-1] = a.max()
    return reconstruction(seed, a, method="erosion") - a


rows = []
for _, r in s.iterrows():
    g = r.geometry
    w = from_bounds(*g.buffer(8).bounds, tf).round_offsets().round_lengths()
    r0, c0 = int(w.row_off), int(w.col_off)
    a = z[r0 : r0 + int(w.height), c0 : c0 + int(w.width)]
    if a.size == 0 or np.isnan(a).all():
        rows.append({})
        continue
    a = np.where(np.isfinite(a), a, np.nanmax(a)).astype("float64")
    ins = ~rasterio.features.geometry_mask(
        [g], a.shape, tf * rasterio.Affine.translation(c0, r0), all_touched=True
    )
    d0 = fill_depth(a)[ins].max()
    out = {}
    for wm in (1.0, 2.0):
        kk = int(round(wm / 0.2)) + 1
        op = ndimage.grey_opening(a, size=(kk, kk))
        out[f"dam_frac_{wm:g}m"] = fill_depth(op)[ins].max() / d0 if d0 > 0.02 else np.nan
    # long axis vs fall line (0 = along the fall line, 90 = along the contour)
    q = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:3]
    e1, e2 = q[1] - q[0], q[2] - q[1]
    ax = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    rc, cc = rasterio.transform.rowcol(tf, g.centroid.x, g.centroid.y)
    fall = np.array([-gx[rc, cc], gy[rc, cc]])  # downslope in x/y (rows run south)
    ang = np.degrees(np.arccos(abs(ax @ fall) / (np.hypot(*ax) * np.hypot(*fall) + 1e-12)))
    out["axis_vs_fall_deg"] = ang
    rows.append(out)
s = pd.concat([s.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
order = [
    "mapped doline (top 2x)",
    "mapped doline (ranked low)",
    "doline",
    "other_hollow",
    "unsure",
    "no_hollow",
]
cols = ["elongation", "dam_frac_1m", "dam_frac_2m", "axis_vs_fall_deg"]
t = s.groupby("verdict")[cols].median().reindex(order).round(2)
t["n"] = s.groupby("verdict").size().reindex(order)
print(t.to_string())
el = s[s.elongation >= 1.5]
print("\nelongated (>=1.5) only, median axis vs fall line:")
print(
    el.groupby("verdict")["axis_vs_fall_deg"]
    .agg(["median", "size"])
    .reindex(order)
    .round(1)
    .to_string()
)
print("\nshare with dam_frac_2m < 0.5 (Sink_Scout 'thin-dam' flag):")
print(
    s.groupby("verdict")["dam_frac_2m"]
    .apply(lambda x: f"{(x < 0.5).mean():.2f}")
    .reindex(order)
    .to_string()
)
print("share with elongation > 2 (classic penalty):")
print(
    s.groupby("verdict")["elongation"]
    .apply(lambda x: f"{(x > 2).mean():.2f}")
    .reindex(order)
    .to_string()
)
