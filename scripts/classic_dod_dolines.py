"""Classic DEM-of-difference budget per doline, snow-free rims only.

Strict version of the per-rim part of lidar_change_detection.py:
- a rim enters a pair only if the snow masks (make_snow_masks.py) call it
  snow-free in BOTH epochs: snow share < 10 % and a mask value for >= 90 % of
  the rim, and dh observable for >= 90 % of it
- classic thresholded DoD (Brasington et al. 2003; Wheaton et al. 2010):
  1 m dh (5 x 5 block mean of the 20 cm DoD) against the calibrated 1 m LoD95
  of lidar_change_detection.py; pixels beyond it count as gain / loss,
  everything else as no detectable change. Budgets over the rim at 20 cm
  (each 20 cm pixel carries its 1 m parent's value).
- a rim counts as "detectable change" if >= 2 m2 of it is beyond LoD95; at
  95 % about 5 % of stable pixels pass by chance, so isolated pixels are noise.

Rims: final Aug 2025 outlines without sub-pits, EPSG:32632, 20 cm common grid.
Outputs: data/processed/change_lidar/classic_dod_dolines.gpkg (one layer per
pair), outputs/figures/classic_dod_dolines.csv and _chips.png
"""

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds

from master_thesis.dh_uncertainty import block_mean, upsample
from master_thesis.paths import FIGURES, INTERIM, MANUAL, PROCESSED

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CRS = "EPSG:32632"
PAIRS = [("20241025", "20250820"), ("20250604", "20250820"), ("20241025", "20250604")]
CHANGE = PROCESSED / "change_lidar"
SNOW = PROCESSED / "snow"
ORTHO = INTERIM / "coregistered_20cm"
F = 5
SNOW_MAX, MIN_COVER, MIN_CHANGE_M2 = 0.10, 0.90, 2.0
OUT = CHANGE / "classic_dod_dolines.gpkg"


def read(path):
    with rasterio.open(path) as src:
        return src.read(1), src.transform


def to_1m(a: np.ndarray) -> np.ndarray:
    return upsample(block_mean(a.astype("f4"), F), F, a.shape)


def budget(geom, tf, dh1, lod1, dh20, snow_e, snow_l) -> dict:
    x0, y0, x1, y1 = geom.bounds
    win = from_bounds(x0, y0, x1, y1, tf).round_offsets(op="floor").round_lengths(op="ceil")
    sl = win.toslices()
    inside = geometry_mask(
        [geom],
        (win.height, win.width),
        rasterio.windows.transform(win, tf),
        invert=True,
        all_touched=False,
    )
    if not inside.any():  # rims below one pixel
        inside = geometry_mask(
            [geom],
            (win.height, win.width),
            rasterio.windows.transform(win, tf),
            invert=True,
            all_touched=True,
        )
    n = inside.sum()
    se, sl_ = snow_e[sl][inside], snow_l[sl][inside]
    d, lod, d20 = dh1[sl][inside], lod1[sl][inside], dh20[sl][inside]
    ok = np.isfinite(d) & np.isfinite(lod)
    gain = ok & (d > lod)
    loss = ok & (d < -lod)
    px = 0.2**2
    return {
        "snow_early": float((se == 1).sum() / max((se != 255).sum(), 1)),
        "snow_late": float((sl_ == 1).sum() / max((sl_ != 255).sum(), 1)),
        "mask_cover": float(min((se != 255).mean(), (sl_ != 255).mean())),
        "obs_frac": float(ok.mean()),
        "mean_dh_m": float(np.nanmean(d20)) if np.isfinite(d20).any() else np.nan,
        "lod95_med_m": float(np.nanmedian(lod)) if ok.any() else np.nan,
        "gain_m3": float(d[gain].sum() * px),
        "loss_m3": float(d[loss].sum() * px),
        "gain_area_m2": float(gain.sum() * px),
        "loss_area_m2": float(loss.sum() * px),
        "area_m2": float(n * px),
    }


def chip(ax_row, geom, early, late, dh20, tf, rid):
    x0, y0, x1, y1 = geom.buffer(3).bounds
    win = from_bounds(x0, y0, x1, y1, tf).round_offsets().round_lengths()
    ext = (x0, x1, y0, y1)
    for a, ep in zip(ax_row[:2], (early, late), strict=True):
        with rasterio.open(ORTHO / f"{ep}_terra_ppk_rgb_om.tif") as src:
            rgb = src.read((1, 2, 3), window=win, boundless=True).transpose(1, 2, 0)
        a.imshow(rgb, extent=ext)
        a.set_title(f"{rid}: {ep}", fontsize=8)
    d = dh20[win.toslices()]
    im = ax_row[2].imshow(d, cmap="RdBu", vmin=-0.5, vmax=0.5, extent=ext)
    ax_row[2].set_title("dh [m]", fontsize=8)
    plt.colorbar(im, ax=ax_row[2], fraction=0.046)
    for a in ax_row:
        gpd.GeoSeries([geom]).boundary.plot(ax=a, color="yellow", lw=0.8)
        a.set_xticks([]), a.set_yticks([])


def main() -> None:
    rims = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    rims = rims[(rims.epoch == "2025-08-20") & (rims.sub_pit != "yes")].copy()
    rims["id"] = rims.id.astype(int)
    rows, flagged = [], []
    for early, late in PAIRS:
        pair = f"{late}_{early}"
        dh20, tf = read(CHANGE / f"dh_{pair}.tif")
        lod20, _ = read(CHANGE / f"lod95_{pair}.tif")
        dh1, lod1 = to_1m(dh20), to_1m(lod20)
        se, _ = read(SNOW / f"snow_{early}.tif")
        sl, _ = read(SNOW / f"snow_{late}.tif")
        b = pd.DataFrame(
            [budget(g, tf, dh1, lod1, dh20, se, sl) for g in rims.geometry], index=rims.index
        )
        g = rims[["id", "multi", "geometry"]].join(b)
        g["pair"] = pair
        g["snow_free"] = (
            (g.snow_early < SNOW_MAX) & (g.snow_late < SNOW_MAX) & (g.mask_cover >= MIN_COVER)
        )
        g["eligible"] = g.snow_free & (g.obs_frac >= MIN_COVER)
        g["net_m3"] = g.gain_m3 + g.loss_m3
        g["detectable"] = g.eligible & (g.gain_area_m2 + g.loss_area_m2 >= MIN_CHANGE_M2)
        g.round(4).to_file(OUT, layer=f"dolines_{pair}", driver="GPKG")
        rows.append(g.drop(columns="geometry"))
        e = g[g.eligible]
        print(
            f"\n{pair}: {len(g)} rims, snow-free in both {g.snow_free.sum()}, "
            f"eligible (also observable) {len(e)}, detectable change {e.detectable.sum()}"
        )
        print(
            f"  eligible: total area {e.area_m2.sum():.0f} m2, gain {e.gain_m3.sum():.2f} m3, "
            f"loss {e.loss_m3.sum():.2f} m3, net {e.net_m3.sum():.2f} m3; "
            f"area beyond LoD95 {(e.gain_area_m2 + e.loss_area_m2).sum() / e.area_m2.sum():.1%}; "
            f"median LoD95 {e.lod95_med_m.median():.3f} m, mean dh median "
            f"{e.mean_dh_m.median():+.3f} m"
        )
        det = e[e.detectable].sort_values("net_m3")
        if len(det):
            print(
                det[
                    [
                        "id",
                        "area_m2",
                        "mean_dh_m",
                        "gain_m3",
                        "loss_m3",
                        "gain_area_m2",
                        "loss_area_m2",
                        "snow_early",
                        "snow_late",
                    ]
                ]
                .round(3)
                .to_string(index=False)
            )
        flagged += [(early, late, r.geometry, r.id) for r in det.itertuples()]
    pd.concat(rows).round(4).to_csv(FIGURES / "classic_dod_dolines.csv", index=False)

    if flagged:
        fig, axs = plt.subplots(len(flagged), 3, figsize=(9, 3 * len(flagged)), squeeze=False)
        for row, (early, late, geom, rid) in zip(axs, flagged, strict=True):
            dh20, tf = read(CHANGE / f"dh_{late}_{early}.tif")
            chip(row, geom, early, late, dh20, tf, rid)
        fig.tight_layout()
        fig.savefig(FIGURES / "classic_dod_dolines_chips.png", dpi=100)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
