"""Change detection between the three UAV LiDAR DSMs (Oct 2024, Jun 2025, Aug 2025).

Input: the co-registered Terra PPK LiDAR DSMs on the common 20 cm grid
(EPSG:32632, ellipsoidal heights, all aligned to 20250820, see
coregister_to_reference.py). There are no point clouds (LAS/LAZ), only the
rasterised DSMs, so this is DSM differencing (DoD), not M3C2.

Pairs: Oct 2024 -> Aug 2025 (primary: both late season), Jun 2025 -> Aug 2025,
Oct 2024 -> Jun 2025.

Per pair:
1. dh = later - earlier at 20 cm, and its 1 m version (exact 5x5 block mean).
2. Error model at 1 m after Hugonnet et al. (2022) (`dh_uncertainty.error_model`):
   sigma(slope, max curvature) from stable ground (outside 10 m around the
   Aug 2025 rims and the older feature layers, > 5 m from data edges, no snow
   in either epoch, 4-NMAD inliers) and the variogram of dh / sigma.
   LoD95 = 1.96 sigma per 1 m pixel.
3. Classes per 1 m pixel (written at 20 cm, nearest): 0 not observable (no
   data / < 2 m from a data edge), 1 not observable (snow, or snow status
   unknown, in either epoch), 2 no detectable change (|dh| <= LoD95),
   3 significant loss, 4 significant gain.
4. Per Aug 2025 rim polygon and per +-1.5 m band along its outline: observable
   fraction, mean dh and net volume over the observable part with the
   area-mean error (effective sample count from the variogram), gain / loss
   volume of significant pixels, max significant |dh|. Flag `sig95` = mean dh
   beyond 1.96 sigma_mean; `sig_strict` = beyond the Bonferroni z for the
   number of units tested (189 tests at 95 % give ~9 false alarms by chance).
5. Change patches outside the mapped dolines (more than 2 m from any rim):
   8-connected same-sign 1 m pixels beyond LoD95, kept only if large, clearly
   beyond the pixel noise and significant as an area mean (see PATCH_*).
   Errors are spatially correlated, so plain "connected significant pixels"
   produces 100s of m2 of patches on stable ground (experiment log
   2026-11-18); the filter is deliberately conservative.

Snow is a pluggable input: `data/processed/snow/snow_<YYYYMMDD>.tif` (uint8,
0 no snow, 1 snow, 255 nodata, 20 cm grid) is used where it exists (255 counts
as "snow status unknown" = not observable, except Aug 2025, see
UNKNOWN_IS_SNOW_FREE). Without it, Oct 2024 / Jun 2025
fall back to the blueness rule of `stable_ground.snow_mask` (misses shaded
snow, flags some bright rock), Aug 2025 to no mask. On top of that, LiDAR-
internal evidence from all three epochs (1 m, beyond LoD95 in both pairs):
- `jun_high`: Jun 2025 above both Oct 2024 and Aug 2025 (transient surface:
  snow in June), masked as snow in the pairs with June;
- `oct_high`: Oct 2024 above both later epochs (snow in Oct, or loss before
  June: not separable from heights alone), flagged, not masked;
- `aug_high`: Aug 2025 above both earlier epochs, flagged, not masked.

Outputs (EPSG:32632):
- data/processed/change_lidar/: dh_<late>_<early>.tif (20 cm, float32, NaN
  where not observable), lod95_<late>_<early>.tif, class_<late>_<early>.tif,
  lidar_snow_evidence.tif (bit flags 1 jun_high, 2 oct_high, 4 aug_high),
  lidar_change.gpkg (layers dolines_<pair>, patches_<pair>).
- outputs/figures/lidar_change_*.csv / .png, chips in lidar_change_chips/.

Run: `uv run python scripts/lidar_change_detection.py [--rims path.gpkg]`.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import xdem
from affine import Affine
from matplotlib.colors import ListedColormap
from rasterio.crs import CRS as RioCRS
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, rasterize, shapes
from rasterio.windows import from_bounds
from scipy.ndimage import label
from scipy.stats import norm
from shapely.geometry import shape as to_shape

from master_thesis.dh_uncertainty import (
    block_any,
    block_mean,
    calibration_factor,
    error_model,
    sigma_of_mean_parts,
    upsample,
)
from master_thesis.paths import FIELD_DATA, FIGURES, INTERIM, MANUAL, PROCESSED
from master_thesis.stable_ground import erode_valid, feature_mask, inliers_of, median, nmad
from master_thesis.stable_ground import snow_mask as blueness_snow

CRS = RioCRS.from_epsg(32632)
IN_DIR = INTERIM / "coregistered_20cm"
HS_DIR = IN_DIR / "hillshade"
SNOW_DIR = PROCESSED / "snow"
OUT_DIR = PROCESSED / "change_lidar"
CHIP_DIR = FIGURES / "lidar_change_chips"
RIMS = (MANUAL / "sinkhole_polygons.gpkg", "sinkholes")
RIM_EPOCH = "2025-08-20"  # the final inventory; other epochs in the file are unedited copies
F, RES20 = 5, 0.2
RES = F * RES20  # 1 m analysis grid
EPOCHS = ("20241025", "20250604", "20250820")
PRIMARY = "20250820_20241025"
PAIRS = [("20241025", "20250820"), ("20250604", "20250820"), ("20241025", "20250604")]
BLUENESS_FALLBACK = {"20241025", "20250604"}  # Aug: blueness flags bright rock, no fallback
# Snow mask 255 = no RGB ortho there (the orthos cover ~1/4 less than the LiDAR DSMs). Treated
# as not observable in every epoch, also Aug 2025 (no snow there where the mask can see): the
# DSM fringe beyond the ortho footprint is largely Terra interpolation, which produced metre-
# scale "change" patches along the east edge in a first run with Aug unknown = snow-free.
UNKNOWN_IS_SNOW_FREE: set[str] = set()
EDGE_OBS_M, EDGE_STABLE_M, FEATURE_BUFFER_M = 2.0, 5.0, 10.0
BAND_M = 1.5  # half-width of the band along each rim outline
MIN_OBS_FRAC = 0.5
DOLINE_EXCLUSION_M = 2.0  # patches "outside the dolines" start this far from a rim
# Conservative patch filter (1 m pixels): area, magnitude, area-mean significance
PATCH_MIN_M2 = 4.0
PATCH_MIN_MAX_ABS_DH = 0.3
PATCH_Z = 3.0
PATCH_MAX_EDGE_FRAC = 0.5
# Local test per doline: mean dh inside minus median dh in an annulus around it. Error
# components with ranges beyond LOCAL_MAX_RANGE_M are ~constant over that distance and cancel.
ANNULUS_M = (3.0, 15.0)
MIN_ANNULUS_M2 = 10.0
LOCAL_MAX_RANGE_M = 100.0
CLASS_NAMES = ["not observable: no data", "not observable: snow / no ortho", "no detectable change",
               "significant loss", "significant gain"]  # fmt: skip
CLASS_COLOURS = ["#d9d9d9", "#9ecae1", "#f7f7f7", "#d6604d", "#2166ac"]
AREAS_M2 = (1, 2, 5, 10, 25, 50, 100, 300, 1000)


@dataclass
class PairResult:
    pair: str
    dh20: np.ndarray  # NaN where not observable
    dh1: np.ndarray
    sigma1: np.ndarray
    lod1: np.ndarray
    cls1: np.ndarray
    cls20: np.ndarray
    params: pd.DataFrame
    k20: float
    summary: dict


def read20(path: Path, band: int = 1) -> np.ndarray:
    with rasterio.open(path) as src:
        a = src.read(band).astype("float32")
        if src.nodata is not None and not np.isnan(src.nodata):
            a[a == src.nodata] = np.nan
    return a


def write(name: str, arr: np.ndarray, profile: dict, **kw) -> Path:
    path = OUT_DIR / f"{name}.tif"
    p = profile | dict(count=1, compress="deflate", tiled=True, blockxsize=256,
                       blockysize=256, crs=CRS) | kw  # fmt: skip
    with rasterio.open(path, "w", **p) as dst:
        dst.write(arr.astype(p["dtype"]), 1)
        rs = Resampling.nearest if p["dtype"] == "uint8" else Resampling.average
        dst.build_overviews([2, 4, 8, 16, 32], rs)
    return path


def load_snow(ep: str, shape: tuple[int, int]) -> tuple[np.ndarray, str]:
    """Snow (or unknown) mask on the 20 cm grid, and where it came from."""
    f = SNOW_DIR / f"snow_{ep}.tif"
    if f.exists():
        with rasterio.open(f) as src:
            assert src.shape == shape and src.crs == CRS, f"{f} is not on the common grid"
            s = src.read(1)
        if ep in UNKNOWN_IS_SNOW_FREE:
            return s == 1, f"snow mask file ({f.name}), no ortho = snow-free"
        return s != 0, f"snow mask file ({f.name}), no ortho = unknown"
    if ep in BLUENESS_FALLBACK:
        with rasterio.open(IN_DIR / f"{ep}_terra_ppk_rgb_om.tif") as src:
            rgb = src.read([1, 2, 3]).astype("float32")
        m1 = blueness_snow(np.nan_to_num(block_mean(rgb, F)), RES)
        return upsample(m1, F, shape, fill=False), "blueness rule (fallback)"
    return np.zeros(shape, bool), "none"


def read_rims(path: Path, layer: str) -> gpd.GeoDataFrame:
    """Aug 2025 rim polygons (doline units), EPSG:32632. Sub-pit rims (`sub_pit` = yes)
    share the id of their multi rim and are left out; `uid` = the inventory id."""
    g = gpd.read_file(path, layer=layer).to_crs(CRS)
    if "epoch" in g:
        g = g[g["epoch"].astype(str) == RIM_EPOCH]
    if "sub_pit" in g:
        g = g[g["sub_pit"] != "yes"]
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    g["geometry"] = g.geometry.make_valid()
    assert g["id"].notna().all() and not g["id"].duplicated().any(), "rim ids not unique"
    g = g.sort_values("id").reset_index(drop=True)
    g["uid"] = g["id"].astype(int)
    g["area_m2"] = g.area
    return g


def window_mask(geom, tf20: Affine, shape: tuple[int, int]):
    """Slice and boolean mask (20 cm) of a geometry, on its bounding window only."""
    x0, y0, x1, y1 = geom.bounds
    c0, r0 = ~tf20 * (x0, y1)
    c1, r1 = ~tf20 * (x1, y0)
    r0, c0 = max(int(r0) - 1, 0), max(int(c0) - 1, 0)
    r1, c1 = min(int(np.ceil(r1)) + 1, shape[0]), min(int(np.ceil(c1)) + 1, shape[1])
    sl = np.s_[r0:r1, c0:c1]
    tf = tf20 * Affine.translation(c0, r0)
    m = geometry_mask([geom], out_shape=(r1 - r0, c1 - c0), transform=tf, invert=True)
    return sl, m


def lod_of_mean(area_m2: float, sigma_typ: float, params: pd.DataFrame, k20: float,
                max_range: float | None = None) -> float:  # fmt: skip
    """1-sigma error of a mean dh over an area. Below 1 m2 the 1 m pixel
    model doesn't apply; there the 20 cm pixel sigma is used (conservative)."""
    if area_m2 < RES**2:
        w = params["psill"] / params["psill"].sum()
        keep = params["range"] <= max_range if max_range is not None else w > -1
        return float(sigma_typ * k20 * np.sqrt(w[keep].sum()))
    return sigma_of_mean_parts(area_m2, sigma_typ, params, max_range)


def unit_stats(sl, m, ann, r: PairResult, sig1_up: np.ndarray, dh1_up: np.ndarray,
               snow20: np.ndarray, raw20: np.ndarray, sigma20: np.ndarray) -> dict:  # fmt: skip
    """Stats of one unit (rim or band) given its 20 cm window mask, plus the
    local version referenced to the annulus `ann` = (slice, mask) around it."""
    n = int(m.sum())
    dh = r.dh20[sl]
    obs = m & np.isfinite(dh)
    a_obs = float(obs.sum()) * RES20**2
    d = dh[obs]
    cls = r.cls20[sl]
    out = {"area_m2": n * RES20**2, "obs_frac": obs.sum() / max(n, 1),
           "snow_frac": float((m & snow20[sl]).sum()) / max(n, 1),
           "mean_dh_all_m": float(np.nanmean(raw20[sl][m])) if np.isfinite(raw20[sl][m]).any()
           else np.nan}  # fmt: skip
    if not d.size:
        return out | {"mean_dh_m": np.nan, "sigma_mean_m": np.nan, "z": np.nan}
    s_typ = float(np.nanmean(sigma20[sl][obs]))
    s_mean = lod_of_mean(a_obs, s_typ, r.params, r.k20)
    mean = float(d.mean())
    sig = sig1_up[sl] & obs
    gain, loss = sig & (cls == 4), sig & (cls == 3)
    out |= {
        "mean_dh_m": mean, "sigma_mean_m": s_mean, "z": mean / s_mean,
        "net_m3": float(d.sum()) * RES20**2, "net_sigma_m3": a_obs * s_mean,
        "gain_m3": float(dh[gain].sum()) * RES20**2, "loss_m3": float(dh[loss].sum()) * RES20**2,
        "sig_gain_area_m2": float(gain.sum()) * RES20**2,
        "sig_loss_area_m2": float(loss.sum()) * RES20**2,
        "max_sig_abs_dh_m": float(np.abs(dh1_up[sl][sig]).max()) if sig.any() else 0.0,
    }  # fmt: skip
    sla, ma = ann
    ref_obs = ma & np.isfinite(r.dh20[sla])
    a_ref = float(ref_obs.sum()) * RES20**2
    if a_ref >= MIN_ANNULUS_M2:
        ref = float(np.median(r.dh20[sla][ref_obs]))
        s_in = lod_of_mean(a_obs, s_typ, r.params, r.k20, LOCAL_MAX_RANGE_M)
        s_ref = lod_of_mean(a_ref, float(np.nanmean(sigma20[sla][ref_obs])), r.params, r.k20,
                            LOCAL_MAX_RANGE_M)  # fmt: skip
        s_loc = float(np.hypot(s_in, s_ref))
        out |= {"ref_area_m2": a_ref, "ref_dh_m": ref, "mean_dh_local_m": mean - ref,
                "sigma_local_m": s_loc, "z_local": (mean - ref) / s_loc}  # fmt: skip
    else:
        out |= {"ref_area_m2": a_ref, "mean_dh_local_m": np.nan, "z_local": np.nan}
    return out


def stable_base(tf1: Affine, shape1: tuple[int, int], rims: gpd.GeoDataFrame) -> np.ndarray:
    """Outside FEATURE_BUFFER_M of every mapped feature, old and new layers."""
    pts = [gpd.read_file(MANUAL / "Sinkholes.shp").geometry]
    field = FIELD_DATA / "fieldwork_annotations.gpkg"
    if field.exists():
        pts.append(gpd.read_file(field).geometry)
    feats = feature_mask(
        polygons=[rims.geometry, gpd.read_file(MANUAL / "Suspicious_Areas.shp").geometry],
        points=pts, transform=tf1, shape=shape1, crs=CRS, poly_buffer=FEATURE_BUFFER_M,
    )  # fmt: skip
    return ~feats


def snow_evidence(dh1: dict, lod1: dict) -> np.ndarray:
    """Bit flags from all three epochs: 1 jun_high, 2 oct_high, 4 aug_high (1 m)."""
    jo, aj, ao = (dh1[p] for p in ("20250604_20241025", "20250820_20250604", "20250820_20241025"))
    lj, la, lo = (lod1[p] for p in ("20250604_20241025", "20250820_20250604", "20250820_20241025"))
    with np.errstate(invalid="ignore"):
        jun = (jo > lj) & (-aj > la)
        octo = (-jo > lj) & (-ao > lo)
        aug = (ao > lo) & (aj > la)
    return (jun * 1 + octo * 2 + aug * 4).astype("uint8")


def patches(r: PairResult, excl1: np.ndarray, slope1: np.ndarray, flags1: np.ndarray,
            tf1: Affine, valid1: np.ndarray) -> gpd.GeoDataFrame:  # fmt: skip
    """Connected significant patches outside the dolines, with area-mean test."""
    near_edge = ~erode_valid(valid1, RES, 5.0)
    rows, geoms = [], []
    for code, sign in ((3, -1), (4, 1)):
        lab, n = label((r.cls1 == code) & ~excl1, structure=np.ones((3, 3)))
        if not n:
            continue
        idx = np.arange(1, n + 1)
        area = np.bincount(lab.ravel(), minlength=n + 1)[1:] * RES**2
        for i in idx[area >= PATCH_MIN_M2]:
            m = lab == i
            d = r.dh1[m]
            s_mean = lod_of_mean(float(m.sum()) * RES**2, float(np.mean(r.sigma1[m])), r.params,
                                 r.k20)  # fmt: skip
            rr, cc = np.nonzero(m)
            x, y = tf1 * (cc.mean() + 0.5, rr.mean() + 0.5)
            rows.append({
                "sign": "loss" if sign < 0 else "gain", "area_m2": float(m.sum()) * RES**2,
                "mean_dh_m": float(d.mean()), "max_abs_dh_m": float(np.abs(d).max()),
                "volume_m3": float(d.sum()) * RES**2, "sigma_mean_m": s_mean,
                "z": float(d.mean()) / s_mean, "x": x, "y": y,
                "median_slope_deg": float(np.nanmedian(slope1[m])),
                "near_edge_frac": float(near_edge[m].mean()),
                "jun_high_frac": float(((flags1[m] & 1) > 0).mean()),
                "oct_high_frac": float(((flags1[m] & 2) > 0).mean()),
                "aug_high_frac": float(((flags1[m] & 4) > 0).mean()),
            })  # fmt: skip
            sub = np.s_[rr.min() : rr.max() + 1, cc.min() : cc.max() + 1]
            tf = tf1 * Affine.translation(cc.min(), rr.min())
            polys = [to_shape(g) for g, v in shapes(m[sub].astype("uint8"), mask=m[sub],
                                                     transform=tf) if v]  # fmt: skip
            geoms.append(gpd.GeoSeries(polys).union_all())
    g = gpd.GeoDataFrame(rows, geometry=geoms, crs=CRS)
    if g.empty:
        return g
    g["kept"] = ((np.abs(g.z) > PATCH_Z) & (g.max_abs_dh_m > PATCH_MIN_MAX_ABS_DH)
                 & (g.near_edge_frac < PATCH_MAX_EDGE_FRAC))  # fmt: skip
    return g.sort_values("volume_m3", key=np.abs, ascending=False).reset_index(drop=True)


def run_pair(early: str, late: str, dsm20: dict, dsm1: dict, snow20: dict, snow1: dict,
             base1: np.ndarray, extra_snow1: np.ndarray, tf1: Affine) -> PairResult:  # fmt: skip
    pair = f"{late}_{early}"
    dh1 = dsm1[late] - dsm1[early]
    valid1 = np.isfinite(dh1)
    snowy1 = snow1[early] | snow1[late] | extra_snow1
    stable = inliers_of(dh1, base1 & ~snowy1 & erode_valid(valid1, RES, EDGE_STABLE_M), k=4.0)
    sigma1, slope1, *_, params = error_model(
        dh1, np.nanmean([dsm1[late], dsm1[early]], axis=0), stable, tf1, CRS, RES
    )
    sigma1 = np.where(valid1, sigma1, np.nan).astype("float32")
    raw_exceed = float((np.abs(dh1[stable]) > 1.96 * sigma1[stable]).mean())
    c = calibration_factor(dh1, sigma1, stable)
    sigma1 *= c
    lod1 = 1.96 * sigma1
    obs1 = erode_valid(valid1, RES, EDGE_OBS_M) & np.isfinite(sigma1)
    cls1 = np.zeros(dh1.shape, "uint8")
    cls1[obs1 & snowy1] = 1
    ok = obs1 & ~snowy1
    with np.errstate(invalid="ignore"):
        cls1[ok] = 2
        cls1[ok & (dh1 < -lod1)] = 3
        cls1[ok & (dh1 > lod1)] = 4

    shape20 = dsm20[late].shape
    raw20 = dsm20[late] - dsm20[early]
    cls20 = upsample(cls1, F, shape20, fill=0)
    cls20[(cls20 >= 2) & ~np.isfinite(raw20)] = 0
    cls20[(cls20 >= 2) & (snow20[early] | snow20[late])] = 1  # 20 cm snow mask, if finer
    dh20 = np.where(cls20 >= 2, raw20, np.nan).astype("float32")
    st20 = upsample(stable, F, shape20, fill=False) & np.isfinite(raw20)
    k20 = nmad(raw20[st20]) / nmad(dh1[stable])
    summary = {
        "pair": pair, "stable_px_1m": int(stable.sum()), "median_dh_stable_m": median(dh1[stable]),
        "nmad_stable_1m": nmad(dh1[stable]), "nmad_stable_20cm": nmad(raw20[st20]),
        "k20": k20, "sigma_calibration_c": c, "stable_exceed_uncalibrated": raw_exceed,
        "lod95_median_1m": median(lod1[ok]),
        "lod95_flat_1m": median(lod1[ok & (slope1 < 20)]),
        "lod95_steep_1m": median(lod1[ok & (slope1 > 40)]),
        "observable_frac": float(ok.sum() / max(valid1.sum(), 1)),
        "snow_frac": float((obs1 & snowy1).sum() / max(valid1.sum(), 1)),
        "sig_loss_frac": float((cls1 == 3).sum() / max(ok.sum(), 1)),
        "sig_gain_frac": float((cls1 == 4).sum() / max(ok.sum(), 1)),
        "stable_sig_frac": float((np.abs(dh1[stable]) > lod1[stable]).mean()),
    }  # fmt: skip
    for name, (_, p) in zip(("short", "long"), params.sort_values("range").iterrows(), strict=True):
        summary[f"range_{name}_m"], summary[f"psill_{name}"] = p["range"], p["psill"]
    s = summary
    print(f"  {pair}: NMAD {s['nmad_stable_1m']:.3f} m (20 cm {s['nmad_stable_20cm']:.3f}),"
          f" LoD95 1 m median {summary['lod95_median_1m']:.3f} m, observable "
          f"{summary['observable_frac']:.1%}", flush=True)  # fmt: skip
    return PairResult(pair, dh20, dh1, sigma1, lod1, cls1, cls20, params, k20, summary)


def detection_limits(r: PairResult, rims_sigma: float) -> list[dict]:
    """LoD95 of an area-mean dh (and the matching volume) for a range of areas
    (circles): absolute, and local (minus the annulus around it)."""
    s_typ = median(r.sigma1[r.cls1 >= 2])
    out = []
    for a in AREAS_M2:
        rad = np.sqrt(a / np.pi)
        a_ann = np.pi * ((rad + ANNULUS_M[1]) ** 2 - (rad + ANNULUS_M[0]) ** 2)
        local = np.hypot(lod_of_mean(a, rims_sigma, r.params, r.k20, LOCAL_MAX_RANGE_M),
                         lod_of_mean(a_ann, s_typ, r.params, r.k20, LOCAL_MAX_RANGE_M))  # fmt: skip
        for where, s1 in (("absolute, typical terrain", lod_of_mean(a, s_typ, r.params, r.k20)),
                          ("absolute, inside rims", lod_of_mean(a, rims_sigma, r.params, r.k20)),
                          ("local (doline minus surroundings)", local)):  # fmt: skip
            out.append({"pair": r.pair, "terrain": where, "area_m2": a,
                        "lod95_mean_dh_m": 1.96 * s1,
                        "lod95_volume_m3": 1.96 * s1 * a})  # fmt: skip
    return out


def hs_chip(path: Path, bnd, bands=(1,)) -> np.ndarray:
    with rasterio.open(path) as src:
        a = src.read(list(bands), window=from_bounds(*bnd, src.transform), boundless=True)
    return a.transpose(1, 2, 0).squeeze()


def chips(cands: gpd.GeoDataFrame, early: str, late: str, dh_path: Path, tag: str,
          rims: gpd.GeoDataFrame, per_sheet: int = 6) -> list[Path]:  # fmt: skip
    """Per candidate (needs a `label` column): hillshade early | late, RGB of all three
    epochs (snow check), dh (+-1 m). Candidate outline yellow, Aug 2025 rims magenta."""
    CHIP_DIR.mkdir(parents=True, exist_ok=True)
    titles = [f"hillshade {early}", f"hillshade {late}"] + [f"RGB {e}" for e in EPOCHS]
    titles.append(f"dh {late}-{early}, +-1 m")
    paths = []
    for k in range(0, len(cands), per_sheet):
        sub = cands.iloc[k : k + per_sheet]
        fig, axs = plt.subplots(len(sub), 6, figsize=(15, 2.7 * len(sub)), squeeze=False)
        for row, c in zip(axs, sub.itertuples(), strict=True):
            x0, y0, x1, y1 = c.geometry.bounds
            half = max(10.0, 0.75 * max(x1 - x0, y1 - y0))
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            bnd = (cx - half, cy - half, cx + half, cy + half)
            ims = [hs_chip(HS_DIR / f"{e}_terra_ppk_lidar_dsm_hillshade.tif", bnd)
                   for e in (early, late)]  # fmt: skip
            ims += [hs_chip(IN_DIR / f"{e}_terra_ppk_rgb_om.tif", bnd, (1, 2, 3)) for e in EPOCHS]
            ims.append(hs_chip(dh_path, bnd))
            ext = (bnd[0], bnd[2], bnd[1], bnd[3])
            for j, (ax, im) in enumerate(zip(row, ims, strict=True)):
                if j < 2:
                    ax.imshow(np.ma.masked_equal(im, 0), cmap="gray", extent=ext)
                elif j < 5:
                    ax.imshow(im, extent=ext)
                else:
                    ax.set_facecolor("#bbbbbb")
                    ax.imshow(im, cmap="RdBu", vmin=-1, vmax=1, extent=ext)
                rims.boundary.plot(ax=ax, color="magenta", lw=0.5)
                gpd.GeoSeries([c.geometry], crs=CRS).boundary.plot(ax=ax, color="yellow", lw=0.8)
                ax.set(xlim=ext[:2], ylim=ext[2:], xticks=[], yticks=[])
                ax.set_title(titles[j], fontsize=7)
            row[0].set_ylabel(c.label, fontsize=7)
        fig.tight_layout()
        p = CHIP_DIR / f"lidar_change_chips_{tag}_{k // per_sheet + 1:02d}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        paths.append(p)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rims", type=Path, default=RIMS[0], help="rim polygons (gpkg)")
    ap.add_argument("--layer", default=RIMS[1])
    ap.add_argument("--max-chips", type=int, default=18)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    dsm20, dsm1, snow20, snow1, snow_src = {}, {}, {}, {}, {}
    for ep in EPOCHS:
        dsm20[ep] = read20(IN_DIR / f"{ep}_terra_ppk_lidar_dsm.tif")
        dsm1[ep] = block_mean(dsm20[ep], F)
        snow20[ep], snow_src[ep] = load_snow(ep, dsm20[ep].shape)
        snow1[ep] = block_any(snow20[ep], F)
        print(f"  {ep}: snow source {snow_src[ep]}, {snow1[ep].mean():.1%} of the 1 m grid",
              flush=True)  # fmt: skip
    shape20, shape1 = dsm20["20250820"].shape, dsm1["20250820"].shape
    with rasterio.open(IN_DIR / "20250820_terra_ppk_lidar_dsm.tif") as src:
        prof20, tf20 = src.profile, src.transform
    tf1 = tf20 * Affine.scale(F)
    rims = read_rims(args.rims, args.layer)
    print(
        f"  {len(rims)} rims from {args.rims} ({rims['id'].notna().sum()} with an id)", flush=True
    )
    base1 = stable_base(tf1, shape1, rims)

    # pass 1: plain pairs -> LiDAR-internal snow evidence; pass 2: with June transients masked
    first = {f"{la}_{e}": run_pair(e, la, dsm20, dsm1, snow20, snow1, base1,
                                  np.zeros(shape1, bool), tf1) for e, la in PAIRS}  # fmt: skip
    flags1 = snow_evidence(
        {k: v.dh1 for k, v in first.items()}, {k: v.lod1 for k, v in first.items()}
    )
    jun_high = (flags1 & 1) > 0
    print(f"  LiDAR evidence: jun_high {jun_high.mean():.2%}, oct_high "
          f"{((flags1 & 2) > 0).mean():.2%}, aug_high {((flags1 & 4) > 0).mean():.2%} of grid",
          flush=True)  # fmt: skip
    write("lidar_snow_evidence", upsample(flags1, F, shape20, fill=0), prof20, dtype="uint8",
          nodata=None)  # fmt: skip
    del first
    results = {}
    for e, la in PAIRS:
        extra = jun_high if "20250604" in (e, la) else np.zeros(shape1, bool)
        results[f"{la}_{e}"] = run_pair(e, la, dsm20, dsm1, snow20, snow1, base1, extra, tf1)

    excl1 = rasterize([(g, 1) for g in rims.buffer(DOLINE_EXCLUSION_M)], out_shape=shape1,
                      transform=tf1, all_touched=True, fill=0).astype(bool)  # fmt: skip
    slope1 = xdem.terrain.get_terrain_attribute(dsm1["20250820"], "slope", resolution=RES)
    others = rims.buffer(DOLINE_EXCLUSION_M).union_all()
    annuli = [g.buffer(ANNULUS_M[1]).difference(g.buffer(ANNULUS_M[0])).difference(others)
              for g in rims.geometry]  # fmt: skip
    n_tests = len(rims)
    z_strict = float(norm.ppf(1 - 0.025 / n_tests))
    rim_rows, band_rows, pair_rows, lim_rows, cand_all = [], [], [], [], []
    gpkg = OUT_DIR / "lidar_change.gpkg"
    gpkg.unlink(missing_ok=True)
    for (early, late), (pair, r) in zip(PAIRS, results.items(), strict=True):
        dh_path = write(f"dh_{pair}", r.dh20, prof20, dtype="float32", nodata=np.nan, predictor=3)
        write(f"lod95_{pair}", upsample(r.lod1, F, shape20), prof20, dtype="float32",
              nodata=np.nan, predictor=3)  # fmt: skip
        write(f"class_{pair}", r.cls20, prof20, dtype="uint8", nodata=None)
        raw20 = dsm20[late] - dsm20[early]
        sigma20 = upsample(r.sigma1, F, shape20)
        sig1_up = upsample(r.cls1 >= 3, F, shape20, fill=False)
        dh1_up = upsample(r.dh1, F, shape20)
        snowp = (
            snow20[early]
            | snow20[late]
            | upsample(
                jun_high if "20250604" in pair else np.zeros(shape1, bool), F, shape20, fill=False
            )
        )
        flags20 = upsample(flags1, F, shape20, fill=0)
        for g, ann_geom in zip(rims.itertuples(), annuli, strict=True):
            ann = window_mask(ann_geom, tf20, shape20)
            sl, m = window_mask(g.geometry, tf20, shape20)
            row = {"pair": pair, "uid": g.uid, "id": g.id, "rim_area_m2": g.area_m2}
            row |= unit_stats(sl, m, ann, r, sig1_up, dh1_up, snowp, raw20, sigma20)
            fw = flags20[sl][m]
            row |= {f"{n}_frac": float(((fw & b) > 0).mean()) for n, b in
                    (("jun_high", 1), ("oct_high", 2), ("aug_high", 4))}  # fmt: skip
            rim_rows.append(row)
            band = g.geometry.boundary.buffer(BAND_M)
            sl, m = window_mask(band, tf20, shape20)
            b = unit_stats(sl, m, ann, r, sig1_up, dh1_up, snowp, raw20, sigma20)
            band_rows.append({"pair": pair, "uid": g.uid} | {f"band_{k}": v for k, v in b.items()})
        del raw20, sigma20, sig1_up, dh1_up, snowp, flags20
        rims_sigma = median(r.sigma1[excl1 & (r.cls1 >= 2)])
        lim_rows += detection_limits(r, rims_sigma)
        r.summary["sigma_median_in_rims_1m"] = rims_sigma
        pair_rows.append(r.summary)

        c = patches(r, excl1, slope1, flags1, tf1, np.isfinite(r.dh1) | (r.cls1 == 1))
        if not c.empty:
            c.insert(0, "pair", pair)
            c.insert(1, "cand", np.arange(1, len(c) + 1))
            c.to_file(gpkg, layer=f"patches_{pair}", driver="GPKG")
            kept = c[c.kept].head(args.max_chips if pair == "20250820_20241025" else 9).copy()
            if not kept.empty:
                kept["label"] = [f"patch #{q.cand} {q.sign}\n{q.area_m2:.0f} m2, mean "
                                 f"{q.mean_dh_m:+.2f} m\nmax {q.max_abs_dh_m:.2f} m, z {q.z:+.1f}"
                                 for q in kept.itertuples()]  # fmt: skip
                chips(kept, early, late, dh_path, f"patches_{pair}", rims)
            cand_all.append(c.drop(columns="geometry"))
        print(f"  {pair}: {len(c)} patches >= {PATCH_MIN_M2} m2 outside dolines, "
              f"{int(c.kept.sum()) if len(c) else 0} pass the filter", flush=True)  # fmt: skip

    stats = pd.DataFrame(rim_rows).merge(pd.DataFrame(band_rows), on=["pair", "uid"])
    # flags use the local test (doline minus surroundings); *_abs = absolute test, for reference
    for pre in ("", "band_"):
        ok = stats[f"{pre}obs_frac"] >= MIN_OBS_FRAC
        stats[f"{pre}sig95"] = ok & (stats[f"{pre}z_local"].abs() > 1.96)
        stats[f"{pre}sig_strict"] = ok & (stats[f"{pre}z_local"].abs() > z_strict)
        stats[f"{pre}sig95_abs"] = ok & (stats[f"{pre}z"].abs() > 1.96)
    stats.to_csv(FIGURES / "lidar_change_dolines.csv", index=False, float_format="%.4f")
    # chips of every doline flagged in the primary pair, for the visual check
    prim = stats[(stats.pair == PRIMARY) & (stats.sig95 | stats.band_sig95)]
    sel = rims.merge(prim, on="uid").sort_values("z_local")
    if not sel.empty:
        sel["label"] = [f"rim id {q.uid}\n{q.rim_area_m2:.0f} m2, "
                        f"obs {q.obs_frac:.0%}\nlocal {q.mean_dh_local_m:+.2f} m, "
                        f"z {q.z_local:+.1f}\nband {q.band_mean_dh_local_m:+.2f} m"
                        for q in sel.itertuples()]  # fmt: skip
        e, la = PRIMARY.split("_")[::-1]
        chips(sel, e, la, OUT_DIR / f"dh_{PRIMARY}.tif", f"dolines_{PRIMARY}", rims)
    for pair, s in stats.groupby("pair", sort=False):
        rims[["uid", "id", "geometry"]].merge(s.drop(columns=["id"]),
                                                       on="uid").to_file(
            gpkg, layer=f"dolines_{pair}", driver="GPKG")  # fmt: skip
    pairs = pd.DataFrame(pair_rows)
    tab = stats.groupby("pair", sort=False).agg(
        rims=("uid", "size"), obs_frac_mean=("obs_frac", "mean"),
        rims_obs_ge_50=("obs_frac", lambda s: int((s >= MIN_OBS_FRAC).sum())),
        sig95=("sig95", "sum"), sig_strict=("sig_strict", "sum"), sig95_abs=("sig95_abs", "sum"),
        band_sig95=("band_sig95", "sum"),
        band_sig_strict=("band_sig_strict", "sum"),
    )  # fmt: skip
    for pair in tab.index:
        s = stats[stats.pair == pair]
        tab.loc[pair, "sig95_loss"] = int((s.sig95 & (s.z_local < 0)).sum())
        tab.loc[pair, "sig95_gain"] = int((s.sig95 & (s.z_local > 0)).sum())
        tab.loc[pair, "band_sig95_loss"] = int((s.band_sig95 & (s.band_z_local < 0)).sum())
        tab.loc[pair, "band_sig95_gain"] = int((s.band_sig95 & (s.band_z_local > 0)).sum())
    pairs = pairs.merge(tab.reset_index(), on="pair")
    pairs["z_strict"] = z_strict
    pairs.to_csv(FIGURES / "lidar_change_pairs.csv", index=False, float_format="%.4f")
    lims = pd.DataFrame(lim_rows)
    lims.to_csv(FIGURES / "lidar_change_detection_limits.csv", index=False, float_format="%.4f")
    if cand_all:
        pd.concat(cand_all).to_csv(FIGURES / "lidar_change_patches.csv", index=False,
                                   float_format="%.3f")  # fmt: skip
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(pairs.round(3).T.to_string())
        print(lims.pivot_table(index="area_m2", columns=["pair", "terrain"],
                               values="lod95_mean_dh_m").round(3).to_string())  # fmt: skip
    pd.Series(snow_src).to_csv(FIGURES / "lidar_change_snow_sources.csv", header=["snow_source"])
    figures(results, stats, lims, rims, tf1)
    print(f"wrote {OUT_DIR}, {FIGURES}/lidar_change_*")


def figures(results: dict, stats: pd.DataFrame, lims: pd.DataFrame, rims: gpd.GeoDataFrame,
            tf1: Affine) -> None:  # fmt: skip
    """Class maps per pair; z per doline; detection limit vs area."""
    cmap = ListedColormap(CLASS_COLOURS)
    fig, axs = plt.subplots(len(results), 1, figsize=(12, 4.2 * len(results)))
    for ax, (pair, r) in zip(axs, results.items(), strict=True):
        h, w = r.cls1.shape
        ext = (tf1.c, tf1.c + w * tf1.a, tf1.f + h * tf1.e, tf1.f)
        ax.imshow(r.cls1, cmap=cmap, vmin=-0.5, vmax=4.5, extent=ext, interpolation="nearest")
        rims.boundary.plot(ax=ax, color="k", lw=0.4)
        s = r.summary
        ax.set_title(f"{pair.replace('_', ' minus ')}: observable {s['observable_frac']:.0%}, "
                     f"snow {s['snow_frac']:.0%}, LoD95 (1 m px) {s['lod95_median_1m']:.2f} m",
                     fontsize=9)  # fmt: skip
        ax.set(xticks=[], yticks=[])
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="0.5") for c in CLASS_COLOURS]
    axs[0].legend(handles, CLASS_NAMES, fontsize=7, loc="lower left", ncol=5)
    fig.tight_layout()
    fig.savefig(FIGURES / "lidar_change_classes.png", dpi=130)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    colours = dict(zip(results, ["#1b6ca8", "#e08214", "#7b3294"], strict=True))
    for pair, s in stats.groupby("pair", sort=False):
        s = s[s.obs_frac >= MIN_OBS_FRAC]
        s = s.sort_values("area_m2")
        ax1.scatter(s.area_m2, s.mean_dh_local_m, s=10, color=colours[pair], alpha=0.7,
                    label=f"{pair.replace('_', ' - ')} (n={len(s)})")  # fmt: skip
        ax1.plot(s.area_m2, 1.96 * s.sigma_local_m, color=colours[pair], lw=0.8)
        ax1.plot(s.area_m2, -1.96 * s.sigma_local_m, color=colours[pair], lw=0.8)
    ax1.axhline(0, c="k", lw=0.5)
    ax1.set(xscale="log", xlabel="rim area [m2]",
            ylabel="mean dh inside rim minus surroundings [m]",
            title="Doline mean dh (>= 50 % observable), lines +-LoD95")  # fmt: skip
    ax1.legend(fontsize=7)
    for (pair, terrain), lim in lims.groupby(["pair", "terrain"], sort=False):
        ax2.plot(lim.area_m2, lim.lod95_mean_dh_m, color=colours[pair],
                 ls={"absolute, typical terrain": "-", "absolute, inside rims": "--"}.get(
                     terrain, ":"), marker="o", ms=3,
                 label=f"{pair.replace('_', ' - ')}, {terrain}")  # fmt: skip
    q = rims.area_m2.quantile([0.25, 0.5, 0.75])
    ax2.axvspan(q[0.25], q[0.75], color="0.9", zorder=0, label="rim area, IQR")
    ax2.axvline(q[0.5], color="0.6", lw=0.8)
    ax2.set(xscale="log", yscale="log", xlabel="area [m2]",
            ylabel="smallest detectable mean dh (LoD95) [m]",
            title="Detection limit of an area-mean height change")  # fmt: skip
    ax2.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIGURES / "lidar_change_dolines.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
