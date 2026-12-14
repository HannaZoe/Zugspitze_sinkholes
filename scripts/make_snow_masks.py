"""Snow masks for every image epoch (UAV and Bavarian DOP20), with validation.

    uv run python scripts/make_snow_masks.py sample   # reference points + chip sheets
    uv run python scripts/make_snow_masks.py run      # masks, polygons, validation, figure

`sample` draws a stratified random sample per epoch and renders image chips
for visual labelling. The labels go into the `label` column of
`processed/snow/reference_points.csv` (snow / no / unsure) BEFORE any
threshold is looked at; `run` refuses to validate unlabelled points.

All rasters: EPSG:32632, the 20 cm grid of `interim/coregistered_20cm/`.
"""

import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw
from rasterio import features
from scipy import ndimage
from shapely.geometry import shape

from master_thesis import snow
from master_thesis.paths import FIGURES, INTERIM, PROCESSED

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC = INTERIM / "coregistered_20cm"
OUT = PROCESSED / "snow"
CRS = "EPSG:32632"
SEED = 20261209
N_PER_STRATUM = 15
TUNE_FRACTION = 1 / 3

M26 = "_20cm_local_coregistration.tif"
EPOCHS: dict[str, dict[str, str]] = {
    "20241025": {"rgb": "20241025_terra_ppk_rgb_om.tif", "ms": "20241025_agisoft_rtk_ms_om.tif"},
    "20250604": {"rgb": "20250604_terra_ppk_rgb_om.tif", "ms": "20250604_agisoft_rtk_ms_om.tif"},
    "20250820": {"rgb": "20250820_terra_ppk_rgb_om.tif"},
    "20260827": {
        "rgb": f"20260827_terra_rtk_rgb_om{M26}",
        "ms": f"20260827_terra_rtk_ms_om{M26}",
        "tir": f"20260827_terra_rtk_thermal_ir_om{M26}",
    },
    **{
        d[:4]: {"rgb": f"bavaria_dop20_{d}.tif"}
        for d in [
            "2006-07-02",
            "2009-09-01",
            "2012-07-27",
            "2015-07-01",
            "2018-09-11",
            "2020-07-08",  # 2020-09-09 is a byte copy of this one
            "2022-06-12",
            "2024-07-30",
        ]
    },
}


def read_rgb(name: str) -> tuple[np.ndarray, np.ndarray, rasterio.Affine]:
    """RGB as float32 (3, H, W) on 0-255 and its valid mask."""
    with rasterio.open(SRC / name) as src:
        assert src.crs.to_string() == CRS, src.crs
        a = src.read().astype("float32")
        transform = src.transform
    rgb = np.nan_to_num(a[:3])
    valid = np.isfinite(a[:3]).all(0) & (rgb.sum(0) > 0)
    if a.shape[0] == 4 and src.dtypes[0] == "uint8":
        valid &= a[3] > 0
    return rgb, valid, transform


# ---------------------------------------------------------------- sample


def chip(rgb: np.ndarray, row: int, col: int, half: int = 40, zoom: int = 2) -> Image.Image:
    """Raw and contrast-stretched view of a window around (row, col), crosshair at centre."""
    h, w = rgb.shape[1:]
    r0, c0 = row - half, col - half
    win = np.zeros((3, 2 * half, 2 * half), "float32")
    rs, cs = max(r0, 0), max(c0, 0)
    re, ce = min(r0 + 2 * half, h), min(c0 + 2 * half, w)
    win[:, rs - r0 : re - r0, cs - c0 : ce - c0] = rgb[:, rs:re, cs:ce]
    raw = np.clip(win, 0, 255)
    lo, hi = np.percentile(raw[raw > 0], [2, 98]) if (raw > 0).any() else (0, 255)
    st = np.clip((raw - lo) / max(hi - lo, 1), 0, 1) ** 0.7 * 255
    panels = []
    for arr in (raw, st):
        im = Image.fromarray(arr.astype("uint8").transpose(1, 2, 0)).resize(
            (2 * half * zoom,) * 2, Image.NEAREST
        )
        d = ImageDraw.Draw(im)
        c, g, L = half * zoom + zoom // 2, 2 * zoom, 6 * zoom
        for a0, a1 in ((c - g - L, c - g), (c + g, c + g + L)):
            d.line([(a0, c), (a1, c)], fill=(255, 0, 0), width=1)
            d.line([(c, a0), (c, a1)], fill=(255, 0, 0), width=1)
        panels.append(im)
    out = Image.new("RGB", (panels[0].width * 2 + 4, panels[0].height), (255, 255, 255))
    out.paste(panels[0], (0, 0))
    out.paste(panels[1], (panels[0].width + 4, 0))
    return out


def draw(
    rng: np.random.Generator, strata: np.ndarray, s: int, n: int, epoch: str, start: int, transform
) -> list[dict]:
    rr, cc = np.nonzero(strata == s)
    pick = rng.choice(rr.size, n, replace=False)
    out = []
    for k, i in enumerate(rng.permutation(pick)):
        x, y = transform * (cc[i] + 0.5, rr[i] + 0.5)
        out.append(
            {
                "pid": f"{epoch}_{start + k:02d}",
                "epoch": epoch,
                "row": rr[i],
                "col": cc[i],
                "x": round(x, 2),
                "y": round(y, 2),
                "drawn_from": s,
                "split": "tune" if rng.random() < TUNE_FRACTION else "test",
                "label": "",
            }
        )
    return out


def round1(rng: np.random.Generator, strata: np.ndarray, epoch: str, transform) -> list[dict]:
    pts = []
    for s in (1, 2, 3, 4):
        rr, cc = np.nonzero(strata == s)
        pick = rng.choice(rr.size, N_PER_STRATUM, replace=False)
        pts += [(s, rr[i], cc[i]) for i in pick]
    out = []
    for k, i in enumerate(rng.permutation(len(pts))):  # blind: not grouped by stratum
        s, r, c = pts[i]
        x, y = transform * (c + 0.5, r + 0.5)
        out.append(
            {
                "pid": f"{epoch}_{k:02d}",
                "epoch": epoch,
                "row": r,
                "col": c,
                "x": round(x, 2),
                "y": round(y, 2),
                "drawn_from": s,
                "split": "tune" if rng.random() < TUNE_FRACTION else "test",
                "label": "",
            }
        )
    return out


def save_sheets(rgb: np.ndarray, pts: list[dict], stem: str) -> None:
    sheets = OUT / "reference_chips"
    sheets.mkdir(exist_ok=True)
    for sheet in range(0, len(pts), 20):
        chips = [(p["pid"], chip(rgb, p["row"], p["col"])) for p in pts[sheet : sheet + 20]]
        cw, ch = chips[0][1].size
        img = Image.new("RGB", (4 * (cw + 10), 5 * (ch + 18)), (255, 255, 255))
        d = ImageDraw.Draw(img)
        for j, (pid, im) in enumerate(chips):
            x0, y0 = (j % 4) * (cw + 10), (j // 4) * (ch + 18)
            d.text((x0 + 2, y0 + 2), pid, fill=(0, 0, 0))
            img.paste(im, (x0, y0 + 16))
        img.save(sheets / f"{stem}_{sheet // 20}.png")


def sample() -> None:
    """Round 1: 15 points from each of strata 1-4 (shuffled, so the chips are blind).

    Round 2 (added after round 1 was labelled, because round 1 caught no snow
    in 2018 and almost none in Aug 2025 / 2026): 10 points from stratum 5, the
    top 1 % of the blue band. Existing points and labels are kept; strata and
    weights are recomputed for all points in `run`.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "reference_points.csv"
    old = pd.read_csv(path, dtype={"epoch": str}) if path.exists() else None
    rows = []
    rng1 = np.random.default_rng(SEED)  # round 1: one stream across all epochs
    for e, (epoch, files) in enumerate(EPOCHS.items()):
        rgb, valid, transform = read_rgb(files["rgb"])
        feat = snow.rgb_features(rgb)
        if old is None:
            rows += round1(rng1, snow.stratify(feat, valid, q_top=None), epoch, transform)
            save_sheets(rgb, [r for r in rows if r["epoch"] == epoch], epoch)
            continue
        strata = snow.stratify(feat, valid)
        if not (old.drawn_from[old.epoch == epoch] == 5).any():
            rng = np.random.default_rng([SEED, e, 5])
            pts = draw(rng, strata, 5, 10, epoch, 60, transform)
            save_sheets(rgb, pts, f"{epoch}_top")
            rows += pts
        print(epoch, "new points", sum(r["epoch"] == epoch for r in rows))
    new = pd.DataFrame(rows)
    pd.concat([old, new]).to_csv(path, index=False) if old is not None else new.to_csv(
        path, index=False
    )


# ------------------------------------------------------------------- run

MS_SEEDED = {"20241025", "20250604"}  # Altum flights: NIR + LWIR seeds
DH = {  # later minus earlier; snow in the earlier epoch shows as negative dh
    "20241025": "dh_20250820_20241025.tif",
    "20250604": "dh_20250820_20250604.tif",
}
ND_2026 = -0.04  # hand-set, see docstring of mask_2026
TIR_MAX = 5.0  # deg C; snow is <= 0, generous for 3T accuracy and mixed pixels
MIN_PX = 25  # 1 m2 at 20 cm
# P(snow) cut-off of the RGB model, picked on the tune split (0.5/0.7/0.9 tried):
# 0.5 leaves speckle on bright limestone where Oct 2024 has no Altum coverage
P_SNOW = 0.9


def date_of(epoch: str) -> str:
    name = EPOCHS[epoch]["rgb"]
    return epoch if len(epoch) == 8 else name.split("_")[2][:10].replace("-", "")


def read(name: str) -> np.ndarray:
    with rasterio.open(SRC / name) as src:
        assert src.crs.to_string() == CRS, src.crs
        return src.read().astype("float32")


def mask_valley(feat: dict, valid: np.ndarray) -> tuple[np.ndarray, dict]:
    """Blue band above the valley to the snow mode (sigma 2 bins, else 1 bin)."""
    b = feat["blue"][::3, ::3][valid[::3, ::3]]
    for sigma in (2.0, 1.0):
        t = snow.valley_threshold(b, sigma=sigma)
        if t is not None:
            return valid & (feat["blue"] > t), {"t_blue": t, "sigma": sigma}
    return np.zeros_like(valid), {"t_blue": np.nan, "sigma": np.nan}


def mask_ms_seeded(epoch: str, feat: dict, valid: np.ndarray) -> tuple[np.ndarray, dict]:
    """Altum (B G R RE NIR LWIR, band order checked on vegetation) seeds -> RGB model.

    LWIR is stored in centi-Kelvin (MicaSense convention; 264-292 K here).
    """
    a = read(EPOCHS[epoch]["ms"])
    ms_ok = (a[:5] > 0).all(0)
    nd = np.where(ms_ok, snow.normalized_difference(a[1], a[4]), np.nan)
    lwir = np.where(ms_ok, a[5] / 100 - 273.15, np.nan)
    seed_snow, seed_rock, info = snow.seeds_from_ms(nd, lwir, valid & ms_ok)
    x = snow.rgb_stack(feat)
    model = snow.train_rgb(x, seed_snow, seed_rock)
    prob = snow.predict_rgb(model, x, valid)
    info |= {
        "seed_snow_px": int(seed_snow.sum()),
        "seed_rock_px": int(seed_rock.sum()),
        "ms_cover": float((ms_ok & valid).sum() / valid.sum()),
    }
    return valid & (prob > P_SNOW), info | {"_nd": nd, "_lwir": lwir, "_model": model}


def mask_2026(feat: dict, valid: np.ndarray) -> tuple[np.ndarray, dict]:
    """Mavic 3M green/NIR index on bright pixels, thermal (Mavic 3T) as a check.

    The only hand-set threshold: snow covers < 0.1 % of this epoch, so neither
    Otsu nor a histogram valley can find it (Otsu on the index splits rock from
    vegetation). (G - NIR)/(G + NIR) > -0.04 sits between the rock mode
    (median -0.18, 99th percentile -0.09) and the one visible snow patch
    (median -0.004); the 3M reflectance is biased by changing light (Elio), so
    the physical sign criterion (> 0) would miss half the patch.
    """
    a = read(EPOCHS["20260827"]["ms"])  # green, red, rededge, nir (band descriptions)
    nd = snow.normalized_difference(a[0], a[3])
    t_b = snow.otsu(feat["blue"][::3, ::3][valid[::3, ::3]])
    m = valid & np.isfinite(nd) & (nd > ND_2026) & (feat["blue"] > t_b)
    tir = read(EPOCHS["20260827"]["tir"])[0]
    # thermal veto: a patch whose Mavic 3T median is above TIR_MAX is not snow
    lab, n = ndimage.label(m)
    med = ndimage.median(np.nan_to_num(tir, nan=-99), lab, np.arange(1, n + 1))
    covered = ndimage.mean(np.isfinite(tir), lab, np.arange(1, n + 1))
    warm = np.concatenate([[False], (covered > 0.5) & (med > TIR_MAX)])
    vetoed = int(m[warm[lab]].sum())
    m &= ~warm[lab]
    return m, {"t_nd_gn": ND_2026, "t_blue": t_b, "tir_vetoed_px": vetoed, "_tir": tir}


def write_mask(mask: np.ndarray, valid: np.ndarray, transform, date: str) -> Path:
    from rasterio.enums import Resampling

    out = np.where(valid, mask.astype("uint8"), snow.NODATA).astype("uint8")
    path = OUT / f"snow_{date}.tif"
    tmp = OUT / f".snow_{date}.tmp.tif"
    profile = {
        "driver": "GTiff",
        "dtype": "uint8",
        "count": 1,
        "height": out.shape[0],
        "width": out.shape[1],
        "crs": CRS,
        "transform": transform,
        "nodata": snow.NODATA,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
    }
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(out, 1)
        dst.update_tags(1, values="0 no snow, 1 snow, 255 nodata")
    with rasterio.open(tmp, "r+") as dst:
        dst.build_overviews([2, 4, 8, 16, 32], Resampling.nearest)
    os.replace(tmp, path)  # atomic: readers never see a half-written mask
    return path


def polygons(mask: np.ndarray, transform, date: str) -> gpd.GeoDataFrame:
    geoms = [
        shape(g)
        for g, v in features.shapes(mask.astype("uint8"), mask=mask, transform=transform)
        if v == 1
    ]
    gdf = gpd.GeoDataFrame({"epoch": [date] * len(geoms)}, geometry=geoms, crs=CRS)
    gdf["area_m2"] = gdf.area.round(2)
    return gdf[gdf.area_m2 >= 1.0].reset_index(drop=True)


def dh_check(epoch: str, mask: np.ndarray, valid: np.ndarray) -> dict:
    """Snow raises the surface: earlier minus Aug 2025 (taken as snow-free) per class."""
    with rasterio.open(PROCESSED / "change_20cm" / DH[epoch]) as src:
        up = -src.read(1)  # earlier minus Aug 2025
    ok = valid & np.isfinite(up)
    out = {}
    for name, sel in (("mask", ok & mask), ("nomask", ok & ~mask)):
        v = up[sel]
        out |= {
            f"dh_median_{name}": float(np.median(v)) if v.size else np.nan,
            f"dh_gt015_{name}": float((v > 0.15).mean()) if v.size else np.nan,
        }
    proxy = up > 0.3  # 'clearly raised' as a crude independent snow proxy
    out["proxy_raised_in_mask"] = float((proxy & mask)[ok].sum() / max(proxy[ok].sum(), 1))
    return out


def accuracy_rows(epoch: str, pts: pd.DataFrame, pred: np.ndarray, weights: dict) -> list[dict]:
    rows = []
    rng = np.random.default_rng(1)
    for split in ("test", "all"):
        p = pts if split == "all" else pts[pts.split == "test"]
        keep = p.label != "unsure"
        pr = pred[p.index[keep]]
        tr = (p.label[keep] == "snow").values
        st = p.stratum[keep].values
        acc = snow.stratified_accuracy(pr, tr, st, weights)
        boots = []
        for _ in range(500):
            idx = np.concatenate(
                [rng.choice(np.flatnonzero(st == h), (st == h).sum()) for h in np.unique(st)]
            )
            boots.append(snow.stratified_accuracy(pr[idx], tr[idx], st[idx], weights))
        b = pd.DataFrame(boots)
        rows.append(
            {
                "epoch": date_of(epoch),
                "split": split,
                "n": int(keep.sum()),
                "n_unsure": int((~keep).sum()),
                "n_snow_ref": int(tr.sum()),
                "tp": int((pr & tr).sum()),
                "fp": int((pr & ~tr).sum()),
                "fn": int((~pr & tr).sum()),
                **{k: round(v, 3) for k, v in acc.items()},
                "oa_ci95": f"{b.oa.quantile(0.025):.2f}-{b.oa.quantile(0.975):.2f}",
                "f1_ci95": f"{b.f1_snow.quantile(0.025):.2f}-{b.f1_snow.quantile(0.975):.2f}",
            }
        )
    return rows


def run() -> None:
    ref = pd.read_csv(OUT / "reference_points.csv", dtype={"epoch": str})
    assert ref.label.isin(["snow", "no", "unsure"]).all(), "label every point first"
    acc_rows, info_rows, layers, panels, models = [], [], {}, {}, {}
    for epoch, files in EPOCHS.items():
        date = date_of(epoch)
        rgb, valid, transform = read_rgb(files["rgb"])
        feat = snow.rgb_features(rgb)
        strata = snow.stratify(feat, valid)
        weights = {h: float((strata == h).sum() / valid.sum()) for h in (1, 2, 3, 4, 5)}
        pts = ref[ref.epoch == epoch].copy()
        pts["stratum"] = strata[pts.row, pts.col]
        candidates = {"valley_blue": mask_valley(feat, valid)}
        if epoch in MS_SEEDED:
            candidates["ms_seeded_rgb"] = mask_ms_seeded(epoch, feat, valid)
            models[epoch] = candidates["ms_seeded_rgb"][1]["_model"]
            final = "ms_seeded_rgb"
        elif epoch == "20250820":
            # same Zenmuse L1 camera as Jun 2025, no multispectral flight: reuse the
            # Jun 2025 model (the Oct 2024 one flags bright limestone, 6/68 FP)
            prob = snow.predict_rgb(models["20250604"], snow.rgb_stack(feat), valid)
            candidates["transfer_jun2025"] = (valid & (prob > P_SNOW), {})
            final = "transfer_jun2025"
        elif epoch == "20260827":
            candidates["nd_gn_2026"] = mask_2026(feat, valid)
            final = "nd_gn_2026"
        else:
            final = "valley_blue"
        for method, (raw, info) in candidates.items():
            mask = snow.clean(raw, valid, MIN_PX)
            pred = np.zeros(len(ref), bool)
            pred[pts.index] = mask[pts.row, pts.col]
            for r in accuracy_rows(epoch, pts, pred, weights):
                acc_rows.append({"method": method, "final": method == final, **r})
            row = {
                "epoch": date,
                "method": method,
                "final": method == final,
                "snow_frac_valid": round(float(mask[valid].mean()), 4),
                "snow_area_m2": round(float(mask.sum()) * 0.04, 0),
                "valid_area_ha": round(float(valid.sum()) * 0.04 / 1e4, 2),
                **{k: v for k, v in info.items() if not k.startswith("_")},
            }
            if method == final and epoch in DH:
                row |= dh_check(epoch, mask, valid)
            if method == final and "_tir" in info:
                t = info["_tir"]
                m = mask & np.isfinite(t)
                row |= {
                    "tir_px_in_mask": int(m.sum()),
                    "tir_median_in_mask": float(np.median(t[m])) if m.any() else np.nan,
                }
            if method == final and "_lwir" in info:
                lw = info["_lwir"]
                m = mask & np.isfinite(lw)
                row |= {
                    "lwir_median_mask": float(np.median(lw[m])),
                    "lwir_median_nomask": float(np.median(lw[valid & ~mask & np.isfinite(lw)])),
                }
            info_rows.append(row)
            if method == final:
                write_mask(mask, valid, transform, date)
                layers[date] = polygons(mask, transform, date)
                k = 8
                panels[date] = (rgb[:, ::k, ::k].copy(), mask[::k, ::k], valid[::k, ::k])
            print(date, method, "final" if method == final else "", row["snow_frac_valid"])
    FIGURES.mkdir(parents=True, exist_ok=True)
    acc = pd.DataFrame(acc_rows)
    acc.to_csv(FIGURES / "snow_validation.csv", index=False)
    pd.DataFrame(info_rows).to_csv(FIGURES / "snow_mask_runs.csv", index=False)
    tmp = OUT / ".snow_masks.tmp.gpkg"
    tmp.unlink(missing_ok=True)
    for date, gdf in layers.items():
        gdf.to_file(tmp, layer=f"snow_{date}", driver="GPKG")
    os.replace(tmp, OUT / "snow_masks.gpkg")
    overview(panels, acc[acc.final & (acc.split == "test")].set_index("epoch"))


def overview(panels: dict, acc: pd.DataFrame) -> None:
    fig, axs = plt.subplots(4, 3, figsize=(15, 13.5))
    for ax, (date, (rgb, mask, valid)) in zip(axs.flat, panels.items(), strict=True):
        img = np.clip(np.nan_to_num(rgb), 0, 255).astype("uint8").transpose(1, 2, 0)
        img[~valid] = 255
        ax.imshow(img)
        over = np.zeros((*mask.shape, 4))
        over[mask] = (1.0, 0.0, 0.85, 0.55)
        ax.imshow(over)
        a = acc.loc[date]
        ax.set_title(
            f"{date}  snow {100 * mask[valid].mean():.1f} %  OA {a.oa:.2f}  F1 {a.f1_snow:.2f}",
            fontsize=10,
        )
        ax.set_axis_off()
    fig.suptitle("Snow masks (magenta) over the orthophotos; accuracy on held-out test points")
    fig.tight_layout()
    fig.savefig(FIGURES / "snow_masks_overview.png", dpi=130)


if __name__ == "__main__":
    {"sample": sample, "run": run}[sys.argv[1]]()
