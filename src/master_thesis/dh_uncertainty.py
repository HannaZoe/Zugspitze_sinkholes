"""Error model for elevation differences (dh), after Hugonnet et al. (2022).

Shared by scripts/uncertainty_lod.py (LoD maps per epoch pair) and
scripts/change_at_dolines.py (change and volume per doline). Works on 1 m
grids: 20 cm rasters averaged 5x5.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xdem
from affine import Affine
from rasterio.crs import CRS
from rasterio.enums import Resampling


def load_avg(path: Path, factor: int = 5) -> tuple[np.ndarray, Affine]:
    """Read all bands of a raster block-averaged by `factor`, nodata -> NaN."""
    with rasterio.open(path) as src:
        shape = (src.count, src.height // factor, src.width // factor)
        arr = src.read(out_shape=shape, resampling=Resampling.average).astype("float32")
        if src.nodata is not None and not np.isnan(src.nodata):
            arr[arr == src.nodata] = np.nan
        tf = src.transform * Affine.scale(src.width / shape[2], src.height / shape[1])
    return arr, tf


def block_mean(a: np.ndarray, factor: int = 5, min_valid: float = 0.5) -> np.ndarray:
    """NaN-aware mean over exact factor x factor blocks of the last two axes.

    Unlike `load_avg` the coarse grid nests exactly in the fine one (trailing
    rows/columns that don't fill a block are dropped), so results can be
    pasted back pixel for pixel with `upsample`. Blocks with less than
    `min_valid` finite pixels become NaN.
    """
    h, w = (a.shape[-2] // factor) * factor, (a.shape[-1] // factor) * factor
    b = (
        a[..., :h, :w]
        .astype("float32")
        .reshape(*a.shape[:-2], h // factor, factor, w // factor, factor)
    )
    n = np.isfinite(b).sum(axis=(-3, -1))
    with np.errstate(invalid="ignore"):
        m = np.nansum(b, axis=(-3, -1)) / np.maximum(n, 1)
    m[n < min_valid * factor**2] = np.nan
    return m


def block_any(mask: np.ndarray, factor: int = 5) -> np.ndarray:
    """True for every factor x factor block that holds at least one True pixel."""
    h, w = (mask.shape[0] // factor) * factor, (mask.shape[1] // factor) * factor
    return mask[:h, :w].reshape(h // factor, factor, w // factor, factor).any(axis=(1, 3))


def upsample(a: np.ndarray, factor: int, shape: tuple[int, int], fill=np.nan) -> np.ndarray:
    """Coarse grid from `block_mean` / `block_any` back onto the fine grid (nearest)."""
    up = np.repeat(np.repeat(a, factor, axis=0), factor, axis=1)
    out = np.full(shape, fill, dtype=up.dtype)
    out[: up.shape[0], : up.shape[1]] = up
    return out


def error_model(dh: np.ndarray, dem_mean: np.ndarray, stable: np.ndarray, tf: Affine,
                crs: CRS, res: float = 1.0):  # fmt: skip
    """Per-pixel sigma(slope, max curvature) and the variogram of dh / sigma.

    Returns sigma, slope, the 1D/2D binning table and the empirical variogram
    plus the fitted Gaussian + spherical model parameters.
    """
    slope, maxc = xdem.terrain.get_terrain_attribute(
        dem_mean, attribute=["slope", "max_curvature"], resolution=res
    )
    # passed as a raster: xdem 0.2.3 takes the pixel size only from a raster here
    dh_r = xdem.DEM.from_array(dh, tf, crs, nodata=-9999.0)
    sigma, binning, _ = xdem.spatialstats.infer_heteroscedasticity_from_stable(
        dh_r, [slope, maxc], stable_mask=stable, list_var_names=["slope", "maxc"]
    )
    sigma = sigma.get_nanarray() if hasattr(sigma, "get_nanarray") else sigma
    emp, params, _ = xdem.spatialstats.infer_spatial_correlation_from_stable(
        dh, ["Gaussian", "Spherical"], stable_mask=stable, errors=sigma, gsd=res,
        subsample=2000, n_variograms=5, random_state=42,
    )  # fmt: skip
    return sigma, slope, binning, emp, params


def sigma_of_mean(area_m2: float, sigma_typ: float, params: pd.DataFrame) -> float:
    """1-sigma error of the mean dh over an area, via the effective sample count."""
    if not area_m2 > 0:
        return np.nan
    n_eff = xdem.spatialstats.number_effective_samples(area_m2, params)
    return float(sigma_typ / np.sqrt(max(n_eff, 1.0)))


def calibration_factor(dh: np.ndarray, sigma: np.ndarray, stable: np.ndarray) -> float:
    """Factor c so that 95 % of stable pixels satisfy |dh| <= 1.96 c sigma.

    sigma(slope, curvature) comes from binned NMADs, which ignore heavy tails
    and long-wavelength residuals; when the variogram of dh / sigma has a
    total sill well above 1 the pixel LoD95 is too optimistic. Never < 1.
    """
    z = np.abs(dh[stable] / sigma[stable])
    z = z[np.isfinite(z)]
    return max(float(np.quantile(z, 0.95) / 1.96), 1.0)


def sigma_of_mean_parts(
    area_m2: float, sigma_typ: float, params: pd.DataFrame, max_range: float | None = None
) -> float:
    """1-sigma error of a mean dh over an area, component by component.

    var = sigma_typ^2 * sum_k w_k / n_eff,k(area), w_k = psill_k / total sill.
    `sigma_typ` is the total (calibrated) pixel sigma. xdem's
    `number_effective_samples` normalises the sills away, so a total sill > 1
    is lost there; here it is carried by sigma_typ. Components with range >
    `max_range` are dropped: they are near-constant over a doline and its
    surroundings and cancel in a local difference (mean inside - mean around).
    """
    if not area_m2 > 0:
        return np.nan
    w = params["psill"] / params["psill"].sum()
    var = 0.0
    for i in range(len(params)):
        if max_range is not None and params["range"].iloc[i] > max_range:
            continue
        n_eff = xdem.spatialstats.number_effective_samples(float(area_m2), params.iloc[[i]])
        var += float(w.iloc[i]) / max(n_eff, 1.0)
    return float(sigma_typ * np.sqrt(var))
