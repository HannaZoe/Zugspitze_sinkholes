"""Snow masks from RGB, multispectral and thermal orthos on the common 20 cm grid.

No sensor in this project has a SWIR band, so the classic NDSI (green - SWIR,
Dozier 1989; Hall et al. 1995) cannot be computed. What is left:

- RGB (every epoch): the blue band, the classic snow feature of camera images
  (Salvatori et al. 2011; Haerer et al. 2013/2016, tested at the Zugspitze), and
  blueness (B - R) / (B + R): snow is neutral-to-blue, limestone neutral-to-warm.
- Visible/NIR (Altum 2024/25 has B G R RE NIR, Mavic 3M 2026 G R RE NIR):
  (G - NIR) / (G + NIR), the NDSI stand-in used for PlanetScope (Aberle et al.
  2025). Snow reflects less at 840 nm than in the visible, rock slightly more.
- Thermal (Altum LWIR, Mavic 3T): a snow surface cannot be warmer than 0 deg C,
  sunlit rock in summer is far warmer.

Two ways to a mask, depending on what an epoch offers:

- `valley_threshold` on the blue band: needs a separate bright snow mode in
  the histogram (works for most DOP years; never invents snow without one).
- `seeds_from_ms` + `train_rgb` / `predict_rgb`: where a multispectral flight
  exists, the physical indices label confident snow / no-snow pixels (both
  indices must agree), and a classifier on RGB features learns from them. Shaded
  snow is labelled by NIR and temperature, not by brightness, so the RGB model
  sees it.

All arrays are band-first and already on the common grid.
"""

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks
from skimage.filters import threshold_otsu

NODATA = 255


def rgb_features(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Brightness, blue band and blueness of a (3, H, W) RGB array (0-255 scale)."""
    r, g, b = (band.astype("float32") for band in rgb[:3])
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    return {
        "blue": b,
        "brightness": (r + g + b) / 3,
        "blueness": (b - r) / np.maximum(b + r, 1),
        "saturation": (mx - mn) / np.maximum(mx, 1),
    }


def normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype("float32"), b.astype("float32")
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a - b) / (a + b)


def otsu(values: np.ndarray, nbins: int = 256) -> float:
    """Otsu (1979) threshold of the finite values."""
    v = values[np.isfinite(values)]
    return float(threshold_otsu(v, nbins=nbins))


def valley_threshold(
    values: np.ndarray, bins: int = 256, sigma: float = 2.0, prominence: float = 0.5
) -> float | None:
    """Histogram minimum between the main mode and a separate bright (snow) mode.

    The blue-band histogram of a partly snow-covered image has a bright snow
    mode next to the rock mode; the threshold is the lowest point of the
    smoothed log-histogram between the two (the valley idea behind the
    camera blue-band methods, Salvatori et al. 2011, and Prewitt & Mendelsohn
    1966). Returns None when there is no separate bright mode, i.e. no
    detectable snow: unlike Otsu, this never invents a split in a one-mode image.
    """
    v = values[np.isfinite(values)]
    h, edges = np.histogram(v, bins=bins)
    # zero-padded so a mode piled up at the clipping value counts as a peak
    hs = ndimage.gaussian_filter1d(np.log10(np.pad(h, 3) + 1.0), sigma, mode="constant")[3:-3]
    peaks, _ = find_peaks(np.pad(hs, 1), prominence=prominence)
    peaks -= 1
    centre = np.searchsorted(edges, np.median(v)) - 1
    upper = peaks[peaks > centre]
    if upper.size == 0 or peaks.size < 2:
        return None
    snow_peak = upper[-1]
    lower = peaks[peaks < snow_peak]
    if lower.size == 0:
        return None
    main = lower[np.argmax(hs[lower])]
    valley = main + int(np.argmin(hs[main : snow_peak + 1]))
    return float(edges[valley + 1])


def otsu_separability(values: np.ndarray, t: float) -> float:
    """Between-class / total variance at threshold t (Otsu's eta, 0..1).

    High (> ~0.7) for a clean two-mode histogram, lower when Otsu just splits
    one mode in two (a snow-free scene).
    """
    v = values[np.isfinite(values)]
    lo, hi = v[v <= t], v[v > t]
    if lo.size == 0 or hi.size == 0:
        return 0.0
    w0, w1 = lo.size / v.size, hi.size / v.size
    return float(w0 * w1 * (lo.mean() - hi.mean()) ** 2 / v.var())


def stratify(
    feat: dict[str, np.ndarray],
    valid: np.ndarray,
    q: float = 0.15,
    q_top: float | None = 0.01,
) -> np.ndarray:
    """Sampling strata for the reference points (uint8, 0 = nodata).

    5 brightest (top q_top of the blue band, so rare snow in nearly snow-free
    epochs gets sampled at all; None = no stratum 5), 1 bright (top q of the blue band, not 5),
    2 bluish (top q of blueness), 3 dark (bottom q of brightness), 4 the rest.
    Quantiles per epoch, fixed before any snow threshold is chosen.
    """
    b, bl, y = feat["blue"], feat["blueness"], feat["brightness"]
    tb = np.quantile(b[valid], 1 - q)
    tbl = np.quantile(bl[valid], 1 - q)
    ty = np.quantile(y[valid], q)
    s = np.full(valid.shape, 4, "uint8")
    s[y <= ty] = 3
    s[bl >= tbl] = 2
    s[b >= tb] = 1
    if q_top is not None:
        s[b >= np.quantile(b[valid], 1 - q_top)] = 5
    s[~valid] = 0
    return s


def clean(mask: np.ndarray, valid: np.ndarray, min_px: int = 25) -> np.ndarray:
    """Drop snow and holes smaller than min_px (25 px = 1 m2 at 20 cm)."""
    lab, n = ndimage.label(mask)
    if n:
        sizes = np.bincount(lab.ravel())
        keep = sizes >= min_px
        keep[0] = False
        mask = keep[lab]
    holes, n = ndimage.label(~mask & valid)
    if n:
        sizes = np.bincount(holes.ravel())
        fill = sizes < min_px
        fill[0] = False
        mask = mask | fill[holes]
    return mask & valid


def rgb_stack(feat: dict[str, np.ndarray], window_px: int = 5) -> np.ndarray:
    """(H, W, 6) classifier input: the four RGB features plus 1 m means of
    brightness and blueness (local context: shaded snow sits inside snow)."""
    ctx = [ndimage.uniform_filter(feat[k], window_px) for k in ("brightness", "blueness")]
    keys = ("blue", "brightness", "blueness", "saturation")
    return np.stack([feat[k] for k in keys] + ctx, axis=-1).astype("float32")


def seeds_from_ms(
    nd_gn: np.ndarray, lwir: np.ndarray, valid: np.ndarray, erode_px: int = 5
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Confident snow / no-snow pixels from (G - NIR)/(G + NIR) and surface temperature.

    Otsu on each index (both are clearly two-moded in the snowy epochs), a pixel
    is a seed only if both agree, and seeds are eroded by `erode_px` so the
    0.5-1 m warping of the multispectral orthos does not leak across edges.
    """
    ok = valid & np.isfinite(nd_gn) & np.isfinite(lwir)
    t_nd, t_lw = otsu(nd_gn[ok][::7]), otsu(lwir[ok][::7])
    snow = ok & (nd_gn > t_nd) & (lwir < t_lw)
    rock = ok & (nd_gn < t_nd) & (lwir > t_lw)
    st = np.ones((3, 3), bool)
    snow = ndimage.binary_erosion(snow, st, iterations=erode_px)
    rock = ndimage.binary_erosion(rock, st, iterations=erode_px)
    info = {
        "t_nd_gn": t_nd,
        "t_lwir": t_lw,
        "eta_nd_gn": otsu_separability(nd_gn[ok][::7], t_nd),
        "eta_lwir": otsu_separability(lwir[ok][::7], t_lw),
        "agree": float(((nd_gn > t_nd) == (lwir < t_lw))[ok].mean()),
    }
    return snow, rock, info


def train_rgb(x: np.ndarray, snow: np.ndarray, rock: np.ndarray, n: int = 100_000, seed: int = 0):
    """Gradient-boosted trees on RGB features at up to n seeds per class."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(seed)
    idx = []
    for m in (rock, snow):
        flat = np.flatnonzero(m)
        idx.append(rng.choice(flat, min(n, flat.size), replace=False))
    xs = x.reshape(-1, x.shape[-1])
    xt = np.concatenate([xs[i] for i in idx])
    yt = np.concatenate([np.zeros(idx[0].size), np.ones(idx[1].size)])
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
    return model.fit(xt, yt)


def predict_rgb(model, x: np.ndarray, valid: np.ndarray, block: int = 1024) -> np.ndarray:
    """P(snow) per pixel, NaN outside valid, in row blocks."""
    prob = np.full(valid.shape, np.nan, "float32")
    for r0 in range(0, valid.shape[0], block):
        v = valid[r0 : r0 + block]
        if v.any():
            prob[r0 : r0 + block][v] = model.predict_proba(x[r0 : r0 + block][v])[:, 1]
    return prob


def stratified_accuracy(
    pred: np.ndarray, truth: np.ndarray, strata: np.ndarray, weights: dict[int, float]
) -> dict[str, float]:
    """Area-weighted accuracy from a stratified sample (Olofsson et al. 2014).

    pred/truth are bool per sample point, strata the stratum id per point,
    weights the area share of each stratum. Returns overall accuracy, snow
    user's accuracy (precision), producer's accuracy (recall), F1 and the
    estimated true snow fraction.
    """
    p = np.zeros((2, 2))
    for h, w in weights.items():
        s = strata == h
        if s.sum() == 0:
            continue
        for i in (0, 1):
            for j in (0, 1):
                p[i, j] += w * ((pred[s] == i) & (truth[s] == j)).mean()
    tot = p.sum()
    p /= tot if tot else 1
    ua = p[1, 1] / p[1].sum() if p[1].sum() else np.nan
    pa = p[1, 1] / p[:, 1].sum() if p[:, 1].sum() else np.nan
    f1 = 2 * ua * pa / (ua + pa) if np.isfinite(ua) and np.isfinite(pa) and ua + pa else np.nan
    return {
        "oa": p[0, 0] + p[1, 1],
        "ua_snow": ua,
        "pa_snow": pa,
        "f1_snow": f1,
        "snow_frac_ref": p[:, 1].sum(),
        "snow_frac_map": p[1].sum(),
    }
