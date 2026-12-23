"""Spatial distribution of the Aug 2025 dolines as a point pattern (RQ1, part 1).

Description only (results); no genesis. Points = centroids of the final Aug
2025 rims (sub-pits left out; nested dolines keep their own rim), observation
window W = the Aug 2025 LiDAR footprint (where the inventory could find
dolines). Covariates on a 2 m grid inside W, EPSG:32632:
- lithology from the dGK25 (bedrock = Wettersteinkalk; moraine = Holocene and
  Wurm local till; debris = slope debris and debris flow);
- elevation (DGM1, m NHN) and regional slope (DGM1 smoothed with a 25 m
  Gaussian, as morphometry.py);
- distance to the dGK25 faults (meaningful on bedrock only: faults are drawn
  on outcropping bedrock);
- inside the LIA glacier outline (Reinthaler & Paul 2025).

1. First order (intensity): density per lithology class (exact Poisson
   intervals); density against slope, elevation and fault distance in bins,
   for all of W and for bedrock only; kernel density map (Gaussian, BW_M,
   edge-corrected by the kernel mass inside W). Inhomogeneous Poisson models
   log lambda = X beta on the grid (Poisson regression of cell counts),
   compared by AIC (simplest model within 2 AIC of the best); coefficient
   intervals from a spatial block bootstrap (BLOCK_M blocks), because
   clustering makes Wald intervals too narrow.
2. Second order (interaction): translation-corrected L(r) - r and pair
   correlation g(r) (Epanechnikov kernel, Stoyan bandwidth) against
   simulations from (a) complete spatial randomness in the window and (b) the
   best inhomogeneous Poisson model of part 1 (Monte Carlo goodness-of-fit
   test; the homogeneous estimators are used as test statistics because the
   inhomogeneous ones weight by 1/lambda and become unstable where the fitted
   intensity is near zero). Global extreme rank length envelopes and p-values
   from N_SIM simulations (Myllymaki et al. 2017). Run for the whole window
   and for bedrock only (Wettersteinkalk, slope model). Excess pairs under (b)
   = clustering beyond lithology / slope / elevation. Window set covariance
   by FFT. Small-r inhibition is expected: dolines are areas, not points.
   Sensitivity: bedrock dolines >= SENS_DIAM_M only (small dolines are the
   hardest to map and could be found preferentially next to known ones).
3. Groups (descriptive): DBSCAN on the centroids, eps = the EPS_PCT th
   percentile of the nearest-neighbour distance, MIN_PTS points; group
   hulls with size, long axis and elongation. Pair azimuths of all pairs
   closer than eps (axial, 0-180 deg) against the same pairs in patterns
   simulated from the window Poisson model.
4. Marks: diameter, depth and type of dolines in groups vs isolated ones
   (random labelling, N_PERM permutations).

Outputs (Master_Thesis):
- outputs/figures/doline_distribution_*.csv, doline_distribution_20250820.png
- data/processed/distribution/doline_groups_dbscan_20250820.gpkg (points with
  group id, group hulls)

    uv run python scripts/doline_distribution.py
"""

import sys

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import chi2, rankdata
from shapely.geometry import MultiPoint
from sklearn.cluster import DBSCAN
from sklearn.linear_model import PoissonRegressor

from master_thesis.paths import FIGURES, MANUAL, PROCESSED

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import nested_depressions as nd  # noqa: E402

CRS = "EPSG:32632"
EPOCH, TAG = "2025-08-20", "20250820"
RES = 2.0  # m, covariate grid
SMOOTH_M = 25.0  # Gaussian sigma for the regional slope, as morphometry.py
BW_M = 30.0  # kernel density bandwidth
BLOCK_M = 200.0
N_BOOT = 500
N_SIM = 2499  # Myllymaki et al. 2017 recommend 2499 for one test function
N_PERM = 4999
R = np.arange(2.0, 151.0, 1.0)  # m
SENS_DIAM_M = 3.0  # sensitivity: are the larger dolines clustered too?
EPS_PCT = 75  # DBSCAN eps = this percentile of the nearest-neighbour distance
MIN_PTS = 3
SEED = 20261223
OUT = PROCESSED / "distribution"
LITHO = {"Wettersteinkalk": "bedrock", "Moräne": "moraine", "Lokalmoräne": "moraine",
         "Hangschutt": "debris", "Murablagerung": "debris"}  # fmt: skip
CLASSES = ("bedrock", "moraine", "debris")
BLUE, ORANGE, AQUA, GREY, TEXT, TEXT2 = (
    "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666")  # fmt: skip
rng = np.random.default_rng(SEED)


# ---------------------------------------------------------------- data
def load() -> dict:
    fp = gpd.read_file(PROCESSED / "uav_footprints.gpkg", layer="footprints").to_crs(CRS)
    win = fp[fp.flight.str.startswith("Aug 2025")].geometry.iloc[0]
    x0, y0, x1, y1 = win.bounds
    x0, y0 = np.floor(x0 / RES) * RES, np.floor(y0 / RES) * RES
    w, h = int(np.ceil((x1 - x0) / RES)), int(np.ceil((y1 - y0) / RES))
    tf = rasterio.transform.from_origin(x0, y0 + h * RES, RES, RES)
    mask = rasterize([(win, 1)], (h, w), transform=tf, dtype="uint8").astype(bool)

    units = gpd.read_file(PROCESSED / "geology" / "dgk25_vector.gpkg", layer="units").to_crs(CRS)
    units["cls"] = [next(v for k, v in LITHO.items() if u.startswith(k)) for u in units.unit]
    litho = rasterize([(g, CLASSES.index(c) + 1) for g, c in zip(units.geometry, units.cls,
                                                                  strict=True)],
                      (h, w), transform=tf, dtype="uint8").astype(int) - 1  # fmt: skip
    faults = gpd.read_file(PROCESSED / "geology" / "dgk25_vector.gpkg", layer="faults").to_crs(CRS)
    pad = 300  # m, so faults just outside W still count
    ftf = rasterio.transform.from_origin(x0 - pad, y0 + h * RES + pad, RES, RES)
    fh, fw = h + int(2 * pad / RES), w + int(2 * pad / RES)
    fr = rasterize([(g, 1) for g in faults.geometry], (fh, fw), transform=ftf, dtype="uint8")
    fdist = (
        ndimage.distance_transform_edt(fr == 0)[
            int(pad / RES) : int(pad / RES) + h, int(pad / RES) : int(pad / RES) + w
        ]
        * RES
    )
    gl = gpd.read_file(PROCESSED / "glacial" / "glacier_outlines.gpkg").to_crs(CRS)
    lia = rasterize([(gl[gl.glacier.str.contains("LIA")].geometry.union_all(), 1)], (h, w),
                    transform=tf, dtype="uint8").astype(bool)  # fmt: skip

    z1, tf1 = nd.load_dgm_1m()
    elev = np.full((h, w), np.nan, "f4")
    reproject(z1, elev, src_transform=tf1, src_crs=CRS, dst_transform=tf, dst_crs=CRS,
              resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)  # fmt: skip
    valid = np.isfinite(elev)
    filled = np.where(valid, elev, 0)
    wgt = ndimage.gaussian_filter(valid.astype(float), SMOOTH_M / RES)
    zs = ndimage.gaussian_filter(filled, SMOOTH_M / RES) / np.where(wgt > 0.2, wgt, np.nan)
    gy, gx = np.gradient(zs, RES)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    mask &= np.isfinite(slope) & (litho >= 0)

    pg = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg")
    pg = pg[(pg.epoch == EPOCH) & (pg.sub_pit != "yes") & pg.id.isin(pts.id)].copy()
    pg["id"] = pg.id.astype(int)
    pg = pg.merge(pts[["id", "type"]], on="id", how="left", suffixes=("_rim", ""))
    sig = pd.read_csv(FIGURES / f"doline_signatures_{TAG}.csv")[["id", "diam_m", "max_depth_m"]]
    pg = pg.merge(sig, on="id", how="left").reset_index(drop=True)
    xy = np.c_[pg.centroid.x, pg.centroid.y]
    col, row = ~tf * (xy[:, 0], xy[:, 1])
    rc = np.c_[np.floor(row).astype(int), np.floor(col).astype(int)]
    return {"win": win, "tf": tf, "mask": mask, "litho": litho, "fdist": fdist, "lia": lia,
            "elev": elev, "slope": slope, "pg": pg, "xy": xy, "rc": rc}  # fmt: skip


def at(d: dict, a: np.ndarray) -> np.ndarray:
    return a[d["rc"][:, 0], d["rc"][:, 1]]


def poisson_ci(k: int, area_ha: float) -> tuple[float, float]:
    lo = chi2.ppf(0.025, 2 * k) / 2 if k else 0.0
    return lo / area_ha, chi2.ppf(0.975, 2 * k + 2) / 2 / area_ha


# ---------------------------------------------------------------- first order
def density_tables(d: dict) -> pd.DataFrame:
    cell_ha = RES**2 / 1e4
    rows = []

    def add(var, label, cells, pts):
        k, a = int(pts.sum()), cells.sum() * cell_ha
        lo, hi = poisson_ci(k, a)
        rows.append({"variable": var, "class": label, "n": k, "area_ha": round(a, 2),
                     "per_ha": round(k / a, 2) if a else np.nan,
                     "ci_lo": round(lo, 2), "ci_hi": round(hi, 2)})  # fmt: skip

    m = d["mask"]
    add("all", "window", m, np.ones(len(d["xy"]), bool))
    lp = at(d, d["litho"])
    for i, c in enumerate(CLASSES):
        add("lithology", c, m & (d["litho"] == i), lp == i)
    bed, bedp = m & (d["litho"] == 0), lp == 0
    lia_p = at(d, d["lia"])
    for lab, cm, pm in (("inside LIA", d["lia"], lia_p), ("outside LIA", ~d["lia"], ~lia_p)):
        add("LIA, all", lab, m & cm, pm)
        add("LIA, bedrock", lab, bed & cm, bedp & pm)
    bins = {"slope_deg": (d["slope"], [0, 5, 10, 15, 20, 25, 30, 90]),
            "elevation_m": (d["elev"], [2250, 2300, 2325, 2350, 2375, 2400, 2450, 2600]),
            "fault_dist_m": (d["fdist"], [0, 10, 25, 50, 100, 200, 1e4])}  # fmt: skip
    for var, (arr, edges) in bins.items():
        vp = at(d, arr)
        for dom, cm, pm in (("all", m, np.ones(len(vp), bool)), ("bedrock", bed, bedp)):
            if var == "fault_dist_m" and dom == "all":
                continue
            for a, b in zip(edges[:-1], edges[1:], strict=True):
                add(f"{var}, {dom}", f"{a:g}-{b:g}", cm & (arr >= a) & (arr < b),
                    pm & (vp >= a) & (vp < b))  # fmt: skip
    return pd.DataFrame(rows)


def kde(d: dict) -> np.ndarray:
    h, w = d["mask"].shape
    pts = np.zeros((h, w))
    np.add.at(pts, (d["rc"][:, 0], d["rc"][:, 1]), 1)
    s = BW_M / RES
    num = ndimage.gaussian_filter(pts, s, mode="constant")
    den = ndimage.gaussian_filter(d["mask"].astype(float), s, mode="constant")
    lam = num / np.where(den > 0.05, den, np.nan) / RES**2 * 1e4  # per ha
    return np.where(d["mask"], lam, np.nan)


def design(d: dict, terms: tuple[str, ...], sel: np.ndarray) -> np.ndarray:
    cols = []
    if "litho" in terms:
        cols += [(d["litho"][sel] == 1), (d["litho"][sel] == 2)]
    if "slope" in terms:
        s = d["slope"][sel] / 10
        cols += [s, s**2]
    if "elev" in terms:
        cols += [(d["elev"][sel] - 2350) / 50]
    if "lia" in terms:
        cols += [d["lia"][sel]]
    return np.column_stack(cols).astype(float) if cols else np.zeros((sel.sum(), 0))


def names(terms: tuple[str, ...]) -> list[str]:
    out = []
    if "litho" in terms:
        out += ["moraine vs bedrock", "debris vs bedrock"]
    if "slope" in terms:
        out += ["slope (per 10 deg)", "slope^2"]
    if "elev" in terms:
        out += ["elevation (per 50 m)"]
    if "lia" in terms:
        out += ["inside LIA"]
    return out


def fit(x: np.ndarray, y: np.ndarray, area: float) -> PoissonRegressor:
    m = PoissonRegressor(alpha=0.0, max_iter=3000, tol=1e-10)
    if x.shape[1] == 0:
        x = np.zeros((len(y), 1))
    return m.fit(x, y / area, sample_weight=np.full(len(y), area))


def loglik(m, x, y, area) -> float:
    mu = m.predict(x if x.shape[1] else np.zeros((len(y), 1))) * area
    return float(np.sum(y * np.log(np.where(y > 0, mu, 1)) - mu))


MODELS = {"null": (), "lithology": ("litho",), "lithology + slope": ("litho", "slope"),
          "lithology + slope + elevation": ("litho", "slope", "elev"),
          "lithology + slope + elevation + LIA": ("litho", "slope", "elev", "lia")}  # fmt: skip
MODELS_BED = {"null": (), "slope": ("slope",), "slope + elevation": ("slope", "elev"),
              "slope + elevation + LIA": ("slope", "elev", "lia")}  # fmt: skip


def poisson_models(d: dict, sel: np.ndarray, models: dict, label: str):
    """Poisson models of the cell counts inside sel; AIC table, block-bootstrap
    rate ratios of the best model, and its intensity (per m2)."""
    counts = np.zeros(sel.shape)
    np.add.at(counts, (d["rc"][:, 0], d["rc"][:, 1]), 1)
    y, area = counts[sel], RES**2
    rr, cc = np.nonzero(sel)
    xs, ys = d["tf"] * (cc + 0.5, rr + 0.5)
    blocks = np.floor(xs / BLOCK_M).astype(int) * 100000 + np.floor(ys / BLOCK_M).astype(int)
    ub, binv = np.unique(blocks, return_inverse=True)
    members = [np.flatnonzero(binv == b) for b in range(len(ub))]
    rows, coef_rows = [], []
    for name, terms in models.items():
        x = design(d, terms, sel)
        ll = loglik(fit(x, y, area), x, y, area)
        k = x.shape[1] + 1
        rows.append({"window": label, "model": name, "k": k, "loglik": round(ll, 1),
                     "AIC": round(2 * k - 2 * ll, 1)})  # fmt: skip
    t = pd.DataFrame(rows)
    t["dAIC"] = (t.AIC - t.AIC.min()).round(1)
    best_name = t[t.dAIC <= 2].sort_values(["k", "AIC"]).model.iloc[0]
    terms = models[best_name]
    x = design(d, terms, sel)
    m = fit(x, y, area)
    boot = []
    for _ in range(N_BOOT):
        idx = np.concatenate([members[b] for b in rng.integers(0, len(ub), len(ub))])
        if y[idx].sum() >= 10:
            boot.append(fit(x[idx], y[idx], area).coef_)
    boot = np.array(boot)
    for j, nm in enumerate(names(terms)):
        coef_rows.append({"window": label, "model": best_name, "term": nm,
                          "coef": round(m.coef_[j], 3), "rate_ratio": round(np.exp(m.coef_[j]), 2),
                          "ci_lo": round(np.exp(np.percentile(boot[:, j], 2.5)), 2),
                          "ci_hi": round(np.exp(np.percentile(boot[:, j], 97.5)), 2),
                          "n_blocks": len(ub)})  # fmt: skip
    lam = np.full(sel.shape, np.nan)
    lam[sel] = m.predict(x if x.shape[1] else np.zeros((len(y), 1)))
    return t, pd.DataFrame(coef_rows), lam


# ---------------------------------------------------------------- second order
def set_cov(mask: np.ndarray) -> np.ndarray:
    """Area (m2) of W intersected with W shifted by each lag, lag grid centred."""
    h, w = mask.shape
    f = np.fft.rfft2(mask.astype(float), s=(2 * h, 2 * w))
    g = np.fft.irfft2(f * np.conj(f), s=(2 * h, 2 * w))
    return np.fft.fftshift(np.maximum(g, 0)) * RES**2


def pair_stats(xy: np.ndarray, gam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Translation-corrected L(r) - r and pair correlation g(r) (homogeneous
    estimators, lambda^2 = n(n - 1) / |W|^2; Epanechnikov kernel, Stoyan bandwidth)."""
    area, n = gam.max(), len(xy)
    iu = np.triu_indices(n, 1)
    dx = (xy[:, None, 0] - xy[None, :, 0])[iu]
    dy = (xy[:, None, 1] - xy[None, :, 1])[iu]
    dist = np.hypot(dx, dy)
    keep = dist <= R[-1] + 10
    dx, dy, dist = dx[keep], dy[keep], dist[keep]
    ci = gam.shape[1] // 2 + np.rint(dx / RES).astype(int)
    ri = gam.shape[0] // 2 - np.rint(dy / RES).astype(int)
    wgt = 2.0 * area**2 / (n * (n - 1) * gam[ri, ci])
    k = np.array([wgt[dist <= r].sum() for r in R])
    hb = 0.15 / np.sqrt(n / area)
    u = (R[:, None] - dist[None, :]) / hb
    ker = np.where(np.abs(u) < 1, 0.75 * (1 - u**2) / hb, 0)
    g = (ker * wgt[None, :]).sum(1) / (2 * np.pi * R)
    return np.sqrt(k / np.pi) - R, g


def simulate(lam: np.ndarray, n: int, tf, mask: np.ndarray) -> np.ndarray:
    p = np.where(mask, np.nan_to_num(lam), 0).ravel()
    cells = rng.choice(p.size, n, p=p / p.sum())
    r, c = np.divmod(cells, mask.shape[1])
    x, y = tf * (c + rng.random(n), r + rng.random(n))
    return np.c_[x, y]


def envelope(obs: np.ndarray, sims: np.ndarray) -> dict:
    """Global extreme rank length (ERL) envelope and p-value (Myllymaki et al.
    2017): pointwise two-sided ranks, curves ordered lexicographically by their
    sorted ranks; envelope = range of the 95 % least extreme curves."""
    allc = np.vstack([obs, sims])
    n = len(allc)
    lo = rankdata(allc, axis=0, method="average")
    rk = np.sort(np.minimum(lo, n + 1 - lo), axis=1)
    order = np.lexsort(rk.T[::-1])
    pos = np.empty(n, int)
    pos[order] = np.arange(n)
    keep = pos >= int(np.floor(0.05 * n))
    return {"lo": allc[keep].min(0), "hi": allc[keep].max(0), "p": (pos <= pos[0]).sum() / n}


def second_order(d: dict, cases: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Observed L and g against simulations from each null model (CSR, or the
    fitted inhomogeneous Poisson model as a Monte Carlo goodness-of-fit test)."""
    out, res = [], {}
    for case in cases:
        mask, xy = case["mask"], d["xy"][case["idx"]]
        gam, n = set_cov(mask), len(xy)
        sim_lam = mask.astype(float) if case["lam"] is None else np.where(mask, case["lam"], 0)
        lo_, go_ = pair_stats(xy, gam)
        ls, gs = [], []
        for _ in range(N_SIM):
            a, b = pair_stats(simulate(sim_lam, n, d["tf"], mask), gam)
            ls.append(a)
            gs.append(b)
        ls, gs = np.array(ls), np.array(gs)
        el, eg = envelope(lo_, ls), envelope(go_, gs)
        res[case["name"]] = {"L": lo_, "g": go_, "envL": el, "envg": eg, "g_mean": gs.mean(0)}
        out.append({"test": case["name"], "n": n, "area_ha": round(mask.sum() * RES**2 / 1e4, 1),
                    "p_L": round(el["p"], 4), "p_g": round(eg["p"], 4),
                    "g_above_envelope_m": ranges(R[go_ > eg["hi"]]),
                    "g_below_envelope_m": ranges(R[go_ < eg["lo"]]),
                    "L_above_envelope_m": ranges(R[lo_ > el["hi"]]),
                    **{f"g_{r}m": round(float(np.interp(r, R, go_)), 2) for r in (5, 10, 25, 50)},
                    **{f"g_{r}m_null_mean": round(float(np.interp(r, R, gs.mean(0))), 2)
                       for r in (5, 10, 25, 50)},
                    **{f"g_{r}m_env_hi": round(float(np.interp(r, R, eg["hi"])), 2)
                       for r in (5, 10, 25)}})  # fmt: skip
        print(out[-1], flush=True)
    return pd.DataFrame(out), res


def ranges(r: np.ndarray) -> str:
    if not len(r):
        return "none"
    parts, start = [], r[0]
    for a, b in zip(r[:-1], r[1:], strict=True):
        if b - a > 1.5:
            parts.append(f"{start:g}-{a:g}")
            start = b
    parts.append(f"{start:g}-{r[-1]:g}")
    return ", ".join(parts)


# ---------------------------------------------------------------- groups, azimuths, marks
def axial_stats(theta_deg: np.ndarray) -> tuple[float, float]:
    t = np.radians(2 * theta_deg)
    c, s = np.cos(t).mean(), np.sin(t).mean()
    return float(np.degrees(np.arctan2(s, c)) / 2 % 180), float(np.hypot(c, s))


def pair_azimuths(xy: np.ndarray, eps: float) -> np.ndarray:
    iu = np.triu_indices(len(xy), 1)
    dx = (xy[:, None, 0] - xy[None, :, 0])[iu]
    dy = (xy[:, None, 1] - xy[None, :, 1])[iu]
    m = np.hypot(dx, dy) <= eps
    return np.degrees(np.arctan2(dx[m], dy[m])) % 180  # azimuth from north


def groups(d: dict, eps: float, lam_n: np.ndarray) -> tuple[pd.DataFrame, gpd.GeoDataFrame, dict]:
    pg, xy = d["pg"], d["xy"]
    lab = DBSCAN(eps=eps, min_samples=MIN_PTS).fit_predict(xy)
    pg = pg.assign(group=lab)
    rows, hulls = [], []
    for g in sorted(set(lab) - {-1}):
        p = xy[lab == g]
        hull = MultiPoint(p).convex_hull
        ev, evec = np.linalg.eigh(np.cov(p.T)) if len(p) > 2 else (np.ones(2), np.eye(2))
        ax = np.degrees(np.arctan2(evec[0, 1], evec[1, 1])) % 180
        rows.append({"group": g, "n": len(p), "hull_area_m2": round(hull.area, 0),
                     "span_m": round(float(np.ptp(p @ evec[:, 1])), 0),
                     "axis_deg": round(ax, 0),
                     "elongation": round(float(np.sqrt(ev[1] / max(ev[0], 1e-6))), 2)})  # fmt: skip
        hulls.append(hull.buffer(2))
    gt = pd.DataFrame(rows)
    hg = gpd.GeoDataFrame(gt, geometry=hulls, crs=CRS) if rows else None
    # pair azimuths within eps vs simulated patterns (same Poisson model)
    az = pair_azimuths(xy, eps)
    mdir, rbar = axial_stats(az)
    sim_r = []
    for _ in range(999):
        s = simulate(lam_n, len(xy), d["tf"], d["mask"])
        a = pair_azimuths(s, eps)
        if len(a) > 2:
            sim_r.append(axial_stats(a)[1])
    az_res = {"n_pairs": len(az), "mean_axis_deg": round(mdir, 0), "R": round(rbar, 3),
              "p_vs_poisson_model": round((np.sum(np.array(sim_r) >= rbar) + 1)
                                          / (len(sim_r) + 1), 3), "az": az}  # fmt: skip
    return gt, (pg, hg), az_res


def marks(pg: pd.DataFrame) -> pd.DataFrame:
    grouped = (pg.group >= 0).to_numpy()
    rows = []
    for m in ("diam_m", "max_depth_m"):
        v = pg[m].to_numpy()
        obs = np.nanmedian(v[grouped]) - np.nanmedian(v[~grouped])
        perm = np.array([np.nanmedian(v[p]) - np.nanmedian(v[~p])
                         for p in (rng.permutation(grouped) for _ in range(N_PERM))])  # fmt: skip
        rows.append({"mark": m, "median_in_groups": round(np.nanmedian(v[grouped]), 2),
                     "median_isolated": round(np.nanmedian(v[~grouped]), 2),
                     "p_random_labelling": round((np.sum(np.abs(perm) >= abs(obs)) + 1)
                                                 / (N_PERM + 1), 4)})  # fmt: skip
    for t in sorted(pg["type"].dropna().unique()):
        is_t = (pg["type"] == t).to_numpy()
        rows.append({"mark": f"type {t}", "median_in_groups": int((is_t & grouped).sum()),
                     "median_isolated": int((is_t & ~grouped).sum()),
                     "p_random_labelling": np.nan})  # fmt: skip
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure
def figure(d, lam_kde, dens, res, az_res, hulls, eps) -> None:
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": GREY, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})  # fmt: skip
    fig = plt.figure(figsize=(12, 9.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.5, 1], hspace=0.22, wspace=0.42)
    a = fig.add_subplot(gs[0, :])
    h, w = d["mask"].shape
    x0, y1 = d["tf"] * (0, 0)
    ext = (x0, x0 + w * RES, y1 - h * RES, y1)
    im = a.imshow(lam_kde, extent=ext, cmap="Blues", vmin=0, interpolation="nearest")
    bed = np.where(d["mask"] & (d["litho"] != 0), 1.0, np.nan)
    a.imshow(bed, extent=ext, cmap="Greys", vmin=0, vmax=4, alpha=0.45, interpolation="nearest")
    gpd.GeoSeries([d["win"]]).boundary.plot(ax=a, color=GREY, lw=0.8)
    if hulls is not None:
        hulls.boundary.plot(ax=a, color=ORANGE, lw=1)
    a.plot(d["xy"][:, 0], d["xy"][:, 1], "o", ms=2.2, color=TEXT, mew=0)
    a.set_aspect("equal")
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=a, fraction=0.015, pad=0.01)
    cb.set_label(f"dolines per ha (kernel {BW_M:g} m)")
    a.set_title(
        f"a  Dolines (n = {len(d['xy'])}), kernel density, groups (orange, eps "
        f"{eps:g} m); grey = Quaternary cover",
        loc="left",
        color=TEXT,
        fontsize=9.5,
    )
    a.plot([ext[0] + 40, ext[0] + 240], [ext[2] + 40] * 2, color=TEXT, lw=2)
    a.text(ext[0] + 140, ext[2] + 55, "200 m", ha="center", color=TEXT, fontsize=8)

    def dens_panel(ax, var, title, xlabel):
        for dom, col in (("all", BLUE), ("bedrock", ORANGE)):
            t = dens[dens.variable == f"{var}, {dom}"]
            t = t[t.area_ha >= 0.5]
            ab = np.array([[float(v) for v in c.split("-")] for c in t["class"]])
            step = np.median(ab[:, 1] - ab[:, 0])
            xm = ab[:, 0] + np.minimum(ab[:, 1] - ab[:, 0], step) / 2
            ax.plot(xm, t.per_ha, "-o", color=col, lw=2, ms=4, label=dom)
            ax.fill_between(xm, t.ci_lo, t.ci_hi, color=col, alpha=0.15, lw=0)
        ax.set(xlabel=xlabel, ylabel="dolines per ha")
        ax.set_title(title, loc="left", color=TEXT, fontsize=9.5)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(color="#e6e6e6", lw=0.6)

    dens_panel(fig.add_subplot(gs[1, 0]), "slope_deg", "b  By regional slope", "slope (deg)")
    dens_panel(fig.add_subplot(gs[1, 1]), "elevation_m", "c  By elevation", "m NHN")
    for k, (case, title) in enumerate((("window vs CSR", "d  g(r), whole window vs random"),
                                       ("bedrock vs Poisson model",
                                        "e  g(r), bedrock vs slope model"))):  # fmt: skip
        ax = fig.add_subplot(gs[1, 2 + k])
        r_ = res[case]
        ax.fill_between(R, r_["envg"]["lo"], r_["envg"]["hi"], color=GREY, alpha=0.3, lw=0,
                        label="95 % global envelope")  # fmt: skip
        ax.plot(R, r_["g"], color=BLUE, lw=2, label="observed")
        ax.axhline(1, color=TEXT2, lw=0.8, ls=":")
        ax.set(xlabel="r (m)", ylabel="pair correlation g(r)", xlim=(0, R[-1]))
        ax.plot(R, r_["g_mean"], color=TEXT2, lw=1, ls="--", label="null model mean")
        ax.set_ylim(0, max(4, np.nanmax(r_["g"][R >= 4]) * 1.1))
        ax.set_title(title, loc="left", color=TEXT, fontsize=9.5)
        ax.grid(color="#e6e6e6", lw=0.6)
        if k == 0:
            ax.legend(frameon=False, fontsize=8)
    for ax in fig.axes[1:]:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGURES / f"doline_distribution_{TAG}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    d = load()
    print(f"{len(d['xy'])} dolines, window {d['mask'].sum() * RES**2 / 1e4:.1f} ha")
    dens = density_tables(d)
    dens.to_csv(FIGURES / "doline_distribution_density.csv", index=False)
    print(dens.to_string(index=False))
    lam_kde = kde(d)
    bed = d["mask"] & (d["litho"] == 0)
    bedp = at(d, d["litho"]) == 0
    aic_w, coef_w, lam = poisson_models(d, d["mask"], MODELS, "window")
    aic_b, coef_b, lam_b = poisson_models(d, bed, MODELS_BED, "bedrock")
    aic, coef = pd.concat([aic_w, aic_b]), pd.concat([coef_w, coef_b])
    aic.to_csv(FIGURES / "doline_distribution_models.csv", index=False)
    coef.to_csv(FIGURES / "doline_distribution_coefficients.csv", index=False)
    print(aic.to_string(index=False))
    print(coef.to_string(index=False))
    allp = np.ones(len(d["xy"]), bool)
    cases = [
        {"name": "window vs CSR", "mask": d["mask"], "idx": allp, "lam": None},
        {"name": "window vs Poisson model", "mask": d["mask"], "idx": allp, "lam": lam},
        {"name": "bedrock vs CSR", "mask": bed, "idx": bedp, "lam": None},
        {"name": "bedrock vs Poisson model", "mask": bed, "idx": bedp, "lam": lam_b},
        {
            "name": f"bedrock, diameter >= {SENS_DIAM_M:g} m vs Poisson model",
            "mask": bed,
            "idx": bedp & (d["pg"].diam_m >= SENS_DIAM_M).to_numpy(),
            "lam": lam_b,
        },
    ]
    so, res = second_order(d, cases)
    so.to_csv(FIGURES / "doline_distribution_pair_correlation.csv", index=False)
    print(so.to_string(index=False))
    nn = cKDTree(d["xy"]).query(d["xy"], 2)[0][:, 1]
    eps = round(float(np.percentile(nn, EPS_PCT)), 1)
    lam_n = lam * len(d["xy"]) / np.nansum(lam * RES**2)
    gt, (pg, hulls), az = groups(d, eps, lam_n)
    gt.to_csv(FIGURES / "doline_distribution_groups.csv", index=False)
    print(f"eps {eps:g} m: {len(gt)} groups, {int((pg.group >= 0).sum())} dolines in groups, "
          f"{int((pg.group < 0).sum())} isolated")  # fmt: skip
    print(gt.to_string(index=False))
    print({k: v for k, v in az.items() if k != "az"})
    pd.DataFrame([{k: v for k, v in az.items() if k != "az"} | {"eps_m": eps}]).to_csv(
        FIGURES / "doline_distribution_azimuths.csv", index=False
    )
    mk = marks(pg)
    mk.to_csv(FIGURES / "doline_distribution_marks.csv", index=False)
    print(mk.to_string(index=False))
    out = OUT / f"doline_groups_dbscan_{TAG}.gpkg"
    pts = gpd.GeoDataFrame(pg[["id", "type", "diam_m", "max_depth_m", "group"]],
                           geometry=gpd.points_from_xy(*d["xy"].T), crs=CRS)  # fmt: skip
    pts.to_file(out, layer="dolines", driver="GPKG")
    if hulls is not None:
        hulls.to_file(out, layer="groups", driver="GPKG")
    figure(d, lam_kde, dens, res, az, hulls, eps)


if __name__ == "__main__":
    main()
