"""Detection reopened (2026-12-26): one pre-registered experiment against the frozen model.

Pre-registration: Master_Thesis/docs/experiment_log.md, 2026-12-26 (arms, metrics
and success criterion fixed before running). Baseline A0 = the frozen model of
detection_model_v2.py: candidates uav_v3, feature set "all", label rule
v1+part, random forest, 5 x 5 spatial CV over 200 m blocks (the same folds in
every arm), NMS ranking. EPSG:32632.

Arms
- A1 + niche: context of the surroundings, sampled at the candidate (DGM1 1 m
  grid): early-summer snow frequency in a RING_M ring around the outline
  (SNOW_EPOCHS, snow masks averaged to 1 m), TPI at TPI_R (DGM1 smoothed 2 m
  minus Gaussian sigma R/2), TWI on the depression-filled 5 m DGM1 (whitebox),
  roughness of the surroundings (std of the 5 m-detrended DGM1 in a Gaussian
  window of sigma ROUGH_M/2), distance to the dGK25 faults.
- A2 + snow trap: snow frequency inside the candidate, and inside minus ring.
- A3 + neighbour score: max, top-3 mean and count >= 0.5 of the stage-1 scores
  of other candidates within NEIGH_R (centroids; overlapping outlines excluded
  as in neighbour_features). Nested: inside each outer training set, stage-1
  scores come from an inner 4-fold block CV, the outer test set is scored by
  stage 1 trained on the whole outer training set; no test label reaches a
  training feature.
- A4 dish weight: positives matched to a dish (doline_classes.py) get weight
  W_DISH in training.
- A5 all of A1-A4.

Outputs (Master_Thesis/data/processed/detection/): experiment_arms.csv,
experiment_paired.csv, experiment_importance.csv,
oof_scores_experiment.csv

    uv run python scripts/detection_experiment.py
"""

import sys
import tempfile
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, rasterize
from rasterio.warp import reproject
from rasterio.windows import from_bounds
from scipy import ndimage
from scipy.spatial import cKDTree
from sklearn.model_selection import StratifiedGroupKFold

from master_thesis.paths import FIGURES, MANUAL, PROCESSED
from master_thesis.terrain_covariates import compute_wetness_index

sys.path.insert(0, str(Path(__file__).parent))
import detection_model as dm  # noqa: E402
import detection_model_v2 as v2  # noqa: E402
import nested_depressions as nd  # noqa: E402

CRS = dm.CRS
NAME = "uav_v3"
SNOW_EPOCHS = ("20060702", "20120727", "20150701", "20220612", "20240730", "20250604")
SNOW_MIN_EPOCHS = 4
RING_M = (2.0, 10.0)
TPI_R = (25, 50, 100)  # m
ROUGH_M = 25.0
TWI_RES = 5
NEIGH_R = 15.0  # m, ~ the DBSCAN eps of doline_distribution.py
W_DISH = 2.5  # funnels / dishes among the mapped dolines
MARGIN_M = 600.0  # covariate grids: candidate extent + this (TPI 100 m, TWI catchments)
N_JOBS = 6  # the laptop shut down under full load on all 16 threads (2026-12-26)
ARMS = {
    "A0 baseline": {"extra": [], "stack": False, "dish": False},
    "A1 + niche": {"extra": ["niche"], "stack": False, "dish": False},
    "A2 + snow trap": {"extra": ["snowtrap"], "stack": False, "dish": False},
    "A3 + neighbour score": {"extra": [], "stack": True, "dish": False},
    "A4 dish weight": {"extra": [], "stack": False, "dish": True},
    "A5 all": {"extra": ["niche", "snowtrap"], "stack": True, "dish": True},
}
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


# ---------------------------------------------------------------- covariates
def nan_gauss(a: np.ndarray, sigma: float) -> np.ndarray:
    ok = np.isfinite(a)
    num = ndimage.gaussian_filter(np.where(ok, a, 0.0), sigma)
    den = ndimage.gaussian_filter(ok.astype("f4"), sigma)
    return num / np.where(den > 0.2, den, np.nan)


def grids(bounds) -> tuple[dict, rasterio.Affine]:
    z, tf = nd.load_dgm_1m()  # 1 m, EPSG:32632
    x0, y0, x1, y1 = bounds
    win = from_bounds(x0 - MARGIN_M, y0 - MARGIN_M, x1 + MARGIN_M, y1 + MARGIN_M, tf)
    win = win.round_offsets().round_lengths()
    r0, c0 = max(int(win.row_off), 0), max(int(win.col_off), 0)
    z = z[r0 : r0 + int(win.height), c0 : c0 + int(win.width)].astype("f4")
    tf = tf * rasterio.Affine.translation(c0, r0)
    g = {}
    zs = nan_gauss(z, 2.0)
    for r in TPI_R:
        g[f"ctx_tpi{r}"] = zs - nan_gauss(z, r / 2)
    res = z - nan_gauss(z, 5.0)
    g["ctx_rough25"] = np.sqrt(nan_gauss(res**2, ROUGH_M / 2))
    faults = gpd.read_file(PROCESSED / "geology" / "dgk25_vector.gpkg", layer="faults").to_crs(CRS)
    fr = rasterize([(f, 1) for f in faults.geometry], z.shape, transform=tf, dtype="uint8")
    g["ctx_fault_dist"] = (ndimage.distance_transform_edt(fr == 0) * abs(tf.a)).astype("f4")

    snow = []
    for e in SNOW_EPOCHS:
        with rasterio.open(PROCESSED / "snow" / f"snow_{e}.tif") as src:
            s = src.read(1).astype("f4")
            s[s == src.nodata] = np.nan
            out = np.full(z.shape, np.nan, "f4")
            reproject(
                s,
                out,
                src_transform=src.transform,
                src_crs=CRS,
                dst_transform=tf,
                dst_crs=CRS,
                resampling=Resampling.average,
                src_nodata=np.nan,
                dst_nodata=np.nan,
            )
        snow.append(out)
    st = np.stack(snow)
    del snow
    g["snow"] = np.where(np.isfinite(st).sum(0) >= SNOW_MIN_EPOCHS, np.nanmean(st, 0), np.nan)
    del st

    k = TWI_RES
    h, w = (s // k * k for s in z.shape)
    z5 = np.nanmean(z[:h, :w].reshape(h // k, k, w // k, k), axis=(1, 3)).astype("f4")
    tf5 = tf * tf.scale(k)
    with tempfile.TemporaryDirectory() as tmp:  # ASCII path for whitebox
        tmp = Path(tmp)
        prof = {
            "driver": "GTiff",
            "height": z5.shape[0],
            "width": z5.shape[1],
            "count": 1,
            "dtype": "float32",
            "crs": CRS,
            "transform": tf5,
            "nodata": -9999,
        }
        with rasterio.open(tmp / "dgm5.tif", "w", **prof) as dst:
            dst.write(np.where(np.isfinite(z5), z5, -9999), 1)
        compute_wetness_index(tmp / "dgm5.tif", tmp, tmp / "twi5.tif")
        with rasterio.open(tmp / "twi5.tif") as src:
            twi = src.read(1).astype("f4")
            twi[twi == src.nodata] = np.nan
    g["ctx_twi5"] = np.repeat(np.repeat(twi, k, 0), k, 1)
    g["ctx_twi5"] = np.pad(
        g["ctx_twi5"], ((0, z.shape[0] - h), (0, z.shape[1] - w)), constant_values=np.nan
    )
    return g, tf


def env_features(c: gpd.GeoDataFrame) -> pd.DataFrame:
    g, tf = grids(c.total_bounds)
    log("covariate grids ready")
    cen = c.geometry.centroid
    r, cc = rasterio.transform.rowcol(tf, cen.x.to_numpy(), cen.y.to_numpy())
    r, cc = np.asarray(r), np.asarray(cc)
    ok = (r >= 0) & (r < g["snow"].shape[0]) & (cc >= 0) & (cc < g["snow"].shape[1])
    out = {}
    for k, a in g.items():
        if k != "snow":
            v = np.full(len(c), np.nan)
            v[ok] = a[r[ok], cc[ok]]
            out[k] = v
    s_in, s_ring = np.full(len(c), np.nan), np.full(len(c), np.nan)
    snow = g["snow"]
    for i, geom in enumerate(c.geometry):
        win = from_bounds(*geom.buffer(RING_M[1] + 1).bounds, tf).round_offsets().round_lengths()
        r0, c0 = max(int(win.row_off), 0), max(int(win.col_off), 0)
        a = snow[r0 : int(win.row_off) + int(win.height), c0 : int(win.col_off) + int(win.width)]
        if not a.size or np.isnan(a).all():
            continue
        t = tf * rasterio.Affine.translation(c0, r0)
        inside = ~geometry_mask([geom], a.shape, t, all_touched=True)
        outer = ~geometry_mask([geom.buffer(RING_M[1])], a.shape, t)
        inner = ~geometry_mask([geom.buffer(RING_M[0])], a.shape, t, all_touched=True)
        ring = outer & ~inner
        with np.errstate(all="ignore"):
            s_in[i] = np.nanmean(a[inside]) if np.isfinite(a[inside]).any() else np.nan
            s_ring[i] = np.nanmean(a[ring]) if np.isfinite(a[ring]).any() else np.nan
    out["ctx_snow_ring"] = s_ring
    out["trap_snow_in"] = s_in
    out["trap_snow_in_minus_ring"] = s_in - s_ring
    return pd.DataFrame(out, index=c.index)


def add_env(c: pd.DataFrame, groups: dict) -> pd.DataFrame:
    cache = dm.CACHE / f"features_env_{NAME}.pkl"
    f = pd.read_pickle(cache) if cache.exists() else None
    if f is None or len(f) != len(c) or not np.allclose(f.seed_x, c.seed_x):
        f = env_features(gpd.GeoDataFrame(c, geometry="geometry", crs=CRS))
        f["seed_x"] = c.seed_x.to_numpy()
        pd.to_pickle(f, cache)
    f = f.drop(columns="seed_x")
    groups["snowtrap"] = ["trap_snow_in", "trap_snow_in_minus_ring"]
    groups["niche"] = [k for k in f.columns if k not in groups["snowtrap"]]
    return pd.concat([c.drop(columns=f.columns, errors="ignore"), f.set_index(c.index)], axis=1)


# ---------------------------------------------------------------- models
def forest(seed: int):
    return dm.forest(seed).set_params(n_jobs=N_JOBS)


def fit(X, y, w, seed):
    return forest(seed).fit(X, y, sample_weight=w)


def neighbour_lists(c: pd.DataFrame) -> list[np.ndarray]:
    cen = np.c_[c.cen_x, c.cen_y]
    rad = np.sqrt(c.geometry.area.to_numpy() / np.pi)
    out = []
    for i, nb in enumerate(cKDTree(cen).query_ball_point(cen, NEIGH_R)):
        nb = np.asarray(nb, dtype=int)
        d = np.hypot(*(cen[nb] - cen[i]).T)
        out.append(nb[d > rad[i] + 0.5])
    return out


def neighbour_score(s: np.ndarray, nbl: list[np.ndarray]) -> np.ndarray:
    f = np.zeros((len(s), 3))
    for i, nb in enumerate(nbl):
        if len(nb):
            v = np.sort(s[nb])[::-1]
            f[i] = v[0], v[:3].mean(), (v >= 0.5).sum()
    return f


def oof(X, y, blocks, w=None, nbl=None) -> np.ndarray:
    """dm.oof_scores with sample weights and optional nested neighbour stacking."""
    scores = np.zeros((dm.N_REPEATS, len(y)))
    for rep in range(dm.N_REPEATS):
        split = StratifiedGroupKFold(dm.N_FOLDS, shuffle=True, random_state=rep)
        for tr, te in split.split(X, y, blocks):
            wt = None if w is None else w[tr]
            if nbl is None:
                scores[rep, te] = fit(X[tr], y[tr], wt, rep).predict_proba(X[te])[:, 1]
                continue
            s1 = np.zeros(len(y))
            inner = StratifiedGroupKFold(4, shuffle=True, random_state=rep)
            for itr, ite in inner.split(X[tr], y[tr], blocks[tr]):
                wi = None if w is None else w[tr[itr]]
                s1[tr[ite]] = fit(X[tr[itr]], y[tr[itr]], wi, rep).predict_proba(X[tr[ite]])[:, 1]
            s1[te] = fit(X[tr], y[tr], wt, rep).predict_proba(X[te])[:, 1]
            X2 = np.c_[X, neighbour_score(s1, nbl)]
            scores[rep, te] = fit(X2[tr], y[tr], wt, rep).predict_proba(X2[te])[:, 1]
    return scores.mean(axis=0)


def per_class(ev: dm.Evaluator, s: np.ndarray, cls: pd.Series) -> dict:
    order = ev.ranking(s)
    out = {}
    for b in (1, 2):
        top = ev.mid[order[: b * ev.n_inv]]
        found = set(top[top >= 0])
        for k in ("dish", "funnel"):
            ids = cls.index[cls == k]
            out[f"{k}_recall_top{b}x"] = round(np.mean([i in found for i in ids]), 3)
    return out


def main() -> None:
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(CRS).set_index("id")
    rims = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    rims = rims[(rims.epoch == dm.EPOCH) & (rims.sub_pit != "yes") & rims.id.isin(pts.index)]
    rims = rims.set_index("id")
    n_inv = len(rims)
    c, groups = v2.features_v2(NAME)
    c = v2.add_glacio(NAME, c.reset_index(drop=True), groups)
    c = add_env(c, groups)
    log(f"{len(c)} candidates, {int(c.label.sum())} positive; niche {groups['niche']}")
    cls = pd.read_csv(FIGURES / "doline_classes_20250820.csv").set_index("id").cls
    blocks = dm.block_id(c["cen_x"], c["cen_y"], dm.BLOCK_M)
    y = c.label.to_numpy()
    w_dish = np.where(c.mapped_id.map(cls).eq("dish").to_numpy() & (y == 1), W_DISH, 1.0)
    log(f"dish positives weighted: {int((w_dish > 1).sum())}")
    nbl = neighbour_lists(c)
    ev = dm.Evaluator(c, rims)
    chk = v2.blind_spots()
    base_cols = [f for g in v2.ABLATION["all"] for f in groups[g]]

    scores, rows = {}, []
    for arm, a in ARMS.items():
        cols = base_cols + [f for g in a["extra"] for f in groups[g]]
        s = oof(
            dm.matrix(c, cols),
            y,
            blocks,
            w_dish if a["dish"] else None,
            nbl if a["stack"] else None,
        )
        scores[arm] = s
        r = ev.row(s)
        rows.append(
            {
                "arm": arm,
                "n_features": len(cols) + 3 * a["stack"],
                **r,
                **per_class(ev, s, cls),
                **v2.blind_top2x(chk, c.geometry.to_numpy(), ev.ranking(s), n_inv),
            }
        )
        log(
            f"{arm:22s} AP {r['AP']:.3f} recall 1x {r['recall_top1x']:.3f} "
            f"2x {r['recall_top2x']:.3f} [{r['recall_top2x_ci']}] "
            f"dish 2x {rows[-1]['dish_recall_top2x']:.2f} "
            f"funnel 2x {rows[-1]['funnel_recall_top2x']:.2f}"
        )
    frozen = pd.read_csv(dm.DET / f"oof_scores_v2_{NAME}.csv")["all"].to_numpy()
    diff = np.abs(frozen - scores["A0 baseline"]).max()
    log(f"A0 vs frozen OOF scores: max |diff| {diff:.4f} (rounding 0.00005 expected)")
    arms = pd.DataFrame(rows)
    paired = pd.DataFrame(
        [
            {"arm": k, **v2.paired(ev, scores["A0 baseline"], s)}
            for k, s in scores.items()
            if k != "A0 baseline"
        ]
    )

    cols = base_cols + groups["niche"] + groups["snowtrap"]
    rf = forest(0).fit(dm.matrix(c, cols), y)
    imp = pd.DataFrame({"feature": cols, "importance": rf.feature_importances_})
    imp["group"] = imp.feature.map({f: g for g, fs in groups.items() for f in fs})
    imp = imp.sort_values("importance", ascending=False)

    arms.to_csv(dm.DET / "experiment_arms.csv", index=False)
    paired.to_csv(dm.DET / "experiment_paired.csv", index=False)
    imp.to_csv(dm.DET / "experiment_importance.csv", index=False)
    pd.DataFrame(scores).round(4).to_csv(dm.DET / "oof_scores_experiment.csv", index=False)
    hide = [k for k in arms if k.endswith("_ci") and "recall_top2x" not in k]
    print(arms.drop(columns=hide).to_string(index=False))
    print(paired.to_string(index=False))
    print(imp.head(20).to_string(index=False))
    log("done")


if __name__ == "__main__":
    main()
