"""Stage 2 of the RQ1 detection model: rank the candidates with several signals.

RQ1 (second part): how far can the dolines be detected with multi-sensor remote
sensing, and what is left with public data only?

Input: the version 3 candidates of detection_candidates.py (h-minima and bowl
seeds with the rim rule, plus the closed-depression hierarchy; since
2026-12-23), labelled by the final Aug 2025 inventory (195 dolines, mapped_id:
IoU >= 0.25, holding the doline point, or >= 0.8 of the candidate inside the
rim). Sources:
- uav: Aug 2025 Terra LiDAR DSM (20 cm) + photogrammetric RGB DSM + RGB ortho
- public: Bavarian DGM1 (1 m) + DOP20 (2024-07-30)
- lidar_0.5m / lidar_1m / lidar_2m (resolution sweep): the LiDAR DSM averaged
  to that cell size, + the UAV ortho on the 20 cm grid (DOP20 has 20 cm too).
  Same sensor and date as uav, same cell size as public at 1 m: the sweep
  separates resolution from sensor, date and processing.

Labels are positive-unlabelled (PU): a mapped doline is certain, a candidate
without one is unknown (it can be an unmapped doline or another hollow), not a
confirmed negative. Consequences: the classifier learns "mapped vs the rest",
which under the selected-completely-at-random assumption ranks like "doline vs
not" (Elkan & Noto 2008, KDD; Bekker & Davis 2020, Mach. Learn. 109); recall of
the mapped dolines is the main metric; precision at a budget is a lower
bound (precision_min); AP is reported with its baseline (share of positives).

Features per candidate outline (20 cm grid; ring = 0-2 m outside the outline):
- shape (from the candidate generator): walls, depth_m, closed_m, roundness,
  area_m2, elongation
- terrain per DEM: residual relief (sigma 10 m low-pass removed) inside vs ring,
  depth below the ring, relief spread, slope P90 inside, slope in the ring
- image per ortho: brightness inside vs ring, dark share, brightness spread,
  darkest 5 % vs ring, greenness (ExG) contrast
- context: regional slope (sigma 25 m), on Wettersteinkalk (dGK25)

Model: random forest (500 trees, balanced class weights). Spatial CV: 200 m
blocks, StratifiedGroupKFold (5 folds) x 5 repeats; out-of-fold mean scores.
Checks of the validation design: blocks of 100 and 400 m, and random
(non-spatial) CV as the optimistic bound.

Ranking: several candidates can outline the same hollow (nested levels), so the
ranked list is thinned by non-maximum suppression (NMS): a candidate that
overlaps a higher-scored kept one by >= NMS_SHARE of the smaller area is
dropped. Recall, precision_min and strict matching count the kept list (nobody
reviews the same spot twice); AP is over all candidates.

Uncertainty: block bootstrap (1000 x, 200 m blocks, dolines go with the block of
their rim) of the out-of-fold scores -> 95 % intervals of AP, recall and
precision_min; Wilson intervals per size class. Matching: loose (the label:
IoU >= 0.25 or the candidate holds the doline point) and strict (IoU >= 0.5,
one-to-one, greedy in score order).

Feature value: drop-one-group ablation from the full model (AP loss).
Transfer: train on lidar_1m (or uav), score the public candidates; the folds
are the same 200 m blocks for both, so no doline is scored by a model that saw
it. Detection vs size: logistic fit of found (top 2x) on log2(diameter in
pixels of the source DEM) -> D50, bootstrap over dolines.

Outputs (Master_Thesis/data/processed/detection/): ablation.csv, dropone.csv,
cv_design.csv, transfer.csv, sweep.csv, d50.csv, recall_by_size.csv,
oof_scores_<source>.csv, scored_<source>.gpkg (uav, public),
detection_model.png, detection_sweep.png
"""

import sys
import time

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from affine import Affine
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from master_thesis.paths import INTERIM, MANUAL, PROCESSED

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import doline_candidates as dc  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

CRS = "EPSG:32632"
EPOCH = "2025-08-20"
GRID = INTERIM / "coregistered_20cm"
DET = PROCESSED / "detection"
CACHE = INTERIM / "detection_features"
RES = 0.2
RING_M = 2.0
BLOCK_M = 200.0
N_FOLDS, N_REPEATS = 5, 5
N_BOOT = 1000
BUDGETS = (1, 2, 5)  # x inventory size
CAND = "_v3"  # candidate version of detection_candidates.py
NMS_SHARE = 0.5  # overlap (share of the smaller outline) that suppresses a lower-scored one
STRICT_IOU = 0.5
SIZE_BINS = [0, 2, 4, 8, 100]  # m, equivalent diameter of the mapped rim
ORTHO = GRID / "20250820_terra_ppk_rgb_om.tif"
SOURCES = {
    "uav": {"dems": {"lidar": GRID / "20250820_terra_ppk_lidar_dsm.tif",
                     "rgbdsm": GRID / "20250820_terra_ppk_rgb_dsm.tif"},
            "orthos": {"ortho": ORTHO}, "cell": 0.2},
    "public": {"dems": {"dgm1": GRID / "bavaria_dgm1.tif"},
               "orthos": {"dop": GRID / "bavaria_dop20_2024-07-30.tif"}, "cell": 1.0},
    **{f"lidar_{c}m": {"dems": {"dem": DET / f"lidar_{c}m_dsm.tif"},
                       "orthos": {"img": ORTHO}, "cell": float(c)} for c in ("0.5", "1", "2")},
}  # fmt: skip
SWEEP = ["uav", "lidar_0.5m", "lidar_1m", "lidar_2m", "public"]
SWEEP_CONFIGS = {"shape": ["shape"], "terrain": ["shape", "dem"],
                 "terrain + ortho": ["shape", "dem", "img"]}  # fmt: skip
ALIAS = {"uav": {"lidar": "dem", "ortho": "img"}, "public": {"dgm1": "dem", "dop": "img"}}
ABLATION = {
    "uav": {
        "shape (LiDAR)": ["shape"],
        "shape + LiDAR": ["shape", "lidar"],
        "shape + RGB DSM": ["shape", "rgbdsm"],
        "shape + ortho": ["shape", "ortho"],
        "shape + LiDAR + ortho": ["shape", "lidar", "ortho"],
        "shape + LiDAR + RGB DSM + ortho": ["shape", "lidar", "rgbdsm", "ortho"],
        "all + context": ["shape", "lidar", "rgbdsm", "ortho", "context"],
    },
    "public": {
        "shape (DGM1)": ["shape"],
        "shape + DGM1": ["shape", "dgm1"],
        "shape + DOP20": ["shape", "dop"],
        "shape + DGM1 + DOP20": ["shape", "dgm1", "dop"],
        "all + context": ["shape", "dgm1", "dop", "context"],
    },
}
FULL = "all + context"
# Aug 2025 UAV only by default (decision 2026-12-23); public data, transfer and
# the resolution sweep only with --public (their candidates need --v3 first)
PUBLIC = "--public" in sys.argv
RUN = list(SOURCES) if PUBLIC else ["uav"]
SHAPE = ["walls", "depth_m", "closed_m", "roundness", "area_m2", "elongation"]
COLORS = {"uav": "#0f4a96", "lidar_0.5m": "#2370cd", "lidar_1m": "#519ced",
          "lidar_2m": "#9dc8f7", "public": "#f47230", "transfer": "#00b894"}  # fmt: skip


# ---------------------------------------------------------------- features


def windows(geoms: gpd.GeoSeries, tf: Affine, shape: tuple[int, int]):
    """Per outline: array slice, inside mask and ring mask on the 20 cm grid."""
    h, w = shape
    for g in geoms:
        win = from_bounds(*g.buffer(RING_M + 2 * RES).bounds, tf).round_offsets().round_lengths()
        r0, c0 = max(int(win.row_off), 0), max(int(win.col_off), 0)
        r1, c1 = min(int(win.row_off + win.height), h), min(int(win.col_off + win.width), w)
        wtf, shp = tf * Affine.translation(c0, r0), (r1 - r0, c1 - c0)
        inside = ~geometry_mask([g], shp, wtf, all_touched=True)
        ring = ~geometry_mask([g.buffer(RING_M)], shp, wtf) & ~inside
        yield np.s_[r0:r1, c0:c1], inside, ring


def read_band(path, band: int = 1) -> tuple[np.ndarray, Affine]:
    with rasterio.open(path) as src:
        a = src.read(band, masked=True).astype("float32").filled(np.nan)
        return a, src.transform


def terrain_features(c: gpd.GeoDataFrame, path, p: str) -> pd.DataFrame:
    z, tf = read_band(path)
    rel = dc.residual_relief(z)
    zs = ndimage.gaussian_filter(np.nan_to_num(z, nan=float(np.nanmedian(z))), 1.0)
    gy, gx = np.gradient(zs, RES)
    slope = np.degrees(np.arctan(np.hypot(gx, gy))).astype("float32")
    slope[~np.isfinite(z)] = np.nan
    del z, zs, gx, gy
    rows = []
    for sl, ins, ring in windows(c.geometry, tf, rel.shape):
        r, s = rel[sl], slope[sl]
        ri, rr = r[ins & np.isfinite(r)], r[ring & np.isfinite(r)]
        si, sr = s[ins & np.isfinite(s)], s[ring & np.isfinite(s)]
        if len(ri) < 2 or len(rr) < 2:
            rows.append({})
            continue
        rows.append({
            f"{p}_rel_contrast": np.median(rr) - np.median(ri),
            f"{p}_depth_below_ring": np.median(rr) - ri.min(),
            f"{p}_rel_std_in": ri.std(),
            f"{p}_slope_p90_in": np.percentile(si, 90) if len(si) else np.nan,
            f"{p}_slope_med_ring": np.median(sr) if len(sr) else np.nan,
        })  # fmt: skip
    return pd.DataFrame(rows, index=c.index)


def image_features(c: gpd.GeoDataFrame, path, p: str) -> pd.DataFrame:
    with rasterio.open(path) as src:
        rgb = src.read([1, 2, 3]).astype("float32")
        alpha = src.read(4) if src.count >= 4 else np.full(rgb.shape[1:], 255)
        tf = src.transform
    rgb[:, alpha == 0] = np.nan
    gray = rgb.mean(axis=0)
    exg = (2 * rgb[1] - rgb[0] - rgb[2]) / np.maximum(rgb.sum(axis=0), 1.0)
    del rgb, alpha
    rows = []
    for sl, ins, ring in windows(c.geometry, tf, gray.shape):
        g, e = gray[sl], exg[sl]
        gi, gr = g[ins & np.isfinite(g)], g[ring & np.isfinite(g)]
        ei, er = e[ins & np.isfinite(e)], e[ring & np.isfinite(e)]
        if len(gi) < 2 or len(gr) < 2:
            rows.append({})
            continue
        ref = max(float(np.median(gr)), 1.0)
        rows.append({
            f"{p}_gray_contrast": (np.median(gr) - np.median(gi)) / ref,
            f"{p}_dark_share": float(np.mean(gi < np.percentile(gr, 10))),
            f"{p}_gray_std_in": gi.std() / ref,
            f"{p}_darkest_rel": np.percentile(gi, 5) / ref,
            f"{p}_exg_contrast": np.median(ei) - np.median(er),
        })  # fmt: skip
    return pd.DataFrame(rows, index=c.index)


def context_features(c: gpd.GeoDataFrame, dem) -> pd.DataFrame:
    z, tf = read_band(dem)
    valid = np.isfinite(z).astype("float32")
    k = 5  # 1 m blocks
    h, w = (s // k * k for s in z.shape)
    zm = np.where(np.isfinite(z), z, 0)[:h, :w].reshape(h // k, k, w // k, k).sum(axis=(1, 3))
    n = valid[:h, :w].reshape(h // k, k, w // k, k).sum(axis=(1, 3))
    zs = ndimage.gaussian_filter(zm, 25) / np.maximum(ndimage.gaussian_filter(n, 25), 1e-6)
    gy, gx = np.gradient(zs, k * RES)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    cen = c.geometry.centroid
    r, cc = rasterio.transform.rowcol(tf * tf.scale(k), cen.x, cen.y)
    r, cc = np.clip(r, 0, slope.shape[0] - 1), np.clip(cc, 0, slope.shape[1] - 1)
    units = gpd.read_file(PROCESSED / "geology" / "dgk25_vector.gpkg", layer="units").to_crs(CRS)
    wk = units[units.unit.str.contains("Wettersteinkalk")].geometry.union_all()
    return pd.DataFrame({"ctx_reg_slope": slope[r, cc], "ctx_wettersteinkalk":
                         cen.within(wk).astype(float).to_numpy()}, index=c.index)  # fmt: skip


def elongation(g) -> float:
    q = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:3]
    a, b = np.hypot(*(q[1] - q[0])), np.hypot(*(q[2] - q[1]))
    return float(max(a, b) / max(min(a, b), 1e-6))


def block_id(x: np.ndarray, y: np.ndarray, size: float) -> np.ndarray:
    x, y = np.asarray(x, float), np.asarray(y, float)
    return (np.floor(x / size).astype(int).astype(str).astype(object) + "_"
            + np.floor(y / size).astype(int).astype(str))  # fmt: skip


def cached(cache, cand):
    """The cached (frame, groups) if the candidates are the same hollows, else None.

    Re-matching (detection_candidates.py --rematch) rewrites only mapped_id
    (and mapped_id_v1); then the features stay valid and the labels are taken
    from the candidate file again.
    """
    if not cache.exists():
        return None
    c, groups = pd.read_pickle(cache)
    if cache.stat().st_mtime > cand.stat().st_mtime:
        return c, groups
    a = pyogrio.read_dataframe(cand, layer="candidates", read_geometry=False)
    same = len(a) == len(c) and np.allclose(a.seed_x, c.seed_x) and np.allclose(a.seed_y, c.seed_y)
    if not same:
        return None
    for k in ("mapped_id", "mapped_id_v1"):
        if k in a:
            c[k] = a[k].to_numpy()
    c["label"] = c.mapped_id.notna().astype(int)
    pd.to_pickle((c, groups), cache)
    return c, groups


def features(source: str) -> tuple[gpd.GeoDataFrame, dict[str, list[str]]]:
    """Candidates with all feature groups; cached until the candidates change."""
    cand = DET / f"candidates_{source}{CAND}.gpkg"
    cache = CACHE / f"features_{source}{CAND}.pkl"
    hit = cached(cache, cand)
    if hit is not None:
        return hit
    c = gpd.read_file(cand, layer="candidates")
    c["elongation"] = [elongation(g) for g in c.geometry]
    groups = {"shape": SHAPE}
    parts = []
    for p, path in SOURCES[source]["dems"].items():
        f = terrain_features(c, path, p)
        groups[p] = list(f.columns)
        parts.append(f)
    for p, path in SOURCES[source]["orthos"].items():
        f = image_features(c, path, p)
        groups[p] = list(f.columns)
        parts.append(f)
    f = context_features(c, next(iter(SOURCES[source]["dems"].values())))
    groups["context"] = list(f.columns)
    parts.append(f)
    c = pd.concat([c] + parts, axis=1)
    c["label"] = c.mapped_id.notna().astype(int)
    cen = c.geometry.centroid
    c["cen_x"], c["cen_y"] = cen.x.to_numpy(), cen.y.to_numpy()
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.to_pickle((c, groups), cache)
    return c, groups


def matrix(c: pd.DataFrame, cols: list[str], fill: np.ndarray | None = None) -> np.ndarray:
    X = c[cols].to_numpy(dtype="float64")
    med = np.nanmedian(X, axis=0) if fill is None else fill
    return np.where(np.isfinite(X), X, med)


# ---------------------------------------------------------------- models


def forest(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=seed)  # fmt: skip


def oof_scores(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None) -> np.ndarray:
    """Out-of-fold scores, mean of N_REPEATS; groups=None: random (non-spatial) CV."""
    scores = np.zeros((N_REPEATS, len(y)))
    for rep in range(N_REPEATS):
        if groups is None:
            split = StratifiedKFold(N_FOLDS, shuffle=True, random_state=rep).split(X, y)
        else:
            split = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=rep).split(
                X, y, groups
            )
        for tr, te in split:
            scores[rep, te] = forest(rep).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return scores.mean(axis=0)


def transfer_scores(tr: pd.DataFrame, te: pd.DataFrame, cols_tr, cols_te) -> np.ndarray:
    """Train on one source, score another; folds = the same 200 m blocks for both."""
    btr = block_id(tr["cen_x"], tr["cen_y"], BLOCK_M)
    bte = block_id(te["cen_x"], te["cen_y"], BLOCK_M)
    blocks = np.unique(np.concatenate([btr, bte]))
    Xtr = matrix(tr, cols_tr)
    Xte = matrix(te, cols_te)
    y = tr.label.to_numpy()
    scores = np.zeros((N_REPEATS, len(te)))
    for rep in range(N_REPEATS):
        perm = np.random.default_rng(rep).permutation(len(blocks))
        fold = dict(zip(blocks[perm], np.arange(len(blocks)) % N_FOLDS, strict=True))
        ftr = np.array([fold[b] for b in btr])
        fte = np.array([fold[b] for b in bte])
        for f in range(N_FOLDS):
            rf = forest(rep).fit(Xtr[ftr != f], y[ftr != f])
            scores[rep, fte == f] = rf.predict_proba(Xte[fte == f])[:, 1]
    return scores.mean(axis=0)


# ---------------------------------------------------------------- metrics


def nms_order(geom: np.ndarray, s: np.ndarray, share: float = NMS_SHARE) -> np.ndarray:
    """Candidate positions in score order after non-maximum suppression."""
    tree = shapely.STRtree(geom)
    area = shapely.area(geom)
    done = np.zeros(len(s), bool)
    keep = []
    for i in np.argsort(-s):
        if done[i]:
            continue
        keep.append(i)
        nb = tree.query(geom[i], predicate="intersects")
        nb = nb[~done[nb]]
        inter = shapely.area(shapely.intersection(geom[nb], geom[i]))
        done[nb[inter >= share * np.minimum(area[nb], area[i])]] = True
        done[i] = True
    return np.array(keep, dtype=int)


def nms_rank(geom: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Rank in the kept list (1 = best); suppressed candidates get NaN."""
    r = np.full(len(s), np.nan)
    k = nms_order(geom, s)
    r[k] = np.arange(1, len(k) + 1)
    return r


class Evaluator:
    """Metrics of a score vector over one source's candidates, with block bootstrap."""

    def __init__(self, c: pd.DataFrame, rims: gpd.GeoDataFrame):
        self.n_inv = len(rims)
        self.y = c.label.to_numpy()
        self.mid = c.mapped_id.fillna(-1).to_numpy(dtype="int64")
        self.geom = c.geometry.to_numpy()
        # strict pairs: candidate position -> [(rim id, IoU >= STRICT_IOU)]
        cg = gpd.GeoDataFrame(geometry=c.geometry.to_numpy(), crs=CRS)
        j = gpd.sjoin(cg, rims[["geometry"]].reset_index(), predicate="intersects")
        self.pairs: dict[int, list[tuple[int, float]]] = {}
        for i, row in j.iterrows():
            a, b = cg.geometry[i], rims.geometry[row["id"]]
            iou = a.intersection(b).area / a.union(b).area
            if iou >= STRICT_IOU:
                self.pairs.setdefault(i, []).append((int(row["id"]), iou))
        # bootstrap blocks: a doline and its candidates go with the block of the rim
        rc = rims.geometry.centroid
        rim_block = pd.Series(block_id(rc.x, rc.y, BLOCK_M), index=rims.index)
        cb = block_id(c["cen_x"], c["cen_y"], BLOCK_M)
        cb = np.where(self.mid >= 0, rim_block.reindex(self.mid).to_numpy(), cb)
        self.blocks = np.unique(np.concatenate([cb, rim_block.to_numpy()]))
        self.cand_of = {b: np.flatnonzero(cb == b) for b in self.blocks}
        self.rims_in = rim_block.value_counts().reindex(self.blocks, fill_value=0).to_numpy()

    def strict(self, order: np.ndarray, k: int) -> int:
        used, n = set(), 0
        for i in order[:k]:
            for rid, _ in sorted(self.pairs.get(int(i), []), key=lambda t: -t[1]):
                if rid not in used:
                    used.add(rid)
                    n += 1
                    break
        return n

    def ranking(self, s: np.ndarray) -> np.ndarray:
        return nms_order(self.geom, s)

    def point(self, s: np.ndarray, order: np.ndarray | None = None) -> dict:
        order = self.ranking(s) if order is None else order
        out = {"AP": average_precision_score(self.y, s), "AP_baseline": self.y.mean()}
        for b in BUDGETS:
            k = b * self.n_inv
            top = self.mid[order[:k]]
            out[f"recall_top{b}x"] = len(np.unique(top[top >= 0])) / self.n_inv
            out[f"precision_min_top{b}x"] = float(self.y[order[:k]].mean())
        k = 2 * self.n_inv
        n = self.strict(order, k)
        out["recall_strict_top2x"], out["precision_min_strict_top2x"] = n / self.n_inv, n / k
        return out

    def boot(self, s: np.ndarray, order: np.ndarray | None = None, seed: int = 0) -> dict:
        kept = np.zeros(len(s), bool)
        kept[self.ranking(s) if order is None else order] = True
        rng = np.random.default_rng(seed)
        keys = ["AP"] + [f"{m}_top{b}x" for b in BUDGETS for m in ("recall", "precision_min")]
        res = {k: [] for k in keys}
        nb = len(self.blocks)
        for _ in range(N_BOOT):
            pick = rng.integers(0, nb, nb)
            idx = np.concatenate([self.cand_of[self.blocks[p]] for p in pick])
            copy = np.concatenate([np.full(len(self.cand_of[self.blocks[p]]), j)
                                   for j, p in enumerate(pick)])  # fmt: skip
            n_inv = int(self.rims_in[pick].sum())
            y, sc, mid = self.y[idx], s[idx], self.mid[idx]
            if y.sum() == 0 or n_inv == 0:
                continue
            res["AP"].append(average_precision_score(y, sc))
            sel = np.flatnonzero(kept[idx])
            order = sel[np.argsort(-sc[sel])]  # the kept list, in the resample
            for b in BUDGETS:
                top = order[: b * n_inv]
                hit = mid[top] >= 0
                res[f"recall_top{b}x"].append(
                    len(np.unique(copy[top][hit] * 100000 + mid[top][hit])) / n_inv
                )
                res[f"precision_min_top{b}x"].append(float(y[top].mean()))
        return {f"{k}_ci": f"{np.percentile(v, 2.5):.2f}-{np.percentile(v, 97.5):.2f}"
                for k, v in res.items()}  # fmt: skip

    def row(self, s: np.ndarray, ci: bool = True) -> dict:
        order = self.ranking(s)
        out = {k: round(v, 3) for k, v in self.point(s, order).items()}
        return {**out, **self.boot(s, order)} if ci else out


def wilson(k: int, n: int, z: float = 1.96) -> str:
    if n == 0:
        return ""
    p = k / n
    d = 1 + z**2 / n
    m = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return f"{max(m - h, 0):.2f}-{min(m + h, 1):.2f}"


def found_top2x(c: pd.DataFrame, s: np.ndarray, rims: gpd.GeoDataFrame) -> tuple:
    top = c.mapped_id.to_numpy()[nms_order(c.geometry.to_numpy(), s)[: 2 * len(rims)]]
    return rims.index.isin(pd.Series(top).dropna()), rims.index.isin(c.mapped_id.dropna())


def d50(d_px: np.ndarray, hit: np.ndarray, seed: int = 0) -> tuple[float, str]:
    """Diameter (pixels) at which half the dolines are found: logistic on log2 D.

    Only inside the observed diameter range: a fit that crosses 0.5 below the
    smallest (above the largest) doline is reported as "<min" (">max"), as are
    such bootstrap replicates (they are kept at the range edge for the interval).
    """
    lo, hi = d_px.min(), d_px.max()

    def fit(x, h):
        if not h.any():
            return np.inf
        if h.all():
            return 0.0
        lr = LogisticRegression(C=np.inf).fit(x[:, None], h)
        b0, b1 = lr.intercept_[0], lr.coef_[0, 0]
        if b1 <= 0:
            return np.nan
        return 2 ** (-b0 / b1)

    def fmt(v):
        return "<min" if v < lo else ">max" if v > hi else f"{v:.1f}"

    x = np.log2(d_px)
    est = fit(x, hit)
    rng = np.random.default_rng(seed)
    bs = np.array([fit(x[i], hit[i]) for i in (rng.integers(0, len(x), len(x))
                                                for _ in range(N_BOOT))])  # fmt: skip
    bs = np.clip(bs[np.isfinite(bs) | np.isinf(bs)], lo * 0.999, hi * 1.001)
    return (est if lo <= est <= hi else np.nan), (
        f"{fmt(est)} [{fmt(np.nanpercentile(bs, 2.5))}-{fmt(np.nanpercentile(bs, 97.5))}]"
    )


# ---------------------------------------------------------------- main


def main() -> None:
    t0 = time.time()
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(CRS).set_index("id")
    rims = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    rims = rims[(rims.epoch == EPOCH) & (rims.sub_pit != "yes") & rims.id.isin(pts.index)]
    rims = rims.set_index("id")
    n_inv = len(rims)
    diam = pd.Series(2 * np.sqrt(rims.area / np.pi), index=rims.index)
    field = gpd.read_file(PROCESSED / "review" / "field_dolines_unmapped.gpkg").to_crs(CRS)

    data, ev, oof = {}, {}, {}
    rows, drop_rows, cv_rows, size_rows, sweep_rows, d50_rows, tr_rows = ([] for _ in range(7))

    def log(msg: str) -> None:
        print(f"[{(time.time() - t0) / 60:5.1f} min] {msg}", flush=True)

    def run(source: str, name: str, gs: list[str], groups_cv) -> np.ndarray:
        """Out-of-fold scores of one feature set; groups_cv=None: random CV."""
        c, groups = data[source]
        cols = [f for g in gs for f in groups[g]]
        s = oof_scores(matrix(c, cols), c.label.to_numpy(), groups_cv)
        oof[source][name] = s
        return s

    # ---- in-domain models, ablation, drop-one, CV design
    for source in RUN:
        c, groups = features(source)
        c["block"] = block_id(c["cen_x"], c["cen_y"], BLOCK_M)
        data[source], oof[source] = (c, groups), {}
        ev[source] = Evaluator(c, rims)
        blocks = c.block.to_numpy()
        log(f"{source}: {len(c)} candidates, {c.label.sum()} positive, "
            f"{c.mapped_id.nunique()}/{n_inv} dolines reachable, "
            f"{len(set(blocks))} blocks")  # fmt: skip
        configs = ABLATION.get(source, SWEEP_CONFIGS)
        if source in ("uav", "public"):
            rule = ((c.depth_m >= 0.7) & (c.walls >= 27) & (c.roundness >= 0.7)
                    & (c.area_m2 >= 3.0)).to_numpy()  # fmt: skip
            sel = c[rule]
            rows.append({"source": source, "features": "rule 'deutlich' (fixed thresholds)",
                         "n_selected": int(rule.sum()),
                         "recall_rule": round(sel.mapped_id.dropna().nunique() / n_inv, 3),
                         "precision_min_rule": round(float(sel.label.mean()), 3)})  # fmt: skip
        for name, gs in configs.items():
            s = run(source, name, gs, blocks)
            r = ev[source].row(s)
            rows.append({"source": source, "features": name,
                         "n_features": sum(len(groups[g]) for g in gs), **r})  # fmt: skip
            log(f"  {name:34s} AP {r['AP']:.3f} [{r['AP_ci']}]  recall2x "
                f"{r['recall_top2x']:.3f} [{r['recall_top2x_ci']}]")  # fmt: skip
        if source not in ABLATION:
            continue
        full = ABLATION[source][FULL]
        base = ev[source].point(oof[source][FULL])
        for g in full:
            rest = [x for x in full if x != g]
            match = [n for n, gs in ABLATION[source].items() if sorted(gs) == sorted(rest)]
            s = oof[source][match[0]] if match else run(source, f"all - {g}", rest, blocks)
            p = ev[source].point(s)
            drop_rows.append({"source": source, "dropped": g,
                              "AP": round(p["AP"], 3), "AP_loss": round(base["AP"] - p["AP"], 3),
                              "recall_top2x_loss": round(base["recall_top2x"]
                                                         - p["recall_top2x"], 3)})  # fmt: skip
        cx, cy = c["cen_x"], c["cen_y"]
        for label, grp in [("block 100 m", block_id(cx, cy, 100.0)), ("block 200 m", None),
                           ("block 400 m", block_id(cx, cy, 400.0)),
                           ("random (non-spatial)", "random")]:  # fmt: skip
            if grp is None:
                s = oof[source][FULL]
            elif isinstance(grp, str):
                s = run(source, "full, random CV", full, None)
            else:
                s = run(source, f"full, {label}", full, grp)
            p = ev[source].point(s)
            cv_rows.append({"source": source, "validation": label,
                            **{k: round(p[k], 3) for k in ("AP", "recall_top2x",
                                                           "precision_min_top2x")}})  # fmt: skip
        log(f"  drop-one and CV design done for {source}")

    # ---- best models: scored layers, size classes, field dolines
    best = {}
    for source in [x for x in ("uav", "public") if x in RUN]:
        c, _ = data[source]
        name = max(ABLATION[source], key=lambda n: average_precision_score(c.label, oof[source][n]))
        s = oof[source][name]
        best[source] = name
        c["score"], c["rank"] = s, nms_rank(c.geometry.to_numpy(), s)
        hit, reach = found_top2x(c, s, rims)
        cls = pd.cut(diam, SIZE_BINS)
        for k, idx in rims.groupby(cls, observed=True).groups.items():
            m = rims.index.isin(idx)
            n = int(m.sum())
            size_rows.append({"source": source, "model": name, "D_class_m": str(k), "n": n,
                              "reachable": round(reach[m].mean(), 2),
                              "reachable_ci": wilson(int(reach[m].sum()), n),
                              "recall_top2x": round(hit[m].mean(), 2),
                              "recall_top2x_ci": wilson(int(hit[m].sum()), n)})  # fmt: skip
        cell = SOURCES[source]["cell"]
        dpx = diam.to_numpy() / cell
        for what, h in (("stage 1 (candidate)", reach), ("top 2x", hit)) if not PUBLIC else ():
            est, txt = d50(dpx, h)  # with --public the sweep gives D50 (terrain + ortho)
            d50_rows.append({"source": source, "cell_m": cell, "model": name, "found": what,
                             "D50_px": round(est, 1), "D50_px_ci": txt,
                             "D50_m": round(est * cell, 2),
                             "share_found": round(float(h.mean()), 3),
                             "D_px_range": f"{dpx.min():.1f}-{dpx.max():.1f}"})  # fmt: skip
        topg = c.nsmallest(2 * n_inv, "rank").geometry.buffer(1.0).union_all()
        n_f = int(field.geometry.within(topg).sum())
        log(f"{source} best = {name}; field dolines not in the inventory in top 2x: "
            f"{n_f}/{len(field)}")  # fmt: skip
        for r in rows:
            if r["source"] == source and r["features"] == name:
                r["field_unmapped_in_top2x"] = f"{n_f}/{len(field)}"
        out = c[["walls", "depth_m", "closed_m", "roundness", "area_m2", "mapped_id", "label",
                 "score", "rank", "block", "geometry"]].copy()  # fmt: skip
        out["score"] = out.score.round(3)
        out = gpd.GeoDataFrame(out, geometry="geometry", crs=CRS)
        out.to_file(DET / f"scored_{source}.gpkg", layer="scored", driver="GPKG")

    if PUBLIC:
        # ---- transfer: train on UAV (1 m or 20 cm), score the public candidates
        pub, pub_groups = data["public"]
        for train in ("lidar_1m", "uav"):
            c_tr, g_tr = data[train]
            alias = ALIAS.get(train, {})
            g_tr = {alias.get(k, k): v for k, v in g_tr.items()}
            g_te = {ALIAS["public"].get(k, k): v for k, v in pub_groups.items()}
            for name, gs in SWEEP_CONFIGS.items():
                s = transfer_scores(c_tr, pub, [f for g in gs for f in g_tr[g]],
                                    [f for g in gs for f in g_te[g]])  # fmt: skip
                oof["public"][f"transfer {train} {name}"] = s
                r = ev["public"].row(s)
                tr_rows.append({"train": train, "test": "public", "features": name, **r})
                log(f"transfer {train} -> public, {name}: AP {r['AP']:.3f} "
                    f"recall2x {r['recall_top2x']:.3f}")  # fmt: skip
        # in-domain on public with the same block folds, for a fair comparison
        g_pub = {ALIAS["public"].get(k, k): v for k, v in pub_groups.items()}
        for name, gs in SWEEP_CONFIGS.items():
            cols = [f for g in gs for f in g_pub[g]]
            s = transfer_scores(pub, pub, cols, cols)
            r = ev["public"].row(s)
            tr_rows.append(
                {"train": "public (same folds)", "test": "public", "features": name, **r}
            )

        # ---- resolution sweep: same configs on every source, D50 in pixels
        for source in SWEEP:
            c, groups = data[source]
            alias = ALIAS.get(source, {})
            cell = SOURCES[source]["cell"]
            for name, gs in SWEEP_CONFIGS.items():
                real = [next((k for k, v in alias.items() if v == g), g) for g in gs]
                key = next((n for n, x in ABLATION.get(source, {}).items() if x == real), name)
                s = oof[source].get(key)
                if s is None:
                    s = run(source, key, real, c.block.to_numpy())
                r = next(x for x in rows if x["source"] == source and x["features"] == key)
                sweep_rows.append({"source": source, "cell_m": cell, "features": name,
                                   "candidates": len(c), "reachable": round(
                                       c.mapped_id.nunique() / n_inv, 3),
                                   **{k: r[k] for k in r if k not in ("source", "features",
                                                                      "n_features")}})  # fmt: skip
                if name == "terrain + ortho":
                    hit, reach = found_top2x(c, s, rims)
                    dpx = diam.to_numpy() / cell
                    for what, h in (("stage 1 (candidate)", reach), ("top 2x", hit)):
                        est, txt = d50(dpx, h)
                        d50_rows.append({"source": source, "cell_m": cell, "found": what,
                                         "D50_px": round(est, 1), "D50_px_ci": txt,
                                         "D50_m": round(est * cell, 2),
                                         "share_found": round(float(h.mean()), 3),
                                         "D_px_range": f"{dpx.min():.1f}-"
                                                       f"{dpx.max():.1f}"})  # fmt: skip
                    sweep_rows[-1]["_hit"] = hit
        log("sweep done")

    pd.DataFrame(rows).to_csv(DET / "ablation.csv", index=False)
    pd.DataFrame(drop_rows).to_csv(DET / "dropone.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(DET / "cv_design.csv", index=False)
    pd.DataFrame(size_rows).to_csv(DET / "recall_by_size.csv", index=False)
    pd.DataFrame(d50_rows).to_csv(DET / "d50.csv", index=False)
    sw = pd.DataFrame(sweep_rows)
    if PUBLIC:
        pd.DataFrame(tr_rows).to_csv(DET / "transfer.csv", index=False)
        sw.drop(columns="_hit").to_csv(DET / "sweep.csv", index=False)
    for source, d in oof.items():
        pd.DataFrame(d).round(4).to_csv(DET / f"oof_scores_{source}.csv", index=False)
    for t in (rows, drop_rows, cv_rows, tr_rows, size_rows, d50_rows):
        print(pd.DataFrame(t).to_string(index=False))

    figures(data, oof, best, sw, diam, n_inv)
    log("done")


def figures(data, oof, best, sw, diam, n_inv) -> None:
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "font.size": 9})  # fmt: skip
    # recall / precision_min vs candidates reviewed, best models
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for source in best:
        c, _ = data[source]
        s = oof[source][best[source]]
        order = nms_order(c.geometry.to_numpy(), s)
        k = np.unique(np.geomspace(1, len(order), 300).astype(int))
        mid = c.mapped_id.to_numpy()[order]
        uniq = [pd.Series(mid[:i]).nunique() for i in k]
        lab = c.label.to_numpy()[order].cumsum()
        axs[0].plot(k, np.array(uniq) / n_inv, color=COLORS[source], lw=2,
                    label=f"{source}: {best[source]}")  # fmt: skip
        axs[1].plot(k, lab[k - 1] / k, color=COLORS[source], lw=2, label=source)
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlabel("candidates reviewed (by score, after NMS)")
        for b in BUDGETS:
            ax.axvline(b * n_inv, color="#999999", lw=0.6)
    axs[0].set_ylabel(f"share of the {n_inv} mapped dolines found")
    axs[1].set_ylabel("precision (lower bound: unmapped = unknown)")
    axs[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(DET / "detection_model.png", dpi=150)
    plt.close(fig)

    if not PUBLIC:
        return
    # sweep: AP and recall (top 2x) vs cell size; detection vs diameter in pixels
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    t = sw[sw.features == "terrain + ortho"]
    lid, pub = t[t.source != "public"], t[t.source == "public"].iloc[0]
    # AP is not comparable across cell sizes (the share of positives changes with the
    # candidate set); stage-1 reach and recall at a fixed review budget are.
    n = n_inv
    for ax, metric, lab in [(axs[0], "reachable", "share of dolines among the candidates"),
                            (axs[1], "recall_top2x", "recall, top 2x budget (378)")]:  # fmt: skip
        if metric == "reachable":
            k = (lid[metric] * n).round().astype(int)
            ci = [wilson(int(v), n) for v in k]
            pci = wilson(int(round(pub[metric] * n)), n)
        else:
            ci, pci = list(lid[f"{metric}_ci"]), pub[f"{metric}_ci"]
        lo = np.array([float(v.split("-")[0]) for v in ci])
        hi = np.array([float(v.split("-")[1]) for v in ci])
        ax.errorbar(lid.cell_m, lid[metric], yerr=[lid[metric] - lo, hi - lid[metric]],
                    color=COLORS["uav"], marker="o", ms=6, lw=2, capsize=3,
                    label="Aug 2025 LiDAR, averaged to the cell size")  # fmt: skip
        plo, phi = (float(v) for v in pci.split("-"))
        ax.errorbar([1.0], [pub[metric]], yerr=[[pub[metric] - plo], [phi - pub[metric]]],
                    color=COLORS["public"], marker="s", ms=7, capsize=3, ls="none",
                    label="public DGM1 + DOP20")  # fmt: skip
        ax.set_xscale("log")
        ax.set_xticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("DEM cell size (m)")
        ax.set_ylabel(lab)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax = axs[2]
    for _, r in t.iterrows():
        dpx = diam.to_numpy() / r.cell_m
        x = np.log2(dpx)
        lr = LogisticRegression(C=np.inf).fit(x[:, None], r["_hit"])
        g = np.linspace(x.min(), x.max(), 100)
        ax.plot(2**g, lr.predict_proba(g[:, None])[:, 1], color=COLORS[r.source], lw=2,
                label=f"{r.source} ({r.cell_m:g} m)")  # fmt: skip
    ax.axhline(0.5, color="#999999", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("doline diameter in DEM pixels")
    ax.set_ylabel("P(found in top 2x), logistic fit")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(DET / "detection_sweep.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
