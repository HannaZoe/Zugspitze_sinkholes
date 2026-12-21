"""Stage 2 of the RQ1 detection model: rank the candidates with several signals.

RQ1 (second part): how far can the dolines be detected with multi-sensor remote
sensing, and what is left with public data only?

Input: the candidates of detection_candidates.py (every hollow; uav = Aug 2025
Terra LiDAR DSM, public = Bavarian DGM1), labelled by the final Aug 2025
inventory (189 dolines, mapped_id).

Features per candidate outline (all on the common 20 cm grid; ring = 0-2 m
outside the outline):
- shape (from the candidate generator, on the source terrain): walls, depth_m,
  closed_m, roundness, area_m2, elongation
- terrain signals per DEM (uav: LiDAR DSM and the photogrammetric RGB DSM;
  public: DGM1): residual relief (sigma 10 m low-pass removed) inside vs ring,
  depth below the ring, relief spread, slope P90 inside, slope in the ring
- image signals per ortho (uav: Aug 2025 RGB ortho; public: DOP20 2024-07-30):
  brightness inside vs ring, dark share (pixels below the ring's 10th
  percentile), brightness spread, darkest 5 % vs ring, greenness (ExG) contrast
- context: regional slope (sigma 25 m), on Wettersteinkalk (dGK25, public)

Model: random forest (500 trees, balanced class weights). Spatial cross-
validation: 200 m blocks, StratifiedGroupKFold (5 folds), 5 repeats with other
splits; scores are out-of-fold means. Feature-group ablation per source.

Metrics: average precision (candidate level); end-to-end recall of the 189
dolines when the top K candidates are reviewed (K = 1x, 2x, 5x the inventory),
precision of those K; recall by doline size; the fixed-threshold rule of
doline_candidates.py ("deutlich") as the baseline. Independent check: field-
found dolines that are not in the inventory (review/field_dolines_unmapped).

Caveat: the inventory was mapped from the same Aug 2025 data (LiDAR hillshade,
RGB), so the UAV model partly learns what the mapper saw; candidates not in
the inventory are treated as negatives although some are real (review list).

Outputs: Master_Thesis/data/processed/detection/ scored_<source>.gpkg (out-
of-fold score per candidate), ablation.csv, recall_by_size.csv,
importance_<source>.csv, detection_model.png
"""

import sys

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from master_thesis.paths import INTERIM, MANUAL, PROCESSED

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import doline_candidates as dc  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CRS = "EPSG:32632"
EPOCH = "2025-08-20"
GRID = INTERIM / "coregistered_20cm"
DET = PROCESSED / "detection"
RES = 0.2
RING_M = 2.0
BLOCK_M = 200.0
N_FOLDS, N_REPEATS = 5, 5
BUDGETS = (1, 2, 5)  # x inventory size
SIZE_BINS = [0, 2, 4, 8, 100]  # m, equivalent diameter of the mapped rim
SOURCES = {
    "uav": {"dems": {"lidar": GRID / "20250820_terra_ppk_lidar_dsm.tif",
                     "rgbdsm": GRID / "20250820_terra_ppk_rgb_dsm.tif"},
            "orthos": {"ortho": GRID / "20250820_terra_ppk_rgb_om.tif"}},
    "public": {"dems": {"dgm1": GRID / "bavaria_dgm1.tif"},
               "orthos": {"dop": GRID / "bavaria_dop20_2024-07-30.tif"}},
}  # fmt: skip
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
SHAPE = ["walls", "depth_m", "closed_m", "roundness", "area_m2", "elongation"]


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


def features(source: str) -> tuple[gpd.GeoDataFrame, dict[str, list[str]]]:
    c = gpd.read_file(DET / f"candidates_{source}.gpkg", layer="candidates")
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
    c["block"] = (np.floor(cen.x / BLOCK_M).astype(int).astype(str) + "_"
                  + np.floor(cen.y / BLOCK_M).astype(int).astype(str))  # fmt: skip
    return c, groups


def oof_scores(X: np.ndarray, y: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    scores = np.zeros((N_REPEATS, len(y)))
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=rep)
        for tr, te in cv.split(X, y, blocks):
            rf = RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced_subsample",
                                        n_jobs=-1, random_state=rep)  # fmt: skip
            rf.fit(X[tr], y[tr])
            scores[rep, te] = rf.predict_proba(X[te])[:, 1]
    return scores.mean(axis=0)


def evaluate(c: pd.DataFrame, score: np.ndarray, n_inv: int) -> dict:
    out = {"AP": round(average_precision_score(c.label, score), 3)}
    order = np.argsort(-score)
    for b in BUDGETS:
        top = c.iloc[order[: b * n_inv]]
        out[f"recall_top{b}x"] = round(top.mapped_id.dropna().nunique() / n_inv, 3)
        out[f"precision_top{b}x"] = round(float(top.label.mean()), 3)
    return out


def main() -> None:
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(CRS).set_index("id")
    rims = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    rims = rims[(rims.epoch == EPOCH) & (rims.sub_pit != "yes") & rims.id.isin(pts.index)]
    rims = rims.set_index("id")
    n_inv = len(rims)
    diam = 2 * np.sqrt(rims.area / np.pi)
    field = gpd.read_file(PROCESSED / "review" / "field_dolines_unmapped.gpkg").to_crs(CRS)

    rows, size_rows, fig_curves = [], [], {}
    for source in SOURCES:
        c, groups = features(source)
        y, blocks = c.label.to_numpy(), c.block.to_numpy()
        reach_n = c.mapped_id.nunique()
        print(f"{source}: {len(c)} candidates, {y.sum()} positive, "
              f"{reach_n}/{n_inv} dolines reachable, {len(set(blocks))} blocks")  # fmt: skip
        rule = ((c.depth_m >= 0.7) & (c.walls >= 27) & (c.roundness >= 0.7)
                & (c.area_m2 >= 3.0)).to_numpy()  # fmt: skip
        sel = c[rule]
        rows.append({"source": source, "features": "rule 'deutlich' (fixed thresholds)",
                     "n_selected": int(rule.sum()),
                     "recall_rule": round(sel.mapped_id.dropna().nunique() / n_inv, 3),
                     "precision_rule": round(float(sel.label.mean()), 3)})  # fmt: skip
        best = None
        for name, gs in ABLATION[source].items():
            cols = [f for g in gs for f in groups[g]]
            X = c[cols].to_numpy(dtype="float64")
            X = np.where(np.isfinite(X), X, np.nanmedian(X, axis=0))
            s = oof_scores(X, y, blocks)
            ev = evaluate(c, s, n_inv)
            rows.append({"source": source, "features": name, "n_features": len(cols), **ev})
            print(f"  {name:34s} {ev}")
            if best is None or ev["AP"] > best[1]["AP"]:
                best = (name, ev, s, cols, X)
        name, ev, s, cols, X = best
        c["score"] = s
        c["rank"] = (-s).argsort().argsort() + 1
        fig_curves[source] = (name, c[["label", "score"]].copy(), c)
        # recall by doline size at the 2x budget, best model
        top = c.nsmallest(2 * n_inv, "rank")
        hit = rims.index.isin(top.mapped_id.dropna())
        reach = rims.index.isin(c.mapped_id.dropna())
        cls = pd.cut(diam, SIZE_BINS)
        for k, idx in rims.groupby(cls, observed=True).groups.items():
            m = rims.index.isin(idx)
            size_rows.append({"source": source, "model": name, "D_class_m": str(k),
                              "n": int(m.sum()), "reachable": round(float(reach[m].mean()), 2),
                              "recall_top2x": round(float(hit[m].mean()), 2)})  # fmt: skip
        # field-found dolines that are not in the inventory: inside a top-2x candidate?
        topg = top.geometry.buffer(1.0).union_all()
        n_f = int(field.geometry.within(topg).sum())
        print(f"  field dolines not in the inventory inside a top-2x candidate: {n_f}/{len(field)}")
        rows[-1]["field_unmapped_in_top2x"] = f"{n_f}/{len(field)}"
        rf = RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=0).fit(X, y)  # fmt: skip
        imp = pd.Series(rf.feature_importances_, index=cols).sort_values(ascending=False)
        imp.round(4).to_csv(DET / f"importance_{source}.csv", header=["impurity_importance"])
        out = c[["walls", "depth_m", "closed_m", "roundness", "area_m2", "mapped_id", "label",
                 "score", "rank", "block", "geometry"]].copy()  # fmt: skip
        out["score"] = out.score.round(3)
        out.to_file(DET / f"scored_{source}.gpkg", layer="scored", driver="GPKG")

    pd.DataFrame(rows).to_csv(DET / "ablation.csv", index=False)
    pd.DataFrame(size_rows).to_csv(DET / "recall_by_size.csv", index=False)
    print(pd.DataFrame(size_rows).to_string(index=False))

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    for source, (name, d, c) in fig_curves.items():
        order = np.argsort(-d.score.to_numpy())
        k = np.arange(1, len(order) + 1)
        found = pd.Series(c.mapped_id.to_numpy()[order]).notna().cumsum().to_numpy()
        uniq = np.array(
            [c.mapped_id.iloc[order[:i]].nunique() for i in k[:: max(len(k) // 400, 1)]]
        )
        axs[0].plot(k[:: max(len(k) // 400, 1)], uniq / n_inv, label=f"{source}: {name}")
        axs[1].plot(k, found / k, label=f"{source}: {name}")
    axs[0].set_xscale("log"), axs[0].set_xlabel("candidates reviewed (by score)")
    axs[0].set_ylabel("share of the 189 dolines found"), axs[0].legend(fontsize=8)
    for b in BUDGETS:
        axs[0].axvline(b * n_inv, color="grey", lw=0.5)
    axs[1].set_xscale("log"), axs[1].set_xlabel("candidates reviewed (by score)")
    axs[1].set_ylabel("precision"), axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DET / "detection_model.png", dpi=150)


if __name__ == "__main__":
    main()
