"""RQ1 detection, version 2: the mapper's cues as features, wider candidate set.

Final model (frozen 2026-12-23): candidates uav_v3, feature set "all", label rule
v1+part; its ranking is scored_uav_v3.gpkg. Evaluation of what it finds:
detection_detectability.py. No further tuning.

From the failure analysis (detection_failures.py): stage 2 loses shallow small
dolines on slopes, and the unmapped top candidates sit between found and lost
dolines. Version 2 adds features that follow how the dolines were mapped
(Hanna, 2026-12-21: LiDAR + RGB together; RGB: a dark or differently coloured
centre, visible walls, a more pixelated texture; LiDAR: clear, roughly conical
forms that go down, the surface runs fairly smooth up to an edge and then drops):

- form (per DEM): cone fit of the residual relief against the distance from the
  lowest point (R2, gradient), monotonic descent (Spearman), slope jump at the
  edge (inner wall band vs the outer 2 m ring), convexity at the edge (minus the
  Laplacian in a band along the outline), roughness of the outer ring and inside
  vs ring, openness at the bottom (16 directions, 10 m), depth / diameter
- centre (per ortho): brightness of the core (inner third by distance from the
  outline) and of the wall zone vs the ring, colour distance core-ring
  (chromaticity), texture (3x3 brightness spread) inside vs ring, wall shading
  (brightness range over 8 sectors of the wall zone)
- neighbours (from the candidates, no labels): hollows >= 0.5 m deep within 20 m
  and 50 m, distance to the nearest one
- slope-relative depth: depth / (diameter x tan regional slope)
- glacio (2026-12-23, from detection_glaciokarst_tests.py; used as features, not
  as filters, because in the glaciokarst the classic filters also hit mapped
  dolines): share of the depth that survives when ridges thinner than 1 m / 2 m
  are removed (grey opening, refill; Sink_Scout's thin-dam test), angle of the
  long axis to the regional fall line

Evaluation also on the blind check (2026-12-22): how many candidates judged
"no hollow" (ground between bedrock ribs, mini valleys) each model still ranks
in its top 2x; matched to the candidates by outline (IoU >= 0.5). They keep
label 0 like every unlabelled candidate (no extra weight from n = 38).
Paired block bootstrap of the differences between feature sets. Ranking after
non-maximum suppression (detection_model.nms_order), for every candidate set.

Candidates: v1 (candidates_uav.gpkg) and v2 (candidates_uav_v2.gpkg: bowl seeds,
nested hollows kept, a candidate inside a rim counts). Models, CV, bootstrap as
detection_model.py; positive-unlabelled metrics (recall of the mapped dolines,
precision_min). v2 candidates are also scored with the v1 matching rule.

Outputs (Master_Thesis/data/processed/detection/): v2_ablation.csv,
v2_dropone.csv, v2_failures.csv, v2_paired.csv, oof_scores_v2_<set>.csv,
scored_uav_v2.gpkg, scored_uav_v3.gpkg

Version 3 candidates (candidates_uav_v3.gpkg, 2026-12-23): v2 plus the outlines
of the closed-depression hierarchy (see detection_candidates.py --v3).
"""

import sys
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from affine import Affine
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from skimage.morphology import reconstruction
from sklearn.metrics import average_precision_score

from master_thesis.paths import MANUAL

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import detection_model as dm  # noqa: E402
import doline_candidates as dc  # noqa: E402

DET = dm.DET
RES = dm.RES
OPEN_R, OPEN_DIRS = 10.0, 16  # m, directions
EDGE_BAND_PX = 3  # 0.6 m
CORE_SHARE = 0.65  # core = inside pixels at >= this share of the largest distance to the outline
SETS = {
    "uav": "candidates_uav.gpkg",
    "uav_v2": "candidates_uav_v2.gpkg",
    "uav_v3": "candidates_uav_v3.gpkg",
}
GROUPS_V1 = ["shape", "lidar", "rgbdsm", "ortho", "context"]
ABLATION = {
    "v1 features": GROUPS_V1,
    "v1 + form": GROUPS_V1 + ["form"],
    "v1 + centre": GROUPS_V1 + ["centre"],
    "v1 + neighbours": GROUPS_V1 + ["neigh"],
    "v1 + form + centre + neighbours": GROUPS_V1 + ["form", "centre", "neigh"],
    "v1 + glacio": GROUPS_V1 + ["glacio"],
    "v1 + form + centre + glacio": GROUPS_V1 + ["form", "centre", "glacio"],
    "all": GROUPS_V1 + ["form", "centre", "neigh", "glacio"],
    "form + centre + neighbours + shape": ["shape", "form", "centre", "neigh"],
}


def form_features(c: gpd.GeoDataFrame, path, p: str) -> pd.DataFrame:
    z, tf = dm.read_band(path)
    rel = dc.residual_relief(z)
    h, w = z.shape
    ang = np.linspace(0, 2 * np.pi, OPEN_DIRS, endpoint=False)
    dist = np.arange(2 * RES, OPEN_R + RES / 2, 2 * RES)
    rows = []
    for g, (sl, ins, ring) in zip(c.geometry, dm.windows(c.geometry, tf, z.shape), strict=True):
        zw, rw = z[sl], rel[sl]
        ok = ins & np.isfinite(rw)
        if ok.sum() < 4 or (ring & np.isfinite(rw)).sum() < 4:
            rows.append({})
            continue
        rr, cc = np.nonzero(ok)
        k = np.argmin(rw[ok])
        r0, c0 = rr[k], cc[k]
        r = np.hypot(rr - r0, cc - c0) * RES
        v = rw[ok]
        fit = np.polyfit(r, v, 1) if r.max() > 0 else (np.nan, np.nan)
        pred = np.polyval(fit, r)
        r2 = 1 - np.sum((v - pred) ** 2) / max(np.sum((v - v.mean()) ** 2), 1e-12)
        rho = spearmanr(r, v).statistic if r.max() > 0 else np.nan
        zs = ndimage.gaussian_filter(np.where(np.isfinite(zw), zw, np.nanmedian(zw)), 1.0)
        gy, gx = np.gradient(zs, RES)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        d_in = ndimage.distance_transform_edt(ins)
        d_out = ndimage.distance_transform_edt(~ins)
        band_in = ins & (d_in <= EDGE_BAND_PX)
        band = band_in | (~ins & (d_out <= EDGE_BAND_PX))
        lap = ndimage.laplace(ndimage.gaussian_filter(zs, 2.0)) / RES**2
        rough = zs - ndimage.gaussian_filter(zs, 2.5)
        ring_ok = ring & np.isfinite(zw)
        # openness at the bottom (global indices)
        gr, gc = sl[0].start + r0, sl[1].start + c0
        zc = z[gr, gc]
        opn = []
        for a in ang:
            pr = np.clip(np.round(gr - np.sin(a) * dist / RES).astype(int), 0, h - 1)
            pc = np.clip(np.round(gc + np.cos(a) * dist / RES).astype(int), 0, w - 1)
            e = np.degrees(np.arctan((z[pr, pc] - zc) / dist))
            if np.isfinite(e).any():
                opn.append(90 - np.nanmax(e))
        diam = 2 * np.sqrt(g.area / np.pi)
        rows.append({
            f"{p}_cone_r2": r2,
            f"{p}_cone_grad": fit[0],
            f"{p}_descent_rho": rho,
            f"{p}_slope_jump": np.median(slope[band_in]) - np.median(slope[ring_ok]),
            f"{p}_edge_convexity": -np.median(lap[band]),
            f"{p}_ring_rough": rough[ring_ok].std(),
            f"{p}_rough_in_vs_ring": rough[ok].std() / max(rough[ring_ok].std(), 1e-4),
            f"{p}_openness": np.mean(opn) if opn else np.nan,
            f"{p}_d_over_D": (np.median(rw[ring_ok & np.isfinite(rw)]) - v.min()) / diam,
        })  # fmt: skip
    return pd.DataFrame(rows, index=c.index)


def centre_features(c: gpd.GeoDataFrame, path, p: str) -> pd.DataFrame:
    with rasterio.open(path) as src:
        rgb = src.read([1, 2, 3]).astype("float32")
        alpha = src.read(4) if src.count >= 4 else np.full(rgb.shape[1:], 255)
        tf = src.transform
    rgb[:, alpha == 0] = np.nan
    s = np.maximum(rgb.sum(axis=0), 1.0)
    cr, cg = rgb[0] / s, rgb[1] / s
    gray = rgb.mean(axis=0)
    del rgb, alpha, s
    g0 = np.nan_to_num(gray, nan=float(np.nanmedian(gray)))
    m1 = ndimage.uniform_filter(g0, 3)
    tex = np.sqrt(np.maximum(ndimage.uniform_filter(g0 * g0, 3) - m1 * m1, 0)).astype("float32")
    del g0, m1
    rows = []
    for sl, ins, ring in dm.windows(c.geometry, tf, gray.shape):
        gw = gray[sl]
        fin = np.isfinite(gw)
        rg = ring & fin
        if (ins & fin).sum() < 4 or rg.sum() < 4:
            rows.append({})
            continue
        d_in = ndimage.distance_transform_edt(ins)
        core = ins & fin & (d_in >= CORE_SHARE * d_in.max())
        wall = ins & fin & ~core
        ref = max(float(np.median(gw[rg])), 1.0)
        crw, cgw, tw = cr[sl], cg[sl], tex[sl]
        dchroma = np.hypot(np.median(crw[core]) - np.median(crw[rg]),
                           np.median(cgw[core]) - np.median(cgw[rg])) * 100  # fmt: skip
        sector = np.nan
        if wall.sum() >= 16:
            yy, xx = np.nonzero(wall)
            cy, cx = np.argwhere(ins).mean(axis=0)
            sec = ((np.arctan2(yy - cy, xx - cx) + np.pi) / (2 * np.pi) * 8).astype(int) % 8
            med = [np.median(gw[yy[sec == k], xx[sec == k]]) for k in range(8)
                   if (sec == k).sum() >= 2]  # fmt: skip
            if len(med) >= 4:
                sector = (max(med) - min(med)) / ref
        rows.append({
            f"{p}_core_dark": (np.median(gw[rg]) - np.median(gw[core])) / ref,
            f"{p}_wall_dark": (np.median(gw[rg]) - np.median(gw[wall])) / ref
            if wall.any() else np.nan,
            f"{p}_core_colour_dist": dchroma,
            f"{p}_texture_ratio": np.median(tw[ins & fin]) / max(float(np.median(tw[rg])), 1e-3),
            f"{p}_wall_shading": sector,
        })  # fmt: skip
    return pd.DataFrame(rows, index=c.index)


def neighbour_features(c: gpd.GeoDataFrame) -> pd.DataFrame:
    cen = np.c_[c.geometry.centroid.x, c.geometry.centroid.y]
    deep = cen[c.depth_m.to_numpy() >= 0.5]
    tree = cKDTree(deep)
    rad = np.sqrt(c.area.to_numpy() / np.pi)
    out = {}
    for R in (20.0, 50.0):
        hits = tree.query_ball_point(cen, R)
        near = tree.query_ball_point(cen, rad + 0.5)  # itself and overlapping hollows
        out[f"neigh_n{int(R)}"] = [len(h) - len(n) for h, n in zip(hits, near, strict=True)]
    d, _ = tree.query(cen, k=min(10, len(deep)))
    d = np.where(d <= (rad + 0.5)[:, None], np.inf, d)
    out["neigh_nn_dist"] = np.minimum(d.min(axis=1), 200.0)
    return pd.DataFrame(out, index=c.index)


def features_v2(name: str) -> tuple[gpd.GeoDataFrame, dict[str, list[str]]]:
    cand = DET / SETS[name]
    cache = dm.CACHE / f"features_v2_{name}.pkl"
    hit = dm.cached(cache, cand)
    if hit is not None:
        return hit
    if True:  # v1 feature code on every candidate set
        c = gpd.read_file(cand, layer="candidates")
        c["elongation"] = [dm.elongation(g) for g in c.geometry]
        groups, parts = {"shape": dm.SHAPE}, []
        for p, path in dm.SOURCES["uav"]["dems"].items():
            parts.append(dm.terrain_features(c, path, p))
            groups[p] = list(parts[-1].columns)
        for p, path in dm.SOURCES["uav"]["orthos"].items():
            parts.append(dm.image_features(c, path, p))
            groups[p] = list(parts[-1].columns)
        parts.append(dm.context_features(c, dm.SOURCES["uav"]["dems"]["lidar"]))
        groups["context"] = list(parts[-1].columns)
        c = pd.concat([c] + parts, axis=1)
        c["label"] = c.mapped_id.notna().astype(int)
        cen = c.geometry.centroid
        c["cen_x"], c["cen_y"] = cen.x.to_numpy(), cen.y.to_numpy()
    c = gpd.GeoDataFrame(c, geometry="geometry", crs=dm.CRS)
    f = form_features(c, dm.SOURCES["uav"]["dems"]["lidar"], "form")
    f["form_depth_vs_slope"] = c.depth_m / (
        2 * np.sqrt(c.area / np.pi) * np.tan(np.radians(c.ctx_reg_slope)) + 0.05
    )
    groups["form"] = list(f.columns)
    e = centre_features(c, dm.ORTHO, "centre")
    groups["centre"] = list(e.columns)
    n = neighbour_features(c)
    groups["neigh"] = list(n.columns)
    c = pd.concat([c, f, e, n], axis=1)
    pd.to_pickle((c, groups), cache)
    return c, groups


def glacio_features(c: gpd.GeoDataFrame, path) -> pd.DataFrame:
    """Thin-ridge depth share (1 m, 2 m) and long axis vs regional fall line."""
    with rasterio.open(path) as src:
        tf = src.transform
        z = src.read(1, masked=True).astype("float32").filled(np.nan)
    zr = ndimage.gaussian_filter(np.nan_to_num(z, nan=float(np.nanmedian(z))), 25 / RES / 4)
    gy, gx = np.gradient(zr, RES)
    del zr

    def fill_depth(a):
        seed = a.copy()
        seed[1:-1, 1:-1] = a.max()
        return reconstruction(seed, a, method="erosion") - a

    rows = []
    for g in c.geometry:
        out = {"dam_frac_1m": np.nan, "dam_frac_2m": np.nan, "axis_vs_fall_deg": np.nan}
        w = from_bounds(*g.buffer(8).bounds, tf).round_offsets().round_lengths()
        r0, c0 = max(int(w.row_off), 0), max(int(w.col_off), 0)
        a = z[r0 : int(w.row_off) + int(w.height), c0 : int(w.col_off) + int(w.width)]
        if a.size and not np.isnan(a).all():
            a = np.where(np.isfinite(a), a, np.nanmax(a)).astype("float64")
            ins = ~geometry_mask([g], a.shape, tf * Affine.translation(c0, r0), all_touched=True)
            d0 = fill_depth(a)[ins].max() if ins.any() else 0.0
            for wm in (1.0, 2.0):
                if d0 > 0.02:
                    k = int(round(wm / RES)) + 1
                    op = ndimage.grey_opening(a, size=(k, k))
                    out[f"dam_frac_{wm:g}m"] = fill_depth(op)[ins].max() / d0
        q = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:3]
        e1, e2 = q[1] - q[0], q[2] - q[1]
        ax = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
        rc, cc = rasterio.transform.rowcol(tf, g.centroid.x, g.centroid.y)
        if 0 <= rc < z.shape[0] and 0 <= cc < z.shape[1]:
            fall = np.array([-gx[rc, cc], gy[rc, cc]])  # downslope in x/y (rows run south)
            cos = abs(ax @ fall) / (np.hypot(*ax) * np.hypot(*fall) + 1e-12)
            out["axis_vs_fall_deg"] = np.degrees(np.arccos(min(cos, 1.0)))
        rows.append(out)
    return pd.DataFrame(rows, index=c.index)


def add_glacio(name: str, c: pd.DataFrame, groups: dict) -> pd.DataFrame:
    """Glacio group, cached apart from the v2 features (same hollows = same values)."""
    cache = dm.CACHE / f"features_glacio_{name}.pkl"
    f = pd.read_pickle(cache) if cache.exists() else None
    if f is None or len(f) != len(c) or not np.allclose(f.seed_x, c.seed_x):
        g = gpd.GeoDataFrame(c, geometry="geometry", crs=dm.CRS)
        f = glacio_features(g, dm.SOURCES["uav"]["dems"]["lidar"])
        f["seed_x"] = c.seed_x.to_numpy()
        pd.to_pickle(f, cache)
    f = f.drop(columns="seed_x")
    groups["glacio"] = list(f.columns)
    return pd.concat([c.drop(columns=f.columns, errors="ignore"), f.set_index(c.index)], axis=1)


def blind_spots() -> gpd.GeoDataFrame:
    chk = gpd.read_file(MANUAL / "detection_blind_check.gpkg", layer="check").to_crs(dm.CRS)
    return chk[chk.verdict.notna()].reset_index(drop=True)


def blind_top2x(chk: gpd.GeoDataFrame, geom: np.ndarray, order: np.ndarray, n_inv: int) -> dict:
    """Blind-check spots in the top 2x of the kept list: a spot counts if a top
    candidate overlaps its outline by >= NMS_SHARE of the smaller area (by spot,
    so NMS keeping another outline of the same place still counts)."""
    top = geom[order[: 2 * n_inv]]
    tree = shapely.STRtree(top)
    out = {}
    for v in ("no_hollow", "other_hollow"):
        n = 0
        for g in chk.geometry[chk.verdict == v]:
            nb = tree.query(g, predicate="intersects")
            inter = shapely.area(shapely.intersection(top[nb], g))
            n += bool((inter >= dm.NMS_SHARE * np.minimum(shapely.area(top[nb]), g.area)).any())
        out[f"{v}_in_top2x"] = f"{n}/{int((chk.verdict == v).sum())}"
    return out


def blind_index(c: pd.DataFrame) -> pd.Series:
    """Blind-check verdict per candidate position (outline IoU >= 0.5, best match)."""
    chk = gpd.read_file(MANUAL / "detection_blind_check.gpkg", layer="check").to_crs(dm.CRS)
    chk = chk[chk.verdict.notna()].reset_index(drop=True)
    cg = gpd.GeoDataFrame(geometry=c.geometry.to_numpy(), crs=dm.CRS)
    j = gpd.sjoin(chk[["verdict", "geometry"]], cg, predicate="intersects")
    best = {}
    for i, row in j.iterrows():
        a, b = chk.geometry[i], cg.geometry[row["index_right"]]
        iou = a.intersection(b).area / a.union(b).area
        if iou >= 0.5 and iou > best.get(i, (None, 0))[1]:
            best[i] = (int(row["index_right"]), iou)
    return pd.Series({pos: chk.verdict[i] for i, (pos, _) in best.items()}, dtype=object)


def paired(ev: dm.Evaluator, sa: np.ndarray, sb: np.ndarray, n_boot: int = 1000) -> dict:
    """Block bootstrap of b minus a (AP, recall top 2x / 5x), same draws for both."""
    ka, kb = np.zeros(len(sa), bool), np.zeros(len(sb), bool)
    ka[ev.ranking(sa)], kb[ev.ranking(sb)] = True, True
    rng = np.random.default_rng(0)
    nb = len(ev.blocks)
    res = {"AP": [], "recall_top2x": [], "recall_top5x": []}
    for _ in range(n_boot):
        pick = rng.integers(0, nb, nb)
        idx = np.concatenate([ev.cand_of[ev.blocks[p]] for p in pick])
        cp = np.concatenate([np.full(len(ev.cand_of[ev.blocks[p]]), j)
                             for j, p in enumerate(pick)])  # fmt: skip
        n = int(ev.rims_in[pick].sum())
        y, mid = ev.y[idx], ev.mid[idx]
        if y.sum() == 0:
            continue
        d = []
        for sc, kept in ((sa[idx], ka[idx]), (sb[idx], kb[idx])):
            sel = np.flatnonzero(kept)
            o = sel[np.argsort(-sc[sel])]  # kept list (NMS), in the resample
            r = [average_precision_score(y, sc)]
            for m in (2, 5):
                t = o[: m * n]
                r.append(len(np.unique((cp[t] * 100000 + mid[t])[mid[t] >= 0])) / n)
            d.append(r)
        for i, k in enumerate(res):
            res[k].append(d[1][i] - d[0][i])
    out = {}
    for k, x in res.items():
        x = np.asarray(x)
        out[k] = round(float(np.mean(x)), 3)
        out[f"{k}_ci"] = f"{np.percentile(x, 2.5):+.3f} to {np.percentile(x, 97.5):+.3f}"
        out[f"{k}_P_gt0"] = round(float(np.mean(x > 0)), 3)
    return out


PAIRS = [
    ("uav", "v1 features", "v1 + form + centre + neighbours"),
    ("uav", "v1 features", "v1 + glacio"),
    ("uav", "v1 + form + centre + neighbours", "all"),
    ("uav", "v1 features", "all"),
    ("uav_v2", "v1 features", "all"),
    ("uav_v3", "v1 features", "all"),
    ("uav_v3", "v1 + form + centre + neighbours", "all"),
]


def main() -> None:
    t0 = time.time()
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(dm.CRS).set_index("id")
    rims = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(dm.CRS)
    rims = rims[(rims.epoch == dm.EPOCH) & (rims.sub_pit != "yes") & rims.id.isin(pts.index)]
    rims = rims.set_index("id")
    n_inv = len(rims)

    def log(msg: str) -> None:
        print(f"[{(time.time() - t0) / 60:5.1f} min] {msg}", flush=True)

    rows, drop_rows, fail_rows, pair_rows, oof = [], [], [], [], {}
    for name in SETS:
        c, groups = features_v2(name)
        c = add_glacio(name, c.reset_index(drop=True), groups)
        chk = blind_spots()
        blocks = dm.block_id(c["cen_x"], c["cen_y"], dm.BLOCK_M)
        evs = {"label rule v1+part" if name != "uav" else "label rule v1": dm.Evaluator(c, rims)}
        if name != "uav":
            c1 = c.assign(mapped_id=c.mapped_id_v1, label=c.mapped_id_v1.notna().astype(int))
            evs["label rule v1"] = dm.Evaluator(c1, rims)
        log(f"{name}: {len(c)} candidates, {c.label.sum()} positive, "
            f"{c.mapped_id.nunique()}/{n_inv} dolines reachable")  # fmt: skip
        oof[name] = {}
        for cfg, gs in ABLATION.items():
            cols = [f for g in gs for f in groups[g]]
            s = dm.oof_scores(dm.matrix(c, cols), c.label.to_numpy(), blocks)
            oof[name][cfg] = s
            for rule, ev in evs.items():
                r = ev.row(s)
                rows.append({"candidates": name, "rule": rule, "features": cfg,
                             "n_candidates": len(c), "reachable": round(
                                 c.mapped_id.nunique() / n_inv if "part" in rule or name == "uav"
                                 else c.mapped_id_v1.nunique() / n_inv, 3),
                             "n_features": len(cols), **r,
                             **blind_top2x(chk, c.geometry.to_numpy(), ev.ranking(s),
                                           n_inv)})  # fmt: skip
            log(f"  {cfg:34s} AP {r['AP']:.3f}  recall2x {rows[-1]['recall_top2x']:.3f} "
                f"[{rows[-1]['recall_top2x_ci']}] ({rows[-1]['rule']})")  # fmt: skip
        full = ABLATION["all"]
        ev = next(iter(evs.values()))
        for n_, a, b in PAIRS:
            if n_ == name:
                pair_rows.append({"candidates": name, "a": a, "b": b,
                                  **paired(ev, oof[name][a], oof[name][b])})  # fmt: skip
        log(f"  paired bootstrap done for {name}")
        base = ev.point(oof[name]["all"])
        for g in full if name == "uav_v3" else []:
            cols = [f for x in full if x != g for f in groups[x]]
            p = ev.point(dm.oof_scores(dm.matrix(c, cols), c.label.to_numpy(), blocks))
            drop_rows.append({"candidates": name, "dropped": g, "AP": round(p["AP"], 3),
                              "AP_loss": round(base["AP"] - p["AP"], 3),
                              "recall_top2x_loss": round(base["recall_top2x"]
                                                         - p["recall_top2x"], 3)})  # fmt: skip
        log(f"  drop-one done for {name}")
        # failure classes of the full model
        s = oof[name]["all"]
        hit, reach = dm.found_top2x(c, s, rims)
        fail_rows.append({"candidates": name, "found_top2x": int(hit.sum()),
                          "ranked_low": int((reach & ~hit).sum()),
                          "not_reached": int((~reach).sum())})  # fmt: skip
        pd.DataFrame(oof[name]).round(4).to_csv(DET / f"oof_scores_v2_{name}.csv", index=False)
        if name != "uav":
            out = c[["walls", "depth_m", "closed_m", "roundness", "area_m2", "mapped_id",
                     "mapped_id_v1", "seed_type", "label", "geometry"]].copy()  # fmt: skip
            out["score"] = s.round(3)
            out["rank"] = dm.nms_rank(c.geometry.to_numpy(), s)
            gpd.GeoDataFrame(out, geometry="geometry", crs=dm.CRS).to_file(
                DET / f"scored_{name}.gpkg", layer="scored", driver="GPKG"
            )
    pd.DataFrame(rows).to_csv(DET / "v2_ablation.csv", index=False)
    pd.DataFrame(drop_rows).to_csv(DET / "v2_dropone.csv", index=False)
    pd.DataFrame(fail_rows).to_csv(DET / "v2_failures.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(DET / "v2_paired.csv", index=False)
    hide = ("AP_ci", "recall_top1x_ci", "precision_min_top1x_ci", "precision_min_top5x_ci")
    for t in (rows, drop_rows, fail_rows, pair_rows):
        d = pd.DataFrame(t)
        print(d.drop(columns=[k for k in hide if k in d]).to_string(index=False))
    log("done")


if __name__ == "__main__":
    main()
