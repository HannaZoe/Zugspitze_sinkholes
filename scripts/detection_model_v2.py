"""RQ1 detection, version 2: the mapper's cues as features, wider candidate set.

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

Candidates: v1 (candidates_uav.gpkg) and v2 (candidates_uav_v2.gpkg: bowl seeds,
nested hollows kept, a candidate inside a rim counts). Models, CV, bootstrap as
detection_model.py; positive-unlabelled metrics (recall of the mapped dolines,
precision_min). v2 candidates are also scored with the v1 matching rule.

Outputs (Master_Thesis/data/processed/detection/): v2_ablation.csv,
v2_dropone.csv, v2_failures.csv, oof_scores_v2_<set>.csv, scored_uav_v2.gpkg
"""

import sys
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from master_thesis.paths import MANUAL

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import detection_model as dm  # noqa: E402
import doline_candidates as dc  # noqa: E402

DET = dm.DET
RES = dm.RES
OPEN_R, OPEN_DIRS = 10.0, 16  # m, directions
EDGE_BAND_PX = 3  # 0.6 m
CORE_SHARE = 0.65  # core = inside pixels at >= this share of the largest distance to the outline
SETS = {"uav": "candidates_uav.gpkg", "uav_v2": "candidates_uav_v2.gpkg"}
GROUPS_V1 = ["shape", "lidar", "rgbdsm", "ortho", "context"]
ABLATION = {
    "v1 features": GROUPS_V1,
    "v1 + form": GROUPS_V1 + ["form"],
    "v1 + centre": GROUPS_V1 + ["centre"],
    "v1 + neighbours": GROUPS_V1 + ["neigh"],
    "v1 + form + centre + neighbours": GROUPS_V1 + ["form", "centre", "neigh"],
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
    if cache.exists() and cache.stat().st_mtime > cand.stat().st_mtime:
        return pd.read_pickle(cache)
    if name == "uav":
        c, groups = dm.features("uav")
    else:  # same v1 feature code on the v2 candidates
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


def main() -> None:
    t0 = time.time()
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(dm.CRS).set_index("id")
    rims = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(dm.CRS)
    rims = rims[(rims.epoch == dm.EPOCH) & (rims.sub_pit != "yes") & rims.id.isin(pts.index)]
    rims = rims.set_index("id")
    n_inv = len(rims)

    def log(msg: str) -> None:
        print(f"[{(time.time() - t0) / 60:5.1f} min] {msg}", flush=True)

    rows, drop_rows, fail_rows, oof = [], [], [], {}
    for name in SETS:
        c, groups = features_v2(name)
        c = c.reset_index(drop=True)
        blocks = dm.block_id(c["cen_x"], c["cen_y"], dm.BLOCK_M)
        evs = {"label rule v1+part" if name == "uav_v2" else "label rule v1": dm.Evaluator(c, rims)}
        if name == "uav_v2":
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
                             "n_features": len(cols), **r})  # fmt: skip
            log(f"  {cfg:34s} AP {r['AP']:.3f}  recall2x {rows[-1]['recall_top2x']:.3f} "
                f"[{rows[-1]['recall_top2x_ci']}] ({rows[-1]['rule']})")  # fmt: skip
        full = ABLATION["v1 + form + centre + neighbours"]
        ev = next(iter(evs.values()))
        base = ev.point(oof[name]["v1 + form + centre + neighbours"])
        for g in full if name == "uav_v2" else []:
            cols = [f for x in full if x != g for f in groups[x]]
            p = ev.point(dm.oof_scores(dm.matrix(c, cols), c.label.to_numpy(), blocks))
            drop_rows.append({"candidates": name, "dropped": g, "AP": round(p["AP"], 3),
                              "AP_loss": round(base["AP"] - p["AP"], 3),
                              "recall_top2x_loss": round(base["recall_top2x"]
                                                         - p["recall_top2x"], 3)})  # fmt: skip
        log(f"  drop-one done for {name}")
        # failure classes of the full model
        s = oof[name]["v1 + form + centre + neighbours"]
        hit, reach = dm.found_top2x(c, s, rims)
        fail_rows.append({"candidates": name, "found_top2x": int(hit.sum()),
                          "ranked_low": int((reach & ~hit).sum()),
                          "not_reached": int((~reach).sum())})  # fmt: skip
        pd.DataFrame(oof[name]).round(4).to_csv(DET / f"oof_scores_v2_{name}.csv", index=False)
        if name == "uav_v2":
            out = c[["walls", "depth_m", "closed_m", "roundness", "area_m2", "mapped_id",
                     "mapped_id_v1", "seed_type", "label", "geometry"]].copy()  # fmt: skip
            out["score"] = s.round(3)
            out["rank"] = (-s).argsort().argsort() + 1
            gpd.GeoDataFrame(out, geometry="geometry", crs=dm.CRS).to_file(
                DET / "scored_uav_v2.gpkg", layer="scored", driver="GPKG"
            )
    pd.DataFrame(rows).to_csv(DET / "v2_ablation.csv", index=False)
    pd.DataFrame(drop_rows).to_csv(DET / "v2_dropone.csv", index=False)
    pd.DataFrame(fail_rows).to_csv(DET / "v2_failures.csv", index=False)
    hide = ("AP_ci", "recall_top1x_ci", "precision_min_top1x_ci", "precision_min_top5x_ci")
    for t in (rows, drop_rows, fail_rows):
        d = pd.DataFrame(t)
        print(d.drop(columns=[k for k in hide if k in d]).to_string(index=False))
    log("done")


if __name__ == "__main__":
    main()
