"""Close-out of the RQ1 detection model: which mapped dolines it finds, and why.

Final configuration (frozen 2026-12-23, no further tuning):
- Aug 2025 UAV only (LiDAR DSM, RGB-SfM DSM, RGB ortho; 20 cm grid);
- stage 1: v3 candidates (h-minima + bowl seeds + closed-depression level
  sets; detection_candidates.py --v3), 12408 candidates;
- stage 2: random forest on all feature groups of detection_model_v2.py
  (44 features), out-of-fold scores from 200 m spatial blocks (5 folds x 5
  repeats), ranking after non-maximum suppression (NMS_SHARE 0.5);
- label rule v1+part (IoU >= 0.25, or the candidate holds the doline point,
  or >= 0.8 of the candidate lies inside the rim).
The ranking is scored_uav_v3.gpkg from detection_model_v2.py.

Parts (description only; no genesis):
1. Per doline: reached by stage 1 (any candidate, also suppressed ones), best
   rank in the kept list, found within K = 1x / 2x / 5x the inventory, best
   outline IoU among kept candidates within 2x.
2. Recall at 2x by doline attribute (diameter, depth, closure, regional slope,
   RGB brightness contrast, RGB-SfM deeper than LiDAR (bridged shaft),
   existence confidence, mapping-round status) with Wilson 95 % intervals,
   plus a logistic regression of found-at-2x on standardised attributes
   (odds ratio per standard deviation, 1000 bootstrap draws). Depth and
   diameter are strongly correlated, so the model uses depth and the ratio
   depth/diameter (a reparametrisation of depth + diameter).
3. Reference from the mapper herself: first mapping round vs the final
   inventory of 2026-12-09 (188 rims; compare_mapping_rounds.py). The second
   round was not blind (edited in the first-round layer), so this agreement is
   an upper bound of a repeat mapping.
4. Effort curve: share of dolines found against the number of kept candidates
   reviewed, with the stage-1 ceiling and the first mapping round.
5. Blind check round 2 (detection_blind_check_2.gpkg), only once verdicts are
   filled in: verdicts per stratum and a precision estimate of the top 2x,
   weighting each candidate-type stratum by its pool size; places judged in
   round 1 enter with their round-1 verdict.

Outputs (Master_Thesis):
- outputs/figures/detection_detectability_20250820.csv (per doline)
- outputs/figures/detection_detectability_bins.csv, _logit.csv, _human_vs_model.csv
- outputs/figures/detection_detectability_20250820.png
- outputs/figures/detection_blind2_*.csv (only with verdicts)

    uv run python scripts/detection_detectability.py
"""

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from sklearn.linear_model import LogisticRegression

from master_thesis.paths import FIGURES, MANUAL, PROCESSED

DET = PROCESSED / "detection"
EPOCH = "20250820"  # file tag
RIM_EPOCH = "2025-08-20"
CRS = "EPSG:32632"
KS = (1, 2, 5)
BRIDGED_M = 0.5  # RGB-SfM depth below the ring exceeds the LiDAR one by this
RGB_EDGE = (223, 224, 225)  # at the edge of the RGB coverage, not counted as bridged
N_BOOT = 1000
SEED = 20261223
VERDICTS = ("doline", "other_hollow", "no_hollow", "unsure")

BLUE, ORANGE, GREY, TEXT, TEXT2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h


def overlaps(a: np.ndarray, b: np.ndarray, share: float = 0.5) -> list[tuple[int, int]]:
    """Index pairs (i in a, j in b) overlapping by >= share of the smaller area."""
    tree = shapely.STRtree(b)
    out = []
    for i, j in zip(*tree.query(a, predicate="intersects"), strict=True):
        inter = shapely.area(shapely.intersection(a[i], b[j]))
        if inter >= share * min(shapely.area(a[i]), shapely.area(b[j])):
            out.append((int(i), int(j)))
    return out


def per_doline(c: gpd.GeoDataFrame, rims: gpd.GeoDataFrame) -> pd.DataFrame:
    n = len(rims)
    kept = c[c["rank"].notna()]
    best = kept.groupby("mapped_id")["rank"].min()
    d = pd.DataFrame(index=rims.index)
    d["reached"] = d.index.isin(c.mapped_id.dropna().astype(int))
    d["best_rank"] = d.index.map(best)
    for k in KS:
        d[f"found_{k}x"] = d.best_rank <= k * n
    # best outline IoU among kept candidates within 2x (any candidate, not only matched)
    top = kept[kept["rank"] <= 2 * n]
    tg, rg = top.geometry.to_numpy(), rims.geometry.to_numpy()
    iou = np.zeros(n)
    tree = shapely.STRtree(tg)
    for i, j in zip(*tree.query(rg, predicate="intersects"), strict=True):
        u = shapely.area(shapely.union(rg[i], tg[j]))
        iou[i] = max(iou[i], shapely.area(shapely.intersection(rg[i], tg[j])) / u)
    d["best_iou_2x"] = iou.round(3)
    return d


def attributes(d: pd.DataFrame, pts: pd.DataFrame) -> pd.DataFrame:
    sig = pd.read_csv(FIGURES / f"doline_signatures_{EPOCH}.csv").set_index("id")
    cols = ["diam_m", "max_depth_m", "prof_closure_share", "reg_slope_deg",
            "vis_lidar", "vis_rgb_brightness", "confidence", "multi"]  # fmt: skip
    d = d.join(sig[cols]).rename(columns={"confidence": "extent_confidence"})
    d["existence_confidence"] = d.index.map(pts.confidence)
    diff = sig.rgbdsm_depth_below_ring - sig.lidar_depth_below_ring
    d["sfm_minus_lidar_m"] = diff.reindex(d.index).round(2)
    d["bridged"] = (d.sfm_minus_lidar_m > BRIDGED_M) & ~d.index.isin(RGB_EDGE)
    rounds = pd.read_csv(FIGURES / f"mapping_rounds_{EPOCH}.csv").set_index("id")
    d["round_status"] = d.index.map(rounds.status).fillna("added after 2026-12-09")
    return d


BINS = {
    "diam_m": ([0, 2, 4, 8, np.inf], ["<= 2 m", "2-4 m", "4-8 m", "> 8 m"]),
    "max_depth_m": ([0, 0.3, 0.7, 1.5, np.inf], ["< 0.3 m", "0.3-0.7 m", "0.7-1.5 m", "> 1.5 m"]),
    "prof_closure_share": ([-np.inf, 0.25, 0.75, np.inf],
                           ["open (< 0.25)", "partly (0.25-0.75)", "closed (>= 0.75)"]),
    "reg_slope_deg": ([0, 10, 20, np.inf], ["< 10 deg", "10-20 deg", ">= 20 deg"]),
    "vis_lidar": ([-np.inf, 3, 10, np.inf], ["< 3", "3-10", ">= 10"]),
    "vis_rgb_brightness": ([-np.inf, 1, 3, np.inf], ["< 1", "1-3", ">= 3"]),
}  # fmt: skip


def bin_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(attr, label, m):
        k, n = int(d.found_2x[m].sum()), int(m.sum())
        lo, hi = wilson(k, n)
        rows.append({"attribute": attr, "class": label, "n": n,
                     "reached": round(d.reached[m].mean(), 3) if n else np.nan,
                     "recall_2x": round(k / n, 3) if n else np.nan,
                     "ci_lo": round(lo, 3), "ci_hi": round(hi, 3)})  # fmt: skip

    for attr, (edges, labels) in BINS.items():
        b = pd.cut(d[attr], edges, labels=labels, right=False)
        for lab in labels:
            add(attr, lab, (b == lab).to_numpy())
        if d[attr].isna().any():
            add(attr, "not available", d[attr].isna().to_numpy())
    for attr in ("bridged", "existence_confidence", "extent_confidence", "multi",
                 "round_status"):  # fmt: skip
        for v in sorted(d[attr].dropna().unique(), key=str):
            add(attr, str(v), (d[attr] == v).to_numpy())
    return pd.DataFrame(rows)


def logit(d: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame({
        "log10 max depth": np.log10(d.max_depth_m.clip(lower=0.05)),
        "log10 depth/diameter": np.log10(d.max_depth_m.clip(lower=0.05) / d.diam_m),
        "closure share": d.prof_closure_share.clip(-1, 1),
        "regional slope": d.reg_slope_deg,
        "RGB brightness contrast": np.log1p(d.vis_rgb_brightness.clip(lower=0)),
    })  # fmt: skip
    n_imp = x.isna().sum()
    x = x.fillna(x.median())
    z = ((x - x.mean()) / x.std()).to_numpy()
    y = d.found_2x.to_numpy().astype(int)

    def fit(zz, yy):
        return LogisticRegression(C=np.inf, max_iter=1000).fit(zz, yy).coef_[0]

    b = fit(z, y)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            boot.append(fit(z[i], y[i]))
    boot = np.array(boot)
    return pd.DataFrame({
        "predictor": x.columns, "odds_ratio_per_sd": np.exp(b).round(2),
        "ci_lo": np.exp(np.percentile(boot, 2.5, axis=0)).round(2),
        "ci_hi": np.exp(np.percentile(boot, 97.5, axis=0)).round(2),
        "n_imputed": n_imp.to_numpy(),
    })  # fmt: skip


def human_vs_model(d: pd.DataFrame, c: gpd.GeoDataFrame) -> pd.DataFrame:
    r = pd.read_csv(FIGURES / f"mapping_rounds_{EPOCH}.csv")
    dropped = gpd.read_file(PROCESSED / "review" / f"mapping_rounds_{EPOCH}.gpkg", layer="dropped")
    n_final = len(r)
    old = gpd.read_file(MANUAL / "first_round" / "sinkhole_polygons.gpkg")
    n_first = int((old.epoch == RIM_EPOCH).sum())
    found = int((r.status != "new").sum())
    rows = [{"who": "mapper, first round", "reviewed": f"drew {n_first} rims",
             "recall": round(found / n_final, 3),
             "precision": round(1 - len(dropped) / n_first, 3),
             "outline_iou_ge_0.5": round(int((r.iou >= 0.5).sum()) / n_final, 3),
             "basis": f"final inventory of 2026-12-09 ({n_final} rims)"}]  # fmt: skip
    n = len(d)
    kept = c[c["rank"].notna()]
    for k in KS:
        top = kept[kept["rank"] <= k * n]
        rows.append({"who": f"model, top {k}x", "reviewed": f"{k * n} candidates",
                     "recall": round(d[f"found_{k}x"].mean(), 3),
                     "precision": f">= {top.label.mean():.3f} (lower bound)",
                     "outline_iou_ge_0.5": round((d.best_iou_2x >= 0.5).mean(), 3)
                     if k == 2 else np.nan,
                     "basis": f"current inventory ({n} dolines)"})  # fmt: skip
    # where the model ranks the rims the mapper drew first and dropped later
    kg = kept.geometry.to_numpy()
    dg = dropped.to_crs(c.crs).geometry.to_numpy()
    rank = np.full(len(dg), np.inf)
    for i, j in overlaps(dg, kg):
        rank[i] = min(rank[i], kept["rank"].iloc[j])
    rows.append({"who": "dropped first-round rims in the model's top 2x",
                 "reviewed": "", "recall": f"{int((rank <= 2 * n).sum())}/{len(dg)}",
                 "precision": "", "outline_iou_ge_0.5": np.nan,
                 "basis": f"top 5x: {int((rank <= 5 * n).sum())}/{len(dg)}"})  # fmt: skip
    return pd.DataFrame(rows), found / n_final, n_first / n_final


def figure(d: pd.DataFrame, bins: pd.DataFrame, human: tuple[float, float]) -> None:
    n = len(d)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})  # fmt: skip
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.4, 1, 1]}
    )
    xs = np.linspace(0, 10, 401)
    ranks = d.best_rank.to_numpy()
    ys = [(ranks <= x * n).mean() for x in xs]
    a.plot(xs, ys, color=BLUE, lw=2, label="model (final, after NMS)")
    ceil = d.reached.mean()
    a.axhline(ceil, color=GREY, lw=1, ls="--")
    a.text(10, ceil + 0.015, f"stage-1 ceiling {ceil:.0%}", ha="right", va="bottom",
           color=TEXT2, fontsize=8)  # fmt: skip
    for k in KS:
        v = d[f"found_{k}x"].mean()
        a.plot(k, v, "o", ms=5, color=BLUE, mec="white", mew=1.5)
        a.annotate(f"{v:.0%} at {k}x", (k, v), xytext=(6, -12), textcoords="offset points",
                   color=TEXT, fontsize=8)  # fmt: skip
    hr, hx = human
    a.plot(hx, hr, "D", ms=8, color=ORANGE, mec="white", mew=1.5)
    a.annotate("mapper, round 1", (hx, hr), xytext=(0, 9), ha="center", va="bottom",
               textcoords="offset points", color=TEXT, fontsize=8)  # fmt: skip
    a.set(xlim=(0, 10), ylim=(0, 1), xlabel="candidates reviewed (multiple of the inventory)",
          ylabel="share of mapped dolines found")  # fmt: skip
    a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    a.grid(color="#e6e6e6", lw=0.6)
    a.set_axisbelow(True)
    a.set_title("a  Review effort", loc="left", color=TEXT, fontsize=10)
    for ax, attr, title in ((b, "diam_m", "b  By rim diameter"),
                            (c, "max_depth_m", "c  By maximum depth")):  # fmt: skip
        s = bins[bins.attribute == attr].reset_index(drop=True)
        yv = np.arange(len(s))[::-1]
        ax.barh(yv, s.recall_2x, height=0.45, color=BLUE)
        ax.errorbar(s.recall_2x, yv, xerr=[s.recall_2x - s.ci_lo, s.ci_hi - s.recall_2x],
                    fmt="none", ecolor=TEXT2, lw=1, capsize=2)  # fmt: skip
        for y, (_, r) in zip(yv, s.iterrows(), strict=True):
            ax.text(1.03, y, f"{r.recall_2x:.0%}\nn = {r.n}", va="center", color=TEXT,
                    fontsize=8)  # fmt: skip
        ax.set_yticks(yv, s["class"])
        ax.set(xlim=(0, 1), xlabel="share found within 2x")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", color=TEXT, fontsize=10)
    for ax in (a, b, c):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / f"detection_detectability_{EPOCH}.png", dpi=200)
    plt.close(fig)


def blind_round2(c: gpd.GeoDataFrame, n: int) -> None:
    path = MANUAL / "detection_blind_check_2.gpkg"
    chk = gpd.read_file(path, layer="check")
    if chk.verdict.notna().sum() == 0:
        print("blind check round 2: no verdicts yet, skipped")
        return
    key = pd.read_csv(DET / "blind_key_2.csv")
    j = chk.drop(columns="geometry").merge(key, on="check_no")
    open_ = int(j.verdict.isna().sum())
    if open_:
        print(f"blind check round 2: {open_} of {len(j)} still without verdict")
    j = j[j.verdict.notna()]
    rows = []
    for st, g in j.groupby("stratum"):
        row = {"stratum": st, "pool": int(g.n_stratum.iloc[0]), "judged": len(g)}
        for v in VERDICTS:
            k = int((g.verdict == v).sum())
            lo, hi = wilson(k, len(g))
            row[v] = k
            row[f"{v}_share"] = f"{k / len(g):.2f} [{lo:.2f}-{hi:.2f}]"
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(FIGURES / "detection_blind2_strata.csv", index=False)
    print(t.to_string(index=False))
    # precision estimate of the top 2x kept list
    kept = c[c["rank"].notna() & (c["rank"] <= 2 * n)]
    n_map = int(kept.label.sum())
    unk = kept[kept.label == 0]
    r1 = gpd.read_file(MANUAL / "detection_blind_check.gpkg", layer="check").to_crs(c.crs)
    r1 = r1[r1.verdict.notna()].reset_index(drop=True)
    seen = {}
    for i, jj in overlaps(unk.geometry.to_numpy(), r1.geometry.to_numpy()):
        seen.setdefault(i, r1.verdict[jj])
    r1_counts = pd.Series(list(seen.values())).value_counts()
    est = {}
    for v in ("doline", "other_hollow"):
        x = n_map + r1_counts.get(v, 0) if v == "doline" else r1_counts.get(v, 0)
        for _, r in t[t.stratum.str.startswith("top2x_")].iterrows():
            x += r.pool * r[v] / r.judged
        est[v] = x
    tot = len(kept)
    out = pd.DataFrame([{
        "top2x_kept": tot, "mapped": n_map, "unmapped_judged_in_round1": len(seen),
        "unmapped_in_strata": int(t[t.stratum.str.startswith("top2x_")].pool.sum()),
        "precision_lower_bound": round(n_map / tot, 3),
        "precision_est_doline": round(est["doline"] / tot, 3),
        "precision_est_any_hollow": round((est["doline"] + est["other_hollow"]) / tot, 3),
    }])  # fmt: skip
    out.to_csv(FIGURES / "detection_blind2_precision.csv", index=False)
    print(out.T.to_string(header=False))


def main() -> None:
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").set_index("id")
    rims = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes")
    rims = rims[(rims.epoch == RIM_EPOCH) & (rims.sub_pit != "yes") & rims.id.isin(pts.index)]
    c = gpd.read_file(DET / "scored_uav_v3.gpkg", layer="scored")
    rims = rims.to_crs(CRS).set_index("id")
    c = c.to_crs(CRS)
    d = attributes(per_doline(c, rims), pts)
    d.to_csv(FIGURES / f"detection_detectability_{EPOCH}.csv")
    n = len(d)
    print(f"{n} dolines; reached {d.reached.sum()}; "
          + ", ".join(f"found {k}x {d[f'found_{k}x'].sum()}" for k in KS))  # fmt: skip
    bins = bin_table(d)
    bins.to_csv(FIGURES / "detection_detectability_bins.csv", index=False)
    print(bins.to_string(index=False))
    lg = logit(d)
    lg.to_csv(FIGURES / "detection_detectability_logit.csv", index=False)
    print(lg.to_string(index=False))
    hm, h_rec, h_x = human_vs_model(d, c)
    hm.to_csv(FIGURES / "detection_detectability_human_vs_model.csv", index=False)
    print(hm.to_string(index=False))
    miss = d[~d.found_2x]
    print(f"missed at 2x: {len(miss)} (not reached {int((~miss.reached).sum())}, "
          f"ranked low {int(miss.reached.sum())}); bridged among them "
          f"{int(miss.bridged.sum())} of {int(d.bridged.sum())}")  # fmt: skip
    figure(d, bins, (h_rec, h_x))
    blind_round2(c, n)


if __name__ == "__main__":
    main()
