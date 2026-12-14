"""Morphometric grouping of the final Aug 2025 doline inventory.

Design (form first, setting second):
- A. clustering on planform + cross-section only: size log10(D), log10(d/D),
  depth form factor mean/max depth (cone ~1/3, paraboloid ~1/2, cylinder ~1),
  circularity, log10(elongation) and P90 wall slope. Standardised, PCA (>= 90 %
  variance), Ward clustering, k from silhouette and bootstrap stability
  (clusterwise Jaccard, Hennig 2007).
- The clusters are then described by setting, which is NOT an input:
  dGK25 unit, distance to dGK25 fault, elevation, TPI at 25 m and 100 m,
  regional slope, nearest-neighbour distance. Kruskal-Wallis / Fisher tests.
  Keeping geology out of the input is what lets "do form groups follow the
  geology?" stay a test instead of a tautology.
- B. variant with setting added (TPI 100 m, regional slope), compared to A by
  the adjusted Rand index.
- Sensitivity: A without confidence-3 rims.

Units: multi rims (composite outlines) and sub-pits are left out of the
clustering; dolines nested in a multi keep their own rim and are in.
Rim confidence: 1 = sure ... 3 = unsure.

CRS EPSG:32632. DSM: Aug 2025 LiDAR, 20 cm common grid (1 m block mean for TPI).
Outputs: data/processed/doline_groups_20250820.gpkg (points, rims),
outputs/figures/doline_groups_20250820{.csv,_profiles.csv,_context.csv,.png}
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from scipy import stats
from scipy.signal import fftconvolve
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from morphometry import DSM, axis, lid_depth, regional_aspect  # noqa: E402

from master_thesis.dh_uncertainty import block_mean  # noqa: E402
from master_thesis.paths import FIGURES, MANUAL, PROCESSED  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CRS = "EPSG:32632"
EPOCH = "2025-08-20"
OUT = PROCESSED / "doline_groups_20250820.gpkg"
FORM = ["log_D", "log_dD", "form_factor", "circularity", "log_elong", "slope_p90_deg"]
SETTING = ["tpi100_m", "reg_slope_deg"]
CONTEXT = ["elev_m", "tpi25_m", "tpi100_m", "reg_slope_deg", "fault_dist_m", "nn_dist_m"]
K_RANGE = range(2, 8)
N_BOOT = 200
RNG = np.random.default_rng(42)


def tpi_grids(src, radii=(25, 100)) -> tuple[dict, rasterio.Affine]:
    """TPI (z minus mean z within a disc) on a 1 m grid, NaN-aware."""
    f = round(1 / src.res[0])
    z = block_mean(src.read(1, masked=True).astype("f4").filled(np.nan), f)
    tf = src.transform * src.transform.scale(f, f)
    ok = np.isfinite(z)
    zf = np.where(ok, z, 0)
    out = {}
    for r in radii:
        yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
        disc = (xx**2 + yy**2 <= r**2).astype("f4")
        n = fftconvolve(ok.astype("f4"), disc, mode="same")
        m = fftconvolve(zf, disc, mode="same") / np.where(n > 0.3 * disc.sum(), n, np.nan)
        out[r] = z - m
    return out, tf


def ring_mean(grid, tf, geom) -> float:
    ring = geom.exterior
    pts = np.array([ring.interpolate(d).coords[0] for d in np.arange(0, ring.length, 0.5)])
    rows, cols = rasterio.transform.rowcol(tf, pts[:, 0], pts[:, 1])
    rows = np.clip(rows, 0, grid.shape[0] - 1)
    cols = np.clip(cols, 0, grid.shape[1] - 1)
    return float(np.nanmean(grid[rows, cols]))


def metrics(rims: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    r = rims.copy()
    r["area_m2"] = r.area
    r["diam_m"] = 2 * np.sqrt(r.area_m2 / np.pi)
    r["circularity"] = 4 * np.pi * r.area_m2 / r.length**2
    ax = np.array([axis(g) for g in r.geometry])
    r["elongation"], r["axis_deg"] = ax[:, 0], ax[:, 1]
    with rasterio.open(DSM) as src:
        r = r.join(pd.DataFrame([lid_depth(g, src) for g in r.geometry], index=r.index))
        cen = np.c_[r.centroid.x, r.centroid.y]
        r["reg_slope_deg"], r["aspect_deg"] = regional_aspect(src, cen)
        tpi, tf = tpi_grids(src)
        rows, cols = rasterio.transform.rowcol(src.transform, cen[:, 0], cen[:, 1])
        r["elev_m"] = src.read(1)[rows, cols].astype(float)
    for rad, g in tpi.items():
        r[f"tpi{rad}_m"] = [ring_mean(g, tf, geom) for geom in r.geometry]
    r["d_over_D"] = r.max_depth_m / r.diam_m
    r["form_factor"] = r.mean_depth_m / r.max_depth_m
    r["log_D"] = np.log10(r.diam_m)
    r["log_dD"] = np.log10(r.d_over_D.clip(lower=0.01))
    r["log_elong"] = np.log10(r.elongation)
    return r


def ward(x: np.ndarray, k: int) -> np.ndarray:
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x)


def stability(x: np.ndarray, k: int) -> np.ndarray:
    """Mean clusterwise Jaccard over bootstrap resamples (Hennig 2007)."""
    ref = ward(x, k)
    jac = np.zeros((N_BOOT, k))
    for b in range(N_BOOT):
        idx = np.unique(RNG.integers(0, len(x), len(x)))
        lab = ward(x[idx], k)
        for c in range(k):
            a = set(idx[ref[idx] == c])
            jac[b, c] = max(
                (len(a & (s := set(idx[lab == j]))) / len(a | s) for j in range(k)), default=0
            )
    return jac.mean(axis=0)


def cluster(df: pd.DataFrame, cols: list[str], label: str) -> tuple[np.ndarray, pd.DataFrame]:
    z = StandardScaler().fit_transform(df[cols])
    pca = PCA().fit(z)
    n = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.9) + 1)
    x = pca.transform(z)[:, :n]
    rows = []
    for k in K_RANGE:
        lab = ward(x, k)
        jac = stability(x, k)
        rows.append({"k": k, "silhouette": silhouette_score(x, lab), "jaccard_min": jac.min(),
                     "jaccard_mean": jac.mean(), "smallest": np.bincount(lab).min()})  # fmt: skip
    sel = pd.DataFrame(rows).round(3)
    # best silhouette among solutions where every cluster is stable (Jaccard >= 0.6)
    ok = sel[(sel.jaccard_min >= 0.6) & (sel.smallest >= 5)]
    k = int((ok if len(ok) else sel).sort_values("silhouette").k.iloc[-1])
    print(f"\n[{label}] {n} PCs ({pca.explained_variance_ratio_[:n].sum():.0%} var), k = {k}")
    print(sel.to_string(index=False))
    load = pd.DataFrame(pca.components_[:n].T, index=cols,
                        columns=[f"PC{i + 1}" for i in range(n)]).round(2)  # fmt: skip
    print(load.to_string())
    return ward(x, k), x


def order_by_size(df: pd.DataFrame, lab: np.ndarray) -> np.ndarray:
    """Relabel clusters 1..k by median diameter, so labels are stable across runs."""
    med = pd.Series(df.diam_m.to_numpy()).groupby(lab).median().sort_values()
    return pd.Series(lab).map({c: i + 1 for i, c in enumerate(med.index)}).to_numpy()


def main() -> None:
    rims = gpd.read_file(MANUAL / "sinkhole_polygons.gpkg", layer="sinkholes").to_crs(CRS)
    rims = rims[rims.epoch == EPOCH].copy()
    rims["id"] = rims.id.astype(int)
    pts = gpd.read_file(MANUAL / "sinkhole_points.gpkg").to_crs(CRS)
    units = gpd.read_file(PROCESSED / "geology" / "dgk25_vector.gpkg", layer="units").to_crs(CRS)
    faults = gpd.read_file(PROCESSED / "geology" / "dgk25_vector.gpkg", layer="faults")

    r = metrics(rims[rims.sub_pit != "yes"])
    p = pts[["id", "geometry"]].merge(r.drop(columns="geometry"), on="id", how="inner")
    p = gpd.GeoDataFrame(p, geometry="geometry", crs=CRS)
    p["unit"] = gpd.sjoin(p, units[["unit", "geometry"]], how="left").groupby(level=0).unit.first()
    p["bedrock"] = p.unit.eq("Wettersteinkalk")
    p["fault_dist_m"] = p.distance(faults.to_crs(CRS).union_all())
    xy = np.c_[p.geometry.x, p.geometry.y]
    d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    p["nn_dist_m"] = d.min(axis=1)

    use = p[(p.multi != "yes") & p[FORM].notna().all(axis=1)].copy()
    print(f"clustering n = {len(use)} (left out: {len(p) - len(use)} multi rims / no depth)")
    print("\nSpearman correlation of form variables:")
    print(use[FORM].corr("spearman").round(2).to_string())

    lab_a, x_a = cluster(use, FORM, "A form")
    use["group"] = order_by_size(use, lab_a)
    lab_b, _ = cluster(use, FORM + SETTING, "B form + setting")
    use["group_b"] = order_by_size(use, lab_b)
    sure = use.confidence != 3
    lab_s, _ = cluster(use[sure], FORM, "A without confidence 3")
    ari_s = adjusted_rand_score(use.loc[sure, "group"], lab_s)
    print(f"\nARI A vs B: {adjusted_rand_score(use.group, use.group_b):.2f}; "
          f"A vs A-without-conf-3 (same dolines): {ari_s:.2f}")  # fmt: skip

    show = ["diam_m", "max_depth_m", "d_over_D", "form_factor", "circularity", "elongation",
            "slope_p90_deg", "volume_m3"]  # fmt: skip
    prof = use.groupby("group")[show].median().round(2)
    prof.insert(0, "n", use.groupby("group").size())
    print("\nGroup profiles (medians):\n" + prof.to_string())

    ctx = use.groupby("group")[CONTEXT].median().round(1)
    ctx["bedrock_share"] = use.groupby("group").bedrock.mean().round(2)
    tests = {c: stats.kruskal(*[g[c].dropna() for _, g in use.groupby("group")]).pvalue
             for c in CONTEXT}  # fmt: skip
    tests["bedrock_share"] = stats.chi2_contingency(pd.crosstab(use.group, use.bedrock)).pvalue
    ctx.loc["p (KW / chi2)"] = pd.Series(tests).round(3)
    print("\nSetting per group (medians; not used for clustering):\n" + ctx.to_string())
    print("\nA vs B crosstab:\n" + pd.crosstab(use.group, use.group_b).to_string())

    keep = ["id", "group", "group_b", "confidence", "unit", "bedrock", *show, "rim_tilt_deg",
            *CONTEXT, "aspect_deg", "axis_deg"]  # fmt: skip
    use[keep].round(3).to_csv(FIGURES / "doline_groups_20250820.csv", index=False)
    prof.to_csv(FIGURES / "doline_groups_20250820_profiles.csv")
    ctx.to_csv(FIGURES / "doline_groups_20250820_context.csv")
    out = use[[*keep, "geometry"]].copy()
    out.to_file(OUT, layer="points", driver="GPKG")
    rg = rims.merge(use[["id", "group", "group_b"]], on="id", how="inner")
    rg.to_file(OUT, layer="rims", driver="GPKG")

    k = use.group.nunique()
    cmap = plt.get_cmap("tab10")
    fig, axs = plt.subplots(2, 3, figsize=(16, 9))
    a = axs[0, 0]
    for g in range(1, k + 1):
        s = use.group.to_numpy() == g
        a.scatter(x_a[s, 0], x_a[s, 1], s=14, color=cmap(g - 1), label=f"group {g}")
    a.set_xlabel("PC1"), a.set_ylabel("PC2"), a.legend(fontsize=7), a.set_title("form PCA")
    a = axs[0, 1]
    for g in range(1, k + 1):
        s = use[use.group == g]
        a.scatter(s.diam_m, s.max_depth_m, s=14, color=cmap(g - 1))
    xx = np.logspace(-0.3, 1.6, 10)
    for rr, ls in [(0.1, ":"), (0.33, "--"), (1, "-")]:
        a.plot(xx, rr * xx, "k", ls=ls, lw=0.7, label=f"d/D = {rr}")
    a.set_xscale("log"), a.set_yscale("log"), a.legend(fontsize=7)
    a.set_xlabel("D [m]"), a.set_ylabel("max depth [m]")
    for a, col in [(axs[0, 2], "form_factor"), (axs[1, 0], "slope_p90_deg"),
                   (axs[1, 1], "tpi100_m")]:  # fmt: skip
        a.boxplot([use.loc[use.group == g, col].dropna() for g in range(1, k + 1)])
        a.set_xticks(range(1, k + 1), [f"{g}\nn={sum(use.group == g)}" for g in range(1, k + 1)])
        a.set_title(col)
    a = axs[1, 2]
    for g in range(1, k + 1):
        s = use[use.group == g]
        a.scatter(s.geometry.x, s.geometry.y, s=10, color=cmap(g - 1))
    a.set_aspect("equal"), a.set_title("map"), a.tick_params(labelsize=6)
    fig.suptitle(f"Morphometric groups, Aug 2025 rims (n = {len(use)}, Ward on form PCA)")
    fig.tight_layout()
    fig.savefig(FIGURES / "doline_groups_20250820.png", dpi=110)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
