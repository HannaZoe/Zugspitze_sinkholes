"""What the doline groups have in common: desk check (results; no genesis).

A field visit of the groups is not possible before submission (snow until about
July), so this uses what exists: the DBSCAN groups of doline_distribution.py,
the shape classes of doline_classes.py, the snow masks of 12 epochs
(make_snow_masks.py), the DGM1 and the Aug 2026 field notes. EPSG:32632.

1. Within-group similarity: are dolines of one group more alike than dolines
   drawn at random from all grouped dolines (group sizes kept, N_PERM
   permutations)? Pooled within-group variance of log D, log depth, d/D, form
   factor and elongation; share of same-class pairs for the proportion class.
   Neighbours share their setting, so "alike" is a description, not a cause.
2. Setting covariates on the 2 m grid of doline_distribution.py:
   - early-summer snow frequency: share of SNOW_EPOCHS (June-July with more
     than ~10 % snow cover) in which a cell is snow-covered; doline interiors
     (rims + RIM_BUF_M) masked out because dolines are snow traps themselves,
     then a NaN-aware Gaussian with SNOW_SIGMA_M, so it describes the
     surroundings, not the hollow;
   - topographic position: DGM1 smoothed at TPI_INNER_M minus smoothed at
     TPI_OUTER_M (negative = local hollow, positive = local high).
   Doline density per ha by class of each (bedrock only), grouped vs isolated
   dolines (Mann-Whitney).
3. Does the setting explain the clustering? Poisson models of the bedrock cell
   counts with slope, + snow, + TPI (AIC, block bootstrap, as
   doline_distribution.py), then the pair correlation g(r) against the slope
   model and against the slope + snow + TPI model (Monte Carlo, ERL envelope).
   If the groups were the snow-rich hollows, the clustering would vanish under
   the full model.
4. Group table with the field notes inside each group hull (+ FIELD_BUF_M),
   and an atlas (LiDAR hillshade and RGB ortho per group, rims coloured by
   proportion class) for reading the groups by eye.

Outputs (Master_Thesis): outputs/figures/doline_groups_context_20250820{.png,
_density.csv, _models.csv, _coef.csv, _g.csv, _similarity.csv, _groups.csv,
_atlas.pdf}

    uv run python scripts/doline_groups_context.py
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from matplotlib.backends.backend_pdf import PdfPages
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject
from rasterio.windows import from_bounds
from scipy import ndimage, stats

from master_thesis.paths import FIELD_DATA, FIGURES, INTERIM, PROCESSED

sys.path.insert(0, str(Path(__file__).parent))
import doline_distribution as dd  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CRS = dd.CRS
TAG = "20250820"
RES = dd.RES
SNOW_EPOCHS = ("20060702", "20120727", "20150701", "20220612", "20240730", "20250604")
SNOW_MIN_EPOCHS = 4
SNOW_SIGMA_M = 10.0
RIM_BUF_M = 1.0
TPI_INNER_M, TPI_OUTER_M = 5.0, 50.0
N_PERM = 4999
FIELD_BUF_M = 5.0
GRID = INTERIM / "coregistered_20cm"
HILLSHADE = GRID / "hillshade" / "20250820_terra_ppk_lidar_dsm_hillshade_multi.tif"
ORTHO = GRID / "20250820_terra_ppk_rgb_om.tif"
OUT = FIGURES / f"doline_groups_context_{TAG}"
BLUE, ORANGE, AQUA, YELLOW, GREY, TEXT, TEXT2 = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#9c9c9c",
    "#191919",
    "#666666",
)
CLASS_COL = {"dish": AQUA, "funnel": BLUE, "steep funnel": ORANGE, "compound": YELLOW}
rng = np.random.default_rng(20261226)


# ---------------------------------------------------------------- covariates
def nan_gauss(a: np.ndarray, sigma_m: float) -> np.ndarray:
    ok = np.isfinite(a)
    num = ndimage.gaussian_filter(np.where(ok, a, 0.0), sigma_m / RES)
    den = ndimage.gaussian_filter(ok.astype(float), sigma_m / RES)
    return num / np.where(den > 0.2, den, np.nan)


def snow_frequency(d: dict) -> np.ndarray:
    h, w = d["mask"].shape
    rims = d["pg"].geometry.buffer(RIM_BUF_M)
    per_epoch = []
    for e in SNOW_EPOCHS:
        with rasterio.open(PROCESSED / "snow" / f"snow_{e}.tif") as src:
            s = src.read(1).astype("f4")
            s[s == src.nodata] = np.nan
            inside = rasterize(
                [(g, 1) for g in rims], s.shape, transform=src.transform, dtype="uint8"
            ).astype(bool)
            s[inside] = np.nan
            out = np.full((h, w), np.nan, "f4")
            reproject(
                s,
                out,
                src_transform=src.transform,
                src_crs=CRS,
                dst_transform=d["tf"],
                dst_crs=CRS,
                resampling=Resampling.average,
                src_nodata=np.nan,
                dst_nodata=np.nan,
            )
        per_epoch.append(out)
    stack = np.stack(per_epoch)
    n_ok = np.isfinite(stack).sum(0)
    freq = np.where(n_ok >= SNOW_MIN_EPOCHS, np.nanmean(stack, 0), np.nan)
    return nan_gauss(freq, SNOW_SIGMA_M)


def add_covariates(d: dict) -> dict:
    d["snow"] = snow_frequency(d)
    d["tpi"] = nan_gauss(d["elev"], TPI_INNER_M) - nan_gauss(d["elev"], TPI_OUTER_M)
    return d


_design0, _names0 = dd.design, dd.names


def design(d: dict, terms: tuple[str, ...], sel: np.ndarray) -> np.ndarray:
    x = _design0(d, tuple(t for t in terms if t not in ("snow", "tpi")), sel)
    extra = []
    if "snow" in terms:
        extra.append(d["snow"][sel] * 10)  # per 10 % of the epochs
    if "tpi" in terms:
        extra.append(d["tpi"][sel])  # per m
    return np.column_stack([x, *extra]) if extra else x


def names(terms: tuple[str, ...]) -> list[str]:
    out = _names0(tuple(t for t in terms if t not in ("snow", "tpi")))
    if "snow" in terms:
        out.append("snow frequency (per 10 %)")
    if "tpi" in terms:
        out.append("TPI 5/50 m (per m)")
    return out


dd.design, dd.names = design, names  # poisson_models looks them up at call time
MODELS_CTX = {
    "null": (),
    "slope": ("slope",),
    "slope + snow": ("slope", "snow"),
    "slope + TPI": ("slope", "tpi"),
    "slope + snow + TPI": ("slope", "snow", "tpi"),
}


# ---------------------------------------------------------------- analyses
def density(d: dict, sel: np.ndarray) -> pd.DataFrame:
    cell_ha = RES**2 / 1e4
    rows = []
    for var, edges in (
        ("snow", [0, 0.1, 0.2, 0.3, 0.5, 1.01]),
        ("tpi", [-20, -3, -1, 1, 3, 20]),
    ):
        a, p = d[var], dd.at(d, d[var])
        inp = dd.at(d, sel)
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            cells = sel & (a >= lo) & (a < hi)
            k, area = int((inp & (p >= lo) & (p < hi)).sum()), cells.sum() * cell_ha
            ci = dd.poisson_ci(k, area) if area else (np.nan, np.nan)
            rows.append(
                {
                    "variable": var,
                    "class": f"{lo:g} to {hi:g}",
                    "n": k,
                    "area_ha": round(area, 2),
                    "per_ha": round(k / area, 2) if area else np.nan,
                    "ci_lo": round(ci[0], 2),
                    "ci_hi": round(ci[1], 2),
                }
            )
    return pd.DataFrame(rows)


def pooled_var(v: np.ndarray, g: np.ndarray) -> float:
    s = pd.Series(v).groupby(g)
    return float(((s.transform("mean") - v) ** 2).sum() / (len(v) - s.ngroups))


def same_pairs(c: np.ndarray, g: np.ndarray) -> float:
    k = pd.crosstab(g, c).to_numpy()
    n = k.sum(1)
    return float((k * (k - 1)).sum() / (n * (n - 1)).sum())


def similarity(pts: pd.DataFrame) -> pd.DataFrame:
    gp = pts[pts.group >= 0]
    g = gp.group.to_numpy()
    tests = {
        "log10 diameter": (np.log10(gp.diam_m), pooled_var),
        "log10 depth": (np.log10(gp.max_depth_m), pooled_var),
        "d/D": (gp.d_over_D, pooled_var),
        "form factor": (gp.ff, pooled_var),
        "elongation": (gp.elongation, pooled_var),
        "proportion class (same-class pairs)": (gp.cls.astype(str), same_pairs),
    }
    rows = []
    for name, (v, f) in tests.items():
        v = np.asarray(v)
        obs = f(v, g)
        perm = np.array([f(v, rng.permutation(g)) for _ in range(N_PERM)])
        more_alike = perm <= obs if f is pooled_var else perm >= obs
        rows.append(
            {
                "variable": name,
                "observed": round(obs, 4),
                "random_mean": round(perm.mean(), 4),
                "ratio": round(obs / perm.mean(), 2),
                "p_more_alike": round((more_alike.sum() + 1) / (N_PERM + 1), 4),
            }
        )
    return pd.DataFrame(rows)


def field_notes(hulls: gpd.GeoDataFrame) -> pd.Series:
    a = gpd.read_file(FIELD_DATA / "fieldwork_annotations.gpkg").to_crs(CRS)
    a = a[a.geometry.is_valid & ~a.geometry.is_empty & a.notes.notna()]
    zones = hulls.assign(geometry=hulls.buffer(FIELD_BUF_M))[["group", "geometry"]]
    j = gpd.sjoin(a, zones, predicate="within")
    clean = j.notes.str.replace(r"\s+", " ", regex=True).str.strip()
    return clean.groupby(j.group).agg(" | ".join)


def atlas(
    pts: gpd.GeoDataFrame, rims: gpd.GeoDataFrame, hulls: gpd.GeoDataFrame, table: pd.DataFrame
) -> None:
    hs, rgb = rasterio.open(HILLSHADE), rasterio.open(ORTHO)
    with PdfPages(f"{OUT}_atlas.pdf") as pdf:
        for i0 in range(0, len(hulls), 2):
            fig, axs = plt.subplots(2, 2, figsize=(11, 10.5))
            for row, (_, h) in zip(axs, hulls.iloc[i0 : i0 + 2].iterrows(), strict=False):
                x0, y0, x1, y1 = h.geometry.buffer(8).bounds
                half = max(x1 - x0, y1 - y0) / 2
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                b = (cx - half, cy - half, cx + half, cy + half)
                px = int(min(800, 2 * half / 0.2))
                for a, src, gray in ((row[0], hs, True), (row[1], rgb, False)):
                    img = src.read(
                        window=from_bounds(*b, src.transform),
                        boundless=True,
                        fill_value=0,
                        out_shape=(src.count, px, px),
                        resampling=Resampling.average,
                    )
                    img = img[0] if gray else np.moveaxis(img[:3], 0, -1).clip(0, 255).astype("u1")
                    a.imshow(img, extent=(b[0], b[2], b[1], b[3]), cmap="gray" if gray else None)
                    r = rims[rims.id.isin(pts.id[pts.group == h.group])]
                    for c, col in CLASS_COL.items():
                        sub = r[r.cls == c]
                        if len(sub):
                            sub.boundary.plot(ax=a, color=col, lw=1.4)
                    for _, rr in r.iterrows():
                        p = rr.geometry.representative_point()
                        a.annotate(
                            str(rr.id),
                            (p.x, p.y),
                            fontsize=7,
                            color="white",
                            ha="center",
                            va="center",
                            bbox={"boxstyle": "round,pad=0.1", "fc": TEXT, "alpha": 0.6, "lw": 0},
                        )
                    a.set(xlim=(b[0], b[2]), ylim=(b[1], b[3]), xticks=[], yticks=[])
                t = table.loc[h.group]
                row[0].set_title(
                    f"group {h.group}: {int(t.n)} dolines, span {t.span_m:.0f} m, "
                    f"{t.classes}; snow {t.snow:.2f}, TPI {t.tpi:+.2f} m",
                    fontsize=9,
                    loc="left",
                )
                note = t.field_notes if isinstance(t.field_notes, str) else "no field notes"
                row[1].set_title(
                    note[:110] + ("..." if len(note) > 110 else ""),
                    fontsize=7,
                    loc="left",
                    color=TEXT2,
                )
            for a in axs.ravel():
                if not a.images:
                    a.axis("off")
            handles = [plt.Line2D([], [], color=c, lw=2, label=k) for k, c in CLASS_COL.items()]
            fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
            fig.suptitle(
                "Doline groups (DBSCAN), Aug 2025: LiDAR hillshade | RGB ortho; "
                "rim colour = proportion class",
                fontsize=10,
            )
            fig.tight_layout(rect=(0, 0.03, 1, 0.97))
            pdf.savefig(fig, dpi=150)
            plt.close(fig)


def figure(dens: pd.DataFrame, res: dict, sim: pd.DataFrame) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    a, b, c, e = ax.ravel()
    for x, var, col, lab in (
        (a, "snow", BLUE, "early-summer snow frequency (surroundings)"),
        (b, "tpi", ORANGE, "TPI 5/50 m (m; < 0 = local hollow)"),
    ):
        t = dens[(dens.variable == var) & (dens.area_ha >= 0.5)]
        pos = np.arange(len(t))
        x.bar(pos, t.per_ha, color=col, width=0.7)
        x.errorbar(
            pos,
            t.per_ha,
            yerr=[t.per_ha - t.ci_lo, t.ci_hi - t.per_ha],
            fmt="none",
            ecolor=TEXT,
            lw=1,
            capsize=3,
        )
        x.set_xticks(
            pos,
            [f"{c}\n({a:.1f} ha)" for c, a in zip(t["class"], t.area_ha, strict=True)],
            fontsize=7,
        )
        x.set(xlabel=lab, ylabel="dolines per ha (bedrock)")
    a.set_title("a  Density by snow frequency", loc="left")
    b.set_title("b  Density by topographic position", loc="left")
    for name, col in res.items():
        r = res[name]
        c.fill_between(dd.R, r["envg"]["lo"], r["envg"]["hi"], color=col["colour"], alpha=0.2, lw=0)
        c.plot(dd.R, r["g_mean"], color=col["colour"], ls="--", lw=1)
    obs = next(iter(res.values()))["g"]
    c.plot(dd.R, obs, color=TEXT, lw=1.8, label="observed (bedrock)")
    for name, r in res.items():
        c.plot([], [], color=r["colour"], lw=6, alpha=0.4, label=f"{name}: 95 % envelope, mean")
    c.axhline(1, color=GREY, lw=0.8)
    c.set(xlim=(0, 100), xlabel="distance r (m)", ylabel="pair correlation g(r)")
    c.set_yscale("log")
    c.legend(fontsize=7, frameon=False)
    c.set_title("c  Clustering against the setting models", loc="left")
    pos = np.arange(len(sim))
    e.barh(pos, sim.ratio, color=[AQUA if p < 0.05 else GREY for p in sim.p_more_alike])
    for i, (rt, p) in enumerate(zip(sim.ratio, sim.p_more_alike, strict=True)):
        lab = "p < 0.001" if p < 0.001 else f"p {p:.3f}"
        e.text(max(rt, 1) + 0.02, i, lab, va="center", fontsize=7, color=TEXT2)
    e.axvline(1, color=TEXT, lw=0.8)
    e.set_yticks(pos, sim.variable, fontsize=8)
    e.invert_yaxis()
    e.set(
        xlabel="within-group variance / random (< 1: more alike)\n"
        "class row: same-class pairs / random (> 1: more alike)"
    )
    e.set_title("d  Are group members alike?", loc="left")
    for x in ax.ravel():
        x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT}.png", dpi=200)


def main() -> None:
    d = add_covariates(dd.load())
    bed = d["mask"] & (d["litho"] == 0) & np.isfinite(d["snow"]) & np.isfinite(d["tpi"])
    inb = dd.at(d, bed)
    print(f"bedrock with covariates: {bed.sum() * RES**2 / 1e4:.1f} ha, {inb.sum()} dolines")

    db = gpd.read_file(
        PROCESSED / "distribution" / f"doline_groups_dbscan_{TAG}.gpkg", layer="dolines"
    )
    hulls = gpd.read_file(
        PROCESSED / "distribution" / f"doline_groups_dbscan_{TAG}.gpkg", layer="groups"
    )
    cl = pd.read_csv(FIGURES / f"doline_classes_{TAG}.csv")
    pts = d["pg"][["id", "geometry"]].assign(
        snow=dd.at(d, d["snow"]), tpi=dd.at(d, d["tpi"]), slope=dd.at(d, d["slope"]), bedrock=inb
    )
    pts = pts.merge(db[["id", "group"]], on="id").merge(
        cl[["id", "cls", "d_over_D", "ff", "elongation", "diam_m", "max_depth_m"]], on="id"
    )

    dens = density(d, bed)
    print(dens.to_string(index=False))
    pb = pts[pts.bedrock]
    for v in ("snow", "tpi", "slope"):
        gi, ii = pb.loc[pb.group >= 0, v].dropna(), pb.loc[pb.group < 0, v].dropna()
        p = stats.mannwhitneyu(gi, ii).pvalue
        print(f"{v}: grouped median {gi.median():.3f} vs isolated {ii.median():.3f}, MW p {p:.3f}")
    bg = {v: d[v][bed] for v in ("snow", "tpi")}
    for v in ("snow", "tpi"):
        print(
            f"{v}: bedrock cells median {np.median(bg[v]):.3f}; doline points "
            f"{pb[v].median():.3f}; KS p {stats.ks_2samp(pb[v].dropna(), bg[v]).pvalue:.4f}"
        )

    # snow of the surroundings vs doline proportion (Veress 2017: snow fill and doline form)
    for v in ("snow", "slope", "tpi"):
        r = stats.spearmanr(pb.d_over_D, pb[v], nan_policy="omit")
        print(f"d/D vs {v}: Spearman rho {r.statistic:.2f}, p {r.pvalue:.4f}")
    r = stats.spearmanr(pb.snow, pb.slope, nan_policy="omit")
    print(f"snow vs slope at the dolines: rho {r.statistic:.2f}")
    by = pb.groupby("cls").snow
    print(
        "snow by class: "
        + ", ".join(
            f"{k} {v:.2f} (n {n})" for (k, v), n in zip(by.median().items(), by.size(), strict=True)
        )
    )
    dish, fun = pb.snow[pb.cls == "dish"].dropna(), pb.snow[pb.cls == "funnel"].dropna()
    print(f"dish vs funnel snow: MW p {stats.mannwhitneyu(dish, fun).pvalue:.4f}")
    ok = pb[["d_over_D", "snow", "slope"]].notna().all(1)
    q = pb[ok]
    rk = q[["d_over_D", "snow", "slope"]].rank()
    res_d = rk.d_over_D - np.polyval(np.polyfit(rk.slope, rk.d_over_D, 1), rk.slope)
    res_s = rk.snow - np.polyval(np.polyfit(rk.slope, rk.snow, 1), rk.slope)
    r = stats.pearsonr(res_d, res_s)
    print(
        f"d/D vs snow, slope partialled out (rank partial): r {r.statistic:.2f}, p {r.pvalue:.4f}"
    )
    pts.drop(columns="geometry").to_csv(f"{OUT}_dolines.csv", index=False)

    sim = similarity(pts)
    print("\nwithin-group similarity:\n" + sim.to_string(index=False))

    models, coef, lam_full = dd.poisson_models(d, bed, MODELS_CTX, "bedrock")
    print("\n" + models.to_string(index=False) + "\n" + coef.to_string(index=False))
    # both fitted explicitly so the comparison does not depend on which one AIC picks
    lams = {}
    for nm in ("slope", "slope + snow + TPI"):
        _, _, lams[nm] = dd.poisson_models(d, bed, {nm: MODELS_CTX[nm]}, "bedrock")
    idx = np.flatnonzero(inb)
    gtab, res = dd.second_order(
        d,
        [
            {"name": f"bedrock vs {nm} model", "mask": bed, "idx": idx, "lam": lam}
            for nm, lam in lams.items()
        ],
    )
    for r, col in zip(res.values(), (BLUE, ORANGE), strict=True):
        r["colour"] = col

    table = (
        pts[pts.group >= 0]
        .groupby("group")
        .agg(
            n=("id", "size"),
            snow=("snow", "median"),
            tpi=("tpi", "median"),
            slope=("slope", "median"),
            D_med_m=("diam_m", "median"),
            depth_med_m=("max_depth_m", "median"),
            classes=("cls", lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().items())),
            ids=("id", lambda s: " ".join(map(str, sorted(s)))),
        )
    )
    table = table.join(hulls.set_index("group")[["span_m", "hull_area_m2"]])
    table["field_notes"] = field_notes(hulls)
    print(f"\ngroups with field notes: {table.field_notes.notna().sum()} of {len(table)}")

    dens.to_csv(f"{OUT}_density.csv", index=False)
    models.to_csv(f"{OUT}_models.csv", index=False)
    coef.to_csv(f"{OUT}_coef.csv", index=False)
    gtab.to_csv(f"{OUT}_g.csv", index=False)
    sim.to_csv(f"{OUT}_similarity.csv", index=False)
    table.round(3).to_csv(f"{OUT}_groups.csv")
    figure(dens, res, sim)
    rims = d["pg"][["id", "geometry"]].merge(cl[["id", "cls"]], on="id")
    atlas(pts, rims, hulls.sort_values("group"), table)


if __name__ == "__main__":
    main()
