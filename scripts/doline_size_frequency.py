"""Size-frequency distribution of the Aug 2025 dolines and its small-size rollover (results).

Same method as Schulten et al. (2026, NHESS 26, 5791) for the Dead Sea, so the
two are comparable: the `powerlaw` package (Alstott et al. 2014), power-law
x_min by minimising the KS distance (Clauset et al. 2009), log-likelihood
ratio R (with the Vuong p) of power law vs lognormal for the whole data set
(x_min = smallest value) and for the tail above x_min. Plus a semi-parametric
bootstrap goodness-of-fit p for the tail power law (Clauset et al. 2009,
Sect. 4.1) and the tail vs exponential. EPSG:32632. Input: the signature
table of doline_signatures.py (LiDAR Aug 2025, 20 cm grid; 195 rims).

Sizes: equivalent diameter (main, as in the rest of the thesis), mean side of
the minimum rotated rectangle (the Dead Sea "average length"), area, maximum
depth below the lid, volume. Depth and volume of bridged shafts and cave
entrances are lower bounds (flagged; the depth fit is repeated without them).

Rollover: mode of the kernel density of log10 size (bootstrap 95 % interval)
and the lognormal mode exp(mu - sigma**2).

Completeness, i.e. is the rollover real or missed small dolines?
- Mapper detectability: was a doline of the final inventory already drawn in
  the first mapping round (compare_mapping_rounds.py)? Logistic regression on
  log10 size gives D50 / D90 (bootstrap intervals). Rims added after
  2026-12-09 (blind check) were missed in both rounds; their sizes are listed.
- Model detectability (found within 2x, detection_detectability.py), binned.
- Horvitz-Thompson correction: each doline weighted by 1 / p_first(D). This
  assumes the final inventory is no more complete than one first pass (worst
  case for the small end) and still cannot add dolines nobody found, so the
  corrected count is a lower bound of the true one.

Groups (descriptive): dish vs funnel, bedrock vs moraine / debris, grouped vs
isolated (two-sample KS on log10 diameter, lognormal parameters per group).

Outputs (Master_Thesis/outputs/figures):
doline_size_frequency_20250820{_fits,_rollover,_completeness,_groups}.csv, .png

    uv run python scripts/doline_size_frequency.py
"""

import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import powerlaw
import shapely
from scipy import optimize, stats

from master_thesis.paths import FIGURES, PROCESSED

sys.path.insert(0, str(Path(__file__).parent))
from detection_detectability import BRIDGED_M, RGB_EDGE, wilson  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CRS = "EPSG:32632"
TAG = "20250820"
N_BOOT = 1000
SEED = 0
SIZES = {
    "D_eq_m": "equivalent diameter (m)",
    "L_mbr_m": "mean rectangle side (m)",
    "area_m2": "area (m²)",
    "depth_m": "maximum depth (m)",
    "volume_m3": "volume (m³)",
}
AT = {"D_eq_m": (1.0, 2.5, 10.0), "depth_m": (0.2, 0.6, 2.0)}  # report p_first here
D_BINS = (0.75, 1.5, 2, 3, 4, 6, 20)
FIRST = ("same", "merged", "split")  # drawn in the first round in some form
DEAD_SEA_MU = 1.97  # ln of the average length in m, 2004-2024 (Schulten et al. 2026, Fig. 9a)
BLUE, ORANGE, AQUA, GREY, TEXT, TEXT2 = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#9c9c9c",
    "#191919",
    "#666666",
)

warnings.filterwarnings("ignore", category=RuntimeWarning)  # powerlaw's x_min search


def mbr_side(g: gpd.GeoSeries) -> np.ndarray:
    r = shapely.oriented_envelope(g.values)
    xy = shapely.get_coordinates(shapely.get_exterior_ring(r)).reshape(len(g), 5, 2)
    return np.linalg.norm(np.diff(xy, axis=1), axis=2)[:, :2].mean(1)


def load() -> gpd.GeoDataFrame:
    s = gpd.read_file(PROCESSED / f"doline_signatures_{TAG}.gpkg").to_crs(CRS)
    s["D_eq_m"] = s.diam_m
    s["L_mbr_m"] = mbr_side(s.geometry)
    s["area_m2"] = s.area
    s["depth_m"] = s.max_depth_m
    sfm = s.rgbdsm_depth_below_ring - s.lidar_depth_below_ring
    # s["type"], not s.type: on a GeoDataFrame the latter is the geometry type
    s["lower_bound"] = ((sfm > BRIDGED_M) & ~s.id.isin(RGB_EDGE)) | (s["type"] == "cave")

    c = gpd.read_file(PROCESSED / "classes" / f"doline_classes_{TAG}.gpkg", layer="rims")
    s = s.merge(c[["id", "cls", "litho", "grouped"]], on="id", how="left")
    r = pd.read_csv(FIGURES / f"mapping_rounds_{TAG}.csv").set_index("id").status
    s["round"] = s.id.map(r).fillna("added later")
    s["first"] = s["round"].isin(FIRST)
    det = pd.read_csv(FIGURES / f"detection_detectability_{TAG}.csv").set_index("id")
    s["found_2x"] = s.id.map(det.found_2x).astype(bool)
    return s


def gof_p(x: np.ndarray, f: powerlaw.Fit, rng: np.random.Generator) -> float:
    """Clauset et al. 2009: share of synthetic sets fitting worse than the data."""
    below = x[x < f.xmin]
    p_tail = (x >= f.xmin).mean()
    worse = 0
    for _ in range(N_BOOT):
        k = rng.binomial(len(x), p_tail) if len(below) else len(x)
        tail = f.xmin * (1 - rng.random(k)) ** (-1 / (f.alpha - 1))
        syn = np.concatenate([tail, rng.choice(below, len(x) - k)]) if len(below) else tail
        worse += powerlaw.Fit(syn, verbose=False).power_law.D >= f.power_law.D
    return worse / N_BOOT


def fit(x: np.ndarray, rng: np.random.Generator, boot: bool = True) -> dict:
    x = np.sort(x[x > 0])
    whole = powerlaw.Fit(x, xmin=x[0], verbose=False)
    tail = powerlaw.Fit(x, verbose=False)
    lx = np.log(x)
    out = {
        "n": len(x),
        "median": np.median(x),
        "ln_mu": lx.mean(),
        "ln_sigma": lx.std(ddof=1),
        "shapiro_p_log": stats.shapiro(lx).pvalue,
    }
    out["R_pl_ln_whole"], out["p_pl_ln_whole"] = whole.distribution_compare(
        "power_law", "lognormal"
    )
    out |= {
        "xmin": tail.xmin,
        "alpha": tail.alpha,
        "alpha_se": tail.sigma,
        "n_tail": int((x >= tail.xmin).sum()),
        "tail_share": (x >= tail.xmin).mean(),
        "ks_D_tail": tail.power_law.D,
    }
    out["R_pl_ln_tail"], out["p_pl_ln_tail"] = tail.distribution_compare("power_law", "lognormal")
    out["R_pl_exp_tail"], out["p_pl_exp_tail"] = tail.distribution_compare(
        "power_law", "exponential"
    )
    out["gof_p_pl_tail"] = gof_p(x, tail, rng) if boot else np.nan
    return out


def kde_mode(lx: np.ndarray, grid: np.ndarray, w: np.ndarray | None = None) -> float:
    return float(grid[np.argmax(stats.gaussian_kde(lx, weights=w)(grid))])


def rollover(s: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for col in SIZES:
        x = s[col].to_numpy()
        x = x[x > 0]
        lx = np.log10(x)
        grid = np.linspace(lx.min() - 0.3, lx.max() + 0.3, 600)
        b = [kde_mode(rng.choice(lx, len(lx)), grid) for _ in range(N_BOOT)]
        mu, sg = np.log(x).mean(), np.log(x).std(ddof=1)
        rows.append(
            {
                "size": col,
                "kde_mode": 10 ** kde_mode(lx, grid),
                "kde_mode_lo": 10 ** np.percentile(b, 2.5),
                "kde_mode_hi": 10 ** np.percentile(b, 97.5),
                "lognormal_mode": np.exp(mu - sg**2),
                "min": x.min(),
                "share_below_kde_mode": (lx < kde_mode(lx, grid)).mean(),
            }
        )
    return pd.DataFrame(rows)


def logistic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones_like(x), x])

    def nll(b):
        z = X @ b
        return np.sum(np.logaddexp(0, z) - y * z)

    return optimize.minimize(nll, np.zeros(2), method="BFGS").x


def p_at(b: np.ndarray, x: float) -> float:
    return float(1 / (1 + np.exp(-(b[0] + b[1] * np.log10(x)))))


def completeness(s: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    rows, curves = [], {}
    for col in ("D_eq_m", "depth_m"):
        lx, y = np.log10(s[col].to_numpy()), s["first"].to_numpy(float)
        b = logistic(lx, y)
        bb = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(lx), len(lx))
            bb.append(logistic(lx[i], y[i]))
        bb = np.array(bb)
        for x in AT[col]:
            q = [p_at(v, x) for v in bb]
            rows.append(
                {
                    "size": col,
                    "detectability": "mapper, first round",
                    "at": x,
                    "p_found": p_at(b, x),
                    "lo": np.percentile(q, 2.5),
                    "hi": np.percentile(q, 97.5),
                    "odds_ratio_per_log10": np.exp(b[1]),
                    "or_lo": np.exp(np.percentile(bb[:, 1], 2.5)),
                    "or_hi": np.exp(np.percentile(bb[:, 1], 97.5)),
                }
            )
        curves[col] = (b, bb)
    return pd.DataFrame(rows), curves


def binned(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cut = pd.cut(s.D_eq_m, D_BINS)
    for iv, g in s.groupby(cut, observed=True):
        for who, col in (("mapper, first round", "first"), ("model, top 2x", "found_2x")):
            k, n = int(g[col].sum()), len(g)
            lo, hi = wilson(k, n)
            rows.append(
                {
                    "D_bin_m": str(iv),
                    "who": who,
                    "n": n,
                    "found": k,
                    "share": k / n,
                    "ci_lo": lo,
                    "ci_hi": hi,
                }
            )
    return pd.DataFrame(rows)


def groups(s: pd.DataFrame) -> pd.DataFrame:
    splits = {
        "class": (s.cls == "dish", s.cls == "funnel", "dish", "funnel"),
        "lithology": (s.litho == "bedrock", s.litho != "bedrock", "bedrock", "moraine/debris"),
        "grouping": (s.grouped == True, s.grouped == False, "grouped", "isolated"),  # noqa: E712
    }
    rows = []
    for name, (ma, mb, la, lb) in splits.items():
        a, b = np.log10(s.D_eq_m[ma]), np.log10(s.D_eq_m[mb])
        ks = stats.ks_2samp(a, b)
        for lab, v in ((la, a), (lb, b)):
            rows.append(
                {
                    "split": name,
                    "group": lab,
                    "n": len(v),
                    "D_median_m": 10 ** np.median(v),
                    "ln_mu": np.log(10) * v.mean(),
                    "ln_sigma": np.log(10) * v.std(ddof=1),
                    "ks_D": ks.statistic,
                    "ks_p": ks.pvalue,
                }
            )
    return pd.DataFrame(rows)


def ccdf(ax, x, f_tail, label, unit):
    x = np.sort(x[x > 0])
    p = 1 - np.arange(len(x)) / len(x)
    ax.loglog(x, p, "o", ms=3.5, color=BLUE, mec="white", mew=0.4, label="dolines")
    mu, sg = np.log(x).mean(), np.log(x).std(ddof=1)
    g = np.geomspace(x[0], x[-1], 200)
    ax.loglog(
        g,
        stats.lognorm.sf(g, sg, scale=np.exp(mu)) / stats.lognorm.sf(x[0], sg, scale=np.exp(mu)),
        color=ORANGE,
        lw=2,
        label="lognormal (all)",
    )
    t = g[g >= f_tail.xmin]
    share = (x >= f_tail.xmin).mean()
    ax.loglog(
        t,
        share * (t / f_tail.xmin) ** (1 - f_tail.alpha),
        color=TEXT,
        lw=1.5,
        ls="--",
        label=f"power law above x_min ({share:.0%})",
    )
    ax.set(xlabel=unit, ylabel="P(X ≥ x)", title=label)
    ax.legend(frameon=False, fontsize=8, loc="lower left")


def figure(s, fits_tail, roll, curves, bins, hist_w):
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    for a, col in zip(ax.ravel()[:4], ("D_eq_m", "area_m2", "depth_m", "volume_m3"), strict=True):
        letter = "abcd"[list(ax.ravel()).index(a)]
        ccdf(
            a,
            s[col].to_numpy(),
            fits_tail[col],
            f"({letter}) {SIZES[col].split(' (')[0]}",
            SIZES[col],
        )

    e = ax[1, 1]
    lx = np.log10(s.D_eq_m)
    edges = np.linspace(lx.min() - 0.05, lx.max() + 0.05, 22)
    e.hist(lx, edges, color=BLUE, alpha=0.8, edgecolor="white", label="mapped")
    e.hist(
        lx,
        edges,
        weights=hist_w,
        histtype="step",
        color=ORANGE,
        lw=2,
        label="weighted by 1 / p(first round)",
    )
    r = roll.set_index("size").loc["D_eq_m"]
    e.axvspan(np.log10(r.kde_mode_lo), np.log10(r.kde_mode_hi), color=GREY, alpha=0.25, lw=0)
    e.axvline(np.log10(r.kde_mode), color=TEXT, lw=1.2)
    e.text(
        np.log10(r.kde_mode_lo),
        e.get_ylim()[1] * 0.97,
        f"mode {r.kde_mode:.1f} m ",
        va="top",
        ha="right",
        fontsize=8,
        color=TEXT,
    )
    ticks = [1, 2, 3, 5, 10, 20]
    e.set_xticks(np.log10(ticks), [str(t) for t in ticks])
    e.set(xlabel="equivalent diameter (m), log scale", ylabel="dolines", title="(e) rollover")
    e.legend(frameon=False, fontsize=8, loc="upper right")

    f = ax[1, 2]
    b, bb = curves["D_eq_m"]
    g = np.linspace(np.log10(0.7), np.log10(20), 200)
    X = np.column_stack([np.ones_like(g), g])
    band = 1 / (1 + np.exp(-(bb @ X.T)))
    f.fill_between(10**g, *np.percentile(band, [2.5, 97.5], axis=0), color=BLUE, alpha=0.2, lw=0)
    f.plot(10**g, 1 / (1 + np.exp(-(X @ b))), color=BLUE, lw=2, label="mapper, first round")
    for who, colr, dx in (("mapper, first round", BLUE, 0.97), ("model, top 2x", ORANGE, 1.03)):
        m = bins[bins.who == who]
        mid = [np.sqrt(D_BINS[i] * D_BINS[i + 1]) * dx for i in range(len(m))]
        f.errorbar(
            mid,
            m.share,
            [m.share - m.ci_lo, m.ci_hi - m.share],
            fmt="o",
            ms=5,
            color=colr,
            capsize=2,
            lw=1,
            label=f"{who}, binned",
        )
    f.axvline(r.kde_mode, color=TEXT, lw=1.2)
    f.set_xscale("log")
    f.set_xticks(ticks, [str(t) for t in ticks])
    f.set(
        xlabel="equivalent diameter (m)",
        ylabel="share of final inventory found",
        ylim=(0, 1.05),
        title="(f) detectability vs size",
    )
    f.legend(frameon=False, fontsize=8, loc="lower right")

    for a in ax.ravel():
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(FIGURES / f"doline_size_frequency_{TAG}.png", dpi=200)


def main() -> None:
    rng = np.random.default_rng(SEED)
    s = load()
    print(f"{len(s)} rims; first round {int(s['first'].sum())}, round status:")
    print(s["round"].value_counts().to_string())

    fits, fits_tail = [], {}
    for col in SIZES:
        x = s[col].to_numpy()
        fits.append({"size": col, "subset": "all"} | fit(x, rng))
        fits_tail[col] = powerlaw.Fit(np.sort(x[x > 0]), verbose=False)
    sens = {
        "without compound": s.multi != "yes",
        "depth not a lower bound": ~s.lower_bound,
    }
    for name, m in sens.items():
        for col in ("D_eq_m", "depth_m") if name == "without compound" else ("depth_m",):
            fits.append({"size": col, "subset": name} | fit(s.loc[m, col].to_numpy(), rng, False))
    fits = pd.DataFrame(fits)
    print("\nfits:\n" + fits.round(3).to_string(index=False))

    roll = rollover(s, rng)
    print("\nrollover:\n" + roll.round(3).to_string(index=False))

    comp, curves = completeness(s, rng)
    bins = binned(s)
    print("\ncompleteness:\n" + comp.round(3).to_string(index=False))
    print("\nbinned:\n" + bins.round(3).to_string(index=False))
    late = s[s["round"] == "added later"]
    print(
        f"\nadded after 2026-12-09 (missed in both rounds): n {len(late)}, D "
        f"{late.D_eq_m.round(2).tolist()}, depth {late.depth_m.round(2).tolist()}"
    )
    new = s[s["round"] == "new"]
    print(
        f"new in round 2: n {len(new)}, median D {new.D_eq_m.median():.2f} m vs first-round "
        f"{s.D_eq_m[s['first']].median():.2f} m"
    )

    b, _ = curves["D_eq_m"]
    p1 = 1 / (1 + np.exp(-(b[0] + b[1] * np.log10(s.D_eq_m))))
    w = 1 / p1
    lx = np.log10(s.D_eq_m.to_numpy())
    grid = np.linspace(lx.min() - 0.3, lx.max() + 0.3, 600)
    ln = np.log(s.D_eq_m)
    mu_w = np.average(ln, weights=w)
    mode_w = np.exp(mu_w - np.average((ln - mu_w) ** 2, weights=w))
    print(
        f"Horvitz-Thompson: {w.sum():.0f} dolines (+{w.sum() - len(s):.0f}), weighted KDE mode "
        f"{10 ** kde_mode(lx, grid, w.to_numpy()):.2f} m, weighted lognormal mode {mode_w:.2f} m"
    )

    grp = groups(s)
    print("\ngroups:\n" + grp.round(3).to_string(index=False))
    mu_here = fits.query("size == 'L_mbr_m' and subset == 'all'").ln_mu.item()
    print(
        f"\nDead Sea (Schulten et al. 2026): exp(mu) of the average length "
        f"{np.exp(DEAD_SEA_MU):.1f} m; here {np.exp(mu_here):.2f} m"
    )

    for name, t in (
        ("fits", fits),
        ("rollover", roll),
        ("completeness", pd.concat([comp, bins])),
        ("groups", grp),
    ):
        t.round(4).to_csv(FIGURES / f"doline_size_frequency_{TAG}_{name}.csv", index=False)
    figure(s, fits_tail, roll, curves, bins, w.to_numpy())
    print("figures written")


if __name__ == "__main__":
    main()
