"""Criteria-based shape classes of the final Aug 2025 dolines (results; no genesis).

Why criteria and not clustering: the Ward clustering of doline_groups.py found
only weak structure (silhouette 0.27, bootstrap ARI 0.44-0.50), so the classes
here are fixed, published thresholds that anyone can re-apply, and the
continua are reported alongside them. EPSG:32632. Input: the signature table
of doline_signatures.py (LiDAR Aug 2025, 20 cm grid).

Three independent axes, each from measured quantities:

1. Proportion, depth / diameter (d = maximum depth below the rim lid plane,
   D = equivalent diameter), after Cvijic (1893, Das Karstphaenomen, Geogr.
   Abh. 5(3), p. 227; checked in the original): bowl/dish ("schuesselfoermig")
   D ~ 10 h, funnel ("trichterfoermig") D = 2-3 h, well ("brunnenfoermig")
   D < h, "durch Uebergaenge verbunden". His wall slopes (10-12 deg, 30-45 deg)
   are the slopes of cones with those proportions (atan 2d/D: 11, 34-45 deg).
   Cvijic gives type centres, not boundaries: dish/funnel at the geometric mean
   of 0.1 and 1/3 (0.183, a cone slope of 20 deg); funnel/well at his D = h.
   Our own subdivision: d/D 0.5-1 ("steep funnel", beyond his D = 2 h).
2. Cross-section, form factor mean / maximum depth below the lid: cone 1/3,
   paraboloid 1/2, cylinder 1 (the k of Telbisz et al. 2024, V = A h / k, is
   its inverse). Boundaries at the midpoints 0.417 and 0.75; a central-pit flag
   below 0.25. Check: the radial profile exponent p (1 - q = s**p) implies a
   form factor p / (p + 2); agreement of the two as Cohen's kappa.
3. Planform: elongated L/W >= 1.5 (as doline_orientation.py); compound = multi
   rim (several pits under one outline), kept as its own class.

Checks: (a) is there a natural break? Gaussian mixtures with 1-4 components on
log10 d/D and on the form factor, BIC; share of dolines within 15 % of a
boundary. (b) Definition sensitivity: depth below the spill point instead of
the lid, long axis instead of the equivalent diameter. (c) Agreement with the
Ward groups (adjusted Rand index). (d) Setting per class, descriptive:
lithology (dGK25), DBSCAN group membership (doline_distribution.py), regional
slope, size. Depth of bridged shafts and cave entrances is a lower bound
(flagged, not reclassified).

Field check: depth and widths from the Aug 2026 field notes (pole, tape, rock
drop or by eye; fieldwork_annotations.gpkg), matched to the nearest rim within
FIELD_MAX_M, against the LiDAR depth, diameter and class.

Hand check: data/manual/doline_classes_check.gpkg lists the three most typical
rims per proportion x cross-section cell, the central-pit and the compound rims,
with an empty verdict field (QGIS). Written only if it does not exist yet, so
a rerun never overwrites verdicts.

Outputs: Master_Thesis/data/processed/classes/doline_classes_20250820.gpkg
(rims), outputs/figures/doline_classes_20250820{.csv,_summary.csv,_field.csv,.png}

    uv run python scripts/doline_classes.py
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score
from sklearn.mixture import GaussianMixture

from master_thesis.paths import FIELD_DATA, FIGURES, MANUAL, PROCESSED

sys.path.insert(0, str(Path(__file__).parent))
from detection_detectability import BRIDGED_M, RGB_EDGE  # noqa: E402
from doline_distribution import LITHO  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CRS = "EPSG:32632"
TAG = "20250820"
DISH_FUNNEL = float(np.sqrt(0.1 / 3))  # 0.183
STEEP = 0.5
WELL = 1.0
FF_CONE_BOWL = (1 / 3 + 1 / 2) / 2
FF_BOWL_CYL = (1 / 2 + 1) / 2
FF_PIT = 0.25
NOISE_M = 0.10  # shallower than this, d/D and the form factor are not interpretable
ELONG_MIN = 1.5
NEAR = 1.15  # within 15 % of a boundary
PROP = ("dish", "funnel", "steep funnel", "well")
PROF = ("cone-like", "bowl-like", "cylinder-like")
OUT = PROCESSED / "classes"
CHECK = MANUAL / "doline_classes_check.gpkg"
FIELD_MAX_M = 5.0  # field point to rim outline
BLUE, ORANGE, AQUA, GREY, TEXT, TEXT2 = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#9c9c9c",
    "#191919",
    "#666666",
)


def proportion(dD: pd.Series) -> pd.Series:
    return pd.cut(dD, [-np.inf, DISH_FUNNEL, STEEP, WELL, np.inf], right=False, labels=PROP)


def profile(ff: pd.Series) -> pd.Series:
    return pd.cut(ff, [-np.inf, FF_CONE_BOWL, FF_BOWL_CYL, np.inf], right=False, labels=PROF)


def load() -> gpd.GeoDataFrame:
    d = gpd.read_file(PROCESSED / f"doline_signatures_{TAG}.gpkg").to_crs(CRS)
    d["ff"] = d.mean_depth_m / d.max_depth_m
    d["ff_from_p"] = d.prof_exponent / (d.prof_exponent + 2)
    d["prop"] = proportion(d.d_over_D)
    d["prof"] = profile(d.ff)
    d["central_pit"] = d.ff < FF_PIT
    d["too_shallow"] = d.max_depth_m < NOISE_M
    d["elongated"] = d.elongation >= ELONG_MIN
    d["compound"] = d.multi == "yes"
    sfm_minus_lidar = d.rgbdsm_depth_below_ring - d.lidar_depth_below_ring
    d["depth_lower_bound"] = ((sfm_minus_lidar > BRIDGED_M) & ~d.id.isin(RGB_EDGE)) | (
        d["type"] == "cave"  # d.type would be the geometry type
    )
    d["cls"] = np.where(d.compound, "compound", d.prop.astype(str))
    d["label"] = [
        "compound" if c else f"{p}, {q}" + (", elongated" if e else "")
        for c, p, q, e in zip(d.compound, d.prop, d.prof, d.elongated, strict=True)
    ]

    units = gpd.read_file(PROCESSED / "geology" / "dgk25_vector.gpkg", layer="units").to_crs(CRS)
    units["litho"] = [next(v for k, v in LITHO.items() if u.startswith(k)) for u in units.unit]
    pts = gpd.GeoDataFrame(d[["id"]], geometry=d.geometry.centroid, crs=CRS)
    j = gpd.sjoin(pts, units[["litho", "geometry"]], how="left").drop_duplicates("id")
    d["litho"] = d.id.map(j.set_index("id").litho)

    db = gpd.read_file(
        PROCESSED / "distribution" / f"doline_groups_dbscan_{TAG}.gpkg", layer="dolines"
    )
    d["grouped"] = d.id.map(db.set_index("id").group) >= 0
    ward = gpd.read_file(PROCESSED / f"doline_groups_{TAG}.gpkg", layer="points")
    d["ward"] = d.id.map(ward.set_index("id").group)
    return d


def gmm_bic(x: np.ndarray) -> list[float]:
    x = x[np.isfinite(x)].reshape(-1, 1)
    fits = [GaussianMixture(k, n_init=10, random_state=0).fit(x) for k in range(1, 5)]
    g2 = fits[1]
    print(
        f"  2-component means {g2.means_.ravel().round(3)}, sd "
        f"{np.sqrt(g2.covariances_.ravel()).round(3)}, weights {g2.weights_.round(2)}"
    )
    return [f.bic(x) for f in fits]


def near_boundary(d: pd.DataFrame) -> pd.Series:
    lr = np.log(NEAR)
    dd = np.log(d.d_over_D.to_numpy())[:, None] - np.log([DISH_FUNNEL, STEEP, WELL])
    ff = np.log(d.ff.to_numpy())[:, None] - np.log([FF_CONE_BOWL, FF_BOWL_CYL])
    return pd.Series((np.abs(dd) < lr).any(1) | (np.abs(ff) < lr).any(1), index=d.index)


def sensitivity(s: pd.DataFrame) -> pd.DataFrame:
    spill = s.prof_closure_m.clip(lower=0.01)
    long_axis = s.diam_m * np.sqrt(s.elongation)  # same area, L/W kept
    alts = {
        "lid depth / equivalent D (main)": s.d_over_D,
        "spill depth / equivalent D": spill / s.diam_m,
        "lid depth / long axis": s.max_depth_m / long_axis,
    }
    rows = []
    for name, dD in alts.items():
        c = proportion(dD)
        rows.append(
            {
                "definition": name,
                **c.value_counts().reindex(PROP).to_dict(),
                "unchanged_share": float((c == s.prop).mean()),
            }
        )
    return pd.DataFrame(rows)


def setting(s: pd.DataFrame) -> pd.DataFrame:
    g = s.groupby("cls", observed=True)
    t = pd.DataFrame(
        {
            "n": g.size(),
            "D_med_m": g.diam_m.median(),
            "depth_med_m": g.max_depth_m.median(),
            "ff_med": g.ff.median(),
            "elongated_share": g.elongated.mean(),
            "bedrock_share": g.litho.apply(lambda x: (x == "bedrock").mean()),
            "grouped_share": g.grouped.mean(),
            "wall_slope_p90_med_deg": g.lidar_slope_p90_in.median(),
            "cone_slope_med_deg": g.d_over_D.median().pipe(lambda x: np.degrees(np.arctan(2 * x))),
            "reg_slope_med_deg": g.reg_slope_deg.median(),
            "depth_lower_bound_n": g.depth_lower_bound.sum(),
            "too_shallow_n": g.too_shallow.sum(),
        }
    )
    return t.reindex([c for c in (*PROP, "compound") if c in t.index])


def check_layer(d: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    s = d[~d.compound]
    z = np.column_stack([np.log(s.d_over_D), s.ff])
    z = (z - z.mean(0)) / z.std(0)
    rows = []
    for (p, q), grp in s.groupby(["prop", "prof"], observed=True):
        m = s.index.isin(grp.index)
        dist = np.linalg.norm(z[m] - np.median(z[m], 0), axis=1)
        rows += [(i, f"typical {p}, {q}") for i in s.index[m][np.argsort(dist)[:3]]]
    seen = {r[0] for r in rows}
    for flag, reason in (("central_pit", "central pit"), ("compound", "compound")):
        rows += [(i, reason) for i in d.index[d[flag]] if i not in seen]
    ck = d.loc[[r[0] for r in rows], ["id", "label", "d_over_D", "ff", "elongation", "geometry"]]
    ck.insert(1, "check_reason", [r[1] for r in rows])
    ck["verdict"] = ""
    return ck


def field_check(d: gpd.GeoDataFrame) -> pd.DataFrame:
    """Tape / pole / rock-drop dimensions from the Aug 2026 field notes vs the LiDAR."""
    a = gpd.read_file(FIELD_DATA / "fieldwork_annotations.gpkg").to_crs(CRS)
    a = a[a.depth_m.notna() & a.geometry.is_valid & ~a.geometry.is_empty]
    j = gpd.sjoin_nearest(a, d[["id", "geometry"]], max_distance=FIELD_MAX_M, distance_col="dist")
    j["D_field"] = np.sqrt(j.width_m * j.length_m.fillna(j.width_m))
    f = j.groupby("id").agg(depth_field=("depth_m", "median"), D_field=("D_field", "median"))
    f = f.join(d.set_index("id")[["max_depth_m", "prof_closure_m", "diam_m", "prop", "type"]])
    f["dD_field"] = f.depth_field / f.D_field
    f["prop_field"] = proportion(f.dD_field)
    return f


def figure(d: gpd.GeoDataFrame) -> None:
    s = d[~d.compound]
    col = dict(zip(PROF, (BLUE, ORANGE, AQUA), strict=True))
    fig, ax = plt.subplots(2, 2, figsize=(11, 9))
    a, b, c, e = ax.ravel()

    for p in PROF:
        for el, mk in ((False, "o"), (True, "^")):
            m = (s.prof == p) & (s.elongated == el)
            if m.any():
                a.scatter(
                    s.diam_m[m],
                    s.max_depth_m[m],
                    s=22,
                    marker=mk,
                    color=col[p],
                    edgecolor="white",
                    lw=0.5,
                    zorder=3,
                    label=f"{p}{', elongated' if el else ''} ({m.sum()})",
                )
    lb = s[s.depth_lower_bound]
    a.scatter(
        lb.diam_m,
        lb.max_depth_m,
        s=70,
        facecolor="none",
        edgecolor=TEXT,
        lw=0.8,
        label=f"depth is a lower bound ({len(lb)})",
    )
    xs = np.array([0.5, 30])
    for k, txt in ((10, "D = 10h"), (3, "D = 3h"), (2, "D = 2h"), (1, "D = h")):
        a.plot(xs, xs / k, color=GREY, lw=0.8, ls="--", zorder=1)
        a.text(0.63, 0.63 / k * 1.08, txt, color=TEXT2, fontsize=8, ha="left", va="bottom")
    a.set(
        xscale="log",
        yscale="log",
        xlim=(0.6, 25),
        ylim=(0.01, 20),
        xlabel="equivalent diameter D (m)",
        ylabel="maximum depth h (m)",
        title="a  Proportion (lines: Cvijic 1893 types)",
    )
    a.legend(fontsize=7, frameon=False, loc="upper left")

    sc = [c for c in d.columns if c.startswith("prof_s") and c[6:7].isdigit()]
    sv = np.array([float(x[6:]) for x in sc])
    keep = sv <= 1.0
    for p in PROF:
        q = s.loc[s.prof == p, sc].to_numpy()[:, keep]
        if len(q) < 3:
            continue
        lo, md, hi = np.nanpercentile(q, [25, 50, 75], axis=0)
        b.fill_between(sv[keep], lo, hi, color=col[p], alpha=0.2, lw=0)
        b.plot(sv[keep], md, color=col[p], lw=2, label=f"{p} (n {len(q)}), median and IQR")
    b.plot(sv[keep], 1 - sv[keep], color=TEXT, ls="--", lw=1, label="ideal cone")
    b.plot(sv[keep], 1 - sv[keep] ** 2, color=TEXT, ls=":", lw=1.2, label="ideal paraboloid")
    b.set(
        xlabel="radius / rim distance", ylabel="depth / maximum depth", title="b  Radial profiles"
    )
    b.legend(fontsize=7, frameon=False)

    bins = np.linspace(np.log10(0.01), np.log10(1.2), 30)
    c.hist(np.log10(s.d_over_D), bins=bins, color=BLUE, edgecolor="white")
    c.set_ylim(top=c.get_ylim()[1] * 1.25)
    for v in (DISH_FUNNEL, STEEP, WELL):
        c.axvline(np.log10(v), color=TEXT, lw=1)
    for v, t in ((0.1, "dish\nD = 10h"), (0.3, "funnel\nD = 2-3h"), (0.71, "steep\nfunnel")):
        c.text(
            np.log10(v), c.get_ylim()[1] * 0.97, t, ha="center", va="top", fontsize=8, color=TEXT2
        )
    c.set_xticks(
        np.log10([0.02, 0.05, 0.1, 0.2, 0.5, 1]), ["0.02", "0.05", "0.1", "0.2", "0.5", "1"]
    )
    c.set(
        xlabel="d/D (log scale; lines: class boundaries)",
        ylabel="dolines",
        title="c  Depth / diameter",
    )

    c2 = np.linspace(0, 0.8, 33)
    e.hist(s.ff, bins=c2, color=ORANGE, edgecolor="white")
    e.set_ylim(top=e.get_ylim()[1] * 1.25)
    for v, t in ((1 / 3, "cone"), (0.5, "paraboloid")):
        e.axvline(v, color=TEXT, lw=1, ls="--")
        e.text(
            v,
            e.get_ylim()[1] * 0.97,
            t,
            ha="center",
            va="top",
            fontsize=8,
            color=TEXT2,
            backgroundcolor="white",
        )
    e.axvline(FF_CONE_BOWL, color=TEXT, lw=1)
    e.set(
        xlabel="form factor mean / maximum depth (solid line: class boundary)",
        ylabel="dolines",
        title="d  Cross-section",
    )
    for x in ax.ravel():
        x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / f"doline_classes_{TAG}.png", dpi=200)


def main() -> None:
    d = load()
    d["near"] = near_boundary(d)
    s = d[~d.compound]
    print(f"{len(d)} rims, {int(d.compound.sum())} compound, {len(s)} single")

    print("\nproportion x cross-section (single rims):")
    print(pd.crosstab(s.prop, s.prof, margins=True).to_string())
    print(
        f"elongated: {int(s.elongated.sum())}; central pit (ff < {FF_PIT}): "
        f"{int(s.central_pit.sum())}; depth lower bound: {int(d.depth_lower_bound.sum())}"
    )

    kappa = cohen_kappa_score(s.prof.astype(str), profile(s.ff_from_p).astype(str))
    agree = float((s.prof == profile(s.ff_from_p)).mean())
    print(
        f"cross-section from form factor vs profile exponent: agreement {agree:.2f}, "
        f"kappa {kappa:.2f}"
    )

    bic = {}
    for k, x in (("d_over_D", s.d_over_D), ("log10 d_over_D", np.log10(s.d_over_D)), ("ff", s.ff)):
        print(f"GMM {k}:")
        bic[k] = gmm_bic(x.to_numpy())
        print("  BIC " + ", ".join(f"{i + 1}: {b:.1f}" for i, b in enumerate(bic[k])))
    print(f"d/D histogram (0.05 bins): {np.histogram(s.d_over_D, np.arange(0, 0.75, 0.05))[0]}")
    print(f"too shallow (< {NOISE_M} m): {int(s.too_shallow.sum())}")
    print(f"within 15 % of a boundary: {int(s.near.sum())} of {len(s)} ({s.near.mean():.0%})")

    sens = sensitivity(s)
    print("\ndefinition sensitivity:\n" + sens.round(2).to_string(index=False))

    w = s.dropna(subset=["ward"])
    ari_p = adjusted_rand_score(w.ward, w.prop.astype(str))
    ari_l = adjusted_rand_score(w.ward, w.label)
    print(f"\nWard groups (n {len(w)}): ARI vs proportion {ari_p:.2f}, vs full label {ari_l:.2f}")
    print(pd.crosstab(w.ward, w.prop).to_string())

    st = setting(d)
    print("\nsetting per class:\n" + st.round(2).to_string())
    two = s[s.prop.isin(["dish", "funnel"])]
    tab = pd.crosstab(two.prop.astype(str), two.grouped)
    print(f"dish vs funnel, grouped share: Fisher p {stats.fisher_exact(tab)[1]:.3f}")
    tab = pd.crosstab(two.prop.astype(str), two.litho == "bedrock")
    print(f"dish vs funnel, bedrock share: Fisher p {stats.fisher_exact(tab)[1]:.3f}")
    kw = stats.kruskal(*[g.reg_slope_deg for _, g in s.groupby("prop", observed=True)])
    print(f"regional slope across proportion classes: Kruskal-Wallis p {kw.pvalue:.3f}")
    kw = stats.kruskal(*[g.diam_m for _, g in s.groupby("prop", observed=True)])
    print(f"diameter across proportion classes: Kruskal-Wallis p {kw.pvalue:.3f}")

    f = field_check(d)
    nc = f[f.type != "cave"]
    print(f"\nfield check: {len(f)} dolines with a field depth ({(f.type == 'cave').sum()} caves)")
    for col, ref in (("depth_field", "max_depth_m"), ("depth_field", "prof_closure_m")):
        r = stats.spearmanr(nc[col], nc[ref])
        print(
            f"  {col} vs {ref} (no caves, n {len(nc)}): rho {r.statistic:.2f}, "
            f"median ratio {np.nanmedian(nc[col] / nc[ref]):.2f}"
        )
    m = nc.dropna(subset=["D_field"])
    r = stats.spearmanr(m.D_field, m.diam_m)
    print(
        f"  D_field vs diam_m (n {len(m)}): rho {r.statistic:.2f}, "
        f"median ratio {np.nanmedian(m.D_field / m.diam_m):.2f}"
    )
    print("  class LiDAR (rows) vs field (columns), no caves:")
    print(pd.crosstab(m.prop, m.prop_field).to_string())
    print(
        "  caves:\n"
        + f.loc[
            f.type == "cave",
            ["depth_field", "D_field", "dD_field", "max_depth_m", "prop", "prop_field"],
        ]
        .round(2)
        .to_string()
    )
    f.round(3).to_csv(FIGURES / f"doline_classes_{TAG}_field.csv")

    OUT.mkdir(parents=True, exist_ok=True)
    cols = [
        "id",
        "label",
        "cls",
        "prop",
        "prof",
        "elongated",
        "compound",
        "central_pit",
        "too_shallow",
        "depth_lower_bound",
        "near",
        "d_over_D",
        "ff",
        "ff_from_p",
        "elongation",
        "diam_m",
        "max_depth_m",
        "litho",
        "grouped",
        "ward",
        "reg_slope_deg",
    ]
    g = d[[*cols, "geometry"]].copy()
    for c in ("prop", "prof"):
        g[c] = g[c].astype(str)
    g.to_file(OUT / f"doline_classes_{TAG}.gpkg", layer="rims", driver="GPKG")
    if CHECK.exists():
        print(f"\n{CHECK.name} exists, left untouched (verdicts)")
    else:
        ck = check_layer(d)
        ck.to_file(CHECK, layer="check", driver="GPKG")
        print(f"\nhand-check layer: {len(ck)} rims -> {CHECK.name}")
    g.drop(columns="geometry").to_csv(FIGURES / f"doline_classes_{TAG}.csv", index=False)
    summ = st.reset_index().assign(section="setting")
    sens_out = sens.assign(section="sensitivity")
    pd.concat([summ, sens_out]).to_csv(FIGURES / f"doline_classes_{TAG}_summary.csv", index=False)
    figure(d)


if __name__ == "__main__":
    main()
