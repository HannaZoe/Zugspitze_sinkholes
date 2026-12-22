"""Why did the model rank "no hollow" candidates high? Analysis of the blind check.

The blind check (detection_blind_sample.py) judged 47 unmapped top-2x
candidates of the best v1 UAV model: 9 doline, 9 other hollow, 7 unsure,
22 no hollow. Here the verdict groups are compared with the found dolines:

1. feature medians per group (model features and the v2 cue features)
2. SHAP contributions (TreeExplainer on the forest fitted to all candidates,
   same features as the model that drew the sample): which features pushed the
   score of each checked candidate up
3. image chips (LiDAR hillshade and Aug 2025 RGB, 24 m, outline) of the checked
   candidates, by verdict

Input: scored_uav.gpkg, features cache (features_v2_uav.pkl), blind_key.csv,
detection_blind_check.gpkg. Output (Master_Thesis/data/processed/detection/):
blind_groups.csv, blind_shap.csv, blind_chips_<verdict>.png
"""

import sys

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds

from master_thesis.paths import INTERIM, MANUAL, PROCESSED

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import detection_model as dm  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DET = PROCESSED / "detection"
GRID = INTERIM / "coregistered_20cm"
HILLSHADE = GRID / "hillshade" / "20250820_terra_ppk_lidar_dsm_hillshade_multi.tif"
MODEL_GROUPS = ["shape", "lidar", "rgbdsm", "ortho"]  # best v1 UAV model (drew the sample)
CHIP_M = 12.0  # half width
SHOW = ["depth_m", "closed_m", "walls", "roundness", "area_m2", "elongation",
        "lidar_depth_below_ring", "lidar_rel_contrast", "lidar_slope_p90_in",
        "rgbdsm_depth_below_ring", "ortho_gray_contrast", "ortho_dark_share",
        "ortho_darkest_rel", "form_slope_jump", "form_edge_convexity", "form_cone_r2",
        "form_openness", "form_ring_rough", "centre_core_dark", "centre_texture_ratio",
        "ctx_reg_slope", "ortho_missing"]  # fmt: skip


def chips(d: gpd.GeoDataFrame, title: str, path) -> None:
    n = len(d)
    if n == 0:
        return
    cols = 4
    rows = int(np.ceil(n / cols * 2 / 2))
    fig, ax = plt.subplots(rows, cols * 2, figsize=(cols * 2 * 2.2, rows * 2.3), squeeze=False)
    for a in ax.flat:
        a.set_axis_off()
    with (
        rasterio.open(GRID / "20250820_terra_ppk_rgb_om.tif") as rgb,
        rasterio.open(HILLSHADE) as hs,
    ):
        for k, (_, r) in enumerate(d.iterrows()):
            cx, cy = r.geometry.centroid.x, r.geometry.centroid.y
            b = (cx - CHIP_M, cy - CHIP_M, cx + CHIP_M, cy + CHIP_M)
            for j, src in enumerate((hs, rgb)):
                a = src.read(window=from_bounds(*b, src.transform), boundless=True, fill_value=0)
                img = (np.moveaxis(a[:3], 0, -1).clip(0, 255).astype(np.uint8)
                       if a.shape[0] >= 3 else a[0])  # fmt: skip
                A = ax[k // cols, (k % cols) * 2 + j]
                A.imshow(img, extent=(b[0], b[2], b[1], b[3]), cmap="gray" if j == 0 else None)
                gpd.GeoSeries([r.geometry]).boundary.plot(ax=A, color="#00e5ff", lw=0.8)
                A.set_xlim(b[0], b[2])
                A.set_ylim(b[1], b[3])
                A.set_title(f"#{r.check_no} rank {r['rank']}" if j == 0 else "RGB", fontsize=7)
    fig.suptitle(f"{title} (24 m, cyan = candidate outline; left LiDAR hillshade, right RGB)",
                 fontsize=9)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    c, groups = pd.read_pickle(INTERIM / "detection_features" / "features_v2_uav.pkl")
    c = c.reset_index(drop=True)
    sc = gpd.read_file(DET / "scored_uav.gpkg", layer="scored")
    assert len(sc) == len(c) and np.allclose(sc.area, c.area, rtol=1e-3)
    c["rank"], c["score"] = sc["rank"].to_numpy(), sc["score"].to_numpy()
    c["ortho_missing"] = c.ortho_gray_contrast.isna().astype(float)
    chk = gpd.read_file(MANUAL / "detection_blind_check.gpkg", layer="check")
    key = pd.read_csv(DET / "blind_key.csv")
    chk = chk.merge(key[["check_no", "stratum", "rank"]], on="check_no")
    c = c.merge(chk[["check_no", "stratum", "rank", "verdict", "comment"]], on="rank", how="left")
    c["group"] = np.where(c.verdict.notna(), c.verdict, None)
    c.loc[(c.label == 1) & (c["rank"] <= 378), "group"] = "mapped, found (top 2x)"
    order = ["mapped, found (top 2x)", "doline", "other_hollow", "unsure", "no_hollow"]
    sub = c[c.stratum.eq("top2x") | c.group.eq(order[0])]
    tab = sub.groupby("group")[SHOW].median().T
    tab = tab[[g for g in order if g in tab.columns]].round(3)
    tab.loc["n"] = sub.groupby("group").size().reindex(tab.columns).to_numpy()
    tab.to_csv(DET / "blind_groups.csv")
    print(tab.to_string())

    # SHAP: forest on all candidates with the model's features
    import shap

    cols = [f for g in MODEL_GROUPS for f in groups[g]]
    X = dm.matrix(c, cols)
    rf = dm.forest(0).fit(X, c.label.to_numpy())
    sel = c.index[c.stratum.eq("top2x") & c.verdict.notna()]
    sv = shap.TreeExplainer(rf).shap_values(X[sel])
    sv = sv[..., 1] if sv.ndim == 3 else sv[1]
    S = pd.DataFrame(sv, columns=cols, index=sel)
    S["verdict"] = c.loc[sel, "verdict"]
    mean = S.groupby("verdict")[cols].mean().T
    mean["no_hollow - doline"] = mean.get("no_hollow", 0) - mean.get("doline", 0)
    mean = mean.sort_values("no_hollow", ascending=False).round(4)
    mean.to_csv(DET / "blind_shap.csv")
    print("\nmean SHAP (push towards 'mapped doline'), by verdict:\n", mean.head(15).to_string())
    top = S[S.verdict == "no_hollow"][cols].apply(lambda r: r.nlargest(3).index.tolist(), axis=1)
    cnt = pd.Series([f for t in top for f in t]).value_counts()
    print(
        "\nmost frequent top-3 drivers of the 22 'no hollow' candidates:\n",
        cnt.head(10).to_string(),
    )

    g = gpd.GeoDataFrame(c[c.stratum.eq("top2x") & c.verdict.notna()], geometry="geometry",
                         crs=dm.CRS).sort_values("rank")  # fmt: skip
    for v in ("no_hollow", "other_hollow", "doline", "unsure"):
        chips(g[g.verdict == v], v, DET / f"blind_chips_{v}.png")
    print("chips written")


if __name__ == "__main__":
    main()
