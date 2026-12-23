"""Blind-check samples of unmapped detection candidates (precision correction, PU).

A stratified random sample of candidates without a mapped doline is checked by
eye, blind to score, rank and candidate type; the verdicts (doline, other
hollow, no hollow, unsure) correct the precision lower bound and show what the
model ranks high besides dolines.

Round 1 (2026-12-21, done): v1 candidates, best v1 UAV model (scored_uav.gpkg
of that day, 189 dolines, top 2x = 378): 50 from the unmapped top 2x, 25 from
the unmapped rest. That ranking has since been replaced, so round 1 cannot be
redrawn; its sheet and key stay as they are.

Round 2 (2026-12-23): v3 candidates, final UAV ranking after non-maximum
suppression (scored_uav_v3.gpkg of detection_model_v2.py, all feature groups,
195 dolines, top 2x = 390). Unmapped top 2x stratified by candidate type
(level = closed-depression hierarchy, bowl, hminima; N_PER_TYPE each), plus
N_NEXT from ranks 391-975 (up to 5x). Places judged in round 1 are left out
(overlap >= 0.5 of the smaller outline). Gives the precision of the new
candidate types.

Output per round r:
- Master_Thesis/data/manual/detection_blind_check{_r}.gpkg (layer check:
  check_no, verdict, comment; outline only, random order) - filled in QGIS
- Master_Thesis/data/processed/detection/blind_key{_r}.csv (check_no ->
  stratum, rank, score, seed type; not opened before the check is done)

    uv run python scripts/detection_blind_sample.py 2
"""

import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from master_thesis.paths import MANUAL, PROCESSED

DET = PROCESSED / "detection"
N_PER_TYPE, N_NEXT = 20, 15
BUDGET, NEXT_TO = 390, 975  # 2x and 5x of 195 dolines
SEED = 20261223


def round2() -> None:
    out_path = MANUAL / "detection_blind_check_2.gpkg"
    if out_path.exists():
        raise SystemExit(f"{out_path.name} exists already; not overwriting a check in progress")
    c = gpd.read_file(DET / "scored_uav_v3.gpkg", layer="scored")
    unk = c[(c.label == 0) & c["rank"].notna()]
    # leave out places judged in round 1
    r1 = gpd.read_file(MANUAL / "detection_blind_check.gpkg", layer="check").to_crs(c.crs)
    g, done = unk.geometry.to_numpy(), r1.geometry.to_numpy()
    tree = shapely.STRtree(done)
    seen = np.zeros(len(unk), bool)
    for i, j in zip(*tree.query(g, predicate="intersects"), strict=True):
        inter = shapely.area(shapely.intersection(g[i], done[j]))
        seen[i] |= inter >= 0.5 * min(shapely.area(g[i]), shapely.area(done[j]))
    unk = unk[~seen]
    rng = np.random.default_rng(SEED)
    top = unk[unk["rank"] <= BUDGET]
    parts, n_of = [], {}
    for t in ("level", "bowl", "hminima"):
        pool = top[top.seed_type == t]
        k = min(N_PER_TYPE, len(pool))
        parts.append(
            pool.iloc[rng.choice(len(pool), k, replace=False)].assign(stratum=f"top2x_{t}")
        )
        n_of[f"top2x_{t}"] = len(pool)
    nxt = unk[(unk["rank"] > BUDGET) & (unk["rank"] <= NEXT_TO)]
    parts.append(nxt.iloc[rng.choice(len(nxt), N_NEXT, replace=False)].assign(stratum="next_2x_5x"))
    n_of["next_2x_5x"] = len(nxt)
    s = pd.concat(parts)
    s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
    s["check_no"] = np.arange(1, len(s) + 1)
    key = s[["check_no", "stratum", "seed_type", "rank", "score"]].assign(
        n_stratum=s.stratum.map(n_of)
    )
    key.to_csv(DET / "blind_key_2.csv", index=False)
    empty = pd.Series([None] * len(s), dtype=object)
    out = gpd.GeoDataFrame({"check_no": s.check_no, "verdict": empty, "comment": empty},
                           geometry=s.geometry.to_numpy(), crs=c.crs)  # fmt: skip
    out.to_file(out_path, layer="check", driver="GPKG")
    print(f"left out (judged in round 1): {int(seen.sum())}")
    print(f"{len(out)} candidates -> {out_path}")
    print(pd.Series(n_of, name="pool size").to_string())
    print(key.stratum.value_counts().rename("sampled").to_string())


if __name__ == "__main__":
    if sys.argv[1:] != ["2"]:
        raise SystemExit("round 1 is done and cannot be redrawn; run with 2")
    round2()
