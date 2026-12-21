"""Blind-check sample of unmapped detection candidates (precision correction, PU).

The UAV model's top 2x (378) holds 254 candidates without a mapped doline; their
status is unknown. A stratified random sample is checked by eye, blind to score
and rank: 50 from the unmapped top 2x, 25 from the unmapped rest. The verdicts
give the share of real dolines among the "unknown" hits (-> corrected
precision) and below the budget (-> dolines the inventory and the model miss).

Output:
- Master_Thesis/data/manual/detection_blind_check.gpkg (layer check: check_no,
  verdict, comment; outline only, in random order) - filled in QGIS
- Master_Thesis/data/processed/detection/blind_key.csv (check_no -> stratum,
  rank, score; not opened before the check is done)
"""

import geopandas as gpd
import numpy as np
import pandas as pd

from master_thesis.paths import MANUAL, PROCESSED

DET = PROCESSED / "detection"
OUT = MANUAL / "detection_blind_check.gpkg"
N_TOP, N_REST, BUDGET = 50, 25, 378
SEED = 20261221


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists already; not overwriting a check in progress")
    c = gpd.read_file(DET / "scored_uav.gpkg", layer="scored")
    unk = c[c.label == 0]
    rng = np.random.default_rng(SEED)
    top = unk[unk["rank"] <= BUDGET]
    rest = unk[unk["rank"] > BUDGET]
    a = top.iloc[rng.choice(len(top), N_TOP, replace=False)].assign(stratum="top2x")
    b = rest.iloc[rng.choice(len(rest), N_REST, replace=False)].assign(stratum="rest")
    s = pd.concat([a, b])
    s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
    s["check_no"] = np.arange(1, len(s) + 1)
    s[["check_no", "stratum", "rank", "score"]].assign(
        n_stratum=lambda d: d.stratum.map({"top2x": len(top), "rest": len(rest)})
    ).to_csv(DET / "blind_key.csv", index=False)
    empty = pd.Series([None] * len(s), dtype=object)
    out = gpd.GeoDataFrame({"check_no": s.check_no, "verdict": empty, "comment": empty},
                           geometry=s.geometry.to_numpy(), crs=c.crs)  # fmt: skip
    out.to_file(OUT, layer="check", driver="GPKG")
    print(f"{len(out)} candidates ({N_TOP} of {len(top)} top-2x, "
          f"{N_REST} of {len(rest)} rest) -> {OUT}")  # fmt: skip


if __name__ == "__main__":
    main()
