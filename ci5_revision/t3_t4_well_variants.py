#!/usr/bin/env python3
"""CI5 revision T3/T4/T5: well-validation variants, posterior vs W3RA prior.

Posterior numbers come from the submitted per-series summary
(well_groundwater_validation_summary.csv, 83 series). Prior numbers come from
the unchanged validate_groundwater_against_wells.py run on the W3RA prior
tiles (t4_build_w3ra_prior_tiles.py). Both are compared on the SAME 83
(station_code, measurement_type) series.

Variants (columns of the per-series summary written by the submitted script):
  A  best of 3 states x 9 lags       -> corr_anom
  B  Groundwater only, best of 9 lags -> corr_groundwater_best
  C  Groundwater only, lag 0          -> corr_groundwater_lag0
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

KEY = ["station_code", "measurement_type"]
VARIANTS = {"A_best_state_best_lag": "corr_anom",
            "B_groundwater_best_lag": "corr_groundwater_best",
            "C_groundwater_lag0": "corr_groundwater_lag0"}
THRESH = (0.5, 0.6, 0.7)


def sign_test_p(k: int, n: int) -> float:
    """Two-sided exact binomial sign test, H0: P(post better) = 0.5."""
    if n == 0:
        return float("nan")
    lo = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(lo + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def stats(s: pd.Series) -> dict:
    s = pd.to_numeric(s, errors="coerce").dropna()
    out = {"n": int(len(s)), "median": round(float(s.median()), 3)}
    for t in THRESH:
        out[f"n_ge_{t}"] = int((s >= t).sum())
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--posterior-summary", default="/lustre/projects/1049/AID/strato-backup/insar_mcmc/"
                   "outputs_well_validation/well_groundwater_validation_summary.csv")
    p.add_argument("--prior-summary", default="/lustre/scratch/1049/AID/hydrology/ci5/t4_prior/"
                   "well_validation_prior/well_groundwater_validation_summary.csv")
    p.add_argument("--out", default="ci5_revision/results/t3_t4_well_variants.json")
    a = p.parse_args()

    post = pd.read_csv(a.posterior_summary)
    prior_all = pd.read_csv(a.prior_summary)
    prior = post[KEY].merge(prior_all, on=KEY, how="left")
    extra = prior_all.merge(post[KEY], on=KEY, how="left", indicator=True)
    extra = extra[extra["_merge"] == "left_only"][KEY + ["n_matches"]].to_dict("records")

    res = {"n_posterior_series": int(len(post)),
           "n_prior_series_total": int(len(prior_all)),
           "prior_series_not_in_posterior_set": extra,
           "n_posterior_series_missing_in_prior": int(prior["corr_anom"].isna().sum()),
           "variants": {}}
    for name, col in VARIANTS.items():
        res["variants"][name] = {"posterior": stats(post[col]), "w3ra_prior": stats(prior[col])}

    # per depth class, variant A, posterior and prior
    res["by_depth_A"] = {}
    for dc, g in post.groupby("depth_class"):
        gp = prior.loc[g.index]
        res["by_depth_A"][dc] = {"posterior": stats(g["corr_anom"]), "w3ra_prior": stats(gp["corr_anom"])}

    # paired: does the posterior beat the prior on the same series?
    for name, col in VARIANTS.items():
        d = (pd.to_numeric(post[col], errors="coerce") - pd.to_numeric(prior[col], errors="coerce")).dropna()
        res["variants"][name]["paired_post_minus_prior"] = {
            "n": int(len(d)), "median_diff": round(float(d.median()), 3),
            "n_post_better": int((d > 0).sum()), "n_prior_better": int((d < 0).sum()),
            "sign_test_p_two_sided": round(sign_test_p(int((d > 0).sum()), int((d != 0).sum())), 4)}

    # best-state counts
    res["best_state_counts"] = {"posterior": post["best_state"].value_counts().to_dict(),
                                "w3ra_prior": prior["best_state"].value_counts().to_dict()}

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
