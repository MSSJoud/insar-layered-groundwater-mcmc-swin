#!/usr/bin/env python3
"""CI5 revision T3-D (approximate): correlation after removing the mean monthly cycle.

The exact T3-D (deseasonalize the full posterior series, then redo the lag
search) needs the full tiled posterior, which was lost with the Strato VM.
What survived per series is the matched (well, model) pairs at the
best state and best lag (station_series/*.csv). This script:
  - removes, separately for the well and the model, the mean per calendar
    month (month of the well date) over the matched pairs,
  - correlates the residuals (lag and state stay as chosen in variant A).
The same procedure is applied to the posterior and to the W3RA prior run, so
the two are comparable with each other (not with the exact T3-D).
Only series whose matched pairs cover every used month at least twice are
meaningful; short series (5-15 points) mostly vanish after deseasonalizing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def deseason_corr(df: pd.DataFrame) -> tuple[float, int, int]:
    d = df[["date", "model_value", "obs_value"]].dropna().copy()
    d["month"] = pd.to_datetime(d["date"]).dt.month
    counts = d.groupby("month")["obs_value"].transform("size")
    d = d[counts >= 2]  # a month seen once has a zero residual by construction
    if len(d) < 3:
        return float("nan"), int(len(d)), 0
    for c in ("model_value", "obs_value"):
        d[c + "_res"] = d[c] - d.groupby("month")[c].transform("mean")
    a, b = d["model_value_res"], d["obs_value_res"]
    if a.std() == 0 or b.std() == 0:
        return float("nan"), int(len(d)), int(d["month"].nunique())
    return float(np.corrcoef(a, b)[0, 1]), int(len(d)), int(d["month"].nunique())


def run(series_dir: Path, keep: set[str]) -> pd.DataFrame:
    rows = []
    for f in sorted(series_dir.glob("*.csv")):
        if f.stem not in keep:
            continue
        df = pd.read_csv(f)
        if "model_value" not in df.columns:
            continue
        r, n, nm = deseason_corr(df)
        rows.append({"series": f.stem, "r_raw": float(np.corrcoef(df["model_value"], df["obs_value"])[0, 1]),
                     "r_deseason": r, "n_used": n, "n_months": nm, "n_matched": len(df)})
    return pd.DataFrame(rows)


def summ(df: pd.DataFrame, min_n: int) -> dict:
    s = df.loc[df["n_used"] >= min_n, "r_deseason"].dropna()
    raw = df.loc[s.index, "r_raw"]
    return {"min_points": min_n, "n": int(len(s)),
            "median_r_raw_same_series": round(float(raw.median()), 3) if len(s) else None,
            "median_r_deseason": round(float(s.median()), 3) if len(s) else None,
            "n_ge_0.6": int((s >= 0.6).sum())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--posterior-dir", default="/lustre/projects/1049/AID/strato-backup/insar_mcmc/outputs_well_validation/station_series")
    p.add_argument("--prior-dir", default="/lustre/scratch/1049/AID/hydrology/ci5/t4_prior/well_validation_prior/station_series")
    p.add_argument("--posterior-summary", default="/lustre/projects/1049/AID/strato-backup/insar_mcmc/outputs_well_validation/well_groundwater_validation_summary.csv")
    p.add_argument("--out", default="ci5_revision/results/t3d_deseasonalized_approx.json")
    a = p.parse_args()

    post_sum = pd.read_csv(a.posterior_summary)
    keep = set(post_sum["station_code"] + "_" + post_sum["measurement_type"])
    post = run(Path(a.posterior_dir), keep)
    prior = run(Path(a.prior_dir), keep)
    res = {"note": "approximate T3-D on saved best-lag matched pairs; see docstring",
           "posterior": [summ(post, m) for m in (3, 12, 24)],
           "w3ra_prior": [summ(prior, m) for m in (3, 12, 24)]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    post.to_csv(Path(a.out).with_suffix(".posterior.csv"), index=False)
    prior.to_csv(Path(a.out).with_suffix(".prior.csv"), index=False)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
