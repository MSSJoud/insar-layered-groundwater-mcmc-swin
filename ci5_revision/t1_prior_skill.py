#!/usr/bin/env python3
"""CI5 revision T1: prior vs posterior skill of the grouped regional Kalman run.

Recomputes R2 (and correlation) from the submitted regional time series
(stage1_bologna_multisensor_kalman_timeseries.csv, smaprefresh run) with the
same r2/corr functions as the submitted code. "Prior" = theta = 1 (the W3RA
grouped state before any update): y_insar_prior = sum_k z_def_k,
y_grace_prior = sum_k z_state_k, y_smap_prior = c_S * z_ShallowLoad.
The tiled prior cannot be recomputed: the tile-level InSAR series were lost
with the Strato VM (only the tiled posterior R2, 0.905, survives in its summary).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BACKUP = Path("/lustre/projects/1049/AID/strato-backup/insar_mcmc")


def r2_score_np(y_true, y_pred) -> float:  # verbatim logic from stage1_bologna_multisensor_kalman.py
    yt, yp = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    m = np.isfinite(yt) & np.isfinite(yp)
    if m.sum() < 2:
        return float("nan")
    yt, yp = yt[m], yp[m]
    ss_res, ss_tot = np.sum((yt - yp) ** 2), np.sum((yt - yt.mean()) ** 2)
    return float("nan") if ss_tot == 0 else float(1.0 - ss_res / ss_tot)


def corr_np(a, b) -> float:
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() >= 2 else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    run = BACKUP / "outputs_stage1_bologna_multisensor_kalman_overlap2025_smaprefresh"
    p.add_argument("--csv", default=str(run / "stage1_bologna_multisensor_kalman_timeseries.csv"))
    p.add_argument("--summary", default=str(run / "stage1_bologna_multisensor_kalman_summary.json"))
    p.add_argument("--tiled-summary", default=str(BACKUP / "outputs_stage1_bologna_multisensor_kalman_tiled_overlap2025_smaprefresh"
                                                  / "stage1_bologna_multisensor_kalman_tiled_summary.json"))
    p.add_argument("--out", default="ci5_revision/results/t1_prior_skill.json")
    a = p.parse_args()

    d = pd.read_csv(a.csv)
    summ = json.loads(Path(a.summary).read_text())
    tiled = json.loads(Path(a.tiled_summary).read_text())
    res = {"n_times": int(len(d)), "streams": {}}
    for s in ("insar", "grace", "smap"):
        y = d[f"y_{s}"]
        res["streams"][s] = {
            "n": int(np.isfinite(y).sum()),
            "prior_r2": round(r2_score_np(y, d[f"y_{s}_prior"]), 3),
            "post_r2": round(r2_score_np(y, d[f"y_{s}_post"]), 3),
            "prior_corr": round(corr_np(y, d[f"y_{s}_prior"]), 3),
            "post_corr": round(corr_np(y, d[f"y_{s}_post"]), 3),
            "post_r2_in_submitted_summary": round(summ["metrics"][f"{s}_post"]["r2"], 3),
            "prior_std_over_obs_std": round(float(np.nanstd(d[f"y_{s}_prior"]) / np.nanstd(y)), 2),
        }
    res["tiled_insar"] = {"post_r2_submitted": round(tiled["metrics"]["tile_insar_post"]["r2"], 3),
                          "prior_r2": None, "why_missing": "tile-level InSAR series lost with Strato VM"}
    res["c_S_regional"] = summ["scales"]["smap_slope"]
    res["obs_scales"] = summ["scales"]
    res["filter_config"] = {k: summ["config"][k] for k in
                            ("state_persistence", "q_scale", "p0_scale", "theta0", "r_insar", "r_grace", "r_smap", "grace_unit_scale")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
