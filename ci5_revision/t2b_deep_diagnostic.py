#!/usr/bin/env python3
"""CI5 revision T2b diagnostic: why DeepLoad is not ~1 at very low noise.

Noise-free synthetic streams (truth as in t2b_grouped_kalman_synthetic.py),
unchanged estimator. Varies only what information reaches the filter:
- GRACE as a calendar-month value (real) vs the instantaneous value
- SMAP on its 254 real dates vs on all dates
- the filter's r as in the real run vs r/10 (filter told the data are precise)
If all three groups reach ~1 when the information is present, the estimator
is correctly scaled and the DeepLoad limit comes from the data (InSAR sees
ShallowLoad and DeepLoad through the same load kernel; only GRACE, which is
monthly, separates DeepLoad).
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t2b_grouped_kalman_synthetic as t  # noqa: E402

kal = t.kal


def main() -> None:
    reg = pd.read_csv(t.RUN / "stage1_bologna_multisensor_kalman_timeseries.csv", parse_dates=["time"])
    dates = pd.DatetimeIndex(reg["time"])
    theta = reg[list(t.THETA_COLS)].to_numpy(dtype=np.float64)
    smap = reg["y_smap"].notna().to_numpy()
    z, zd = t.build_operators("/lustre/projects/1049/AID/data/w3ra/W3RA_2010_2024_.nc", dates)
    x = theta * z
    yi = (theta * zd).sum(1)
    g_month = t.grace_monthly_to_dates(x.sum(1), dates, set(t.GRACE_MISSING))
    g_inst = x.sum(1)
    s_real = np.where(smap, 0.00334 * x[:, 0], np.nan)
    s_all = 0.00334 * x[:, 0]
    cfg = kal.BolognaMultisensorKalmanConfig()
    cfg10 = dataclasses.replace(cfg, r_insar=cfg.r_insar / 10, r_grace=cfg.r_grace / 10, r_smap=cfg.r_smap / 10)

    res = {"insar_operator_slope_per_unit_storage": {
        g: float(np.dot(z[:, i], zd[:, i]) / np.dot(z[:, i], z[:, i])) for i, g in enumerate(t.GROUPS)}}
    cases = {
        "real (GRACE monthly, SMAP 254 dates, real r)": (g_month, s_real, cfg),
        "GRACE instantaneous": (g_inst, s_real, cfg),
        "SMAP on all dates": (g_month, s_all, cfg),
        "GRACE instantaneous + SMAP all dates": (g_inst, s_all, cfg),
        "filter r/10": (g_month, s_real, cfg10),
        "GRACE instantaneous + SMAP all dates + filter r/10": (g_inst, s_all, cfg10),
    }
    for name, (yg, ys, c) in cases.items():
        xp = t.run_estimator(z, zd, yi, yg, ys, c)["x_post"]
        res[name] = {g: round(t.r2(x[:, i], xp[:, i]), 3) for i, g in enumerate(t.GROUPS)}
        print(f"{name:55s}", res[name])
    out = HERE / "results" / "t2b_deep_diagnostic.json"
    out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
