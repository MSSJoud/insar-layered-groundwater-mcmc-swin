#!/usr/bin/env python3
"""CI5 revision T2b: synthetic test of the grouped regional Kalman estimator.

Question: does the estimator used for Bologna (3 grouped theta, Kalman
filter + RTS smoother, ``scripts/stage1_bologna_multisensor_kalman.py``)
recover a known truth better than the uncorrected model (theta = 1)?

Set-up (identical to the real regional run):
- z_t: the real regional W3RA grouped anomalies (ShallowLoad = S0+Ss,
  DeepLoad = Sd+Sr, Groundwater = Sg), domain mean, on the 362 InSAR dates;
  InSAR operator z_def_t from the submitted five-layer forward model.
- The estimator function ``kalman_filter_grouped`` and its default settings
  are imported unchanged (phi 0.98, q 0.02, p0 0.25, theta0 1,
  r = 0.15 / 0.25 / 0.30, each stream divided by its own std, c_S refitted
  by the code from the SMAP stream). Nothing is retuned per noise level.
- Truth: theta_true = the saved real regional smoothed theta series,
  x_true = theta_true * z.
- Clean streams: InSAR = sum_k theta_true,k * z_def,k; GRACE = calendar-month
  mean of the true total storage (mean over the InSAR dates in that month),
  months missing in the real GRACE record (JPL RL06.3 mascon) filled by
  linear interpolation in time as in ``align_grace_to_punjab_dates``;
  SMAP = c_S * x_true,Shallow on the same 254 dates as the real SMAP.
- Noise: Gaussian, std = k * r_stream * std(clean stream). InSAR and SMAP:
  one draw per date. GRACE: one draw per available month (added before the
  gap filling), because a GRACE error is shared by all dates of a month.

Wiring check: the unchanged estimator is first run on the REAL streams with
the rebuilt z and z_def; it must reproduce the saved real theta series.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(HERE))
import stage1_bologna_multisensor_kalman as kal  # noqa: E402  (submitted estimator, unchanged)
from t4_build_w3ra_prior_tiles import load_w3ra_on_dates  # noqa: E402

BACKUP = Path("/lustre/projects/1049/AID/strato-backup/insar_mcmc")
RUN = BACKUP / "outputs_stage1_bologna_multisensor_kalman_overlap2025_smaprefresh"
GROUPS = ("Shallow", "Deep", "GW")
THETA_COLS = ("theta_shallow", "theta_deep", "theta_groundwater")
# Target months with no field in the JPL RL06.3 mascon record (checked against
# GRCTellus.JPL.200204_202607.GLO.RL06.3M.MSCNv04CRI.nc; see --grace-file).
GRACE_MISSING = ("2017-02", "2017-07", "2017-08", "2017-09", "2017-10", "2017-11", "2017-12",
                 "2018-01", "2018-02", "2018-03", "2018-04", "2018-05", "2018-08", "2018-09")


def r2(y_true, y_pred) -> float:
    return float(kal.r2_score_np(y_true, y_pred))


def build_operators(w3ra_path: str, dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """z_state (T,3) and z_def (T,3) exactly as load_series() in the submitted script."""
    w = load_w3ra_on_dates(w3ra_path, dates)
    anom = {v: w[v] - np.nanmean(w[v], axis=0, keepdims=True) for v in ("S0", "Ss", "Sd", "Sg", "Sr")}
    z_state = np.stack([
        np.nanmean(anom["S0"] + anom["Ss"], axis=(1, 2)),
        np.nanmean(anom["Sd"] + anom["Sr"], axis=(1, 2)),
        np.nanmean(anom["Sg"], axis=(1, 2)),
    ], axis=1).astype(np.float64)
    z_layers = np.stack([anom[v].astype(np.float32) for v in ("S0", "Ss", "Sd", "Sg", "Sr")], axis=1)
    z_layers = np.nan_to_num(z_layers, nan=0.0, posinf=0.0, neginf=0.0)
    comp = kal.forward_five_layer_components_numpy(z_layers, physics=kal.PhysicsConfig(), sg_index=3, load_indices=(0, 1, 2, 4))
    z_def = np.stack([
        comp[:, [0, 1]].sum(axis=1).mean(axis=(1, 2)),
        comp[:, [2, 4]].sum(axis=1).mean(axis=(1, 2)),
        comp[:, 3].mean(axis=(1, 2)),
    ], axis=1).astype(np.float64)
    return z_state, z_def


def grace_missing_from_file(path: str, dates: pd.DatetimeIndex) -> list[str]:
    import xarray as xr
    with xr.open_dataset(path) as ds:
        src = set(pd.DatetimeIndex(ds.time.values).to_period("M"))
    return [str(p) for p in pd.PeriodIndex(dates.to_period("M").unique()) if p not in src]


def grace_monthly_to_dates(total: np.ndarray, dates: pd.DatetimeIndex, missing: set[str],
                           month_noise: np.ndarray | None = None) -> np.ndarray:
    """Calendar-month value per date; missing months linearly interpolated in time."""
    per = dates.to_period("M")
    months = pd.PeriodIndex(per.unique())
    vals = pd.Series(total).groupby(np.asarray(per)).mean().reindex(months).to_numpy()
    avail = np.array([str(m) not in missing for m in months])
    if month_noise is not None:
        vals = vals + month_noise
    vals = np.where(avail, vals, np.nan)
    s = pd.Series(vals, index=months.to_timestamp()).interpolate(method="time", limit_area="inside")
    return s.reindex(per.to_timestamp()).to_numpy()


def run_estimator(z_state, z_def, y_i, y_g, y_s, cfg):
    nan = np.full(len(y_i), np.nan)
    return kal.kalman_filter_grouped(z_state=z_state, z_def=z_def, y_insar=y_i, y_grace=y_g, y_smap=y_s,
                                     y_swot_river=nan, y_swot_lake=nan, cfg=cfg)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--w3ra", default="/lustre/projects/1049/AID/data/w3ra/W3RA_2010_2024_.nc")
    p.add_argument("--regional-csv", default=str(RUN / "stage1_bologna_multisensor_kalman_timeseries.csv"))
    p.add_argument("--regional-summary", default=str(RUN / "stage1_bologna_multisensor_kalman_summary.json"))
    p.add_argument("--grace-file", default="", help="optional JPL mascon file to re-derive the missing months")
    p.add_argument("--ks", default="0.1,0.5,1,2,4")
    p.add_argument("--n-seeds", type=int, default=10)
    p.add_argument("--c-s", type=float, default=0.00334)
    p.add_argument("--demean", action="store_true",
                   help="also remove each synthetic stream's time mean (anomaly_1d), as load_series() does to the real streams")
    p.add_argument("--out", default=str(HERE / "results" / "t2b_grouped_kalman_synthetic.json"))
    a = p.parse_args()

    reg = pd.read_csv(a.regional_csv, parse_dates=["time"])
    summ = json.loads(Path(a.regional_summary).read_text())
    dates = pd.DatetimeIndex(reg["time"])
    theta_true = reg[list(THETA_COLS)].to_numpy(dtype=np.float64)
    smap_mask = reg["y_smap"].notna().to_numpy()

    # Estimator settings: the submitted defaults, which must equal the run's config.
    cfg = kal.BolognaMultisensorKalmanConfig()
    keys = ("state_persistence", "q_scale", "p0_scale", "theta0", "r_insar", "r_grace", "r_smap", "ridge_eps")
    cfg_diff = {k: (getattr(cfg, k), summ["config"][k]) for k in keys if getattr(cfg, k) != summ["config"][k]}
    if cfg_diff:
        raise SystemExit(f"estimator defaults differ from the real run: {cfg_diff}")
    r_vals = {"InSAR": cfg.r_insar, "GRACE": cfg.r_grace, "SMAP": cfg.r_smap}

    missing = set(grace_missing_from_file(a.grace_file, dates)) if a.grace_file else set(GRACE_MISSING)

    z_state, z_def = build_operators(a.w3ra, dates)

    # ---- wiring checks against the saved real run
    checks = {}
    checks["z_state_sum_vs_saved_grace_prior_maxabs"] = float(np.abs(z_state.sum(1) - reg["y_grace_prior"]).max())
    checks["z_def_sum_vs_saved_insar_prior_maxrel"] = float(np.abs(z_def.sum(1) - reg["y_insar_prior"]).max() / np.abs(reg["y_insar_prior"]).max())
    real = run_estimator(z_state, z_def, reg["y_insar"].to_numpy(), reg["y_grace"].to_numpy(), reg["y_smap"].to_numpy(), cfg)
    checks["real_rerun_theta_maxabs_diff"] = float(np.abs(real["theta_smooth"] - theta_true).max())
    checks["real_rerun_smap_slope"] = float(real["smap_slope"])
    checks["saved_smap_slope"] = summ["scales"]["smap_slope"]
    # the saved GRACE stream must be linear in time across the months treated as missing
    gm = reg.groupby(reg["time"].dt.to_period("M"))["y_grace"].first()
    gl = pd.Series(np.where([str(m) in missing for m in gm.index], np.nan, gm.values), index=gm.index.to_timestamp())
    checks["saved_grace_missing_months_linear_maxabs_mm"] = float(np.abs(gl.interpolate(method="time").values - gm.values).max())
    print(json.dumps(checks, indent=2))
    if checks["real_rerun_theta_maxabs_diff"] > 1e-6:
        raise SystemExit("rebuilt operators do not reproduce the real run; stop")

    # ---- truth and clean streams
    x_true = theta_true * z_state
    y_i_clean = (theta_true * z_def).sum(1)
    y_g_clean = grace_monthly_to_dates(x_true.sum(1), dates, missing)
    y_s_clean = np.where(smap_mask, a.c_s * x_true[:, 0], np.nan)
    sd_clean = {"InSAR": float(np.nanstd(y_i_clean)), "GRACE": float(np.nanstd(y_g_clean)), "SMAP": float(np.nanstd(y_s_clean))}
    mean_over_sd = {"InSAR": float(np.nanmean(y_i_clean) / sd_clean["InSAR"]),
                    "GRACE": float(np.nanmean(y_g_clean) / sd_clean["GRACE"]),
                    "SMAP": float(np.nanmean(y_s_clean) / sd_clean["SMAP"])}
    n_months = dates.to_period("M").nunique()

    baseline = {g: r2(x_true[:, i], z_state[:, i]) for i, g in enumerate(GROUPS)}
    # Oracle constant-theta reference (uses the truth; not a competitor, only for scale)
    const = {}
    for i, g in enumerate(GROUPS):
        c = float(np.dot(z_state[:, i], x_true[:, i]) / np.dot(z_state[:, i], z_state[:, i]))
        const[g] = {"theta": c, "r2": r2(x_true[:, i], c * z_state[:, i])}

    ks = [float(v) for v in a.ks.split(",")]
    rows, sanity3 = [], {}
    for k in ks:
        for seed in range(a.n_seeds):
            rng = np.random.default_rng(1000 * seed + int(round(100 * k)))
            n_i = rng.normal(0.0, k * cfg.r_insar * sd_clean["InSAR"], len(dates))
            n_g_month = rng.normal(0.0, k * cfg.r_grace * sd_clean["GRACE"], n_months)
            n_s = rng.normal(0.0, k * cfg.r_smap * sd_clean["SMAP"], len(dates))
            y_i = y_i_clean + n_i
            y_g = grace_monthly_to_dates(x_true.sum(1), dates, missing, month_noise=n_g_month)
            y_s = np.where(smap_mask, y_s_clean + n_s, np.nan)
            if a.demean:
                y_i, y_g, y_s = kal.anomaly_1d(y_i), kal.anomaly_1d(y_g), kal.anomaly_1d(y_s)
            out = run_estimator(z_state, z_def, y_i, y_g, y_s, cfg)
            x_post = out["x_post"]
            rec = {"k": k, "seed": seed, "smap_slope_refit": float(out["smap_slope"])}
            for i, g in enumerate(GROUPS):
                rec[f"r2_{g}"] = r2(x_true[:, i], x_post[:, i])
                rec[f"theta_r2_{g}"] = r2(theta_true[:, i], out["theta_smooth"][:, i])
                rec[f"corr_{g}"] = float(kal.corr_np(x_true[:, i], x_post[:, i]))
            rows.append(rec)
            if seed == 0:  # sanity 3: variances after the code's own normalisation
                scale = {"InSAR": float(out["insar_scale"]), "GRACE": float(out["grace_scale"]), "SMAP": float(out["smap_scale"])}
                noise = {"InSAR": y_i - y_i_clean, "GRACE": y_g - y_g_clean, "SMAP": y_s - y_s_clean}
                clean = {"InSAR": y_i_clean, "GRACE": y_g_clean, "SMAP": y_s_clean}
                prior_pred = {"InSAR": z_def.sum(1), "GRACE": z_state.sum(1),
                              "SMAP": np.where(smap_mask, float(out["smap_slope"]) * z_state[:, 0], np.nan)}
                sanity3[str(k)] = {s: {"assumed_R": r_vals[s] ** 2,
                                       "injected_noise_var": float(np.nanvar(noise[s]) / scale[s] ** 2),
                                       "signal_var": float(np.nanvar(clean[s]) / scale[s] ** 2),
                                       "theta1_prediction_var": float(np.nanvar(prior_pred[s]) / scale[s] ** 2)}
                                   for s in ("InSAR", "GRACE", "SMAP")}

    df = pd.DataFrame(rows)
    table = {}
    for k, d in df.groupby("k"):
        table[str(k)] = {g: {"mean": float(d[f"r2_{g}"].mean()), "sd": float(d[f"r2_{g}"].std(ddof=1)),
                             "theta_r2_mean": float(d[f"theta_r2_{g}"].mean()),
                             "corr_mean": float(d[f"corr_{g}"].mean())} for g in GROUPS}
        table[str(k)]["smap_slope_refit_mean"] = float(d["smap_slope_refit"].mean())
    means = np.array([[table[str(k)][g]["mean"] for g in GROUPS] for k in ks])
    res = {
        "what": "T2b synthetic test of the grouped regional Kalman estimator (unchanged code and settings)",
        "settings": {"ks": ks, "n_seeds": a.n_seeds, "c_S_truth": a.c_s, "demean_streams": a.demean,
                     "grace_missing_months": sorted(missing), "n_dates": len(dates), "n_smap_dates": int(smap_mask.sum()),
                     "estimator": {k: getattr(cfg, k) for k in keys}},
        "checks": checks,
        "clean_stream_sd": sd_clean, "clean_stream_mean_over_sd": mean_over_sd,
        "truth_theta_mean": {g: float(theta_true[:, i].mean()) for i, g in enumerate(GROUPS)},
        "theta1_baseline_r2": baseline,
        "oracle_constant_theta": const,
        "posterior_r2_by_k": table,
        "sanity2_changes_with_k": bool(np.ptp(means, axis=0).max() > 1e-3),
        "sanity3_normalised_variances": sanity3,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    df.to_csv(Path(a.out).with_suffix(".per_seed.csv"), index=False)

    print("\n  k    | " + " | ".join(f"{g} KS" for g in GROUPS))
    for k in ks:
        print(f"  {k:<4} | " + " | ".join(f"{table[str(k)][g]['mean']:.3f} ({table[str(k)][g]['sd']:.3f})" for g in GROUPS))
    print("  theta=1 baseline: " + "  ".join(f"{g} = {baseline[g]:.3f}" for g in GROUPS))
    print("  theta R2 at k=1: " + " / ".join(f"{table['1.0'][g]['theta_r2_mean']:.3f}" for g in GROUPS))
    print("  sanity 2 (changes with k):", res["sanity2_changes_with_k"])
    print("  sanity 3 (k=1):", json.dumps(sanity3.get("1.0"), indent=1))


if __name__ == "__main__":
    main()
