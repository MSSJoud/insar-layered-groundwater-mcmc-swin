#!/usr/bin/env python3
"""CI5 revision T8: groundwater scaling of the regional grouped Kalman run, and a response scale beta.

In the regional model the InSAR row is d = a_L (th_S z_S + th_D z_D) + a_P th_G z_G
and the GRACE row is g = th_S z_S + th_D z_D + th_G z_G. InSAR only constrains
a_P * th_G, so th_G does two jobs (InSAR response scale and groundwater mass).
T8 separates them with a fixed response scale beta on the groundwater
deformation predictor (a_P -> beta * a_P); nothing else is changed.

T8a  checks on the saved real regional run
T8b  beta by least squares on the prior (theta = 1): Model 1 d ~ L + beta P,
     Model 2 d ~ alpha L + beta P (L = a_L (z_S + z_D), P = a_P z_G);
     plus two other estimates: beta_sd = std(d - L) / std(P) and beta_ML =
     argmax of the filter's own innovation likelihood over a beta grid
T8c  rerun of the unchanged filter with each beta; same checks, stream fit,
     corr with the original groundwater series, and a well proxy
     (regional x_G vs the monthly network-mean well-head anomaly, lags -3..3 months)
T8d  synthetic: (A) the task's case, th_G,true = real th_G shifted to mean 1;
     (B) harder case, true groundwater timing taken from the real InSAR
     (correlation with W3RA Sg ~0.2, as in the real data). beta_true = 1/50,
     noise k = 1 (T2b recipe), 10 seeds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t2b_grouped_kalman_synthetic as t2b  # noqa: E402

kal = t2b.kal
G = ("S", "D", "G")
WELLS = Path("/lustre/projects/1049/AID/strato-backup/insar_mcmc/outputs_external_bologna_wells/processed/bologna_wells_long.csv")


def corr(a, b) -> float:
    return float(kal.corr_np(a, b))


# ---------------------------------------------------------------- T8a checks
def state_checks(theta: np.ndarray, z: np.ndarray, d_obs: np.ndarray) -> dict:
    x = theta * z
    tot = x.sum(1)
    shares = {k: float(np.var(x[:, i]) / np.var(tot)) for i, k in enumerate(G)}
    res = {
        "theta": {k: {"mean": float(theta[:, i].mean()), "sd": float(theta[:, i].std()),
                      "min": float(theta[:, i].min()), "max": float(theta[:, i].max()),
                      "frac_lt0": float((theta[:, i] < 0).mean())} for i, k in enumerate(G)},
        "std_x_over_std_z": {k: float(x[:, i].std() / z[:, i].std()) for i, k in enumerate(G)},
        "corr_xD_zG": corr(x[:, 1], z[:, 2]), "corr_xD_zD": corr(x[:, 1], z[:, 1]),
        "corr_xG_dobs": corr(x[:, 2], d_obs), "corr_xG_zG": corr(x[:, 2], z[:, 2]),
        "grace_var_share": {**shares, "cov": 1.0 - sum(shares.values())},
        "max_abs_x_mm": {k: float(np.abs(x[:, i]).max()) for i, k in enumerate(G)},
    }
    return res


# ---------------------------------------------------------------- T8b fits
def ols(y: np.ndarray, X: np.ndarray) -> dict:
    X = X - X.mean(0)
    y = y - y.mean()
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    n, p = X.shape
    s2 = float(e @ e) / (n - p)
    cov = s2 * np.linalg.inv(X.T @ X)
    rho_e = float(np.corrcoef(e[1:], e[:-1])[0, 1])
    rho_x = [float(np.corrcoef(X[1:, j], X[:-1, j])[0, 1]) for j in range(p)]
    infl = [(1 + rho_e * rx) / (1 - rho_e * rx) for rx in rho_x]  # AR(1) variance inflation
    return {"coef": b.tolist(), "se": np.sqrt(np.diag(cov)).tolist(),
            "se_ar1": [float(np.sqrt(cov[j, j] * infl[j])) for j in range(p)],
            "r2": float(1 - (e @ e) / (y @ y)), "rho_resid": rho_e}


def fit_beta(d: np.ndarray, z_def: np.ndarray) -> dict:
    L = z_def[:, 0] + z_def[:, 1]
    P = z_def[:, 2]
    m1 = ols(d - (L - L.mean()), P[:, None])
    # R2 of Model 1 on d itself
    Pc, Lc, dc = P - P.mean(), L - L.mean(), d - d.mean()
    e1 = dc - Lc - m1["coef"][0] * Pc
    m1["r2_on_d"] = float(1 - (e1 @ e1) / (dc @ dc))
    m2 = ols(d, np.stack([L, P], 1))
    beta_sd = float(np.std(d - L) / np.std(P))
    return {"model1": m1, "model2": m2, "beta_sd": beta_sd}


# ---------------------------------------------------------------- filter
def scaled(z_def: np.ndarray, beta: float) -> np.ndarray:
    zd = z_def.copy()
    zd[:, 2] *= beta
    return zd


def loglik(z_state, z_def, y_i, y_g, y_s, cfg) -> tuple[float, np.ndarray]:
    """Forward pass of kalman_filter_grouped (same equations, InSAR/GRACE/SMAP rows), plus its
    Gaussian innovation log-likelihood. Returns (loglik, filtered mean) so it can be checked."""
    n = z_state.shape[0]
    si, sg = kal.safe_std(y_i), kal.safe_std(y_g)
    ss = kal.safe_std(y_s[np.isfinite(y_s)]) if np.isfinite(y_s).any() else 1.0
    slope = kal.scalar_slope(z_state[:, 0], y_s, ridge_eps=cfg.ridge_eps)
    phi, q = cfg.state_persistence, cfg.q_scale * np.eye(3)
    m, P = np.full(3, cfg.theta0), cfg.p0_scale * np.eye(3)
    ref = np.full(3, cfg.theta0)
    ll, filt = 0.0, np.zeros((n, 3))
    for t in range(n):
        m = phi * m + (1 - phi) * ref
        P = phi ** 2 * P + q
        rows, ys, rs = [], [], []
        if np.isfinite(y_i[t]):
            rows.append(z_def[t] / si); ys.append(y_i[t] / si); rs.append(cfg.r_insar ** 2)
        if np.isfinite(y_g[t]):
            rows.append(z_state[t] / sg); ys.append(y_g[t] / sg); rs.append(cfg.r_grace ** 2)
        if np.isfinite(y_s[t]) and abs(slope) > 0:
            rows.append(np.array([slope * z_state[t, 0], 0, 0]) / ss); ys.append(y_s[t] / ss); rs.append(cfg.r_smap ** 2)
        if rows:
            h, yv = np.stack(rows), np.asarray(ys)
            S = h @ P @ h.T + np.diag(rs) + cfg.ridge_eps * np.eye(len(ys))
            K = P @ h.T @ np.linalg.pinv(S, rcond=1e-10)
            v = yv - h @ m
            _, logdet = np.linalg.slogdet(S)
            ll += -0.5 * (len(ys) * np.log(2 * np.pi) + logdet + v @ np.linalg.solve(S, v))
            m = m + K @ v
            P = (np.eye(3) - K @ h) @ P
        filt[t] = m
    return float(ll), filt


def beta_ml(z_state, z_def, y_i, y_g, y_s, cfg, grid=None) -> dict:
    grid = np.logspace(-3, 0.5, 176) if grid is None else grid
    lls = np.array([loglik(z_state, scaled(z_def, b), y_i, y_g, y_s, cfg)[0] for b in grid])
    j = int(np.argmax(lls))
    fine = np.logspace(np.log10(grid[max(j - 1, 0)]), np.log10(grid[min(j + 1, len(grid) - 1)]), 41)
    llf = np.array([loglik(z_state, scaled(z_def, b), y_i, y_g, y_s, cfg)[0] for b in fine])
    k = int(np.argmax(llf))
    ll1 = loglik(z_state, z_def, y_i, y_g, y_s, cfg)[0]
    return {"beta": float(fine[k]), "loglik": float(llf[k]), "loglik_beta1": ll1,
            "at_grid_edge": bool(j in (0, len(grid) - 1))}


def stream_fit(out, y_i, y_g, y_s) -> dict:
    res = {}
    for s, y, yp in (("InSAR", y_i, out["y_insar_post"]), ("GRACE", y_g, out["y_grace_post"]), ("SMAP", y_s, out["y_smap_post"])):
        m = kal.summarize_metric(y, yp)
        res[s] = {"r2": m["r2"], "r": m["corr"]}
    return res


# ---------------------------------------------------------------- wells
def well_network_monthly(path: Path, dates: pd.DatetimeIndex, min_series: int = 10, min_obs: int = 5) -> pd.Series:
    w = pd.read_csv(path, parse_dates=["date"])
    months = pd.PeriodIndex(dates.to_period("M").unique())
    w = w[w["date"].dt.to_period("M").isin(months)].copy()
    parts = []
    for _, d in w.groupby(["station_code", "measurement_type"]):
        if d["piezometry_m"].notna().sum() >= 3:  # same choice as prepare_obs_series()
            v = pd.to_numeric(d["piezometry_m"], errors="coerce")
        else:
            v = -pd.to_numeric(d["depth_to_water_m"], errors="coerce")
        s = pd.Series(v.to_numpy(), index=d["date"].dt.to_period("M")).dropna()
        if len(s) < min_obs or s.std() == 0:
            continue
        s = (s - s.mean()) / s.std()
        parts.append(s.groupby(level=0).mean())
    panel = pd.concat(parts, axis=1)
    net = panel.mean(axis=1)[panel.notna().sum(axis=1) >= min_series]
    net.attrs["n_series"] = len(parts)
    return net.sort_index()


def well_proxy(x: np.ndarray, dates: pd.DatetimeIndex, net: pd.Series, lags=range(-3, 4)) -> dict:
    mx = pd.Series(x, index=dates.to_period("M")).groupby(level=0).mean()
    best, r0 = None, None
    for L in lags:  # L > 0: wells lag the model by L months
        a = mx.copy()
        a.index = a.index + L
        j = pd.concat([a.rename("m"), net.rename("w")], axis=1).dropna()
        r = float(np.corrcoef(j["m"], j["w"])[0, 1])
        if L == 0:
            r0 = r
        if best is None or r > best["r"]:
            best = {"r": r, "lag_months": int(L), "n_months": int(len(j))}
    return {**best, "r_lag0": r0}


# ---------------------------------------------------------------- synthetic
def synth_case(z_state, z_def, x_true, y_i_clean, dates, smap_mask, cfg, k, seeds, beta_true, c_s=0.00334) -> dict:
    """y_i_clean: synthetic InSAR with beta_true built in; the filter uses the real operator z_def."""
    missing = set(t2b.GRACE_MISSING)
    y_g_clean = t2b.grace_monthly_to_dates(x_true.sum(1), dates, missing)
    y_s_clean = np.where(smap_mask, c_s * x_true[:, 0], np.nan)
    sd = {"I": np.nanstd(y_i_clean), "G": np.nanstd(y_g_clean), "S": np.nanstd(y_s_clean)}
    n_months = dates.to_period("M").nunique()
    zd_model = z_def
    recs = []
    for seed in range(seeds):
        rng = np.random.default_rng(5000 + seed)
        y_i = y_i_clean + rng.normal(0, k * cfg.r_insar * sd["I"], len(dates))
        y_g = t2b.grace_monthly_to_dates(x_true.sum(1), dates, missing,
                                         month_noise=rng.normal(0, k * cfg.r_grace * sd["G"], n_months))
        y_s = np.where(smap_mask, y_s_clean + rng.normal(0, k * cfg.r_smap * sd["S"], len(dates)), np.nan)
        fb = fit_beta(y_i, zd_model)
        bml = beta_ml(z_state, zd_model, y_i, y_g, y_s, cfg, grid=np.logspace(-3, 0.5, 71))
        rec = {"seed": seed, "beta_ls": fb["model1"]["coef"][0], "beta_sd": fb["beta_sd"], "beta_ml": bml["beta"]}
        for name, b in (("orig", 1.0), ("ls", rec["beta_ls"]), ("sd", rec["beta_sd"]), ("ml", rec["beta_ml"]), ("true", beta_true)):
            out = t2b.run_estimator(z_state, scaled(zd_model, b), y_i, y_g, y_s, cfg)
            xp = out["x_post"]
            rec[f"gw_r2_{name}"] = t2b.r2(x_true[:, 2], xp[:, 2])
            rec[f"deep_r2_{name}"] = t2b.r2(x_true[:, 1], xp[:, 1])
            rec[f"thetaG_mean_{name}"] = float(out["theta_smooth"][:, 2].mean())
            rec[f"insar_r2_{name}"] = kal.summarize_metric(y_i, out["y_insar_post"])["r2"]
        recs.append(rec)
    df = pd.DataFrame(recs)
    return {"beta_true": beta_true, "corr_xGtrue_zG": corr(x_true[:, 2], z_state[:, 2]),
            "mean": df.drop(columns="seed").mean().to_dict(), "sd": df.drop(columns="seed").std(ddof=1).to_dict()}


# ---------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--w3ra", default="/lustre/projects/1049/AID/data/w3ra/W3RA_2010_2024_.nc")
    p.add_argument("--beta-true", type=float, default=1 / 50)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--out", default=str(HERE / "results" / "t8_groundwater_scale.json"))
    a = p.parse_args()

    reg = pd.read_csv(t2b.RUN / "stage1_bologna_multisensor_kalman_timeseries.csv", parse_dates=["time"])
    dates = pd.DatetimeIndex(reg["time"])
    theta0 = reg[list(t2b.THETA_COLS)].to_numpy(dtype=np.float64)
    y_i, y_g, y_s = (reg[c].to_numpy(dtype=np.float64) for c in ("y_insar", "y_grace", "y_smap"))
    z, zd = t2b.build_operators(a.w3ra, dates)
    cfg = kal.BolognaMultisensorKalmanConfig()
    phys = kal.PhysicsConfig()
    aL = float(np.dot(z[:, 0], zd[:, 0]) / np.dot(z[:, 0], z[:, 0]))
    aP = float(np.dot(z[:, 2], zd[:, 2]) / np.dot(z[:, 2], z[:, 2]))

    res = {"T8.0": {"S_eff": phys.Seff, "S_eff_units": "dimensionless (PhysicsConfig.Seff)",
                    "phi": cfg.state_persistence, "theta_ref": [cfg.theta0] * 3, "Q": f"{cfg.q_scale} x I per step",
                    "P0": f"{cfg.p0_scale} x I", "a_L_m_per_mm": aL, "a_P_m_per_mm": aP, "a_P_over_a_L": aP / aL,
                    "prior_stationary_theta_sd": float(np.sqrt(cfg.q_scale / (1 - cfg.state_persistence ** 2))),
                    "physics": {k: getattr(phys, k) for k in ("E", "nu", "alpha", "Hg", "a_load", "a_poro", "dx", "dy")}}}

    # checks: rebuilt run equals saved run; replicated forward pass equals the submitted one
    orig = t2b.run_estimator(z, zd, y_i, y_g, y_s, cfg)
    ll1, filt1 = loglik(z, zd, y_i, y_g, y_s, cfg)
    res["checks"] = {"rerun_theta_maxabs_diff": float(np.abs(orig["theta_smooth"] - theta0).max()),
                     "loglik_forward_pass_filt_maxabs_diff": float(np.abs(filt1 - orig["theta_filt"]).max())}
    print(json.dumps(res["checks"]))

    res["T8a"] = state_checks(theta0, z, y_i)

    fb = fit_beta(y_i, zd)
    ml = beta_ml(z, zd, y_i, y_g, y_s, cfg)
    b1 = fb["model1"]["coef"][0]
    res["T8b"] = {"model1": {"beta": b1, "se": fb["model1"]["se"][0], "se_ar1": fb["model1"]["se_ar1"][0],
                             "r2_on_d": fb["model1"]["r2_on_d"], "r2_on_d_minus_L": fb["model1"]["r2"],
                             "implied_S_eff": phys.Seff / b1,
                             "lumped_response_mm_per_mm": {"original": aP * 1000, "beta": b1 * aP * 1000}},
                  "model2": {"alpha": fb["model2"]["coef"][0], "beta": fb["model2"]["coef"][1],
                             "se": fb["model2"]["se"], "se_ar1": fb["model2"]["se_ar1"], "r2": fb["model2"]["r2"]},
                  "beta_sd": fb["beta_sd"], "beta_ml": ml,
                  "prior_insar_corr": corr(y_i, zd.sum(1)), "prior_std_ratio": float(np.std(zd.sum(1)) / np.std(y_i))}

    net = well_network_monthly(WELLS, dates)
    res["well_network"] = {"n_series": net.attrs["n_series"], "n_months": int(len(net))}
    runs = {"original": 1.0, "beta_ls": b1, "beta_sd": fb["beta_sd"], "beta_ml": ml["beta"]}
    res["T8c"] = {}
    for name, b in runs.items():
        out = orig if name == "original" else t2b.run_estimator(z, scaled(zd, b), y_i, y_g, y_s, cfg)
        th = out["theta_smooth"]
        r = {"beta": b, **state_checks(th, z, y_i), "stream_fit": stream_fit(out, y_i, y_g, y_s),
             "corr_xG_with_original": corr(out["x_post"][:, 2], orig["x_post"][:, 2]),
             "well_proxy": well_proxy(out["x_post"][:, 2], dates, net)}
        res["T8c"][name] = r
    res["T8c"]["w3ra_prior_zG_well_proxy"] = well_proxy(z[:, 2], dates, net)

    smap_mask = np.isfinite(y_s)
    bt = a.beta_true
    thA = theta0.copy()
    thA[:, 2] = theta0[:, 2] - theta0[:, 2].mean() + 1.0                  # th_G,true ~ 1
    xA = thA * z
    yA = (thA * scaled(zd, bt)).sum(1)
    xB = theta0 * z
    xB[:, 2] = (y_i - y_i.mean()) / y_i.std() * z[:, 2].std()            # GW timing = real InSAR, W3RA size
    yB = theta0[:, 0] * zd[:, 0] + theta0[:, 1] * zd[:, 1] + bt * aP * xB[:, 2]
    res["T8d"] = {"A_thetaG_true_about_1": synth_case(z, zd, xA, yA, dates, smap_mask, cfg, 1.0, a.seeds, bt),
                  "B_timing_from_real_insar": synth_case(z, zd, xB, yB, dates, smap_mask, cfg, 1.0, a.seeds, bt)}
    res["T8d"]["corr_zdefG_zG"] = corr(zd[:, 2], z[:, 2])

    Path(a.out).write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: res[k] for k in ("T8.0", "T8b")}, indent=1, default=float))


if __name__ == "__main__":
    main()
