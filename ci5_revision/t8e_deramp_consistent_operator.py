#!/usr/bin/env python3
"""CI5 revision T8e: is theta_G ~ 0.016 a mismatch between data processing and model?

The InSAR cube of the submitted run was built from MintPy's
``timeseries_SET_ERA5_ramp_demErr.h5``: each date was referenced to one pixel
and a quadratic surface WITH an offset was removed (``mintpy.deramp =
quadratic``; mintpy.objects.ramp.deramp re-references the surface to the
reference pixel). For any field f, the mean over the fit area of the deramped
field is then minus the residual of f at the reference pixel: the regional
mean signal is removed before the cube is averaged. The regional Kalman row,
however, predicts the full regional deformation (domain mean of the forward
model). This script applies the same operation (reference + quadratic-with-
offset deramp, MintPy's equations) to the model's predicted deformation fields
on the W3RA grid, rebuilds the regional InSAR predictor, and reruns the
unchanged filter.

The reference pixel of the final run was chosen automatically and is not
recorded. Used: (a) the reference of an earlier MintPy run on the same track
(UTM 33N 233520 E, 4935120 N; recorded in ts_inspect_bkup_3.ipynb), and (b)
every candidate land cell, to show the spread. The fit area is approximated by
the W3RA land cells inside that run's scene extent.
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
import t8_groundwater_scale as t8  # noqa: E402
from t4_build_w3ra_prior_tiles import load_w3ra_on_dates  # noqa: E402

kal = t2b.kal
# earlier MintPy run on the same track (aoi_3_02_bologna): UTM 33N scene extent and reference
SCENE = {"x_first": 116360.0, "y_first": 5011480.0, "width": 3713, "length": 2939, "step": 80.0}
REF_UTM = (233520.0, 4935120.0)


def group_fields(w3ra_path: str, dates: pd.DatetimeIndex):
    w = load_w3ra_on_dates(w3ra_path, dates)
    anom = {v: w[v] - np.nanmean(w[v], axis=0, keepdims=True) for v in ("S0", "Ss", "Sd", "Sg", "Sr")}
    land = np.isfinite(anom["Sg"]).all(axis=0)
    layers = np.nan_to_num(np.stack([anom[v].astype(np.float32) for v in ("S0", "Ss", "Sd", "Sg", "Sr")], 1))
    comp = kal.forward_five_layer_components_numpy(layers, physics=kal.PhysicsConfig(), sg_index=3, load_indices=(0, 1, 2, 4))
    fields = np.stack([comp[:, [0, 1]].sum(1), comp[:, [2, 4]].sum(1), comp[:, 3]], 1).astype(np.float64)  # (T,3,H,W)
    return fields, w["lat"], w["lon"], land


def deramp_regional_mean(fields: np.ndarray, mask: np.ndarray, ref: tuple[int, int], yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
    """MintPy referencing + quadratic deramp (with offset, re-referenced), then mean over the mask.
    fields (T,K,H,W) -> (T,K)."""
    T, K, H, W = fields.shape
    f = fields - fields[:, :, ref[0], ref[1]][:, :, None, None]            # spatial reference
    y, x = yy[mask], xx[mask]
    G = np.stack([y ** 2, x ** 2, y * x, y, x, np.ones_like(y)], 1)
    Gfull = np.stack([yy.ravel() ** 2, xx.ravel() ** 2, yy.ravel() * xx.ravel(), yy.ravel(), xx.ravel(), np.ones(H * W)], 1)
    Gp = np.linalg.pinv(G, rcond=1e-15)
    data = f.reshape(T * K, H * W)
    X = Gp @ data[:, mask.ravel()].T                                        # (6, T*K)
    ramp = (Gfull @ X).T                                                    # (T*K, H*W)
    ramp -= ramp[:, [ref[0] * W + ref[1]]]                                  # mintpy: ramp -= ramp[ref]
    out = (data - ramp)[:, mask.ravel()].mean(1)
    return out.reshape(T, K)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--w3ra", default="/lustre/projects/1049/AID/data/w3ra/W3RA_2010_2024_.nc")
    p.add_argument("--out", default=str(HERE / "results" / "t8e_deramp_consistent_operator.json"))
    a = p.parse_args()
    from pyproj import Transformer

    reg = pd.read_csv(t2b.RUN / "stage1_bologna_multisensor_kalman_timeseries.csv", parse_dates=["time"])
    dates = pd.DatetimeIndex(reg["time"])
    theta0 = reg[list(t2b.THETA_COLS)].to_numpy(dtype=np.float64)
    y_i, y_g, y_s = (reg[c].to_numpy(dtype=np.float64) for c in ("y_insar", "y_grace", "y_smap"))
    cfg = kal.BolognaMultisensorKalmanConfig()
    z, zd = t2b.build_operators(a.w3ra, dates)
    fields, lat, lon, land = group_fields(a.w3ra, dates)
    # check: the undereamped domain mean of these fields is the submitted operator
    chk = float(np.abs(fields.mean(axis=(2, 3)) - zd).max() / np.abs(zd).max())

    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    tr = Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True)
    E, N = tr.transform(lon2d, lat2d)
    inside = ((E >= SCENE["x_first"]) & (E <= SCENE["x_first"] + SCENE["width"] * SCENE["step"])
              & (N <= SCENE["y_first"]) & (N >= SCENE["y_first"] - SCENE["length"] * SCENE["step"]))
    mask = land & inside
    yy, xx = (N - N.mean()) / 1e5, (E - E.mean()) / 1e5                    # 100 km units
    d2 = (E - REF_UTM[0]) ** 2 + (N - REF_UTM[1]) ** 2
    d2[~mask] = np.inf
    ref_a = np.unravel_index(int(np.argmin(d2)), d2.shape)
    ref_latlon = Transformer.from_crs("EPSG:32633", "EPSG:4326", always_xy=True).transform(*REF_UTM)

    def evaluate(ref):
        zdD = deramp_regional_mean(fields, mask, ref, yy, xx)
        prior = zdD.sum(1)
        out = t2b.run_estimator(z, zdD, y_i, y_g, y_s, cfg)
        sc = t8.state_checks(out["theta_smooth"], z, y_i)
        fit = t8.stream_fit(out, y_i, y_g, y_s)
        orig = t2b.run_estimator(z, zd, y_i, y_g, y_s, cfg)
        return {"ref_cell": [int(ref[0]), int(ref[1])], "ref_lat": float(lat[ref[0]]), "ref_lon": float(lon[ref[1]]),
                "prior_std_over_obs_std": float(np.std(prior) / np.std(y_i)), "prior_corr": t8.corr(prior, y_i),
                "operator_slope_per_mm": {k: float(np.dot(z[:, i], zdD[:, i]) / np.dot(z[:, i], z[:, i])) for i, k in enumerate(t8.G)},
                "theta_mean": {k: v["mean"] for k, v in sc["theta"].items()},
                "theta_sd": {k: v["sd"] for k, v in sc["theta"].items()},
                "theta_frac_lt0": {k: v["frac_lt0"] for k, v in sc["theta"].items()},
                "std_x_over_std_z": sc["std_x_over_std_z"], "grace_var_share": sc["grace_var_share"],
                "corr_xG_dobs": sc["corr_xG_dobs"], "corr_xG_zG": sc["corr_xG_zG"],
                "stream_fit": fit, "corr_xG_with_original": t8.corr(out["x_post"][:, 2], orig["x_post"][:, 2])}

    res = {"check_undeamped_operator_relmax": chk, "n_mask_cells": int(mask.sum()), "n_land_cells": int(land.sum()),
           "earlier_run_reference_latlon": [ref_latlon[1], ref_latlon[0]],
           "original": {"prior_std_over_obs_std": float(np.std(zd.sum(1)) / np.std(y_i)), "prior_corr": t8.corr(zd.sum(1), y_i)}}
    res["ref_earlier_run"] = evaluate(ref_a)
    allr = [evaluate((int(i), int(j))) for i, j in zip(*np.where(mask))]
    keys = {"prior_std_over_obs_std": lambda r: r["prior_std_over_obs_std"], "prior_corr": lambda r: r["prior_corr"],
            "theta_G_mean": lambda r: r["theta_mean"]["G"], "theta_D_mean": lambda r: r["theta_mean"]["D"],
            "theta_G_sd": lambda r: r["theta_sd"]["G"],
            "insar_r2": lambda r: r["stream_fit"]["InSAR"]["r2"], "grace_r2": lambda r: r["stream_fit"]["GRACE"]["r2"],
            "smap_r2": lambda r: r["stream_fit"]["SMAP"]["r2"], "gw_grace_share": lambda r: r["grace_var_share"]["G"],
            "corr_xG_with_original": lambda r: r["corr_xG_with_original"]}
    res["all_reference_cells"] = {k: {q: float(np.percentile([f(r) for r in allr], q)) for q in (10, 25, 50, 75, 90)}
                                  for k, f in keys.items()}
    res["all_reference_cells"]["n"] = len(allr)
    # tile level (8x8 tiles, stride 8, as the tiled run): how much of each tile's predicted signal survives
    from t4_build_w3ra_prior_tiles import tile_positions
    T, K, H, W = fields.shape
    f = fields - fields[:, :, ref_a[0], ref_a[1]][:, :, None, None]
    y, x = yy[mask], xx[mask]
    Gm = np.stack([y ** 2, x ** 2, y * x, y, x, np.ones_like(y)], 1)
    Gf = np.stack([yy.ravel() ** 2, xx.ravel() ** 2, yy.ravel() * xx.ravel(), yy.ravel(), xx.ravel(), np.ones(H * W)], 1)
    data = f.reshape(T * K, H * W)
    ramp = (Gf @ (np.linalg.pinv(Gm) @ data[:, mask.ravel()].T)).T
    ramp -= ramp[:, [ref_a[0] * W + ref_a[1]]]
    der = (data - ramp).reshape(T, K, H, W)
    tiles = []
    for iy, y0 in enumerate(tile_positions(H, 8, 8)):
        for ix, x0 in enumerate(tile_positions(W, 8, 8)):
            m = mask[y0:y0 + 8, x0:x0 + 8]
            rec = {"tile": [iy, ix], "cells_in_scene": int(m.sum())}
            if m.sum() >= 5:
                ga = fields[:, 2, y0:y0 + 8, x0:x0 + 8][:, m].mean(1)
                gb = der[:, 2, y0:y0 + 8, x0:x0 + 8][:, m].mean(1)
                rec.update({"gw_std_ratio_deramped_over_full": float(gb.std() / ga.std()), "gw_corr_deramped_full": t8.corr(ga, gb)})
            tiles.append(rec)
    res["tiles_ref_earlier_run"] = tiles
    Path(a.out).write_text(json.dumps(res, indent=2))
    pd.DataFrame([{**{"ref_lat": r["ref_lat"], "ref_lon": r["ref_lon"]}, **{k: f(r) for k, f in keys.items()}} for r in allr]).to_csv(
        Path(a.out).with_suffix(".per_ref.csv"), index=False)
    print(json.dumps({k: res[k] for k in res if k != "all_reference_cells"}, indent=1))
    print(json.dumps(res["all_reference_cells"], indent=1))


if __name__ == "__main__":
    main()
