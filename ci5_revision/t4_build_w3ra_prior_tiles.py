#!/usr/bin/env python3
"""CI5 revision T4: build the W3RA *prior* tile field for the well validation.

The submitted well validation read the tiled Kalman posterior
(``x_tiles`` = theta_smooth * W3RA tile-mean anomaly) from
``stage1_bologna_multisensor_kalman_tiled_results.npz``. That file was lost
with the Strato VM. This script rebuilds the *prior* (theta = 1, i.e. the
W3RA tile-mean anomaly before any assimilation) with the same logic as the
submitted code, and writes it in the same npz layout, so that the unchanged
``scripts/validate_groundwater_against_wells.py`` can be run on it.

Logic copied from the submitted scripts (not changed):
- ``build_bologna_mintpy_w3ra_overlap.py``: W3RA daily on the common
  InSAR/W3RA dates, anomaly = value minus its time mean over those dates.
- ``stage1_bologna_multisensor_kalman_tiled.py``: grouped state
  [S0+Ss, Sd+Sr, Sg], 8x8 tiles with stride 8 (``tile_positions``),
  tile value = nanmean over the tile, tile lon/lat = nanmean of the cell
  centres.

Self-checks against files that survived:
1. The 362 dates come from the submitted regional Kalman CSV.
2. The regional (domain-mean) prior state rebuilt here must equal
   x_k / theta_k from that CSV for each grouped state.
3. Tile centres and IDW weights must equal those written in the submitted
   ``station_series`` files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

W3RA_VARS = ("S0", "Ss", "Sd", "Sg", "Sr")
STATE_NAMES = ("ShallowLoad", "DeepLoad", "Groundwater")
BACKUP = Path("/lustre/projects/1049/AID/strato-backup/insar_mcmc")


def tile_positions(length: int, tile_size: int, stride: int) -> list[int]:
    # Verbatim from stage1_bologna_multisensor_kalman_tiled.py
    pos = list(range(0, max(length - tile_size + 1, 1), stride))
    last = max(length - tile_size, 0)
    if not pos or pos[-1] != last:
        pos.append(last)
    return pos


def load_w3ra_on_dates(path: str, dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    ds = xr.open_dataset(path)
    try:
        lat = ds["lat"].values.astype(np.float32)
        lon = ds["lon"].values.astype(np.float32)
        out = {v: [] for v in W3RA_VARS}
        got = []
        for year in sorted(set(dates.year)):
            tname = f"time_{year}"
            t = pd.DatetimeIndex(pd.to_datetime(ds[tname].values))
            keep = t.isin(dates)
            got.append(t[keep])
            for v in W3RA_VARS:
                out[v].append(ds[f"{v}_EU_{year}"].values[keep].astype(np.float32))
        got = got[0].append(got[1:]) if len(got) > 1 else got[0]
        if not np.array_equal(got.values, dates.values):
            raise ValueError("W3RA dates do not match the submitted InSAR dates")
        cube = {v: np.concatenate(out[v], axis=0) for v in W3RA_VARS}
    finally:
        ds.close()
    return {"lat": lat, "lon": lon, **cube}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--w3ra", default="/lustre/projects/1049/AID/data/w3ra/W3RA_2010_2024_.nc")
    p.add_argument(
        "--regional-csv",
        default=str(BACKUP / "outputs_stage1_bologna_multisensor_kalman_overlap2025_smaprefresh"
                    / "stage1_bologna_multisensor_kalman_timeseries.csv"),
    )
    p.add_argument("--station-series-dir", default=str(BACKUP / "outputs_well_validation" / "station_series"))
    p.add_argument("--out-dir", default="/lustre/scratch/1049/AID/hydrology/ci5/t4_prior")
    p.add_argument("--tile-size", type=int, default=8)
    p.add_argument("--tile-stride", type=int, default=8)
    a = p.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reg = pd.read_csv(a.regional_csv, parse_dates=["time"])
    dates = pd.DatetimeIndex(reg["time"])
    w = load_w3ra_on_dates(a.w3ra, dates)

    # Anomaly over the common dates (build_bologna_mintpy_w3ra_overlap.py)
    anom = {v: w[v] - np.nanmean(w[v], axis=0, keepdims=True) for v in W3RA_VARS}
    # NOTE: xarray .mean("time") skips NaN by default, same as nanmean here.
    grouped = np.stack([anom["S0"] + anom["Ss"], anom["Sd"] + anom["Sr"], anom["Sg"]], axis=1)  # (T,3,H,W)

    # ---- check 2: regional prior state vs submitted run
    checks = {}
    reg_cols = {"ShallowLoad": ("x_shallow", "theta_shallow"),
                "DeepLoad": ("x_deep", "theta_deep"),
                "Groundwater": ("x_groundwater", "theta_groundwater")}
    for k, name in enumerate(STATE_NAMES):
        mine = np.nanmean(grouped[:, k], axis=(1, 2))
        xcol, tcol = reg_cols[name]
        ok = np.abs(reg[tcol].to_numpy()) > 1e-3
        theirs = reg[xcol].to_numpy()[ok] / reg[tcol].to_numpy()[ok]
        diff = np.abs(mine[ok] - theirs)
        checks[f"regional_{name}"] = {
            "n_compared": int(ok.sum()),
            "max_abs_diff": float(diff.max()),
            "rel_max_diff": float(diff.max() / (np.abs(theirs).max() + 1e-12)),
            "corr": float(np.corrcoef(mine[ok], theirs)[0, 1]),
        }

    # ---- tiles (stage1_bologna_multisensor_kalman_tiled.py)
    t_steps, _, h, wd = grouped.shape
    lat2d, lon2d = np.meshgrid(w["lat"], w["lon"], indexing="ij")
    ys = tile_positions(h, a.tile_size, a.tile_stride)
    xs = tile_positions(wd, a.tile_size, a.tile_stride)
    x_tiles = np.zeros((t_steps, 3, len(ys), len(xs)), dtype=np.float32)
    lat_tiles = np.zeros((len(ys), len(xs)), dtype=np.float32)
    lon_tiles = np.zeros_like(lat_tiles)
    for iy, y0 in enumerate(ys):
        for ix, x0 in enumerate(xs):
            sl = (slice(y0, y0 + a.tile_size), slice(x0, x0 + a.tile_size))
            x_tiles[:, :, iy, ix] = np.nanmean(grouped[:, :, sl[0], sl[1]], axis=(2, 3))
            lat_tiles[iy, ix] = float(np.nanmean(lat2d[sl]))
            lon_tiles[iy, ix] = float(np.nanmean(lon2d[sl]))

    # ---- check 3: tile centres + IDW weights vs submitted station_series
    def idw(lon, lat, power=2.0):
        d2 = (lon_tiles - lon) ** 2 + (lat_tiles - lat) ** 2
        wts = 1.0 / np.maximum(d2, 1e-12) ** (power / 2.0)
        return wts / wts.sum()

    max_w_diff, max_c_diff, n_files, skipped = 0.0, 0.0, 0, []
    for f in sorted(Path(a.station_series_dir).glob("*.csv")):
        row = pd.read_csv(f, nrows=1).iloc[0]
        if "interp_weights_json" not in row.index:  # stale file from an older nearest-tile run
            skipped.append(f.name)
            continue
        sub_w = np.array(json.loads(row["interp_weights_json"]))
        max_w_diff = max(max_w_diff, float(np.abs(idw(row["lon"], row["lat"]) - sub_w).max()))
        iy, ix = int(row["tile_y"]), int(row["tile_x"])
        max_c_diff = max(max_c_diff, abs(lon_tiles[iy, ix] - row["tile_lon"]), abs(lat_tiles[iy, ix] - row["tile_lat"]))
        n_files += 1
    checks["station_series"] = {"n_files": n_files, "skipped_stale": skipped, "max_idw_weight_diff": max_w_diff,
                                "max_tile_centre_diff_deg": float(max_c_diff)}

    np.savez_compressed(
        out_dir / "w3ra_prior_tiles.npz",
        time=dates.values.astype("datetime64[us]"),  # us: newer pandas parses the well dates as us; merge_asof needs equal units
        x_tiles=x_tiles,
        lat_tiles=lat_tiles,
        lon_tiles=lon_tiles,
        state_names=np.array(STATE_NAMES),
    )
    info = {
        "what": "W3RA prior (theta=1) tile-mean grouped anomalies, npz layout of the submitted tiled Kalman results",
        "n_times": int(t_steps), "time_start": str(dates[0].date()), "time_end": str(dates[-1].date()),
        "grid": {"h": h, "w": wd}, "tile_y_starts": ys, "tile_x_starts": xs,
        "lat_tiles": lat_tiles.round(4).tolist(), "lon_tiles": lon_tiles.round(4).tolist(),
        "checks": checks,
    }
    (out_dir / "w3ra_prior_tiles_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
