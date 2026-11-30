#!/usr/bin/env python3
"""CI5 revision T2 (+T7 synthetic part): noise sweep for Stage 1 and Stage 1+2.

Runs the ORIGINAL functions, unchanged:
  insar_mcmc.stage1_pure_mcmc.run_synthetic_stage1      (Stage 1, Gibbs/FFBS MCMC)
  insar_mcmc.stage2_synthetic_residual.run_stage2        (Stage 1 + Swin3D residual)
(``strato-backup/insar_mcmc`` is byte-identical to this repo's ``scripts/``; it is
used because it also provides the ``punjab.punjab_inversion`` package that both
scripts import and that is not in this repo.)

Settings of the paper's clean benchmark (summary in
strato-backup/insar_mcmc/outputs_stage1_pure): seed 42, 24 time steps, 12x12
grid, 40 Gibbs iterations, 15 burn-in. Stage 2 uses its script defaults
(tile 8, stride 8, window 6, max 20 epochs, patience 5, chronological
65/20/15 split of the windows); it is trained once per noise level.

Noise modes
  paper     the submitted 'punjab' noise: white N(0,1)*0.4*ns*std(signal)
            + spatially correlated field * ns  (ABSOLUTE, metres)
            + seasonal 0.6*ns*sin(2 pi t/12)    (ABSOLUTE, metres)
  relative  same three terms and the same weights, but every term scaled
            by std(signal): white 0.4*ns*sd, correlated 1.0*ns*sd,
            seasonal 0.6*ns*sd
  relcorr15 'relative', with the correlated term's length scale set to
            ~15 km (gaussian sigma 1.5 px large / 1.0 px small; dx = 10 km)
            instead of 100 km / 40 km  (T7)

Extra columns besides the requested R2 values:
  baseline_theta1  R2 of theta = 1 everywhere (no inversion; the prior layers
                   alone), on the same samples
  theta_r2         R2 of the recovered theta against theta_true
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

BACKUP = "/lustre/projects/1049/AID/strato-backup"
sys.path.insert(0, BACKUP)

import insar_mcmc.stage1_pure_mcmc as s1  # noqa: E402
import insar_mcmc.stage2_synthetic_residual as s2  # noqa: E402
from punjab.punjab_inversion.metrics import r2_score_np  # noqa: E402

LOAD = [0, 1, 2, 4]
SG = 3
ORIGINAL_OBS = s1.make_synthetic_observation


def relative_observation(corr_sigma: tuple[float, float]):
    def make_obs(z_layers, theta_true, physics, noise_scale, noise_mode, seed):
        z_components = s1.forward_five_layer_components_numpy(z_layers, physics=physics)
        y_clean = np.einsum("tkhw,tkhw->thw", z_components, theta_true).astype(np.float32)
        if noise_scale <= 0.0:
            return z_components, y_clean, y_clean.copy()
        rng = np.random.default_rng(seed + 101)
        sd = max(float(np.std(y_clean)), 1e-12)
        white = rng.normal(size=y_clean.shape).astype(np.float32) * (0.40 * noise_scale * sd)
        corr = np.stack([s1.make_spatial_pattern(rng, y_clean.shape[1], y_clean.shape[2],
                                                 sigma_large=corr_sigma[0], sigma_small=corr_sigma[1])
                         for _ in range(y_clean.shape[0])]).astype(np.float32) * (1.0 * noise_scale * sd)
        t = np.arange(y_clean.shape[0], dtype=np.float32)
        seasonal = (0.6 * noise_scale * sd * np.sin(2 * np.pi * t / 12.0))[:, None, None].astype(np.float32)
        return z_components, y_clean, (y_clean + white + corr + seasonal).astype(np.float32)
    return make_obs


MODES = {
    "paper": None,
    "relative": relative_observation((10.0, 4.0)),
    "relcorr15": relative_observation((1.5, 1.0)),
}


def set_mode(mode: str) -> None:
    fn = MODES[mode] or ORIGINAL_OBS
    s1.make_synthetic_observation = fn
    s2.make_synthetic_observation = fn


def noise_to_signal(mode: str, ns: float, cfg) -> float:
    set_mode(mode)
    z = s1.make_synthetic_layers(cfg)
    th = s1.make_theta_truth(cfg)
    _, yc, yn = s1.make_synthetic_observation(z, th, s1.PhysicsConfig(), ns, "punjab", cfg.seed)
    return float(np.std(yn - yc) / np.std(yc))


def theta1_baseline_full(cfg) -> dict:
    z = s1.make_synthetic_layers(cfg)
    x_true = s1.make_theta_truth(cfg) * z
    return {"Sg": float(r2_score_np(x_true[:, SG], z[:, SG])),
            "Load": float(r2_score_np(x_true[:, LOAD].sum(1), z[:, LOAD].sum(1)))}


def theta1_baseline_test(cfg2) -> dict:
    """theta=1 on exactly the Stage-2 held-out samples (same split code)."""
    c1 = s1.Stage1PureConfig(seed=cfg2.seed, time_steps=cfg2.time_steps, height=cfg2.height, width=cfg2.width)
    z = s1.make_synthetic_layers(c1)
    x_true = s1.make_theta_truth(c1) * z
    ds = s2.Stage2SyntheticDataset(y_obs=np.zeros(z[:, 0].shape, np.float32), x_prior=z, x_true=x_true,
                                   window_size=cfg2.window_size, tile_size=cfg2.tile_size, tile_stride=cfg2.tile_stride)
    n = len(ds)
    n_tr, n_va = max(1, int(cfg2.train_fraction * n)), max(1, int(cfg2.val_fraction * n))
    test = list(range(n))[n_tr + n_va:]
    xt, xp = [], []
    for i in test:
        e, y0, x0 = ds.samples[i]
        sl = (slice(y0, y0 + cfg2.tile_size), slice(x0, x0 + cfg2.tile_size))
        xt.append(x_true[e][:, sl[0], sl[1]].reshape(5, -1))
        xp.append(z[e][:, sl[0], sl[1]].reshape(5, -1))
    xt, xp = np.concatenate(xt, 1), np.concatenate(xp, 1)
    return {"Sg": float(r2_score_np(xt[SG], xp[SG])),
            "Load": float(r2_score_np(xt[LOAD].sum(0), xp[LOAD].sum(0))),
            "test_end_times": sorted({ds.samples[i][0] for i in test}), "n_test_samples": len(test)}


def run_one(mode: str, ns: float, out_root: Path, do_stage2: bool, max_epochs: int) -> dict:
    tag = f"{mode}_ns{ns:g}"
    out = out_root / tag
    cfg = s1.Stage1PureConfig(output_dir=str(out / "stage1"), seed=42, time_steps=24, height=12, width=12,
                              noise_scale=ns, noise_mode="punjab", n_iter=40, burn=15)
    rec = {"mode": mode, "noise_scale": ns, "noise_std_over_signal_std": noise_to_signal(mode, ns, cfg)}

    set_mode(mode)
    t0 = time.time()
    summ = s1.run_synthetic_stage1(cfg)
    rec["stage1_full_period"] = {
        "Sg_r2": summ["state_metrics"]["Sg"]["r2"],
        "Load_r2": summ["derived_state_metrics"]["Load_total"]["r2"],
        "TWS_r2": summ["derived_state_metrics"]["TWS"]["r2"],
        "theta_r2_Sg": summ["theta_metrics"]["Sg"]["r2"],
        "theta_r2_mean5": float(np.mean([summ["theta_metrics"][k]["r2"] for k in s1.LAYER_NAMES])),
        "baseline_theta1": theta1_baseline_full(cfg),
        "seconds": round(time.time() - t0, 1),
    }

    if do_stage2:
        set_mode(mode)
        cfg2 = s2.Stage2SyntheticConfig(output_dir=str(out / "stage12"), seed=42, device="cpu", time_steps=24,
                                        height=12, width=12, noise_scale=ns, noise_mode="punjab",
                                        stage1_n_iter=40, stage1_burn=15, max_epochs=max_epochs)
        t0 = time.time()
        summ2 = s2.run_stage2(cfg2)
        tm = summ2["test_metrics"]
        rec["heldout_test_windows"] = {
            "n_samples": summ2["n_samples"],
            "stage1": {"Sg_r2": tm["Sg_prior_r2"], "Load_r2": tm["Load_total_prior_r2"]},
            "stage12": {"Sg_r2": tm["Sg_final_r2"], "Load_r2": tm["Load_total_final_r2"]},
            "baseline_theta1": theta1_baseline_test(cfg2),
            "epochs_run": len(json.loads((out / "stage12" / "stage2_residual_history.json").read_text())),
            "seconds": round(time.time() - t0, 1),
        }
    (out / "record.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "record.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec), flush=True)
    return rec


PLAN = {
    "paper": [0.0, 0.01, 0.02, 0.05],
    "relative": [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
    "relcorr15": [0.05, 0.5, 1.0],
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-root", default="/lustre/scratch/1049/AID/hydrology/ci5/t2_noise_sweep")
    p.add_argument("--modes", default="paper,relative,relcorr15")
    p.add_argument("--no-stage2", action="store_true")
    p.add_argument("--max-epochs", type=int, default=20)
    p.add_argument("--results", default="/lustre/projects/1049/AID/ci5-insar-mcmc-swin/ci5_revision/results/t2_noise_sweep.json")
    a = p.parse_args()
    out_root = Path(a.out_root)
    recs = []
    for mode in a.modes.split(","):
        for ns in PLAN[mode]:
            recs.append(run_one(mode, ns, out_root, not a.no_stage2, a.max_epochs))
    Path(a.results).parent.mkdir(parents=True, exist_ok=True)
    Path(a.results).write_text(json.dumps(recs, indent=2))


if __name__ == "__main__":
    main()
