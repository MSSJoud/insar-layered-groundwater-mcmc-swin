# CI5 revision computations (GRSL resubmission)

Extra computations requested for the revision of *Physics-Aware Hybrid MCMC and
Swin-Transformer Framework for Grouped Inversion of Groundwater and Shallow
Hydrologic Storage from InSAR Deformation*. The task list is
`outputs/CI5/compute_tasks.md` on the HPC; the filled answers are in
`outputs/CI5/CI5_COMPUTE_RESULTS.md`.

The scripts in `../scripts/` are the submitted ones and are not changed here.
The scripts below either re-read saved outputs of the submitted run or call
the submitted functions with a different input.

| Task | Script | What it does |
|---|---|---|
| T1 | `t1_prior_skill.py` | Prior (theta = 1) vs posterior R2 for regional InSAR, GRACE, SMAP from the saved regional Kalman series |
| T2, T7 | `t2_noise_sweep.py` (+ `pbs/t2_noise_sweep.pbs`) | Synthetic noise sweep, Stage 1 and Stage 1+2, with the submitted noise and with signal-relative noise; adds a theta = 1 baseline and theta R2 |
| T2 | `t2_noise_size.py` | Size of the submitted synthetic noise compared with the clean signal |
| T2 | `t2_rprior_diagnostic.py` | Stage 1 rerun with the MCMC noise prior scaled to the data (diagnostic only) |
| T4 | `t4_build_w3ra_prior_tiles.py` | Rebuilds the W3RA prior tile field (same grid, dates, anomaly and tiles as the submitted run; self-checks against surviving files) in the npz layout that `scripts/validate_groundwater_against_wells.py` reads |
| T3, T4, T5 | `t3_t4_well_variants.py` | Well variants A/B/C and threshold counts, posterior vs W3RA prior on the same 83 series, paired sign test |
| T2b | `t2b_grouped_kalman_synthetic.py` | Synthetic test of the grouped regional Kalman estimator (unchanged code and settings): truth = real smoothed theta x W3RA, synthetic InSAR/GRACE/SMAP with the real operators, dates and gaps, noise k x r x std(signal), 10 seeds per k; checks that the rebuilt operators reproduce the real run (`--demean` also removes the stream means, as for the real data) |
| T2b | `t2b_deep_diagnostic.py` | Noise-free runs that show why DeepLoad stays below 1 at low noise (GRACE is monthly; InSAR sees ShallowLoad and DeepLoad through the same kernel) |
| T8 | `t8_groundwater_scale.py` | Groundwater scaling of the regional run: checks on the saved run (theta, std ratios, correlations, GRACE variance shares), response scale beta for the groundwater deformation predictor (least squares on the prior, std ratio, filter likelihood), reruns of the unchanged filter with each beta, monthly network-mean well proxy, and two synthetic cases with a known beta |
| T8e | `t8e_deramp_consistent_operator.py` | Applies MintPy's reference + quadratic-with-offset deramp (as used for the submitted InSAR cube) to the model's predicted deformation fields, rebuilds the regional InSAR predictor and reruns the unchanged filter; earlier run's reference point and every candidate reference cell; tile-level effect |
| T3-D | `t3d_deseasonalized_approx.py` | Approximate deseasonalized well correlation from the saved best-lag matched pairs |

Results (small JSON/CSV) are in `results/`.

## Inputs on the HPC

The original run was made on a cloud VM that no longer exists; its large files
(InSAR cube on the W3RA grid, tiled posterior npz, Swin checkpoints) are lost.
What these scripts use:

- `/lustre/projects/1049/AID/data/w3ra/W3RA_2010_2024_.nc`: the W3RA file of the
  submitted run (22 x 24 cells, 0.1 deg, daily)
- `/lustre/projects/1049/AID/strato-backup/insar_mcmc/`: backup of the
  submitted run's small outputs (regional Kalman series, run summaries,
  well data and per-well validation outputs)
- T2b only: the months missing in the JPL RL06.3 GRACE mascon record are
  listed in the script; `--grace-file` re-derives them from the mascon file

The `punjab.punjab_inversion` package that `stage1_pure_mcmc.py` and
`stage2_synthetic_residual.py` import is in `../punjab/`.

## Environments

- `t1`, `t2b*`, `t3*`, `t4*`, `t8`: a Python with numpy, pandas, xarray (e.g. `sweets-env`)
- `t2*`: a Python with numpy, scipy and torch (e.g. `ai-factory`)
