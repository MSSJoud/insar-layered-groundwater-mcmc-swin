#!/usr/bin/env python3
"""CI5 revision T2 diagnostic: does Stage 1 use the data once its noise prior fits the units?

In stage1_pure_mcmc.update_r_from_residuals the observation-noise variance r
is drawn from IG(a0 + n/2, b0 + SSE/2) with a0 = b0 = 1. The deformation is
in metres (signal std ~1.6e-4 m, SSE ~1e-4 m^2 over all pixels and times),
so b0 = 1 m^2 dominates: r ~ 1/(n/2) ~ 6e-4 m^2 (std ~2.4 cm) whatever the
data, the Kalman gain is ~0 and theta never moves away from its random-walk
prior. This script reruns ONLY Stage 1 with b0 scaled to the data
(``--b0``, default 1e-12 m^2, i.e. r is set by the residuals) and nothing
else changed, for the submitted and the relative noise. Diagnostic only; the
submitted code is not modified.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_noise_sweep as t  # noqa: E402

s1 = t.s1
ORIGINAL_UPDATE_R = s1.update_r_from_residuals


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--b0", type=float, default=1e-12)
    p.add_argument("--out-root", default="/lustre/scratch/1049/AID/hydrology/ci5/t2_rprior_diagnostic")
    p.add_argument("--results", default="/lustre/projects/1049/AID/ci5-insar-mcmc-swin/ci5_revision/results/t2_rprior_diagnostic.json")
    a = p.parse_args()

    def update_r(theta_paths, y, z, a0=1.0, b0=a.b0):
        return ORIGINAL_UPDATE_R(theta_paths, y, z, a0=a0, b0=b0)

    s1.update_r_from_residuals = update_r
    plan = {"paper": [0.0, 0.01, 0.05], "relative": [0.05, 0.2, 0.5, 1.0]}
    recs = []
    for mode, levels in plan.items():
        for ns in levels:
            r = t.run_one(mode, ns, Path(a.out_root) / f"b0_{a.b0:g}", do_stage2=False, max_epochs=0)
            r["b0"] = a.b0
            recs.append(r)
    Path(a.results).write_text(json.dumps(recs, indent=2))


if __name__ == "__main__":
    main()
