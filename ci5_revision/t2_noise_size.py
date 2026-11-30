#!/usr/bin/env python3
"""CI5 revision T2: size of each synthetic noise term vs the clean deformation signal."""
import sys
sys.path.insert(0, "/lustre/projects/1049/AID/strato-backup/insar_mcmc")
sys.path.insert(0, "/lustre/projects/1049/AID/strato-backup")
import numpy as np
import stage1_pure_mcmc as s
from punjab.punjab_inversion.physics import PhysicsConfig

cfg = s.Stage1PureConfig()
z = s.make_synthetic_layers(cfg)
th = s.make_theta_truth(cfg)
for ns in (0.01, 0.02, 0.05):
    zc, yc, yn = s.make_synthetic_observation(z, th, PhysicsConfig(), ns, "punjab", cfg.seed)
    noise = yn - yc
    print(f"noise {ns}: signal std {yc.std():.3e} m | total noise std {noise.std():.3e} m | noise/signal = {noise.std()/yc.std():.1f}x")
