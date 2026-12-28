# Scale search plan (user 2026-12-28)

Goal: meaningful experiments with equivalent search compute for both rules. Two joint searches (one per rule: ours,
e-prop) over rule + architecture, every candidate evaluated on {Snake, arm reach} x {4L, 8L}; fitness = MEAN of the
four normalised scores (user: mean, not min - big wins count). Motor pools decoder fixed (never a real softmax).
Results must be checked for sense: tasks may not couple, depth may be too much for the arm, the arm may be too easy.

## Steps
1. [doing] Arm at 4L with current rules. Done: arm_nar4_ours (uncalibrated, ~80-100 Hz): pools-learning learns fast
   (level 0.87 @ seg 500 vs hidden-frozen 0.57) -> with learning pools the arm is fairly easy. Calibrated
   (calib_narrow/calibrate_config.py, 20 Hz: L1-L4 21-16 Hz, input scale 0.47 -> 0.175). Now: pools FROZEN pair
   arm4c_pfz (hidden learns) vs arm4c_pfz_hfz (floor): RESULT level 0.84 (seg 100-880, plateau from ~seg 100) vs
   floor ~0.00 -> with pools frozen the arm needs hidden learning. But hidden rates run away to 60-100 Hz under the
   Snake band cost (floor stays 19 Hz): the arm's per-step credit beats spike_cost_det 0.01 (sweep score's rate
   penalty will push the search towards a stronger cost). 4L arm plateaus fast -> 8L is the informative arm case.
2. Arm 8L (calibrated) with pools frozen, + floor. Snake 4L/8L pools frozen + floor with the same rules (calibrate
   nar4/nar8_ours_pools via calibrate_config.py).
3. E-prop base configs for both tasks/depths (nar4_moveoracle_intent_eprop transform: jacobian 0, jacobian_* removed,
   jacobian_source false on motor and fields, no teacher); smoke + floor.
4. Decide the frozen setting for the search (pools frozen or learning) from 1-2: the task must need hidden learning.
5. Code: calibration per candidate on GPU (calibrate_config --backend cuda), a 4-run job in hpo/evolve.py (per-run
   score mode: Snake reward rate / arm_device), normalisation per (task, depth): (score - floor) / (ref - floor),
   fitness = mean. Same genes / budget / seeds for both studies; architecture genes shared, rule genes per rule.
6. Smoke the search (2-3 candidates), check every sub-score makes sense, then launch both studies (1 worker each =
   8 GPU processes; nothing else running).

## Log
- 2026-12-28 18:40 plan written; arm4c pair running; GPU calibration test running.
- 2026-12-28 ~20:00 calibration cost: the 640-765 s was the representation evaluation (rs.evaluate), not the
  calibration: `--no-eval` calibrates in 7 s (4L arm) / 36 s (8L) on CPU -> per-candidate calibration is cheap.
  GPU calibration gives no speedup (765 s vs 641 s with eval). hpo/scale_base.py: config transforms (to_arm,
  to_eprop, freeze_pools, freeze_hidden, calibrate) - reproduces arm_nar4_ours exactly. Stopped arm4c_pfz_hfz
  (flat 0). Launched arm8c_pfz, arm8c_pfz_hfz, snk4c_pfz, snk8c_pfz (calibrated 20 Hz, pools frozen; 8L from
  nar8_ours_pools, factors 0.7-0.8 per layer). arm4c_pfz still running (rate trend).
