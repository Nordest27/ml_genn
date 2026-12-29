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
- 2026-12-28 18:45 calibration cost: the 640-765 s was the representation evaluation (rs.evaluate), not the
  calibration: `--no-eval` calibrates in 7 s (4L arm) / 36 s (8L) on CPU -> per-candidate calibration is cheap.
  GPU calibration gives no speedup (765 s vs 641 s with eval). hpo/scale_base.py: config transforms (to_arm,
  to_eprop, freeze_pools, freeze_hidden, calibrate) - reproduces arm_nar4_ours exactly. Stopped arm4c_pfz_hfz
  (flat 0). Launched arm8c_pfz, arm8c_pfz_hfz, snk4c_pfz, snk8c_pfz (calibrated 20 Hz, pools frozen; 8L from
  nar8_ours_pools, factors 0.7-0.8 per layer). arm4c_pfz still running (rate trend).
- 2026-12-28 19:20 BASES (calibrated 20 Hz, pools frozen, seed arch; stopped to free the GPU):
  arm 4L level 0.67 -> 0.90 by 5.2M (rates 60-100 Hz), floor 0.00; arm 8L 0.09-0.14 by 0.56M (rates ~100 Hz, no
  clear rise), floor 0.00 -> depth is hard for the arm. Snake 4L pools frozen 2.60 @1M, 3.19 @1.3M (rising); 8L -0.31
  @0.5M; floor (4L, hidden frozen) -0.80/-0.88. Snake "score" = game total reward (a death = -1).
  CODE (evolve.py MultiJob + multi_config + calibrated cache; studies.py scale_ours / scale_eprop / *_smoke):
  smokes ok end to end (0.2M/0.15M runs: ours +0.061, e-prop -0.088). Search settings: screen Snake 2M / arm 1.5M
  (1 seed), top 3 screens -> 2 seeds full Snake 8M / arm 4M; max_candidates 24 per study (equal compute), batches
  of 6, 2 seeds genomes (4L reference transport 0.45; the user's 8L wider transport 0.745 + p_global 0.01). Normalised
  n = (raw - floor) / (ref - floor), Snake ref 10, arm ref level 1; rate penalty 0.05 per doubling above 30 Hz on all
  four runs. Speeds (7 GPU runs): 8L ~16k steps/min -> screen ~2 h, full ~8 h; estimate 4-5 days per study.
  Shared genes: calib_hz, widths, local sigma/p_max/p_global/inhibition/input sigma, transport sigma/p_global,
  fields sigma, lr, eps, trace_lambda, log_syn_sigma, spike_cost_det, c_reg; ours + relay channels; e-prop +
  feedback type (symmetric/random). LAUNCHING both studies now (1 worker each = 8 GPU runs), roots hpo/evolve (ours) and hpo/evolve_eprop (one search per root: lock),
  logs hpo/scale_{ours,eprop}.log. Watch each screen's 4 sub-scores for sense (does a8 ever leave the floor?).
- 2026-12-28 19:27 check: both searches on g0000 screen (8 runs); 8L runs at ~0.18M, 4L ~0.45M. My base runs all stopped; no other runs of mine.
- 2026-12-28 19:35 STOPPED both searches (user). User: with pools frozen e-prop cannot do anything (cf. motor-frozen Snake: e-prop -0.88) -> pools frozen is unfair to e-prop; the search must let the pools learn. Hourly cron removed.
- 2026-12-28 19:50 REDESIGN (user): (1) motor pools LEARN in the search (pools frozen = e-prop cannot learn at all);
  pool lr is a gene (headless.motor_optimiser.lr, 1e-6..3e-4, seed 1e-5). The arm stays informative with learning
  pools: levels above the 0.75 knee are much harder, so 0.57 (hidden frozen) vs 0.87 is a big gap (user); arm score
  stays the plain level, normalised above the floor. (2) arm latency_per_layer 1.0 (scale_base.to_arm; user: the
  minimum, so a perfect network of any depth can do a perfect job) - the earlier arm runs had NONE, so the 8L arm
  ~0.1 was partly a time-limit handicap. (3) floors per stage (MultiJob: floor {"screen", "full"}), since with
  learning pools the floor itself learns. Running (configs scale_2026-12-28/pl_*): floors pl_{s4,s8,a4,a8}_floor
  (seed genome, hidden frozen, pools learning, full budgets; floor read at the screen and full points), refs
  pl_a8_ours / pl_a8_eprop (8L arm, seed genome, everything learning). Floors are measured with ours' config only
  (hidden frozen, so the rules differ only in source flags of the motor/field rules).
- 2026-12-28 21:15 FLOORS with learning pools + latency (seed genome, calibrated 20 Hz, 1 seed; CSVs are "(0)"):
  arm 4L floor (hidden frozen) level 0.13 -> 0.85 by 4M; arm 8L floor 0.19 -> 0.79 by 2M (rates stay ~18-20 Hz).
  8L arm with hidden learning is WORSE than its floor: ours 0.24 -> 0.58 -> 0.53 (rates 50-90 Hz), e-prop 0.04 ->
  0.34 -> 0.16 (rates 160-190 Hz). => with learning pools, the arm is a reservoir task: a calibrated random reservoir
  + learning pools solves it, and hidden learning (as now) only damages it, mostly through rate runaway (the band
  cost does not hold rates on the arm). Snake differs: 4L floor 0.56 / 0.87 / 1.04 / 1.74 at 0.5 / 1 / 2 / 4M (vs ~6
  @4M with hidden learning, nar4_ours_pools) -> Snake needs hidden learning; 8L floor -0.27 / -0.21 at 0.5 / 1M.
  NOT launching: the arm in this form would score how little hidden learning damages a reservoir. Asked the user.
- 2026-12-29 00:40 user: the arm damage looks like a learning-rate issue. Running pl_a8_{ours,eprop}_lr{3e6,1e6} (hidden lr 3e-6 / 1e-6, pools 1e-5, else = pl_a8_* refs, 4M). Snake floors ~done: s4 1.04 @2M / ~1.9 @8M, s8 0.13 @2M / ~0.3 @8M; arm floors a4 0.54 @1.5M / 0.84 @4M, a8 0.79 / 0.78.
- 2026-12-29 00:55 WRIST ARM (user: a harder arm; shoulder, elbow, wrist; equal links 0.3 x 3, reach 0.9; wrist range
  = elbow range +-2.6): ArmEnv l3 / wrist_limit (3-link inverse kinematics: a 180-step grid over the hand link's
  orientation, same on the device), device arm generalised to n joints (6 pools, wrist drawn with the elbow in the
  hand view / image), envs.num_actions 6, calibration frames keyed on the arm block; tests: 14/14 (3 new wrist
  host-vs-device). Optimal (bang-bang to the IK pose) reaches every target at level 1.0 on both arms (wrist 20,
  two-link 17 per 1500 steps): a perfect network can do a perfect job. GIFs outputs/wrist_gifs/. Bar for "hard
  enough": wrist floor (hidden frozen, pools learning) <= ~0.5 at 4M, and some hidden learning clearly above it.
  Running: wr_a4_floor, wr_a8_floor (configs scale_2026-12-29) + the 4 lower-lr 8L runs on the old arm.
- 2026-12-29 01:10 lower hidden lr on the OLD 8L arm (1 seed, level @0.5M / 1M): floor 0.31 / 0.65; ours 1e-5
  0.47 / 0.59, 3e-6 0.49, 1e-6 0.80 (30 Hz); e-prop 1e-5 0.06 / 0.20 (181 Hz), 3e-6 0.44 / 0.54, 1e-6 0.52 / 0.66
  (38 Hz) -> the arm damage was the lr (user). Stopped the 3e-6 runs. Wrist floors climb like the old ones so far
  (4L 0.27 @0.5M; 8L 0.30 @0.25M). User: harder via the TASK, not the input ("tasks that actually require hidden
  learning, not just image decomposition") -> JOINT MOMENTUM (62ae709): v <- m v + (1 - m) speed a, limit room
  2 m / (1 - m) per target; the deadline-synchronised controller (rl/tools/arm_sync_ctrl.py) reaches every target at
  level 1 (m 0.9 / 0.95, both arms). Running: wr_a8_floor_m90, wr_a8_ours_lr1e-06_m90 (wrist + m 0.9, 8L).
- 2026-12-29 03:25 8L arm, 4M (1 seed): old arm ours 1e-6 0.80 @0.5M -> 0.38 @4M, COLLAPSE by top-layer drift (V
  L2 +0.07 -> L8 +0.75, vloss L8 0.46, Hz L1 29 -> L8 79; same pattern as the 8L Snake eps30 collapse); e-prop 1e-6
  0.77 -> 0.67 (80 Hz); floor 0.78. Wrist floor 0.60 @4M (4L 0.60) - harder, room above. Wrist + momentum 0.9:
  floor 0.68 @3M, ours 1e-6 0.63 @3M (dip 0.48 @1.5M, 19 Hz). User: try hidden lr 3e-7 -> running
  wr_a8_ours_lr3e-07_m90, + wr_a8_eprop_lr1e-06_m90 (fair pair). If 3e-7 only delays it: find the top-layer push.
- 2026-12-29 ~04:40 basic cause of the late arm losses: RATE RUNAWAY (ours old arm: L5-L8 35 -> 78 Hz while the
  level falls; e-prop all layers 20 -> 88 Hz; runs that hold keep 15-30 Hz). spike_cost_det is a gene (now up to
  0.3) and the fitness has the rate penalty -> left to the search. Study update: arm = wrist + momentum 0.9 (multi
  wrist/momentum), per-stage floors (Snake 4L 1.04 / 1.9, 8L 0.13 / 0.3; arm 8L 0.62 / 0.70; 4L measuring), hidden
  lr gene 1e-7..1e-4, 3 seed genomes (4L ref lr 1e-5, same lr 1e-6, 8L wide), normalised scores clipped at -1
  (n_min; the 8L arm's high floor otherwise amplifies a failure ~2.6x and swamps the mean), failed run = -1.
  Smokes on the new arm ok (both rules). Launch when wr_a4_floor_m90 gives the 4L floor.
- 2026-12-29 04:15 4L floor (wrist + momentum, hidden frozen): 0.40 @1.5M, 0.68 @4M. Ours 3e-7 8L: 0.70 @1.5M (floor
  0.62), 26 Hz; e-prop 1e-6 8L 0.47 @2M (72 Hz). LAUNCHED both searches (scale_ours root hpo/evolve, scale_eprop root
  hpo/evolve_eprop; old pools-frozen records moved to *_pfz_20261228). 1 worker each = 8 runs; my two diagnostic
  8L runs (ours 3e-7, e-prop 1e-6) finish on their own (4M).
