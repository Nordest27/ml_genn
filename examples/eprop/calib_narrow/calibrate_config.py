"""Calibrate a full training config (Snake or arm) layer by layer to a target rate and write the calibrated config.

    python calib_narrow/calibrate_config.py CONFIG.json OUT.json [--hz 20] [--work DIR] [--frames 3000]

The task is read from the config (an "arm" block: the arm's own frames from rl/envs/arm.ArmEnv under smooth random
joint commands; otherwise Snake frames, reservoir_search.record_frames). The untrained network is built from the
config's architecture keys (reservoir_search.build), every layer's excitatory feed-forward input (then the fields')
is rescaled until its E rate is within ~15% of the target (reservoir_search.calibrate), and the factors are folded
into the config's weight scales (reservoir_search.snake_config). Rules, task and everything else are copied
unchanged. A short report (per-population rate, input R2, factors, seconds) goes to OUT's "_meta"."calibration".
Run from examples/eprop.
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EPROP = HERE.parent
sys.path.insert(0, str(EPROP))
sys.path.insert(0, str(EPROP / "rl" / "tools"))
import reservoir_search as rs  # noqa: E402

ARCH_KEYS = ("toroidal", "local", "network", "ei_layers", "hid_e", "hid_i", "fan_in", "inhibitory_reversal")


def arm_frames(arm_cfg, n, seed=0, stride=5):
    """Hand-view frames of the arm under an Ornstein-Uhlenbeck random command (committed movements), one every
    `stride` steps; ys = the target offset seen from the hand (2) for the decode measure."""
    from rl.envs.arm import ArmEnv
    cfg = {k: v for k, v in dict(arm_cfg).items() if k not in ("device", "frame_every", "record_every", "record_dir", "latency_per_layer")}
    cfg["seed"] = seed
    env = ArmEnv(0, (20, 20, 3), **cfg)
    env.reset()
    rng = np.random.default_rng(seed)
    a = np.zeros(env.n_joints)
    rates, ys = [], []
    t = 0
    while len(rates) < n:
        a = 0.95 * a + 0.3 * rng.standard_normal(env.n_joints)
        obs, _, done = env.step(np.clip(a, -1, 1))
        if t % stride == 0:
            rates.append((np.clip(obs, 0.0, 1.0) * rs.INPUT_RATE_SCALE).astype(np.float32).ravel())
            ys.append(np.asarray(getattr(env, "offset", np.zeros(2)), dtype=np.float32).ravel()[:2])
        t += 1
        if done:
            env.reset()
    return np.array(rates), np.array(ys)


def calibrate_config(cfg, hz=20.0, work=None, frames=3000, log=print, backend="cuda", evaluate=True):
    """The calibrated copy of cfg and a report."""
    cfg = copy.deepcopy(cfg)
    layers = int(cfg.get("ei_layers", 1))
    task = "arm" if cfg.get("arm") else "snake"
    work = Path(work or (EPROP / "calib_narrow" / "work"))
    work.mkdir(parents=True, exist_ok=True)
    import hashlib    # the frames depend on the task's settings (e.g. the arm's links), not only on the task
    tag = hashlib.sha1(json.dumps({k: v for k, v in cfg["arm"].items() if k not in ("seed", "record_dir", "record_every")}, sort_keys=True).encode()).hexdigest()[:8] if task == "arm" else ""
    fp = work / f"frames_{task}{('_' + tag) if tag else ''}.npz"
    if fp.exists():
        d = np.load(fp)
        rates, ys = d["rates"], d["ys"]
    else:
        rates, ys = arm_frames(cfg["arm"], frames) if task == "arm" else rs.record_frames(frames)
        np.savez(fp, rates=rates, ys=ys)
    if ys.shape[1] < 7:      # the evaluation's decode targets are Snake's 7 task variables; the arm's 2 are padded
        ys = np.concatenate([ys, np.zeros((len(ys), 7 - ys.shape[1]), ys.dtype)], 1)   # (its decode: not meaningful)
    arch = {k: copy.deepcopy(cfg[k]) for k in ARCH_KEYS if k in cfg}
    arch.pop("ei_layers", None)
    t0, lines = time.time(), []
    cwd = os.getcwd()
    built = rs.build(arch, "full", layers)
    name = f"cal{task}{layers}_{os.getpid()}"
    try:
        with rs.Sim(built, name, work, backend=backend) as sim:
            half = len(rates) // 2
            rs.calibrate(sim, rates[:half], hz, log=lambda s: (lines.append(s.strip()), log(s)))
            if evaluate:
                res = rs.evaluate(sim, rates[half:], ys[half:])
            else:              # rates only (the search needs the factors): one short pass
                counts, _ = sim.run(rates[half:half + 240])
                res = [{"pop": l, "hz": h, "input_r2": float("nan")} for l, h in zip(sim.labels, sim.hz(counts))]
            factors = dict(sim.factors)
    finally:
        os.chdir(cwd)
    cal = rs.snake_config(arch, factors, layers, "full")
    for k in ("network", "toroidal", "local"):
        if k in cal:
            cfg[k] = cal[k]
    report = {"task": task, "target_hz": hz, "backend": backend, "seconds": round(time.time() - t0, 1),
              "factors": {str(k): v for k, v in factors.items()}, "log": lines,
              "per_pop": [{"pop": r["pop"], "hz": round(float(r.get("hz", float("nan"))), 1),
                           "input_r2": round(float(r["input_r2"]), 3)} for r in res
                          if r["pop"].endswith("_E") or "field" in r["pop"]]}
    cfg.setdefault("_meta", {})["calibration"] = report
    return cfg, report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("out")
    p.add_argument("--hz", type=float, default=20.0)
    p.add_argument("--work", default=None)
    p.add_argument("--frames", type=int, default=3000)
    p.add_argument("--backend", default="cuda", help="cuda | single_threaded_cpu")
    p.add_argument("--no-eval", action="store_true", help="skip the representation measures (rates only)")
    a = p.parse_args()
    cfg = json.load(open(a.config))
    out, rep = calibrate_config(cfg, a.hz, a.work, a.frames, backend=a.backend, evaluate=not a.no_eval)
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    for r in rep["per_pop"]:
        print(f"{r['pop']:14s} {r['hz']:6.1f} Hz  input_r2 {r['input_r2']:.3f}")
    print(f"factors {rep['factors']}  ({rep['seconds']} s)")


if __name__ == "__main__":
    main()
