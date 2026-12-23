"""Calibrate the October narrow architecture layer by layer (reservoir_search.calibrate) at a given depth, evaluate
the untrained transport, and write the Snake config keys with the calibration folded in.
Usage (from examples/eprop): python calibrate_narrow.py LAYERS OUT_DIR [TARGET_HZ]"""
import sys, os, json, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "rl", "tools"))
import numpy as np
import reservoir_search as rs
from pathlib import Path
L = int(sys.argv[1]); out = Path(sys.argv[2]); hz = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
out.mkdir(parents=True, exist_ok=True)
fp = out.parent / "frames.npz"
if not fp.exists():
    rates, ys = rs.record_frames(3000)
    np.savez(fp, rates=rates, ys=ys)
d = np.load(fp); rates, ys = d["rates"], d["ys"]
hp = {"toroidal": "local", "local": json.loads(os.environ.get("CAL_LOCAL", "{}")),
      "network": {"layers": [{"to_next": {"sigma_cells": 0.45, "mean_scale": 0.8, "sd_scale": 0.08}} for _ in range(L - 1)] + [{}],
                  "fields": {"conn": {"sigma_cells": 0.45, "mean_scale": 0.48272815041561684, "sd_scale": 0.09654563008312338}},
                  "input": {"mean_scale": 0.07847888080496555, "sd_scale": 0.03923944040248278}}}
t0 = time.time(); lines = []
built = rs.build(hp, "full", L)
with rs.Sim(built, f"calnar{L}", out) as sim:
    rs.calibrate(sim, rates[:1500], hz, log=lambda s: (lines.append(s), print(s, flush=True)))
    res = rs.evaluate(sim, rates[1500:], ys[1500:])
cfg = rs.snake_config(hp, sim.factors, L, "full")
json.dump({"per_pop": res, "factors": {str(k): v for k, v in sim.factors.items()}, "snake_config": cfg,
           "log": lines, "seconds": time.time() - t0}, open(out / "result.json", "w"), indent=1, default=str)
for r in res:
    if r["pop"].endswith("_E") or "field" in r["pop"]:
        print(f'{r["pop"]:14s} decode {r["decode"]:+.3f} input_r2 {r["input_r2"]:.3f} dim {r["dim"]:.1f} hz {r.get("hz", float("nan")):.1f}', flush=True)
