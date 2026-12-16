"""Check that what a config claims to freeze really stays frozen.

Runs each config briefly with dump_weights (every connection's weights and sparse indices at the start and the end of
training) and compares the two dumps:
  - every connection into a hidden layer whose optimiser has lr 0 ("network.layers[k].optimiser.lr": 0) is bitwise
    unchanged, and so is every connection into the motor sheet (policy_field) when headless.motor_optimiser.lr is 0;
  - the connectivity (sparse pre / post indices) of every connection is unchanged;
  - at least one connection into a plastic hidden layer did change (the run was long enough to tell).
Also reports the per-pool bias of headless pool_homeo (a homeostatic bias current per motor pool, not a weight).

Usage (from examples/eprop):
    python rl/tools/freeze_check.py CONFIG.json [CONFIG.json ...] [--steps 30000] [--report out.txt]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

EPROP = Path(__file__).resolve().parents[2]          # examples/eprop


def frozen_targets(cfg):
    """(frozen target-label prefixes, plastic hidden-layer prefixes) claimed by a config."""
    layers = (cfg.get("network") or {}).get("layers") or []
    frozen, plastic = [], []
    for k, layer in enumerate(layers):
        lr = ((layer or {}).get("optimiser") or {}).get("lr")
        (frozen if lr == 0.0 else plastic).append(f"L{k + 1}_")
    hl = cfg.get("headless") or {}
    if hl and (hl.get("motor_optimiser") or {}).get("lr") == 0.0:
        frozen.append("policy_field")
    return frozen, plastic


def compare(start, end, frozen, plastic):
    """Compare two dump_weights npz dicts. Returns (ok, lines)."""
    lines, ok, plastic_moved = [], True, False
    for name, src, tgt, _thr in start["meta"]:
        a, b = start[name], end[name]
        conn_same = all(np.array_equal(start[name + s], end[name + s])
                        for s in ("__pre", "__post") if name + s in start.files)
        if not conn_same:
            ok = False
            lines.append(f"  FAIL connectivity changed: {name} ({src} -> {tgt})")
        if a.shape != b.shape:
            ok = False
            lines.append(f"  FAIL weight count changed: {name} ({src} -> {tgt}) {a.shape} -> {b.shape}")
            continue
        diff = float(np.max(np.abs(a - b))) if a.size else 0.0
        is_forward = not any(t in name for t in ("feedback", "tde_transpo", "JacFb", "pool_relay"))
        if is_forward and any(str(tgt).startswith(p) for p in frozen):
            if diff != 0.0:
                ok = False
                lines.append(f"  FAIL frozen weights moved: {name} ({src} -> {tgt}) max |dw| {diff:.3g}")
            else:
                lines.append(f"  ok   frozen {name} ({src} -> {tgt}), {a.size} synapses unchanged")
        elif is_forward and any(str(tgt).startswith(p) for p in plastic) and diff > 0.0:
            plastic_moved = True
    if plastic and not plastic_moved:
        ok = False
        lines.append("  FAIL no plastic hidden connection changed (run too short to tell?)")
    return ok, lines


def run_one(path, steps, keep):
    cfg = json.loads(Path(path).read_text())
    name = "fzc_" + Path(path).stem
    run_cfg = {**cfg, "csv_prefix": name, "max_timesteps": steps, "min_episodes": 0, "dump_weights": True,
               "visualize": False, "monitor": False,
               "_meta": {**(cfg.get("_meta") or {}), "local_config": False}}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(run_cfg, f)
    log = EPROP / "outputs" / f"{name}_freeze_check.log"
    with open(log, "w") as out:
        rc = subprocess.run([sys.executable, "-u", "rl/run_headless.py"], cwd=EPROP, stdout=out, stderr=subprocess.STDOUT,
                            env={**os.environ, "RL_CONFIG": f.name}).returncode
    os.unlink(f.name)
    rep = run_cfg.get("repetition", 5)
    s_path = EPROP / "outputs" / f"{name}({rep})_weights_start.npz"
    e_path = EPROP / "outputs" / f"{name}({rep})_weights_end.npz"
    if rc != 0 or not (s_path.exists() and e_path.exists()):
        return False, [f"  FAIL run did not finish (exit {rc}; log {log})"]
    frozen, plastic = frozen_targets(cfg)
    start, end = np.load(s_path, allow_pickle=True), np.load(e_path, allow_pickle=True)
    ok, lines = compare(start, end, frozen, plastic)
    hl = cfg.get("headless") or {}
    if float(hl.get("pool_homeo", 0.0)) > 0:
        lines.append(f"  note pool_homeo {hl['pool_homeo']}: one bias current per motor pool still adapts "
                     "(homeostatic balance of the actions, not a synaptic weight)")
    lines.insert(0, f"  claimed frozen: {frozen or 'nothing'}; plastic hidden: {plastic or 'none'}")
    if not keep:
        for p in (s_path, e_path):
            p.unlink()
    return ok, lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--report", default=None)
    ap.add_argument("--keep", action="store_true", help="keep the weight dumps")
    args = ap.parse_args()
    all_ok, out = True, []
    for c in args.configs:
        ok, lines = run_one(c, args.steps, args.keep)
        all_ok &= ok
        block = [f"{'PASS' if ok else 'FAIL'} {Path(c).stem}"] + lines
        print("\n".join(block), flush=True)
        out += block
    if args.report:
        Path(args.report).write_text("\n".join(out) + "\n")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
