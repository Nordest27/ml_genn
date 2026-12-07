"""Which neurons have their credit relevance gate open? Reads outputs/<csv_prefix>(<rep>)_relevance.npz (written by
run.py every 10 episodes when a population has hidden_rule.relevance).

    python rl/tools/relevance_view.py outputs/experiment_mem(1)_relevance.npz [--last 50] [--top 20]

Per population: over the last `--last` snapshots, the mean gate, the fraction of neurons open (> 0.5), how many
neurons are open in most snapshots / never, neurons whose V is NaN, and the `--top` most often open neurons with their
open frequency, mean z and placebo level; the open rate the placebo would have under the same
rule (chance); then the open fraction over the run (10 bins)."""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--last", type=int, default=50)
ap.add_argument("--top", type=int, default=20)
ap.add_argument("--k", type=float, default=4.0, help="relevance_k of the run (for the placebo comparison)")
a = ap.parse_args()

f = np.load(a.path)
pops = sorted({k.split("__")[0] for k in f.files})
for lab in pops:
    ep, gate, z, zp, vf = (f[f"{lab}__{k}"] for k in ("ep", "gate", "z", "zp", "v_finite"))
    # the placebo's own openings under the same rule (z_placebo > K * its running mean): what chance looks like
    zpi = f[f"{lab}__fp"] ** 2 / np.maximum(f[f"{lab}__vp"], 1e-12) if f"{lab}__fp" in f.files else None
    n_snap, n = gate.shape
    s = slice(max(0, n_snap - a.last), n_snap)
    g = gate[s]
    finite = np.isfinite(g)
    opened = np.where(finite, g > 0.5, False)
    freq = opened.mean(0)                                   # per neuron: fraction of snapshots open
    print(f"== {lab}: {n} neurons, {n_snap} snapshots (episodes {int(ep[0])}..{int(ep[-1])}); last {g.shape[0]}:")
    print(f"   mean gate {np.nanmean(np.where(finite, g, np.nan)):.3f}   open now {opened[-1].mean():.3f}   "
          f"open in >50% of snapshots: {int((freq > 0.5).sum())}   never open: {int((freq == 0).sum())}   "
          f"NaN gates now {int((~finite[-1]).sum())}   NaN V now {int((~vf[-1]).sum())} "
          f"(ever {int((~vf).any(0).sum())})")
    order = np.argsort(-freq)[:a.top]
    zl, zpl = z[s], zp[s]
    if zpi is not None:
        K = a.k
        real = (z[s] > K * zp[s]); plc = (zpi[s] > K * zp[s])
        print(f"   vs placebo (z > {K:g} x placebo mean): open real {real.mean():.3f}, placebo {plc.mean():.3f};   open in "
              f">50% of snapshots: real {int((real.mean(0) > 0.5).sum())}, placebo {int((plc.mean(0) > 0.5).sum())}")
    print("   most often open: neuron  open-freq  mean gate  median z  mean placebo z")
    for i in order:
        if freq[i] == 0:
            break
        print(f"   {i:6d}  {freq[i]:9.2f}  {np.nanmean(g[:, i]):9.3f}  {np.nanmedian(zl[:, i]):8.3g}  {np.nanmean(zpl[:, i]):10.3g}")
    bins = np.array_split(np.arange(n_snap), min(10, n_snap))
    traj = [np.where(np.isfinite(gate[b]), gate[b] > 0.5, False).mean() for b in bins]
    print("   open fraction over the run: " + " ".join(f"{t:.2f}" for t in traj))
