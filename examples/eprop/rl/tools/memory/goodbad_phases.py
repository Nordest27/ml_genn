"""Cue decoded from M (ridge LDA, 5-fold) at every phase of the trial, in a probe window (default: the last), plus
M's mean E count and the fraction of M's E neurons active (count >= 2). usage: goodbad_phases.py [--first] RUN ..."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); import probe_io  # noqa: E402
import sys, glob, numpy as np
def decode(X, y, folds=5, lam=1.0):
    n = len(y); idx = np.random.default_rng(0).permutation(n); ok = 0
    for f in range(folds):
        te = idx[f::folds]; tr = np.setdiff1d(idx, te)
        mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-6; Z = (X[tr] - mu) / sd
        w = np.linalg.solve(Z.T @ Z + lam * len(tr) * np.eye(Z.shape[1]), Z.T @ (2 * y[tr] - 1.0))
        ok += (((((X[te] - mu) / sd) @ w) > 0) == y[te]).sum()
    return ok / n
args = sys.argv[1:]; first = "--first" in args; args = [a for a in args if a != "--first"]
for run in args:
    run = run.rstrip("/")
    P = probe_io.load(glob.glob(f"{run}/outputs/*_probe.npz")[0]); labels = [str(l) for l in P["labels"]]; sizes = P["sizes"]
    edges = dict(zip(labels, zip(np.r_[0, np.cumsum(sizes)][:-1], np.cumsum(sizes)))); a0, a1 = edges["L1_E"]
    k = 0 if first else len(P["window_starts"]) - 1
    Y = P[f"w{k}_y"]; C = P[f"w{k}_counts"].astype(float)[:, a0:a1]; cue = Y[:, 0].astype(int); ph = Y[:, 1].astype(int)
    out = []
    for p in range(10):
        s = ph == p
        if s.sum() < 30 or len(set(cue[s])) < 2: continue
        out.append(f"{decode(C[s], cue[s]):.2f}/{(C[s] >= 2).mean():.2f}")
    print(f"{run.split('/')[-1]:22s} decode/frac-active by phase 0..9: " + " ".join(out))
