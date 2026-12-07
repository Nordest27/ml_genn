"""Multi-cue test (cue 0 good, 1 bad, 2-5 neutral): per cue, in the first and last probe windows, at the last delay
move: frac = M E neurons active (count >= 2); keep = how much of the cue's own pattern right after the cue (phase 1,
minus the mean over cues) survives to the end of the delay (correlation of the cue-specific mean patterns);
dec = one-vs-rest decoding of that cue from M (balanced accuracy, ridge LDA, 5-fold).
usage: mc_analyse.py RUN ..."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); import probe_io  # noqa: E402
import sys, glob, numpy as np
def ovr(X, y, folds=5, lam=1.0):
    n = len(y); idx = np.random.default_rng(0).permutation(n); pred = np.zeros(n, bool)
    for f in range(folds):
        te = idx[f::folds]; tr = np.setdiff1d(idx, te)
        mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-6; Z = (X[tr] - mu) / sd
        w = np.linalg.solve(Z.T @ Z + lam * len(tr) * np.eye(Z.shape[1]), Z.T @ (2 * y[tr] - 1.0))
        pred[te] = (((X[te] - mu) / sd) @ w) > 0
    return 0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean())
for run in sys.argv[1:]:
    run = run.rstrip("/")
    try: P = probe_io.load(glob.glob(f"{run}/outputs/*_probe.npz")[0])
    except IndexError: print(run.split("/")[-1], "no probe"); continue
    labels = [str(l) for l in P["labels"]]; sizes = P["sizes"]
    edges = dict(zip(labels, zip(np.r_[0, np.cumsum(sizes)][:-1], np.cumsum(sizes)))); a0, a1 = edges["L1_E"]
    K = len(P["window_starts"]); print(run.split("/")[-1])
    for k in (0, K - 1):
        Y = P[f"w{k}_y"]; C = P[f"w{k}_counts"].astype(float)[:, a0:a1]
        cue, ph, d = Y[:, 0].astype(int), Y[:, 1].astype(int), int(np.median(Y[:, 2]))
        m1 = np.array([C[(ph == 1) & (cue == c)].mean(0) for c in range(6)]); md = np.array([C[(ph == d) & (cue == c)].mean(0) for c in range(6)])
        s1, sd_ = m1 - m1.mean(0), md - md.mean(0)
        sel = ph == d; row = []
        for c in range(6):
            keep = np.corrcoef(s1[c], sd_[c])[0, 1] if s1[c].std() > 0 and sd_[c].std() > 0 else np.nan
            frac = (C[sel & (cue == c)] >= 2).mean()
            row.append(f"c{c}{'+' if c == 0 else '-' if c == 1 else ' '} frac {frac:.2f} keep {keep:+.2f} dec {ovr(C[sel], (cue[sel] == c).astype(int)):.2f}")
        print(f"  window {k:2d}: " + " | ".join(row))
