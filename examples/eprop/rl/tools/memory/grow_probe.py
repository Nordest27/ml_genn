"""Curriculum run probes: per window, at the judged (go) moves: delay, accuracy, P(a=1), cue decoded (5-fold CV,
ridge LDA) from M (L1) counts and from the stream (L2) counts. usage: grow_probe.py <run dir>"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); import probe_io  # noqa: E402
import sys, glob, numpy as np
run = sys.argv[1].rstrip("/")
P = probe_io.load(glob.glob(f"{run}/outputs/*_probe.npz")[0]); K = len(P["window_starts"])
sizes, labels = P["sizes"], [str(l) for l in P["labels"]]
edges = dict(zip(labels, zip(np.r_[0, np.cumsum(sizes)][:-1], np.cumsum(sizes))))
M = slice(edges["L1_E"][0], edges["L1_I"][1]); S = slice(edges["L2_E"][0], edges["L2_I"][1])
def decode(X, y, folds=5, lam=1.0):
    n = len(y); idx = np.random.default_rng(0).permutation(n); ok = 0
    for f in range(folds):
        te = idx[f::folds]; tr = np.setdiff1d(idx, te)
        mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-6; Z = (X[tr] - mu) / sd
        w = np.linalg.solve(Z.T @ Z + lam * len(tr) * np.eye(Z.shape[1]), Z.T @ (2 * y[tr] - 1.0))
        ok += (((((X[te] - mu) / sd) @ w) > 0) == y[te]).sum()
    return ok / n
print(" k  delay  n_go  acc   P(a=1)  M decode  stream decode")
for k in range(K):
    Y = P[f"w{k}_y"]; go = Y[:, 3] > 0.5
    if go.sum() < 20: continue
    C = P[f"w{k}_counts"].astype(float)[go]; cue = (Y[go, 0] > 0.5).astype(int); a = P[f"w{k}_action"][go].astype(int)
    print(f"{k:2d}  {int(np.median(Y[go, 2])):5d}  {go.sum():4d}  {(a == cue).mean():.2f}  {(a == 1).mean():.2f}    "
          f"{decode(C[:, M], cue):.2f}      {decode(C[:, S], cue):.2f}")
