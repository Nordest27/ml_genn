"""Where along the delay is the cue held, and which synapses change? Per probe window of a delayed-cue run.
Question (2026-12-06): with TD credit reaching only the last ~1-2 moves (td_lambda_env 0.2, gamma 0.5 per move), the
drift can only credit the activity at the end of the delay; do the memories that reach the end get stronger, and does
that strengthening (through the same recurrent synapses) carry back to the early delay?

    python rl/tools/memory/hold_profile.py outputs/<name>(<seed>)_probe.npz [--every 1] [--phases 1,4,8,12,16]

Per window (judged trials only, complete trials with their own delay):
  acc            accuracy at the go move
  dec[p]         cue decoded (5-fold over trials) from M (L1_E) spike counts at delay phase p
  x[p]           decoder trained at the LAST delay move, tested at phase p (other trials): is the end code the same
                 code as the early one?
  surv           of the neurons selective at phase 1 (|t| > 3, cue 0 vs 1), the fraction still selective with the same
                 sign at the last delay move; nE / nL = selective neurons at phase 1 / at the last delay move
  both           M_E neurons active (> 0.5 spikes per move) at the last delay move for BOTH cues (cue-independent latches)
  dW             (needs <name>_weights_w<k>.npz) mean change of the M_E -> M_E weights from window k to k+1 for pairs
                 (pre, post) selective at the last delay move with the same preferred cue (same), the opposite (opp),
                 selective only early (phase 1, not late: early), and the rest (rest)"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import probe_io  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("probe")
ap.add_argument("--every", type=int, default=1, help="print every n-th window")
ap.add_argument("--phases", default=None, help="delay phases to show (default: 1, quarter points, last)")
ap.add_argument("--pop", default="L1_E")
a = ap.parse_args()

P = probe_io.load(a.probe)
labels = [str(l) for l in P["labels"]]
sizes = P["sizes"]
off = dict(zip(labels, zip(np.r_[0, np.cumsum(sizes)][:-1], np.cumsum(sizes))))
s0, s1 = off[a.pop]
K = len(P["window_starts"])
wprefix = a.probe[:-len("_probe.npz")] + "_weights_w"


def trials_of(Y, C):
    """Complete trials: (cue, delay, counts[phase 0 .. delay + 1, neurons])."""
    out, cur, tr = [], [], None
    for i in range(len(Y)):
        t = int(Y[i, 4])                           # last_move: the trial counter before the go move advances it
        if t != tr:
            cur, tr = [], t
        cur.append(i)
        d = int(Y[i, 2])
        if Y[i, 3] > 0.5 and len(cur) == d + 2 and int(Y[cur[0], 1]) == 0:
            out.append((int(Y[cur[0], 0]), d, C[cur]))
    return out


def ridge_fit(X, y, lam=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * len(y) * np.eye(Z.shape[1]), Z.T @ (2 * y - 1.0))
    return lambda Xt: (((Xt - mu) / sd) @ w) > 0


def cv(Xs, y, train_phase, test_phase, folds=5):
    n = len(y)
    idx = np.random.default_rng(0).permutation(n)
    ok = 0
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        pred = ridge_fit(Xs[train_phase][tr], y[tr])
        ok += (pred(Xs[test_phase][te]) == y[te]).sum()
    return ok / n


def tstat(X, y):
    a_, b_ = X[y == 0], X[y == 1]
    se = np.sqrt(a_.var(0) / max(len(a_), 1) + b_.var(0) / max(len(b_), 1)) + 1e-9
    return (b_.mean(0) - a_.mean(0)) / se


def conn(wfile, src, dst):
    f = np.load(wfile, allow_pickle=True)
    for n, s, t, thr in f["meta"]:
        if s == src and t == dst and not int(thr):
            return f[n], f[f"{n}__pre"], f[f"{n}__post"]
    return None


rows = []
for k in range(0, K, a.every):
    Y, C = P[f"w{k}_y"], P[f"w{k}_counts"]
    T = trials_of(Y, C)
    if not T:
        continue
    d = int(np.median([t[1] for t in T]))
    T = [t for t in T if t[1] == d]
    if len(T) < 30 or d < 2:
        print(f"w{k}: delay {d}, {len(T)} complete trials: skipped")
        continue
    cue = np.array([t[0] for t in T])
    X = np.stack([t[2][:, s0:s1] for t in T]).astype(np.float32)      # trials x phase x neurons
    go_rows = np.where(Y[:, 3] > 0.5)[0]
    acc = (P[f"w{k}_action"][go_rows] == Y[go_rows, 0].astype(int)).mean()
    phases = ([int(p) for p in a.phases.split(",")] if a.phases else
              sorted({1, max(1, d // 4), max(1, d // 2), max(1, 3 * d // 4), d}))
    phases = [p for p in phases if 1 <= p <= d]
    Xs = {p: X[:, p] for p in range(d + 2)}
    dec = {p: cv(Xs, cue, p, p) for p in phases}
    xdec = {p: cv(Xs, cue, d, p) for p in phases}
    tE, tL = tstat(X[:, 1], cue), tstat(X[:, d], cue)
    selE, selL = np.abs(tE) > 3, np.abs(tL) > 3
    surv = (selE & selL & (np.sign(tE) == np.sign(tL))).sum() / max(selE.sum(), 1)
    both = ((X[cue == 0, d].mean(0) > 0.5) & (X[cue == 1, d].mean(0) > 0.5)).sum()
    dw = ""
    f0, f1 = f"{wprefix}{k}.npz", f"{wprefix}{k + 1}.npz"
    if os.path.exists(f0) and os.path.exists(f1):
        c0, c1 = conn(f0, a.pop, a.pop), conn(f1, a.pop, a.pop)
        if c0 is not None and c1 is not None and c0[0].shape == c1[0].shape:
            g0, pre, post = c0
            dW = c1[0] - g0
            sL = np.where(selL, np.sign(tL), 0)
            same = (sL[pre] != 0) & (sL[pre] == sL[post])
            opp = (sL[pre] != 0) & (sL[post] != 0) & (sL[pre] != sL[post])
            early = (selE[pre] & ~selL[pre]) | (selE[post] & ~selL[post])
            rest = ~(same | opp | early)
            dw = "  dW same {:+.4f} ({}) opp {:+.4f} ({}) early {:+.4f} ({}) rest {:+.4f}".format(
                dW[same].mean() if same.any() else np.nan, same.sum(), dW[opp].mean() if opp.any() else np.nan,
                opp.sum(), dW[early].mean() if early.any() else np.nan, early.sum(), dW[rest].mean())
    print(f"w{k:<3d} d{d:<2d} n{len(T):<4d} acc {acc:.2f}  dec " + " ".join(f"{p}:{dec[p]:.2f}" for p in phases) +
          "  x(end->p) " + " ".join(f"{p}:{xdec[p]:.2f}" for p in phases) +
          f"  surv {surv:.2f} nE {selE.sum()} nL {selL.sum()} both {both}" + dw, flush=True)
