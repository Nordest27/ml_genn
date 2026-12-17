"""Where is the action decided? Decodes the action from each hidden population's spike counts, per probe window, and
compares it with decoding the action from the input frame.

A good policy makes the action a function of the state, so the input frame always predicts the action to some degree.
A layer that predicts the action LINEARLY better than the input frame has made the decision readable: the
non-linear work of choosing the action has happened at or below that layer. The pool activity the action was taken
on is the ceiling (the action is a deterministic function of it).

Alignment (monitors.ProbeRecorder): the counts at sample t cover the move whose decision is action[t]; the input
frame of that decision is inp[t-1] of the same episode.

Decoder: top 100 principal components (fit on the training part), multinomial logistic regression (softmax, L2,
L-BFGS), first 70% of the window for training, last 30% for testing (time order). A softmax readout can represent
the argmax over the pools exactly, so the pools score ~0.75 (perfect); least squares on one-hot targets cannot. Score: balanced accuracy above chance (mean recall over the
actions minus 1/4), so 0 = no information, 0.75 = perfect.

Usage (from examples/eprop): python rl/tools/action_depth.py outputs/RUN(5)_probe.npz [...] [--csv out.csv]
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import probe_io  # noqa: E402

PCS, L2, TRAIN = 100, 1e-3, 0.7


def softmax_fit(x, y, n_classes, l2=None):
    """Multinomial logistic regression with a bias (L2 on the weights), by L-BFGS."""
    from scipy.optimize import minimize
    l2 = L2 if l2 is None else l2
    xb = np.hstack([x, np.ones((len(x), 1))])
    onehot = np.eye(n_classes)[y]
    d = xb.shape[1]

    def f(flat):
        w = flat.reshape(d, n_classes)
        s = xb @ w
        s -= s.max(1, keepdims=True)
        lse = np.log(np.exp(s).sum(1))
        p = np.exp(s - lse[:, None])
        loss = float(np.mean(lse - (s * onehot).sum(1))) + 0.5 * l2 * float(np.sum(w[:-1] ** 2))
        g = xb.T @ (p - onehot) / len(xb)
        g[:-1] += l2 * w[:-1]
        return loss, g.ravel()

    res = minimize(f, np.zeros(d * n_classes), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return res.x.reshape(d, n_classes)


def balanced_gain(x, y, n_classes=4):
    n = len(y)
    cut = int(TRAIN * n)
    if cut < 100 or n - cut < 50:
        return float("nan")
    x = x.astype(np.float64)
    mu = x[:cut].mean(0)
    xc = x - mu
    u, s, vt = np.linalg.svd(xc[:cut], full_matrices=False)
    k = min(PCS, int((s > 1e-8 * s[0]).sum()) if s.size and s[0] > 0 else 0)
    if k == 0:
        return 0.0
    z = xc @ vt[:k].T
    z /= z[:cut].std(0) + 1e-9
    w = softmax_fit(z[:cut], y[:cut], n_classes)
    pred = np.argmax(np.hstack([z[cut:], np.ones((n - cut, 1))]) @ w, 1)
    yt = y[cut:]
    rec = [float((pred[yt == c] == c).mean()) for c in range(n_classes) if (yt == c).any()]
    return float(np.mean(rec) - 1.0 / n_classes)


def windows(p):
    out = [("first", "first")]
    out += [(f"w{k}", f"w{k}") for k in range(len(p["window_starts"]))] if "window_starts" in p.files else []
    out += [("last", "last")]
    return out


def analyse(path):
    p = probe_io.load(path) if hasattr(probe_io, "load") else probe_io.Probe(path)
    labels, sizes = [str(l) for l in p["labels"]], [int(s) for s in p["sizes"]]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    ep_col = list(p["extra_names"]).index("episode")
    rows = []
    for name, key in windows(p):
        if f"{key}_counts" not in p:
            continue
        counts, action = p[f"{key}_counts"].astype(np.float32), p[f"{key}_action"].astype(int)
        inp, pools, ep = p[f"{key}_inp"].astype(np.float32), p[f"{key}_pools"], p[f"{key}_extra"][:, ep_col]
        # decisions with a previous frame from the same episode
        ok = np.zeros(len(action), bool)
        ok[1:] = (action[1:] >= 0) & (ep[1:] == ep[:-1])
        idx = np.nonzero(ok)[0]
        y = action[idx]
        row = {"window": name, "n": len(idx),
               "input": balanced_gain(inp[idx - 1], y), "pools": balanced_gain(pools[idx], y)}
        for l, a, b in zip(labels, starts[:-1], starts[1:]):
            row[l] = balanced_gain(counts[idx, a:b], y)
        rows.append(row)
    return labels, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probes", nargs="+")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    out = []
    for path in args.probes:
        labels, rows = analyse(path)
        cols = ["input"] + labels + ["pools"]
        print(f"\n{path}\n  balanced accuracy above chance (0 = none, 0.75 = perfect)")
        print("  " + f"{'window':>7s} {'n':>5s} " + " ".join(f"{c:>12s}" for c in cols))
        for r in rows:
            print("  " + f"{r['window']:>7s} {r['n']:5d} " + " ".join(f"{r[c]:12.3f}" for c in cols))
            out.append({"probe": path, **r})
    if args.csv and out:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)


if __name__ == "__main__":
    main()
