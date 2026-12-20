"""Offline study: which local features predict a neuron's bootstrapped credit target (user 2026-12-21, "we can build
better regression models ... see mathematically what we would ideally need").
Every credit in the network is linear in the carriers L, so Back_j(t) = sum_m L_m beta_jm(x_t) and the best local
estimate is C_j = sum_m L_m h_jm(features_j, L). Recorded by learn_jacobian_toy.py (arm fblin, TOY_REC=dir): per E layer
Back (T, B, n), the raw input-group drives d (T, B, n, K), the carriers L (T, B, M) and the context, every 2nd step of
the last TOY_REC_N steps. Per neuron, ridge regression of Back on each feature set: fit on the first half of the
steps, R^2 on the second half; mean over the layer's neurons, then over the recorded files.
Feature sets (f = input-group drives low-passed with tau, centred and scaled per neuron; x = outer product):
   (every set uses the carriers with a bias term, [L, 1]: user 2026-12-21, so x L includes the features alone)
   L           the plain links (B_j . [L, 1])
   L+fL        the affine rule (B + f U) . [L, 1] = [1, f] x [1, L]
   +ffL        plus pairwise products f_k f_l x L (second order in the features)
   binsL       one-hot of the sign pattern of f (2^K cells) x L (tile coding: any function of the signs)
   +LL         plus carrier products L_m L_n (the carriers as state information)
   multiTau    f at tau 30, 100 and 300 steps x L
   +rndL       plus 16 random tanh projections of f x L (fixed random 'dendritic' nonlinearity)
   gainMean    the mean credit (the plain links' fit) times a gain affine in f: (w0 + u . f) Cbar (K+1 weights;
               user 2026-12-21: the situation rescales / flips the mean)
   gainMean+fL both
   tau30fL     the affine rule with f at tau 30
   ctxL        oracle: [L, ctx L] (the context told)
Usage: python credit_features_study.py dir [dir ...]
"""
import sys
import glob
import numpy as np

STEP = 2          # recording interval (steps)
TAUS = (30, 100, 300)


def lowpass(d, tau_steps):
    a = STEP / tau_steps
    out = np.empty_like(d)
    acc = d[0].copy()
    for t in range(len(d)):
        acc += a * (d[t] - acc)
        out[t] = acc
    return out


def standardise(f):
    return (f - f.mean((0, 1))) / (f.std((0, 1)) + 1e-6)


def design(name, f, fm, L, ctx, rnd):
    """f: (T, B, K) one neuron at tau 100; fm: (T, B, 3K) multi-tau; L: (T, B, M); returns (T*B, P)"""
    T_, B_, K = f.shape
    L = np.concatenate([L, np.ones(L.shape[:2] + (1,))], 2)   # carriers with a bias term (user 2026-12-21)
    M = L.shape[2]
    cols = [L]
    xL = lambda g: (g[:, :, :, None] * L[:, :, None, :]).reshape(T_, B_, -1)
    if name == "L":
        pass
    elif name in ("L+fL", "+ffL", "+LL", "+rndL"):
        cols.append(xL(f))
        if name == "+ffL":
            iu = np.triu_indices(K)
            cols.append(xL((f[:, :, :, None] * f[:, :, None, :])[:, :, iu[0], iu[1]]))
        elif name == "+LL":
            iu = np.triu_indices(M)
            cols.append((L[:, :, :, None] * L[:, :, None, :])[:, :, iu[0], iu[1]])
        elif name == "+rndL":
            cols.append(xL(np.tanh(f @ rnd)))
    elif name == "binsL":
        code = ((f > 0) * (1 << np.arange(K))).sum(2)
        oh = np.eye(1 << K)[code]
        cols = [xL(oh)]
    elif name == "multiTau":
        cols.append(xL(fm))
    elif name == "ctxL":
        c = (2.0 * ctx - 1.0)[:, None, None] * np.ones((T_, B_, 1))
        cols.append(xL(c))
    X = np.concatenate(cols, 2)
    return X.reshape(T_ * B_, -1)


def fit(X, y, split):
    Xa, ya = X[:split], y[:split]
    lam = 1e-3 * len(ya)
    return np.linalg.solve(Xa.T @ Xa + lam * np.eye(X.shape[1]), Xa.T @ ya)


def r2(X, y, split):
    w = fit(X, y, split)
    res = y[split:] - X[split:] @ w
    return 1.0 - res.var() / (y[split:].var() + 1e-12)


SETS = ["L", "gainMean", "L+fL", "tau30fL", "gainMean+fL", "+ffL", "binsL", "+LL", "multiTau", "+rndL", "ctxL"]


def study(path, n_neur=40, rng=np.random.default_rng(0)):
    z = np.load(path)
    ctx = z["ctx"].astype(float)
    L = z["L"]
    layers = sorted({k[5:] for k in z.files if k.startswith("back_")}, key=lambda q: int(q[1:]))
    out = {}
    for q in layers:
        back, d = z[f"back_{q}"], z[f"d_{q}"]
        T_, B_, n, K = d.shape
        rnd = rng.normal(size=(K, 16))
        fs = {tau: standardise(lowpass(d, tau)) for tau in TAUS}
        idx = rng.choice(n, min(n_neur, n), replace=False)
        split = (T_ // 2) * B_
        vals = {s: [] for s in SETS}
        for j in idx:
            y = back[:, :, j].reshape(-1)
            if y.var() < 1e-12:
                continue
            f = fs[100][:, :, j, :]
            fm = np.concatenate([fs[tau][:, :, j, :] for tau in TAUS], 2)
            XL = design("L", f, fm, L, ctx, rnd)
            cbar = (XL @ fit(XL, y, split)).reshape(T_, B_, 1)       # the mean credit (plain links' fit, first half)
            for s in SETS:
                if s == "tau30fL":
                    X = design("L+fL", fs[30][:, :, j, :], fm, L, ctx, rnd)
                elif s == "gainMean":     # user 2026-12-21: the mean weighted by a situation-dependent value
                    X = np.concatenate([cbar, f * cbar], 2).reshape(T_ * B_, -1)
                elif s == "gainMean+fL":
                    X = np.concatenate([np.concatenate([cbar, f * cbar], 2).reshape(T_ * B_, -1),
                                        design("L+fL", f, fm, L, ctx, rnd)], 1)
                else:
                    X = design(s, f, fm, L, ctx, rnd)
                vals[s].append(r2(X, y, split))
        out[q] = {s: float(np.mean(v)) for s, v in vals.items()}
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        files = sorted(glob.glob(f"{d}/rec_*.npz"))
        groups = {}
        for p in files:
            key = p.split("rec_")[1].rsplit("_s", 1)[0]
            groups.setdefault(key, []).append(study(p))
        for key, rs in groups.items():
            print(f"== {d.rstrip('/').split('/')[-1]} {key}  ({len(rs)} seeds)  held-out R^2 of Back per E layer")
            layers = list(rs[0].keys())
            print("  " + " " * 10 + "  ".join(f"{q:>6s}" for q in layers))
            for s in SETS:
                print(f"  {s:10s}" + "  ".join(f"{np.mean([r[q][s] for r in rs]):+6.2f}" for q in layers))
