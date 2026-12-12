"""How intact does the input arrive at each depth? (2026-12-12, user: does what we compute let the deep layers learn)
From probe recordings (outputs/*_probe.npz, "probe" config option). Per population and window:
  inpR2   ridge R^2 decoding the input pixels (first_inp) from the population's membrane potentials (top-K PCs):
          how much of the input pattern survives to that depth (1 = intact)
  task    mean balanced accuracy above chance for apple side (y, x) and danger (4 directions)
  rate    mean refractory fraction (activity), eff.dim (participation ratio of V)
The input itself is decoded the same way as the reference row ("input").
Usage: python depth_transport.py probe.npz [probe.npz ...] [--window first|last] [--k 100]
"""
import sys
import numpy as np


def pcs(x, k):
    x = x - x.mean(0)
    sd = x.std(0)
    x = x[:, sd > 1e-6] / sd[sd > 1e-6]
    if x.shape[1] == 0:
        return np.zeros((len(x), 1)), 0.0
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    ev = s ** 2
    pr = ev.sum() ** 2 / (ev ** 2).sum()
    return u[:, :k] * s[:k], pr


def ridge_fit(xtr, ytr, xte, lam):
    mu, my = xtr.mean(0), ytr.mean(0)
    a, b = xtr - mu, ytr - my
    w = np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ b)
    return (xte - mu) @ w + my


def score(z, inp, y, lam=10.0):
    n = len(z); tr = np.arange(n) < int(0.7 * n); te = ~tr
    p = ridge_fit(z[tr], inp[tr].astype(float), z[te], lam)
    yt = inp[te].astype(float)
    var = yt.var(0); keep = var > 1e-6
    r2 = 1 - ((yt - p) ** 2)[:, keep].sum() / ((yt - yt.mean(0)) ** 2)[:, keep].sum()
    gains = []
    for c in range(6):   # apple y, x (sign), danger l u r d
        t = np.sign(y[:, c]).astype(int) if c < 2 else y[:, c].astype(int)
        cls = np.unique(t[tr])
        if len(cls) < 2:
            continue
        onehot = (t[:, None] == cls[None]).astype(float)
        sc = ridge_fit(z[tr], onehot[tr], z[te], lam)
        pred = cls[sc.argmax(1)]
        tt = t[te]
        bal = np.mean([np.mean(pred[tt == k] == k) for k in cls if np.any(tt == k)])
        gains.append(bal - 1.0 / len(cls))
    return r2, float(np.mean(gains))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    win = "last" if "--window" in sys.argv and sys.argv[sys.argv.index("--window") + 1] == "last" else "first"
    k = int(sys.argv[sys.argv.index("--k") + 1]) if "--k" in sys.argv else 100
    for path in args:
        if path in ("first", "last") or path.isdigit():
            continue
        d = np.load(path)
        x, y, inp = d[f"{win}_x"], d[f"{win}_y"], d[f"{win}_inp"]
        print(f"{path} [{win}] n {len(x)}")
        print(f"  {'population':14s} {'inpR2':>6s} {'task':>6s} {'rate':>6s} {'effdim':>7s}")
        zi, pri = pcs(inp.astype(float), k)
        r2, tg = score(zi, inp, y)
        print(f"  {'input':14s} {r2:6.3f} {tg:+6.3f} {inp.mean():6.3f} {pri:7.1f}")
        off = 0
        for n, lab in zip(d["sizes"], d["labels"]):
            v = x[:, off:off + n]; rf = x[:, off + n:off + 2 * n]; off += 2 * n
            z, pr = pcs(v, k)
            r2, tg = score(z, inp, y)
            print(f"  {str(lab):14s} {r2:6.3f} {tg:+6.3f} {float((rf > 0).mean()):6.3f} {pr:7.1f}")


if __name__ == "__main__":
    main()
