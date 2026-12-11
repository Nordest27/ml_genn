"""Does the learned-feedback bootstrap blow up around loops, and which discount fixes it? (2026-12-11)

A recurrent Bernoulli network (N hidden, sparse mixed-sign recurrence scaled by GAIN, random input drive) read by M
output neurons (the sources). The sources' learning signal L is exogenous AR(1) noise with autocorrelation RHO (snake:
L nearly constant within a 30-step move, RHO ~ 0.97). Flip effects Delta_kj(t) = p_k(z_j = 1) - p_k(z_j = 0).
Ground truth (exact, backward over the run): g_j(t-1) = sum_m Dout_mj(t) L_m(t) + sum_k Delta_kj(t) g_k(t) (the spike's
total effect on all future L-weighted outputs, every loop included; no discount).
Device estimate: C_j(t) = B_j . L(t-1) over r random links, Back_j(t) = sum_m Dout_mj L_m(t-1) + sum_k Delta_kj C_k(t);
B learns by NLMS toward Back. Estimators (how the regression is set up):
   same      Back(t) regressed on the same L it is built on (the device now: every path as if instantaneous, no discount)
   lag       Back(t) regressed on the L one step EARLIER (each hop's delay kept: the discount = L's autocorrelation)
   gam{g}    same, with the hidden part of Back scaled by g (a fixed discount hyperparameter)
   laggam{g} lag + the fixed cap g
Reported per (estimator, GAIN, RHO): final rms(B) (blow-up), corr(Back, g) and corr(C, g) pooled over neurons and the
second half of the run (credit quality; the live one-hop Back is the device's "back" credit, C its "c" credit).
Env: TOY_EXC (0.5, excitatory fraction) TOY_DENS (0.1). loop = spectral radius of the mean Delta (the bootstrap's
loop gain; > 1: the undiscounted fixed point does not exist).
Usage: python jac_bootstrap_toy.py [steps] [gains] [rhos] [estimators]   (env TOY_POOL)
"""
import os
import sys
import numpy as np
from multiprocessing import Pool

N, M, R_LINKS, ETA = 64, 8, 4, 0.01
NOISE = float(os.environ.get("TOY_NOISE", 0.5))
EXC = float(os.environ.get("TOY_EXC", 0.5))      # fraction of excitatory (positive) recurrent weights
DENS = float(os.environ.get("TOY_DENS", 0.1))


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def run(args):
    est, gain, rho, steps, seed = args
    rng = np.random.default_rng(seed)
    W = np.abs(rng.normal(0, 1.0, (N, N))) * np.where(rng.random((N, N)) < EXC, 1.0, -1.0)
    W *= (rng.random((N, N)) < DENS) * gain
    np.fill_diagonal(W, 0.0)
    Wo = rng.normal(0, 1.0, (M, N)) * (rng.random((M, N)) < 0.3)
    # biases balance the mean recurrent drive at a 20% rate, so the neurons stay near threshold (Delta large)
    b, bo = -0.2 * W.sum(1) - 0.7 + rng.normal(0, 0.3, N), rng.normal(-1.0, 0.3, M)
    links = np.stack([rng.choice(M, R_LINKS, replace=False) for _ in range(N)])
    mask = np.zeros((N, M)); mask[np.arange(N)[:, None], links] = 1.0
    B = np.zeros((N, M))
    lag = est.startswith("lag")
    g_cap = float(est.split("gam")[1]) if "gam" in est else 1.0
    z = np.zeros(N)
    L = np.zeros(M); Lh = [np.zeros(M)] * 3          # L(t-1), L(t-2), L(t-3)
    D_hist, Do_hist, L_hist, back_hist, c_hist = [], [], [], [], []
    Dsum = np.zeros((N, N))
    for t in range(steps):
        L_new = rho * L + np.sqrt(1 - rho ** 2) * rng.normal(0, 1, M)
        a = W @ z + b + rng.normal(0, 0.5, N)
        ao = Wo @ z + bo
        D = sig((a[:, None] + W * (1 - z)[None]) / NOISE) - sig((a[:, None] - W * z[None]) / NOISE)      # (k, j)
        Do = sig((ao[:, None] + Wo * (1 - z)[None]) / NOISE) - sig((ao[:, None] - Wo * z[None]) / NOISE)  # (m, j)
        L1 = Lh[0]                                    # L(t-1): what C and the sources' JacC carry now
        C = B @ L1
        back = Do.T @ L1 + g_cap * (D.T @ C)
        xr = Lh[1] if lag else L1                     # the regressor: same L, or one step earlier
        pred = B @ xr
        B += ETA * mask * ((back - pred)[:, None] * xr[None]) / (xr @ xr + 1e-6)
        if t >= steps // 2:
            Dsum += D; D_hist.append(D); Do_hist.append(Do); L_hist.append(L_new); back_hist.append(back); c_hist.append(C)
        z = (rng.random(N) < sig(a / NOISE)).astype(float)
        L = L_new
        Lh = [L_new] + Lh[:2]
        if not np.isfinite(B).all() or np.abs(B).max() > 1e8:
            return dict(rmsB=float("inf"), cb=float("nan"), cc=float("nan"), loop=float("nan"))
    # exact credit backward over the second half: g(t-1) from D(t), Do(t), L(t), g(t)
    n = len(D_hist)
    g = np.zeros((n, N)); gn = np.zeros(N)
    for i in range(n - 1, -1, -1):
        g[i] = Do_hist[i].T @ L_hist[i] + D_hist[i].T @ gn
        gn = g[i]
        if np.abs(gn).max() > 1e12:
            gn = gn / np.abs(gn).max()                # the true credit itself explodes: keep its direction
    # back_hist[i] (built at step i with L(i-1)) estimates g of the spike that step i reads, i.e. g[i]
    bk, cc = np.array(back_hist), np.array(c_hist)
    cor = lambda x, y: float(np.corrcoef(x.ravel(), y.ravel())[0, 1])
    loop = float(np.max(np.abs(np.linalg.eigvals(Dsum / n))))   # loop gain of the mean flip-effect matrix
    return dict(rmsB=float(np.sqrt((B[mask > 0] ** 2).mean())), cb=cor(bk, g), cc=cor(cc, g), loop=loop)


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    gains = [float(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "0.5,1,2,4").split(",")]
    rhos = [float(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "0.5,0.97").split(",")]
    ests = (sys.argv[4] if len(sys.argv) > 4 else "same,lag,gam0.9,laggam0.9").split(",")
    seeds = 3
    jobs = [(e, g, r, steps, s) for r in rhos for g in gains for e in ests for s in range(seeds)]
    with Pool(min(len(jobs), int(os.environ.get("TOY_POOL", 16)))) as pool:
        out = pool.map(run, jobs)
    res = {}
    for j, o in zip(jobs, out):
        res.setdefault(j[:3], []).append(o)
    print(f"bootstrap toy  N {N} M {M} links {R_LINKS}  steps {steps}  seeds {seeds}   rmsB | corr(Back, g) | corr(C, g)")
    for r in rhos:
        print(f"\n== RHO {r}")
        for g in gains:
            row = []
            for e in ests:
                os_ = res[(e, g, r)]
                rb = np.median([o["rmsB"] for o in os_])
                row.append(f"{e}: {rb:8.3g} {np.nanmean([o['cb'] for o in os_]):+.2f} {np.nanmean([o['cc'] for o in os_]):+.2f}")
            lp = np.nanmedian([o["loop"] for o in res[(ests[0], g, r)]])
            print(f"gain {g:4g} loop {lp:5.2f}  " + "  |  ".join(row), flush=True)
