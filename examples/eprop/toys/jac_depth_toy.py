"""Credit without links from the outputs (user 2026-12-11: every hidden neuron hearing the outputs is not brain-like).
A layered Bernoulli network (DEPTH hidden layers of N, feedforward, random drive) read by M outputs (the sources);
the sources' learning signal L is AR(1) with autocorrelation RHO (snake: ~0.97, nearly constant within a move).
Exact credit g (backward over the run): g_j(t-1) = sum_k Delta_kj(t) g_k(t) (+ the outputs' Dout L at the last layer).
How each hidden neuron gets the C it sends back (Back_j = sum_k Delta_kj C_k over its real outgoing synapses):
   src     C_j = B_j . L(t-1), r links from the outputs, NLMS toward Back (the device now)
   nbr     C_j = B_j . C_next(t-1), r links from the next layer's C (local feedback only), NLMS toward Back
   relay   L relayed through the network (user 2026-12-11): neuron j holds R_LINKS carriers, each a copy of one carrier
           of a random neuron in the next layer (the last layer copies the outputs' L), so carriers are exact L
           components, one step older per layer; C_j = B_j . carriers, NLMS toward Back (jump weights, no output wiring)
   relaymix as relay, each carrier the normalised sum of 2 random carriers of the next layer (random projections of L)
   live    C_j = Back_j(t-1): no feedback weights, the live signal passed on one hop per step (state-specific
           at every hop, one step of delay per hop)
Reported per layer (1 = first hidden, DEPTH = last): corr(Back_j(t), g_j(t-1)) pooled over neurons and the second half.
Env: TOY_DEPTH (6) TOY_RHO (0.97) TOY_STEPS (6000) TOY_N (32) TOY_POOL. Usage: python jac_depth_toy.py [methods]
"""
import os
import sys
import numpy as np
from multiprocessing import Pool

DEPTH = int(os.environ.get("TOY_DEPTH", 6))
RHO = float(os.environ.get("TOY_RHO", 0.97))
STEPS = int(os.environ.get("TOY_STEPS", 6000))
N = int(os.environ.get("TOY_N", 32))
M, R_LINKS, NOISE, ETA = int(os.environ.get("TOY_M", 4)), 4, 0.5, 0.01
NCAR = int(os.environ.get("TOY_NCAR", R_LINKS))   # relay carriers per neuron


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def run(args):
    method, seed = args
    rng = np.random.default_rng(seed)
    Ws = [rng.normal(0, 1.5, (N, N)) * (rng.random((N, N)) < 0.3) for _ in range(DEPTH - 1)]   # layer l -> l+1
    Wo = rng.normal(0, 1.5, (M, N)) * (rng.random((M, N)) < 0.3)
    bs = [-0.25 * W.sum(1) - 0.5 for W in Ws]
    bo = -0.25 * Wo.sum(1) - 0.5
    Win = rng.normal(0, 1.0, (N, 8))
    relay = method.startswith("relay")
    nsrc = [NCAR if relay else (M if (method == "src" or l == DEPTH - 1) else N) for l in range(DEPTH)]
    # relay wiring: carrier c of neuron j in layer l copies (or mixes) carriers of random neurons in layer l + 1
    nmix = 2 if method == "relaymix" else 1
    rsrc = [rng.integers(0, N if l < DEPTH - 1 else M, (N, NCAR, nmix)) for l in range(DEPTH)]
    rcar = [rng.integers(0, NCAR, (N, NCAR, nmix)) for l in range(DEPTH)]
    car = [np.zeros((N, NCAR)) for _ in range(DEPTH)]
    links = [np.stack([rng.choice(nsrc[l], min(R_LINKS, nsrc[l]), replace=False) for _ in range(N)])
             for l in range(DEPTH)]
    masks = []
    for l in range(DEPTH):
        mk = np.zeros((N, nsrc[l])); mk[np.arange(N)[:, None], links[l]] = 1.0; masks.append(mk)
    B = [np.zeros((N, nsrc[l])) for l in range(DEPTH)]
    z = [np.zeros(N) for _ in range(DEPTH)]
    C = [np.zeros(N) for _ in range(DEPTH)]
    back = [np.zeros(N) for _ in range(DEPTH)]
    L, Lp = np.zeros(M), np.zeros(M)
    hist = []
    for t in range(STEPS):
        Ln = RHO * L + np.sqrt(1 - RHO ** 2) * rng.normal(0, 1, M)
        x = (rng.random(8) < 0.3).astype(float)
        # drives this step from last step's spikes (one step per layer)
        a = [Win @ x - 1.0 + rng.normal(0, 0.3, N)] + [Ws[l] @ z[l] + bs[l] for l in range(DEPTH - 1)]
        ao = Wo @ z[DEPTH - 1] + bo
        D = [sig((a[l + 1][:, None] + Ws[l] * (1 - z[l])[None]) / NOISE)
             - sig((a[l + 1][:, None] - Ws[l] * z[l][None]) / NOISE) for l in range(DEPTH - 1)]   # (k in l+1, j in l)
        Do = sig((ao[:, None] + Wo * (1 - z[DEPTH - 1])[None]) / NOISE) \
            - sig((ao[:, None] - Wo * z[DEPTH - 1][None]) / NOISE)
        # what each neuron sends (C) from last step's quantities
        if relay:   # carriers from last step's carriers of the next layer (the last layer: the outputs' L)
            newc = []
            for l in range(DEPTH):
                if l == DEPTH - 1:
                    v = L[rsrc[l]]
                else:
                    v = car[l + 1][rsrc[l], rcar[l]]
                newc.append(v.sum(2) / np.sqrt(nmix))
            car_prev, car = car, newc
        Cn = []
        for l in range(DEPTH):
            if relay:
                Cn.append((B[l] * car_prev[l]).sum(1))
            elif method == "live":
                Cn.append(back[l].copy())
            else:
                reg = L if (method == "src" or l == DEPTH - 1) else C[l + 1]
                Cn.append(B[l] @ reg)
        # Back over the real synapses: last layer from the outputs (their C = L one step late), else the next layer's C
        bk = [None] * DEPTH
        bk[DEPTH - 1] = Do.T @ L
        for l in range(DEPTH - 1):
            bk[l] = D[l].T @ Cn[l + 1]
        if relay:
            for l in range(DEPTH):
                reg = car[l] if os.environ.get("TOY_RLAG", "1") == "0" else car_prev[l]   # (N, R_LINKS)
                pred = (B[l] * reg).sum(1)
                B[l] += ETA * ((bk[l] - pred)[:, None] * reg) / ((reg ** 2).sum(1, keepdims=True) + 1e-6)
        elif method != "live":
            for l in range(DEPTH):
                reg = L if (method == "src" or l == DEPTH - 1) else C[l + 1]
                pred = B[l] @ reg
                B[l] += ETA * masks[l] * ((bk[l] - pred)[:, None] * reg[None]) / (reg @ reg + 1e-6)
        zprev = z
        C, back = Cn, bk
        pz = [sig(a[l] / NOISE) for l in range(DEPTH)]
        z = [(rng.random(N) < pz[l]).astype(float) for l in range(DEPTH)]
        if t >= STEPS // 2:
            # e-prop eligibility of this step's spikes: psi_l (x) the presynaptic layer's last spikes (layer 0: input)
            el = [(pz[l] * (1 - pz[l]) / NOISE, (x if l == 0 else zprev[l - 1])) for l in range(DEPTH)]
            hist.append(([d.copy() for d in D], Do.copy(), Ln.copy(), [b.copy() for b in bk], el))
        Lp, L = L, Ln
    # exact credit backward: g_l(t-1) for spikes of layer l read at step t
    n = len(hist)
    g = [np.zeros((n, N)) for _ in range(DEPTH)]
    gn = [np.zeros(N) for _ in range(DEPTH)]
    for i in range(n - 1, -1, -1):
        D, Do, Lt = hist[i][0], hist[i][1], hist[i][2]
        new = [None] * DEPTH
        new[DEPTH - 1] = Do.T @ Lt
        for l in range(DEPTH - 1):
            new[l] = D[l].T @ gn[l + 1]
        for l in range(DEPTH):
            g[l][i] = new[l]
        gn = new
    # accumulated weight-update cosine: credit for the spikes read at record i was generated at record i - 1
    gcos = []
    for l in range(DEPTH):
        Ge, Gx = 0.0, 0.0
        for i in range(1, n):
            psi, pre = hist[i - 1][4][l]
            Ge = Ge + np.outer(hist[i][3][l] * psi, pre)
            Gx = Gx + np.outer(g[l][i] * psi, pre)
        gcos.append(float((Ge * Gx).sum() / (np.linalg.norm(Ge) * np.linalg.norm(Gx) + 1e-12)))
    out = []
    for l in range(DEPTH):
        est = np.array([h[3][l] for h in hist])
        # a live signal from depth d reaches layer l with (DEPTH - 1 - l) extra steps of delay: compare at the best lag
        best = -1.0
        for lag in range(0, DEPTH + 1):
            e, gg = est[lag:], g[l][:n - lag]
            if e.std() > 0 and gg.std() > 0:
                best = max(best, float(np.corrcoef(e.ravel(), gg.ravel())[0, 1]))
        out.append((float(np.corrcoef(est.ravel(), g[l].ravel())[0, 1]), best, gcos[l]))
    return out


if __name__ == "__main__":
    methods = (sys.argv[1] if len(sys.argv) > 1 else "src,nbr,relay,relaymix,live").split(",")
    seeds = 4
    jobs = [(m, s) for m in methods for s in range(seeds)]
    with Pool(min(len(jobs), int(os.environ.get("TOY_POOL", 12)))) as pool:
        res = pool.map(run, jobs)
    print(f"depth toy  DEPTH {DEPTH} N {N} M {M} links {R_LINKS}  RHO {RHO}  steps {STEPS}  seeds {seeds}")
    print("corr(Back, exact credit) per layer (1 = deepest from the outputs ... DEPTH = next to them); [best lag]")
    for m in methods:
        rs = [r for (mm, _), r in zip(jobs, res) if mm == m]
        show = range(DEPTH) if DEPTH <= 8 else sorted(set([DEPTH - 1 - k for k in (0, 1, 2, 4, 8, 16, 32, 64) if k < DEPTH]))
        row = "  ".join((f"L{l + 1}:" if DEPTH > 8 else "") + f"{np.nanmean([r[l][0] for r in rs]):+.2f}"
                        + ("" if DEPTH > 8 else f"[{np.nanmean([r[l][1] for r in rs]):+.2f}]") for l in show)
        print(f"{m:5s} {row}", flush=True)
        row = "  ".join((f"L{l + 1}:" if DEPTH > 8 else "") + f"{np.nanmean([r[l][2] for r in rs]):+.2f}" for l in show)
        print(f"{'':5s} grad cos: {row}", flush=True)
