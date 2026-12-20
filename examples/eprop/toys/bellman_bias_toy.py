"""Bellman view of the learned credit (user 2026-12-20): the chain rule is a Bellman equation along synapses,
    G_j(t) = eo_j(t) + sum_k Delta_kj(t) G_k(t+1)          (exact first-order total effect on the outputs)
and the rule replaces G_k(t+1) by a state-free mean C_k: Back_j(t) = eo_j(t) + sum_k Delta_kj(t) C_k.
Network and task: the context-switch task (deep_jacobian_toy.py, readout fixed, weights NOT learning here).
Along B long trajectories we store the spikes, then run the recursion backward in time (expected flip effects Delta,
the quantity the rule uses). Measured per E layer (cos = cosine over the layer's units x outputs):
  1. one-step bias of a hop into the TRUE mean Jbar = mean_t G:  bias_j = mean_t sum_k Delta_kj (G_k(t+1) - Jbar_k)
     = sum_k Cov_t(Delta_kj, G_k): rel = |bias| / |Jbar|, and how large the covariance is against its Cauchy-Schwarz
     bound sum_k sd(Delta_kj) sd(G_k) (sd(G) includes future-draw noise, so the bound is loose)
  2. the projected fixed point C* (what the links converge to with constant features: C* = mean eo + E[Delta]^T C*,
     the state-averaged chain) against Jbar: cos(C*, Jbar)  (bias compounded over hops)
  3. gradient level, forward E weights into each layer: the true gradient of sum_t |p_out(t) - p*|^2 / 2 uses the
     error-weighted recursion R_j(t) = eo_j(t) . err(t) + sum_k Delta_kj(t) R_k(t+1); each rule pairs the same
     eligibility psi_k(t) z_j(t-1) with its credit at time t (current activity, current error):
        hop   (Back with C*)  . err(t)     the rule at its fixed point
        mean  C*_k . err(t)                    the mean alone (e-prop with ideal learned feedback, no hop)
        fa    R_k . err(t)                     fixed random feedback (e-prop)
     cos(g_rule, g_true) per layer; ceiling = cosine between the true gradients of the two halves of the streams
     (how much of g_true is signal at this sample size)
Usage: python bellman_bias_toy.py seeds L[,L] [steps]
"""
import sys
import numpy as np
from multiprocessing import Pool
import deep_jacobian_toy as T

NOISE, M = T.NOISE, T.M
B = 16
WARM, EDGE = 600, 300


def cos(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def dmat(W, zj, ak):
    """expected flip effect of z_j(t) on p_k(t+1): (B, n_k, n_j)"""
    return T.sig((ak[:, :, None] + W[None] * (1 - zj[:, None, :])) / NOISE) - T.sig((ak[:, :, None] - W[None] * zj[:, None, :]) / NOISE)


def run(args):
    seed, L, steps = args
    rng = np.random.default_rng(seed)
    net = T.make_net(rng, L)
    pops, EL = net["pops"], f"E{L}"
    conns = [(i, c) for i, c in enumerate(net["conns"]) if c[0] != "IN"]
    z = {q: (rng.random((B, net["size"][q])) < 0.1).astype(T.DT) for q in pops}
    Z, CTX = [], []
    for t in range(WARM + steps):
        ctx = (t // T.BLOCK) % 2
        _, _, zn = T.step(net, z, ctx, rng)
        zn["IN"] = (rng.random((B, T.S * T.S)) < T.in_rate(ctx)).astype(T.DT)
        z = zn
        if t >= WARM:
            Z.append({q: z[q].astype(np.uint8) for q in pops}); CTX.append(ctx)
    n = len(Z)
    tgt = {0: np.array([0.9, 0.1]), 1: np.array([0.1, 0.9])}
    Rfa = {q: np.random.default_rng(1000 + seed).normal(size=(net["size"][q], M)) for q in pops[1:]}

    def hop_terms(t):
        zt = {q: Z[t][q].astype(T.DT) for q in pops}
        a = T.preact(net, zt, CTX[t])
        Ds = [dmat(W, zt[src], a[tg]) for _, (src, tg, W, _) in conns]
        ao = zt[EL] @ net["Wo"].T
        eo = dmat(net["Wo"], zt[EL], ao)          # (B, M, n_EL): effect of z_EL(t) on p_out(t)
        err = T.sig(ao / NOISE) - tgt[CTX[t]][None]
        return zt, Ds, eo, err

    # pass 1: G backward, Jbar = mean G, mean Delta per connection
    G = {q: np.zeros((B, net["size"][q], M)) for q in pops[1:]}
    Jsum = {q: np.zeros((net["size"][q], M)) for q in pops[1:]}
    Dsum = [np.zeros(c[2].shape) for _, c in conns]
    eosum = np.zeros((M, net["size"][EL]))
    cnt = 0
    for t in range(n - 1, -1, -1):
        _, Ds, eo, _ = hop_terms(t)
        Gn = {q: np.zeros_like(v) for q, v in G.items()}
        Gn[EL] += eo.transpose(0, 2, 1)
        for (_, (src, tg, _, _)), D in zip(conns, Ds):
            Gn[src] += np.einsum("bkj,bkm->bjm", D, G[tg])
        G = Gn
        if EDGE <= t < n - EDGE:
            for q in G:
                Jsum[q] += G[q].mean(0)
            for i, D in enumerate(Ds):
                Dsum[i] += D.mean(0)
            eosum += eo.mean(0); cnt += 1
    Jbar = {q: v / cnt for q, v in Jsum.items()}
    Dbar = [d / cnt for d in Dsum]
    # projected fixed point with constant features: the state-averaged chain
    Cs = {q: np.zeros_like(v) for q, v in Jbar.items()}
    for _ in range(200):
        Cn = {q: np.zeros_like(v) for q, v in Cs.items()}
        Cn[EL] += (eosum / cnt).T
        for (_, (src, tg, _, _)), D in zip(conns, Dbar):
            Cn[src] += D.T @ Cs[tg]
        Cs = Cn

    # pass 2: one-step bias stats and gradients
    layers = [f"E{l}" for l in range(1, L + 1)]
    bias = {q: np.zeros_like(Jbar[q]) for q in pops[1:]}
    covabs = {q: 0.0 for q in layers}
    G = {q: np.zeros((B, net["size"][q], M)) for q in pops[1:]}
    R = {q: np.zeros((B, net["size"][q])) for q in pops[1:]}
    # per-connection moments for the Cauchy-Schwarz bound: E[D], E[D^2] per pair; E[G], E[G^2] per target unit
    m1 = [np.zeros(c[2].shape) for _, c in conns]; m2 = [np.zeros(c[2].shape) for _, c in conns]
    g1 = {q: np.zeros(Jbar[q].shape) for q in pops[1:]}; g2 = {q: np.zeros(Jbar[q].shape) for q in pops[1:]}
    fwd = {f"E{l}": i for i, (src, tg, _, _) in enumerate(net["conns"]) if tg[0] == "E" and src != tg
           for l in [int(tg[1:])] if src.startswith("E") or src == "IN"}
    gtrue = {q: 0.0 for q in layers}; ghalf = {q: [0.0, 0.0] for q in layers}; grule = {k: {q: 0.0 for q in layers} for k in ("hop", "mean", "fa")}
    prev = None   # credits at t+1 for the gradient pairing (eligibility uses z(t-1), psi(t))
    for t in range(n - 1, 0, -1):
        zt, Ds, eo, err = hop_terms(t)
        Gn = {q: np.zeros_like(v) for q, v in G.items()}
        Gn[EL] += eo.transpose(0, 2, 1)
        Rn = {q: np.zeros_like(v) for q, v in R.items()}
        Rn[EL] += np.einsum("bmj,bm->bj", eo, err)
        back = {q: np.zeros_like(v) for q, v in G.items()}
        back[EL] += eo.transpose(0, 2, 1)
        for (_, (src, tg, _, _)), D in zip(conns, Ds):
            Gn[src] += np.einsum("bkj,bkm->bjm", D, G[tg])
            Rn[src] += np.einsum("bkj,bk->bj", D, R[tg])
            back[src] += np.einsum("bkj,km->bjm", D, Cs[tg])
        inner = EDGE <= t < n - EDGE
        if inner:
            for (_, (src, tg, _, _)), D, i in zip(conns, Ds, range(len(conns))):
                if src in bias:
                    bias[src] += np.einsum("bkj,bkm->jm", D, G[tg] - Jbar[tg][None]) / B
                m1[i] += D.mean(0); m2[i] += (D * D).mean(0)
            for q in G:
                g1[q] += G[q].mean(0); g2[q] += (G[q] ** 2).mean(0)
            # gradient for forward weights into E_l: credit of z_k(t), eligibility psi_k(t) z_j(t-1)
            zp = {q: Z[t - 1][q].astype(T.DT) for q in pops}
            a_t = T.preact(net, zp, CTX[t - 1])
            for q in layers:
                src = "IN" if q == "E1" else f"E{int(q[1:]) - 1}"
                p = T.sig(a_t[q] / NOISE); psi = p * (1 - p) / NOISE
                el = psi[:, :, None] * zp[src][:, None, :]
                cr = {"true": Rn[q], "hop": np.einsum("bjm,bm->bj", back[q], err),
                      "mean": err @ Cs[q].T, "fa": err @ Rfa[q].T}
                gt = np.einsum("bk,bkj->bkj", cr["true"], el)
                gtrue[q] = gtrue[q] + gt.sum(0)
                ghalf[q][0] = ghalf[q][0] + gt[:B // 2].sum(0); ghalf[q][1] = ghalf[q][1] + gt[B // 2:].sum(0)
                for k in grule:
                    grule[k][q] = grule[k][q] + np.einsum("bk,bkj->kj", cr[k], el)
        G, R = Gn, Rn
    c2 = cnt
    out = {}
    for q in layers:
        b = bias[q] / c2
        # Cauchy-Schwarz bound on |sum_k Cov(D_kj, G_k)| per (j, m): sum_k sd(D_kj) sd(G_km)
        bound = np.zeros_like(b)
        for (_, (src, tg, _, _)), i in zip(conns, range(len(conns))):
            if src == q:
                sdD = np.sqrt(np.maximum(m2[i] / c2 - (m1[i] / c2) ** 2, 0))
                sdG = np.sqrt(np.maximum(g2[tg] / c2 - (g1[tg] / c2) ** 2, 0))
                bound += sdD.T @ sdG
        out[q] = dict(rel=np.linalg.norm(b) / (np.linalg.norm(Jbar[q]) + 1e-30),
                      cs=float(np.abs(b).sum() / (bound.sum() + 1e-30)),
                      fix=cos(Cs[q], Jbar[q]), ceil=cos(ghalf[q][0], ghalf[q][1]),
                      **{k: cos(grule[k][q], gtrue[q]) for k in grule})
    return seed, L, out


if __name__ == "__main__":
    seeds = int(sys.argv[1]); Ls = [int(x) for x in sys.argv[2].split(",")]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
    jobs = [(s, L, steps) for L in Ls for s in range(seeds)]
    with Pool(min(len(jobs), 8)) as pool:
        res = pool.map(run, jobs)
    print(f"bellman bias toy  seeds {seeds}  steps {steps}  B {B}  (mean +- s.e. over seeds)")
    for L in Ls:
        rs = [r[2] for r in res if r[1] == L]
        print(f"== L {L}   per E layer (bottom -> top)")
        for key, lab in (("rel", "one-step bias |bias|/|Jbar|"), ("cs", "|cov| / CS bound"), ("fix", "cos(C*, Jbar)"),
                         ("hop", "grad cos: hop into C*"), ("mean", "grad cos: mean C* alone"), ("fa", "grad cos: random fb"),
                         ("ceil", "ceiling: true halves cos")):
            cells = []
            for l in range(1, L + 1):
                v = np.array([r[f"E{l}"][key] for r in rs])
                cells.append(f"{v.mean():+.2f}+-{v.std() / np.sqrt(len(v)):.2f}")
            print(f"  {lab:30s} " + "  ".join(cells))
