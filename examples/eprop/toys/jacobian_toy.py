"""How well can slow, locally measured statistics estimate the state-dependent Jacobian? (user 2026-12-10)
Frozen stochastic network: input -> L hidden layers (dense, Bernoulli units p = sig(a / NOISE)) -> M output units (we use
their probabilities p_out). The input comes in context blocks (context 0 drives channels 0-9, context 1 channels 6-15).

Ground truth per state x (all layers' spikes): J_l[j, m] = E_downstream noise[p_out_m | z_j = 1] - E[p_out_m | z_j = 0],
by intervention with common random numbers (REPS samples) - no surrogate.

Measured links (what a synapse can learn locally): y_kj = (z_j - p_j) / psibar_j x (t_k - tbar_k), t = z of the next layer
(p_out for the output link); E[y_kj | phi] = phi . c_kj by least squares on features phi (phi = [1] -> plain mean).
Sensitivity vectors chain the links: S_top = s_out^T, S_l = s_l^T S_{l+1} (= what a slow one-hop propagation converges to).

Estimators (cosine with the per-state truth per layer, H x M flattened):
  mean          cumulative mean links (the "learned mean Jacobian", DFA with measured feedback)
  winT          links averaged over a window of T steps (option 1)
  fh_psi        first hop uses the target's current state: mean link x psi_k(x) / psibar_k, then the mean S beyond (option 2)
  fh_exact      first hop exact local flip effect Delta_kj(x) (what the receiver could compute), mean S beyond
  F_cheap       features only on the output link, mean links below (option 3 cheap); F_full: every link regresses on F
                F = ctx (oracle one-hot context) | pout (current output probs) | inp (input vector) | act (sampled outputs)
  chain_exact   every hop exact local Delta(x) (state-specific; needs instant propagation; reference)
  random        random feedback (DFA)
Ceilings: oracle mean of the true J over states (best possible state-free estimate), oracle per-context mean.
Usage: python jacobian_toy.py seeds [steps] [gate] [noise] [bar|now]
"""
import sys
import numpy as np
from multiprocessing import Pool

NIN, H, L, M = 16, 48, 3, 2
NOISE = 0.5
NORM = "bar"  # noise-score normaliser: "bar" = running mean psi of the sender (weights states by psi_j(x)); "now" = current psi_j(x) (floored)
GATE = 0.0   # context gate: each layer gets a bias shift +GATE / -GATE on a random half of units, sign flipped by context
B, BLOCK, EVAL_EVERY, WARM, REPS = 16, 250, 10, 500, 64


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def make_net(rng):
    W = [rng.normal(0, 2.0 / np.sqrt(NIN), (H, NIN))] + [rng.normal(0, 2.0 / np.sqrt(H), (H, H)) for _ in range(L - 1)]
    b = [rng.normal(-0.5, 0.3, H) for _ in range(L)]
    Wo, bo = rng.normal(0, 2.0 / np.sqrt(H), (M, H)), rng.normal(0, 0.3, M)
    G = [GATE * np.where(rng.random(H) < 0.5, 1.0, -1.0) for _ in range(L)]
    return W, b, Wo, bo, G


def inputs(rng, ctx, n):
    x = np.zeros((n, NIN))
    lo, hi = (0, 10) if ctx == 0 else (6, 16)
    x[:, lo:hi] = rng.random((n, hi - lo)) < 0.4
    return x


def bias(net, l, ctx):
    return net[1][l] + (net[4][l] if ctx else -net[4][l])


def forward(net, x, rng, ctx):
    W, b, Wo, bo, _ = net
    zs, ps, pre, z = [], [], [], x
    for l in range(L):
        a = z @ W[l].T + bias(net, l, ctx)
        p = sig(a / NOISE)
        z = (rng.random(p.shape) < p).astype(float)
        pre.append(a); ps.append(p); zs.append(z)
    ao = z @ Wo.T + bo
    return zs, ps, pre, ao, sig(ao / NOISE)


def truth(net, zs, rng, ctx):
    W, b, Wo, bo, _ = net
    J, idx = [], np.arange(H)
    for l in range(L):
        Z = np.repeat(np.repeat(zs[l][None, None, :], H, 1), 2, 0)          # (2, H flips, H)
        Z[0, idx, idx] = 1.0; Z[1, idx, idx] = 0.0
        Z = np.repeat(Z[:, :, None, :], REPS, 2)                            # (2, H, REPS, H)
        for k in range(l + 1, L):
            p = sig((Z @ W[k].T + bias(net, k, ctx)) / NOISE)
            u = rng.random(p.shape[1:])
            Z = (u[None] < p).astype(float)
        po = sig((Z @ Wo.T + bo) / NOISE)
        J.append((po[0] - po[1]).mean(1))                                    # (H, M)
    return J


def local_delta(net, zs, pre, ao):
    """exact flip effect of z_j on p_k (next layer / output) in the current state: D[l] (K, J)"""
    W, b, Wo, bo, _ = net
    D = []
    for l in range(L):
        Wk, a = (W[l + 1], pre[l + 1]) if l < L - 1 else (Wo, ao)
        zj = zs[l]
        D.append(sig((a[:, None] + Wk * (1 - zj[None, :])) / NOISE) - sig((a[:, None] - Wk * zj[None, :]) / NOISE))
    return D


class Stats:
    def __init__(self, R, tau=None):
        self.tau, self.n = tau, 0
        self.b = [np.zeros((H, H, R)) for _ in range(L - 1)] + [np.zeros((M, H, R))]
        self.A = np.zeros((R, R))
        self.psib = [np.full(H, 0.2) for _ in range(L)] + [np.full(M, 0.2)]
        self.tb = [np.zeros(H) for _ in range(L - 1)] + [np.zeros(M)]

    def update(self, zs, ps, po, phi):
        self.n += 1
        r = 1.0 / self.n if self.tau is None else max(1.0 / self.n, 1.0 / self.tau)
        self.A += r * (phi.T @ phi / B - self.A)
        allp = ps + [po]
        for l in range(L):
            t = zs[l + 1] if l < L - 1 else po
            nz = (zs[l] - ps[l]) / (self.psib[l] if NORM == "bar" else np.maximum(ps[l] * (1 - ps[l]), 0.02))
            tc = t - self.tb[l]
            self.b[l] += r * (np.einsum("bk,bj,br->kjr", tc, nz, phi) / B - self.b[l])
            self.tb[l] += r * (t.mean(0) - self.tb[l])
        for l in range(L + 1):
            self.psib[l] += r * ((allp[l] * (1 - allp[l])).mean(0) - self.psib[l])

    def links(self, phi1):
        v = np.linalg.solve(self.A + 1e-4 * np.eye(len(self.A)), phi1)
        return [bl @ v for bl in self.b]


def chain(links):
    Ss = [None] * L
    Ss[L - 1] = links[L - 1].T
    for l in range(L - 2, -1, -1):
        Ss[l] = links[l].T @ Ss[l + 1]
    return Ss


def first_hop(D, Sbar):
    return [D[l].T @ Sbar[l + 1] for l in range(L - 1)] + [D[L - 1].T]


def cos(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


FEATS = {"ctx": 2, "pout": 1 + M, "inp": 1 + NIN, "act": 1 + M}


def feats(name, ctx, x, po, zo):
    n = len(x)
    one = np.ones((n, 1))
    if name == "ctx":
        return np.hstack([one, np.full((n, 1), float(ctx))])
    if name == "pout":
        return np.hstack([one, po])
    if name == "inp":
        return np.hstack([one, x])
    return np.hstack([one, zo])


def run(args):
    seed, steps = args
    rng = np.random.default_rng(seed)
    net = make_net(rng)
    mean = Stats(1)
    wins = {T: Stats(1, T) for T in (50, 200, 1000)}
    fst = {f: Stats(R) for f, R in FEATS.items()}
    Rnd = [rng.normal(size=(H, M)) for _ in range(L)]
    rec, truths, ctxs = {}, [], []
    one = np.ones(1)
    for step in range(steps):
        ctx = (step // BLOCK) % 2
        x = inputs(rng, ctx, B)
        zs, ps, pre, ao, po = forward(net, x, rng, ctx)
        zo = (rng.random(po.shape) < po).astype(float)
        mean.update(zs, ps, po, np.ones((B, 1)))
        for s in wins.values():
            s.update(zs, ps, po, np.ones((B, 1)))
        for f, s in fst.items():
            s.update(zs, ps, po, feats(f, ctx, x, po, zo))
        if step < WARM or step % EVAL_EVERY:
            continue
        z0 = [z[0] for z in zs]; p0 = [p[0] for p in ps]; pre0 = [a[0] for a in pre]
        J = truth(net, z0, rng, ctx)
        truths.append(J); ctxs.append(ctx)
        D = local_delta(net, z0, pre0, ao[0])
        psi_now = [p * (1 - p) for p in p0[1:]] + [po[0] * (1 - po[0])]
        mlinks = mean.links(one)
        Sbar = chain(mlinks)
        est = {"mean": Sbar, "random": Rnd}
        for T, s in wins.items():
            est[f"win{T}"] = chain(s.links(one))
        Dpsi = [mlinks[l] * (psi_now[l] / mean.psib[l + 1])[:, None] for l in range(L)]
        est["fh_psi"] = first_hop(Dpsi, Sbar)
        est["fh_exact"] = first_hop(D, Sbar)
        w200 = wins[200]; wl = w200.links(one)
        est["win200+fh_psi"] = first_hop([wl[l] * (psi_now[l] / w200.psib[l + 1])[:, None] for l in range(L)], chain(wl))
        for f, s in fst.items():
            phi1 = feats(f, ctx, x[:1], po[:1], zo[:1])[0]
            fl = s.links(phi1)
            est[f"{f}_full"] = chain(fl)
            est[f"{f}_cheap"] = chain(mlinks[:L - 1] + [fl[L - 1]])
        for f in ("ctx", "inp"):   # option 3 (full) for the slow S beyond + option 2 on the first hop
            sf = fst[f]
            fl = sf.links(feats(f, ctx, x[:1], po[:1], zo[:1])[0])
            Sf = chain(fl)
            est[f"{f}_full+fh_exact"] = first_hop(D, Sf)
            est[f"{f}_full+fh_psi"] = first_hop([fl[l] * (psi_now[l] / sf.psib[l + 1])[:, None] for l in range(L)], Sf)
        pl = fst["pout"].links(feats("pout", ctx, x[:1], po[:1], zo[:1])[0])
        Sp = chain(mlinks[:L - 1] + [pl[L - 1]])
        Dp = [mlinks[l] * (psi_now[l] / mean.psib[l + 1])[:, None] for l in range(L - 1)] + [pl[L - 1]]
        est["pout_cheap+fh_psi"] = first_hop(Dp, Sp)
        Sx = [None] * L; Sx[L - 1] = D[L - 1].T
        for l in range(L - 2, -1, -1):
            Sx[l] = D[l].T @ Sx[l + 1]
        est["chain_exact"] = Sx
        for k, Ss in est.items():
            rec.setdefault(k, []).append([cos(Ss[l], J[l]) for l in range(L)])
    out = {k: np.mean(v, 0) for k, v in rec.items()}
    Jm = [np.mean([J[l] for J in truths], 0) for l in range(L)]
    ctxs = np.array(ctxs)
    Jc = {c: [np.mean([truths[i][l] for i in np.flatnonzero(ctxs == c)], 0) for l in range(L)] for c in (0, 1)}
    out["oracle_mean"] = np.mean([[cos(Jm[l], J[l]) for l in range(L)] for J in truths], 0)
    out["oracle_ctx_mean"] = np.mean([[cos(Jc[c][l], J[l]) for l in range(L)] for J, c in zip(truths, ctxs)], 0)
    return out


if __name__ == "__main__":
    NS = int(sys.argv[1])
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    if len(sys.argv) > 3:
        GATE = float(sys.argv[3])
    if len(sys.argv) > 4:
        NOISE = float(sys.argv[4])
    if len(sys.argv) > 5:
        NORM = sys.argv[5]
    with Pool(min(NS, 16)) as pool:
        res = pool.map(run, [(s, steps) for s in range(NS)])
    print(f"jacobian toy  L {L}  H {H}  M {M}  gate {GATE}  noise {NOISE}  norm {NORM}  steps {steps}  batch {B}  block {BLOCK}  seeds {NS}")
    print("cosine with the per-state Jacobian, layer 1 (bottom) .. layer L (top), mean +- se over seeds")
    order = ["random", "mean", "win1000", "win200", "win50", "fh_psi", "fh_exact", "win200+fh_psi",
             "ctx_cheap", "ctx_full", "pout_cheap", "pout_full", "inp_cheap", "inp_full", "act_cheap", "act_full",
             "pout_cheap+fh_psi", "ctx_full+fh_psi", "ctx_full+fh_exact", "inp_full+fh_psi", "inp_full+fh_exact",
             "chain_exact", "oracle_mean", "oracle_ctx_mean"]
    for k in order:
        a = np.array([r[k] for r in res])
        mu, se = a.mean(0), a.std(0, ddof=1) / np.sqrt(NS)
        print(f"{k:18s} " + "  ".join(f"{mu[l]:.3f} +- {se[l]:.3f}" for l in range(L)), flush=True)
