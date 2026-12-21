"""Does the measured-link Jacobian hold up in a deep, well-conditioned relay stack? (user 2026-12-10)
Architecture modelled on the deep headless stacks (local_config): L layers, each an E sheet (S x S, toroidal) with a local
I sheet (SI x SI). E_{l-1} -> E_l narrow Gaussian kernel (sigma ~0.6 cells: each unit mostly relays the unit below,
"relay" conditioning); E_l -> I_l -> E_l local loop (lateral inhibition); weak lateral E_l -> E_l (breaks the
(layer + time) parity split that pure lag-1 feedforward + 2-loops create); input sheet -> E_1; dense readout E_L -> M outputs.
Every connection has a one-step delay; Bernoulli units p = sig(a / NOISE); context blocks (input left / right half,
optional context bias gate on half of each E sheet).

Truth for unit j of population P in state x(t) (all spikes at t): J[j, m] = sum_{tau=1..HZ} (E[p_out_m(t + tau) | z_j(t) = 1]
- E[.. | z_j(t) = 0]) by intervention (common random numbers, REPS rollouts) - the total future effect on the output.
Measured links (lag 1, every existing synapse): y_kj = (z_j(t) - p_j(t)) / max(psi_j(t), 0.02) x (z_k(t+1) - zbar_k);
least squares on features phi ([1] mean, [1, ctx] context). S = sum over paths up to HZ hops (HZ sweeps of S <- s^T S + out).
Estimators (cosine with the truth, per E layer):
  mean        measured links, plain mean
  fh_psi      first hop: mean link x psi_k(t+1) / psibar_k, mean S beyond (option 2 with the psi ratio)
  fh_exact    first hop: exact local flip effect of z_j(t) on p_k(t+1) in the current state, mean S beyond (option 2)
  ctx_full    context-conditioned links;  ctx_full+fh_exact
  random      random feedback (DFA)
  oracle_mean / oracle_ctx_mean  mean of the true J over states / per context (ceilings for state-free estimates)
Usage: python deep_jacobian_toy.py seeds L[,L...] [steps] [gate]      (calibrate: python deep_jacobian_toy.py cal L)
"""
import sys
import numpy as np
from multiprocessing import Pool

S, SI, M = 10, 5, 2
NOISE = 0.5
P = dict(ee=1.9, ee_sigma=0.6, ee_r=1.5, ei=1.2, ei_sigma=1.2, ei_r=2.5, ie=2.2, ie_sigma=1.2, ie_r=2.5,
         inp=2.0, lat=0.6, lat_sigma=0.8, lat_r=1.5, inp_sigma=0.6, inp_r=1.5, bE=-1.3, bI=-1.0, out=1.5)
GATE = 0.0
B, BLOCK, REPS, WARM = 16, int(__import__("os").environ.get("TOY_BLOCK", 400)), 32, 600   # TOY_BLOCK: context block length
LW = 4   # coarse link lag window beyond the forward distance
TDW = None   # window of the bootstrapped counterfactual backward pass (None: 2 L)
DSET = np.array([2, 3, 4, 5, 6])   # coarse feedback link lengths in layers (mean 4)
DT = np.float32


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def coords(n, ref):
    g = (np.arange(n) + 0.5) * ref / n - 0.5
    X, Y = np.meshgrid(g, g, indexing="ij")
    return np.stack([X.ravel(), Y.ravel()], 1)


def kernel(rng, src_xy, tgt_xy, scale, sigma, r):
    d = np.abs(tgt_xy[:, None, :] - src_xy[None, :, :])
    d = np.minimum(d, S - d)
    d2 = (d ** 2).sum(-1)
    mask = d2 <= r * r
    w = scale * np.exp(-d2 / (2 * sigma ** 2)) * np.exp(0.2 * rng.normal(size=d2.shape))
    return w * mask, mask


def make_net(rng, L):
    exy, ixy = coords(S, S), coords(SI, S)
    pops = ["IN"] + [f"{k}{l}" for l in range(1, L + 1) for k in ("E", "I")]
    size = {p: (SI * SI if p[0] == "I" and p != "IN" else S * S) for p in pops}
    conns = []   # (src, tgt, W signed, mask)
    for l in range(1, L + 1):
        src = "IN" if l == 1 else f"E{l - 1}"
        w, m = kernel(rng, exy, exy, P["inp"] if l == 1 else P["ee"], P["inp_sigma"] if l == 1 else P["ee_sigma"],
                      P["inp_r"] if l == 1 else P["ee_r"])
        conns.append((src, f"E{l}", w, m))
        w, m = kernel(rng, exy, exy, P["lat"], P["lat_sigma"], P["lat_r"])   # lateral E -> E (no self): odd loops
        np.fill_diagonal(w, 0.0); np.fill_diagonal(m, False)
        conns.append((f"E{l}", f"E{l}", w, m))
        w, m = kernel(rng, exy, ixy, P["ei"], P["ei_sigma"], P["ei_r"])
        conns.append((f"E{l}", f"I{l}", w, m))
        w, m = kernel(rng, ixy, exy, P["ie"], P["ie_sigma"], P["ie_r"])
        conns.append((f"I{l}", f"E{l}", -w, m))
    Wo = rng.normal(0, P["out"] / np.sqrt(S * S), (M, S * S))
    bias = {p: (P["bE"] if p[0] == "E" else P["bI"]) * np.ones(size[p]) for p in pops if p != "IN"}
    gate = {f"E{l}": GATE * np.where(rng.random(S * S) < 0.5, 1.0, -1.0) for l in range(1, L + 1)}
    return dict(L=L, pops=pops, size=size, conns=conns, Wo=Wo, bias=bias, gate=gate)


def in_rate(ctx):
    r = np.full((S, S), 0.05)
    if ctx == 0:
        r[:, : S // 2] = 0.4
    else:
        r[:, S // 2:] = 0.4
    return r.ravel()


def preact(net, z, ctx):
    """pre-activations of every non-input population at t+1 from spikes z (dict of (..., n)) at t"""
    a = {}
    for p in net["pops"][1:]:
        a[p] = net["bias"][p] + (net["gate"][p] * (1 if ctx else -1) if p in net["gate"] else 0.0)
    for src, tgt, W, _ in net["conns"]:
        a[tgt] = a[tgt] + z[src] @ W.T
    return a


def step(net, z, ctx, rng, u=None):
    a = preact(net, z, ctx)
    pnew, znew = {}, {}
    for p in net["pops"][1:]:
        pnew[p] = sig(a[p] / NOISE)
        uu = rng.random(pnew[p].shape) if u is None else u[p]
        znew[p] = (uu < pnew[p]).astype(DT)
        net.setdefault("_u", {})[p] = uu          # the realised noise draws (for the counterfactual links)
    return a, pnew, znew


def p_out(net, z):
    return sig((z[f"E{net['L']}"] @ net["Wo"].T) / NOISE)


def layer_of(p):
    return 0 if p == "IN" else int(p[1:])


def truth(net, z0, ctx, pop, HZ, rng):
    """z0: dict of (n,) spikes at t. Returns (n_pop, M) total future effect on p_out over HZ steps.
    Populations below the flipped layer are identical in all branches: simulated once per rollout (REPS rows);
    the flipped layer and above get 2 x n x REPS rows (common random numbers across branches and flips)."""
    n, lp = net["size"][pop], layer_of(pop)
    up = [q for q in net["pops"] if layer_of(q) >= lp]
    z = {}
    for q in net["pops"]:
        if q in up:
            zz = np.broadcast_to(z0[q], (2, n, REPS, net["size"][q])).copy()
            if q == pop:
                idx = np.arange(n)
                zz[0, idx, :, idx] = 1.0
                zz[1, idx, :, idx] = 0.0
            z[q] = zz.reshape(2 * n, REPS, -1)
        else:
            z[q] = np.broadcast_to(z0[q], (REPS, net["size"][q])).copy()
    rin = in_rate(ctx)
    acc = np.zeros((2 * n, REPS, M))
    for tau in range(HZ):
        a = preact(net, z, ctx)
        acc += p_out(net, z)
        znew = {}
        for q in net["pops"][1:]:
            u = rng.random((REPS, net["size"][q]))
            znew[q] = (u < sig(a[q] / NOISE)).astype(DT)
            if q in up and znew[q].ndim == 2:
                znew[q] = np.broadcast_to(znew[q], (2 * n, REPS, net["size"][q])).copy()
        znew["IN"] = (rng.random((REPS, S * S)) < rin).astype(DT)
        if "IN" in up:
            znew["IN"] = np.broadcast_to(znew["IN"], (2 * n, REPS, S * S)).copy()
        z = znew
    acc = acc.reshape(2, n, REPS, M).mean(2)
    return acc[0] - acc[1]


def first_order(net, z0, ctx, HZ, rng, reps=REPS):
    """first-order expected effect per state: REPS unflipped rollouts from z0; along each, the counterfactual return
    G_j(t) = [j in E_L] e_out_j(t) + sum_k e_kj(t) G_k(t+1) (exact single-flip effects under the realised draws),
    zero beyond the horizon; averaged over rollouts. Returns {pop: (n, M)}"""
    z = {q: np.broadcast_to(z0[q], (reps, net["size"][q])).copy() for q in net["pops"]}
    rin = in_rate(ctx)
    steps = []
    EL = f"E{net['L']}"
    for tau in range(HZ):
        a = preact(net, z, ctx)
        u = {q: rng.random((reps, net["size"][q])) for q in net["pops"][1:]}
        es = []
        for (src, tgt, W, _) in net["conns"]:
            if src == "IN":
                es.append(None); continue
            zj = z[src]
            th = (NOISE * np.log(u[tgt] / (1 - u[tgt])))[:, :, None]
            ak = a[tgt][:, :, None]
            es.append((ak + W[None] * (1 - zj[:, None, :]) > th).astype(DT) - (ak - W[None] * zj[:, None, :] > th))
        zj, Wo = z[EL], net["Wo"]
        ao = (zj @ Wo.T)[:, :, None]
        eo = sig((ao + Wo[None] * (1 - zj[:, None, :])) / NOISE) - sig((ao - Wo[None] * zj[:, None, :]) / NOISE)
        steps.append((es, eo))
        znew = {q: (u[q] < sig(a[q] / NOISE)).astype(DT) for q in net["pops"][1:]}
        znew["IN"] = (rng.random((reps, S * S)) < rin).astype(DT)
        z = znew
    G = {q: np.zeros((reps, net["size"][q], M)) for q in net["pops"][1:]}
    for es, eo in reversed(steps):
        Gn = {q: np.zeros_like(v) for q, v in G.items()}
        Gn[EL] += eo.transpose(0, 2, 1)
        for (src, tgt, _, _), e in zip(net["conns"], es):
            if src != "IN":
                Gn[src] += np.einsum("bkj,bkm->bjm", e, G[tgt])
        G = Gn
    return {q: v.mean(0) for q, v in G.items()}


class Stats:
    def __init__(self, net, R):
        self.net, self.R, self.n = net, R, 0
        self.b = [np.zeros(W.shape + (R,)) for (_, _, W, _) in net["conns"]]
        self.bo = np.zeros((M, S * S, R))
        self.A = np.zeros((R, R))
        self.tb = {p: np.full(net["size"][p], 0.2) for p in net["pops"]}
        self.psib = {p: np.full(net["size"][p], 0.2) for p in net["pops"]}
        self.psibo = np.full(M, 0.2)

    def update(self, z, p, znew, pnew, po_new, phi):
        self.n += 1
        r = 1.0 / self.n
        self.A += r * (phi.T @ phi / B - self.A)
        for i, (src, tgt, W, m) in enumerate(self.net["conns"]):
            if src == "IN":
                continue
            nz = (z[src] - p[src]) / np.maximum(p[src] * (1 - p[src]), 0.02)
            tc = znew[tgt] - self.tb[tgt]
            self.b[i] += r * (np.einsum("bk,bj,br->kjr", tc, nz, phi) / B * m[:, :, None] - self.b[i])
        EL = f"E{self.net['L']}"
        nz = (z[EL] - p[EL]) / np.maximum(p[EL] * (1 - p[EL]), 0.02)
        self.bo += r * (np.einsum("bk,bj,br->kjr", po_new - po_new.mean(0), nz, phi) / B - self.bo)
        self.psibo += r * ((po_new * (1 - po_new)).mean(0) - self.psibo)
        for q in self.net["pops"][1:]:
            self.tb[q] += r * (znew[q].mean(0) - self.tb[q])
            self.psib[q] += r * ((pnew[q] * (1 - pnew[q])).mean(0) - self.psib[q])

    def links(self, phi1):
        v = np.linalg.solve(self.A + 1e-6 * np.eye(self.R), phi1)
        return [b @ v for b in self.b], self.bo @ v


class CF:
    """Deterministic counterfactual links (user 2026-12-10): spiking or not is the action; each step the synapse computes
    exactly, under the realised noise draw of its target, whether flipping its own action would flip the target's next
    spike: e_kj = [a_k + w_kj (1 - z_j) > th_k] - [a_k - w_kj z_j > th_k] (th_k = NOISE logit(u_k)). Dense: every spike
    and every silence counts every step (each is an exact, unbiased answer). The link is the running mean of e
    (no regression on noise)."""
    def __init__(self, net, window=None):
        self.net, self.n = net, 0
        self.b = [np.zeros(W.shape) for (_, _, W, _) in net["conns"]]
        self.bo = np.zeros((M, S * S))
        # bootstrapped version: per-neuron slow estimate Sb = running mean of the counterfactual return
        # G_j(t) = [j in E_L] e_out_j(t) + sum_k e_kj(t) G_k(t+1), computed backwards over windows of `window` steps
        # (= one-hop messages arriving with a delay) and bootstrapped with Sb at the window end
        self.window, self.buf, self.nb = window, [], 0
        self.Sb = {p: np.zeros((net["size"][p], M)) for p in net["pops"][1:]}

    def backward(self):
        net = self.net
        EL = f"E{net['L']}"
        Bn = self.buf[0][1].shape[0]
        G = {p: np.broadcast_to(v, (Bn,) + v.shape).copy() for p, v in self.Sb.items()}
        for es, eo in reversed(self.buf):
            Gn = {p: np.zeros_like(v) for p, v in G.items()}
            Gn[EL] += eo.transpose(0, 2, 1)
            for (src, tgt, _, _), e in zip(net["conns"], es):
                if src != "IN":
                    Gn[src] += np.einsum("bkj,bkm->bjm", e, G[tgt])
            G = Gn
            self.nb += 1
            r = 1.0 / self.nb
            for p in self.Sb:
                self.Sb[p] += r * (G[p].mean(0) - self.Sb[p])
        self.buf = []

    def update(self, z, a, rng):
        self.n += 1
        r = 1.0 / self.n
        u = self.net["_u"]
        es = []
        for i, (src, tgt, W, m) in enumerate(self.net["conns"]):
            if src == "IN":
                es.append(None)
                continue
            zj = z[src]
            th = (NOISE * np.log(u[tgt] / (1 - u[tgt])))[:, :, None]
            ak = a[tgt][:, :, None]
            e = ((ak + W[None] * (1 - zj[:, None, :]) > th).astype(DT) - (ak - W[None] * zj[:, None, :] > th))
            self.b[i] += r * (e.mean(0) - self.b[i])
            es.append(e)
        EL = f"E{self.net['L']}"
        zj, Wo = z[EL], self.net["Wo"]
        ao = (zj @ Wo.T)[:, :, None]
        e = sig((ao + Wo[None] * (1 - zj[:, None, :])) / NOISE) - sig((ao - Wo[None] * zj[:, None, :]) / NOISE)
        self.bo += r * (e.mean(0) - self.bo)
        if self.window:
            self.buf.append((es, e))
            if len(self.buf) >= self.window:
                self.backward()


def sweep(net, links, lo, HZ):
    """S over paths up to HZ hops: S_src = sum_conn s^T S_tgt (+ output link for E_L)"""
    EL = f"E{net['L']}"
    Sv = {p: np.zeros((net["size"][p], M)) for p in net["pops"]}
    for _ in range(HZ):
        new = {p: np.zeros_like(v) for p, v in Sv.items()}
        new[EL] = new[EL] + lo.T
        for (src, tgt, _, _), s in zip(net["conns"], links):
            if src != "IN":
                new[src] = new[src] + s.T @ Sv[tgt]
        Sv = new
    return Sv


def first_hop(net, pop, D, Do, Sbar):
    """D: per conn local matrices (K, J) for conns out of pop; Do (M, n) output link if pop = E_L"""
    out = np.zeros((net["size"][pop], M))
    for (src, tgt, _, _), d in zip(net["conns"], D):
        if src == pop:
            out += d.T @ Sbar[tgt]
    if pop == f"E{net['L']}":
        out += Do.T
    return out


def cos(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def eval_layers(L):
    return sorted(set([1, max(1, L // 4), max(1, L // 2), max(1, 3 * L // 4), L]))


def run(args):
    seed, L, steps, n_eval = args
    rng = np.random.default_rng(seed)
    net = make_net(rng, L)
    HZ = L + 4   # the S sweeps; truth per layer uses its own horizon L - l + 5
    mean, cst = Stats(net, 1), Stats(net, 2)
    cf = CF(net, window=TDW if TDW else 2 * L)
    z = {p: (rng.random((B, net["size"][p])) < 0.1).astype(DT) for p in net["pops"]}
    p = {q: np.full((B, net["size"][q]), 0.1) for q in net["pops"]}
    layers = eval_layers(L)
    eval_steps = set(np.linspace(WARM, steps - 1, n_eval).astype(int))
    rec, truths, ctxs, rates = {}, [], [], []
    Rnd = {l: rng.normal(size=(S * S, M)) for l in layers}
    # coarse feedback network (user 2026-12-10): feedback-only links of length d (DSET, mean 4 layers) from E_{l+d} to E_l;
    # each link learns the lag-d block of the Jacobian (noise regression of the sender's spikes over tau in [d, d + LW]
    # on the receiver's noise score); the coarse S is chained over these long hops (L / 4 jumps instead of L hops),
    # the two layers next to the output use the exact first hop; fh+coarse = exact first hop into the coarse S
    n = S * S
    top = [L - 1, L] if L >= 4 else []
    low = list(range(1, L - 1)) if top else []
    Cl = {(l, min(l + d, L)): np.zeros((n, n)) for l in low for d in DSET}
    masks = {}
    for K in (4, 16):
        for l in low:
            pick_t = np.minimum(l + rng.choice(DSET, (n, K)), L)
            pick_k = rng.integers(0, n, (n, K))
            for lt in sorted(set(pick_t.ravel())):
                m = np.zeros((n, n), bool)
                jj, kk = np.nonzero(pick_t == lt)
                m[pick_k[jj, kk], jj] = True
                masks[(K, l, lt)] = m
    pending = None
    hist = []   # per step: dict E layer -> noise score (B, n)
    nlong = 0
    for t in range(steps):
        ctx = (t // BLOCK) % 2
        a, pnew, znew = step(net, z, ctx, rng)
        rin = in_rate(ctx)
        pnew["IN"] = np.broadcast_to(rin, (B, S * S))
        znew["IN"] = (rng.random((B, S * S)) < rin).astype(DT)
        po_new = p_out(net, z)
        if top:
            hist.append({l: (z[f"E{l}"] - p[f"E{l}"]) / np.maximum(p[f"E{l}"] * (1 - p[f"E{l}"]), 0.02) for l in low})
            if len(hist) > L + LW + 1:
                hist.pop(0)
            nlong += 1
            for (l, lt), Cm in Cl.items():
                d = lt - l
                if len(hist) <= d + LW:
                    continue
                nzs = sum(hist[-1 - tau][l] for tau in range(d, d + LW + 1))
                tc = z[f"E{lt}"] - mean.tb[f"E{lt}"]
                Cm += (tc.T @ nzs / B - Cm) / nlong
        mean.update(z, p, znew, pnew, po_new, np.ones((B, 1)))
        cf.update(z, a, rng)
        cst.update(z, p, znew, pnew, po_new, np.hstack([np.ones((B, 1)), np.full((B, 1), float(ctx))]))
        if pending is not None:
            # two hops in the current state (user 2026-12-10): each target k computes its own first-hop estimate at t+1
            # from the realised state (its targets' membranes), sends it back one hop; j combines with its D(t)
            D_t, Do_t, Js, ml_p, mo_p = pending
            z1 = {q: z[q][0] for q in net["pops"]}
            a1 = {q: a[q][0] for q in a}
            D1 = []
            for (src, tgt, W, _) in net["conns"]:
                zj, ak = z1[src], a1[tgt]
                D1.append(sig((ak[:, None] + W * (1 - zj[None, :])) / NOISE) - sig((ak[:, None] - W * zj[None, :]) / NOISE))
            ao1 = z1[f"E{L}"] @ net["Wo"].T
            Do1 = (sig((ao1[:, None] + net["Wo"] * (1 - z1[f"E{L}"][None, :])) / NOISE)
                   - sig((ao1[:, None] - net["Wo"] * z1[f"E{L}"][None, :]) / NOISE))
            for l, J in Js.items():
                hz = L - l + 5
                Sb2 = sweep(net, ml_p, mo_p, max(hz - 2, 1))
                S1 = {q: first_hop(net, q, D1, Do1, Sb2) for q in net["pops"][1:]}
                est2 = first_hop(net, f"E{l}", D_t, Do_t, S1)
                rec.setdefault("fh2", {}).setdefault(l, []).append(cos(est2, J))
            pending = None
        if t in eval_steps:
            z0 = {q: z[q][0] for q in net["pops"]}
            a0 = {q: a[q][0] for q in a}
            rates.append([z[f"E{l}"].mean() for l in range(1, L + 1)])
            ml, mo = mean.links(np.ones(1))
            cl, co = cst.links(np.array([1.0, float(ctx)]))
            cache = {}

            def sw(kind, hops):   # S over paths up to `hops` hops (matched to each layer's truth horizon)
                if (kind, hops) not in cache:
                    cache[(kind, hops)] = (sweep(net, ml, mo, hops) if kind == "m" else sweep(net, cl, co, hops)
                                           if kind == "c" else sweep(net, cf.b, cf.bo, hops))
                return cache[(kind, hops)]
            # exact local flip effects for every connection, in the current state
            D, Dpsi = [], []
            for (src, tgt, W, _), s in zip(net["conns"], ml):
                zj = z0[src]
                ak = a0[tgt]
                D.append(sig((ak[:, None] + W * (1 - zj[None, :])) / NOISE) - sig((ak[:, None] - W * zj[None, :]) / NOISE))
                pk = sig(ak / NOISE)
                Dpsi.append(s * (pk * (1 - pk) / mean.psib[tgt])[:, None])
            EL = f"E{L}"
            ao = z0[EL] @ net["Wo"].T
            Do = sig((ao[:, None] + net["Wo"] * (1 - z0[EL][None, :])) / NOISE) - sig((ao[:, None] - net["Wo"] * z0[EL][None, :]) / NOISE)
            po0 = sig(ao / NOISE)
            Stop = {lt: first_hop(net, f"E{lt}", D, Do, sw("m", L - lt + 4)) for lt in top}
            Slong = {}
            for K in (4, 16, None):
                Sc = {f"E{lt}": Stop[lt] for lt in top}
                for l in sorted(low, reverse=True):     # coarse sweep, top down over the long links
                    acc, wsum = np.zeros((n, M)), np.zeros(n)
                    for (l_, lt), Cm in Cl.items():
                        if l_ != l:
                            continue
                        m = np.ones((n, n), bool) if K is None else masks.get((K, l, lt), np.zeros((n, n), bool))
                        cnt = m.sum(0)
                        if not cnt.any():
                            continue
                        acc += ((Cm * m).T @ Sc[f"E{lt}"]) * (n / np.maximum(cnt, 1))[:, None] * (cnt > 0)[:, None]
                        wsum += (cnt > 0)
                    Sc[f"E{l}"] = acc / np.maximum(wsum, 1)[:, None]
                Slong[K] = Sc
            Tr = {}
            for l in layers:
                pop = f"E{l}"
                hz = L - l + 5
                J = truth(net, z0, ctx, pop, hz, rng)
                Tr[l] = J
                Sbar = sw("m", hz - 1)
                est = {"random": Rnd[l], "mean": sw("m", hz)[pop], "ctx_full": sw("c", hz)[pop],
                       "fh_exact": first_hop(net, pop, D, Do, Sbar),
                       "fh_psi": first_hop(net, pop, Dpsi, mo * (po0 * (1 - po0) / mean.psibo)[:, None], Sbar),
                       "ctx_full+fh_exact": first_hop(net, pop, D, Do, sw("c", hz - 1)),
                       "cf_mean": sw("f", hz)[pop], "fh+cf": first_hop(net, pop, D, Do, sw("f", hz - 1)),
                       "td_cf": cf.Sb[pop], "fh+td_cf": first_hop(net, pop, D, Do, cf.Sb),
                       "first_order_ref": first_order(net, z0, ctx, hz, rng)[pop]}
                for K, name in ((4, "4"), (16, "16"), (None, "_all")):
                    if not top:
                        continue
                    est["coarse" + name] = Slong[K][pop]
                    Sh = dict(Sbar); Sh.update(Slong[K])
                    est["fh+coarse" + name] = first_hop(net, pop, D, Do, Sh)
                for k, v in est.items():
                    rec.setdefault(k, {}).setdefault(l, []).append(cos(v, J))
                rec.setdefault("_normJ", {}).setdefault(l, []).append(float(np.linalg.norm(J)))
            truths.append(Tr); ctxs.append(ctx)
            pending = (D, Do, dict(Tr), ml, mo)
        z, p = znew, pnew
    out = {k: {l: float(np.mean(v)) for l, v in d.items()} for k, d in rec.items()}
    ctxs = np.array(ctxs)
    om, oc = {}, {}
    for l in layers:
        Jm = np.mean([T[l] for T in truths], 0)
        Jc = {c: np.mean([truths[i][l] for i in np.flatnonzero(ctxs == c)], 0) for c in (0, 1) if (ctxs == c).any()}
        om[l] = float(np.mean([cos(Jm, T[l]) for T in truths]))
        oc[l] = float(np.mean([cos(Jc[c], T[l]) for T, c in zip(truths, ctxs)]))
    out["oracle_mean"], out["oracle_ctx_mean"] = om, oc
    # state-free check: each learned average against the mean of the true J over the evaluated states
    ml, mo = mean.links(np.ones(1))
    Sm, Sf = sweep(net, ml, mo, L + 4), sweep(net, cf.b, cf.bo, L + 4)
    for name, Sx in (("vs_mean:noise_chain", Sm), ("vs_mean:cf_chain", Sf), ("vs_mean:td_cf", cf.Sb)):
        out[name] = {l: cos(Sx[f"E{l}"], np.mean([T_[l] for T_ in truths], 0)) for l in layers}
    out["_rates"] = np.mean(rates, 0).tolist()
    return out


def calibrate(L):
    rng = np.random.default_rng(0)
    net = make_net(rng, L)
    z = {p: (rng.random((B, net["size"][p])) < 0.1).astype(DT) for p in net["pops"]}
    rs = []
    for t in range(300):
        ctx = (t // 100) % 2
        _, _, znew = step(net, z, ctx, rng)
        znew["IN"] = (rng.random((B, S * S)) < in_rate(ctx)).astype(DT)
        z = znew
        if t > 100:
            rs.append([z[f"E{l}"].mean() for l in range(1, L + 1)] + [z[f"I{l}"].mean() for l in range(1, L + 1)])
    rs = np.mean(rs, 0)
    print("E rates", np.round(rs[:L], 3))
    print("I rates", np.round(rs[L:], 3))
    z0 = {q: z[q][0] for q in net["pops"]}
    for l in eval_layers(L):
        J = truth(net, z0, ctx, f"E{l}", L + 4, rng)
        print(f"layer {l}: |J| {np.linalg.norm(J):.3f}  mean |J_j| {np.abs(J).mean():.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "cal":
        calibrate(int(sys.argv[2]))
        sys.exit()
    NS = int(sys.argv[1])
    Ls = [int(x) for x in sys.argv[2].split(",")]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
    if len(sys.argv) > 4:
        GATE = float(sys.argv[4])
    n_eval = int(sys.argv[5]) if len(sys.argv) > 5 else 30
    for L in Ls:
        with Pool(min(NS, 16)) as pool:
            res = pool.map(run, [(s, L, steps, n_eval) for s in range(NS)])
        layers = eval_layers(L)
        print(f"deep jacobian  L {L}  sheet {S}x{S} + I {SI}x{SI}  noise {NOISE}  gate {GATE}  steps {steps}  seeds {NS}  "
              f"HZ L-l+5  params {P}")
        print("E rates per layer", np.round(np.mean([r["_rates"] for r in res], 0), 3).tolist())
        print("cosine with the truth per E layer " + " ".join(f"L{l}" for l in layers))
        for k in ("random", "mean", "fh_psi", "fh_exact", "ctx_full", "ctx_full+fh_exact", "cf_mean", "fh+cf", "td_cf", "fh+td_cf", "fh2", "first_order_ref", "coarse4", "coarse16", "coarse_all",
                  "fh+coarse4", "fh+coarse16", "fh+coarse_all", "oracle_mean",
                  "oracle_ctx_mean", "vs_mean:noise_chain", "vs_mean:cf_chain", "vs_mean:td_cf", "_normJ"):
            if k not in res[0]:
                continue
            a = np.array([[r[k][l] for l in layers] for r in res])
            mu, se = a.mean(0), a.std(0, ddof=1) / np.sqrt(NS)
            print(f"{k:18s} " + "  ".join(f"{m:.3f}+-{e:.3f}" for m, e in zip(mu, se)), flush=True)
