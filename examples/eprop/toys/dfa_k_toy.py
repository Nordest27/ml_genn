"""Short-reach credit toy: relay (prop) vs DFA limited to k layers below the output.

Task: parity of 3 input bits, shown as Poisson spikes for T steps. L feedforward ALIF layers with escape noise,
two output LIF neurons; the action is the output with more spikes; reward 1 if correct. Output weights learn from
their own spikes (delta x e x z, biased). Hidden layers get a learning signal Lsig_j(t); dW = lr * delta *
sum_t eFiltered_ji(t) Lsig_j(t) (Adam). delta = r - running baseline.

Hidden signal variants (the output signal is its spike vector s(t) = z_out(t)):
  frozen       no hidden learning
  sym          lag-free routed: L_top = W_out^T s(t), L_l = W_{l+1}^T (psi_{l+1} L_{l+1})(t) (same step)
  prop         one-step lag per hop, held bounded L (kappa), psi smoothed (psi_decay), per-hop gain
  dfa          L_l = B_l^T s(t) for layers within k of the output (fixed random B, no lag); beyond: no signal
  dfa_ad       as dfa, B_l adapts toward Cov(zdev_l, zdev_out)
Usage: python dfa_k_toy.py  (runs the grid, prints mean +- sem of last-10% accuracy)
"""
import sys
import numpy as np
from multiprocessing import Pool

H, NIN, T, B = 24, 12, 16, 32
ALPHA, RHO, BETA_A, THR, NOISE = 0.8, 0.95, 0.5, 1.0, 0.3
KAPPA_E = 0.8                    # eligibility low-pass (eFiltered)


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class Adam:
    def __init__(self, shape, lr):
        self.m, self.v, self.t, self.lr = np.zeros(shape), np.zeros(shape), 0, lr

    def step(self, w, g):          # ascent on g
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        mh, vh = self.m / (1 - 0.9 ** self.t), self.v / (1 - 0.999 ** self.t)
        w += self.lr * mh / (np.sqrt(vh) + 1e-8)


def run(args):
    variant, L, k, seed, episodes, lr, opts = args
    rng = np.random.default_rng(seed)
    sizes = [NIN] + [H] * L
    W = [rng.normal(0, 1.5 / np.sqrt(sizes[l]), (sizes[l + 1], sizes[l])) for l in range(L)]
    Wo = rng.normal(0, 1.5 / np.sqrt(H), (2, H))
    Bfb = [rng.normal(0, 1.0 / np.sqrt(2), (2, H)) for _ in range(L)]    # DFA links out -> layer l
    if variant == "dfa_ad":
        Bfb = [np.zeros((2, H)) for _ in range(L)]
    # local DFA: sender layer m (0..L-1 hidden, L = output) -> layer l, 0 < m - l <= k, fixed random links
    Bl = {(m, l): rng.normal(0, 1.0 / np.sqrt(2 if m == L else H), (2 if m == L else H, H))
          for m in range(L + 1) for l in range(L) if 0 < m - l <= k}
    own_w, relay = opts.get("own", 0.0), opts.get("relay", False)
    # noise Jacobian: J[l] estimates d p_(l+1) / d z_l (J[L-1]: output) from the sampling noise z - p
    J = [np.zeros((2 if l == L - 1 else H, H)) for l in range(L)]
    C = [np.zeros_like(j) for j in J]
    Vn = [np.full(H, 0.05) for _ in range(L)]
    pm = [np.full(2 if l == L - 1 else H, 0.1) for l in range(L)]
    eta_j = opts.get("eta_j", 0.002)
    opt = [Adam(w.shape, lr) for w in W]
    opto = Adam(Wo.shape, lr)
    base = 0.5
    acc = []
    kappa, gain, psid = opts.get("kappa", 0.5), opts.get("gain", 1.0), opts.get("psi_decay", 0.8)
    bound = 5.0
    reach = [L - 1 - l < k for l in range(L)]                            # layer l within k hops of the output
    for ep in range(episodes // B):
        bits = rng.integers(0, 2, (B, 3))
        target = bits.sum(1) % 2
        rate = np.concatenate([bits, 1 - bits, bits, 1 - bits], 1) * 0.4     # (B, 12)
        v = [np.zeros((B, H)) for _ in range(L)]
        a = [np.zeros((B, H)) for _ in range(L)]
        z = [np.zeros((B, H)) for _ in range(L)]
        zbar = [np.zeros((B, sizes[l])) for l in range(L)]
        eps = [np.zeros((B, H, sizes[l])) for l in range(L)]
        ef = [np.zeros((B, H, sizes[l])) for l in range(L)]
        vo, zo, zbo = np.zeros((B, 2)), np.zeros((B, 2)), np.zeros((B, H))
        efo = np.zeros((B, 2, H))
        gW = [np.zeros((B,) + w.shape) for w in W]
        gWo = np.zeros((B, 2, H))
        held = [np.zeros((B, H)) for _ in range(L)]
        sent = [np.zeros((B, H)) for _ in range(L)]          # what layer l sent last step (prop)
        psis = [np.zeros((B, H)) for _ in range(L)]
        so_prev = np.zeros((B, 2))
        count = np.zeros((B, 2))
        zmean = [np.full((B, H), 0.1) for _ in range(L)]
        zom = np.full((B, 2), 0.1)
        covacc = [np.zeros((2, H)) for _ in range(L)]
        out = [np.zeros((B, H)) for _ in range(L)]           # what hidden layer m sends (arrives next step)
        for t in range(T):
            x = (rng.random((B, NIN)) < rate).astype(float)
            inp = x
            psi, pl = [], []
            for l in range(L):
                zbar[l] = ALPHA * zbar[l] + inp
                v[l] = ALPHA * v[l] + inp @ W[l].T - z[l] * THR
                A = THR + BETA_A * a[l]
                p = sig((v[l] - A) / NOISE)
                ps = p * (1 - p) / NOISE
                z[l] = (rng.random((B, H)) < p).astype(float)
                pl.append(p)
                # ALIF eligibility: e = psi (zbar - beta eps), eps = psi zbar + (rho - psi beta) eps
                e = ps[:, :, None] * (zbar[l][:, None, :] - BETA_A * eps[l])
                eps[l] = ps[:, :, None] * zbar[l][:, None, :] + (RHO - ps * BETA_A)[:, :, None] * eps[l]
                a[l] = RHO * a[l] + z[l]
                ef[l] = KAPPA_E * ef[l] + e
                psi.append(ps)
                inp = z[l]
            zbo = ALPHA * zbo + inp
            vo = ALPHA * vo + inp @ Wo.T - zo * THR
            po = sig((vo - THR) / NOISE)
            pso = po * (1 - po) / NOISE
            zo = (rng.random((B, 2)) < po).astype(float)
            efo = KAPPA_E * efo + pso[:, :, None] * zbo[:, None, :]
            s = zo - zo.mean(1, keepdims=True)                # the output's signal: its spikes, centred over the pair
            gWo += efo * s[:, :, None]
            cen = opts.get("centre", "pair")                  # what the output sends to the hidden layers
            if cen == "own":                                  # each output neuron's spike minus its own running rate
                s = zo - zom
            elif cen == "none":                               # raw spikes (as the arm's motor pools send g at spikes)
                s = zo
            count += zo
            # hidden learning signals
            Ls = [None] * L
            if variant == "sym":
                Lc = s @ Wo
                for l in range(L - 1, -1, -1):
                    psis[l] = psid * psis[l] + (1 - psid) * psi[l] if psid > 0 else psi[l]
                    Ls[l] = Lc
                    if l > 0:
                        Lc = (psis[l] * Lc) @ W[l]
            elif variant == "prop":
                old = [x.copy() for x in sent]                # what each layer sent last step
                for l in range(L - 1, -1, -1):
                    incoming = so_prev @ Wo if l == L - 1 else old[l + 1] @ W[l + 1]
                    prev = kappa * held[l]
                    held[l] = np.clip(prev + incoming, -bound, bound)
                    Ls[l] = held[l]
                    psis[l] = psid * psis[l] + (1 - psid) * psi[l] if psid > 0 else psi[l]
                    sent[l] = gain * psis[l] * (held[l] - prev)   # arrives one layer down next step
            elif variant == "noise_jac":
                post = pl[1:] + [po]
                for l in range(L):
                    nz = z[l] - pl[l]                                   # layer l's sampling noise
                    dp = post[l] - pm[l]
                    C[l] += eta_j * (dp.T @ nz / B - C[l])
                    Vn[l] += eta_j * ((pl[l] * (1 - pl[l])).mean(0) - Vn[l])
                    pm[l] += eta_j * (post[l].mean(0) - pm[l])
                    J[l] = C[l] / Vn[l][None, :]
                Lc = s @ J[L - 1]
                for l in range(L - 1, -1, -1):
                    Ls[l] = Lc
                    if l > 0:
                        Lc = Lc @ J[l - 1]
            elif variant == "ldfa":
                new = []
                for l in range(L):
                    acc_l = s @ Bl[(L, l)] if (L, l) in Bl else None
                    for m in range(l + 1, min(L, l + k + 1)):
                        c = out[m] @ Bl[(m, l)]
                        acc_l = c if acc_l is None else acc_l + c
                    Ls[l] = acc_l
                for m in range(L):
                    o = np.zeros((B, H))
                    if relay and Ls[m] is not None:
                        o = o + psi[m] * Ls[m]
                    if own_w:
                        o = o + own_w * (z[m] - zmean[m])
                    new.append(o)
                out = new
            elif variant in ("dfa", "dfa_ad"):
                for l in range(L):
                    if reach[l]:
                        Ls[l] = s @ Bfb[l]
                if variant == "dfa_ad":
                    zod = zo - zom
                    for l in range(L):
                        covacc[l] += np.einsum("ba,bh->ah", zod, z[l] - zmean[l]) / B
            for l in range(L):
                zmean[l] = 0.95 * zmean[l] + 0.05 * z[l]
                if Ls[l] is not None:
                    gW[l] += ef[l] * Ls[l][:, :, None]
            zom = 0.95 * zom + 0.05 * zo
            so_prev = s
        act = np.argmax(count + 1e-3 * rng.random((B, 2)), 1)
        r = (act == target).astype(float)
        delta = r - base
        base = 0.99 * base + 0.01 * r.mean()
        acc.append(r.mean())
        # output: credit the chosen action's spikes with delta (biased, z-weighted)
        go = (delta[:, None, None] * gWo).mean(0)
        opto.step(Wo, go)
        if variant != "frozen":
            for l in range(L):
                g = (delta[:, None, None] * gW[l]).mean(0)
                if np.any(g):
                    opt[l].step(W[l], g)
        if variant == "dfa_ad":
            for l in range(L):
                Bfb[l] += 0.05 * (covacc[l] / T - Bfb[l])
    n = max(1, len(acc) // 10)
    return float(np.mean(acc[-n:]))


if __name__ == "__main__":
    seeds = range(8)
    eps = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    lr = 1e-2
    grid = []
    for L in (4, 6, 8):
        grid.append(("sym", L, 0, {}))
        grid.append(("prop", L, 0, {}))
        grid.append(("prop", L, 0, {"gain": 0.5, "kappa": 0.2}))
        for k in (1, 2, L):
            grid.append(("dfa", L, k, {}))
        for k in (1, 2):
            grid.append(("ldfa", L, k, {"relay": True}))
            grid.append(("ldfa", L, k, {"own": 0.3}))
            grid.append(("ldfa", L, k, {"relay": True, "own": 0.3}))
    jobs = [(v, L, k, s, eps, lr, o) for (v, L, k, o) in grid for s in seeds]
    with Pool(22) as pool:
        res = pool.map(run, jobs)
    i = 0
    for (v, L, k, o) in grid:
        r = np.array(res[i:i + len(seeds)]); i += len(seeds)
        print(f"L{L} {v:7s} k{k} {o}  {r.mean():.2f} +- {r.std(ddof=1) / np.sqrt(len(r)):.2f}  {np.round(r, 2)}",
              flush=True)
