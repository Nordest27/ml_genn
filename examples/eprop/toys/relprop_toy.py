"""Propagated relevance toy: does the online R track true relevance, and does gating by it help?

Network and task as dfa_k_toy.py (parity of 3 bits, L ALIF layers with escape noise, 2 output neurons), with
known structure: a fraction `dead` of each hidden layer's units have no outgoing weights (masked to 0: true
relevance 0); live units' outgoing weights get a lognormal scale (graded relevance).

Online propagated relevance (as relevance_prop in ml_genn): every step each neuron k that spiked sends g_jk * R_k
to its inputs j (one step late; output neurons send at R 1). Back_j = sum of arrivals; MS_j <- d MS_j +
(1 - d) Back_j^2; R_j = sqrt(MS_j) / scale_l, scale_l fixed per layer to the mean sqrt(MS) after `calib`
episodes (so mean R ~1, as scale 0.3 on the arm).

Truth: ablation with common random numbers - rerun one batch with unit j silenced; relevance_j = mean |change of
the output spike counts|.

Hidden learning rules:
  prop       one-step relay (dfa_k_toy prop: held, kappa, psi_decay)
  reinforce  global: dW = delta * sum_t (z - p) / NOISE * (ALIF eligibility) - every unit, same reward
Normalisation (opts norm): fixed (scale set once at calib) or mean (layer mean every batch)
Gates (opts): learn   per-neuron step size x 2 R^p / (R^p + 1) (p 4)
              send    prop: what a neuron passes on is scaled by its R
Usage: python relprop_toy.py [episodes]
"""
import sys
import numpy as np
from multiprocessing import Pool

H, NIN, T, B = 24, 12, 16, 32
ALPHA, RHO, BETA_A, THR, NOISE = 0.8, 0.95, 0.5, 1.0, 0.3
KAPPA_E = 0.8


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class Adam:
    def __init__(self, shape, lr):
        self.m, self.v, self.t, self.lr = np.zeros(shape), np.zeros(shape), 0, lr

    def step(self, w, g, row_scale=None):          # ascent; row_scale: per-postsynaptic-neuron step size factor
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        mh, vh = self.m / (1 - 0.9 ** self.t), self.v / (1 - 0.999 ** self.t)
        upd = self.lr * mh / (np.sqrt(vh) + 1e-8)
        w += upd if row_scale is None else upd * row_scale[:, None]


class Net:
    def __init__(self, rng, L, dead, spread):
        self.L = L
        sizes = [NIN] + [H] * L
        self.W = [rng.normal(0, 1.5 / np.sqrt(sizes[l]), (sizes[l + 1], sizes[l])) for l in range(L)]
        self.Wo = rng.normal(0, 1.5 / np.sqrt(H), (2, H))
        # outgoing masks / scales of hidden layer l: columns of W[l + 1] (or Wo)
        self.live = [rng.random(H) >= dead for _ in range(L)]
        for l in range(L):
            self.live[l][rng.integers(H)] = True                      # at least one path
            scale = np.exp(spread * rng.normal(size=H)) * self.live[l]
            nxt = self.Wo if l == L - 1 else self.W[l + 1]
            nxt *= scale[None, :]
        self.mask = [None] + [self.live[l - 1][None, :].astype(float) for l in range(1, L)]
        self.masko = self.live[L - 1][None, :].astype(float)

    def apply_masks(self):
        for l in range(1, self.L):
            self.W[l] *= self.mask[l]
        self.Wo *= self.masko


def episode(net, rng_ep, bits, *, silence=None, learn=None):
    """One batch episode. learn: dict with the rule's state (None: evaluation only). Returns spike counts."""
    L, W, Wo = net.L, net.W, net.Wo
    rate = np.concatenate([bits, 1 - bits, bits, 1 - bits], 1) * 0.4
    sizes = [NIN] + [H] * L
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
    sent = [np.zeros((B, H)) for _ in range(L)]
    psis = [np.zeros((B, H)) for _ in range(L)]
    so_prev = np.zeros((B, 2))
    hop = [np.zeros((B, H)) for _ in range(L)]      # relevance hop: what arrives at layer l next step
    count = np.zeros((B, 2))
    for t in range(T):
        x = (rng_ep.random((B, NIN)) < rate).astype(float)
        inp = x
        psi, pl, sgl = [], [], []
        for l in range(L):
            zbar[l] = ALPHA * zbar[l] + inp
            v[l] = ALPHA * v[l] + inp @ W[l].T - z[l] * THR
            p = sig((v[l] - THR - BETA_A * a[l]) / NOISE)
            sgl.append(0.3 * np.maximum(0.0, 1.0 - np.abs(v[l] - THR - BETA_A * a[l])))   # GPU-style surrogate
            ps = p * (1 - p) / NOISE
            u = rng_ep.random((B, H))
            z[l] = (u < p).astype(float)
            if silence is not None and silence[0] == l:
                z[l][:, silence[1]] = 0.0
            pl.append(p)
            if learn is not None:
                e = ps[:, :, None] * (zbar[l][:, None, :] - BETA_A * eps[l])
                eps[l] = ps[:, :, None] * zbar[l][:, None, :] + (RHO - ps * BETA_A)[:, :, None] * eps[l]
                ef[l] = KAPPA_E * ef[l] + e
            a[l] = RHO * a[l] + z[l]
            psi.append(ps)
            inp = z[l]
        zbo = ALPHA * zbo + inp
        vo = ALPHA * vo + inp @ Wo.T - zo * THR
        po = sig((vo - THR) / NOISE)
        pso = po * (1 - po) / NOISE
        zo = (rng_ep.random((B, 2)) < po).astype(float)
        count += zo
        if learn is None:
            continue
        s = zo - zo.mean(1, keepdims=True)
        efo = KAPPA_E * efo + pso[:, :, None] * zbo[:, None, :]
        gWo += efo * s[:, :, None]
        R = learn["R"]
        # online propagated relevance: this step's arrivals (sent last step), then this step's sends
        for l in range(L):
            back = hop[l]
            if learn["bc"] is not None:   # receiver centring (back_centre): arrivals minus their running mean
                raw = back.mean(0)
                back = back - learn["BM"][l][None, :]
                learn["BM"][l] = learn["bc"] * learn["BM"][l] + (1 - learn["bc"]) * raw
            learn["MS"][l] = learn["d"] * learn["MS"][l] + (1 - learn["d"]) * (back * back).mean(0)
        if learn["lrp"]:   # conserved (LRP-style): sender k splits z_k R_k over its inputs j in proportion to
            # |w_kj| zbar_j / sum_i |w_ki| zbar_i (local to k); output neurons hold R 1; LR = slow mean of arrivals
            # event conservation: a spike carries R_k / rate_k, so the expected amount passed on is R_k
            learn["Ro"] = 0.999 * learn["Ro"] + 0.001 * zo.mean(0)
            for l in range(L):
                learn["Rate"][l] = 0.999 * learn["Rate"][l] + 0.001 * z[l].mean(0)
            sz, sR, sW, tr = zo / np.maximum(learn["Ro"], 1e-3), np.ones(2), Wo, zbo
            for l in range(L - 1, -1, -1):
                contrib = np.abs(sW)[None, :, :] * tr[:, None, :]
                frac = contrib / (contrib.sum(2, keepdims=True) + 1e-9)
                arr = ((sz * sR[None, :])[:, :, None] * frac).sum(1)
                learn["LR"][l] = learn["d"] * learn["LR"][l] + (1 - learn["d"]) * arr.mean(0)
                if l > 0:
                    sz, sR, sW, tr = z[l] / np.maximum(learn["Rate"][l], 1e-3), learn["LR"][l], W[l], zbar[l]
        if learn.get("flow"):   # binary flow scores: no weights, no fan normalisation
            fl, d = learn["flow"], learn["d"]
            for mode in ("any", "coinc"):
                st = fl[mode]
                for l in range(L - 1, -1, -1):
                    if l == L - 1:
                        conn, zk = (Wo != 0).astype(float), zo
                        Ok, Tk, fk = np.ones(2), np.zeros(2), np.ones(2)
                    else:
                        conn, zk = (W[l + 1] != 0).astype(float), z[l + 1]
                        Ok, Tk, fk = st["O"][l + 1], st["T"][l + 1], st["f"][l + 1]
                    # ev[b, k, j]: j's spike reaches k (any) / coincides with k's spike (coinc)
                    ev = z[l][:, None, :] * conn[None, :, :]
                    if mode == "coinc":
                        ev = ev * zk[:, :, None]
                    ev = ev.mean(0)
                    st["O"][l] = d * st["O"][l] + (1 - d) * (ev * Ok[:, None]).sum(0)
                    st["T"][l] = d * st["T"][l] + (1 - d) * (ev * (1 + Tk)[:, None]).sum(0)
                    st["fn"][l] = d * st["fn"][l] + (1 - d) * (ev * fk[:, None]).sum(0)
                    st["fd"][l] = d * st["fd"][l] + (1 - d) * ev.sum(0)
                    st["f"][l] = st["fn"][l] / np.maximum(st["fd"][l], 1e-12)
        if learn.get("meas"):   # measured links: s_kj = slow regression of k's spikes on j's spike-noise trace;
            # relevance R_j = sum_k |s_kj| R_k (outputs 1), sent by k at its spikes as |s_kj| R_k / rate_k
            ms, d = learn["meas"], learn["d"]
            for l in range(L):
                xi = z[l] - pl[l]
                ms["X"][l] = ms["lam"] * ms["X"][l] + xi
                ms["V"][l] = d * ms["V"][l] + (1 - d) * (pl[l] * (1 - pl[l])).mean(0)
                zk = zo if l == L - 1 else z[l + 1]
                conn = (Wo if l == L - 1 else W[l + 1]) != 0
                zc = zk - ms["rate"][l][None, :] if ms["centre"] else zk
                ms["S"][l] = ms["ds"] * ms["S"][l] + (1 - ms["ds"]) * conn * (
                    (zc[:, :, None] * ms["X"][l][:, None, :]).mean(0) / np.maximum(ms["V"][l], 1e-6)[None, :])
                ms["rate"][l] = d * ms["rate"][l] + (1 - d) * zk.mean(0)
                ms["own"][l] = d * ms["own"][l] + (1 - d) * z[l].mean(0)
            # analytic links (e-prop's own sensitivity): a_kj = |w_kj| psibar_k; RA_j = sum_k a_kj RA_k
            for l in range(L):
                if ms["surr"]:
                    psk = 0.3 * np.maximum(0.0, 1.0 - np.abs(vo - THR)) if l == L - 1 else sgl[l + 1]
                else:
                    psk = pso if l == L - 1 else psi[l + 1]
                ms["psi"][l] = d * ms["psi"][l] + (1 - d) * psk.mean(0)
            for l in range(L - 1, -1, -1):
                RAk = np.ones(2) if l == L - 1 else ms["RA"][l + 1]
                Wk = Wo if l == L - 1 else W[l + 1]
                ms["RA"][l] = (ms["psi"][l] * RAk) @ np.abs(Wk)
            for l in range(L - 1, -1, -1):
                zk = zo if l == L - 1 else z[l + 1]
                Rk = np.ones(2) if l == L - 1 else ms["R"][l + 1]
                arr = ((zk * (Rk / np.maximum(ms["rate"][l], 1e-3))[None, :]) @ np.abs(ms["S"][l])).mean(0)
                ms["R"][l] = d * ms["R"][l] + (1 - d) * arr
        hop = [None] * L
        hop[L - 1] = zo @ Wo                                           # output neurons send at R 1
        for l in range(L - 1):
            hop[l] = (z[l + 1] * R[l + 1][None, :]) @ W[l + 1]
        # hidden learning signals
        rule = learn["rule"]
        if rule == "prop":
            old = [q.copy() for q in sent]
            for l in range(L - 1, -1, -1):
                incoming = so_prev @ Wo if l == L - 1 else old[l + 1] @ W[l + 1]
                prev = 0.5 * held[l]
                held[l] = np.clip(prev + incoming, -5.0, 5.0)
                psis[l] = 0.8 * psis[l] + 0.2 * psi[l]
                sent[l] = psis[l] * (held[l] - prev) * (R[l][None, :] if learn["send"] else 1.0)
                gW[l] += ef[l] * held[l][:, :, None]
        else:   # reinforce: (z - p) / NOISE * eligibility / psi-free form: e already carries psi = p(1-p)/NOISE
            for l in range(L):
                gW[l] += ef[l] * ((z[l] - pl[l]) / (pl[l] * (1 - pl[l]) + 1e-6))[:, :, None]
        so_prev = s
    if learn is not None:
        learn["gW"], learn["gWo"] = gW, gWo
    return count


def ablation_truth(net, rng, n_batches=2):
    """Per hidden unit: mean |change of output spike counts| when it is silenced (common random numbers)."""
    tr = [np.zeros(H) for _ in range(net.L)]
    for _ in range(n_batches):
        bits = rng.integers(0, 2, (B, 3))
        seed = int(rng.integers(1 << 30))
        c0 = episode(net, np.random.default_rng(seed), bits)
        for l in range(net.L):
            for j in range(H):
                c = episode(net, np.random.default_rng(seed), bits, silence=(l, j))
                tr[l][j] += np.abs(c - c0).sum(1).mean() / n_batches
    return tr


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def run(args):
    global RHO, BETA_A
    rule, L, seed, episodes, lr, opts = args
    RHO, BETA_A = opts.get("rho_a", 0.95), opts.get("beta_a", 0.5)
    rng = np.random.default_rng(seed)
    net = Net(rng, L, opts.get("dead", 0.5), opts.get("spread", 0.7))
    opt = [Adam(w.shape, lr) for w in net.W]
    opto = Adam(net.Wo.shape, lr)
    learn = {"rule": rule, "send": opts.get("send", False), "d": opts.get("decay", 0.999),
             "MS": [np.zeros(H) for _ in range(L)], "R": [np.ones(H) for _ in range(L)],
             "bc": opts.get("back_centre"), "BM": [np.zeros(H) for _ in range(L)],
             "lrp": True, "LR": [np.zeros(H) for _ in range(L)], "Ro": np.full(2, 0.1),
             "Rate": [np.full(H, 0.1) for _ in range(L)],
             "meas": {"lam": opts.get("lam", 0.8), "ds": opts.get("ds", 0.999), "surr": opts.get("surr", False), "centre": opts.get("mcentre", False),
                      "X": [np.zeros((B, H)) for _ in range(L)], "V": [np.full(H, 0.1) for _ in range(L)],
                      "S": [np.zeros((2 if l == L - 1 else H, H)) for l in range(L)],
                      "rate": [np.full(2 if l == L - 1 else H, 0.1) for l in range(L)],
                      "R": [np.zeros(H) for _ in range(L)], "own": [np.full(H, 0.1) for _ in range(L)],
                      "psi": [np.zeros(2 if l == L - 1 else H) for l in range(L)], "RA": [np.zeros(H) for _ in range(L)]},
             "flow": {m: {k: [np.zeros(H) for _ in range(L)] for k in ("O", "T", "f", "fn", "fd")}
                      for m in ("any", "coinc")}}
    scale = None
    calib = opts.get("calib", 100)
    gate_on, pw = opts.get("learn", False), 4.0
    base, acc = 0.5, []
    n_batches = episodes // B
    for ep in range(n_batches):
        bits = rng.integers(0, 2, (B, 3))
        target = bits.sum(1) % 2
        count = episode(net, rng, bits, learn=learn)
        if ep == calib:
            scale = [np.sqrt(m).mean() + 1e-12 for m in learn["MS"]]
        if scale is not None:
            if opts.get("norm", "fixed") == "mean":     # layer-mean normalisation every batch (not local)
                scale = [np.sqrt(m).mean() + 1e-12 for m in learn["MS"]]
            learn["R"] = [np.minimum(4.0, np.sqrt(m) / sc) for m, sc in zip(learn["MS"], scale)]
        act = np.argmax(count + 1e-3 * rng.random((B, 2)), 1)
        r = (act == target).astype(float)
        delta = r - base
        base = 0.99 * base + 0.01 * r.mean()
        acc.append(r.mean())
        opto.step(net.Wo, (delta[:, None, None] * learn["gWo"]).mean(0))
        if rule != "frozen":
            for l in range(L):
                g = (delta[:, None, None] * learn["gW"][l]).mean(0)
                rs = None
                if gate_on and scale is not None:
                    Rl = learn["R"][l]
                    rs = 2.0 / (1.0 + (1.0 / np.maximum(Rl, 1e-12)) ** pw)
                opt[l].step(net.W[l], g, rs)
        net.apply_masks()
    tr = ablation_truth(net, np.random.default_rng(seed + 1000))
    rho = [spearman(learn["R"][l], tr[l]) for l in range(L)]
    rho_live = [spearman(learn["R"][l][net.live[l]], tr[l][net.live[l]]) for l in range(L)]
    live_dead = [(learn["R"][l][net.live[l]].mean(), learn["R"][l][~net.live[l]].mean()) for l in range(L)]
    n = max(1, len(acc) // 10)
    rho_lrp = [spearman(learn["LR"][l], tr[l]) for l in range(L)]
    rho_lrp_live = [spearman(learn["LR"][l][net.live[l]], tr[l][net.live[l]]) for l in range(L)]
    flow = {}
    for m, st in learn["flow"].items():
        for k, val in (("O", st["O"]), ("T", st["T"]), ("O/T", [o / np.maximum(t, 1e-12) for o, t in zip(st["O"], st["T"])]),
                       ("f", st["f"])):
            flow[f"{m}:{k}"] = ([spearman(val[l], tr[l]) for l in range(L)],
                                [spearman(val[l][net.live[l]], tr[l][net.live[l]]) for l in range(L)])
    Rm = learn["meas"]["R"]
    flow["meas:R"] = ([spearman(Rm[l], tr[l]) for l in range(L)],
                      [spearman(Rm[l][net.live[l]], tr[l][net.live[l]]) for l in range(L)])
    Rr = [Rm[l] * learn["meas"]["own"][l] for l in range(L)]
    flow["meas:R*rate"] = ([spearman(Rr[l], tr[l]) for l in range(L)],
                           [spearman(Rr[l][net.live[l]], tr[l][net.live[l]]) for l in range(L)])
    RA = learn["meas"]["RA"]
    for nm, val in (("an:R", RA), ("an:R*rate", [RA[l] * learn["meas"]["own"][l] for l in range(L)])):
        flow[nm] = ([spearman(val[l], tr[l]) for l in range(L)],
                    [spearman(val[l][net.live[l]], tr[l][net.live[l]]) for l in range(L)])
    Wn = net.W[1:] + [net.Wo]
    flow["meas:S~|w|"] = ([spearman(np.abs(learn["meas"]["S"][l]).ravel(), np.abs(Wn[l]).ravel()) for l in range(L)], [0.0] * L)
    flow["meas:scale"] = ([float(np.median(Rm[l][net.live[l]]) / max(np.median(tr[l][net.live[l]]), 1e-9)) for l in range(L)],
                          [0.0] * L)
    return (float(np.mean(acc[-n:])), rho, live_dead, rho_live, rho_lrp, rho_lrp_live, [x.sum() for x in learn["LR"]],
            flow)


def flow_main(eps):
    seeds = range(8)
    jobs = [("prop", 3, s, eps, 1e-2, {}) for s in seeds]
    with Pool(8) as pool:
        res = pool.map(run, jobs)
    print(f"flow metrics, L3 prop, {eps} episodes, Spearman vs ablation per layer (all / live-only), mean of 8 seeds")
    for name, i in (("R (hop RMS)", (1, 3)), ("LR (conserved)", (4, 5))):
        print(f"  {name:16s} all {np.round(np.mean([c[i[0]] for c in res], 0), 2)}  live {np.round(np.mean([c[i[1]] for c in res], 0), 2)}")
    for key in res[0][7]:
        a = np.array([c[7][key][0] for c in res]); b = np.array([c[7][key][1] for c in res])
        print(f"  {key:16s} all {np.round(a.mean(0), 2)}  live {np.round(b.mean(0), 2)}")


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "flow":
    flow_main(int(sys.argv[1]))
    sys.exit()

if __name__ == "__main__":
    seeds = range(8)
    eps = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    lr = 1e-2
    L = 3
    grid = [("frozen", {}), ("prop", {}), ("reinforce", {})]
    for norm in ("fixed", "mean"):
        grid += [("prop", {"learn": True, "norm": norm}), ("prop", {"send": True, "norm": norm}),
                 ("prop", {"learn": True, "send": True, "norm": norm}), ("reinforce", {"learn": True, "norm": norm})]
    jobs = [(r, L, s, eps, lr, o) for (r, o) in grid for s in seeds]
    with Pool(22) as pool:
        res = pool.map(run, jobs)
    i = 0
    for (r, o) in grid:
        chunk = res[i:i + len(seeds)]; i += len(seeds)
        a = np.array([c[0] for c in chunk])
        rho = np.array([c[1] for c in chunk]).mean(0)
        ld = np.array([c[2] for c in chunk]).mean(0)
        rl = np.array([c[3] for c in chunk]).mean(0)
        print(f"L{L} {r:9s} {o}  acc {a.mean():.2f} +- {a.std(ddof=1) / np.sqrt(len(a)):.2f}  "
              f"rho(R, ablation) {np.round(rho, 2)} live-only {np.round(rl, 2)}  R live/dead "
              + " ".join(f"{x:.2f}/{y:.2f}" for x, y in ld), flush=True)
