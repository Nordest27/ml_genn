"""Propagated relevance with recurrent loops: which online relevance stays bounded and tracks ablation?

L ALIF layers with escape noise; each hidden layer has signed recurrent weights (one-step delay, gain `rec`), a
fraction `dead` of units have no outgoing feedforward weights; 2 fixed output neurons. Hidden weights are fixed (no
learning): the question is only how well each online relevance ranks units against the ablation truth (silence a
unit for the whole episode, common random numbers, mean |change of the output spike counts|).

All variants see the same spikes; no edge is labelled recurrent or feedforward - every incoming synapse is treated
alike. Sends are event-sampled at the target's spikes: k sends |w_kj| (psibar_k / rate_k) R_k(t-1) to every input j
(E = |w| psibar R per step). R_j(t) = gamma_j * arrivals_j(t) (one hop per step); reported: slow mean of R x own rate.

  an_g{1, .9, .5}  fixed gamma
  an_glob          one shared gamma; an_loc: a gamma per neuron. Learned so the lag-1 autocorrelation of R's
                   fluctuations (~ gamma x loop gain: 0 without loops, -> 1 at the edge of stability) sits at
                   `target`: log gamma += eta (target - c1), gamma <= 1
  cons             conserved split: k passes R_k over ALL its inputs (feedforward, recurrent, external) by
                   |w_kj| zbar_j / sum_i |w_ki| zbar_i; a spike carries R_k / rate_k; R = slow mean of arrivals
Usage: python relprop_rec_toy.py
"""
import numpy as np
from multiprocessing import Pool

H, NIN, T, B = 24, 12, 20, 32
ALPHA, RHO, BETA_A, THR, NOISE = 0.8, 0.95, 0.5, 1.0, 0.3
RMAX = 1e6


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


class Net:
    def __init__(self, rng, L, rec, dead, spread):
        self.L = L
        sizes = [NIN] + [H] * L
        self.W = [rng.normal(0, 1.5 / np.sqrt(sizes[l]), (H, sizes[l])) for l in range(L)]
        self.Wr = [rng.normal(0, rec / np.sqrt(H), (H, H)) * (1 - np.eye(H)) for _ in range(L)]
        self.Wo = rng.normal(0, 1.5 / np.sqrt(H), (2, H))
        self.live = [rng.random(H) >= dead for _ in range(L)]
        for l in range(L):
            self.live[l][rng.integers(H)] = True
            scale = np.exp(spread * rng.normal(size=H)) * self.live[l]
            (self.Wo if l == L - 1 else self.W[l + 1])[:] *= scale[None, :]


VARIANTS = ("an_g1", "an_g.9", "an_g.5", "an_glob", "an_loc", "cons", "local", "nor", "piv_p", "piv_i",
            "piv_i_lin", "piv_i_syn", "piv_t_lin", "piv_c", "piv_cs")


def episode(net, rng_ep, bits, silence=None, st=None):
    L, W, Wr, Wo = net.L, net.W, net.Wr, net.Wo
    rate_in = np.concatenate([bits, 1 - bits, bits, 1 - bits], 1) * 0.4
    v = [np.zeros((B, H)) for _ in range(L)]
    a = [np.zeros((B, H)) for _ in range(L)]
    z = [np.zeros((B, H)) for _ in range(L)]
    zin = [np.zeros((B, NIN))] + [np.zeros((B, H)) for _ in range(L - 1)]   # filtered feedforward input of layer l
    zrec = [np.zeros((B, H)) for _ in range(L)]                             # filtered own-layer spikes (recurrent)
    vo, zo, zbo = np.zeros((B, 2)), np.zeros((B, 2)), np.zeros((B, H))
    count = np.zeros((B, 2))
    for t in range(T):
        x = (rng_ep.random((B, NIN)) < rate_in).astype(float)
        inp, psi = x, []
        zprev = [q.copy() for q in z]
        for l in range(L):
            zin[l] = ALPHA * zin[l] + inp
            zrec[l] = ALPHA * zrec[l] + zprev[l]
            v[l] = ALPHA * v[l] + inp @ W[l].T + zprev[l] @ Wr[l].T - z[l] * THR
            eff = v[l] - THR - BETA_A * a[l]
            p = sig(eff / NOISE)
            u = rng_ep.random((B, H))
            z[l] = (u < p).astype(float)
            if st is not None:
                st["_eff"][l], st["_u"][l] = eff, u
            if silence is not None and silence[0] == l:
                z[l][:, silence[1]] = 0.0
            psi.append(p * (1 - p) / NOISE)
            a[l] = RHO * a[l] + z[l]
            inp = z[l]
        zbo = ALPHA * zbo + inp
        vo = ALPHA * vo + inp @ Wo.T - zo * THR
        po = sig((vo - THR) / NOISE)
        uo = rng_ep.random((B, 2))
        zo = (uo < po).astype(float)
        if st is not None:
            st["_effo"], st["_uo"] = vo - THR, uo
        count += zo
        if st is not None:
            relevance_step(net, st, z, zprev, zo, psi, po * (1 - po) / NOISE, zin, zrec, zbo)
    return count


def relevance_step(net, st, z, zprev, zo, psi, pso, zin, zrec, zbo):
    L, W, Wr, Wo, d = net.L, net.W, net.Wr, net.Wo, st["d"]
    st["ro"] = d * st["ro"] + (1 - d) * zo.mean(0)
    st["pso"] = d * st["pso"] + (1 - d) * pso.mean(0)
    for l in range(L):
        st["rate"][l] = d * st["rate"][l] + (1 - d) * z[l].mean(0)
        st["psi"][l] = d * st["psi"][l] + (1 - d) * psi[l].mean(0)
    # analytic links, event-sampled: arrivals_j = sum_k z_k |w_kj| (psibar_k / rate_k) R_k(t-1), every synapse alike
    for name in VARIANTS[:-10]:
        s = st[name]
        old = [r.copy() for r in s["R"]]
        for l in range(L):
            if l == L - 1:
                ff = ((zo * (st["pso"] / np.maximum(st["ro"], 1e-3))).mean(0)) @ np.abs(Wo)
            else:
                ff = ((z[l + 1] * (st["psi"][l + 1] / np.maximum(st["rate"][l + 1], 1e-3) * old[l + 1])).mean(0)
                      @ np.abs(W[l + 1]))
            rc = ((z[l] * (st["psi"][l] / np.maximum(st["rate"][l], 1e-3) * old[l])).mean(0)) @ np.abs(Wr[l])
            s["R"][l] = np.minimum(RMAX, s["g"][l] * (ff + rc))
            s["m"][l] = d * s["m"][l] + (1 - d) * s["R"][l]
            u = s["R"][l] - s["m"][l]
            s["num"][l] = d * s["num"][l] + (1 - d) * u * s["u"][l]
            s["den"][l] = d * s["den"][l] + (1 - d) * u * u
            s["u"][l] = u
        if s["learn"] == "loc":
            for l in range(L):
                c1 = s["num"][l] / np.maximum(s["den"][l], 1e-30)
                s["g"][l] = np.minimum(1.0, s["g"][l] * np.exp(st["eta"] * (st["target"] - c1)))
        elif s["learn"] == "glob":
            c1 = sum(x.sum() for x in s["num"]) / max(sum(x.sum() for x in s["den"]), 1e-30)
            gg = min(1.0, s["g"][0][0] * np.exp(st["eta"] * (st["target"] - c1)))
            for l in range(L):
                s["g"][l][:] = gg
    # noisy-OR (independent cascade): R_j = 1 - prod_k (1 - a_kj R_k), a_kj = min(1, |w_kj| psibar_k); in log form a
    # sum of what each target sends back; outputs R 1; bounded in [0, 1] with loops, no partners, no division
    nr = st["nor"]
    for l in range(L - 1, -1, -1):
        if l == L - 1:
            a = np.minimum(1.0, np.abs(Wo) * st["pso"][:, None]); Rk = np.ones(2)
        else:
            a = np.minimum(1.0, np.abs(W[l + 1]) * st["psi"][l + 1][:, None]); Rk = nr["R"][l + 1]
        ar = np.minimum(1.0, np.abs(Wr[l]) * st["psi"][l][:, None])
        S = -(np.log1p(-np.minimum(a * Rk[:, None], 1 - 1e-6))).sum(0) - (np.log1p(-np.minimum(ar * nr["R"][l][:, None], 1 - 1e-6))).sum(0)
        nr["S"][l] = d * nr["S"][l] + (1 - d) * S
        nr["R"][l] = 1.0 - np.exp(-nr["S"][l])
        nr["m"][l] = nr["R"][l]     # per-spike reach probability; reported x rate = total
    # pivotal-spike noisy-OR: at j's spike, a_kj = chance it changed k's spike this step - "p": the exact
    # |p_k(eff) - p_k(eff - w_kj)|; "i": did it flip k's decision for k's realised noise (GPU: the noise is in V)
    for mode in ("p", "i", "i_lin", "i_syn", "t_lin", "c", "cs"):
        pv = st["piv_" + mode]
        for l in range(L - 1, -1, -1):
            tot = np.zeros((B, H))
            # (receiver population, its eff, its u, weights k<-j, sender spikes z_j that reached it this step, R_k)
            if l == L - 1:
                recv = [(st["_effo"], st["_uo"], Wo, z[l], np.ones(2), zbo, zo)]
            else:
                recv = [(st["_eff"][l + 1], st["_u"][l + 1], W[l + 1], z[l], pv["R"][l + 1], zin[l + 1], z[l + 1])]
            recv.append((st["_eff"][l], st["_u"][l], Wr[l], zprev[l], pv["R"][l], zrec[l], z[l]))
            for ri, (eff, u, Wk, zj, Rk, ztr, zk) in enumerate(recv):
                if mode in ("c", "cs"):   # causal: j's residual charge w zbar_j in k now - would k's decision differ?
                    thr = NOISE * np.log(u / (1 - u))[:, :, None]
                    e_with = eff[:, :, None]
                    e_wo = e_with - Wk[None] * ztr[:, None, :]
                    flip = ((e_with > thr) != (e_wo > thr)).astype(float) * (Wk[None] != 0)
                    if mode == "cs":      # only spikes that happened (k fired, would not have without j)
                        flip = flip * zk[:, :, None]
                    tot += (flip * Rk[None, :, None]).sum(1)     # credit lands every step, not only at j's spikes
                    continue
                e_with = eff[:, :, None]                          # (B, K, 1): this step's drive incl. j's input
                e_wo = e_with - Wk[None] * zj[:, None, :]          # without j's spike
                if mode == "p":
                    a = np.abs(sig(e_with / NOISE) - sig(e_wo / NOISE))
                elif mode == "t_lin":     # total possible effect: the input's whole charge w / (1 - alpha) over its decay
                    thr = NOISE * np.log(u / (1 - u))[:, :, None]
                    e_tot = e_wo + (Wk[None] * zj[:, None, :]) / (1.0 - ALPHA)
                    a = ((e_tot > thr) != (e_wo > thr)).astype(float)
                else:
                    thr = NOISE * np.log(u / (1 - u))[:, :, None]  # spike iff eff > NOISE logit(u)
                    a = ((e_with > thr) != (e_wo > thr)).astype(float)
                a = a * (Wk[None] != 0)
                if mode in ("i_lin", "t_lin"):       # first order: the sender's 1 - exp(-S) does the combining
                    tot += (zj[:, None, :] * a * Rk[None, :, None]).sum(1)
                    continue
                if mode == "i_syn":       # per-synapse slow mean of its pivot flags (updated at the sender's spikes)
                    key = (l, ri)
                    A = pv["A"].setdefault(key, np.zeros(Wk.shape))
                    n_sp = zj.sum(0)                               # spikes of j in the batch
                    upd = (zj[:, None, :] * a).sum(0) / np.maximum(n_sp, 1)[None, :]
                    A[:] = np.where(n_sp[None, :] > 0, 0.99 * A + 0.01 * upd, A)
                    a = A[None]
                tot += (zj[:, None, :] * -np.log1p(-np.minimum(a * Rk[None, :, None], 1 - 1e-6))).sum(1)
            pv["T"][l] = d * pv["T"][l] + (1 - d) * tot.mean(0)
            pv["R"][l] = 1.0 - np.exp(-pv["T"][l] / np.maximum(st["rate"][l], 1e-3))
            pv["m"][l] = pv["R"][l]
    # local ranking: j's trace collects |w_kj| psibar_k Rt_k each time its spike reaches k (outputs Rt 1);
    # Rt_j = (trace_j / rate_j) / mean of the same over j's connected neighbours (either direction, any layer)
    lc = st["local"]
    for l in range(L):
        if l == L - 1:
            per = (st["pso"] @ np.abs(Wo))
        else:
            per = (st["psi"][l + 1] * lc["Rt"][l + 1]) @ np.abs(W[l + 1])
        per = per + (st["psi"][l] * lc["Rt"][l]) @ np.abs(Wr[l])
        lc["Tr"][l] = d * lc["Tr"][l] + (1 - d) * (z[l] * per[None, :]).mean(0)
    ps = np.concatenate([lc["Tr"][l] / np.maximum(st["rate"][l], 1e-3) for l in range(L)])
    nm = (lc["C"] @ ps) / np.maximum(lc["C"].sum(1), 1)
    rt = (2 * ps / np.maximum(ps + nm, 1e-12)) if st.get("bounded") else ps / np.maximum(nm, 1e-12)
    for l in range(L):
        lc["Rt"][l] = rt[l * H:(l + 1) * H]
        lc["m"][l] = lc["Tr"][l] / np.maximum(st["rate"][l], 1e-3)        # reported x rate = the trace
        lc["rel"][l] = lc["Tr"][l] / np.maximum((lc["C"] @ np.concatenate(lc["Tr"]))[l * H:(l + 1) * H]
                                                / np.maximum(lc["C"].sum(1)[l * H:(l + 1) * H], 1), 1e-12)
    # conserved split over all inputs (external input absorbs its share)
    c = st["cons"]
    Rk_out = np.ones(2)
    for l in range(L - 1, -1, -1):
        arr = np.zeros((B, H))
        # senders: layer l + 1 (feedforward into it from layer l) or the outputs; and layer l itself (recurrent)
        if l == L - 1:
            sz = zo / np.maximum(st["ro"], 1e-3) * Rk_out
            cf = np.abs(Wo)[None] * zbo[:, None, :]
            arr += (sz[:, :, None] * cf / (cf.sum(2, keepdims=True) + 1e-9)).sum(1)
        else:
            sz = z[l + 1] / np.maximum(st["rate"][l + 1], 1e-3) * c["R"][l + 1]
            cf = np.abs(W[l + 1])[None] * zin[l + 1][:, None, :]
            cr = np.abs(Wr[l + 1])[None] * zrec[l + 1][:, None, :]
            tot = cf.sum(2, keepdims=True) + cr.sum(2, keepdims=True) + 1e-9
            arr += (sz[:, :, None] * cf / tot).sum(1)
        sz = z[l] / np.maximum(st["rate"][l], 1e-3) * c["R"][l]
        cf = np.abs(W[l])[None] * zin[l][:, None, :]
        cr = np.abs(Wr[l])[None] * zrec[l][:, None, :]
        tot = cf.sum(2, keepdims=True) + cr.sum(2, keepdims=True) + 1e-9
        arr += (sz[:, :, None] * cr / tot).sum(1)
        c["R"][l] = d * c["R"][l] + (1 - d) * arr.mean(0)
        c["m"][l] = c["R"][l]


def ablation_truth(net, rng, n_batches=3):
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


def run(args):
    global ALPHA
    rec, seed, batches, opts = args
    ALPHA = opts.get("alpha", 0.8)
    L = 3
    rng = np.random.default_rng(seed)
    net = Net(rng, L, rec, opts.get("dead", 0.4), opts.get("spread", 0.7))
    st = {"bounded": opts.get("bounded", False), "d": 0.999, "eta": opts.get("eta", 1e-3), "target": opts.get("target", 0.5),
          "ro": np.full(2, 0.1), "pso": np.zeros(2),
          "rate": [np.full(H, 0.1) for _ in range(L)], "psi": [np.zeros(H) for _ in range(L)]}
    for name in VARIANTS:
        g0 = {"an_g1": 1.0, "an_g.9": 0.9, "an_g.5": 0.5}.get(name, 1.0)
        st[name] = {"R": [np.zeros(H) for _ in range(L)], "m": [np.zeros(H) for _ in range(L)],
                    "g": [np.full(H, g0) for _ in range(L)], "u": [np.zeros(H) for _ in range(L)],
                    "num": [np.zeros(H) for _ in range(L)], "den": [np.zeros(H) for _ in range(L)],
                    "learn": {"an_glob": "glob", "an_loc": "loc"}.get(name)}
    st["nor"].update({"S": [np.zeros(H) for _ in range(L)]})
    for m in ("piv_p", "piv_i", "piv_i_lin", "piv_i_syn", "piv_t_lin", "piv_c", "piv_cs"):
        st[m].update({"T": [np.zeros(H) for _ in range(L)], "A": {}})
    st.update({"_eff": [None] * L, "_u": [None] * L, "_effo": None, "_uo": None})
    C = np.zeros((L * H, L * H))
    for l in range(L):
        C[l * H:(l + 1) * H, l * H:(l + 1) * H] = net.Wr[l] != 0
        if l > 0:
            C[l * H:(l + 1) * H, (l - 1) * H:l * H] = net.W[l] != 0
    C = ((C + C.T) > 0).astype(float)
    if opts.get("nbr", "local") == "random":   # K random partners anywhere in the network (a sample of the whole)
        K = opts.get("k", 8)
        C = np.zeros((L * H, L * H))
        for i in range(L * H):
            C[i, rng.choice(np.delete(np.arange(L * H), i), K, replace=False)] = 1.0
    st["local"].update({"C": C, "Tr": [np.zeros(H) for _ in range(L)], "Rt": [np.ones(H) for _ in range(L)],
                        "rel": [np.zeros(H) for _ in range(L)]})
    for _ in range(batches):
        episode(net, rng, rng.integers(0, 2, (B, 3)), st=st)
    tr = ablation_truth(net, np.random.default_rng(seed + 1000))
    # loop gain of |A| = |Wr| psibar (per layer: the diagonal blocks decide convergence)
    rho = max(np.abs(np.linalg.eigvals(np.abs(net.Wr[l]) * st["psi"][l][:, None])).max() for l in range(L))
    out = {"rho": rho}
    for name in VARIANTS:   # pivot variants: also the raw trace (rate x per-spike sum S), before 1 - exp(-S)
        if name.startswith("piv_"):
            T = st[name]["T"]
            out[name + "_T"] = ([spearman(T[l], tr[l]) for l in range(L)],
                                [spearman(T[l][net.live[l]], tr[l][net.live[l]]) for l in range(L)],
                                float(max(x.max() for x in T)), 1.0)
    rel = st["local"]["rel"]
    out["local_rel"] = ([spearman(rel[l], tr[l]) for l in range(L)],
                        [spearman(rel[l][net.live[l]], tr[l][net.live[l]]) for l in range(L)],
                        float(max(x.max() for x in rel)), 1.0)
    for name in VARIANTS:
        s = st[name]
        val = [s["m"][l] * st["rate"][l] for l in range(L)]
        out[name] = ([spearman(val[l], tr[l]) for l in range(L)],
                     [spearman(val[l][net.live[l]], tr[l][net.live[l]]) for l in range(L)],
                     float(max(x.max() for x in s["m"])), float(np.mean([x.mean() for x in s["g"]])))
    return out


if __name__ == "__main__":
    seeds = range(8)
    recs = (0.0, 2.0, 4.0, 8.0)
    import sys
    opts = {} if len(sys.argv) < 2 else {"nbr": sys.argv[1], "k": int(sys.argv[2]) if len(sys.argv) > 2 else 8,
                                     "bounded": len(sys.argv) > 3 and sys.argv[3] == "bounded",
                                     "alpha": float(sys.argv[4]) if len(sys.argv) > 4 else 0.8}
    jobs = [(r, s, 400, opts) for r in recs for s in seeds]
    with Pool(22) as pool:
        res = pool.map(run, jobs)
    for i, r in enumerate(recs):
        ch = res[i * len(seeds):(i + 1) * len(seeds)]
        print(f"rec {r}: loop gain rho(|Wr| psibar) {np.mean([c['rho'] for c in ch]):.2f}", flush=True)
        for name in VARIANTS + ("local_rel",) + tuple(n + "_T" for n in VARIANTS if n.startswith("piv_")):
            a = np.array([c[name][0] for c in ch]); b = np.array([c[name][1] for c in ch])
            mx = np.max([c[name][2] for c in ch]); g = np.mean([c[name][3] for c in ch])
            print(f"  {name:8s} all {np.round(a.mean(0), 2)} live {np.round(b.mean(0), 2)} "
                  f"+- {np.round(b.std(0, ddof=1) / np.sqrt(len(b)), 2)}  max R {mx:.3g}  mean gamma {g:.2f}", flush=True)
