"""Relevance as a structural signal ("servants", user 2026-12-09): units move their outgoing synapses toward relevant
targets. Frozen outputs, hidden spike-REINFORCE (as relevance_use_toy.py). Layer 1 -> layer 2 is sparse (each L1 unit
reaches FAN random L2 units); a fraction `dead` of L2 units has no output weights (relevance 0). Online one-step
pivot relevance R for every hidden unit (outputs 1).

Every `every` batches each L1 unit, with probability `p`, drops one outgoing synapse and makes a new one (weight
small, N(0, w0)) to a target it does not reach yet:
  none     no rewiring
  rel      drop the target with the lowest R, add a target drawn with probability ~ R (servant: attach to relevant)
  drop     drop the lowest-R target, add a uniform random one
  random   drop a random target, add a uniform random one
Weights are decided at the target (L2's REINFORCE learns w_kj); the rewiring only decides which synapses exist.
Usage: python relevance_servant_toy.py [batches]
"""
import sys
import numpy as np
from multiprocessing import Pool

NIN, T, B, NPAT, H, FAN = 16, 16, 32, 32, 48, 6
ALPHA, RHO, BETA_A, THR, NOISE = 0.8, 0.95, 0.5, 1.0, 0.3


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class Adam:
    def __init__(self, shape, lr):
        self.m, self.v, self.t, self.lr = np.zeros(shape), np.zeros(shape), 0, lr

    def step(self, w, g):
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        w += self.lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8)


def run(args):
    mode, seed, batches, opts = args
    rng = np.random.default_rng(seed)
    L = 2
    W = [rng.normal(0, 1.5 / np.sqrt(NIN), (H, NIN)), np.zeros((H, H))]
    C = np.zeros((H, H), bool)                          # C[k, j]: L1 unit j reaches L2 unit k
    for j in range(H):
        C[rng.choice(H, FAN, replace=False), j] = True
    w0 = 1.5 / np.sqrt(FAN)
    W[1][C] = rng.normal(0, w0, C.sum())
    Wo = rng.normal(0, 3.0 / np.sqrt(H), (2, H))
    live2 = rng.random(H) >= opts.get("dead", 0.5)
    live2[rng.integers(H)] = True
    Wo *= live2[None, :]
    pats = (rng.random((NPAT, NIN)) < 0.3).astype(float) * 0.5
    labels = rng.integers(0, 2, NPAT)
    opt = [Adam(w.shape, 3e-3) for w in W]
    d = 0.999
    R = [np.zeros(H) for _ in range(L)]
    Tr = [np.zeros(H) for _ in range(L)]
    rate = [np.full(H, 0.05) for _ in range(L)]
    base, acc = 0.5, []
    every, p = opts.get("every", 25), opts.get("p", 0.2)
    cost, cost_mode = opts.get("cost", 0.0), opts.get("cost_mode", "uniform")
    kind = opts.get("kind", "spike")
    off = [rng.uniform(0.0, opts.get("bias", 0.0), H) for _ in range(L)]   # per-unit threshold offsets (sparse units)
    nbar = [np.zeros(H) for _ in range(L)]
    spk = []
    for bi in range(batches):
        pid = rng.integers(0, NPAT, B)
        rin = pats[pid]
        sizes = [NIN, H]
        v = [np.zeros((B, H)) for _ in range(L)]
        a = [np.zeros((B, H)) for _ in range(L)]
        z = [np.zeros((B, H)) for _ in range(L)]
        zin = [np.zeros((B, sizes[l])) for l in range(L)]
        el = [np.zeros((B,) + w.shape) for w in W]
        vo, zo, count = np.zeros((B, 2)), np.zeros((B, 2)), np.zeros((B, 2))
        nsp = [np.zeros((B, H)) for _ in range(L)]
        for t in range(T):
            inp = (rng.random((B, NIN)) < rin).astype(float)
            effs, us = [], []
            for l in range(L):
                zin[l] = ALPHA * zin[l] + inp
                v[l] = ALPHA * v[l] + inp @ W[l].T - z[l] * THR
                eff = v[l] - THR - BETA_A * a[l] - off[l]
                pr = sig(eff / NOISE)
                u = rng.random((B, H))
                z[l] = (u < pr).astype(float)
                el[l] += ((z[l] - pr) / NOISE)[:, :, None] * zin[l][:, None, :]
                a[l] = RHO * a[l] + z[l]
                nsp[l] += z[l]
                effs.append(eff); us.append(u)
                inp = z[l]
            vo = ALPHA * vo + inp @ Wo.T - zo * THR
            effo = vo - THR
            uo = rng.random((B, 2))
            zo = (uo < sig(effo / NOISE)).astype(float)
            count += zo
            for l in range(L - 1, -1, -1):
                e, u_, Wk, Rk = (effo, uo, Wo, np.ones(2)) if l == L - 1 else (effs[l + 1], us[l + 1], W[l + 1], R[l + 1])
                thr = (NOISE * np.log(u_ / (1 - u_)))[:, :, None]
                e_with = e[:, :, None]
                e_wo = e_with - Wk[None] * z[l][:, None, :]
                rate[l] = d * rate[l] + (1 - d) * z[l].mean(0)
                if kind == "pot":     # counterfactual: would a spike of j NOW flip k (whether or not j spiked)
                    e_spk = e_with + Wk[None] * (1.0 - z[l])[:, None, :]
                    e_sil = e_with - Wk[None] * z[l][:, None, :]
                    flip = ((e_spk > thr) != (e_sil > thr)).astype(float) * (Wk[None] != 0)
                    Tr[l] = d * Tr[l] + (1 - d) * (flip * Rk[None, :, None]).sum(1).mean(0)
                    R[l] = 1.0 - np.exp(-Tr[l])
                    continue
                flip = ((e_with > thr) != (e_wo > thr)).astype(float) * (Wk[None] != 0)
                Tr[l] = d * Tr[l] + (1 - d) * (flip * Rk[None, :, None]).sum(1).mean(0)
                R[l] = 1.0 - np.exp(-Tr[l] / np.maximum(rate[l], 1e-3))
        act = np.argmax(count + 1e-3 * rng.random((B, 2)), 1)
        r = (act == labels[pid]).astype(float)
        acc.append(r.mean())
        delta = r - base
        base = 0.99 * base + 0.01 * r.mean()
        spk.append(np.mean([n.mean() / T for n in nsp]))
        ip = opts.get("ip")
        if ip:   # intrinsic plasticity: per-unit threshold offset towards a target rate (uniform, or ~ relevance)
            r0, eta = opts.get("ip_rate", 0.05), opts.get("ip_eta", 1.0)
            for l in range(L):
                rt = r0 if ip == "uniform" else r0 * R[l] / (R[l].mean() + 1e-9)
                off[l] += eta * (nsp[l].mean(0) / T - rt)
        for l in range(L):
            sig_l = delta[:, None]
            if cost > 0.0:
                mR = R[l].mean() + 1e-9
                cw = {"uniform": np.ones(H), "rel": 1.0 - R[l], "anti": R[l],
                      "ratio": 2.0 * mR / (R[l] + mR),                      # 2 at R 0, 1 at the mean, -> 0 for large R
                      "rank": 2.0 * (1.0 - np.argsort(np.argsort(R[l])) / (H - 1.0))}[cost_mode]   # 2 .. 0, mean 1
                sig_l = sig_l - cost * cw[None, :] * (nsp[l] - nbar[l][None, :])
                nbar[l] = 0.99 * nbar[l] + 0.01 * nsp[l].mean(0)
            opt[l].step(W[l], (sig_l[:, :, None] * el[l]).mean(0))
        W[1] *= C
        if mode != "none" and bi > 0 and bi % every == 0:
            for j in range(H):
                if rng.random() >= p:
                    continue
                tg = np.flatnonzero(C[:, j]); free = np.flatnonzero(~C[:, j])
                if len(tg) == 0 or len(free) == 0:
                    continue
                k_out = tg[np.argmin(R[1][tg])] if mode in ("rel", "drop") else rng.choice(tg)
                if mode == "rel":
                    pr = R[1][free] + 1e-6
                    k_in = rng.choice(free, p=pr / pr.sum())
                else:
                    k_in = rng.choice(free)
                C[k_out, j] = False; W[1][k_out, j] = 0.0
                C[k_in, j] = True; W[1][k_in, j] = rng.normal(0, w0 * 0.3)
                opt[1].m[k_out, j] = opt[1].v[k_out, j] = 0.0
    acc = np.array(acc)
    n = len(acc)
    frac_live = (C & live2[:, None]).sum() / C.sum()
    from scipy.stats import spearmanr
    gt1 = (np.abs(W[1]) * (np.abs(Wo).sum(0) * live2)[:, None]).sum(0)
    rate_l2 = rate[1]
    extra = (float(spearmanr(R[0], gt1)[0]), float(spearmanr(R[1], np.abs(Wo).sum(0) * live2)[0]),
             float(np.mean(rate_l2[live2] < 2e-3)))
    if opts.get("ret_rate"):
        return ((float(acc.mean()), float(acc[-n // 5:].mean()), float(frac_live)) + extra
                + (float(np.mean(spk[-n // 5:])), float(np.corrcoef(rate_l2, live2)[0, 1])))
    if opts.get("extra"):
        return (float(acc.mean()), float(acc[-n // 5:].mean()), float(frac_live)) + extra
    return (float(acc.mean()), float(acc[-n // 5:].mean()), float(frac_live), float(np.mean(spk[-n // 5:])),
            float(np.corrcoef(R[1], live2)[0, 1]), float(np.median(R[0])), float(np.median(R[1])))


def cost_main(batches, NS, c):
    """Relevance-weighted spike cost (no rewiring): each hidden unit's own spike count (centred by its running mean)
    is subtracted from the reward it learns from, scaled by c x {1, 1 - R, R}."""
    conds = [("none", {}), ("uniform", {"cost": c}), ("rel", {"cost": c, "cost_mode": "rel"}),
             ("anti", {"cost": c, "cost_mode": "anti"}), ("ratio", {"cost": c, "cost_mode": "ratio"}),
             ("rank", {"cost": c, "cost_mode": "rank"})]
    jobs = [("none", s, batches, o) for _, o in conds for s in range(NS)]
    with Pool(22) as pool:
        res = pool.map(run, jobs)
    ref = np.array(res[:NS])
    print(f"cost {c}  batches {batches}  seeds {NS}")
    for i, (m, _) in enumerate(conds):
        ch = np.array(res[i * NS:(i + 1) * NS])
        mu, se = ch.mean(0), ch.std(0, ddof=1) / np.sqrt(NS)
        dif = ch[:, 1] - ref[:, 1]
        print(f"{m:8s} last fifth {mu[1]:.3f} +- {se[1]:.3f}  paired vs none {dif.mean():+.3f} +- "
              f"{dif.std(ddof=1) / np.sqrt(NS) if i else 0:.3f}   rate/step {mu[3]:.4f} +- {se[3]:.4f}   "
              f"corr(R2, live) {mu[4]:.2f}  median R L1 {mu[5]:.3f} L2 {mu[6]:.3f}", flush=True)


def ip_main(batches, NS, bias, kind, rate):
    """Relevance as a firing budget: threshold IP towards a uniform target rate or one proportional to R/mean R."""
    conds = [("none", {}), ("uniform", {"ip": "uniform"}), ("rel", {"ip": "rel"})]
    jobs = [("none", s, batches, {**o, "kind": kind, "extra": True, "bias": bias, "ip_rate": rate, "ret_rate": True})
            for _, o in conds for s in range(NS)]
    with Pool(22) as pool:
        res = pool.map(run, jobs)
    ref = np.array(res[:NS])
    print(f"ip  batches {batches}  seeds {NS}  offsets U(0, {bias})  R {kind}  target rate {rate}")
    for i, (m, _) in enumerate(conds):
        ch = np.array(res[i * NS:(i + 1) * NS])
        mu, se = ch.mean(0), ch.std(0, ddof=1) / np.sqrt(NS)
        dif = ch[:, 1] - ref[:, 1]
        print(f"{m:8s} last fifth {mu[1]:.3f} +- {se[1]:.3f}  paired vs none {dif.mean():+.3f} +- "
              f"{dif.std(ddof=1) / np.sqrt(NS) if i else 0:.3f}  rho L1 {mu[3]:.2f}  rho L2 {mu[4]:.2f}  "
              f"live L2 silent {mu[5]:.2f}  rate/step {mu[6]:.4f}  corr(rate L2, live) {mu[7]:.2f}", flush=True)


def kind_main(batches, NS, bias=0.0):
    """Per-spike pivot R (sender's own spikes, / rate) vs counterfactual potential R (every step: would a spike now
    flip a relevant target), as measures (spearman vs ground truth) and as the rewiring signal."""
    conds = [("none", "spike"), ("rel", "spike"), ("drop", "spike"), ("rel", "pot"), ("drop", "pot")]
    jobs = [(m, s, batches, {"kind": k, "extra": True, "bias": bias}) for m, k in conds for s in range(NS)]
    with Pool(22) as pool:
        res = pool.map(run, jobs)
    ref = np.array(res[:NS])
    print(f"kind  batches {batches}  seeds {NS}  threshold offsets U(0, {bias})")
    for i, (m, k) in enumerate(conds):
        ch = np.array(res[i * NS:(i + 1) * NS])
        mu, se = ch.mean(0), ch.std(0, ddof=1) / np.sqrt(NS)
        dif = ch[:, 1] - ref[:, 1]
        print(f"{m:5s} {k:5s} last fifth {mu[1]:.3f} +- {se[1]:.3f}  paired vs none {dif.mean():+.3f} +- "
              f"{dif.std(ddof=1) / np.sqrt(NS) if i else 0:.3f}  onto live {mu[2]:.2f}  rho L1 {mu[3]:.2f} +- {se[3]:.2f}"
              f"  rho L2 {mu[4]:.2f} +- {se[4]:.2f}  live L2 silent {mu[5]:.2f}", flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "ip":
    for kind in sys.argv[5].split(","):
        ip_main(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), kind, float(sys.argv[6]))
    sys.exit(0)

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "kind":
    for bias in [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0").split(",")]:
        kind_main(int(sys.argv[2]), int(sys.argv[3]), bias)
    sys.exit(0)

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "cost":
    for c in [float(x) for x in sys.argv[4].split(",")]:
        cost_main(int(sys.argv[2]), int(sys.argv[3]), c)
    sys.exit(0)

if __name__ == "__main__":
    batches = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    modes = ("none", "rel", "drop", "random")
    NS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    jobs = [(m, s, batches, {}) for m in modes for s in range(NS)]
    with Pool(22) as pool:
        res = pool.map(run, jobs)
    ref = np.array(res[:NS])
    for i, m in enumerate(modes):
        ch = np.array(res[i * NS:(i + 1) * NS])
        mu, se = ch.mean(0), ch.std(0, ddof=1) / np.sqrt(NS)
        dif = ch[:, 1] - ref[:, 1]
        print(f"   paired last-fifth diff vs none {dif.mean():+.3f} +- {dif.std(ddof=1) / np.sqrt(NS) if m != 'none' else 0:.3f}")
        print(f"{m:7s} mean acc {mu[0]:.3f} +- {se[0]:.3f}   last fifth {mu[1]:.3f} +- {se[1]:.3f}   "
              f"L1 synapses onto live L2 {mu[2]:.2f}", flush=True)
