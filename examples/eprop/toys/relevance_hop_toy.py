"""Servants (user 2026-12-09): only highly relevant neurons send their learning signal back, preferably to non-relevant
neurons. Frozen outputs, hidden spike-REINFORCE (as relevance_servant_toy.py); L1 -> L2 sparse; a fraction of L2
units has no output weights (relevance 0, their noise score is pure noise w.r.t. the reward).

Learning signals:
  own  every hidden unit: delta x its REINFORCE eligibility (z - p)/noise x input trace
  hop  L1 unit j additionally gets the one-step backward credit from its L2 targets k:
           H_j(t) = sum_k gate_k W1[k, j] s_k(t),   s_k = (z_k - p_k)/noise (k's own noise score)
       eligibility  H_j(t) psi_j(t) zin_i(t),  psi_j = p_j (1 - p_j)/noise,  update delta x c x that (summed over t)
Gates (sender gate_k, receiver weight on j):
  none      no hop
  all       gate 1
  rel       gate R_k / mean R (relevant senders only, sign-free relevance R from the online one-step pivot)
  servant   rel x receiver (1 - R_j)/mean(1 - R)  (relevant senders, to non-relevant receivers)
  recv      gate 1 x receiver (1 - R_j)/mean(1 - R)
  shuffled  rel with R permuted across L2 units every batch (same gate distribution, wrong identity)
  oracle    gate = 1 for L2 units with output weights, 0 otherwise (x 1/fraction live)
Usage: python relevance_hop_toy.py batches seeds c[,c...] [dead]
"""
import sys
import numpy as np
from multiprocessing import Pool

NIN, T, B, NPAT, H, FAN = 16, 16, 32, 32, 48, 6
ALPHA, RHO, BETA_A, THR, NOISE = 0.8, 0.95, 0.5, 1.0, 0.3
MODES = ("none", "all", "rel", "servant", "recv", "shuffled", "oracle")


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
    mode, seed, batches, c, dead = args[:5]
    signal = args[5] if len(args) > 5 else "score"   # "score": (z - p)/noise; "spike": z - running rate (device hop)
    rng = np.random.default_rng(seed)
    L = 2
    W = [rng.normal(0, 1.5 / np.sqrt(NIN), (H, NIN)), np.zeros((H, H))]
    C = np.zeros((H, H), bool)
    for j in range(H):
        C[rng.choice(H, FAN, replace=False), j] = True
    W[1][C] = rng.normal(0, 1.5 / np.sqrt(FAN), C.sum())
    Wo = rng.normal(0, 3.0 / np.sqrt(H), (2, H))
    live2 = rng.random(H) >= dead
    live2[rng.integers(H)] = True
    Wo *= live2[None, :]
    pats = (rng.random((NPAT, NIN)) < 0.3).astype(float) * 0.5
    labels = rng.integers(0, 2, NPAT)
    opt = [Adam(w.shape, 3e-3) for w in W]
    d = 0.999
    R = [np.zeros(H) for _ in range(L)]
    Tr = [np.zeros(H) for _ in range(L)]
    rate = [np.full(H, 0.05) for _ in range(L)]
    base, acc, Rhist = 0.5, [], []
    hmean = np.zeros(H)
    for bi in range(batches):
        pid = rng.integers(0, NPAT, B)
        rin = pats[pid]
        v = [np.zeros((B, H)) for _ in range(L)]
        a = [np.zeros((B, H)) for _ in range(L)]
        z = [np.zeros((B, H)) for _ in range(L)]
        zin = [np.zeros((B, NIN)), np.zeros((B, H))]
        el = [np.zeros((B,) + w.shape) for w in W]
        elh = np.zeros((B, H, NIN))
        vo, zo, count = np.zeros((B, 2)), np.zeros((B, 2)), np.zeros((B, 2))
        # gates for this batch (from the slow R)
        mR2 = R[1].mean() + 1e-9
        g_send = {"none": np.zeros(H), "all": np.ones(H), "rel": R[1] / mR2, "servant": R[1] / mR2,
                  "recv": np.ones(H), "shuffled": rng.permutation(R[1]) / mR2,
                  "oracle": live2 / live2.mean()}[mode]
        inv = 1.0 - R[0]
        g_recv = inv / (inv.mean() + 1e-9) if mode in ("servant", "recv") else np.ones(H)
        Wg = W[1] * g_send[:, None]                      # [k, j], sender-gated
        for t in range(T):
            inp = (rng.random((B, NIN)) < rin).astype(float)
            effs, us, prs = [], [], []
            for l in range(L):
                zin[l] = ALPHA * zin[l] + inp
                v[l] = ALPHA * v[l] + inp @ W[l].T - z[l] * THR
                eff = v[l] - THR - BETA_A * a[l]
                pr = sig(eff / NOISE)
                u = rng.random((B, H))
                z[l] = (u < pr).astype(float)
                el[l] += ((z[l] - pr) / NOISE)[:, :, None] * zin[l][:, None, :]
                a[l] = RHO * a[l] + z[l]
                effs.append(eff); us.append(u); prs.append(pr)
                inp = z[l]
            if mode != "none":   # the hop: L2's noise scores back through the (gated) weights to L1
                if signal == "score":
                    s2 = (z[1] - prs[1]) / NOISE
                elif signal == "spike":
                    s2 = z[1] - rate[1][None, :]
                else:   # "event": only at the sender's spikes, z (1 - p)/noise; the receiver subtracts its running mean
                    s2 = z[1] * (1 - prs[1]) / NOISE
                Hj = (s2 @ Wg) * g_recv[None, :]                       # [B, j]
                if signal == "event":
                    Hraw = Hj
                    Hj = Hraw - hmean[None, :]
                    hmean = 0.999 * hmean + 0.001 * Hraw.mean(0)
                psi1 = prs[0] * (1 - prs[0]) / NOISE
                elh += (Hj * psi1)[:, :, None] * zin[0][:, None, :]
            vo = ALPHA * vo + inp @ Wo.T - zo * THR
            effo = vo - THR
            uo = rng.random((B, 2))
            zo = (uo < sig(effo / NOISE)).astype(float)
            count += zo
            for l in range(L - 1, -1, -1):   # online one-step pivot relevance (per spike)
                e, u_, Wk, Rk = (effo, uo, Wo, np.ones(2)) if l == L - 1 else (effs[l + 1], us[l + 1], W[l + 1], R[l + 1])
                thr = (NOISE * np.log(u_ / (1 - u_)))[:, :, None]
                e_with = e[:, :, None]
                e_wo = e_with - Wk[None] * z[l][:, None, :]
                flip = ((e_with > thr) != (e_wo > thr)).astype(float) * (Wk[None] != 0)
                Tr[l] = d * Tr[l] + (1 - d) * (flip * Rk[None, :, None]).sum(1).mean(0)
                rate[l] = d * rate[l] + (1 - d) * z[l].mean(0)
                R[l] = 1.0 - np.exp(-Tr[l] / np.maximum(rate[l], 1e-3))
        act = np.argmax(count + 1e-3 * rng.random((B, 2)), 1)
        r = (act == labels[pid]).astype(float)
        acc.append(r.mean())
        delta = r - base
        base = 0.99 * base + 0.01 * r.mean()
        g0 = (delta[:, None, None] * (el[0] + c * elh)).mean(0)
        opt[0].step(W[0], g0)
        opt[1].step(W[1], (delta[:, None, None] * el[1]).mean(0))
        W[1] *= C
        if bi % 100 == 0:
            Rhist.append(R[0].copy())
    acc = np.array(acc)
    n = len(acc)
    # relevance spread over L1 at the end: fraction of units above half the max, and the mean
    R1 = R[0]
    return (float(acc.mean()), float(acc[-n // 5:].mean()), float(R1.mean()),
            float((R1 > 0.5 * R1.max()).mean()))


if __name__ == "__main__":
    batches, NS = int(sys.argv[1]), int(sys.argv[2])
    cs = [float(x) for x in sys.argv[3].split(",")]
    dead = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    signal = sys.argv[5] if len(sys.argv) > 5 else "score"
    for c in cs:
        jobs = [(m, s, batches, c, dead, signal) for m in MODES for s in range(NS)]
        with Pool(22) as pool:
            res = pool.map(run, jobs)
        ref = np.array(res[:NS]); ref_all = np.array(res[NS:2 * NS])
        print(f"hop c {c}  dead {dead}  signal {signal}  batches {batches}  seeds {NS}")
        for i, m in enumerate(MODES):
            ch = np.array(res[i * NS:(i + 1) * NS])
            mu, se = ch.mean(0), ch.std(0, ddof=1) / np.sqrt(NS)
            dif = ch[:, 1] - ref[:, 1]
            print(f"{m:9s} last fifth {mu[1]:.3f} +- {se[1]:.3f}  paired vs none {dif.mean():+.3f} +- "
                  f"{dif.std(ddof=1) / np.sqrt(NS) if i else 0:.3f}   mean acc {mu[0]:.3f}   "
                  f"L1 mean R {mu[2]:.3f}  L1 frac R > max/2 {mu[3]:.2f}", flush=True)
            if i > 1:
                da = ch[:, 1] - ref_all[:, 1]
                print(f"          paired vs all {da.mean():+.3f} +- {da.std(ddof=1) / np.sqrt(NS):.3f}", flush=True)
