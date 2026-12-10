"""Does pivotal relevance degrade with depth? (user 2026-12-09)
Same units / task / online one-step pivot relevance as relevance_hop_toy.py, but L hidden layers (dense input -> layer 1,
sparse FAN between hidden layers, all hidden units of the last layer read out). Hidden layers learn with their own
spike-REINFORCE only (no hop). Per layer at the end: mean R of active units (per-spike relevance), active fraction
(rate > 0.01), total influence mean(R x rate), and R Gini over units.
Optional rewiring (third arg "homeo"): every 25 batches unit j rewires one outgoing synapse with prob
0.4 max(0, 1 - R_j / mean R of its layer) (least relevant target dropped, random one added) - does it flatten the
depth profile?
Optional hop (fourth arg none|all|rel|chain|chain_rel; chain forwards the received hop x psi up the sweep): every layer below the top also gets the one-step score hop from the layer above
(c 3), gated by the sender's R normalised per layer for rel.
Usage: python relevance_depth_toy.py batches seeds [homeo|plain] [none|all|rel]
"""
import sys
import numpy as np
from multiprocessing import Pool

NIN, T, B, NPAT, H, FAN = 16, 16, 32, 32, 48, 6
ALPHA, RHO, BETA_A, THR, NOISE = 0.8, 0.95, 0.5, 1.0, 0.3
DEPTHS = (2, 3, 4, 6)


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


def gini(x):
    s = np.sort(x); n = len(s)
    return float((2 * np.arange(1, n + 1) - n - 1) @ s / (n * s.sum() + 1e-12))


def run(args):
    L, seed, batches, rewire = args[:4]
    hop = args[4] if len(args) > 4 else "none"   # one-step score hop from layer l+1 to l: none | all | rel
    chop = 3.0
    rng = np.random.default_rng(seed)
    W = [rng.normal(0, 1.5 / np.sqrt(NIN), (H, NIN))]
    C = [np.ones((H, NIN), bool)]
    for _ in range(L - 1):
        c = np.zeros((H, H), bool)
        for j in range(H):
            c[rng.choice(H, FAN, replace=False), j] = True
        w = np.zeros((H, H)); w[c] = rng.normal(0, 1.5 / np.sqrt(FAN), c.sum())
        W.append(w); C.append(c)
    Wo = rng.normal(0, 3.0 / np.sqrt(H), (2, H))
    pats = (rng.random((NPAT, NIN)) < 0.3).astype(float) * 0.5
    labels = rng.integers(0, 2, NPAT)
    opt = [Adam(w.shape, 3e-3) for w in W]
    d = 0.999
    R = [np.zeros(H) for _ in range(L)]
    Tr = [np.zeros(H) for _ in range(L)]
    rate = [np.full(H, 0.05) for _ in range(L)]
    base, acc = 0.5, []
    for bi in range(batches):
        pid = rng.integers(0, NPAT, B)
        rin = pats[pid]
        v = [np.zeros((B, H)) for _ in range(L)]
        a = [np.zeros((B, H)) for _ in range(L)]
        z = [np.zeros((B, H)) for _ in range(L)]
        zin = [np.zeros((B, NIN))] + [np.zeros((B, H)) for _ in range(L - 1)]
        el = [np.zeros((B,) + w.shape) for w in W]
        elh = [np.zeros((B,) + w.shape) for w in W]
        gates = [R[l + 1] / (R[l + 1].mean() + 1e-12) if hop in ("rel", "chain_rel") else np.ones(H) for l in range(L - 1)]
        vo, zo, count = np.zeros((B, 2)), np.zeros((B, 2)), np.zeros((B, 2))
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
            if hop != "none":   # each layer l < L gets layer l+1's noise scores through the (sender-gated) weights
                Hup = np.zeros((B, H))   # chain: the hop received by layer l+1 is forwarded with its own score
                for l in range(L - 2, -1, -1):
                    s_up = (z[l + 1] - prs[l + 1]) / NOISE
                    if hop.startswith("chain"):
                        s_up = s_up + Hup * prs[l + 1] * (1 - prs[l + 1]) / NOISE
                    Hj = s_up @ (W[l + 1] * gates[l][:, None])
                    Hup = Hj
                    elh[l] += (Hj * prs[l] * (1 - prs[l]) / NOISE)[:, :, None] * zin[l][:, None, :]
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
                flip = ((e_with > thr) != (e_wo > thr)).astype(float) * (Wk[None] != 0)
                tot = (flip * Rk[None, :, None]).sum(1).mean(0)
                Tr[l] = d * Tr[l] + (1 - d) * tot
                rate[l] = d * rate[l] + (1 - d) * z[l].mean(0)
                R[l] = 1.0 - np.exp(-Tr[l] / np.maximum(rate[l], 1e-3))
        act = np.argmax(count + 1e-3 * rng.random((B, 2)), 1)
        r = (act == labels[pid]).astype(float)
        acc.append(r.mean())
        delta = r - base
        base = 0.99 * base + 0.01 * r.mean()
        for l in range(L):
            opt[l].step(W[l], (delta[:, None, None] * (el[l] + chop * elh[l])).mean(0))
            W[l] *= C[l]
        if rewire and bi > 0 and bi % 25 == 0:
            for l in range(L - 1):          # unit j of layer l rewires its synapses onto layer l + 1
                p_rw = 0.4 * np.maximum(0.0, 1.0 - R[l] / (R[l].mean() + 1e-9))
                Cn, Wn, On = C[l + 1], W[l + 1], opt[l + 1]
                for j in range(H):
                    if rng.random() >= p_rw[j]:
                        continue
                    tg = np.flatnonzero(Cn[:, j]); free = np.flatnonzero(~Cn[:, j])
                    k_out = tg[np.argmin(R[l + 1][tg])]
                    k_in = rng.choice(free)
                    Cn[k_out, j] = False; Wn[k_out, j] = 0.0
                    Cn[k_in, j] = True; Wn[k_in, j] = rng.normal(0, 0.3 * 1.5 / np.sqrt(FAN))
                    On.m[k_out, j] = On.v[k_out, j] = 0.0
    acc = np.array(acc)
    out = [float(acc[-len(acc) // 5:].mean())]
    for l in range(L):
        active = rate[l] > 0.01
        out += [float(R[l][active].mean()) if active.any() else 0.0, float(active.mean()),
                float((R[l] * rate[l]).mean()), gini(R[l])]
    return out


if __name__ == "__main__":
    batches, NS = int(sys.argv[1]), int(sys.argv[2])
    rewire = len(sys.argv) > 3 and sys.argv[3] == "homeo"
    hop = sys.argv[4] if len(sys.argv) > 4 else "none"
    for L in DEPTHS:
        with Pool(22) as pool:
            res = np.array(pool.map(run, [(L, s, batches, rewire, hop) for s in range(NS)]))
        np.save(f"relevance_depth_L{L}_{hop}_rw{int(rewire)}_n{NS}.npy", res)
        mu, se = res.mean(0), res.std(0, ddof=1) / np.sqrt(NS)
        print(f"depth {L}  hop {hop}  rewire {rewire}  batches {batches}  seeds {NS}   last fifth {mu[0]:.3f} +- {se[0]:.3f}")
        for l in range(L):
            i = 1 + 4 * l
            print(f"   layer {l + 1} (top = {L}):  R active {mu[i]:.3f} +- {se[i]:.3f}   active frac {mu[i + 1]:.2f}   "
                  f"R x rate {mu[i + 2]:.5f} +- {se[i + 2]:.5f}   Gini {mu[i + 3]:.2f}", flush=True)
