"""What should relevance modulate? Learning toy for the pivotal-spike relevance (relevance_pivot).

Like the headless arm: the output weights are FROZEN (random), only the hidden layers learn, by spike REINFORCE
(dlogP/dw = (z - p) / NOISE x zbar, trace over the episode, delta = r - baseline, Adam - the arm's spike select is
the same Bernoulli-spike actor). L ALIF layers with escape noise; a fraction `dead` of each hidden layer's units have
no outgoing weights (masked: relevance 0). Task: NPAT random input patterns (rate coded) with random binary labels;
action = the output with more spikes.

Online relevance (the GPU's one-step pivot): at j's spike, for each target k, flip = did j's input change k's spike
for k's realised noise; trace_j <- d trace_j + (1 - d) sum_k flip R_k; R_j = 1 - exp(-trace_j / rate_j); outputs 1.

Uses (opts "use"):
  none     baseline
  lr       per-neuron Adam step x 2 R / (R + h)     (h: the layer's median R - toy shortcut for a fixed half)
  anti     per-neuron Adam step x 2 h / (R + h)     (irrelevant units learn faster: recruitment)
  noise    per-neuron escape noise x clip(2 R / (R + h), .25, 2)   (exploration where it reaches the output)
  oracle   step x live mask (dead-ended units do not learn)
Usage: python relevance_use_toy.py [batches]
"""
import sys
import numpy as np
from multiprocessing import Pool

NIN, T, B, NPAT = 16, 16, 32, 32
ALPHA, RHO, BETA_A, THR, NOISE = 0.8, 0.95, 0.5, 1.0, 0.3


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class Adam:
    def __init__(self, shape, lr):
        self.m, self.v, self.t, self.lr = np.zeros(shape), np.zeros(shape), 0, lr

    def step(self, w, g, row_scale=None):
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        upd = self.lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8)
        w += upd if row_scale is None else upd * row_scale[:, None]


def run(args):
    use, seed, batches, opts = args
    L, H = opts.get("L", 2), opts.get("H", 48)
    rng = np.random.default_rng(seed)
    sizes = [NIN] + [H] * L
    W = [rng.normal(0, 1.5 / np.sqrt(sizes[l]), (H, sizes[l])) for l in range(L)]
    Wo = rng.normal(0, 3.0 / np.sqrt(H), (2, H))
    live = [rng.random(H) >= opts.get("dead", 0.5) for _ in range(L)]
    mask = []
    for l in range(L):
        live[l][rng.integers(H)] = True
        (Wo if l == L - 1 else W[l + 1])[:] *= live[l][None, :]
    for l in range(1, L):
        mask.append(live[l - 1][None, :].astype(float))
    pats = (rng.random((NPAT, NIN)) < 0.3).astype(float) * 0.5
    labels = rng.integers(0, 2, NPAT)
    opt = [Adam(w.shape, opts.get("lr", 3e-3)) for w in W]
    d = 0.999
    R = [np.zeros(H) for _ in range(L)]
    Tr = [np.zeros(H) for _ in range(L)]
    rate = [np.full(H, 0.05) for _ in range(L)]
    noise = [np.full(H, NOISE) for _ in range(L)]
    base, acc = 0.5, []
    for bi in range(batches):
        pid = rng.integers(0, NPAT, B)
        rin = pats[pid]
        v = [np.zeros((B, H)) for _ in range(L)]
        a = [np.zeros((B, H)) for _ in range(L)]
        z = [np.zeros((B, H)) for _ in range(L)]
        zin = [np.zeros((B, sizes[l])) for l in range(L)]
        el = [np.zeros((B,) + w.shape) for w in W]
        vo, zo, count = np.zeros((B, 2)), np.zeros((B, 2)), np.zeros((B, 2))
        for t in range(T):
            inp = (rng.random((B, NIN)) < rin).astype(float)
            effs, us = [], []
            for l in range(L):
                zin[l] = ALPHA * zin[l] + inp
                v[l] = ALPHA * v[l] + inp @ W[l].T - z[l] * THR
                eff = v[l] - THR - BETA_A * a[l]
                nz = noise[l][None, :]
                p = sig(eff / nz)
                u = rng.random((B, H))
                z[l] = (u < p).astype(float)
                el[l] += ((z[l] - p) / nz)[:, :, None] * zin[l][:, None, :]
                a[l] = RHO * a[l] + z[l]
                effs.append(eff); us.append((u, nz))
                inp = z[l]
            vo = ALPHA * vo + inp @ Wo.T - zo * THR
            effo = vo - THR
            uo = rng.random((B, 2))
            zo = (uo < sig(effo / NOISE)).astype(float)
            count += zo
            # one-step pivot relevance (realised noise), linear send, noisy-OR at the sender
            for l in range(L - 1, -1, -1):
                if l == L - 1:
                    e, u_, nz_, Wk, Rk = effo, uo, NOISE, Wo, np.ones(2)
                else:
                    e, (u_, nz_), Wk, Rk = effs[l + 1], us[l + 1], W[l + 1], R[l + 1]
                thr = (nz_ * np.log(u_ / (1 - u_)))[:, :, None]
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
        for l in range(L):
            g = (delta[:, None, None] * el[l]).mean(0)
            h = np.median(R[l][live[l]]) + 1e-6 if live[l].any() else 1.0
            rs = None
            if bi > opts.get("warm", 50):
                if use == "lr":
                    rs = 2 * R[l] / (R[l] + h)
                elif use == "anti":
                    rs = 2 * h / (R[l] + h)
                elif use == "oracle":
                    rs = live[l].astype(float) * (H / max(1, live[l].sum()))
                elif use == "oracle1":     # unscaled: live units at the base step, dead-ended ones frozen
                    rs = live[l].astype(float)
                elif use == "lr_p":        # sharper gate: 2 R^4 / (R^4 + h^4)
                    rs = 2 * R[l] ** 4 / (R[l] ** 4 + h ** 4)
                elif use == "noise":
                    noise[l] = NOISE * np.clip(2 * R[l] / (R[l] + h), 0.25, 2.0)
            opt[l].step(W[l], g, rs)
            if l > 0:
                W[l] *= mask[l - 1]
    acc = np.array(acc)
    n = len(acc)
    return float(acc.mean()), float(acc[-n // 5:].mean()), float(acc[:n // 5].mean())


if __name__ == "__main__":
    batches = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    seeds = range(8)
    uses = ("none", "lr", "anti", "noise", "oracle", "oracle1", "lr_p", "none_lr2")
    jobs = [(u.replace("_lr2", ""), s, batches, {"lr": 6e-3} if u.endswith("_lr2") else {}) for u in uses for s in seeds]
    with Pool(22) as pool:
        res = pool.map(run, jobs)
    for i, u in enumerate(uses):
        ch = np.array(res[i * 8:(i + 1) * 8])
        m, se = ch.mean(0), ch.std(0, ddof=1) / np.sqrt(8)
        print(f"{u:7s} mean acc {m[0]:.3f} +- {se[0]:.3f}   last fifth {m[1]:.3f} +- {se[1]:.3f}   first fifth {m[2]:.3f}",
              flush=True)
