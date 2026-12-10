"""Feedback links between hidden units that are not forward-connected (user 2026-12-10).
Same structure as the 1-hop rule, credit_j = sum_k A_kj(x) Sbar_k, but the neighbours k are reached through feedback
links d steps ahead (E_{l+d}, inside j's forward cone), not only the directly connected targets. Only the mean Sbar is
propagated (chained mean measured links, as in deep_jacobian_toy.py); nothing else travels.
A_kj: what each feedback link learns = the average exact d-step counterfactual along the realised trajectory,
   M_d = Delta_{l+d-1}(t+d-1) ... Delta_l(t)   (product of exact one-step flip effects, averaged as a product)
   fb_mean   A = Mbar
   fb_psi    A = Mbar x psi_k(t) / psibar_k     (k sends its current sensitivity with its mean)
Estimators per E layer (cosine with the intervention truth):
   fh_exact        1-hop rule (directly connected targets)
   fh2             2 hops in the current state (realised next state; one step late) - reference
   front{d}_{v}    frontier: sum over k in E_{l+d} of A_kj Sbar_k            (v = mean | psi)
   blend{R}_{v}    mean of fh_exact and the frontier estimates for d in R, each scaled to unit norm (R = radius set)
Usage: python deep_jacobian_feedback.py seeds L [steps] [n_eval]
"""
import sys
import numpy as np
from multiprocessing import Pool
import deep_jacobian_toy as T

RADII = (2, 3, 4)
SETS = {"2": (2,), "23": (2, 3), "234": (2, 3, 4)}
ROWS = 4          # batch rows used for the d-step statistics
EVERY = 2         # update the d-step statistics every EVERY steps
CONE = 1.5        # cone radius (cells) per step of distance


def delta(W, zj, ak):
    return T.sig((ak[..., :, None] + W * (1 - zj[..., None, :])) / T.NOISE) - T.sig((ak[..., :, None] - W * zj[..., None, :]) / T.NOISE)


def run(args):
    seed, L, steps, n_eval = args
    rng = np.random.default_rng(seed)
    net = T.make_net(rng, L)
    n = T.S * T.S
    mean = T.Stats(net, 1)
    B = T.B
    ff = {l: [W for (s_, t_, W, _) in net["conns"] if s_ == f"E{l}" and t_ == f"E{l + 1}"][0] for l in range(1, L)}
    xy = T.coords(T.S, T.S)
    dd = np.abs(xy[:, None, :] - xy[None, :, :]); dd = np.minimum(dd, T.S - dd); dist = np.sqrt((dd ** 2).sum(-1))
    cone = {d: dist <= CONE * d for d in RADII}
    Mbar = {(l, d): np.zeros((n, n)) for l in range(1, L) for d in RADII if l + d <= L}
    cnt = 0
    hist = []          # per step: {l: Delta_l (ROWS, n, n)} for the E_l -> E_{l+1} forward connections
    z = {p: (rng.random((B, net["size"][p])) < 0.1).astype(T.DT) for p in net["pops"]}
    p = {q: np.full((B, net["size"][q]), 0.1) for q in net["pops"]}
    layers = T.eval_layers(L)
    eval_steps = set(np.linspace(T.WARM, steps - 2, n_eval).astype(int))
    rec, pending = {}, None
    for t in range(steps):
        ctx = (t // T.BLOCK) % 2
        a, pnew, znew = T.step(net, z, ctx, rng)
        rin = T.in_rate(ctx)
        pnew["IN"] = np.broadcast_to(rin, (B, n))
        znew["IN"] = (rng.random((B, n)) < rin).astype(T.DT)
        po_new = T.p_out(net, z)
        mean.update(z, p, znew, pnew, po_new, np.ones((B, 1)))
        # one-step exact flip effects E_l(t) -> E_{l+1}(t+1), rows 0..ROWS-1
        hist.append({l: delta(ff[l], z[f"E{l}"][:ROWS], a[f"E{l + 1}"][:ROWS]) for l in range(1, L)})
        if len(hist) > max(RADII) + 1:
            hist.pop(0)
        # d-step products ending now: M_d(t-d+1) = Delta_{l+d-1}(t) ... Delta_l(t-d+1)
        if t % EVERY == 0 and t > max(RADII):
            cnt += 1
            for (l, d), Mb in Mbar.items():
                M = hist[-d][l]
                for i in range(1, d):
                    M = hist[-d + i][l + i] @ M
                Mb += (M.mean(0) * cone[d] - Mb) / cnt
        if pending is not None:   # fh2 needs the realised next state
            D_t, Do_t, Js, ml_p, mo_p, ests = pending
            z1 = {q: z[q][0] for q in net["pops"]}
            a1 = {q: a[q][0] for q in a}
            D1 = [delta(W, z1[s_], a1[t_]) for (s_, t_, W, _) in net["conns"]]
            ao1 = z1[f"E{L}"] @ net["Wo"].T
            Do1 = delta(net["Wo"], z1[f"E{L}"], ao1)
            for l, J in Js.items():
                hz = L - l + 5
                Sb2 = T.sweep(net, ml_p, mo_p, max(hz - 2, 1))
                S1 = {q: T.first_hop(net, q, D1, Do1, Sb2) for q in net["pops"][1:]}
                ests[l]["fh2"] = T.first_hop(net, f"E{l}", D_t, Do_t, S1)
                for k, v in ests[l].items():
                    rec.setdefault(k, {}).setdefault(l, []).append(T.cos(v, J))
            pending = None
        if t in eval_steps:
            z0 = {q: z[q][0] for q in net["pops"]}
            a0 = {q: a[q][0] for q in a}
            ml, mo = mean.links(np.ones(1))
            D = [delta(W, z0[s_], a0[t_]) for (s_, t_, W, _) in net["conns"]]
            ao = z0[f"E{L}"] @ net["Wo"].T
            Do = delta(net["Wo"], z0[f"E{L}"], ao)
            Js, ests = {}, {}
            for l in layers:
                pop = f"E{l}"
                hz = L - l + 5
                J = T.truth(net, z0, ctx, pop, hz, rng)
                Js[l] = J
                Sbar = T.sweep(net, ml, mo, hz - 1)
                e = {"fh_exact": T.first_hop(net, pop, D, Do, Sbar)}
                fr = {}
                for d in RADII:
                    if (l, d) not in Mbar:
                        continue
                    k_pop = f"E{l + d}"
                    Sk = T.sweep(net, ml, mo, max(hz - d, 1))[k_pop]
                    pk = p[k_pop][0]
                    ratio = (pk * (1 - pk)) / np.maximum(mean.psib[k_pop], 1e-6)
                    fr[(d, "mean")] = Mbar[(l, d)].T @ Sk
                    fr[(d, "psi")] = (Mbar[(l, d)] * ratio[:, None]).T @ Sk
                    e[f"front{d}_mean"] = fr[(d, "mean")]
                    e[f"front{d}_psi"] = fr[(d, "psi")]
                for name, R in SETS.items():
                    for v in ("mean", "psi"):
                        parts = [e["fh_exact"]] + [fr[(d, v)] for d in R if (d, v) in fr]
                        e[f"blend{name}_{v}"] = np.mean([u / (np.linalg.norm(u) + 1e-12) for u in parts], 0)
                ests[l] = e
            pending = (D, Do, Js, ml, mo, ests)
        z, p = znew, pnew
    return {k: {l: float(np.mean(v)) for l, v in d.items()} for k, d in rec.items()}


if __name__ == "__main__":
    NS, L = int(sys.argv[1]), int(sys.argv[2])
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 8000
    n_eval = int(sys.argv[4]) if len(sys.argv) > 4 else 15
    with Pool(min(NS, 16)) as pool:
        res = pool.map(run, [(s, L, steps, n_eval) for s in range(NS)])
    layers = T.eval_layers(L)
    print(f"feedback links  L {L}  seeds {NS}  steps {steps}  evals {n_eval}  radii {RADII}  cone {CONE}/step")
    print("cosine with the truth per E layer " + " ".join(f"L{l}" for l in layers))
    keys = ["fh_exact", "fh2"] + [f"front{d}_{v}" for d in RADII for v in ("mean", "psi")] + \
           [f"blend{nm}_{v}" for nm in SETS for v in ("mean", "psi")]
    for k in keys:
        rows = [[r.get(k, {}).get(l, np.nan) for l in layers] for r in res]
        a = np.array(rows, float)
        mu, se = np.nanmean(a, 0), np.nanstd(a, 0, ddof=1) / np.sqrt(NS)
        print(f"{k:16s} " + "  ".join("   -       " if np.isnan(m) else f"{m:.3f}+-{e:.3f}" for m, e in zip(mu, se)),
              flush=True)
