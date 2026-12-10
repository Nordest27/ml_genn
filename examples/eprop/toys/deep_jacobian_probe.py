"""Supervised probe: how much of the per-state Jacobian can local measures explain, and which ones? (user 2026-12-10)
Uses deep_jacobian_toy.py's relay stack and measured links. NOT a learning rule (no neuron has the truth): it regresses the
intervention truth J[j, m] on candidate local measures, fit on half of the states and tested on the other half
(weights shared per layer), to get (a) the ceiling for any local regressor and (b) which measure groups carry information.

Model per layer: J_jm ~ sum_{base b, scalar g} theta_bg base_b(j, m) scalar_g(j)   (bases carry the sign / output index)
 bases:   slow  Sbar_jm (chained mean measured links)
          now   fh_exact_jm (exact local flip effect into the targets x Sbar of the targets), fh_psi_jm
          stale msg_jm = sum_k s_kj FH_k(t-1) (targets' first-hop estimates one step ago, sent back one hop)
 scalars: 1 (always)
          own    margin a_j(t), p_j, psi_j, z_j, noise score, rate trace, input-drive trace
          neigh  excitatory drive, inhibitory drive, local E activity (lateral-kernel weighted)
          tgt    |w|-weighted mean of the targets' next pre-activation and psi (what the synapses see now)
          slow   R_j = |Sbar_j|
Noise ceiling: the truth is a REPS-rollout average; two independent truths for some states give cos(J_a, J_b); a perfect
predictor reaches about sqrt(cos(J_a, J_b)) against one noisy truth.
Usage: python deep_jacobian_probe.py seeds L [train_steps] [n_states]
"""
import sys
import numpy as np
from multiprocessing import Pool
import deep_jacobian_toy as T

BASES = ("slow", "now_exact", "now_psi", "stale")
SCALARS = {"own": ["margin", "p", "psi", "z", "nz", "rate", "drive_tr"], "neigh": ["edrive", "idrive", "loce"],
           "tgt": ["tgt_margin", "tgt_psi"], "slow": ["R"]}


def all_first_hop(net, z0, a0, ml, mo, Sbar):
    """first-hop estimates for every population (what each unit would send back)"""
    D = []
    for (src, tgt, W, _) in net["conns"]:
        zj, ak = z0[src], a0[tgt]
        D.append(T.sig((ak[:, None] + W * (1 - zj[None, :])) / T.NOISE) - T.sig((ak[:, None] - W * zj[None, :]) / T.NOISE))
    EL = f"E{net['L']}"
    ao = z0[EL] @ net["Wo"].T
    Do = T.sig((ao[:, None] + net["Wo"] * (1 - z0[EL][None, :])) / T.NOISE) - T.sig((ao[:, None] - net["Wo"] * z0[EL][None, :]) / T.NOISE)
    FH = {p: T.first_hop(net, p, D, Do, Sbar) for p in net["pops"][1:]}
    return D, Do, ao, FH


def collect(args):
    seed, L, steps, n_states = args
    rng = np.random.default_rng(seed)
    net = T.make_net(rng, L)
    mean = T.Stats(net, 1)
    B = T.B
    z = {p: (rng.random((B, net["size"][p])) < 0.1).astype(T.DT) for p in net["pops"]}
    p = {q: np.full((B, net["size"][q]), 0.1) for q in net["pops"]}
    a_cur = {q: np.zeros((B, net["size"][q])) for q in net["pops"][1:]}    # pre-activation that produced z
    rate = {q: np.full((B, net["size"][q]), 0.2) for q in net["pops"][1:]}
    drv = {q: np.zeros((B, net["size"][q])) for q in net["pops"][1:]}
    zprev = {q: v.copy() for q, v in z.items()}
    layers = T.eval_layers(L)
    total = steps + 20 * n_states
    eval_at = set(range(steps, total, 20))
    FHprev = None
    rows = {l: [] for l in layers}
    rep = []
    lat = {f"E{l}": [W for (s, t, W, _) in net["conns"] if s == f"E{l}" and t == f"E{l}"][0] for l in range(1, L + 1)}
    for t in range(total):
        ctx = (t // T.BLOCK) % 2
        a, pnew, znew = T.step(net, z, ctx, rng)
        rin = T.in_rate(ctx)
        pnew["IN"] = np.broadcast_to(rin, (B, T.S * T.S))
        znew["IN"] = (rng.random((B, T.S * T.S)) < rin).astype(T.DT)
        po_new = T.p_out(net, z)
        if t < steps:
            mean.update(z, p, znew, pnew, po_new, np.ones((B, 1)))
        need = (t + 1) in eval_at or t in eval_at
        if need:
            z0 = {q: z[q][0] for q in net["pops"]}
            a0 = {q: a[q][0] for q in a}
            ml, mo = mean.links(np.ones(1))
            Sb = {}
            def Sbar(h):
                if h not in Sb:
                    Sb[h] = T.sweep(net, ml, mo, h)
                return Sb[h]
            D, Do, ao, FH = all_first_hop(net, z0, a0, ml, mo, Sbar(L + 3))
        if t in eval_at and FHprev is not None:
            for l in layers:
                pop = f"E{l}"
                hz = L - l + 5
                J = T.truth(net, z0, ctx, pop, hz, rng)
                if len(rep) < 3 * len(layers):
                    rep.append((l, J, T.truth(net, z0, ctx, pop, hz, rng)))
                Sl = Sbar(hz - 1)
                fh_exact = T.first_hop(net, pop, D, Do, Sl)
                Dpsi = []
                for (src, tgt, W, _), s in zip(net["conns"], ml):
                    pk = T.sig(a0[tgt] / T.NOISE)
                    Dpsi.append(s * (pk * (1 - pk) / mean.psib[tgt])[:, None])
                po0 = T.sig(ao / T.NOISE)
                fh_psi = T.first_hop(net, pop, Dpsi, mo * (po0 * (1 - po0) / mean.psibo)[:, None], Sl)
                msg = np.zeros_like(fh_exact)
                tm, tp, tw = np.zeros(net["size"][pop]), np.zeros(net["size"][pop]), np.zeros(net["size"][pop])
                for (src, tgt, W, _), s in zip(net["conns"], ml):
                    if src == pop:
                        msg += s.T @ FHprev[tgt]
                        aw = np.abs(W)
                        pk = T.sig(a0[tgt] / T.NOISE)
                        tm += aw.T @ a0[tgt]; tp += aw.T @ (pk * (1 - pk)); tw += aw.sum(0)
                if pop == f"E{L}":
                    aw = np.abs(net["Wo"])
                    tm += aw.T @ ao; tp += aw.T @ (po0 * (1 - po0)); tw += aw.sum(0)
                    msg += mo.T   # the motor pools' message to the top layer: their slow link (one hop)
                tw = np.maximum(tw, 1e-9)
                Sb_l = Sbar(hz)[pop]
                pj, zj, aj = p[pop][0], z[pop][0], a_cur[pop][0]
                psi = pj * (1 - pj)
                ed = sum(zprev[s_][0] @ W.T for (s_, t_, W, _) in net["conns"] if t_ == pop and W.min() >= 0)
                idr = sum(-(zprev[s_][0] @ W.T) for (s_, t_, W, _) in net["conns"] if t_ == pop and W.min() < 0)
                sc = {"margin": aj, "p": pj, "psi": psi, "z": zj, "nz": (zj - pj) / np.maximum(psi, 0.02),
                      "rate": rate[pop][0], "drive_tr": drv[pop][0], "edrive": ed, "idrive": idr,
                      "loce": z[pop][0] @ lat[pop].T, "tgt_margin": tm / tw, "tgt_psi": tp / tw,
                      "R": np.linalg.norm(Sb_l, axis=1)}
                base = {"slow": Sb_l, "now_exact": fh_exact, "now_psi": fh_psi, "stale": msg}
                rows[l].append((J, base, sc))
        if need:
            FHprev = FH
        for q in net["pops"][1:]:
            rate[q] = 0.95 * rate[q] + 0.05 * znew[q]
            drv[q] = 0.9 * drv[q] + 0.1 * a[q]
        zprev = z
        a_cur = {q: a[q] for q in a}
        z, p = znew, pnew
    return rows, rep


def design(base, sc, use_b, use_s):
    """feature matrix (n * M, F): base_b(j, m) x scalar_g(j), scalars standardised per state-free constants"""
    cols = []
    for b in use_b:
        cols.append(base[b])
        for g in use_s:
            cols.append(base[b] * sc[g][:, None])
    return np.stack([c.ravel() for c in cols], 1)


def fit_eval(rows, use_b, use_s, lam=1e-3):
    n = len(rows)
    tr, te = rows[: n // 2], rows[n // 2:]
    # standardise scalars with training statistics
    mu = {g: np.mean([r[2][g] for r in tr]) for g in sum(SCALARS.values(), [])}
    sd = {g: np.std([r[2][g] for r in tr]) + 1e-9 for g in mu}
    norm = lambda sc: {g: (v - mu[g]) / sd[g] for g, v in sc.items()}
    X = np.concatenate([design(b, norm(s), use_b, use_s) for _, b, s in tr])
    y = np.concatenate([J.ravel() for J, _, _ in tr])
    sx = np.sqrt((X ** 2).mean(0)) + 1e-12
    Xn = X / sx
    th = np.linalg.solve(Xn.T @ Xn + lam * len(y) * np.eye(Xn.shape[1]), Xn.T @ y) / sx
    cs = [T.cos(design(b, norm(s), use_b, use_s) @ th, J) for J, b, s in te]
    return float(np.mean(cs))


def main():
    NS, L = int(sys.argv[1]), int(sys.argv[2])
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
    n_states = int(sys.argv[4]) if len(sys.argv) > 4 else 60
    with Pool(min(NS, 8)) as pool:
        out = pool.map(collect, [(s, L, steps, n_states) for s in range(NS)])
    layers = T.eval_layers(L)
    allS = sum(SCALARS.values(), [])
    specs = [("slow only (Sbar)", ["slow"], []), ("now_exact only (fh_exact)", ["now_exact"], []),
             ("all bases, no scalars", list(BASES), []),
             ("all bases x all scalars", list(BASES), allS)]
    for b in BASES:
        specs.append((f"  drop base {b}", [x for x in BASES if x != b], allS))
    for g, names in SCALARS.items():
        specs.append((f"  drop scalars {g}", list(BASES), [x for x in allS if x not in names]))
    for g, names in SCALARS.items():
        specs.append((f"  bases x only {g}", list(BASES), names))
    print(f"deep jacobian probe  L {L}  seeds {NS}  train {steps}  states {n_states} (half fit / half test)  layers {layers}")
    for ll in layers:
        cc = [T.cos(a, b) for o in out for (l, a, b) in o[1] if l == ll]
        print(f"truth repeat L{ll}: cos(J_a, J_b) {np.mean(cc):.3f}  -> perfect-predictor ceiling ~{np.sqrt(max(np.mean(cc), 0)):.3f}")
    print("test cosine per layer " + " ".join(f"L{l}" for l in layers))
    for name, ub, us in specs:
        res = np.array([[fit_eval(o[0][l], ub, us) for l in layers] for o in out])
        mu, se = res.mean(0), res.std(0, ddof=1) / np.sqrt(NS)
        print(f"{name:30s} " + "  ".join(f"{m:.3f}+-{e:.3f}" for m, e in zip(mu, se)), flush=True)


if __name__ == "__main__":
    main()
