"""Learning with the measured Jacobian vs feedback alignment on the deep relay stack (user 2026-12-10).
Network: deep_jacobian_toy.py (E/I sheets, relay E_{l-1} -> E_l, lateral E -> E, Bernoulli units, context blocks).
Task: fixed random readout Wo (never learns); target p_out = (0.9, 0.1) in context 0 and (0.1, 0.9) in context 1, so the
hidden layers must reshape what reaches the readout. Plastic: excitatory E weights (forward IN/E_{l-1} -> E_l and
lateral E_l -> E_l) of the layers in PLASTIC ("all" or "low" = layers <= L/2, which forces credit to travel down).
Update: dW_kj = eta * mean_b [ L_k * psi_k(t) / NOISE * z_j(t-1) ],  L_k = C_k . (y - p_out),  weights kept in [0, WMAX].
Credit C (n, M) per E layer, scaled to unit rms per layer each step (arms differ only in direction):
   a  jac     exact first hop in the current state into the slow measured mean Sbar (Sbar tracks the network: EMA links)
   b  fa      fixed random feedback per neuron (feedback alignment)
   c  jac+fa  unit(jac) + unit(fa)
   d  frozen  no hidden learning (control)
Online arms (what a device would do; user 2026-12-10: "S as a quantity injected by all motor neurons"): every step each
synapse sends Delta_kj(t) x S_k back (exact flip effect, dense); S_j <- S_j + (msg_j - S_j) / tau (slow mean of what
arrives); credit = msg_j (the first hop into the neighbours' slow S); the outputs inject at the top through Delta_out.
   vec          S has one channel per output (outputs inject unit vectors); credit . (y - p_out)       (K channels)
   sc_err       scalar S; every output injects its own learning signal (y_m - p_out_m); credit is the signal itself
   sc_err_fast  sc_err with tau 50 (tracks within a context block of 400 steps)
   sc_one       scalar S; every output injects 1 (all equally important); credit x sum_m (y_m - p_out_m)
   fbl          learned feedback weights (user 2026-12-10, "how is collapsing different"): each neuron stores B_j (M
                numbers, like e-prop's feedback weights) and receives the outputs' signal L = (y - p_out) through them,
                C_j = B_j . L (fast, one number). ONE scalar travels per synapse: Back_j = sum_k Delta_kj C_k (+ the
                output link at the top). B_j learns by LMS on it: B_j += ETA_B (Back_j - C_j) L (fixed point: the mean
                Jacobian, bootstrapped like TD). Credit = Back_j (the first hop, current state)
   fbl_c        the same, credit = C_j (the stored feedback alone, e-prop with B = the learned mean)
   src{a}       fbl with the middle E layer (E_{L//2}) as a partial source (user 2026-12-10, "sources beyond the
                outputs"): its neurons send back C_k + a (L_k - C_k) instead of C_k, L_k = their own Bernoulli credit
                (r - rbar)(z_k - p_k) / (p_k (1 - p_k)) on the state that reached the readout now (L - mid steps ago),
                r = -|err|^2 / 2 (an unbiased estimate of dE[r]/dp_k, the units of C). src0 = fbl; src1 = a pure
                REINFORCE source. Tests what a noisy source costs where it carries no extra (temporal) information
Recorded: task loss (mse of p_out) and accuracy over training; at n_eval points the cosine with the intervention truth of
jac and of the random feedback, per E layer (alignment: does the network come to match its feedback?).
Usage: python learn_jacobian_toy.py seeds L[,L...] [steps] [eta] [all|low] [n_eval] [arm,arm,...]
"""
import sys
import numpy as np
from multiprocessing import Pool
import deep_jacobian_toy as T

ARMS = ("jac", "fa", "jac+fa", "frozen")
TAU = 2000        # EMA horizon of the measured links (network is changing)
SB_EVERY = 20     # recompute Sbar every SB_EVERY steps
WMAX = 4.0
import os
SIGNED = os.environ.get("TOY_SIGNED", "0") == "1"   # user 2026-12-11: does feedback alignment need sign freedom?
WIN = 400         # loss window (one context block)
TAU_S = 2000      # online S: slow mean horizon (sc_err_fast: 50)
ONLINE = ("vec", "sc_err", "sc_err_fast", "sc_one")
FBL = ("fbl", "fbl_c")
ETA_B = 0.002     # fbl: LMS rate of the feedback weights (per step, normalised by |L|^2)


def delta(W, zj, ak):
    return T.sig((ak[..., :, None] + W * (1 - zj[..., None, :])) / T.NOISE) - T.sig((ak[..., :, None] - W * zj[..., None, :]) / T.NOISE)


def target(ctx):
    return np.array([0.9, 0.1]) if ctx == 0 else np.array([0.1, 0.9])


def unit(C):
    return C / (np.sqrt((C ** 2).mean()) + 1e-12)


def jac_credit(net, z, a, Sbar, pops):
    """exact first hop for each pop in pops, batched: (B, n, M)"""
    L = net["L"]
    out = {}
    for q in pops:
        C = 0.0
        for (src, tgt, W, _) in net["conns"]:
            if src == q:
                C = C + np.einsum("bkj,km->bjm", delta(W, z[src], a[tgt]), Sbar[tgt])
        if q == f"E{L}":
            ao = z[q] @ net["Wo"].T
            C = C + delta(net["Wo"], z[q], ao).transpose(0, 2, 1)
        out[q] = C
    return out


def run(args):
    seed, L, steps, eta, plastic, n_eval, arm = args
    rng = np.random.default_rng(seed)
    net = T.make_net(rng, L)        # same network for every arm of a seed
    rng_fb = np.random.default_rng(1000 + seed)
    R = {f"E{l}": rng_fb.normal(size=(T.S * T.S, T.M)) for l in range(1, L + 1)}
    rng = np.random.default_rng(10_000 + seed)   # same dynamics noise stream start for every arm
    B = T.B
    mean = T.Stats(net, 1)
    learn = [l for l in range(1, L + 1) if plastic == "all" or l <= max(1, L // 2)]
    lpops = [f"E{l}" for l in learn]
    plastic_conns = [i for i, (s_, t_, W, m) in enumerate(net["conns"]) if t_ in lpops and (s_[0] == "E" or s_ == "IN")]
    z = {p: (rng.random((B, net["size"][p])) < 0.1).astype(T.DT) for p in net["pops"]}
    p = {q: np.full((B, net["size"][q]), 0.1) for q in net["pops"]}
    zprev = z
    layers = T.eval_layers(L)
    eval_steps = set(np.linspace(T.WARM, steps - 2, n_eval).astype(int))
    Sbar = None
    src_a = float(arm[3:]) if arm.startswith("src") else None
    fbl = arm in FBL or src_a is not None
    if fbl:
        Bfb = {q: np.zeros((net["size"][q], T.M)) for q in net["pops"][1:]}
        EL = f"E{L}"
    if src_a is not None:
        mid_l = max(1, L // 2)
        mid, lag = f"E{mid_l}", L - mid_l             # z_mid(t) reaches the readout at t + lag
        hist = []                                     # (z_mid, p_mid) of the last lag + 1 steps
        rbar = np.zeros(B)
    if arm in ONLINE:
        K = T.M if arm == "vec" else 1
        tau_s = 50 if arm == "sc_err_fast" else TAU_S
        Son = {q: np.zeros((B, net["size"][q], K)) for q in net["pops"][1:]}
        EL = f"E{L}"
    loss, acc, curve, align = [], [], [], {}
    for t in range(steps):
        ctx = (t // T.BLOCK) % 2
        a, pnew, znew = T.step(net, z, ctx, rng)
        rin = T.in_rate(ctx)
        pnew["IN"] = np.broadcast_to(rin, (B, T.S * T.S))
        znew["IN"] = (rng.random((B, T.S * T.S)) < rin).astype(T.DT)
        po = T.p_out(net, z)
        err = target(ctx)[None] - po                            # (B, M)
        loss.append(float((err ** 2).mean()))
        acc.append(float((po[:, ctx] > po[:, 1 - ctx]).mean()))
        if mean.n >= TAU:
            mean.n = TAU - 1
        mean.update(z, p, znew, pnew, T.p_out(net, znew), np.ones((B, 1)))
        if t % SB_EVERY == 0:
            ml, mo = mean.links(np.ones(1))
            Sbar = T.sweep(net, ml, mo, L + 4)
        if arm in ONLINE:
            if arm == "vec":
                inj = np.broadcast_to(np.eye(T.M), (B, T.M, T.M))
            elif arm == "sc_one":
                inj = np.ones((B, T.M, 1))
            else:
                inj = err[:, :, None]
            msg = {q: np.zeros_like(v) for q, v in Son.items()}
            for (src, tgt, W, _) in net["conns"]:
                if src != "IN":
                    msg[src] += np.einsum("bkj,bkc->bjc", delta(W, z[src], a[tgt]), Son[tgt])
            ao = z[EL] @ net["Wo"].T
            msg[EL] += np.einsum("bmj,bmc->bjc", delta(net["Wo"], z[EL], ao), inj)
            for q in Son:
                Son[q] += (msg[q] - Son[q]) / tau_s
        if fbl:
            Cf = {q: np.einsum("jm,bm->bj", Bfb[q], err) for q in Bfb}          # C_j = B_j . L (fast)
            send = Cf
            if src_a is not None:
                hist.append((z[mid], p[mid]))
                if len(hist) > lag + 1:
                    hist.pop(0)
                r = -0.5 * (err ** 2).sum(1)
                if len(hist) == lag + 1 and src_a != 0.0:
                    zo, po_ = hist[0]
                    Lsrc = (r - rbar)[:, None] * (zo - po_) / (po_ * (1 - po_) + 1e-3)
                    send = dict(Cf)
                    send[mid] = Cf[mid] + src_a * (Lsrc - Cf[mid])
                rbar += (r - rbar) / 20.0
            back = {q: np.zeros_like(v) for q, v in Cf.items()}
            for (src, tgt, W, _) in net["conns"]:
                if src != "IN":
                    back[src] += np.einsum("bkj,bk->bj", delta(W, z[src], a[tgt]), send[tgt])
            ao = z[EL] @ net["Wo"].T
            back[EL] += np.einsum("bmj,bm->bj", delta(net["Wo"], z[EL], ao), err)
            nl = (err ** 2).sum(1)[:, None, None] + 1e-6
            for q in Bfb:
                Bfb[q] += ETA_B * np.mean((back[q] - Cf[q])[:, :, None] * err[:, None, :] / nl, 0)
        if t in eval_steps:
            z0 = {q: z[q][:1] for q in net["pops"]}
            a0 = {q: a[q][:1] for q in a}
            Cj = jac_credit(net, z0, a0, Sbar, [f"E{l}" for l in layers])
            for l in layers:
                J = T.truth(net, {q: z0[q][0] for q in z0}, ctx, f"E{l}", L - l + 5, rng)
                align.setdefault("jac", {}).setdefault(l, []).append(T.cos(Cj[f"E{l}"][0], J))
                align.setdefault("fa", {}).setdefault(l, []).append(T.cos(R[f"E{l}"], J))
                if fbl:
                    align.setdefault("online", {}).setdefault(l, []).append(T.cos(Bfb[f"E{l}"], J))
                if arm in ONLINE:
                    Jp = J if arm == "vec" else (J @ (np.ones(T.M) if arm == "sc_one" else err[0]))[:, None]
                    align.setdefault("online", {}).setdefault(l, []).append(T.cos(msg[f"E{l}"][0], Jp))
        if arm != "frozen" and t >= T.WARM:
            if arm in ("jac", "jac+fa"):
                Cj = jac_credit(net, z, a, Sbar, lpops)
            for i in plastic_conns:
                src, tgt, W, m = net["conns"][i]
                if fbl:
                    Ls = unit(Cf[tgt] if arm == "fbl_c" else back[tgt])
                elif arm in ONLINE:
                    Cu = unit(msg[tgt])
                    Ls = (np.einsum("bkc,bc->bk", Cu, err) if arm == "vec" else
                          Cu[..., 0] * (err.sum(1)[:, None] if arm == "sc_one" else 1.0))
                elif arm == "jac":
                    C = unit(Cj[tgt])
                elif arm == "fa":
                    C = np.broadcast_to(unit(R[tgt]), (B,) + R[tgt].shape)
                else:
                    C = unit(unit(Cj[tgt]) + unit(R[tgt])[None])
                if arm not in ONLINE and not fbl:
                    Ls = np.einsum("bkm,bm->bk", C, err)
                psi = p[tgt] * (1 - p[tgt]) / T.NOISE
                dW = (Ls * psi).T @ zprev[src] / B
                W += eta * dW * m
                np.clip(W, -WMAX if SIGNED else 0.0, WMAX, out=W)   # TOY_SIGNED=1: no sign constraint (Dale off)
                if src == tgt:
                    np.fill_diagonal(W, 0.0)
        if (t + 1) % WIN == 0:
            curve.append((float(np.mean(loss[-WIN:])), float(np.mean(acc[-WIN:]))))
        zprev, z, p = z, znew, pnew
    rate = float(np.mean([z[f"E{l}"].mean() for l in range(1, L + 1)]))
    return dict(curve=curve, align={k: {l: v for l, v in d.items()} for k, d in align.items()}, rate=rate)


def summary(a):
    a = np.array(a, float)
    return f"{a.mean():.3f}+-{a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0:.3f}"


if __name__ == "__main__":
    NS = int(sys.argv[1])
    Ls = [int(x) for x in sys.argv[2].split(",")]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
    eta = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01
    plastic = sys.argv[5] if len(sys.argv) > 5 else "all"
    n_eval = int(sys.argv[6]) if len(sys.argv) > 6 else 6
    if len(sys.argv) > 7:
        ARMS = tuple(sys.argv[7].split(","))
    jobs = [(s, L, steps, eta, plastic, n_eval, arm) for L in Ls for arm in ARMS for s in range(NS)]
    with Pool(min(len(jobs), int(__import__("os").environ.get("TOY_POOL", 22)))) as pool:
        out = pool.map(run, jobs)
    res = {(j[1], j[6], j[0]): o for j, o in zip(jobs, out)}
    print(f"learning toy  seeds {NS}  steps {steps}  eta {eta}  plastic {plastic}  evals {n_eval}  TAU {TAU}")
    for L in Ls:
        nb = len(res[(L, ARMS[0], 0)]["curve"])
        first, last = slice(1, 3), slice(int(0.8 * nb), nb)
        print(f"\n== L {L}   loss / accuracy: early (blocks 2-3) -> late (last 20%);   final mean E rate")
        for arm in ARMS:
            cs = [np.array(res[(L, arm, s)]["curve"]) for s in range(NS)]
            print(f"{arm:8s} loss {summary([c[first, 0].mean() for c in cs])} -> {summary([c[last, 0].mean() for c in cs])}"
                  f"   acc {summary([c[first, 1].mean() for c in cs])} -> {summary([c[last, 1].mean() for c in cs])}"
                  f"   rate {summary([res[(L, arm, s)]['rate'] for s in range(NS)])}")
        layers = T.eval_layers(L)
        print(f"cosine with the truth, first third of evals -> last third, per E layer " + " ".join(f"L{l}" for l in layers))
        for arm in ARMS:
            for k in ("jac", "fa", "online"):
                if k not in res[(L, arm, 0)]["align"]:
                    continue
                row = []
                for l in layers:
                    kk = max(1, n_eval // 3)
                    f0 = [np.mean(res[(L, arm, s)]["align"][k][l][:kk]) for s in range(NS)]
                    f1 = [np.mean(res[(L, arm, s)]["align"][k][l][-kk:]) for s in range(NS)]
                    row.append(f"{np.mean(f0):+.2f}->{np.mean(f1):+.2f}+-{np.std(f1, ddof=1) / np.sqrt(NS) if NS > 1 else 0:.2f}")
                print(f"{arm:8s} {k:4s} " + "  ".join(row), flush=True)
