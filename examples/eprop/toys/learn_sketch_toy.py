"""Column sketch of the output (user 2026-12-10): "random groups of random output neurons, connected to spatially local
groups of neurons - a representation of what happened at the output".
Network: deep relay stack (deep_jacobian_toy.py) with M = 16 outputs (fixed random readout); target: outputs 0-7 at 0.9
and 8-15 at 0.1 in context 0, reversed in context 1. Plastic: excitatory E weights (forward + lateral).
Online Jacobian (device form): every step each synapse sends Delta_kj(t) x S_k back; S_j <- S_j + (msg_j - S_j) / TAU;
credit_j = msg_j . chan_j, where chan_j = P_col(j) (y - p_out) is the output representation j's column receives (in RL:
delta x the output neurons' deviations). P_col: k channels; every output neuron is assigned to one channel at random with
a random sign (count sketch: random signed groups of random outputs, all outputs covered). The output neurons inject
P_col into S at the top; S of channel set col only travels between neurons of the same column (paths leaving the column
are dropped: they carry other channels).
Arms:
   full          one column, P = identity (every output its own channel: the ideal broadcast)
   gsk{k}        one column (global sketch): every neuron carries the same k channels
   col{s}k{k}    columns of s x s cells through all layers, each with its own random k channels
   fbl{r}        learned sparse feedback (user 2026-12-10: e-prop's feedback weights, learned as the mean Jacobian):
                 every hidden neuron has r feedback synapses from r random output neurons, weights B_jm (learned);
                 C_j = sum_{m in R_j} B_jm L_m (L = y - p_out); ONE scalar per synapse travels back,
                 Back_j = sum_k Delta_kj C_k (+ the exact output link at the top); B_jm += ETA_B (Back_j - C_j) L_m /
                 sum_R L^2 (LMS; fixed point: the mean Jacobian over the sampled outputs, bootstrapped). Credit = Back_j
                 (the first hop: neighbours cover the outputs j does not see). fbl16 = every output.
   fblc{r}       the same, credit = C_j (the stored feedback alone)
   eprop_ad      e-prop's adaptive feedback, no propagation: every hidden neuron has a feedback weight B_jm from every
                 output (random init), learned like a readout weight from j: B_jm += ETA_E zbar_j L_m (zbar the
                 low-pass of j's spikes, decay ALPHA_E; as feedback_type "adaptive" in the repo); credit = B_j . L
   reinforce     own-noise REINFORCE: dW = d * trace[(z - p) z_pre / NOISE], d = -(loss - running mean), no Jacobian
   frozen        no hidden learning
Each step's update is scaled to rms STEP x eta over the existing synapses of each connection (arms differ in direction only).
Recorded: loss / accuracy over training; cosine of each arm's credit with the truth J (y - p_out) per E layer.
Usage: python learn_sketch_toy.py seeds L[,L...] [steps] [eta] [all|low] [n_eval] [arm,arm,...]
"""
import sys
import numpy as np
from multiprocessing import Pool
import deep_jacobian_toy as T

T.M = 16
M = T.M
ARMS = ("full", "gsk2", "gsk4", "col2k2", "col2k4", "col5k2", "col5k4", "reinforce", "frozen")
TAU = 2000
WMAX = 4.0
WIN = 400
LAM = 0.8         # reinforce eligibility trace decay
ETA_E = 0.002     # eprop_ad: feedback learning rate
ALPHA_E = 0.8     # eprop_ad: spike low-pass decay
ETA_B = 0.002     # fbl: LMS rate of the feedback weights
STEP = 4e-4       # per-step rms change of the plastic weights (x eta), the same for every arm


def delta(W, zj, ak):
    return T.sig((ak[..., :, None] + W * (1 - zj[..., None, :])) / T.NOISE) - T.sig((ak[..., :, None] - W * zj[..., None, :]) / T.NOISE)


def target(ctx):
    y = np.full(M, 0.1)
    y[: M // 2] = 0.9
    return y if ctx == 0 else 0.9 + 0.1 - y


def unit(C):
    return C / (np.sqrt((C ** 2).mean()) + 1e-12)


def parse(arm):
    """-> (column size s or None for one column, k or None for identity)"""
    if arm == "full":
        return None, None
    if arm.startswith("gsk"):
        return None, int(arm[3:])
    if arm.startswith("col"):
        s, k = arm[3:].split("k")
        return int(s), int(k)
    return None, None


def run(args):
    seed, L, steps, eta, plastic, n_eval, arm = args
    rng = np.random.default_rng(seed)
    net = T.make_net(rng, L)
    rng_p = np.random.default_rng(1000 + seed)
    rng = np.random.default_rng(10_000 + seed)
    B = T.B
    pops = net["pops"][1:]
    EL = f"E{L}"
    fbl = arm.startswith("fbl")
    ead = arm == "eprop_ad"
    online = arm not in ("reinforce", "frozen") and not fbl and not ead
    if ead:
        Bad = {q: rng_p.normal(0, 1.0 / np.sqrt(M), (net["size"][q], M)) for q in pops}
        zbar = {q: np.zeros((B, net["size"][q])) for q in pops}
    if fbl:
        r = int(arm[4:] if arm.startswith("fblc") else arm[3:])
        Rm, Bfb = {}, {}
        for q in pops:
            n_q = net["size"][q]
            mk = np.zeros((n_q, M))
            for j in range(n_q):
                mk[j, rng_p.choice(M, r, replace=False)] = 1.0
            Rm[q], Bfb[q] = mk, np.zeros((n_q, M))
    # columns and per-neuron channel maps
    if online:
        s, k = parse(arm)
        col = {}
        for q in pops:
            xy = T.coords(T.SI if q[0] == "I" else T.S, T.S) + 0.5
            if s is None:
                col[q] = np.zeros(len(xy), int)
            else:
                nc = T.S // s
                cx, cy = np.minimum((xy[:, 0] // s).astype(int), nc - 1), np.minimum((xy[:, 1] // s).astype(int), nc - 1)
                col[q] = cx * nc + cy
        ncol = max(c.max() for c in col.values()) + 1
        if k is None:
            k = M
            Pc = np.broadcast_to(np.eye(M), (ncol, M, M)).copy()
        else:
            Pc = np.zeros((ncol, k, M))
            for c in range(ncol):
                Pc[c, rng_p.integers(0, k, M), np.arange(M)] = rng_p.choice([-1.0, 1.0], M)
        Pn = {q: Pc[col[q]] for q in pops}                        # (n, k, M)
        same = [None if s_ == "IN" else (col[t_][:, None] == col[s_][None, :]) for (s_, t_, W, m) in net["conns"]]
        Son = {q: np.zeros((B, net["size"][q], k)) for q in pops}
    learn = [l for l in range(1, L + 1) if plastic == "all" or l <= max(1, L // 2)]
    lpops = [f"E{l}" for l in learn]
    plastic_conns = [i for i, (s_, t_, W, m) in enumerate(net["conns"]) if t_ in lpops and (s_[0] == "E" or s_ == "IN")]
    tr = {i: np.zeros((B,) + net["conns"][i][2].shape) for i in plastic_conns}
    z = {q: (rng.random((B, net["size"][q])) < 0.1).astype(T.DT) for q in net["pops"]}
    p = {q: np.full((B, net["size"][q]), 0.1) for q in net["pops"]}
    zprev = z
    layers = T.eval_layers(L)
    eval_steps = set(np.linspace(T.WARM, steps - 2, n_eval).astype(int))
    base = None
    loss, acc, curve, align = [], [], [], {}
    for t in range(steps):
        ctx = (t // T.BLOCK) % 2
        a, pnew, znew = T.step(net, z, ctx, rng)
        rin = T.in_rate(ctx)
        pnew["IN"] = np.broadcast_to(rin, (B, T.S * T.S))
        znew["IN"] = (rng.random((B, T.S * T.S)) < rin).astype(T.DT)
        po = T.p_out(net, z)
        err = target(ctx)[None] - po
        lb = (err ** 2).mean(1)
        loss.append(float(lb.mean()))
        hi = po[:, : M // 2].mean(1) > po[:, M // 2:].mean(1)
        acc.append(float((hi if ctx == 0 else ~hi).mean()))
        if online:
            msg = {q: np.zeros_like(v) for q, v in Son.items()}
            for (src, tgt, W, _), sm in zip(net["conns"], same):
                if src != "IN":
                    msg[src] += np.einsum("bkj,bkc->bjc", delta(W, z[src], a[tgt]) * sm, Son[tgt])
            ao = z[EL] @ net["Wo"].T
            msg[EL] += np.einsum("bmj,jcm->bjc", delta(net["Wo"], z[EL], ao), Pn[EL])
            for q in Son:
                Son[q] += (msg[q] - Son[q]) / TAU
            credit = {q: np.einsum("bjc,jcm,bm->bj", msg[q], Pn[q], err) for q in lpops + [f"E{l}" for l in layers]}
        if fbl:
            Cf = {q: np.einsum("jm,bm->bj", Bfb[q], err) for q in pops}
            back = {q: np.zeros_like(v) for q, v in Cf.items()}
            for (src, tgt, W, _) in net["conns"]:
                if src != "IN":
                    back[src] += np.einsum("bkj,bk->bj", delta(W, z[src], a[tgt]), Cf[tgt])
            ao = z[EL] @ net["Wo"].T
            back[EL] += np.einsum("bmj,bm->bj", delta(net["Wo"], z[EL], ao), err)
            for q in pops:
                nl = (err ** 2) @ Rm[q].T + 1e-6                              # (B, n): sum over j's own outputs
                Bfb[q] += ETA_B * np.mean(((back[q] - Cf[q]) / nl)[:, :, None] * err[:, None, :], 0) * Rm[q]
            credit = back if not arm.startswith("fblc") else Cf
        if ead:
            for q in pops:
                zbar[q] = ALPHA_E * zbar[q] + z[q]
                Bad[q] += ETA_E * np.einsum("bj,bm->jm", zbar[q], err) / B
            credit = {q: np.einsum("jm,bm->bj", Bad[q], err) for q in pops}
        if t in eval_steps and (online or fbl or ead):
            z0 = {q: z[q][0] for q in net["pops"]}
            for l in layers:
                J = T.truth(net, z0, ctx, f"E{l}", L - l + 5, rng)
                align.setdefault(l, []).append(T.cos(credit[f"E{l}"][0], J @ err[0]))
        if arm != "frozen" and t >= T.WARM:
            if arm == "reinforce":
                base = lb.mean() if base is None else base + (lb.mean() - base) / 200
                d = -(lb - base)
            for i in plastic_conns:
                src, tgt, W, m = net["conns"][i]
                if arm == "reinforce":
                    sc = (z[tgt] - p[tgt]) / T.NOISE
                    tr[i] = LAM * tr[i] + sc[:, :, None] * zprev[src][:, None, :]     # (B, K, J)
                    dW = np.einsum("b,bkj->kj", d, tr[i]) / B
                else:
                    Ls = credit[tgt]
                    psi = p[tgt] * (1 - p[tgt]) / T.NOISE
                    dW = (Ls * psi).T @ zprev[src] / B
                W += eta * STEP * dW * m / (np.sqrt((dW[m] ** 2).mean()) + 1e-12)
                np.clip(W, 0.0, WMAX, out=W)
                if src == tgt:
                    np.fill_diagonal(W, 0.0)
        if (t + 1) % WIN == 0:
            curve.append((float(np.mean(loss[-WIN:])), float(np.mean(acc[-WIN:]))))
        zprev, z, p = z, znew, pnew
    rate = float(np.mean([z[f"E{l}"].mean() for l in range(1, L + 1)]))
    return dict(curve=curve, align=align, rate=rate)


def summary(a):
    a = np.array(a, float)
    return f"{a.mean():.3f}+-{a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0:.3f}"


if __name__ == "__main__":
    NS = int(sys.argv[1])
    Ls = [int(x) for x in sys.argv[2].split(",")]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
    eta = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    plastic = sys.argv[5] if len(sys.argv) > 5 else "all"
    n_eval = int(sys.argv[6]) if len(sys.argv) > 6 else 6
    if len(sys.argv) > 7:
        ARMS = tuple(sys.argv[7].split(","))
    jobs = [(s, L, steps, eta, plastic, n_eval, arm) for L in Ls for arm in ARMS for s in range(NS)]
    with Pool(min(len(jobs), 22)) as pool:
        out = pool.map(run, jobs)
    res = {(j[1], j[6], j[0]): o for j, o in zip(jobs, out)}
    print(f"column sketch toy  M {M}  seeds {NS}  steps {steps}  eta {eta}  plastic {plastic}  evals {n_eval}  TAU {TAU}")
    for L in Ls:
        nb = len(res[(L, ARMS[0], 0)]["curve"])
        first, last = slice(1, 3), slice(int(0.8 * nb), nb)
        layers = T.eval_layers(L)
        print(f"\n== L {L}   loss / accuracy: early (blocks 2-3) -> late (last 20%);  final E rate;  "
              f"credit cosine with the truth (all evals) " + " ".join(f"L{l}" for l in layers))
        for arm in ARMS:
            cs = [np.array(res[(L, arm, s)]["curve"]) for s in range(NS)]
            al = ""
            if res[(L, arm, 0)]["align"]:
                al = "  ".join(f"{np.mean([np.mean(res[(L, arm, s)]['align'][l]) for s in range(NS)]):+.2f}" for l in layers)
            print(f"{arm:10s} loss {summary([c[first, 0].mean() for c in cs])} -> {summary([c[last, 0].mean() for c in cs])}"
                  f"   acc {summary([c[first, 1].mean() for c in cs])} -> {summary([c[last, 1].mean() for c in cs])}"
                  f"   rate {summary([res[(L, arm, s)]['rate'] for s in range(NS)])}   cos {al}", flush=True)
