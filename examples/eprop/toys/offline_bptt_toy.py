"""Offline, batched BPTT ceiling for learn_jacobian_toy.py (user 2026-12-14: "backprop should potentially be the
ceiling ... if we go full backprop, we need to go offline too", the way ml_genn's supervised e-prop / EventProp train:
a batch of examples run in parallel, the gradient accumulated over each whole example, reduced over the batch and
applied once per batch).

Same network, task, plastic set and weight constraints as learn_jacobian_toy.py. Each trial: BT parallel copies run
PRE steps in one context then POST steps in the other (half the batch starts in each), from a warmed-up state. The
loss is the readout MSE over the POST steps (it includes the context switch). Backward pass: full BPTT through the
stored states, credit of a spike c(t) = readout error at t through the readout's flip effects + Delta(t)^T c(t+1)
(Delta(t) = flip effects of z(t) on z(t+1), the same exact one-step Jacobians the online arms use); gradient
dW_kj = sum_t c_k(t) psi_k(t) z_j(t-1), psi = p(1-p)/NOISE (the online arms' update, summed over the trial instead of
applied every step). One Adam step per trial on the batch mean. Evaluation: weights fixed, the online stream
(alternating context blocks, B = 16 copies), accuracy = fraction of steps where the readout prefers the right output,
the online arms' metric.

Usage: python offline_bptt_toy.py seeds L[,L...] plastic(low|all) [trials] [lr[,lr...]]
Env: TOY_POOL, TOY_BT (batch, default 64), TOY_PRE (200), TOY_POST (400), TOY_GRAD (delta | sg: w psi surrogate)
"""
import os
import sys

import numpy as np
from multiprocessing import Pool

import deep_jacobian_toy as T
from learn_jacobian_toy import delta, target, WMAX

BT = int(os.environ.get("TOY_BT", 64))
PRE = int(os.environ.get("TOY_PRE", 200))
POST = int(os.environ.get("TOY_POST", 400))
GRAD = os.environ.get("TOY_GRAD", "delta")
EVAL_STEPS = 4000
ONLINE_BUDGET = 20000 * T.B          # sample-steps the online arms used


def jac(W, zj, ak):
    if GRAD == "sg":                  # surrogate derivative: w_kj psi_k, the linearisation of Delta
        pk = T.sig(ak / T.NOISE)
        return (pk * (1 - pk) / T.NOISE)[..., :, None] * W
    return delta(W, zj, ak)


def warm(net, rng, n, ctx, steps=300):
    z = {p: (rng.random((n, net["size"][p])) < 0.1).astype(T.DT) for p in net["pops"]}
    for _ in range(steps):
        _, _, z = T.step(net, z, ctx, rng)
        z["IN"] = (rng.random((n, T.S * T.S)) < T.in_rate(ctx)).astype(T.DT)
    return z


def evaluate(net, rng):
    z = warm(net, rng, T.B, 0)
    acc = []
    for t in range(EVAL_STEPS):
        ctx = (t // T.BLOCK) % 2
        po = T.p_out(net, z)
        acc.append(float((po[:, ctx] > po[:, 1 - ctx]).mean()))
        _, _, z = T.step(net, z, ctx, rng)
        z["IN"] = (rng.random((T.B, T.S * T.S)) < T.in_rate(ctx)).astype(T.DT)
    return float(np.mean(acc))


def trial_grad(net, rng, ctx0, plastic_conns):
    """one half-batch trial: PRE steps in ctx0, POST in 1 - ctx0; returns {conn index: summed grad}, loss"""
    n = BT // 2
    z = warm(net, rng, n, ctx0, 100)
    zs, as_, ps, ctxs = [z], [], [None], []
    for t in range(PRE + POST):
        ctx = ctx0 if t < PRE else 1 - ctx0
        a, pn, zn = T.step(net, z, ctx, rng)
        zn["IN"] = (rng.random((n, T.S * T.S)) < T.in_rate(ctx)).astype(T.DT)
        as_.append(a); zs.append(zn); ps.append(pn); ctxs.append(ctx)
        z = zn
    # zs[t] = spikes at step t (t = 0 .. PRE + POST); as_[t] / ps[t + 1] produced zs[t + 1]
    EL = f"E{net['L']}"
    Tn = PRE + POST
    c = {q: np.zeros((n, net["size"][q])) for q in net["pops"][1:]}
    grads = {i: 0.0 for i in plastic_conns}
    loss = 0.0
    for t in range(Tn, 0, -1):
        # c holds the credit of zs[t] from the future (via t + 1); add the readout error at t
        if t > PRE:
            ctx = ctxs[t - 1]
            po = T.p_out(net, zs[t])
            err = target(ctx)[None] - po
            loss += float((err ** 2).mean())
            ao = zs[t][EL] @ net["Wo"].T
            c[EL] = c[EL] + np.einsum("bmj,bm->bj", jac(net["Wo"], zs[t][EL], ao), err)
        # gradient of the spikes of step t: c(t) psi(t) z(t-1)
        for i in plastic_conns:
            src, tgt, W, _ = net["conns"][i]
            pt = ps[t][tgt]
            grads[i] = grads[i] + ((c[tgt] * pt * (1 - pt) / T.NOISE).T @ zs[t - 1][src])
        # credit of zs[t - 1] through as_[t - 1] (its effect on zs[t])
        nb = {q: np.zeros_like(v) for q, v in c.items()}
        for (src, tgt, W, _) in net["conns"]:
            if src != "IN":
                nb[src] += np.einsum("bkj,bk->bj", jac(W, zs[t - 1][src], as_[t - 1][tgt]), c[tgt])
        c = nb
    return grads, loss / POST


def run(args):
    seed, L, plastic, trials, lr = args
    rng = np.random.default_rng(seed)
    net = T.make_net(rng, L)                       # same network per seed as learn_jacobian_toy.py
    rng = np.random.default_rng(10_000 + seed)
    learn = [l for l in range(1, L + 1) if plastic == "all" or l <= max(1, L // 2)]
    lpops = [f"E{l}" for l in learn]
    plastic_conns = [i for i, (s_, t_, W, m) in enumerate(net["conns"]) if t_ in lpops and (s_[0] == "E" or s_ == "IN")]
    mom = {i: 0.0 for i in plastic_conns}
    var = {i: 0.0 for i in plastic_conns}
    b1, b2, eps = 0.9, 0.999, 1e-8
    curve = [(0, evaluate(net, rng), None)]
    every = max(1, trials // 10)
    for k in range(1, trials + 1):
        g0, l0 = trial_grad(net, rng, 0, plastic_conns)
        g1, l1 = trial_grad(net, rng, 1, plastic_conns)
        for i in plastic_conns:
            src, tgt, W, m = net["conns"][i]
            g = (g0[i] + g1[i]) / BT                # batch mean; ascent on -loss
            mom[i] = b1 * mom[i] + (1 - b1) * g
            var[i] = b2 * var[i] + (1 - b2) * g * g
            W += lr * (mom[i] / (1 - b1 ** k)) / (np.sqrt(var[i] / (1 - b2 ** k)) + eps) * m
            np.clip(W, 0.0, WMAX, out=W)
            if src == tgt:
                np.fill_diagonal(W, 0.0)
        if k % every == 0 or k == trials:
            curve.append((k * BT * (PRE + POST), evaluate(net, rng), (l0 + l1) / 2))
    return curve


def _job(j):
    return j, run(j)


if __name__ == "__main__":
    NS = int(sys.argv[1])
    Ls = [int(x) for x in sys.argv[2].split(",")]
    plastic = sys.argv[3]
    trials = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    lrs = [float(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "0.01").split(",")]
    jobs = [(s, L, plastic, trials, lr) for L in Ls for lr in lrs for s in range(NS)]
    res = {}
    with Pool(min(len(jobs), int(os.environ.get("TOY_POOL", 8)))) as pool:
        for j, cv in pool.imap_unordered(_job, jobs):
            res[j] = cv
            print(f"[done] L {j[1]} lr {j[4]} seed {j[0]}: " + "  ".join(f"{s / 1e3:.0f}k:{a:.2f}" for s, a, _ in cv),
                  flush=True)
    print(f"\noffline BPTT ({GRAD})  batch {BT}  trial {PRE}+{POST}  plastic {plastic}  trials {trials}  "
          f"online budget {ONLINE_BUDGET / 1e3:.0f}k sample-steps")
    for L in Ls:
        for lr in lrs:
            cvs = [res[(s, L, plastic, trials, lr)] for s in range(NS)]
            best = [max(a for _, a, _ in cv) for cv in cvs]
            fin = [cv[-1][1] for cv in cvs]
            at_b = [max([a for s_, a, _ in cv if s_ <= ONLINE_BUDGET] or [cv[0][1]]) for cv in cvs]
            se = lambda x: np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
            print(f"L {L} lr {lr}: final {np.mean(fin):.3f}+-{se(fin):.3f}  best {np.mean(best):.3f}+-{se(best):.3f}  "
                  f"best within the online budget {np.mean(at_b):.3f}+-{se(at_b):.3f}")
