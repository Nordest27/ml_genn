"""Delayed-reward toy (user 2026-12-22: "updates irrespective of the delay ... replays should have their own reward, a true
learned reward"). Isolates the reward-TIMING problem from credit through depth: exact backprop inside a small tanh net.

Task: each step every stream (batch element) sees a candidate with 4 binary features (+ noise) and decides commit (a=1) or
skip (a=0). Commit on a good candidate (TASK: xor = f0 XOR f1, needs the hidden layer) pays +1, commit on a bad one -1,
skip 0, + reward noise RNOISE. The reward of decision t is DELIVERED at step t + D (DELAY "d" fixed, or "r<k>" uniform
0..k per decision); rewards landing on the same step add up, so later decisions are confounded with it.

Student: x -> tanh(W1 x + b1) -> logit = w2 . h + b2, p = sigmoid, a ~ Bernoulli(p). dW = LR * S * dlogpi/dW, S by ARM:
  immediate  S = r_t - baseline (the reward of THIS decision, no delay - the upper bound)
  trace      the backward view across decisions: per-stream eligibility E = LAM E + dlogpi/dW, dW = LR (R_arrived - b) E
             (what the device does now: the reward multiplies a trace built without it)
  rhat       a learned immediate-reward model rhat(x, a) = v . phi(x, a), phi = sparse random code of x (KX units, KXA
             active) gated by the action; v regressed on the ARRIVING reward through a trace of past features
             (Ephi = LAM Ephi + phi_t, v += ETA (R_arrived - v . Ephi_pred) ...) - no knowledge of D; the student learns at
             once from S = rhat(x_t, 1) - rhat(x_t, 0) weighted as an advantage: S = (a - p) rhat-difference form
  rhat_replay  rhat + REPLAY extra student updates per step on past inputs from a buffer, actions sampled, S from rhat
             (a replay carries its own reward)
  kernel     learned lag kernel: rhat's feature trace becomes a BANK of unit-gain traces (lam_k in LAMS), rhat's prediction
             of the arriving reward = sum_k u_k (w . Ephi_k), u >= 0 learned with w (bilinear LMS). The student's
             eligibility is the same bank with the learned mixture: E = sum_k u_k E_k, dW = LR (R - b) E / sum u
             (the backward view with a learned timing)
  kernel_rhat  the same learned kernel, student learns at once from rhat(x, .) (like rhat)
Usage: python delay_reward_toy.py ; env DR_DELAY (0 | 1 | 3 | r3) DR_STEPS DR_SEEDS DR_ARMS DR_LAM DR_ETA DR_REPLAY
"""
import os
from multiprocessing import Pool

import numpy as np

E = os.environ.get
DELAY = E("DR_DELAY", "1"); STEPS = int(E("DR_STEPS", 20000)); SEEDS = int(E("DR_SEEDS", 4)); B = int(E("DR_B", 16))
LR = float(E("DR_LR", 0.05)); LAM = float(E("DR_LAM", 0.7)); ETA = float(E("DR_ETA", 0.05)); RNOISE = float(E("DR_RNOISE", 0.5))
REPLAY = int(E("DR_REPLAY", 4)); KX = int(E("DR_KX", 256)); KXA = int(E("DR_KXA", 16)); NH = int(E("DR_NH", 32))
LAMS = [float(z) for z in E("DR_LAMS", "0,0.5,0.8,0.9,0.95,0.975,0.99").split(",")]; ETA_U = float(E("DR_ETA_U", 0.01)); KGAIN = float(E("DR_KGAIN", 20))
TASK = E("DR_TASK", "xor"); MF = 4; MAXD = int(E("DR_MAXD", 40)); POOL = int(E("DR_POOL", 4)); PMIN = float(E("DR_PMIN", 0.05))


def good_of(feat):
    if TASK == "xor":
        return (feat[:, 0] != feat[:, 1])
    if TASK == "xor3":   # parity of 3 features
        return ((feat[:, 0] + feat[:, 1] + feat[:, 2]) % 2) > 0
    return (feat[:, 0] * feat[:, 1]) > 0


def run(args):
    seed, arm = args
    rng = np.random.default_rng(seed)
    D0 = 4 * MF
    W1 = rng.standard_normal((NH, D0)) * 1.5 / np.sqrt(D0); b1 = rng.standard_normal(NH) * 0.5   # diverse hidden features
    w2 = rng.standard_normal(NH) / np.sqrt(NH); b2 = 0.0
    Wx = rng.standard_normal((KX, D0))                       # rhat's fixed random sparse code
    v = np.zeros(2 * KX)                                     # rhat(x, a) = v . phi
    pend = np.zeros((B, MAXD + 1))                           # per-stream reward pipeline (slot k lands in k steps)
    Etr = [np.zeros((B, NH, D0)), np.zeros((B, NH)), np.zeros((B, NH)), np.zeros(B)]   # trace arm eligibilities
    Ephi = np.zeros((B, 2 * KX))                             # rhat's feature trace
    base = 0.0
    L = len(LAMS); K = 2 * L; ll = np.array(LAMS)            # bank: first- and second-order (trace of a trace) per lam
    E1 = np.zeros((B, L, 2 * KX)); E2 = np.zeros((B, L, 2 * KX))   # kernel arms: unit-gain feature traces
    S1 = [np.zeros((B, L) + sh) for sh in ((NH, D0), (NH,), (NH,), ())]   # student's eligibility bank
    S2 = [z.copy() for z in S1]
    u = np.full(K, 1.0 / K); w = np.zeros(2 * KX)
    buf_x = np.zeros((256, D0)); nbuf = 0
    accs = []; ukern = []

    def forward(x):
        h = np.tanh(x @ W1.T + b1)
        p = 1.0 / (1.0 + np.exp(-np.clip(h @ w2 + b2, -30, 30)))
        p = np.clip(p, PMIN, 1.0 - PMIN)                 # exploration floor (every action keeps being tried)
        return h, p

    def grads(x, h, a, p):   # dlogpi/dparams per stream: (a - p) dlogit/dparams
        g = (a - p)
        dh = g[:, None] * w2[None] * (1 - h * h)
        return [dh[:, :, None] * x[:, None, :], dh, g[:, None] * h, g]

    def code(x):
        u = x @ Wx.T
        return (u >= np.sort(u, 1)[:, -KXA][:, None]).astype(float)

    def phi(cx, a):
        return np.concatenate([cx * (1 - a)[:, None], cx * a[:, None]], 1) / KXA

    def apply(gs, S):
        nonlocal W1, b1, w2, b2
        W1 += LR * np.einsum("b,bij->ij", S, gs[0]) / B
        b1 += LR * (S[:, None] * gs[1]).mean(0)
        w2 += LR * (S[:, None] * gs[2]).mean(0)
        b2 += LR * float((S * gs[3]).mean())

    for t in range(STEPS):
        c = rng.integers(0, 16, B)
        feat = ((c[:, None] >> np.arange(4)) & 1).astype(float)
        x = np.repeat(2 * feat - 1, MF, 1) + 0.1 * rng.standard_normal((B, D0))   # centred inputs
        good = good_of(feat)
        h, p = forward(x)
        a = (rng.random(B) < p).astype(float)
        accs.append(float(((p > 0.5) == good).mean()))
        r = a * np.where(good, 1.0, -1.0) + RNOISE * rng.standard_normal(B)
        dspec = DELAY.split(">")[0 if t < STEPS // 2 else -1]   # "a>b": delay a in the first half, b in the second
        if dspec.startswith("r"):
            d = rng.integers(0, int(dspec[1:]) + 1, B)
        else:
            d = np.full(B, int(dspec))
        pend[np.arange(B), d] += r
        R = pend[:, 0].copy()                                # the reward arriving now
        pend[:, :-1] = pend[:, 1:]; pend[:, -1] = 0.0
        gs = grads(x, h, a, p)
        if arm == "immediate":
            S = r - base
            base += 0.01 * (r.mean() - base)
            apply(gs, S)
        elif arm == "trace":
            for k in range(4):
                Etr[k] = LAM * Etr[k] + gs[k]
            S = R - base
            base += 0.01 * (R.mean() - base)
            apply(Etr, S)
        elif arm.startswith("kernel"):
            cx = code(x)
            ph = phi(cx, a) * KXA                            # unit-norm-ish code (KXA active of 2 KX)
            E2 = ll[None, :, None] * E2 + (1 - ll)[None, :, None] * E1
            E1 = ll[None, :, None] * E1 + (1 - ll)[None, :, None] * ph[:, None, :]
            Ek = np.concatenate([E1, E2], 1)
            pk = Ek @ w                                      # (B, K): each trace's prediction
            err = R - pk @ u
            w += ETA * (err[:, None] * np.einsum("k,bkj->bj", u, Ek)).mean(0) / KXA
            u = np.maximum(u + ETA_U * (err[:, None] * pk).mean(0), 0.0)
            if arm == "kernel":
                Etk = []
                for k in range(4):
                    lr_ = ll.reshape((1, L) + (1,) * (gs[k].ndim - 1))
                    S2[k] = lr_ * S2[k] + (1 - lr_) * S1[k]
                    S1[k] = lr_ * S1[k] + (1 - lr_) * gs[k][:, None]
                    Etk.append(np.concatenate([S1[k], S2[k]], 1))
                us = u / max(u.sum(), 1e-9)
                S = R - base
                base += 0.01 * (R.mean() - base)
                apply([np.tensordot(Etk[k], us, axes=([1], [0])) if Etk[k].ndim > 2 else Etk[k] @ us for k in range(4)], S * KGAIN)
            else:
                r1 = phi(cx, np.ones(B)) @ w * KXA; r0 = phi(cx, np.zeros(B)) @ w * KXA
                apply(gs, np.where(a > 0.5, r1, r0) - (p * r1 + (1 - p) * r0))
            if t == STEPS - 1:
                ukern.append(u.copy())
        else:   # rhat / rhat_replay
            cx = code(x)
            ph = phi(cx, a)
            Ephi = LAM * Ephi + ph                           # which past (code, action) predicts the arriving reward
            pred = (Ephi * v).sum(1)
            v += ETA * ((R - pred)[:, None] * Ephi).sum(0) / B * KXA
            r1 = phi(cx, np.ones(B)) @ v; r0 = phi(cx, np.zeros(B)) @ v
            # the sampled action's score (a - p) x its advantage under rhat: S = rhat(x, a) - E_a rhat(x, a)
            S = np.where(a > 0.5, r1, r0) - (p * r1 + (1 - p) * r0)
            apply(gs, S)
            if arm == "rhat_replay":
                n = min(nbuf, 256)
                buf_x[(t * B + np.arange(B)) % 256] = x[: min(B, 256)] if B <= 256 else x[:256]
                nbuf += B
                for _ in range(REPLAY if n > 0 else 0):
                    xr = buf_x[rng.integers(0, n, B)]
                    hr, pr = forward(xr)
                    ar = (rng.random(B) < pr).astype(float)
                    cr = code(xr)
                    q1 = phi(cr, np.ones(B)) @ v; q0 = phi(cr, np.zeros(B)) @ v
                    apply(grads(xr, hr, ar, pr), np.where(ar > 0.5, q1, q0) - (pr * q1 + (1 - pr) * q0))
    a2 = np.array(accs)
    sm = np.convolve(a2, np.ones(500) / 500, mode="valid")
    hit = np.nonzero(sm >= 0.9)[0]
    if ">" in DELAY:   # switch runs: also report the last 20% of the FIRST half
        h1 = a2[STEPS // 2 - STEPS // 10: STEPS // 2].mean()
        print(f"  {arm} s{seed} first-half end acc {h1:.3f}", flush=True)
    if ukern:
        print(f"  {arm} s{seed} learned u over lams {LAMS} (order 1 | order 2): " + " ".join(f"{z:.3f}" for z in ukern[0]), flush=True)
    return arm, seed, float(a2[-STEPS // 5:].mean()), int(hit[0] + 500) if len(hit) else -1


if __name__ == "__main__":
    arms = E("DR_ARMS", "immediate,trace,rhat,rhat_replay").split(",")
    jobs = [(s, a) for s in range(SEEDS) for a in arms]
    with Pool(min(len(jobs), POOL)) as pool:
        res = pool.map(run, jobs)
    print(f"delay {DELAY} task {TASK} steps {STEPS} B {B} lr {LR} lam {LAM} eta {ETA} rnoise {RNOISE} replay {REPLAY} "
          f"seeds {SEEDS}; accuracy last 20% (mean+-sd), steps to 0.9")
    for arm in arms:
        v_ = np.array([r[2] for r in res if r[0] == arm]); th = [r[3] for r in res if r[0] == arm]
        print(f"  {arm:12s} {v_.mean():.3f}+-{v_.std():.3f}   steps to 0.9: " + " ".join(str(x) if x >= 0 else "never" for x in th))
