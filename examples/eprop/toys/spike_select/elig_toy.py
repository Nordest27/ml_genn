"""Which eligibility for latch_write? Latch units with LatchLIF-like dynamics and competition (interference).

Per step:  Vd <- alpha Vd + w . x + noise        (reset-free drive, as LatchLIF's Vd)
           u   = (Vd + kappa P - theta - beta * sum_{j != i} P_j) / S
           P  <- rho P + (1 - rho) sigmoid(u)      latched = P > 0.5
Inputs x: cue lines (2), distractor lines (3), background lines (nb, always weakly on), each a rate plus noise.
Trial: cue at move 0, distractor k at move k (k = 1..3), outcome after move 4 (T steps per move). Readout: logits =
r . latched (2 answers), policy gradient. Rule: each unit latched at the outcome, w_i += eta (R - Rbar - cost) tag_i;
the tag is set when the unit's P crosses 0.5 upwards and cleared when it falls below.
Tags: zf      = ZF (pre trace, decay alpha) at the switch step
      gate    = E at the switch, E <- rho E + (1 - rho) sigmoid'(u) / S * ZF   (dP/dw without the kappa feedback)
      zf_c / gate_c = the same minus the synapse's running mean of the tag
      none    = no write learning.
B trials run in parallel with shared weights (updates summed per batch)."""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="zf", choices=["zf", "gate", "zf_c", "gate_c", "none"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--trials", type=int, default=20000)
ap.add_argument("--batch", type=int, default=20)
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--nb", type=int, default=10, help="background lines")
ap.add_argument("--T", type=int, default=20, help="steps per move")
ap.add_argument("--eta", type=float, default=0.02)
ap.add_argument("--cost", type=float, default=0.1)
ap.add_argument("--noise", type=float, default=0.06)
ap.add_argument("--w_mean", type=float, default=0.03)
ap.add_argument("--beta", type=float, default=1.0)
ap.add_argument("--block", type=int, default=2000)
ap.add_argument("--quiet", action="store_true")
ap.add_argument("--bg", type=float, default=0.2)
ap.add_argument("--on", type=float, default=1.0)
ap.add_argument("--theta", type=float, default=0.5)
ap.add_argument("--diag", action="store_true")
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
L = 5 + a.nb
alpha, rho, kappa, theta, S = 0.9, np.exp(-1 / 30), 1.0, a.theta, 0.05
W = np.abs(rng.normal(a.w_mean, a.w_mean * 0.5, (a.n, L)))
Rro = np.zeros((a.n, 2))
eta_ro, rbar = 0.05, 0.0
tag_mean = np.zeros((a.n, L))
B, n, T = a.batch, a.n, a.T
on_rate, bg_rate, x_noise = a.on, a.bg, 0.1
wrote = np.zeros(5); kept = np.zeros(5); had = np.zeros(5); ntr = 0


def sig(u):
    return 1.0 / (1.0 + np.exp(-np.clip(u, -50, 50)))


log, out = {"acc": [], "src": []}, []
for b0 in range(0, a.trials, B):
    cue = rng.integers(2, size=B)
    Vd = np.zeros((B, n)); P = np.zeros((B, n)); ZF = np.zeros((B, L)); E = np.zeros((B, n, L))
    tag = np.zeros((B, n, L)); on = np.zeros((B, n), bool)
    src = np.full((B, n), -1)                       # which move wrote each unit's current latch
    for move in range(5):
        base = np.zeros((B, L)); base[:, 5:] = bg_rate
        if move == 0:
            base[np.arange(B), cue] = on_rate
        elif move <= 3:
            base[:, 1 + move] = on_rate
        start_on = on.copy(); any_w = np.zeros(B, bool)
        for t in range(T):
            x = np.clip(base + x_noise * rng.normal(size=(B, L)), 0, None)
            ZF = alpha * ZF + x
            Vd = alpha * Vd + x @ W.T + a.noise * rng.normal(size=(B, n))
            others = P.sum(1, keepdims=True) - P
            u = (Vd + kappa * P - theta - a.beta * others) / S
            s = sig(u)
            if a.tag in ("gate", "gate_c"):
                E = rho * E + (1 - rho) * (s * (1 - s) / S)[:, :, None] * ZF[:, None, :]
            P = rho * P + (1 - rho) * s
            now = P > 0.5
            write = now & ~on
            if write.any():
                if a.tag in ("gate", "gate_c"):
                    tag[write] = E[write]
                else:
                    tag[write] = np.broadcast_to(ZF[:, None, :], (B, n, L))[write]
                src[write] = move
            tag[~now] = 0.0
            src[~now] = -1
            any_w |= write.any(1)
            on = now
        if a.diag:
            wrote[move] += any_w.sum(); h = start_on.any(1); had[move] += h.sum(); kept[move] += (start_on & on).any(1)[h].sum()
    ntr += B
    held = on.astype(float)
    logits = held @ Rro
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    ans = (rng.random(B) < p[:, 1]).astype(int)
    R = np.where(ans == cue, 1.0, -1.0)
    g = -p; g[np.arange(B), ans] += 1.0
    Rro += eta_ro * np.einsum("b,bn,bk->nk", R - rbar, held, g) / B
    if a.tag != "none":
        tg = tag - tag_mean[None] if a.tag.endswith("_c") else tag
        W += a.eta * np.einsum("b,bn,bnl->nl", R - rbar - a.cost, held, tg) / B
        np.maximum(W, 0.0, out=W)                  # excitatory inputs
        cnt = held.sum(0)
        upd = cnt > 0
        tag_mean[upd] += 0.05 * (np.einsum("bn,bnl->nl", held, tag)[upd] / cnt[upd, None] - tag_mean[upd])
    rbar += 0.01 * (R.mean() - rbar)
    log["acc"] += list(R > 0)
    # who holds a latch at the end: the cue's write, a distractor's, or nothing
    for bb in range(B):
        ss = set(src[bb][on[bb]].tolist())
        log["src"].append(4 if not ss else (0 if 0 in ss else max(ss)))
    if (b0 + B) % a.block == 0:
        s_ = np.array(log["src"])
        out.append((b0 + B, np.mean(log["acc"]), *[(s_ == k).mean() for k in range(5)], on.sum(1).mean()))
        log = {"acc": [], "src": []}

if not a.quiet:
    print(f"tag {a.tag} seed {a.seed}: trials acc | cue-written latch held at end, else latest d1 d2 d3, none | n latched")
for r in out:
    if not a.quiet:
        print(f"  {r[0]:6d} {r[1]:.2f} | {r[2]:.2f} {r[3]:.2f} {r[4]:.2f} {r[5]:.2f} {r[6]:.2f} | {r[7]:.1f}")
print(f"SUMMARY tag {a.tag} seed {a.seed}: acc first {out[0][1]:.2f} last {out[-1][1]:.2f}, cue held last {out[-1][2]:.2f}")
if a.diag:
    print("P(write in move)", np.round(wrote / ntr, 2), " P(earlier latch survives move)", np.round(kept / np.maximum(had, 1), 2))
if a.diag:
    np.set_printoptions(precision=2, suppress=True, linewidth=150)
    top = np.argsort(-W[:, :5].max(1))[:4]
    print("top units W (cue0 cue1 d1 d2 d3 | bg mean):")
    for i in top:
        print("  ", i, W[i, :5], "|", round(W[i, 5:].mean(), 3), " readout", Rro[i])
    print("init mean", a.w_mean)
