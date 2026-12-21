"""Code-indexed critic toy (user 2026-12-21): the reward's timing is the last timing dependence of the credit scheme.
Replace the per-state, timing-dependent learning signal by the advantage from a small table of values indexed by a
shared, coarse SITUATION CODE and the action: A(c, a) = Q(c, a) - sum_a' pi(a') Q(c, a'). The signal at time t is a slow
learned number for (code now, action now): the actor needs no eligibility trace and never sees the reward's timing.

Task (key-door track): N positions, a context bit per episode. Context 0: first touch the LEFT end (the key), then reach
the RIGHT end (the door); context 1 mirrored. Start in the middle (+-1). Reaching the door with the key ends the moves;
the reward 1 arrives DELAY no-op steps later (waiting states w = 1..DELAY, each its own code: the table must carry the
reward back through them by one-step backups). Timeout TMAX moves: reward 0.
Network: one hidden tanh layer (H) -> softmax over left / right; input = one-hot position, context (2), key bit, NDIS
random distractor bits. Code = (context, key, position // BUCKET) (TOY_CODE_KEY=0: the key bit left out -> aliasing).

Arms:
  mc       REINFORCE on the discounted return of each move (needs the whole episode stored: a perfect trace)
  ac       online actor-critic: tabular critic on the EXACT state (ctx, key, pos, wait) by TD(0), actor eligibility
           trace (lambda TOY_LAM) x TD error - the timing-dependent online baseline (the delay must be bridged by
           the trace or by the critic's backups)
  offline  Q(c, a) fit in batch (fitted Q evaluation) on logs of a uniformly random policy, frozen; the actor uses
           A(c_t, a_t) at each move, no trace, never sees a reward
  online   Q(c, a) by one-step SARSA on the codes during training; the actor uses A(c_t, a_t), no trace
TOY_ANORM (default 1): table advantages standardised per code (a random policy's Q differences far from the goal are
~1e-3: right sign, no magnitude).
Usage: python code_critic_toy.py seeds [episodes] [arms] ; env TOY_N TOY_DELAY TOY_BUCKET TOY_LR TOY_NDIS TOY_LAM
TOY_CODE_KEY TOY_QETA
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

N = int(os.environ.get("TOY_N", 16))
DELAY = int(os.environ.get("TOY_DELAY", 10))
BUCKET = int(os.environ.get("TOY_BUCKET", 1))
LR = float(os.environ.get("TOY_LR", 0.05))
NDIS = int(os.environ.get("TOY_NDIS", 8))
LAM = float(os.environ.get("TOY_LAM", 0.9))
CODE_KEY = os.environ.get("TOY_CODE_KEY", "1") == "1"
QETA = float(os.environ.get("TOY_QETA", 0.1))
ANORM = os.environ.get("TOY_ANORM", "1") == "1"   # table arms: advantage standardised per code
H = 32
TMAX = 6 * N
GAMMA = 0.97
NB = (N + BUCKET - 1) // BUCKET
NMOVE = 2 * 2 * NB               # move codes (ctx, key, bucket)
NC = NMOVE + 2 * DELAY + 1       # + waiting codes (ctx, w) + terminal (value 0)
TERM = NC - 1


def code(ctx, key, pos):
    return (ctx * 2 + (key if CODE_KEY else 0)) * NB + pos // BUCKET


def wait_code(ctx, w):           # w = 1..DELAY steps already waited
    return NMOVE + ctx * DELAY + (w - 1)


def obs(ctx, key, pos, rng):
    x = np.zeros(N + 3 + NDIS)
    x[pos] = 1.0
    x[N + ctx] = 1.0
    x[N + 2] = key
    x[N + 3:] = rng.random(NDIS) < 0.5
    return x


def episode(policy, rng):
    """Moves [(code, action, x, probs, exact state)], the transitions after them, ctx and reward."""
    ctx = int(rng.integers(0, 2))
    pos = N // 2 - 1 + int(rng.integers(0, 2))
    keypos, door = (0, N - 1) if ctx == 0 else (N - 1, 0)
    key = 0
    moves = []
    for _ in range(TMAX):
        x = obs(ctx, key, pos, rng)
        p = policy(x)
        a = int(rng.random() < p[1])
        moves.append((code(ctx, key, pos), a, x, p, (ctx, key, pos)))
        pos = min(N - 1, max(0, pos + (1 if a else -1)))
        if pos == keypos:
            key = 1
        if key and pos == door:
            return moves, ctx, 1.0
    return moves, ctx, 0.0


def chain(moves, ctx, r):
    """The code sequence after each move: next move's code, or the waiting chain then terminal (with the reward on
    the last waiting step). Returns per-move next code and the waiting transitions [(c, c_next, reward)]."""
    nxt = [moves[i + 1][0] for i in range(len(moves) - 1)]
    waits = []
    if r > 0 and DELAY > 0:
        nxt.append(wait_code(ctx, 1))
        for w in range(1, DELAY + 1):
            waits.append((wait_code(ctx, w), wait_code(ctx, w + 1) if w < DELAY else TERM, r if w == DELAY else 0.0))
    else:
        nxt.append(TERM)
    return nxt, waits


def fit_q_offline(rng, n_ep=3000):
    """Fitted Q evaluation of the uniformly random policy on its own logs."""
    data = [episode(lambda x: np.array([0.5, 0.5]), rng) for _ in range(n_ep)]
    trans = []   # (c, a, r, c_next, next is a move code)
    for moves, ctx, r in data:
        nxt, waits = chain(moves, ctx, r)
        for i, (c, a, _, _, _) in enumerate(moves):
            last_r = r if (i == len(moves) - 1 and DELAY == 0) else 0.0
            trans.append((c, a, last_r, nxt[i]))
        for c, c2, rw in waits:
            trans.append((c, 0, rw, c2))
            trans.append((c, 1, rw, c2))
    c_, a_, r_, n_ = (np.array(v) for v in zip(*trans))
    Q = np.zeros((NC, 2))
    cnt = np.zeros((NC, 2))
    np.add.at(cnt, (c_, a_), 1)
    for _ in range(300):
        tgt = r_ + GAMMA * Q[n_].mean(1) * (n_ != TERM)
        S = np.zeros((NC, 2))
        np.add.at(S, (c_, a_), tgt)
        Q = np.where(cnt > 0, S / np.maximum(cnt, 1), Q)
    return Q


def run(args):
    seed, n_ep, arm = args
    rng = np.random.default_rng(seed)
    D = N + 3 + NDIS
    W1 = rng.standard_normal((H, D)) / np.sqrt(D)
    W2 = rng.standard_normal((2, H)) / np.sqrt(H) * 0.1

    def fwd(x):
        h = np.tanh(W1 @ x)
        z = W2 @ h
        e = np.exp(z - z.max())
        return h, e / e.sum()

    def grads(x, a):
        h, pr = fwd(x)
        g = -pr
        g[a] += 1.0
        return np.outer((W2.T @ g) * (1 - h * h), x), np.outer(g, h)

    Q = fit_q_offline(np.random.default_rng(1000 + seed)) if arm == "offline" else np.zeros((NC, 2))
    V = {}   # ac: exact-state critic
    base = 0.0
    succ, lens = [], []
    for ep in range(n_ep):
        moves, ctx, r = episode(lambda x: fwd(x)[1], rng)
        succ.append(r)
        lens.append(len(moves))
        T = len(moves)
        if arm == "mc":
            G = np.array([r * GAMMA ** (T - 1 - i + DELAY) for i in range(T)])
            sig = G - base
            base += 0.05 * (G.mean() - base)
            for i, (c, a, x, p, s) in enumerate(moves):
                g1, g2 = grads(x, a)
                W1 += LR * sig[i] * g1
                W2 += LR * sig[i] * g2
        elif arm == "ac":
            # online: the actor's trace runs through the moves AND the waiting steps (no actions there), TD error
            # from the exact-state critic at every step
            states = [m[4] for m in moves] + ([("w", ctx, w) for w in range(1, DELAY + 1)] if r > 0 else [])
            e1, e2 = np.zeros_like(W1), np.zeros_like(W2)
            for k, s in enumerate(states):
                if k < T:
                    g1, g2 = grads(moves[k][2], moves[k][1])
                    e1 = GAMMA * LAM * e1 + g1
                    e2 = GAMMA * LAM * e2 + g2
                else:
                    e1 *= GAMMA * LAM
                    e2 *= GAMMA * LAM
                last = k == len(states) - 1
                rew = r if (last and r > 0) else 0.0
                v2 = 0.0 if last else V.get(states[k + 1], 0.0)
                delta = rew + GAMMA * v2 - V.get(s, 0.0)
                V[s] = V.get(s, 0.0) + QETA * delta
                W1 += LR * delta * e1
                W2 += LR * delta * e2
        else:
            if arm == "online":   # SARSA(0) on the codes, then the waiting chain (both actions: no choice there)
                nxt, waits = chain(moves, ctx, r)
                for i, (c, a, x, p, s) in enumerate(moves):
                    c2 = nxt[i]
                    if c2 == TERM:
                        tgt = 0.0
                    elif c2 < NMOVE:
                        tgt = GAMMA * Q[c2, moves[i + 1][1]]
                    else:
                        tgt = GAMMA * Q[c2].mean()
                    Q[c, a] += QETA * (tgt - Q[c, a])
                for c, c2, rw in waits:
                    Q[c] += QETA * (rw + GAMMA * (Q[c2].mean() if c2 != TERM else 0.0) - Q[c])
            for (c, a, x, p, s) in moves:
                sig = Q[c, a] - (p * Q[c]).sum()
                if ANORM:   # standardised per code: the advantage over its own spread across actions (sign-like)
                    sig /= np.sqrt((p * (Q[c] - (p * Q[c]).sum()) ** 2).sum()) + 1e-3
                g1, g2 = grads(x, a)
                W1 += LR * sig * g1
                W2 += LR * sig * g2
    succ, lens = np.array(succ), np.array(lens)
    k = max(1, n_ep // 10)
    return arm, seed, succ[:k].mean(), succ[-k:].mean(), lens[-k:].mean(), \
        [float(succ[i:i + k].mean()) for i in range(0, n_ep, k)]


if __name__ == "__main__":
    NS = int(sys.argv[1])
    n_ep = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    arms = sys.argv[3].split(",") if len(sys.argv) > 3 else ["mc", "ac", "offline", "online"]
    jobs = [(s, n_ep, a) for a in arms for s in range(NS)]
    with Pool(min(len(jobs), int(os.environ.get("TOY_POOL", 8)))) as pool:
        res = pool.map(run, jobs)
    print(f"N {N} DELAY {DELAY} BUCKET {BUCKET} CODE_KEY {int(CODE_KEY)} LR {LR} LAM {LAM} NDIS {NDIS} episodes {n_ep}; "
          f"success first 10% -> last 10%, last moves (optimal {N // 2 + N - 2}), curve (success per 10%)")
    for a in arms:
        rs = [r for r in res if r[0] == a]
        f = np.array([r[2] for r in rs]); l = np.array([r[3] for r in rs]); m = np.array([r[4] for r in rs])
        curve = np.mean([r[5] for r in rs], 0)
        print(f"{a:8s} {f.mean():.2f} -> {l.mean():.2f}+-{l.std():.2f}  moves {m.mean():.1f}  "
              + " ".join(f"{v:.2f}" for v in curve))
