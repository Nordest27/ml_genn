"""Toy for latch_write (the held write = the neuron's action, credited by the outcome).

One memory slot shared by N latch units (a write erases the slot: interference). Trial: cue (line 0 or 1) at move 0,
distractors (lines 2, 3, 4) at moves 1, 2, 3, then the outcome. At each event every unit's drive is w_i . x + noise;
if the best drive is above threshold that unit takes the slot (the previous holder is erased, its tag cleared).
Readout: per unit a 2-way softmax over the answer; reward +1 if the answer is the cue, -1 otherwise; nothing held ->
random answer. Rule for the holder i at the outcome: w_i += eta (R - Rbar) tag_i, tag_i = the input pattern x at its
write ("raw") or x minus the running mean of the tagged patterns ("centred"). Control: no write learning.
Wanted: P(distractor k holds at the end) falls from the last distractor backwards, P(cue holds) rises, accuracy up."""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="raw", choices=["raw", "centred", "none"])
ap.add_argument("--trials", type=int, default=20000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--eta", type=float, default=0.05)
ap.add_argument("--noise", type=float, default=0.3)
ap.add_argument("--w_mean", type=float, default=0.5)
ap.add_argument("--theta", type=float, default=0.6)
ap.add_argument("--block", type=int, default=2000)
ap.add_argument("--cost", type=float, default=0.0)
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
L = 5                                   # lines: cue0, cue1, d1, d2, d3
W = rng.normal(a.w_mean, 0.25, (a.n, L))     # every unit sees every line (random weights)
theta = a.theta
R_ro = np.zeros((a.n, 2))               # readout preferences
eta_ro = 0.1
rbar, xbar = 0.0, np.full(L, 0.2)


def event(x):
    u = W @ x + a.noise * rng.normal(size=a.n)
    i = int(np.argmax(u))
    return i if u[i] > theta else None


stats = []
cur = {"acc": [], "holder": []}          # holder: 0 cue, 1..3 distractor k, 4 nothing
for t in range(a.trials):
    cue = int(rng.integers(2))
    held, tag, src = None, None, 4
    seq = [(np.eye(L)[cue], 0)] + [(np.eye(L)[2 + k], 1 + k) for k in range(3)]
    for x, s in seq:
        i = event(x)
        if i is not None:               # a write: the slot changes hands
            held, tag, src = i, x.copy(), s
    if held is None:
        ans = int(rng.integers(2))
    else:
        p = np.exp(R_ro[held] - R_ro[held].max()); p /= p.sum()
        ans = int(rng.choice(2, p=p))
    R = 1.0 if ans == cue else -1.0
    if held is not None:                # readout learns (policy gradient on its own unit)
        p = np.exp(R_ro[held] - R_ro[held].max()); p /= p.sum()
        g = -p; g[ans] += 1.0
        R_ro[held] += eta_ro * (R - rbar) * g
        if a.mode != "none":            # the held write as the unit's action
            tg = tag - xbar if a.mode == "centred" else tag
            W[held] += a.eta * (R - rbar - a.cost) * tg
            xbar += 0.01 * (tag - xbar)
    rbar += 0.01 * (R - rbar)
    cur["acc"].append(R > 0); cur["holder"].append(src)
    if (t + 1) % a.block == 0:
        h = np.array(cur["holder"])
        stats.append((t + 1, np.mean(cur["acc"]), *[(h == k).mean() for k in range(5)]))
        cur = {"acc": [], "holder": []}

print(f"mode {a.mode} seed {a.seed}:  trials  acc   held at the end by: cue   d1    d2    d3    none")
for s in stats:
    print(f"   {s[0]:6d}  {s[1]:.2f}                     {s[2]:.2f}  {s[3]:.2f}  {s[4]:.2f}  {s[5]:.2f}  {s[6]:.2f}")
