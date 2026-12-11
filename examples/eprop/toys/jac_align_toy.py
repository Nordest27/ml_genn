"""Does the forward network align to the feedback (feedback-alignment style)? (user 2026-12-11)
Training version of jac_chain_toy: DEPTH layered blocks of N Bernoulli neurons, S streams, teacher task
L = target(x(t - DEPTH)) - P(output spike); the readout Wo is frozen (as the snake pools), every hidden layer learns
its incoming weights online: dW_kj = LR * credit_k * e_kj, e_kj = ELAM e_kj + psi_k pre_j.
Credit = Back (the device's credit "back"): Back_j = sum_k Delta_kj C_k over the real forward synapses; top layer
Back = Do . L exactly. C = B . carriers: relay with exponential gates (the device's relaygate "exp": R links from the
next layer's carriers, top layer from the outputs, gated sum, no normalisation).
Arms:
   learned  B learns by NLMS (the device)
   frozen   B fixed random N(0, 1 / R) (feedback alignment analogue: the forward weights must align to it)
   top      only the top hidden layer learns (credit 0 below)
   none     no hidden learning
Reported: output fit (1 - mean |target - P|) early and late, and per layer cos(C, Back) over training (rising in
"frozen" = the forward weights aligning to the fixed feedback).
Env: TOY_DEPTH (6) TOY_N (64) TOY_M (8) TOY_S (32) TOY_STEPS (20000) TOY_LR (0.002) TOY_SEEDS (3) TOY_R (4)
Usage: python jac_align_toy.py learned,frozen,top,none
"""
import os
import sys
import time
try:
    import cupy as xp
except ImportError:
    import numpy as xp
import numpy as np

E = os.environ.get
DEPTH, N, M, S = int(E("TOY_DEPTH", 6)), int(E("TOY_N", 64)), int(E("TOY_M", 8)), int(E("TOY_S", 32))
STEPS, LR, SEEDS, R = int(E("TOY_STEPS", 20000)), float(E("TOY_LR", 0.002)), int(E("TOY_SEEDS", 3)), int(E("TOY_R", 4))
P, NOISE, ETA = float(E("TOY_P", 0.3)), float(E("TOY_NOISE", 0.5)), float(E("TOY_ETA", 0.01))
IP_TARGET, IP_ETA = float(E("TOY_IP", 0.3)), float(E("TOY_IP_ETA", 0.01))
HOLD, ELAM = int(E("TOY_HOLD", 30)), float(E("TOY_ELAM", 0.9))
NWIN = 10                                             # report windows
f32 = xp.float32


def sig(x):
    return 1.0 / (1.0 + xp.exp(-xp.clip(x, -30, 30)))


def run(arm, seed):
    rng = np.random.default_rng(seed)
    mask = rng.random((DEPTH, N, N)) < P
    mo = rng.random((M, N)) < P
    sc = np.sqrt(0.3 * 32 / max(mask[0].sum(1).mean(), 1.0))
    W = rng.normal(0, 1.5 * sc, (DEPTH, N, N)) * mask
    W[DEPTH - 1] = 0
    Wo = rng.normal(0, 1.5 * np.sqrt(0.3 * 32 / max(mo.sum(1).mean(), 1.0)), (M, N)) * mo
    b = -0.25 * W.sum(2) - 0.5
    bo = -0.25 * Wo.sum(1) - 0.5
    Win = rng.normal(0, 1.0, (N, N))
    Wt = rng.normal(0, 1.0, (M, N))
    # relay links: layer l reads R carriers of layer l + 1 (top layer: R outputs)
    uidx = np.zeros((DEPTH, N, R), int)
    for l in range(DEPTH):
        pool = np.arange(M) if l == DEPTH - 1 else M + (l + 1) * N + np.arange(N)
        for j in range(N):
            uidx[l, j] = rng.choice(pool, R, replace=False)
    B0 = rng.normal(0, 1.0 / np.sqrt(R), (DEPTH, N, R)) if arm == "frozen" else np.zeros((DEPTH, N, R))
    W, Wo, b, bo, Win, Wt, B = [xp.asarray(v, dtype=f32) for v in (W, Wo, b, bo, Win, Wt, B0)]
    maskx = xp.asarray(mask, dtype=f32)
    uidx = xp.asarray(uidx)
    rs = xp.random.RandomState(seed)
    xh = [xp.zeros((S, N), f32) for _ in range(DEPTH + 1)]
    z = xp.zeros((S, DEPTH, N), f32)
    car = xp.zeros((S, DEPTH, N), f32)
    back = xp.zeros((S, DEPTH, N), f32)
    Cprev = xp.zeros((S, DEPTH, N), f32)
    eW = xp.zeros((S, DEPTH, N, N), f32)             # eligibility of W[l - 1] (layer l's inputs); eW[:, 0] for Win
    learn = xp.zeros(DEPTH, f32)
    if arm in ("learned", "frozen"):
        learn[:] = 1
    elif arm == "top":
        learn[-1] = 1
    win = STEPS // NWIN
    fit = np.zeros(NWIN); cb = np.zeros((NWIN, 3, DEPTH))
    for t in range(STEPS):
        if t % HOLD == 0:
            x = (rs.random_sample((S, N)) < 0.3).astype(f32)
        xh = xh[1:] + [x]
        ao = z[:, -1] @ Wo.T + bo
        po = sig(ao / NOISE)
        tg = ((xh[0] - 0.3) @ Wt.T > 0).astype(f32)
        L = tg - po
        a = xp.empty((S, DEPTH, N), f32)
        a[:, 0] = x @ Win.T - 1.0 + 0.3 * rs.standard_normal((S, N)).astype(f32)
        a[:, 1:] = xp.einsum("lkj,slj->slk", W[:-1], z[:, :-1]) + b[None, :-1]
        zl = z[:, :-1, None, :]
        D = sig((a[:, 1:, :, None] + W[None, :-1] * (1 - zl)) / NOISE) - sig((a[:, 1:, :, None] - W[None, :-1] * zl) / NOISE)
        Do = sig((ao[:, :, None] + Wo[None] * (1 - z[:, -1, None, :])) / NOISE) \
            - sig((ao[:, :, None] - Wo[None] * z[:, -1, None, :]) / NOISE)
        # relay carriers with exponential gates (no normalisation), C = B . gated regressor
        U = xp.concatenate([L, car.reshape(S, -1)], 1)
        reg = U[:, uidx] * rs.standard_exponential((S, DEPTH, N, R)).astype(f32)
        Cn = (B[None] * reg).sum(-1)
        car = reg.sum(-1)
        bk = xp.empty_like(back)
        bk[:, -1] = xp.einsum("skj,sk->sj", Do, L)
        bk[:, :-1] = xp.einsum("slkj,slk->slj", D, Cn[:, 1:])
        if arm == "learned":
            pred = (B[None] * reg).sum(-1)
            B += ETA * (((bk - pred)[..., None] * reg) / ((reg ** 2).sum(-1, keepdims=True) + 1e-6)).mean(0)
        # forward learning: credit Back (this step) x eligibility
        pz = sig(a / NOISE)
        psi = pz * (1 - pz) / NOISE
        pre = xp.concatenate([x[:, None], z[:, :-1]], 1)
        eW = ELAM * eW + psi[..., None] * pre[:, :, None, :]
        if arm != "none":
            g = ((bk * learn[None, :, None])[..., None] * eW).mean(0)   # (DEPTH, N, N)
            Win += LR * g[0]
            W[:-1] += LR * g[1:] * maskx[:-1]
        k = t // win
        fit[k] += float((1 - xp.abs(L).mean())) / win
        for l in range(DEPTH):
            c, bb = Cn[:, l], bk[:, l]
            cb[k, 0, l] += float((c * bb).sum()); cb[k, 1, l] += float((c * c).sum()); cb[k, 2, l] += float((bb * bb).sum())
        back = bk
        z = (rs.random_sample((S, DEPTH, N)) < pz).astype(f32)
        b[:-1] += IP_ETA * NOISE * (IP_TARGET - pz[:, 1:].mean(0))
    cos = cb[:, 0] / np.sqrt(cb[:, 1] * cb[:, 2] + 1e-30)
    return fit, cos


if __name__ == "__main__":
    arms = (sys.argv[1] if len(sys.argv) > 1 else "learned,frozen,top,none").split(",")
    print(f"align toy [{xp.__name__}] DEPTH {DEPTH} N {N} M {M} S {S} steps {STEPS} LR {LR} R {R} seeds {SEEDS}", flush=True)
    for arm in arms:
        t0 = time.time()
        res = [run(arm, s) for s in range(SEEDS)]
        fit = np.array([r[0] for r in res]); cos = np.array([r[1] for r in res])
        m, se = fit.mean(0), fit.std(0, ddof=1) / np.sqrt(SEEDS) if SEEDS > 1 else 0 * fit.mean(0)
        print(f"{arm:8s} fit by window: " + " ".join(f"{v:.3f}" for v in m)
              + f"   last {m[-1]:.3f}+-{se[-1]:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        cm = cos.mean(0)
        print(f"{arm:8s} cos(C, Back) layer (top first), first -> last window: "
              + "  ".join(f"L{DEPTH - 1 - l}:{cm[0, l]:+.2f}->{cm[-1, l]:+.2f}" for l in range(DEPTH - 1, -1, -1)), flush=True)
