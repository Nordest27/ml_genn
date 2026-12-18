"""Deep sparse credit, GPU version of jac_depth_toy (user 2026-12-11: find the depth configuration that works;
specialisation -> chains instead of averaging).
One recurrent population of DEPTH layered blocks of N Bernoulli neurons (all blocks step together, one step per
layer), S parallel streams sharing the feedback weights B (NLMS averaged over the streams). M outputs (the
sources) with learning signal L, AR(1) with autocorrelation RHO per stream.
A flip effect Delta_kj always has the sign of W_kj. Along a chain (each neuron serving one column) the credit is a
product of fixed-sign factors: its size depends on the state, its sign does not, so a mean (B) can carry it at any
depth. With many mixed-sign paths the state-specific sum flips sign and the mean averages it away.
Wiring (TOY_WIRE):
   rand   each synapse present with prob P, weight N(0, 1.5), mixed sign (the old toy)
   col    M columns of N / M neurons; synapses only inside a column (prob PC); output m reads column m
   colpos as col, positive weights (excitatory chains)
   mix    col, plus cross-column synapses with prob TOY_PX
Credit methods (C each neuron sends back, Back_j = sum_k Delta_kj C_k over its real outgoing synapses):
   src      C = B . L, R links from the outputs (col: from its own column's output first)
   relaymix carriers relayed from the next layer (col: same column), C = B . carriers
   relay1   R random links into the next layer's carriers, carrier = normalised sum (the device relay)
            TOY_KNOGATE=1 (relayk): no random gates (every gate = its mean TOY_GP)
            TOY_KSIGN=1 (relayk): channel 0 positive, the others signed; TOY_KSIGN=all: all channels signed
            TOY_RSIGN_FROM=k: positive relay links in the top k hidden layers, signed below (with TOY_RSIGN)
            TOY_RSIGN_P: probability of a + sign (0.5 default; > 0.5 biased towards positive, user 2026-12-14)
            TOY_RHEBB=eta: Hebbian (Oja) relay-link weights, carrier at unit running RMS (2026-12-14)
   relaysyn relay1 with the links drawn only among the neuron's real forward targets (2026-12-14)
   relayrec recurrent relay: links from the own layer, layers above or the outputs, nearer more likely (TOY_RDIST
            exp / unif, TOY_RLAM); carrier = mean of the linked carriers (TOY_RSIGN: signed sum) (2026-12-14)
   live     C = Back(t-1)
   alpha    publish P = (1 - a) C + a Back (TOY_ALPHA); TOY_ALPHA_TGT=1: Back^lam only as C's target, credit = sum Delta C
   khopK / khopmixK  K hops of state then the mean (khopmixK: lambda-return of Back^1..K in the update only)
Reported per layer (from the top): corr(Back, exact credit) at lag 0, accumulated-gradient cosine with the exact
gradient, and the ceiling: cosine between the exact gradients of two halves of the streams.
Env: TOY_DEPTH (16) TOY_N (32) TOY_M (4) TOY_S (32) TOY_STEPS (4000) TOY_RHO (0.97) TOY_WIRE (rand) TOY_SEEDS (2)
Usage: python jac_chain_toy.py [methods]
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
DEPTH, N, M, S = int(E("TOY_DEPTH", 16)), int(E("TOY_N", 32)), int(E("TOY_M", 4)), int(E("TOY_S", 32))
STEPS, RHO, WIRE = int(E("TOY_STEPS", 4000)), float(E("TOY_RHO", 0.97)), E("TOY_WIRE", "rand")
P, PC, PX = float(E("TOY_P", 0.3)), float(E("TOY_PC", 0.8)), float(E("TOY_PX", 0.05))
R, NCAR, NOISE, ETA = int(E("TOY_R", 4)), int(E("TOY_NCAR", 8)), float(E("TOY_NOISE", 0.5)), float(E("TOY_ETA", 0.01))
SEEDS = int(E("TOY_SEEDS", 2))
BUF = int(E("TOY_BUF", 10 ** 6))   # state window (steps): a synapse reads its flip effect of min(lag, BUF) steps ago
IP_TARGET, IP_ETA = float(E("TOY_IP", 0.3)), float(E("TOY_IP_ETA", 0.01))   # intrinsic plasticity on the biases (0: off)
HOLD, ELAM = int(E("TOY_HOLD", 30)), float(E("TOY_ELAM", 0.9))   # input held HOLD steps; estimate's eligibility decay
TASK = E("TOY_TASK", "teach")
NPOOL = int(E("TOY_POOLS", 0))   # >0: M output neurons in NPOOL pools sharing the pool's surrogate credit   # teach: L = target(x(t - DEPTH)) - P(output spike); ar: L random AR(1) (zero mean gradient)
f32 = xp.float32


CRANK_SHOW = sorted(set(DEPTH - 1 - k for k in (8, 4, 2, 1, 0) if k < DEPTH))


def sig(x):
    return 1.0 / (1.0 + xp.exp(-xp.clip(x, -30, 30)))


def wiring(rng):
    col = np.arange(N) * M // N                       # column of each neuron
    same = col[:, None] == col[None, :]
    if WIRE == "rand":
        mask = rng.random((DEPTH, N, N)) < P
        mo = rng.random((M, N)) < P
    else:
        mask = (rng.random((DEPTH, N, N)) < PC) & same[None]
        if WIRE == "mix":
            mask |= (rng.random((DEPTH, N, N)) < PX) & ~same[None]
        mo = np.arange(M)[:, None] == col[None, :]
    fan = max(mask[0].sum(1).mean(), 1.0)          # keep each neuron's summed drive at the N 32 random-wiring scale
    sc = np.sqrt(0.3 * 32 / fan) if E("TOY_WNORM", "1") == "1" else 1.0
    W = rng.normal(0, 1.5 * sc, (DEPTH, N, N))
    Wo = rng.normal(0, 1.5 * np.sqrt(0.3 * 32 / max(mo.sum(1).mean(), 1.0)) if sc != 1.0 else 1.5, (M, N))
    if WIRE == "colpos":
        W, Wo = np.abs(W), np.abs(Wo)
    W, Wo = W * mask, Wo * mo                         # W[l]: layer l -> l + 1 (k, j); W[DEPTH - 1] unused
    return W, Wo, col


def run(method, seed):
    rng = np.random.default_rng(seed)
    W, Wo, col = wiring(rng)
    W[DEPTH - 1] = 0
    b = -0.25 * W.sum(2) - 0.5                        # bias of layer l + 1 from W[l]
    bo = -0.25 * Wo.sum(1) - 0.5
    Win = rng.normal(0, 1.0, (N, N))
    Wt = rng.normal(0, 1.0, (M, N))
    # feedback links / relay wiring (specialised: prefer the neuron's own column)
    spec = method.startswith("spec")
    # feedback specialisation (forward wiring untouched): neuron j serves source sp[l, j] (balanced, random)
    sp = np.stack([(np.arange(N) * M // N)[rng.permutation(N)] for _ in range(DEPTH)])
    nreg = M if method == "src" or spec or method.startswith("khop") else NCAR
    # alpha (user 2026-12-11): every neuron publishes P = (1 - ALPHA) C + ALPHA Back; R feedback links from ANY unit
    # (outputs: L; hidden: their P); Back_j = sum_k T_kj P_k over the forward synapses (T: trace of Delta, TOY_KLAM)
    ALPHA = float(E("TOY_ALPHA", 0.5))
    gen = method in ("chain", "src1", "relay1", "relaypick", "alpha", "relaygate", "relaybern", "relayk", "relaysyn", "relayrec")   # links into the unit vector U = [L, C or carrier]
    if gen:
        RL = 1 if method in ("chain", "src1") else R
        nreg = RL
        uidx = np.zeros((DEPTH, N, RL), int)          # index into U: 0..M-1 the outputs, M + l N + j hidden neuron
        for l in range(DEPTH):
            for j in range(N):
                if method == "src1":
                    pool = np.arange(M)
                elif method == "alpha" and E("TOY_ALPHA_POOL", "any") == "out":
                    pool = np.arange(M)
                elif method == "alpha":
                    pool = np.concatenate([np.arange(M), M + np.arange(DEPTH * N)])
                    pool = pool[pool != M + l * N + j]
                elif method == "chain":                 # same distance or closer: outputs, own layer and above
                    pool = np.concatenate([np.arange(M), M + np.arange(l * N, DEPTH * N)])
                    pool = pool[pool != M + l * N + j]
                elif method == "relaysyn":   # user 2026-12-14: relay links only along j's REAL forward synapses (the
                    # neurons it drives; top layer: the outputs it projects to) - the connectivity prior kept
                    tg = np.nonzero(Wo[:, j])[0] if l == DEPTH - 1 else np.nonzero(W[l][:, j])[0]
                    pool = tg if l == DEPTH - 1 else M + (l + 1) * N + tg
                    if len(pool) == 0:
                        pool = np.arange(M) if l == DEPTH - 1 else M + (l + 1) * N + np.arange(N)
                elif method == "relayrec":   # user 2026-12-14: recurrent relay - links from the own layer (not itself),
                    # any layer above, or the outputs, with probability falling with the layer distance (TOY_RDIST "exp":
                    # exp(-dist / TOY_RLAM); "unif": all allowed units alike). Carriers of mixed path lengths
                    pool = np.concatenate([np.arange(M), M + np.arange(l * N, DEPTH * N)])
                    pool = pool[pool != M + l * N + j]
                    dist = np.where(pool < M, DEPTH - l, (pool - M) // N - l).astype(float)
                    if E("TOY_RDIST", "exp") == "exp":
                        w = np.exp(-dist / float(E("TOY_RLAM", 1.0)))
                    else:
                        w = np.ones(len(pool))
                    uidx[l, j] = rng.choice(pool, RL, replace=False, p=w / w.sum())
                    continue
                else:                                   # relay: the next layer's carriers (top layer: the outputs)
                    pool = np.arange(M) if l == DEPTH - 1 else M + (l + 1) * N + np.arange(N)
                uidx[l, j] = rng.choice(pool, RL, replace=len(pool) < RL)
        if method == "relayk":   # user 2026-12-12 (credit embeddings): K independent relay channels per neuron, each with its
            # own random sparse links into the SAME channel of the layer above (top: R random outputs' L); the neuron's B
            # reads all K x R gated links jointly to predict its one Back (local: its own links, its own Back)
            KCH = int(E("TOY_K", 2))
            uidxk = np.zeros((DEPTH, N, KCH, RL), int)
            for l in range(DEPTH):
                for j in range(N):
                    for c in range(KCH):
                        pool = np.arange(M) if l == DEPTH - 1 else M + (l + 1) * N + np.arange(N)
                        uidxk[l, j, c] = rng.choice(pool, RL, replace=False)
            nreg = KCH * RL
    links = np.zeros((DEPTH, N, nreg))
    rsrc = np.zeros((DEPTH, N, NCAR, 2), int)
    rcar = rng.integers(0, NCAR, (DEPTH, N, NCAR, 2))
    for l in range(DEPTH):
        for j in range(N):
            if spec and method.startswith("specl"):
                links[l, j, :] = 1                    # learned specialty: all sources until the prune
            elif spec:
                links[l, j, sp[l, j]] = 1             # one feedback link: its own source (or its carrier)
            elif method == "src":
                own = [col[j]] if WIRE != "rand" else []
                rest = [m for m in rng.permutation(M) if m not in own]
                links[l, j, (own + rest)[:min(R, M)]] = 1
            else:
                links[l, j, :] = 1                    # carriers are already the neuron's links
                pool = np.arange(M) if l == DEPTH - 1 else np.arange(N)
                if WIRE != "rand":
                    pool = pool[(pool == col[j]) if l == DEPTH - 1 else (col[pool] == col[j])]
                rsrc[l, j] = rng.choice(pool, (NCAR, 2))
    W, Wo, b, bo, Win, Wt = [xp.asarray(v, dtype=f32) for v in (W, Wo, b, bo, Win, Wt)]
    xh = [xp.zeros((S, N), f32) for _ in range(DEPTH + 1)]
    links = xp.asarray(links, dtype=f32)
    rsrc, rcar = xp.asarray(rsrc), xp.asarray(rcar)
    if gen:
        uidx = xp.asarray(uidx)
        car1 = xp.zeros((S, DEPTH, N), f32)
        if method == "relayk":
            uidxk = xp.asarray(uidxk)
            car1 = xp.zeros((S, DEPTH, N, KCH), f32)
        P_al = xp.zeros((S, DEPTH, N), f32)
        T_al = None
    same = xp.asarray(sp[1:, :, None] == sp[:-1, None, :], dtype=f32)          # (DEPTH - 1, k, j) same specialty
    mo_own = xp.asarray(np.arange(M)[:, None] == sp[-1][None, :], dtype=f32)  # (M, N) the top layer's own output
    masked = method in ("specm", "speclive")
    TPRUNE = int(E("TOY_PRUNE", STEPS // 4))
    spx = xp.asarray(sp)
    rs = xp.random.RandomState(seed)
    B = xp.zeros((DEPTH, N, nreg), f32)
    z = xp.zeros((S, DEPTH, N), f32)
    C = xp.zeros((S, DEPTH, N), f32)
    back = xp.zeros((S, DEPTH, N), f32)
    car = xp.zeros((S, DEPTH, N, NCAR), f32)
    L = xp.zeros((S, M), f32)
    T0 = STEPS // 2
    TR = STEPS - T0
    rec_a = xp.zeros((TR, S, DEPTH, N), f32)
    rec_z = xp.zeros((TR, S, DEPTH, N), xp.uint8)
    rec_x = xp.zeros((TR, S, N), xp.uint8)
    rec_ao = xp.zeros((TR, S, M), f32)
    rec_L = xp.zeros((TR, S, M), f32)
    rec_bk = xp.zeros((TR, S, DEPTH, N), f32)
    li = xp.arange(DEPTH)[:, None, None, None]
    # state transport (user 2026-12-11): a live signal reaching layer l is credit for spikes 2 h_l steps old
    # (h_l = hops to the top); the synapse multiplies it by its flip effect of then (livex: exact delay line) or by a
    # decaying trace of its flip effects (livetag: T <- lam T + (1 - lam) Delta, mean lag matched to 2 h_l)
    hops = DEPTH - 1 - np.arange(DEPTH)
    anc = method.startswith("anc") or method.startswith("panc")
    if anc:
        # anchors publish B . L (a fresh mean estimate); everyone else its live Back. The top layer is never an anchor:
        # its Back is exact (straight from the outputs). ancK: whole layers every K hops; panc: each neuron with
        # probability TOY_PANC (user 2026-12-11: sparse output links everywhere, neighbours relay in between)
        if method.startswith("panc"):
            # depth profile (user 2026-12-11): p = 0 for the first TOY_PANC_H hops below the top, then TOY_PANC, or a
            # linear ramp TOY_PANC_SLOPE * (h - H)
            hh = hops[:, None] * np.ones((1, N))
            pr = (np.minimum(1.0, float(E("TOY_PANC_SLOPE")) * (hh - int(E("TOY_PANC_H", 0))))
                  if E("TOY_PANC_SLOPE", "") else float(E("TOY_PANC", 0.1)) * np.ones_like(hh))
            pr = np.where(hh <= int(E("TOY_PANC_H", 0)), 0.0, pr)
            is_anc_n = rng.random((DEPTH, N)) < pr
            is_anc_n[-1] = False
        else:
            KANC = int(method[3:].rstrip("c"))
            is_anc_n = np.repeat(((hops % KANC) == 0) & (hops > 0), N).reshape(DEPTH, N)
        is_anc = is_anc_n.any(1)
        # simpler: m_l = live hops between l and the first anchor above l
        Wn = np.abs(np.asarray(W.get() if hasattr(W, "get") else W))
        lagn = np.zeros((DEPTH, N))                     # age of each neuron's Back
        synlag = np.zeros((DEPTH, N, N))                # per synapse (k in l + 1, j in l): age of what k sends
        for l in range(DEPTH - 2, -1, -1):
            sent = np.where(is_anc_n[l + 1], 0.0, lagn[l + 1] + 2)
            synlag[l] = np.round(sent)[:, None] * np.ones((1, N))
            w = Wn[l]
            lagn[l] = (w * sent[:, None]).sum(0) / (w.sum(0) + 1e-9)
        lagl = np.round(lagn).astype(int)              # (DEPTH, N)
        Lhist = []
    lagged = method in ("livex", "livetag", "livedx", "livectr") or method.startswith("livecas") or anc
    KCAS = int(method[7:] or 2) if method.startswith("livecas") else (4 if anc else 1)   # livecasK: K chained traces (gamma delay)
    lamk = xp.asarray([(2 * h / KCAS) / (2 * h / KCAS + 1.0) for h in hops[:-1]], dtype=f32)[None, :, None, None]
    if anc:
        lamk = xp.asarray((synlag / KCAS) / (synlag / KCAS + 1.0), dtype=f32)[None, :-1]
        ancx = xp.asarray(is_anc_n, dtype=f32)[None]
        synlag_x = synlag.astype(int)
    Tcas = None
    # khopK (user 2026-12-11: output links everywhere + K hops of state, no compounding): Back^1 = sum Delta C (C = B L,
    # links to all outputs); Back^h_j(t) = sum_k Delta_kj(t - 2(h - 1)) Back^(h-1)_k(t - 1) (exact short buffer; the
    # top hidden layer's Back^h is its exact credit Do L, 2(h - 1) steps old). Credit = Back^K. B learns by NLMS on
    # Back^K (TOY_KTGT=K, default) or Back^1 (TOY_KTGT=1), against the L of the state it is about
    khop = method.startswith("khop")
    if khop:
        KTR = method.endswith("t")            # khopKt: ONE trace of Delta per synapse (decay TOY_KLAM) for every hop >= 2
        # khopmixK (user 2026-12-18): the graded estimates Back^1..Back^K (h hops of state, then the mean C) enter ONLY
        # the update, as a lambda-return over h (TOY_KMIX), each aligned to the state it credits; B (the propagated
        # mean) still learns from Back^1
        kmix = method.startswith("khopmix")
        KH = int(method[7:]) if kmix else int(method[4:].rstrip("t"))
        ktr = [None] * (KH + 1)
        klam = [(max(h - 1, 0) / (max(h - 1, 0) + 1.0)) for h in range(KH + 1)]   # each of 2 stages: mean lag (h - 1) -> total 2(h - 1)
        KT = 1 if kmix else (KH if E("TOY_KTGT", "K") == "K" else 1)
        if kmix:
            lmx = float(E("TOY_KMIX", 0.5))
            wmix = [(1 - lmx) * lmx ** (q - 1) for q in range(1, KH)] + [lmx ** (KH - 1)]
            rec_bkh = xp.zeros((KH, TR, S, DEPTH, N), f32)
        bkh = [xp.zeros((S, DEPTH, N), f32) for _ in range(KH)]
        Dh, Doh, Lh = [], [], []
        lagged = KH > 1
        method_k = KH
    # livedx (user 2026-12-11): two traces subtracted, T1 - T2 with decays e^-a, e^-2a: a bump peaking at the lag d = 2h
    # (a = ln 2 / d), normalised to unit area
    # livectr (user 2026-12-11, bias / variance): centred trace rescaled to the weight of the right lag:
    # Delta_bar + T_c / k(d), T_c <- lam T_c + (1 - lam)(Delta - Delta_bar), k(d) = (1 - lam) lam^d; unbiased, noisier
    if method == "livectr":
        dl = np.maximum(2.0 * hops[:-1], 1.0)
        lc = dl / (dl + 1.0) if E("TOY_CTR_LAM", "") == "" else np.full_like(dl, float(E("TOY_CTR_LAM")))
        kd = (1 - lc) * lc ** dl
        lcx, kdx = [xp.asarray(v, dtype=f32)[None, :, None, None] for v in (lc, kd)]
        Dbar = Tc = None
    if method == "livedx":
        dl = np.maximum(2.0 * hops[:-1], 1.0)
        aa = np.log(2.0) / dl
        l1, l2 = np.exp(-aa), np.exp(-2 * aa)
        area = 1 / (1 - l1) - 1 / (1 - l2)
        l1x, l2x = [xp.asarray(v, dtype=f32)[None, :, None, None] for v in (l1, l2)]
        areax = xp.asarray(area, dtype=f32)[None, :, None, None]
        T1 = T2 = None
    Dhist = []
    lam = xp.asarray([(2 * h / (2 * h + 1.0)) if E("TOY_TAGLAM", "") == "" else float(E("TOY_TAGLAM"))
                      for h in hops[:-1]], dtype=f32)[None, :, None, None]
    Ttag = None
    Cst = None
    Gk = None
    RSGN = None   # TOY_RSIGN: fixed relay-link signs
    # TOY_DHAT (user 2026-12-17, "how do I affect this neighbour", forward-only hardware): the backward hop without
    # the forward weight. "lin": D = w psi_k (first order, the linearisation error alone). "learn": D = Bh psi_k, "x<variant>" (xlearn, xsign, xlearnsign): the exact flip formula with
    # the stand-in weight in place of w (as the device would do), not the first-order surrogate.
    # Bh_kj learned online at the feedback synapse (no access to w) by NLMS regression of k's next spike on
    # psi_k (z_j - p_j): j's own noise residual makes the correlation causal (common drive drops out)
    DHAT, ETA_B = E("TOY_DHAT", ""), float(E("TOY_DHAT_ETA", 0.002))
    Bh = xp.zeros((DEPTH - 1, N, N), f32)
    msk = (W[:-1] != 0).astype(f32)
    bx2 = xp.full((DEPTH - 1, N, N), 1e-3, f32)
    zbar = xp.full((DEPTH, N), 0.3, f32)
    abar = xp.zeros((DEPTH - 1, N), f32)
    pz_prev = xp.full((S, DEPTH, N), 0.5, f32)
    psi_cur = None
    for t in range(STEPS):
        if method.startswith("specl") and t == TPRUNE:   # keep the source with the largest |B|
            spn = xp.argmax(xp.abs(B), 2)
            spx = spn
            links = (xp.arange(M)[None, None, :] == spn[..., None]).astype(f32)
            B *= links
            same = (spn[1:, :, None] == spn[:-1, None, :]).astype(f32)
            mo_own = (xp.arange(M)[:, None] == spn[-1][None, :]).astype(f32)
            masked = method == "speclm"
        if t % HOLD == 0:
            x = (rs.random_sample((S, N)) < 0.3).astype(f32)
        xh = xh[1:] + [x]                              # xh[0] = x(t - DEPTH)
        if TASK == "teach":
            ao_now = z[:, -1] @ Wo.T + bo
            L = (xh[0] - 0.3) @ Wt.T > 0
            L = L.astype(f32) - sig(ao_now / NOISE)
            if NPOOL:   # surrogate pool credit (snake): one target per pool, shared by its neurons, minus the pool's mean
                po = xp.arange(M) * NPOOL // M
                tg = ((xh[0] - 0.3) @ Wt[:NPOOL].T > 0).astype(f32)                 # (S, NPOOL)
                pm = xp.stack([sig(ao_now / NOISE)[:, po == q].mean(1) for q in range(NPOOL)], 1)
                L = (tg - pm)[:, po]
        a = xp.empty((S, DEPTH, N), f32)
        a[:, 0] = x @ Win.T - 1.0 + 0.3 * rs.standard_normal((S, N)).astype(f32)
        a[:, 1:] = xp.einsum("lkj,slj->slk", W[:-1], z[:, :-1]) + b[None, :-1]
        ao = z[:, -1] @ Wo.T + bo
        # flip effects of layer l's spikes on layer l + 1: (S, DEPTH - 1, k, j)
        zl = z[:, :-1, None, :]
        D = sig((a[:, 1:, :, None] + W[None, :-1] * (1 - zl)) / NOISE) - sig((a[:, 1:, :, None] - W[None, :-1] * zl) / NOISE)
        Do = sig((ao[:, :, None] + Wo[None] * (1 - z[:, -1, None, :])) / NOISE) \
            - sig((ao[:, :, None] - Wo[None] * z[:, -1, None, :]) / NOISE)
        if DHAT:
            sk_ = sig(a[:, 1:] / NOISE)
            psi_cur = sk_ * (1 - sk_) / NOISE                                     # (S, DEPTH - 1, k)
            base = DHAT[1:] if DHAT.startswith("x") else DHAT   # "x...": the exact flip formula with the stand-in weight
            base = base[1:] if base in ("mlearn", "mlearnsign") else base   # "m...": What learned from the margin
            if base == "sign":      # the true sign at a fixed magnitude (the layer's mean |w| over its synapses)
                Wd = xp.sign(W[:-1]) * ((xp.abs(W[:-1]) * msk).sum((1, 2)) / msk.sum((1, 2)))[:, None, None]
            elif base == "learnsign":   # the learned sign only, at the layer's mean |Bh|
                Wd = xp.sign(Bh) * msk * ((xp.abs(Bh) * msk).sum((1, 2)) / msk.sum((1, 2)))[:, None, None]
            else:
                Wd = W[:-1] if base == "lin" else Bh
            if DHAT.startswith("x"):
                D = sig((a[:, 1:, :, None] + Wd[None] * (1 - zl)) / NOISE) - sig((a[:, 1:, :, None] - Wd[None] * zl) / NOISE)
            else:
                D = Wd[None] * psi_cur[..., None]
        if method == "relaymix":
            src = xp.concatenate([car[:, 1:], xp.zeros((S, 1, N, NCAR), f32)], 1)   # next layer's carriers
            v = src[:, li, rsrc, rcar]                                              # (S, D, N, NCAR, 2)
            vl = L[:, rsrc[-1]]                                                     # last layer: the outputs' L
            v[:, -1] = vl
            car_prev, car = car, v.sum(-1) / np.sqrt(2)
            Cn = (B[None] * car_prev).sum(-1)
            reg = car_prev
        elif method == "relayk":
            reg = xp.stack([xp.concatenate([L, car1[..., c].reshape(S, -1)], 1)[:, uidxk[:, :, c]] for c in range(KCH)], 3)
            gp = float(E("TOY_GP", 0.5))
            gnew = (gp * rs.standard_exponential(reg.shape)).astype(f32)
            if E("TOY_KNOGATE"):   # 2026-12-14: ungated K channels (gate = its mean), the fair baseline for the gates
                gnew = xp.full(reg.shape, gp, dtype=f32)
            ghold = float(E("TOY_GHOLD", 1))   # user 2026-12-12: temporally correlated gates - each link redraws its gate
            if ghold <= 1 or Gk is None:       # with probability 1 / GHOLD per step (mean hold GHOLD, unsynchronised)
                Gk = gnew
            else:
                Gk = xp.where(rs.random_sample(reg.shape) < 1.0 / ghold, gnew, Gk)
            gate = Gk
            if E("TOY_RHEBB"):   # 2026-12-14: Hebbian (Oja) weights per channel on the gated linked carriers, unit RMS
                if RSGN is None:
                    RSGN = xp.full(reg.shape[1:], 1.0 / np.sqrt(reg.shape[-1]), dtype=f32)
                    RMSH = xp.ones(reg.shape[1:-1], dtype=f32)
                vg = reg * gate
                raw = (vg * RSGN[None]).sum(-1)
                RMSH = 0.999 * RMSH + 0.001 * (raw ** 2).mean(0)
                car1 = raw / xp.sqrt(RMSH[None] + 1e-12)
                RSGN += float(E("TOY_RHEBB")) * (car1[..., None] * (vg - car1[..., None] * RSGN[None])).mean(0)
            elif E("TOY_KSIGN"):   # user 2026-12-14: channel 0 positive, channels >= 1 signed (fixed +-1 per link), in
                # parallel from the top: the signed channels never pass through merged positive carriers
                if RSGN is None:
                    RSGN = xp.asarray(np.random.default_rng(seed + 991).choice([-1.0, 1.0], reg.shape[1:]).astype(np.float32))
                    if E("TOY_KSIGN") != "all":
                        RSGN[:, :, 0] = 1.0
                car1 = (reg * gate * RSGN[None]).sum(-1)
            else:
                car1 = (reg * gate).sum(-1)                                  # (S, DEPTH, N, K)
            if E("TOY_CCLIP"):
                cc = float(E("TOY_CCLIP"))
                car1 = cc * xp.tanh(car1 / cc)
            if E("TOY_IV"):   # instrumental variable: the NLMS step uses a second, independently gated copy (removes
                # the errors-in-variables shrink of B from the gate noise in the regressor)
                reg_iv = ((reg * gp) if E("TOY_IV") == "mean"   # the gate's mean: a noise-free instrument
                          else (reg * (gp * rs.standard_exponential(reg.shape)).astype(f32))).reshape(S, DEPTH, N, -1)
            reg = (reg * gate).reshape(S, DEPTH, N, -1)
            Cn = (B[None] * reg).sum(-1)
        elif gen:
            pub = (P_al if method == "alpha" else C) if method in ("chain", "alpha") else car1     # what hidden units publish: their C (chain) or carrier (relay)
            U = xp.concatenate([L, pub.reshape(S, -1)], 1)
            reg = U[:, uidx]                            # (S, DEPTH, N, RL)
            if E("TOY_NOB"):   # no feedback weights: C = the mean of the linked signals
                B = xp.full_like(B, 1.0 / B.shape[-1])
            if method == "relaybern":   # each link active with prob TOY_GP: active links give C and the carrier
                gp, gd = float(E("TOY_GP", 0.5)), E("TOY_GDIST", "bern")   # continuous gates: mean gp
                if gd == "unif":
                    gate = (2 * gp * rs.random_sample(reg.shape)).astype(f32)
                elif gd == "exp":
                    gate = (gp * rs.standard_exponential(reg.shape)).astype(f32)
                else:
                    gate = (rs.random_sample(reg.shape) < gp).astype(f32)
                Cn = (B[None] * reg * gate).sum(-1)
                car1 = (reg * gate).sum(-1)
                if E("TOY_GNORM", "1") == "1":
                    car1 = car1 / xp.sqrt(xp.maximum(gate.sum(-1), 1.0))
                if E("TOY_CMEAN"):   # user 2026-12-11: average the gated links (divide by the neuron's own link count)
                    car1 = car1 / reg.shape[-1]
                if E("TOY_CCLIP"):   # user 2026-12-11: limit the carriers (local saturation c tanh(x / c))
                    cc = float(E("TOY_CCLIP"))
                    car1 = cc * xp.tanh(car1 / cc)
                reg = reg * gate
            elif method == "relaygate":   # one gated link per step: it gives C (r B reg) and the carrier; only it learns
                pk = rs.randint(0, reg.shape[-1], (S, DEPTH, N, 1))
                gate = (xp.arange(reg.shape[-1])[None, None, None, :] == pk).astype(f32)
                Cn = reg.shape[-1] * (B[None] * reg * gate).sum(-1)
                car1 = (reg * gate).sum(-1)
                reg = reg * gate
            else:
                Cn = (B[None] * reg).sum(-1)
            if method == "relayrec":   # recurrent positive sums must average (1 / R): a cycle would amplify the shared
                # component sqrt(R) per hop; the average is row-stochastic, stable (TOY_RSIGN: signed, 1 / sqrt(R))
                if E("TOY_RSIGN"):
                    if RSGN is None:
                        RSGN = xp.asarray(np.random.default_rng(seed + 991).choice([-1.0, 1.0], reg.shape[1:], p=[1 - float(E("TOY_RSIGN_P", 0.5)), float(E("TOY_RSIGN_P", 0.5))]).astype(np.float32))
                        if E("TOY_RSIGN_FROM"):   # user 2026-12-14: positive links for the top TOY_RSIGN_FROM layers, signed below
                            RSGN[DEPTH - int(E("TOY_RSIGN_FROM")):] = 1.0
                    car1 = (reg * RSGN[None]).sum(-1) / np.sqrt(reg.shape[-1])
                else:
                    car1 = reg.mean(-1)
            elif method in ("relay1", "relaysyn"):
                if E("TOY_RHEBB"):   # 2026-12-14 (relay_pca_toy.py: Hebbian relays compress low-rank credit best): plastic
                    # relay-link weights, Oja dw = eta c (v - c w) on the neuron's own linked carriers (feedback only),
                    # carrier kept at unit running RMS (local gain control: Oja over correlated inputs gains sqrt(R)/hop)
                    if RSGN is None:
                        RSGN = xp.full(reg.shape[1:], 1.0 / np.sqrt(reg.shape[-1]), dtype=f32)   # the Hebbian weights
                        RMSH = xp.ones(reg.shape[1:-1], dtype=f32)
                    raw = (reg * RSGN[None]).sum(-1)
                    RMSH = 0.999 * RMSH + 0.001 * (raw ** 2).mean(0)
                    car1 = raw / xp.sqrt(RMSH[None] + 1e-12)
                    RSGN += float(E("TOY_RHEBB")) * (car1[..., None] * (reg - car1[..., None] * RSGN[None])).mean(0)
                elif E("TOY_RSIGN"):   # 2026-12-14 (relay_rank_toy.py): fixed random sign per relay link - the composed
                    # projections stay decorrelated at any depth instead of converging to one weighted mean
                    if RSGN is None:
                        RSGN = xp.asarray(np.random.default_rng(seed + 991).choice([-1.0, 1.0], reg.shape[1:], p=[1 - float(E("TOY_RSIGN_P", 0.5)), float(E("TOY_RSIGN_P", 0.5))]).astype(np.float32))
                        if E("TOY_RSIGN_FROM"):   # user 2026-12-14: positive links for the top TOY_RSIGN_FROM layers, signed below
                            RSGN[DEPTH - int(E("TOY_RSIGN_FROM")):] = 1.0
                    car1 = (reg * RSGN[None]).sum(-1) / np.sqrt(reg.shape[-1])
                else:
                    car1 = reg.sum(-1) / np.sqrt(reg.shape[-1])
            elif method == "relaypick":
                pk = rs.randint(0, reg.shape[-1], (S, DEPTH, N, 1))
                car1 = xp.take_along_axis(reg, pk, -1)[..., 0]
        elif anc:   # anchors publish B . L (fresh), the others their live Back
            Lhist = (Lhist + [L])[-(2 * DEPTH + 2):]
            Cn = ancx * xp.einsum("ljm,sm->slj", B, L) + (1 - ancx) * back
        elif khop:
            Cn = xp.einsum("ljm,sm->slj", B, L)
        elif method in ("live", "speclive", "livex", "livetag", "livedx", "livectr") or method.startswith("livecas"):
            Cn = back
        else:
            Cn = xp.einsum("ljm,sm->slj", B * links, L)
            reg = L[:, None, None, :] * links[None]
        bk = xp.empty_like(back)
        if method == "alpha":
            klm = float(E("TOY_KLAM", 0.0))
            T_al = D if (T_al is None or klm == 0) else klm * T_al + (1 - klm) * D
        bk[:, -1] = xp.einsum("skj,sk->sj", Do * mo_own if masked else Do, L)
        if method == "alpha":
            Pn = (1 - ALPHA) * Cn + ALPHA * back
            bk[:, :-1] = xp.einsum("slkj,slk->slj", T_al, Pn[:, 1:])
            P_al = Pn
            if E("TOY_ALPHA_TGT"):   # user 2026-12-18: the lambda-return Back^lam is ONLY C's regression target; the update
                # credit is the one-hop Back = sum Delta C, and neighbours still send C for it (P is a second channel)
                bk1 = bk.copy()
                bk1[:, :-1] = xp.einsum("slkj,slk->slj", D, Cn[:, 1:])
        elif khop:
            Dh, Doh, Lh = (Dh + [D])[-(2 * KH):], (Doh + [Do])[-(2 * KH):], (Lh + [L])[-(2 * KH):]
            new = []
            for h in range(1, KH + 1):
                bh = xp.empty_like(back)
                lg = 2 * (h - 1)
                if KTR and h > 1:
                    if h == 2:   # update the single trace once per step
                        lmb = float(E("TOY_KLAM", 0.75))
                        ktr[0] = D.copy() if ktr[0] is None else lmb * ktr[0] + (1 - lmb) * D
                    Dl = ktr[0]
                else:
                    Dl = Dh[max(0, len(Dh) - 1 - lg)]
                Dol, Ll = Doh[max(0, len(Doh) - 1 - lg)], Lh[max(0, len(Lh) - 1 - lg)]
                bh[:, -1] = xp.einsum("skj,sk->sj", Dol, Ll)
                bh[:, :-1] = xp.einsum("slkj,slk->slj", Dl, Cn[:, 1:] if h == 1 else bkh[h - 2][:, 1:])
                new.append(bh)
            bkh = new
            bk = bkh[0] if kmix else bkh[KH - 1]
            Lt = Lh[max(0, len(Lh) - 1 - 2 * (KT - 1))]
            tgt = bkh[KT - 1]
            pred = xp.einsum("ljm,sm->slj", B, Lt)
            upd = ((tgt - pred)[..., None] * Lt[:, None, None, :]) / ((Lt ** 2).sum(-1)[:, None, None, None] + 1e-6)
            B += ETA * upd.mean(0)
        elif anc:
            Dhist = (Dhist + [D])[-(2 * DEPTH):]
            if (method.startswith("anc") and method.endswith("c")) or method == "pancc":
                if Tcas is None:
                    Tcas = [D.copy() for _ in range(KCAS)]
                Tcas[0] = lamk * Tcas[0] + (1 - lamk) * D
                for q in range(1, KCAS):
                    Tcas[q] = lamk * Tcas[q] + (1 - lamk) * Tcas[q - 1]
                Dd = Tcas[-1]
            else:
                Dd = xp.zeros_like(D)
                for u in np.unique(synlag_x[:-1]):
                    mk = xp.asarray(synlag_x[:-1] == u, dtype=f32)[None]
                    Dd += mk * Dhist[max(0, len(Dhist) - 1 - min(int(u), BUF))]
            # anchors' targets: same step (as src); live targets: last step's Back
            Cup = Cn[:, 1:]
            bk[:, :-1] = xp.einsum("slkj,slk->slj", Dd, Cup)
        elif method == "livex":
            Dhist = (Dhist + [D])[-(2 * DEPTH):]
            Dd = xp.stack([Dhist[max(0, len(Dhist) - 1 - min(2 * int(hops[l]), BUF))][:, l] for l in range(DEPTH - 1)], 1)
            bk[:, :-1] = xp.einsum("slkj,slk->slj", Dd, Cn[:, 1:])
        elif method.startswith("livecas"):
            if Tcas is None:
                Tcas = [D.copy() for _ in range(KCAS)]
            Tcas[0] = lamk * Tcas[0] + (1 - lamk) * D
            for q in range(1, KCAS):
                Tcas[q] = lamk * Tcas[q] + (1 - lamk) * Tcas[q - 1]
            bk[:, :-1] = xp.einsum("slkj,slk->slj", Tcas[-1], Cn[:, 1:])
        elif method == "livectr":
            if Dbar is None:
                Dbar = D.mean(0, keepdims=True); Tc = xp.zeros_like(D)
            Dbar = 0.999 * Dbar + 0.001 * D.mean(0, keepdims=True)   # per synapse, shared over the streams
            Tc = lcx * Tc + (1 - lcx) * (D - Dbar)
            bk[:, :-1] = xp.einsum("slkj,slk->slj", Dbar + Tc / kdx, Cn[:, 1:])
        elif method == "livedx":
            T1 = D if T1 is None else l1x * T1 + D
            T2 = D if T2 is None else l2x * T2 + D
            bk[:, :-1] = xp.einsum("slkj,slk->slj", (T1 - T2) / areax, Cn[:, 1:])
        elif method == "livetag":
            Ttag = D if Ttag is None else lam * Ttag + (1 - lam) * D
            bk[:, :-1] = xp.einsum("slkj,slk->slj", Ttag, Cn[:, 1:])
        else:
            # scale-free send (user 2026-12-12, local to the neuron): TOY_CSEND rms:tau (C / running RMS of its own C),
            # abs:tau (C / running mean |C|), sign (sign C); default the raw C
            cs = E("TOY_CSEND", "")
            Csd = Cn
            if cs:
                kind, _, tau = cs.partition(":")
                if kind == "sign":
                    Csd = xp.sign(Cn)
                elif kind == "var":   # undo the regression shrink only: C sqrt(<Back^2> / <C^2>), both the neuron's own
                    dd = float(np.exp(-1.0 / float(tau)))
                    if Cst is None:
                        Cst = [xp.zeros_like(Cn), xp.zeros_like(Cn)]
                    Cst[0] = dd * Cst[0] + (1 - dd) * Cn * Cn
                    Cst[1] = dd * Cst[1] + (1 - dd) * back * back
                    Csd = Cn * xp.sqrt(Cst[1] / (Cst[0] + 1e-30))
                else:
                    dd = float(np.exp(-1.0 / float(tau)))
                    if Cst is None:
                        Cst = xp.zeros_like(Cn)
                    Cst = dd * Cst + (1 - dd) * (Cn * Cn if kind == "rms" else xp.abs(Cn))
                    den = xp.sqrt(Cst) if kind == "rms" else Cst
                    Csd = Cn / (den + 1e-30)
            bk[:, :-1] = xp.einsum("slkj,slk->slj", D * same if masked else D, Csd[:, 1:])
        if khop:
            pass
        elif anc:   # anchors' B: NLMS on their Back against the L their Back is about (lagged)
            Llag = xp.stack(Lhist)[xp.asarray(np.maximum(0, len(Lhist) - 1 - lagl))].transpose(2, 0, 1, 3)
            # Llag: (S, D, N, M) - the L each neuron's Back is about
            pred = (B[None] * Llag).sum(-1)
            upd = ((bk - pred)[..., None] * Llag) / ((Llag ** 2).sum(-1, keepdims=True) + 1e-6)
            B += ETA * (upd.mean(0) * ancx[0][..., None])
        elif method not in ("live", "speclive", "livex", "livetag", "livedx", "livectr") and not method.startswith("livecas"):
            pred = (B[None] * reg).sum(-1)
            if method == "relayk" and E("TOY_IV"):
                upd = ((bk - pred)[..., None] * reg_iv) / ((reg * reg_iv).sum(-1, keepdims=True) + 1e-6)
            else:
                upd = ((bk - pred)[..., None] * reg) / ((reg ** 2).sum(-1, keepdims=True) + 1e-6)
            B += ETA * upd.mean(0)
        C, back = Cn, bk
        if E("TOY_CSTAT") and method == "relaybern" and t in (STEPS // 4, STEPS - 1):   # carrier tails per layer
            cc_ = xp.asnumpy(car1) if xp is not np else car1
            row = []
            for l in range(DEPTH - 1, -1, -2):
                v = cc_[:, l].ravel(); p2 = np.sort(v ** 2)[::-1]
                row.append(f"{DEPTH - 1 - l}b: rms {np.sqrt(p2.mean()):.3g} kurt {np.mean(v ** 4) / np.mean(v ** 2) ** 2:.1f} "
                           f"top1% {p2[:max(1, len(p2) // 100)].sum() / p2.sum():.2f}")
            print(f"  t {t} carriers: " + " | ".join(row), flush=True)
        if t >= T0:
            i = t - T0
            rec_a[i], rec_z[i], rec_x[i], rec_ao[i], rec_L[i], rec_bk[i] = a, z, x, ao, L, (
                bk1 if (method == "alpha" and E("TOY_ALPHA_TGT")) else bk)
            if khop and kmix:
                for q in range(KH):
                    rec_bkh[q, i] = bkh[q]
        pz = sig(a / NOISE)
        z_old = z
        z = (rs.random_sample((S, DEPTH, N)) < pz).astype(f32)
        if DHAT.lstrip("x").startswith("m"):   # "mlearn" / "mlearnsign" (2026-12-17): regress k's own pre-noise MARGIN
            # (minus its running mean) on j's noise residual z_j - p_j: the margin holds w z_j exactly, no spike noise
            xx = xp.broadcast_to((z_old - pz_prev)[:, :-1, None, :], (S, DEPTH - 1, N, N))
            err = (a[:, 1:] - abar[None])[..., None] - Bh[None] * xx
            bx2 = 0.999 * bx2 + 0.001 * (xx * xx).mean(0)
            Bh += ETA_B * (err * xx).mean(0) / (bx2 + 1e-6) * msk
            abar = 0.999 * abar + 0.001 * a[:, 1:].mean(0)
        if DHAT.lstrip("x") in ("learn", "learnsign"):
            xx = psi_cur[..., None] * (z_old - pz_prev)[:, :-1, None, :]          # (S, DEPTH - 1, k, j)
            err = (z[:, 1:] - zbar[None, 1:])[..., None] - Bh[None] * xx
            bx2 = 0.999 * bx2 + 0.001 * (xx * xx).mean(0)
            Bh += ETA_B * (err * xx).mean(0) / (bx2 + 1e-6) * msk
            zbar = 0.999 * zbar + 0.001 * z.mean(0)
        pz_prev = pz
        if IP_TARGET > 0:
            b[:-1] += IP_ETA * NOISE * (IP_TARGET - pz[:, 1:].mean(0))
        if TASK != "teach":
            L = RHO * L + np.sqrt(1 - RHO ** 2) * rs.standard_normal((S, M)).astype(f32)
    # exact credit backward; gradients accumulate psi (x) pre of record i - 1 with credit of record i
    h = S // 2
    Ge = xp.zeros((DEPTH, N, N), f32)
    be = xp.zeros((DEPTH, N), f32); bx = [xp.zeros((DEPTH, N), f32), xp.zeros((DEPTH, N), f32)]
    Gx = [xp.zeros((DEPTH, N, N), f32), xp.zeros((DEPTH, N, N), f32)]
    num = xp.zeros(DEPTH, f32); se = xp.zeros(DEPTH, f32); sx = xp.zeros(DEPTH, f32)
    gn = xp.zeros((S, DEPTH, N), f32)
    gmn = xp.zeros((S, DEPTH, N, M), f32)              # exact credit per source
    bo_ = [xp.zeros((DEPTH, N), f32), xp.zeros((DEPTH, N), f32)]
    F = xp.zeros((S, DEPTH, N), f32)   # sum_i' >= i ELAM^(i' - i) Back(i'): the eligibility trace, reversed
    hh = np.maximum(2.0 * hops, 1.0)
    elx = xp.asarray(np.where(hops == 0, ELAM, np.maximum(ELAM, hh / (hh + 1.0))), dtype=f32)[None, :, None]
    aa = np.log(2.0) / hh
    b1, b2 = np.exp(-aa), np.exp(-2 * aa)
    b1x, b2x = [xp.asarray(v, dtype=f32)[None, :, None] for v in (b1, b2)]
    bax = xp.asarray(1 / (1 - b1) - 1 / (1 - b2), dtype=f32)[None, :, None]
    topm = xp.asarray(hops == 0)[None, :, None]
    F1 = xp.zeros_like(F); F2 = xp.zeros_like(F)
    for i in range(TR - 1, 0, -1):
        a, z = rec_a[i], rec_z[i].astype(f32)
        zl = z[:, :-1, None, :]
        D = sig((a[:, 1:, :, None] + W[None, :-1] * (1 - zl)) / NOISE) - sig((a[:, 1:, :, None] - W[None, :-1] * zl) / NOISE)
        ao = rec_ao[i]
        Do = sig((ao[:, :, None] + Wo[None] * (1 - z[:, -1, None, :])) / NOISE) \
            - sig((ao[:, :, None] - Wo[None] * z[:, -1, None, :]) / NOISE)
        g = xp.empty_like(gn)
        g[:, -1] = xp.einsum("skj,sk->sj", Do, rec_L[i])
        g[:, :-1] = xp.einsum("slkj,slk->slj", D, gn[:, 1:])
        gn = g
        gm = xp.empty_like(gmn)
        gm[:, -1] = xp.einsum("skj,sk->sjk", Do, rec_L[i])
        gm[:, :-1] = xp.einsum("slkj,slkm->sljm", D, gmn[:, 1:])
        gmn = gm
        Gbar_acc = gm.sum(0) if i == TR - 1 else Gbar_acc + gm.sum(0)    # TOY_CRANK: time-averaged credit rows
        go = xp.take_along_axis(gm, spx[None, :, :, None], 3)[..., 0]           # credit from the neuron's own source
        if lagged:   # the live signal at layer l is about spikes 2 h_l steps older: align it to the record it credits
            if anc:   # per neuron
                idx = np.minimum(i + lagl, TR - 1)
                e = rec_bk[xp.asarray(idx), :, xp.asarray(np.arange(DEPTH))[:, None], xp.asarray(np.arange(N))[None, :]]
                e = xp.moveaxis(e, -1, 0) * xp.asarray((i + lagl) < TR, dtype=f32)[None]
            elif khop and kmix:
                e = xp.zeros((S, DEPTH, N), f32)
                for q in range(KH):
                    if i + 2 * q < TR:
                        e += wmix[q] * rec_bkh[q, i + 2 * q]
            elif khop:
                lg = np.full(DEPTH, 2 * (KH - 1))
                e = xp.stack([rec_bk[i + int(lg[l]), :, l] if i + lg[l] < TR else xp.zeros((S, N), f32)
                              for l in range(DEPTH)], 1)
            else:
                lg = 2 * hops
                e = xp.stack([rec_bk[i + int(lg[l]), :, l] if i + lg[l] < TR else xp.zeros((S, N), f32)
                              for l in range(DEPTH)], 1)
        else:
            e = rec_bk[i]
        num += (e * g).sum((0, 2)); se += (e * e).sum((0, 2)); sx += (g * g).sum((0, 2))
        ap = rec_a[i - 1]
        pz = sig(ap / NOISE)
        psi = pz * (1 - pz) / NOISE
        zp = rec_z[i - 1].astype(f32)
        pre = xp.concatenate([rec_x[i - 1].astype(f32)[:, None], zp[:, :-1]], 1)   # (S, DEPTH, N)
        emode = E("TOY_ELAM_MODE", "")   # user 2026-12-11: eligibility matched to the credit's delay (2 h steps at h hops)
        if emode == "depth":
            F = e + elx * F
        elif emode == "band":
            F1 = e + b1x * F1; F2 = e + b2x * F2
            F = xp.where(topm, e + ELAM * F, (F1 - F2) / bax)
        else:
            F = e + ELAM * F
        Ge += xp.einsum("slk,slj->lkj", F * psi, pre)
        be += (F * psi).sum(0); bx[0] += (g * psi)[:h].sum(0); bx[1] += (g * psi)[h:].sum(0)
        bo_[0] += (go * psi)[:h].sum(0); bo_[1] += (go * psi)[h:].sum(0)
        Gx[0] += xp.einsum("slk,slj->lkj", (g * psi)[:h], pre[:h])
        Gx[1] += xp.einsum("slk,slj->lkj", (g * psi)[h:], pre[h:])

    if E("TOY_CRANK") and gen and method in ("relay1", "relayk"):
        # 2026-12-14 (user: why is one positive channel enough?): rank of the TRUE mean credit rows in pool space, and
        # how much of each neuron's row its R linked relay carriers can reach (positive vs signed, ungated maps)
        tonp = (lambda v: xp.asnumpy(v)) if xp is not np else (lambda v: v)
        npool = NPOOL if NPOOL else M
        pom = np.zeros((M, npool)); pom[np.arange(M), np.arange(M) * npool // M] = 1.0
        H = tonp(Gbar_acc) @ pom                                         # (DEPTH, N, npool) mean credit per pool
        ui = tonp(uidx) if method == "relay1" else tonp(uidxk)[:, :, 0]   # channel 0's links
        sg = np.random.default_rng(seed + 991).choice([-1.0, 1.0], ui.shape)
        for nm, wl in (("pos", np.ones(ui.shape)), ("sgn", sg)):
            Q = [None] * DEPTH
            reach = np.zeros(DEPTH)
            for l in range(DEPTH - 1, -1, -1):
                rows = np.zeros((N, ui.shape[-1], npool))
                for j in range(N):
                    for r, u in enumerate(ui[l, j]):
                        rows[j, r] = pom[u] if u < M else Q[(u - M) // N][(u - M) % N]
                Q[l] = (wl[l][..., None] * rows).sum(1) / np.sqrt(ui.shape[-1])
                cs = []
                for j in range(N):
                    X, hv = rows[j], H[l, j]
                    G = X @ X.T
                    c = np.linalg.solve(G + 1e-3 * np.trace(G) / len(G) * np.eye(len(G)), X @ hv)
                    pr = X.T @ c
                    cs.append(pr @ hv / (np.linalg.norm(pr) * np.linalg.norm(hv) + 1e-12))
                reach[l] = np.mean(cs)
            if nm == "pos":
                piv = Q
            print(f"    seed {seed} reach_{nm} " + " ".join(f"{reach[l]:+.2f}" for l in CRANK_SHOW), flush=True)
        sv = [np.linalg.svd(H[l], compute_uv=True) for l in range(DEPTH)]
        pr_raw = [(s_[1] ** 2).sum() ** 2 / ((s_[1] ** 4).sum() + 1e-30) for s_ in sv]
        top = [s_[1][0] ** 2 / ((s_[1] ** 2).sum() + 1e-30) for s_ in sv]
        cpi = [abs(sv[l][2][0] @ piv[l].mean(0)) / (np.linalg.norm(piv[l].mean(0)) + 1e-12) for l in range(DEPTH)]
        print(f"    seed {seed} credit PR  " + " ".join(f"{pr_raw[l]:5.2f}" for l in CRANK_SHOW)
              + " | top share " + " ".join(f"{top[l]:.2f}" for l in CRANK_SHOW)
              + " | cos(top dir, pos mean) " + " ".join(f"{cpi[l]:.2f}" for l in CRANK_SHOW), flush=True)
    if anc and E("TOY_DBG"):
        print(method, "anchors/layer", is_anc_n.sum(1), "lag", lagl.mean(1).round(1), "|B| anchors",
              float(xp.abs(B).sum() / max(1, is_anc_n.sum())), "Cn std/layer", xp.asnumpy(C.std((0, 2))).round(3))
    if DHAT.lstrip("x").lstrip("m") in ("learn", "learnsign"):
        bw = [float(xp.corrcoef(Bh[l][msk[l] > 0].ravel(), W[l][msk[l] > 0].ravel())[0, 1]) for l in range(DEPTH - 1)]
        print(f"    seed {seed} corr(Bh, W) per layer: " + " ".join(f"{v:+.2f}" for v in bw), flush=True)
    def cos(u, v):
        return (u * v).sum((1, 2)) / (xp.sqrt((u * u).sum((1, 2)) * (v * v).sum((1, 2))) + 1e-12)
    Gxa = Gx[0] + Gx[1]

    def cosb(u, v):
        return (u * v).sum(1) / (xp.sqrt((u * u).sum(1) * (v * v).sum(1)) + 1e-12)
    out = np.stack([xp.asnumpy(v) if xp is not np else v for v in
                    (num / xp.sqrt(se * sx + 1e-12), cos(Ge, Gxa), cos(Gx[0], Gx[1]), rec_z.mean((0, 1, 3), dtype=f32), cosb(be, bx[0] + bx[1]), cosb(bx[0], bx[1]),
                     cosb(be, bo_[0] + bo_[1]), cosb(bo_[0], bo_[1]), cosb(bo_[0] + bo_[1], bx[0] + bx[1]),
                     xp.sqrt(rec_bk.astype(f32) ** 2).mean((0, 1, 3)), xp.sqrt(se / (sx + 1e-12)))], 1)
    return out    # (DEPTH, 3): layer 0 = first hidden (deepest from the outputs)


if __name__ == "__main__":
    methods = (sys.argv[1] if len(sys.argv) > 1 else "src,relaymix,live").split(",")
    print(f"chain toy [{xp.__name__}] WIRE {WIRE} DEPTH {DEPTH} N {N} M {M} S {S} steps {STEPS} RHO {RHO} "
          f"seeds {SEEDS} R {R} NCAR {NCAR}", flush=True)
    show = sorted(set(DEPTH - 1 - k for k in (0, 1, 2, 4, 8, 16, 32, 64, 128) if k < DEPTH))
    print("layers below the top:  " + "  ".join(f"{DEPTH - 1 - l:>4d}" for l in show))
    for m in methods:
        t0 = time.time()
        allr = np.array([run(m, s) for s in range(SEEDS)])
        rs = allr.mean(0)
        se = allr.std(0, ddof=1) / np.sqrt(SEEDS) if SEEDS > 1 else 0 * rs
        for k, name in enumerate(("corr", "gradcos", "ceiling", "rate", "biascos", "biasceil",
                                     "ownbcos", "ownceil", "own~full", "|Back|", "|Bk|/|g|")):
            if k in (2, 3, 5, 7, 8) and m != methods[0]:
                continue
            print(f"{m:8s} {name:8s}  " + "  ".join(f"{rs[l, k]:+.2f}" + (f"±{se[l, k]:.2f}" if name == "biascos" else "")
                                                     for l in show), flush=True)
        print(f"         ({time.time() - t0:.0f}s)", flush=True)
