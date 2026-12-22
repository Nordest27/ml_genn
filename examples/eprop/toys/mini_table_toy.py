"""Minimal feasibility toy (user 2026-12-21): learn the feedback pathway, then learn the task through it with a KNOWN
(situation code, action) table as the output's learning signal. Small rate network, runs in seconds.

Task (selection): a candidate type c (4 binary features, 16 types, drawn per batch element per step); input = feature
units (M per feature) + noise. Good iff features 0 and 1 are present (a conjunction). FLIP=1: the fixed readout's sign
flips when feature 3 is present (the network's sensitivity to its hidden units then changes sign with the situation,
like the flipped-readout task) - without FLIP the sensitivity barely depends on the situation.
Network: L layers of n units, x_l = act(W_l x_{l-1}) + sigma xi (noisy activity = exploration); logit = s(c) wo . x_L,
p = sigmoid(logit), action a ~ Bernoulli(p) (1 = commit). Readout fixed; hidden weights learn.
Table: Q(c, commit) = +1 good / -1 bad, Q(c, skip) = 0. Carrier L = (Q(c, a) - p Q(c, 1)) (a - p).

Credit: Back_L = s(c) wo L (exact top hop); Back_l = sum_k W_{l+1,kj} act'(u_{l+1,k}) C_{l+1,k} (exact one hop through
the neighbours' PREDICTIONS C); C_l = (B_l + U_l code(c)) L learned by synapse-local LMS on Back_l - C_l (each link
normalised by its own carrier power). Hidden update dW_l = lr (Back_l act'(u_l)) x_{l-1}^T.
Arms: frozen | plain (U = 0) | code (shared random sparse code, K units, 2 active) | onehot (one-hot type = oracle
per-situation links) | bp (exact backprop credit).
Modes: joint (links and weights together) | two (PH1 steps links only, then links frozen); PH1_CAR: table | reward
(TD error of the one-step task: noisy reward - running baseline) | random.
Usage: python mini_table_toy.py ; env MT_L MT_N MT_STEPS MT_FLIP MT_ACT(tanh/relu) MT_PLASTIC(all/low) MT_SEEDS
"""
import os
from multiprocessing import Pool

import numpy as np

E = os.environ.get
L = int(E("MT_L", 4)); N = int(E("MT_N", 32)); STEPS = int(E("MT_STEPS", 6000)); FLIP = E("MT_FLIP", "1") == "1"
ACT = E("MT_ACT", "tanh"); PLASTIC = E("MT_PLASTIC", "low"); SEEDS = int(E("MT_SEEDS", 3)); PH1 = int(E("MT_PH1", 3000))
B = int(E("MT_B", 64)); MF = 4; SIG = 0.3; LR = float(E("MT_LR", 0.02)); ETA_B = 0.05 * float(E("MT_ETA_SCALE", 1)); ETA_U = 0.2 * float(E("MT_ETA_SCALE", 1))
K = int(E("MT_K", 8)); KACT = int(E("MT_KACT", 2))
DAYDREAM = E("MT_DAYDREAM", "") == "1"
DD2 = E("MT_DD2", "") == "1"
REINST = int(E("MT_REINST", 0)); RETA = float(E("MT_RETA", 0.5))   # internal reinstatement at hidden layer REINST                 # replay steps use the second input channel (current input stays on main)
REPLAY_SET = E("MT_REPLAY_SET", "seen")      # buffer: prioritised store of events (MT_BUF entries, MT_BUF_PRIO)
BAD = E("MT_BAD", ""); BAD_NOISE = float(E("MT_BAD_NOISE", 3.0)); BAD_UNTIL = int(E("MT_BAD_UNTIL", 12000))
BAD_SET = np.isin(np.arange(16), [1, 6, 9, 14])   # handicapped-teacher types: 2 common (1, 6) + 2 rare (9, 14)
CODEBUF = REPLAY_SET == "codebuf"   # stores the teacher's codes; replay via MT_REINST (needs it), priority refreshed
BUF = int(E("MT_BUF", 64)); BUF_PRIO = E("MT_BUF_PRIO", "surprise"); BUF_DECAY = float(E("MT_BUF_DECAY", 0.999))      # seen: uniform over seen types | rare: hard-coded interesting events
TEACH_RARE = int(E("MT_TEACH_RARE", 0))      # extra rare batches per real step for the teacher only
REPLAY = int(E("MT_REPLAY", 0)); RARE_W = float(E("MT_RARE_W", 1.0))   # rare types: feature 3 present, weight RARE_W
RARE_SET = (np.arange(16) & 8) > 0
PTYPE = np.where(RARE_SET, RARE_W, 1.0); PTYPE = PTYPE / PTYPE.sum()
KX = int(E("MT_KX", 256)); KXA = int(E("MT_KXA", 16))   # rfx teacher: expansion size / active units
CRITIC = E("MT_CRITIC", "table"); CCODE = E("MT_CCODE", "onehot"); CETA = float(E("MT_CETA", 0.05))
RNOISE = float(E("MT_RNOISE", 0.5))   # critic: table (known) | lin (delta rule on the code) | mlp (backprop on the input)
PH2_SCALE = float(E("MT_PH2_SCALE", 0.0)); THR = float(E("MT_THR", 0.8))
PRED = E("MT_PRED", ""); ETA_P = float(E("MT_ETA_P", 0.05))   # user 2026-12-21: per-neuron learned credit: each hidden
# neuron predicts its own credit delta_j = back_j act'(u_j) from its presynaptic activity (pre: P_j = V_j . x_{l-1} + c_j, synapse-
# local LMS) and learns from the prediction, dW = P_j x_{l-1}; "pre_bias": only the bias c_j (the neuron's mean credit)
XHAT = E("MT_XHAT", ""); ETA_X = float(E("MT_ETA_X", 0.02))   # user 2026-12-22: use the part of the presyn activity
# PREDICTABLE from the arriving learning signal: sig = per-synapse x_hat_ji = a_ji delta_j + b_ji (LMS, a normalised by
# the synapse's own running power of delta_j); code = x_hat_i = A_i . teacher code (rfx code of the event); dW = delta x_hat
XMASK = [int(z) for z in E("MT_XMASK", "").split(",") if z]   # features hidden from the code used for x_hat (degraded code)
DREAM = int(E("MT_DREAM", 0)); DREAM_SRC = E("MT_DREAM_SRC", "uniform")   # user 2026-12-22: generative (dream) steps
# per real step: a situation is imagined (uniform: feature bits drawn uniformly - every situation equally often; seen:
# the real input distribution), the teacher gives its code, every layer's input = x_hat_l(code) (A_l learned on real
# steps, delta rule), readout + credit (links) + teacher value from the code; dW = delta x_hat; links/teacher do not learn
LAG = int(E("MT_LAG", 0))   # the learning signal (delta, computed at the event) reaches the synapses LAG steps later, with
# the teacher's code of its event; the presyn factor then is: XHAT "" = the CURRENT activity | code = A . code (predicted
# from the arriving code) | oracle = the stored activity of the event
BKEY = E("MT_BKEY", "pre"); TCW = float(E("MT_TCW", 1.0))   # bucket key: pre (presyn) | pretc (presyn + teacher code x TCW) | tc
KB = int(E("MT_KB", 8)); ETA_PB = float(E("MT_ETA_PB", 0.05))   # arm bucket (user 2026-12-22): each neuron's own
# situation code = KB prototypes of its presynaptic activity (competitive learning, distance weighted by |w_ji|: the
# neuron's own view), its links indexed by its current bucket: C_j = (B_j + U_j[b_j]) L
TASK = E("MT_TASK", "conj"); FLIPRULE = E("MT_FLIPRULE", "f3")   # harder: MT_TASK parity3, MT_FLIPRULE xor23   # random sparse code: K units, KACT active per type
# MT_ARMS: comma list of joint arms to run (default all); arm "feat": code = the 4 feature bits (structured, 4 units)


def act(u):
    return np.tanh(u) if ACT == "tanh" else np.maximum(u, 0.0)


PIPE = E("MT_PIPE", "") == "1"; HOLD = float(E("MT_HOLD", 1)); TTAU = float(E("MT_TTAU", 1))   # time (user 2026-12-22):
# PIPE: credit moves one layer per step (Back_l(t) from layer l+1's predictions/slopes at t-1; bp likewise), the carrier is
# broadcast at once; each stream keeps its situation, switching with prob 1/HOLD per step; TTAU: teacher code smoothing
ALIGN = E("MT_ALIGN", "") == "1"   # with PIPE: the device's timing - each link regresses the arriving Back(t) on its OWN
# previous prediction (previous code and carrier, the same carrier the neighbours' C(t-1) used); the update pairs Back(t)
# with the previous step's activity (the top hop stays current)
LTAU = float(E("MT_LTAU", 1))   # the links regress on a slow per-stream trace of the carrier (EMA, LTAU steps)
SQTOP = E("MT_SQTOP", "") == "1"   # the TOP hidden layer has a square activation (0.5 u^2 - 0.5): its slope u changes sign
# with the situation, so the credit's situation dependence comes from a hidden state, not the readout (use with MT_FLIP 0)


def act_l(u, l):
    return 0.5 * u * u - 0.5 if (SQTOP and l == L - 1) else act(u)


def dact_l(u, l):
    return u if (SQTOP and l == L - 1) else dact(u)


def dact(u):
    return 1.0 - np.tanh(u) ** 2 if ACT == "tanh" else (u > 0).astype(float)


def run(args):
    seed, arm, mode, car = args
    rng = np.random.default_rng(seed)
    D0 = 4 * MF
    W = [rng.standard_normal((N, D0 if l == 0 else N)) * (1.5 / np.sqrt(D0 if l == 0 else N)) for l in range(L)]
    bias = [rng.standard_normal(N) * 0.3 for _ in range(L)]
    wo = rng.standard_normal(N) / np.sqrt(N) * 3.0
    codes = {"code": np.array([np.isin(np.arange(K), rng.choice(K, KACT, replace=False)).astype(float) for _ in range(16)]),
             "onehot": np.eye(16), "feat": ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(float)}
    code_tab = codes.get(arm)
    nk = code_tab.shape[1] if code_tab is not None else 0
    KS = int(E("MT_KS", 32)); KSA = int(E("MT_KSA", 2)); SGAM = float(E("MT_SGAM", 1.0))
    if arm == "scode":   # user 2026-12-22: state codes as their OWN sparse signal: every neuron (and the output) emits
        nk = KS          # sign(u_j) R_j (fixed sparse random vector in a shared KS-dim code space) and relays what it
        # received; received code rc_i = sum_k |W_ki| (emission_k + SGAM relayed_k) / N - the links' situation code
        Rs = [np.array([np.isin(np.arange(KS), rng.choice(KS, KSA, replace=False)).astype(float) for _ in range(N)])
              for _ in range(L)]
        Rout = np.isin(np.arange(KS), rng.choice(KS, KSA, replace=False)).astype(float)
    KT = int(E("MT_KT", 32)); KTA = int(E("MT_KTA", 4)); ETA_T = float(E("MT_ETA_T", 0.01)); TDEC = float(E("MT_TDEC", 1e-3))
    TLEARN = E("MT_TLEARN", "1") == "1"
    TUNSUP = E("MT_TUNSUP", "0") == "1"   # decoder learns an unsupervised coarse code (no residual sent back)
    TPUB = float(E("MT_TPUB", 0.0))   # user 2026-12-22: the state decoder PUBLISHES its objective like an output: each code
    # unit's importance imp_q is its carrier; hidden neuron j (a direct input of the decoder) gets the one-hop credit
    # TPUB sum_q imp_q Wt[q, j] (1 - tanh(u_j)^2) (soft state tanh(u) for the gradient), added to its task credit
    if arm == "tsel":   # user 2026-12-22: a TEACHER that learns which network states matter and broadcasts their code:
        nk = KT         # input = sign(u) of every hidden neuron + the output's state; code = top-KTA of Wt z; Wt learns
        # (TLEARN 1) from each code unit's importance imp_q = sum_l sum_j (Back - C)_lj U_l[j, q] (the links' residual the
        # unit would explain), dWt = ETA_T (imp z - TDEC Wt); TLEARN 0 = fixed random projection
        Wt = rng.standard_normal((KT, L * N + 1)) / np.sqrt(L * N + 1)
    TFEAT = int(E("MT_TFEAT", 0))   # sparse generalisation: each hidden neuron reads only TFEAT random sparse features of
    # the decoder's code, F_lj = code . R_lj (R_lj: +-1 on ~20% of the code units, / sqrt(#)); its links C_j = (B_j +
    # u_lj . F_lj) L; the decoder's importance imp_q = sum_lj e_lj u_lj . R_lj[:, q] (one sum per neuron and feature)
    DREAD = E("MT_DREAD", "")   # no decoder (user 2026-12-22): each neuron's TFEAT features read DK random units of the
    # network state zt directly (signed, / sqrt(DK)); "lin": the sum itself; "thr": binary, a homeostatic threshold per
    # feature (target rate DRATE) - the fixed decoder's nonlinearity and sparsity without the shared population
    DK = int(E("MT_DK", 16)); DRATE = float(E("MT_DRATE", 0.125))
    # "post" (user 2026-12-22): activity features coupling a neuron to its own activity AND its post neighbours':
    # f0 = own activity x_j, f1 = sum_k w_kj x_k / sqrt N (its targets' activity through its own outgoing weights),
    # f2 = sum_k |w_kj| x_k / sqrt N (top layer: the output's logit times wo_j / |wo_j|); "own": f0 only;
    # "postonly": f1, f2
    # "all" adds the PRE neighbours: f3 = sum_m w_jm x_m / sqrt(fan) (signed input), f4 = sum_m |w_jm| x_m / sqrt(fan);
    # "pre": f3, f4 only
    PFS = {"post": (0, 1, 2), "own": (0,), "postonly": (1, 2), "all": (0, 1, 2, 3, 4), "pre": (3, 4)}.get(DREAD)
    # "pair" / "pairg" (user 2026-12-22: a general nonlinear conditioning): TFEAT fixed random dendritic branches per
    # neuron, each the coincidence (product) of two signals of zt = [sign(pre-activations of all layers), s]; "pair":
    # both from its neighbours (layers l-1, l, l+1; the top layer's post is the output, s), "pairg": anywhere
    PAIR = DREAD in ("pair", "pairg")
    NOS = E("MT_ZNOS", "0") == "1"
    # "prop" (user 2026-12-22): a propagated state on its own channels. Every neuron is a source: per channel c,
    # S_jc = tanh(a_jc dev(x_j) + PBETA * F_jc), F_jc = sum over its neighbours (layer below / own layer / layer above,
    # ~16 random signed reads each, / sqrt) of their S; PSW sweeps per step (the state settled while the situation
    # holds). The links condition on F (what the neuron receives). No output, no s, no learning in the state.
    PROP = DREAD == "prop"
    PBETA = float(E("MT_PBETA", 0.9)); PSW = int(E("MT_PSW", 4))
    if PROP:
        TFEAT = int(E("MT_TFEAT", 4)) or 4
    if PFS is not None:
        TFEAT = len(PFS)
    if arm == "tsel" and TFEAT:
        Rf = []
        D_ = (L * N + 1) if DREAD else KT
        for _ in range(L):
            m_ = ((rng.random((N, TFEAT, D_)) < (DK / D_ if DREAD else 0.2))
                  * rng.choice([-1.0, 1.0], (N, TFEAT, D_)))
            Rf.append(m_ / np.sqrt(np.maximum(1.0, (m_ != 0).sum(-1, keepdims=True))))
        dth = [np.zeros((N, TFEAT)) for _ in range(L)]
        if PROP:
            def sp_(n_out, n_in):
                m_ = (rng.random((TFEAT, n_out, n_in)) < min(1.0, 16.0 / n_in)) * rng.choice([-1.0, 1.0], (TFEAT, n_out, n_in))
                return m_ / np.sqrt(np.maximum(1.0, (m_ != 0).sum(-1, keepdims=True)))
            PSb = [sp_(N, D0 if l_ == 0 else N) for l_ in range(L)]   # from below (layer 0: the input)
            PSo = [sp_(N, N) for _ in range(L)]
            PSa = [sp_(N, N) if l_ < L - 1 else None for l_ in range(L)]
            Pin = [rng.choice([-1.0, 1.0], (TFEAT, N)) for _ in range(L)]
            xmean = [np.zeros(N) for _ in range(L)]

            def prop_state(xs_, upd=True):
                """F[l]: (B, N, TFEAT), the state each neuron receives."""
                Bn = xs_[0].shape[0]
                dev = []
                for l_ in range(L):
                    if upd:
                        xmean[l_] += 0.01 * (xs_[l_ + 1].mean(0) - xmean[l_])
                    dev.append(xs_[l_ + 1] - xmean[l_])
                S = [np.zeros((Bn, N, TFEAT)) for _ in range(L)]
                F = [np.zeros((Bn, N, TFEAT)) for _ in range(L)]
                xin = xs_[0] - xs_[0].mean(0, keepdims=True)
                for _ in range(PSW):
                    for l_ in range(L):
                        bl = (np.einsum("cni,bi->bnc", PSb[0], xin) if l_ == 0
                              else np.einsum("cni,bic->bnc", PSb[l_], S[l_ - 1]))
                        f_ = bl + np.einsum("cni,bic->bnc", PSo[l_], S[l_])
                        if PSa[l_] is not None:
                            f_ = f_ + np.einsum("cni,bic->bnc", PSa[l_], S[l_ + 1])
                        F[l_] = f_
                        S[l_] = np.tanh(Pin[l_].T[None] * dev[l_][:, :, None] + PBETA * f_)
                return F
        if PAIR:
            pa, pb = [], []
            for l_ in range(L):
                if DREAD == "pair":
                    pool = np.arange(max(0, l_ - 1) * N, min(L, l_ + 2) * N)
                    if l_ == L - 1:
                        pool = np.concatenate([pool, [L * N]])
                else:
                    pool = np.arange(L * N + 1)
                pa.append(rng.choice(pool, (N, TFEAT))); pb.append(rng.choice(pool, (N, TFEAT)))

        def pfeat(l, xs_, s_):
            x = xs_[l + 1]   # xs[0] is the input
            if l < L - 1:
                Wn = W[l + 1]; xn = xs_[l + 2]
                f1 = xn @ Wn / np.sqrt(N); f2 = xn @ np.abs(Wn) / np.sqrt(N)
            else:
                lg = (s_ * (x @ wo))[:, None]
                f1 = lg * wo[None]; f2 = lg * np.abs(wo)[None]
            xp = xs_[l]; fan_ = np.sqrt(xp.shape[1])
            fs = (x, f1, f2, xp @ W[l].T / fan_, xp @ np.abs(W[l]).T / fan_)
            return np.stack([fs[i] for i in PFS], -1)   # (B, N, TFEAT)

        def dfeat(F, l, adapt=False):
            if DREAD != "thr":
                return F
            z_ = (F > dth[l][None]).astype(float)
            if adapt:
                dth[l] += 0.01 * (z_.mean(0) - DRATE)
            return z_
        TBACK = E("MT_TBACK", "mirror")   # how the residual reaches the decoder: mirror = transposed feature wiring R;
        # rand = an independent fixed sparse random wiring Rb (same density) carrying e*u per feature; rande = Rb (N, KT)
        # carrying the neuron's residual e alone
        Rb = []
        for _ in range(L):
            shp = (N, TFEAT, KT) if TBACK == "rand" else (N, KT)
            m_ = (rng.random(shp) < 0.2) * rng.choice([-1.0, 1.0], shp)
            Rb.append(m_ / np.sqrt(np.maximum(1.0, (m_ != 0).sum(-1, keepdims=True))))
        uf = [np.zeros((N, TFEAT)) for _ in range(L)]
    if arm == "pkg":   # user 2026-12-22: update packages - vector links over components defined at the OUTPUT by its own
        nk = 2         # local state (here the readout's gain sign s): every neuron shares the components, no hidden code
    if arm == "tcode":   # the teacher's own representation is the shared code (rfx: sparse expansion; mlp: hidden)
        nk = KX if CRITIC in ("rfx", "grad") else 32
    ccode = (np.eye(16) if CCODE == "onehot" else
             np.array([np.isin(np.arange(K), rng.choice(K, KACT, replace=False)).astype(float) for _ in range(16)]))
    Wq = np.zeros((2, ccode.shape[1]))                                       # CRITIC lin: Q = Wq code
    Wq1 = rng.standard_normal((32, 4 * MF)) / np.sqrt(4 * MF); Wq2 = np.zeros((2, 32))   # CRITIC mlp (backprop)
    Wx = rng.standard_normal((KX, 4 * MF)); Wqx = np.zeros((2, KX))           # CRITIC rfx
    Wg = np.zeros(KX)   # CRITIC grad: output-indexed teacher G(code) ~ E[r (a - p) | code] (no action set)
    buf_code = np.zeros((BUF, KX)); buf_s = np.ones(BUF)   # MT_REPLAY_SET codebuf: stored teacher codes
    buf_c = np.zeros(BUF, int); buf_p = np.zeros(BUF); unit_cnt = np.zeros(KX); unit_var = np.zeros(KX)

    def reward(cc, aa, qq, tt):   # MT_BAD: a handicapped teacher on BAD_SET types (noisy, or inverted until BAD_UNTIL)
        rr = aa * qq + RNOISE * rng.standard_normal(len(cc))
        bad = BAD_SET[cc]
        if BAD == "noise":
            rr = rr + bad * BAD_NOISE * rng.standard_normal(len(cc))
        elif BAD == "flip" and tt < BAD_UNTIL:
            rr = np.where(bad, -aa * qq + RNOISE * rng.standard_normal(len(cc)), rr)
        return rr
   # MT_REPLAY_SET buffer
    Rk = np.zeros((N, KX))   # MT_REINST: teacher code -> layer activity
    W0r = W[0].copy()   # daydream channel weights (DD2), start equal to the main channel's
    Bl = [np.zeros(N) for _ in range(L)]
    Vp = [np.zeros((N, D0 if l == 0 else N)) for l in range(L)]; cp = [np.zeros(N) for _ in range(L)]   # MT_PRED
    Ul = [np.zeros((N, nk)) for _ in range(L)]
    Ax = [np.zeros((N, D0 if l == 0 else N)) for l in range(L)]; bx = [np.zeros_like(z) for z in Ax]
    Pd = [np.full(N, 1e-4) for _ in range(L)]                      # XHAT sig: per-synapse delta power (shared value)
    Ac = [np.zeros((D0 if l == 0 else N, KX)) for l in range(L)]    # XHAT code
    Ad = [np.zeros((D0 if l == 0 else N, KX)) for l in range(L + 1)]   # MT_DREAM: code -> layer-l input (l = L: top)
    lagq = []   # (dl per layer, x per layer, teacher code) of past events
    Pb = [None] * L; Ub = [np.zeros((N, KB)) for _ in range(L)]   # arm bucket: prototypes (N, KB, din), bucket links
    pw = 1.0
    base = 0.0
    plastic = [l < max(1, L // 2) if PLASTIC == "low" else (l >= L // 2 if PLASTIC == "high" else True) for l in range(L)]
    accs = []
    seen = np.zeros(16, bool)
    imp = None; c_hold = None; prev = None; old_prev = None; prev_bp_old = None; zt_ema = None; Lbar = None   # MT_PIPE state: previous step's back / predictions / pre-activations
    for t in range(STEPS):
        for rep in range(1 + REPLAY):   # MT_REPLAY extra steps per real step: a past type re-evoked uniformly over the
            real = rep == 0               # types seen so far, its input regenerated, the teacher's values as the signal
            if real:
                c_new = rng.choice(16, B, p=PTYPE)
                c = np.where(rng.random(B) < 1.0 / HOLD, c_new, c_hold) if (HOLD > 1 and t > 0) else c_new
                c_hold = c
                seen[np.unique(c)] = True
            else:
                if CODEBUF and buf_p.sum() > 0:   # general: replay a stored teacher CODE (no type, no input)
                    ridx = rng.choice(BUF, B, p=buf_p / buf_p.sum())
                    c = buf_c[ridx]       # (only for bookkeeping; the network never sees it)
                elif REPLAY_SET == "buffer" and buf_p.sum() > 0:   # prioritised replay from the stored events
                    c = buf_c[rng.choice(BUF, B, p=buf_p / buf_p.sum())]
                else:
                    c = rng.choice(np.nonzero(RARE_SET)[0] if REPLAY_SET == "rare" else np.nonzero(seen)[0], B)
            feat = ((c[:, None] >> np.arange(4)) & 1).astype(float)
            x0 = np.repeat(feat, MF, 1) + 0.1 * rng.standard_normal((B, D0))
            xr = None
            xev = None
            if REINST and not real:   # internal reinstatement: the network keeps the current input; the recalled
                xev, x0 = x0, x_now   # event reaches layer REINST through the learned code -> activity pathway
            if DD2 and not real:   # daydream channel: the replayed event enters a SECOND input channel (own weights);
                xr, x0 = x0, x_now  # the main channel keeps the current input
            if real:
                x_now = x0
            xt = xr if xr is not None else (xev if xev is not None else x0)   # the event whose value the teacher gives
            if REINST:
                ur_c = xt @ Wx.T
                rcode = (ur_c >= np.sort(ur_c, 1)[:, -KXA][:, None]).astype(float)   # the teacher's code of the event
                if CODEBUF and not real and buf_p.sum() > 0:
                    rcode = buf_code[ridx]
            if arm == "tcode":
                if CRITIC in ("rfx", "grad"):
                    ux_ = xt @ Wx.T
                    cv = (ux_ >= np.sort(ux_, 1)[:, -KXA][:, None]).astype(float)
                    if CODEBUF and not real and buf_p.sum() > 0:
                        cv = buf_code[ridx]
                else:
                    cv = np.tanh(xt @ Wq1.T)
            else:
                cv = code_tab[c] if code_tab is not None else None
            if TASK == "parity3":   # harder: good iff features 0, 1, 2 have odd parity
                good = ((feat[:, 0] + feat[:, 1] + feat[:, 2]) % 2) > 0
            else:
                good = (feat[:, 0] * feat[:, 1]) > 0
            fl = (feat[:, 2] != feat[:, 3]) if FLIPRULE == "xor23" else (feat[:, 3] > 0)   # xor23: not linear in the bits
            s = np.where(fl, -1.0, 1.0) if FLIP else np.ones(B)
            if CODEBUF and not real and buf_p.sum() > 0:
                s = buf_s[ridx]   # the stored event's readout sign (part of what the event was)
            if arm == "pkg":
                cv = np.stack([s > 0, s < 0], 1).astype(float)
            xs, us = [x0], []
            for l in range(L):
                u = xs[-1] @ W[l].T + bias[l] + (xr @ W0r.T if (l == 0 and xr is not None) else 0.0)
                us.append(u)
                xs.append(act_l(u, l) + SIG * rng.standard_normal((B, N)))
                if REINST and l + 1 == REINST:
                    if real:   # learn the reinstatement pathway: code -> this layer's real activity (delta rule)
                        Rk += RETA * (xs[-1] - rcode @ Rk.T).T @ rcode / KXA / B
                    else:      # replay: the layer's activity is the recalled one
                        xs[-1] = rcode @ Rk.T + SIG * rng.standard_normal((B, N))
            if arm == "tsel":
                zt = np.concatenate([np.sign(np.concatenate(us, 1)), (0.0 if NOS else 1.0) * s[:, None]], 1)    # (B, L N + 1)
                # NOS (MT_ZNOS 1, check 2026-12-22): s is the task's flip sign - the decoder reading it is handed the
                # situation; with NOS the code sees only the network's own activity
                if TTAU > 1:
                    zt_ema = zt if zt_ema is None else zt_ema + (zt - zt_ema) / TTAU
                    zt = zt_ema
                if DREAD:
                    cv = zt   # the raw state: each neuron's features read it directly
                else:
                    ut = zt @ Wt.T
                    cv = (ut >= np.sort(ut, 1)[:, -KTA][:, None]).astype(float)
                tc_now = cv
            logit = s * (xs[-1] @ wo)
            p = 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
            a = (rng.random(B) < p).astype(float)
            q1 = np.where(good, 1.0, -1.0)
            if real:
                accs.append(float(((p > 0.5) == good).mean()))
            phase1 = mode == "two" and t < PH1
            if phase1 and car == "reward":
                r = a * q1 + 0.5 * rng.standard_normal(B)
                Lc = (r - base) * (a - p)
                base += 0.01 * (r.mean() - base)
            elif phase1 and car == "random":
                Lc = rng.standard_normal(B)
            else:
                if CRITIC == "table":
                    Lc = (a * q1 - p * q1) * (a - p)
                elif CRITIC == "direct":   # user 2026-12-21: the reward-weighted output error itself (TdE x the output's
                    r = reward(c, a, q1, t)   # own deviation) as the carrier/source - no regression on a code
                    Lc = r * (a - p)
                elif CRITIC == "grad":   # user 2026-12-21: teacher indexed by OUTPUT unit, not by action: a slow linear
                    ux = xt @ Wx.T       # map from its sparse code to the output's expected reward gradient, regressed on
                    hx = (ux >= np.sort(ux, 1)[:, -KXA][:, None]).astype(float)   # r (a - p) (output's own deviation x
                    G = hx @ Wg                                                   # broadcast reward); carrier = G
                    Lc = G
                    if real:
                        r = reward(c, a, q1, t)
                        Wg += CETA * ((r * (a - p) - G)[:, None] * hx).sum(0) / KXA / B * 4
                else:   # learned critic: Qh(c, .) predicts the noisy reward of the action taken; carrier from Qh
                    if CRITIC == "rfx":   # general, local teacher: sparse random expansion of the raw input (top-KXA
                        ux = xt @ Wx.T                                            # of KX units) + linear Q by the delta rule
                        thr = np.sort(ux, 1)[:, -KXA][:, None]
                        hx = (ux >= thr).astype(float)
                        if CODEBUF and not real and buf_p.sum() > 0:
                            hx = buf_code[ridx]
                        Qh = hx @ Wqx.T
                    elif CRITIC == "lin":
                        Qh = ccode[c] @ Wq.T                                      # (B, 2): [skip, commit]
                    else:
                        hq = np.tanh(xt @ Wq1.T)
                        Qh = hq @ Wq2.T
                    Lc = (Qh[np.arange(B), a.astype(int)] - (p * Qh[:, 1] + (1 - p) * Qh[:, 0])) * (a - p)
                    if CODEBUF and not real and buf_p.sum() > 0:   # refresh the replayed memories' priority with the
                        dnow = np.abs(Qh[:, 1] - Qh[:, 0]) * np.abs((Qh[:, 1] > Qh[:, 0]) - p)   # current disagreement
                        buf_p[ridx] = dnow
                    if not real:   # replay: the teacher only teaches (no reward, no teacher update)
                        Qh = Qh * 1.0
                    r = reward(c, a, q1, t)                                       # skip: 0 + noise
                    ai = a.astype(int)
                    ec = np.zeros((B, 2)); ec[np.arange(B), ai] = r - Qh[np.arange(B), ai]   # taken action only
                    if real and (REPLAY_SET == "buffer" or CODEBUF) and CRITIC == "rfx":   # store important events (codes; the
                        if BUF_PRIO == "surprise":                            # type stands in for the code here)
                            pr = np.abs(ec[np.arange(B), ai])
                        elif BUF_PRIO == "rarity":   # few past activations of the event's code units (per-unit counts)
                            pr = 1.0 / np.sqrt(1.0 + (hx @ unit_cnt) / KXA)
                        elif BUF_PRIO in ("disconf", "dissurp"):
                            dis_ = np.abs(Qh[:, 1] - Qh[:, 0]) * np.abs((Qh[:, 1] > Qh[:, 0]) - p)
                            if BUF_PRIO == "disconf":   # x the teacher's confidence: running error variance of the
                                pr = dis_ / (1.0 + (hx @ unit_var) / KXA)   # event's code units (per unit, local)
                            else:                       # + surprise (the teacher's error on this real reward)
                                pr = dis_ + np.abs(ec[np.arange(B), ai])
                        elif BUF_PRIO == "disagree":   # the student's action probability vs the teacher's preference
                            pr = np.abs(Qh[:, 1] - Qh[:, 0]) * np.abs((Qh[:, 1] > Qh[:, 0]) - p)
                        else:
                            pr = rng.random(B)
                        unit_cnt += hx.sum(0)
                        unit_var += 0.01 * (((ec[np.arange(B), ai] ** 2)[:, None] * hx).sum(0) / np.maximum(hx.sum(0), 1)
                                            - unit_var) * (hx.sum(0) > 0)
                        buf_p *= BUF_DECAY
                        for b_ in np.argsort(-pr)[:8]:
                            j_ = int(np.argmin(buf_p))
                            if pr[b_] > buf_p[j_]:
                                buf_p[j_], buf_c[j_] = pr[b_], c[b_]
                                buf_code[j_], buf_s[j_] = hx[b_], s[b_]
                    if not real:
                        pass
                    elif CRITIC == "rfx":
                        Wqx += CETA * ec.T @ hx / KXA / B * 4
                        for _ in range(TEACH_RARE):   # extra rare instances for the TEACHER only (random actions)
                            cr_ = rng.choice(np.nonzero(RARE_SET)[0], B)
                            fr_ = ((cr_[:, None] >> np.arange(4)) & 1).astype(float)
                            xr_ = np.repeat(fr_, MF, 1) + 0.1 * rng.standard_normal((B, D0))
                            ur_ = xr_ @ Wx.T
                            hr_ = (ur_ >= np.sort(ur_, 1)[:, -KXA][:, None]).astype(float)
                            gr_ = (((fr_[:, 0] + fr_[:, 1] + fr_[:, 2]) % 2) > 0) if TASK == "parity3" else ((fr_[:, 0] * fr_[:, 1]) > 0)
                            ar_ = rng.integers(0, 2, B)
                            rr_ = reward(cr_, ar_, np.where(gr_, 1.0, -1.0), t)
                            Qr_ = hr_ @ Wqx.T
                            er_ = np.zeros((B, 2)); er_[np.arange(B), ar_] = rr_ - Qr_[np.arange(B), ar_]
                            Wqx += CETA * er_.T @ hr_ / KXA / B * 4
                    elif CRITIC == "lin":
                        Wq += CETA * ec.T @ ccode[c] / B
                    else:
                        gh = (ec @ Wq2) * (1 - hq * hq)
                        Wq2 += CETA * ec.T @ hq / B
                        Wq1 += CETA * gh.T @ x0 / B
            if DAYDREAM and real and not phase1:   # user 2026-12-21: the student's ONLY signal is a replayed past
                cd = rng.choice(np.nonzero(seen)[0], B)   # (code, action) from the teacher; the network keeps acting on
                fd = ((cd[:, None] >> np.arange(4)) & 1).astype(float)   # the current input (local one-hop terms and
                if CRITIC == "rfx":                       # eligibility from the current activity)
                    xd = np.repeat(fd, MF, 1) + 0.1 * rng.standard_normal((B, D0))
                    ud = xd @ Wx.T
                    hd = (ud >= np.sort(ud, 1)[:, -KXA][:, None]).astype(float)
                    Qd = hd @ Wqx.T
                    if arm == "tcode":
                        cv = hd
                else:
                    gd = (((fd[:, 0] + fd[:, 1] + fd[:, 2]) % 2) > 0) if TASK == "parity3" else ((fd[:, 0] * fd[:, 1]) > 0)
                    Qd = np.stack([np.zeros(B), np.where(gd, 1.0, -1.0)], 1)
                if arm in codes:
                    cv = codes[arm][cd]
                ad = rng.integers(0, 2, B)
                Lc = (Qd[np.arange(B), ad] - Qd.mean(1)) * (ad - 0.5) * 2.0
            # credit
            back = [None] * L
            back[L - 1] = (s * Lc)[:, None] * wo[None]
            if arm == "bp":
                for l in range(L - 2, -1, -1):
                    if PIPE:
                        back[l] = (prev[0][l + 1] * dact_l(prev[2][l + 1], l + 1)) @ W[l + 1] if prev else np.zeros((B, N))
                    else:
                        back[l] = (back[l + 1] * dact_l(us[l + 1], l + 1)) @ W[l + 1]
                prev_bp_old = prev
                if PIPE and real:
                    prev = (back, None, us, None, None, xs)
            elif arm != "frozen":
                C = [None] * L
                Mb = [None] * L
                Lc_top = Lc
                if LTAU > 1 and real:
                    Lbar = Lc.copy() if Lbar is None else Lbar + (Lc - Lbar) / LTAU
                    Lc = Lbar   # links: predictions and regression on the slow carrier
                if arm == "scode":   # backward propagation of the state codes (B, N, KS) per layer
                    rcs = [None] * L
                    em_out = s[:, None] * Rout[None]                                      # the output's state
                    rcs[L - 1] = np.abs(wo)[None, :, None] * em_out[:, None, :]
                    for l in range(L - 2, -1, -1):
                        emk = np.sign(us[l + 1])[:, :, None] * Rs[l + 1][None]            # layer l+1's emissions
                        rcs[l] = np.einsum("kj,bkq->bjq", np.abs(W[l + 1]), emk + SGAM * rcs[l + 1]) / N
                for l in range(L):
                    if arm == "tsel" and TFEAT:
                        if PROP and l == 0:
                            Fprop = prop_state(xs)
                        Ff = (Fprop[l] if PROP else cv[:, pa[l]] * cv[:, pb[l]] if PAIR else pfeat(l, xs, s) if PFS is not None
                              else dfeat(np.einsum("bq,nfq->bnf", cv, Rf[l]), l, adapt=True))   # (B, N, TFEAT)
                        g = Bl[l][None] + np.einsum("nf,bnf->bn", uf[l], Ff)
                    elif arm == "scode":
                        g = Bl[l][None] + np.einsum("nq,bnq->bn", Ul[l], rcs[l])
                    else:
                        g = Bl[l][None] + (cv @ Ul[l].T if nk else 0.0)
                    if arm == "bucket":
                        if BKEY != "pre":   # the teacher's code of the event: sparse random expansion of the raw input
                            utc = xt @ Wx.T
                            tcv = (utc >= np.sort(utc, 1)[:, -KXA][:, None]).astype(float) * TCW
                        xin = xs[l] if BKEY == "pre" else (tcv if BKEY == "tc" else np.concatenate([xs[l], tcv], 1))
                        if Pb[l] is None:   # prototypes start at random input samples
                            Pb[l] = xin[rng.integers(0, B, (N, KB))].copy()
                        aw = np.abs(W[l])                                        # (N, din) the neuron's own view
                        if BKEY == "tc":
                            aw = np.ones((N, KX))
                        elif BKEY == "pretc":
                            aw = np.concatenate([aw, np.full((N, KX), aw.mean())], 1)
                        Q = aw[:, None, :] * Pb[l]                               # (N, KB, din)
                        d = -2.0 * (xin @ Q.reshape(N * KB, -1).T).reshape(B, N, KB) + (Q * Pb[l]).sum(-1)[None]
                        M = np.zeros((B, N, KB)); np.put_along_axis(M, d.argmin(-1)[..., None], 1.0, -1)
                        Mb[l] = M
                        if E("MT_BDIAG") and real and t % 4000 == 3999:   # purity: how well each neuron's bucket predicts the
                            bi = d.argmin(-1)                              # flip sign s and the type c (mean over neurons)
                            ps, pc, used = [], [], []
                            for j in range(N):
                                tab_s = np.zeros((KB, 2)); tab_c = np.zeros((KB, 16))
                                np.add.at(tab_s, (bi[:, j], (s > 0).astype(int)), 1); np.add.at(tab_c, (bi[:, j], c), 1)
                                ps.append(tab_s.max(1).sum() / B); pc.append(tab_c.max(1).sum() / B); used.append((tab_s.sum(1) > 0).sum())
                            print(f"t {t} L{l} bucket purity s {np.mean(ps):.2f} type {np.mean(pc):.2f} used {np.mean(used):.1f}/{KB}", flush=True)
                        g = g + (M * Ub[l][None]).sum(-1)
                        if real:
                            cnt = M.sum(0)                                       # (N, KB)
                            Pb[l] += ETA_PB * (np.einsum("bnk,bi->nki", M, xin) - cnt[..., None] * Pb[l]) / B
                    C[l] = g * Lc[:, None]
                for l in range(L - 2, -1, -1):
                    if PIPE:
                        back[l] = (prev[1][l + 1] * dact_l(prev[2][l + 1], l + 1)) @ W[l + 1] if prev else np.zeros((B, N))
                    else:
                        back[l] = (C[l + 1] * dact_l(us[l + 1], l + 1)) @ W[l + 1]
                old_prev = prev
                if PIPE and real:
                    prev = (None, C, us, Lc, cv, xs)
                if LTAU > 1 and real:
                    back[L - 1] = (s * Lc_top)[:, None] * wo[None]   # the top hop stays exact (current carrier)
                link_on = 1.0 if ((mode == "joint") or phase1) else PH2_SCALE   # MT_PH2_SCALE: links keep learning slowly
                if link_on:
                    pw += 0.001 * ((Lc ** 2).mean() - pw)
                    nrm = pw + Lc ** 2 + 1e-6
                    imp = np.zeros((B, nk)) if arm == "tsel" else None
                    for l in range(L):
                        if ALIGN and l < L - 1:
                            if old_prev is None:
                                continue
                            e = (back[l] - old_prev[1][l]) * (old_prev[3] / (pw + old_prev[3] ** 2 + 1e-6))[:, None]
                        else:
                            e = (back[l] - C[l]) * (Lc / nrm)[:, None]           # (B, N)
                        if arm == "tsel" and TFEAT:
                            if DREAD:
                                pass
                            elif TBACK == "mirror":
                                imp += np.einsum("bn,nf,nfq->bq", e, uf[l], Rf[l])
                            elif TBACK == "rand":
                                imp += np.einsum("bn,nf,nfq->bq", e, uf[l], Rb[l])
                            else:
                                imp += e @ Rb[l]
                            cvp_ = old_prev[4] if (ALIGN and l < L - 1) else cv
                            Ffu = (Fprop[l] if PROP else cvp_[:, pa[l]] * cvp_[:, pb[l]] if PAIR else
                                   pfeat(l, old_prev[5] if (ALIGN and l < L - 1) else xs, s) if PFS is not None else
                                   dfeat(np.einsum("bq,nfq->bnf", old_prev[4] if (ALIGN and l < L - 1) else cv, Rf[l]), l))
                            uf[l] += link_on * ETA_U * np.einsum("bn,bnf->nf", e, Ffu) / B
                        elif arm == "tsel":
                            imp += e @ Ul[l]
                        Bl[l] += link_on * ETA_B * e.mean(0)
                        if arm == "scode":
                            Ul[l] += link_on * ETA_U * np.einsum("bn,bnq->nq", e, rcs[l]) / B
                        elif nk and not (arm == "tsel" and TFEAT):
                            cvu = old_prev[4] if (ALIGN and l < L - 1) else cv
                            Ul[l] += link_on * ETA_U * np.einsum("bn,bk->nk", e, cvu) / B
                        if arm == "tsel" and DREAD:
                            pass
                        elif arm == "tsel" and TUNSUP and l == L - 1 and real:   # unsupervised coarse code: competitive
                            # (k-winner) learning, each winning unit moves its weights toward the state it won
                            Wt += ETA_T * (tc_now.T @ zt / B - tc_now.mean(0)[:, None] * Wt)
                        elif arm == "tsel" and TLEARN and l == L - 1 and real:
                            Wt += ETA_T * (imp.T @ zt / B - TDEC * Wt)
                        if arm == "bucket":
                            Ub[l] += link_on * ETA_U * np.einsum("bn,bnk->nk", e, Mb[l]) / B
            learn_w = arm != "frozen" and not phase1
            if DREAM and real and arm != "frozen":   # learn the code -> activity maps at the real events
                utd = xt @ Wx.T
                tcd = (utd >= np.sort(utd, 1)[:, -KXA][:, None]).astype(float)
                for l in range(L + 1):
                    Ad[l] += ETA_X * (xs[l] - tcd @ Ad[l].T).T @ tcd / KXA / B * 4
                for _ in range(DREAM if (learn_w and t >= 500) else 0):
                    cdr = rng.integers(0, 16, B) if DREAM_SRC == "uniform" else rng.choice(16, B, p=PTYPE)
                    fdr = ((cdr[:, None] >> np.arange(4)) & 1).astype(float)
                    xdr = np.repeat(fdr, MF, 1) + 0.1 * rng.standard_normal((B, D0))   # imagined only to get its code
                    udr = xdr @ Wx.T
                    cdv = (udr >= np.sort(udr, 1)[:, -KXA][:, None]).astype(float)
                    xh = [cdv @ Ad[l].T for l in range(L + 1)]
                    ush = [xh[l] @ W[l].T + bias[l] for l in range(L)]
                    sd = (np.where((fdr[:, 2] != fdr[:, 3]) if FLIPRULE == "xor23" else (fdr[:, 3] > 0), -1.0, 1.0)
                          if FLIP else np.ones(B))   # the event's readout sign (part of the imagined event)
                    pd_ = 1.0 / (1.0 + np.exp(-np.clip(sd * (xh[L] @ wo), -30, 30)))
                    ad_ = (rng.random(B) < pd_).astype(float)
                    Qd_ = cdv @ Wqx.T
                    Ld = (Qd_[np.arange(B), ad_.astype(int)] - (pd_ * Qd_[:, 1] + (1 - pd_) * Qd_[:, 0])) * (ad_ - pd_)
                    bk = [None] * L
                    bk[L - 1] = (sd * Ld)[:, None] * wo[None]
                    for l in range(L - 2, -1, -1):
                        if arm == "bp":
                            bk[l] = (bk[l + 1] * dact_l(ush[l + 1], l + 1)) @ W[l + 1]
                        else:
                            Cd = (Bl[l + 1][None] + (cdv @ Ul[l + 1].T if nk else 0.0)) * Ld[:, None]
                            bk[l] = (Cd * dact_l(ush[l + 1], l + 1)) @ W[l + 1]
                    for l in range(L):
                        if plastic[l]:
                            W[l] += LR * np.einsum("bn,bd->nd", bk[l] * dact_l(ush[l], l), xh[l]) / B
            if LAG and learn_w and real:
                xm = xt.copy()
                for f_ in XMASK:
                    xm[:, f_ * MF:(f_ + 1) * MF] = 0.0
                utc = xm @ Wx.T
                tcv_ev = (utc >= np.sort(utc, 1)[:, -KXA][:, None]).astype(float)
                lagq.append(([back[l] * dact_l(us[l], l) for l in range(L)], [xs[l].copy() for l in range(L)], tcv_ev))
                if len(lagq) > LAG:
                    dls, xev_, tcv_old = lagq.pop(0)
                    for l in range(L):
                        if not plastic[l]:
                            continue
                        if XHAT == "code":
                            Ac[l] += ETA_X * (xs[l] - tcv_ev @ Ac[l].T).T @ tcv_ev / KXA / B * 4   # learned at the event
                            xf = tcv_old @ Ac[l].T
                        elif XHAT == "oracle":
                            xf = xev_[l]
                        else:
                            xf = xs[l]
                        W[l] += LR * np.einsum("bn,bd->nd", dls[l], xf) / B
                learn_w = False
            if learn_w:
                for l in range(L):
                    if plastic[l] and (real or not REINST or l >= REINST):   # replay reaches only the layers above
                        al_ = ALIGN and l < L - 1 and arm not in ("frozen",) and (old_prev if arm != "bp" else prev_bp_old) is not None
                        pp_ = (old_prev if arm != "bp" else prev_bp_old) if al_ else None
                        dl = back[l] * dact_l(pp_[2][l] if al_ else us[l], l)
                        if arm == "tsel" and TPUB and imp is not None and real:
                            th_ = np.tanh(us[l])
                            dl = dl + TPUB * (imp @ Wt[:, l * N:(l + 1) * N]) * (1.0 - th_ * th_)
                        if PRED:   # the neuron's own prediction of its credit from its presynaptic activity
                            P = (xs[l] @ Vp[l].T if PRED == "pre" else 0.0) + cp[l][None]
                            if real:
                                err = dl - P
                                cp[l] += ETA_P * err.mean(0)
                                if PRED == "pre":
                                    Vp[l] += ETA_P * err.T @ xs[l] / B / xs[l].shape[1]
                            dl = P
                        if XHAT == "sig":
                            xl = xs[l]
                            md2 = (dl * dl).mean(0); md = dl.mean(0)
                            if real:
                                Pd[l] += 0.01 * (md2 - Pd[l])
                                xh = Ax[l][None] * dl[:, :, None] + bx[l][None]          # (B, N, din)
                                ex = xl[:, None, :] - xh
                                Ax[l] += ETA_X * np.einsum("bnd,bn->nd", ex, dl) / B / (Pd[l][:, None] + 1e-8)
                                bx[l] += ETA_X * ex.mean(0)
                            W[l] += LR * (Ax[l] * md2[:, None] + bx[l] * md[:, None])   # = mean_b delta x_hat
                        elif XHAT == "code":
                            utc = xt @ Wx.T
                            tcv = (utc >= np.sort(utc, 1)[:, -KXA][:, None]).astype(float)
                            xh = tcv @ Ac[l].T                                            # (B, din)
                            if real:
                                Ac[l] += ETA_X * (xs[l] - xh).T @ tcv / KXA / B * 4
                            W[l] += LR * np.einsum("bn,bd->nd", dl, xh) / B
                        else:
                            W[l] += LR * np.einsum("bn,bd->nd", dl, pp_[5][l] if al_ else xs[l]) / B
                        if l == 0 and xr is not None:
                            W0r += LR * np.einsum("bn,bd->nd", back[0] * dact_l(us[0], 0), xr) / B
    ce = rng.integers(0, 16, 4096)                                  # final evaluation, all types equally
    fe = ((ce[:, None] >> np.arange(4)) & 1).astype(float)
    xe = np.repeat(fe, MF, 1) + 0.1 * rng.standard_normal((4096, D0))
    for l in range(L):
        xe = act_l(xe @ W[l].T + bias[l], l) + SIG * rng.standard_normal((4096, N))
    se = np.where((fe[:, 2] != fe[:, 3]) if FLIPRULE == "xor23" else (fe[:, 3] > 0), -1.0, 1.0) if FLIP else 1.0
    ge = (((fe[:, 0] + fe[:, 1] + fe[:, 2]) % 2) > 0) if TASK == "parity3" else ((fe[:, 0] * fe[:, 1]) > 0)
    ok = ((se * (xe @ wo)) > 0) == ge
    rare_m = RARE_SET[ce]
    ev = (float(ok[~rare_m].mean()), float(ok[rare_m].mean()) if rare_m.any() else float("nan"),
          float(ok[BAD_SET[ce]].mean()), float(ok[~BAD_SET[ce]].mean()))
    k = max(1, (STEPS - (PH1 if mode == "two" else 0)) // 5)
    a2 = np.array(accs[PH1:] if mode == "two" else accs)          # the task-learning phase
    sm = np.convolve(a2, np.ones(500) / 500, mode="valid")
    hit = np.nonzero(sm >= THR)[0]
    t_thr = int(hit[0] + 500) if len(hit) else -1                  # steps of task learning to reach THR (500-step mean)
    rare_frac = float((RARE_SET[buf_c] * buf_p).sum() / max(buf_p.sum(), 1e-9)) if (REPLAY_SET == "buffer" or CODEBUF) else float("nan")
    return arm, mode, car, seed, float(np.mean(accs[-k:])), float(np.mean(accs[:200])), t_thr, ev + (rare_frac,)


if __name__ == "__main__":
    jobs = []
    for seed in range(SEEDS):
        for arm in [a for a in E("MT_ARMS", "frozen,plain,code,onehot,feat,bp").split(",") if a]:
            jobs.append((seed, arm, "joint", "table"))
        for car in (() if E("MT_JOINT_ONLY") else E("MT_CARS", "table,reward,random").split(",")):
            for arm in E("MT_TWO_ARMS", "plain,code,onehot").split(","):
                jobs.append((seed, arm, "two", car))
    with Pool(min(len(jobs), int(E("MT_POOL", 8)))) as pool:
        res = pool.map(run, jobs)
    print(f"pred {PRED or '-'} eta_p {ETA_P} critic {CRITIC}/{CCODE} ceta {CETA} rnoise {RNOISE} task {TASK} fliprule {FLIPRULE} K {K}/{KACT} L {L} N {N} steps {STEPS} flip {int(FLIP)} act {ACT} plastic {PLASTIC} seeds {SEEDS} PH1 {PH1}; "
          f"accuracy start -> last 20% of the learning phase (mean+-sd over seeds)")
    keys = sorted({(r[1], r[2], r[0]) for r in res}, key=lambda k: (k[0] != "joint", k[1], k[2]))
    for mode, car, arm in keys:
        v = np.array([r[4] for r in res if (r[1], r[2], r[0]) == (mode, car, arm)])
        v0 = np.array([r[5] for r in res if (r[1], r[2], r[0]) == (mode, car, arm)])
        th = [r[6] for r in res if (r[1], r[2], r[0]) == (mode, car, arm)]
        ths = " ".join(str(x) if x >= 0 else "never" for x in th)
        evs = np.array([r[7] for r in res if (r[1], r[2], r[0]) == (mode, car, arm)])
        print(f"{mode:5s} {car:6s} {arm:7s} {v0.mean():.2f} -> {v.mean():.3f}+-{v.std():.3f}   steps to {THR}: {ths}"
              f"   final eval common {evs[:, 0].mean():.3f} rare {np.nanmean(evs[:, 1]):.3f}"
              f"   bad {evs[:, 2].mean():.3f} notbad {evs[:, 3].mean():.3f}"
              f"   buffer rare fraction {np.nanmean(evs[:, 4]) if evs.shape[1] > 4 else float('nan'):.2f}")
