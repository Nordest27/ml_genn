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
   fa+hop     unit(fa) + unit(fahop): e-prop's own feedback plus the propagated hop (double counting allowed)
   fahop      e-prop with a first hop (2026-12-18): exact first hop into the targets' FIXED random feedback R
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
   fblr         fbl with the links B starting at random (e-prop's R) instead of 0: the bridge between e-prop with a first
                hop (B fixed) and ours (B learned); TOY_BINIT scales the initial B (user 2026-12-18)
   fblin        fbl + links conditioned on the neuron's own inputs (user 2026-12-20): K = TOY_IN_K random groups of its
                input synapses, group drives low-passed (TOY_IN_TAU), centred and scaled by running stats (f_jk);
                C_j = (B_j + sum_k f_jk U_jk) . L, U from 0 by NLMS on the same residual (TOY_U_ETA, default ETA_B)
   fblrate      the same with one feature: the neuron's own low-passed spikes (the cheap baseline)
   fblx         fbl with one set of links per context (the links see the context; for TOY_FLIPRO, user 2026-12-20)
   fbl_c        the same, credit = C_j (the stored feedback alone, e-prop with B = the learned mean)
   bp           (user 2026-12-14, the ceiling) exact backprop through the current state, flushed: each step the
                forward state is frozen and the backward pass is iterated L + 3 times (c <- Delta^T c + the output
                injection), so every path up to that length is summed with the state of this step; credit = c
   bplive       backprop with delay (the device's prop_back): ONE backward iteration per step on the current state,
                carried over between steps, so layer l receives the output error of ~(L - l) steps ago passed
                through the flip effects of later states; credit = c
   bptt         (2026-12-14, the real ceiling) truncated BPTT through the STORED states: every step the flip-effect
                matrices Delta(t) (effect of z(t) on z(t+1)) are kept for TOY_BPTT_W steps (default L + 3); the output
                error of step t is backpropagated through Delta(t-1), Delta(t-2), ... (each hop through the state of
                the time it happened, the time-aligned "livex" of jac_chain_toy) and each past step's credit is paired
                with that step's psi and presynaptic spikes. bp (same-time state for every hop) is NOT exact: a bottom
                spike reaches the readout L steps later, through later states. Credit stacked over the window and
                scaled to unit rms per layer (sqrt of the window sum of squares), like the other arms
   oracle       (user 2026-12-15: the ceiling must keep the network invariant and change only the credit) the true
                per-state Jacobian: counterfactual rollouts from the current state (deep_jacobian_toy.truth: flip each
                neuron of the layer, common random numbers, REPS rollouts, horizon L - l + 5), credit = J . err.
                Needs the sparse schedule TOY_ORACLE_EVERY = k: then EVERY arm updates its weights only every k-th
                step and only from the first TOY_ORACLE_B (default 4) batch elements (the others keep simulating;
                fbl's links still learn every step), so arms differ only in the credit
   src{a}       fbl with the middle E layer (E_{L//2}) as a partial source (user 2026-12-10, "sources beyond the
                outputs"): its neurons send back C_k + a (L_k - C_k) instead of C_k, L_k = their own Bernoulli credit
                (r - rbar)(z_k - p_k) / (p_k (1 - p_k)) on the state that reached the readout now (L - mid steps ago),
                r = -|err|^2 / 2 (an unbiased estimate of dE[r]/dp_k, the units of C). src0 = fbl; src1 = a pure
                REINFORCE source. Tests what a noisy source costs where it carries no extra (temporal) information
   sp{w}        (user 2026-12-12, self-prediction heads) fbl plus H = TOY_SP_H head neurons reading E_{TOY_SP_LAYER} (default
                L//2) with their own weights (local delta rule, rate TOY_SP_ETA); each predicts one random target bit
                one step ahead: TOY_SP_TARGET in (the next input spike) | top (the top layer's next spike - the network
                predicting itself). Heads are extra sources: L = [task err, w x head err], B over M + H columns, the
                heads' error enters Back through their own synapses (flip effects). Never touch the output
TOY_SP_MODE (heads): dend = no separate heads, every neuron of E_{TOY_SP_LAYER} has a sparse (TOY_SP_P 0.3) lateral
   prediction dendrite and predicts one input bit; its error is its own source
TOY_SP_REL (0): 1 = targeted prediction - each predictor's error (as a source) is weighted by its target's relevance,
   R = |slow cov(target - mean, delivered task error)|, normalised by the mean R (its own prediction still learns unweighted)
TOY_SP_REL=bw (dend): each dendrite's error weighted by its host's |task feedback weights|^2 / mean (timing-free)
TOY_SP_RETARGET (0): N > 0 - every N steps the predictors re-pick their targets with probability proportional to each
   input's relevance |slow cov(input low-pass, delivered task error)| (an input-local quantity)
TOY_SP_TARGET reward | mix (dend): value dendrites - linear local reward predictors, discounts 0.5/0.8/0.95/0.99, TD(0);
   their rms-normalised TD error is their source signal (mix: every other neuron predicts input instead)
TOY_SP_VDIRECT (0): 1 = value predictors regress directly on the low-pass of the delivered reward (horizons
   20/100/400/1000 steps; delay-free, no TD); error = low-pass reward - v is their source
TOY_SP_SMOOTH (0): >0 the heads predict the low-pass (tau steps) of their bit (less unpredictable noise)
TOY_IN_INFO (1): fraction of input neurons carrying the context; the rest are distractors with their own slow random on/off
TOY_TASK_Q (1): the task error reaches the network only on a random fraction q of steps (per stream) - sparse task feedback
Recorded: task loss (mse of p_out) and accuracy over training; at n_eval points the cosine with the intervention truth of
jac and of the random feedback, per E layer (alignment: does the network come to match its feedback?).
Usage: python learn_jacobian_toy.py seeds L[,L...] [steps] [eta] [all|low] [n_eval] [arm,arm,...]
"""
import sys
import numpy as np
from multiprocessing import Pool
import os
import deep_jacobian_toy as T
if os.environ.get("TOY_REPS"):   # rollouts per oracle call (deep_jacobian_toy.REPS, default 32)
    T.REPS = int(os.environ["TOY_REPS"])

ARMS = ("jac", "fa", "jac+fa", "frozen")
TAU = 2000        # EMA horizon of the measured links (network is changing)
SB_EVERY = 20     # recompute Sbar every SB_EVERY steps
WMAX = 4.0
import os
SIGNED = os.environ.get("TOY_SIGNED", "0") == "1"   # user 2026-12-11: does feedback alignment need sign freedom?
WIN = 400         # loss window (one context block)
TAU_S = 2000      # online S: slow mean horizon (sc_err_fast: 50)
ONLINE = ("vec", "sc_err", "sc_err_fast", "sc_one")
FB_OPT = os.environ.get("TOY_FB_OPT", "sgd")   # feedback-weight optimiser (user 2026-12-21): sgd / mom / adabelief / idbd
FB_MOM, FB_AB_ETA, FB_THETA = (float(os.environ.get("TOY_FB_MOM", 0.9)), float(os.environ.get("TOY_FB_AB_ETA", 1e-3)),
                                float(os.environ.get("TOY_IDBD_THETA", 0.01)))
_FB_STATE = {}


def fb_opt(key, W, g, eta, x2):
    """In-place per-weight update of a feedback weight array W from its (normalised) LMS direction g = err x / n.
    x2 = the matching x^2 / n (IDBD's decay). Every state variable is per weight (synapse-local)."""
    if FB_OPT == "sgd":
        W += eta * g
        return
    st = _FB_STATE.setdefault(key, {})
    if FB_OPT == "mom":
        m = st.setdefault("m", np.zeros_like(W))
        m *= FB_MOM; m += (1.0 - FB_MOM) * g
        W += eta * m
    elif FB_OPT == "adabelief":
        m = st.setdefault("m", np.zeros_like(W)); v = st.setdefault("v", np.zeros_like(W))
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * (g - m) ** 2
        W += FB_AB_ETA * m / (np.sqrt(v) + 1e-8)
    elif FB_OPT == "idbd":   # Sutton 1992: log step size beta per weight, learned from the agreement of successive updates
        beta = st.setdefault("beta", np.full_like(W, np.log(eta))); h = st.setdefault("h", np.zeros_like(W))
        beta += FB_THETA * g * h
        np.clip(beta, np.log(eta) - 6.0, 0.0, out=beta)
        a = np.exp(beta)
        W += a * g
        h *= np.clip(1.0 - a * x2, 0.0, None); h += a * g
    else:
        raise ValueError(FB_OPT)


LOCAL_NORM = os.environ.get("TOY_LOCAL_NORM", "") == "1"
LOCAL_NORM_INST = os.environ.get("TOY_LOCAL_NORM", "") == "1" and os.environ.get("TOY_LOCAL_INST", "1") == "1"
FBL = ("fbl", "fbl_c", "fblr", "fblx", "fblin", "fblrate")
CBIAS = os.environ.get("TOY_CBIAS", "") == "1"   # user 2026-12-21: a constant carrier, L -> [L, 1] (fbl arms)
FLIPRO = os.environ.get("TOY_FLIPRO", "") == "1"   # user 2026-12-20: XOR credit - the readout's sign flips with the context
# and the target is (0.9, 0.1) in both, so every hidden neuron's effect on the output reverses with the context: its
# state-averaged credit is ~0 below the top. fblx = fbl with one set of links per context (links that see the context)
BP = ("bp", "bplive")
BPTT_W = int(os.environ.get("TOY_BPTT_W", 0))   # 0: L + 3
ORACLE_EVERY = int(os.environ.get("TOY_ORACLE_EVERY", 0))   # 0: every step, all batch elements (no oracle)
ORACLE_B = int(os.environ.get("TOY_ORACLE_B", 4))
ETA_B = 0.002     # fbl: LMS rate of the feedback weights (per step, normalised by |L|^2)


def delta(W, zj, ak):
    return T.sig((ak[..., :, None] + W * (1 - zj[..., None, :])) / T.NOISE) - T.sig((ak[..., :, None] - W * zj[..., None, :]) / T.NOISE)


DHAT = os.environ.get("TOY_DHAT", "")   # user 2026-12-17: "sign": the backward hop of the fbl arms knows only the sign


WHAT = {}        # TOY_DHAT learn / xlearn / learnsign / xlearnsign: the per-connection stand-in weights (NLMS)
WX2 = {}
ETA_W = float(os.environ.get("TOY_DHAT_ETA", 0.002))


def learn_what_margin(key, W, zj, pj, ak, abar_k):
    """TOY_DHAT m*: regress k's pre-noise margin (minus its running mean) on j's noise residual z_j - p_j (the margin
    holds w z_j exactly: no linearisation, no spike noise)"""
    if key not in WHAT:
        WHAT[key] = np.zeros_like(W)
        WX2[key] = np.full_like(W, 1e-3)
    x = np.broadcast_to((zj - pj)[:, None, :], (zj.shape[0], W.shape[0], W.shape[1]))
    e = (ak - abar_k[None])[:, :, None] - WHAT[key][None] * x
    WX2[key] = 0.999 * WX2[key] + 0.001 * (x * x).mean(0)
    WHAT[key] += ETA_W * (e * x).mean(0) / (WX2[key] + 1e-6) * (W != 0)


def learn_what(key, W, zj, pj, pk_new, zk_new, zbar_k):
    """NLMS at the feedback synapse (no access to w): regress k's spike (minus its running mean) on
    psi_k (z_j - p_j), j's own noise residual; psi_k from k's firing probability at the margin that holds z_j"""
    if key not in WHAT:
        WHAT[key] = np.zeros_like(W)
        WX2[key] = np.full_like(W, 1e-3)
    psi = pk_new * (1 - pk_new) / T.NOISE                                # (B, k)
    x = psi[:, :, None] * (zj - pj)[:, None, :]                          # (B, k, j)
    e = (zk_new - zbar_k[None])[:, :, None] - WHAT[key][None] * x
    WX2[key] = 0.999 * WX2[key] + 0.001 * (x * x).mean(0)
    WHAT[key] += ETA_W * (e * x).mean(0) / (WX2[key] + 1e-6) * (W != 0)


def delta_fb(W, zj, ak, key=None):
    """the flip effect used by the fbl arms' backward hop. TOY_DHAT "sign" (forward-only synapses, sign known, e.g.
    by Dale's law): sign(w_kj) x the connection's mean |w| over its synapses x psi_k (k's logistic slope at its
    margin); the magnitude of each weight is never used. "xsign": the exact flip formula with sign(w) x mean|w| in place
    of w (the device form). Default: the exact flip effect."""
    base = DHAT[1:] if DHAT.startswith("x") else DHAT
    base = base[1:] if base in ("mlearn", "mlearnsign") else base
    if base in ("learn", "learnsign") and key is not None:
        Wl = WHAT.get(key, np.zeros_like(W))
        if base == "learnsign":
            nzl = W != 0
            Wl = np.sign(Wl) * (np.abs(Wl)[nzl].mean() if nzl.any() else 0.0)
        if DHAT.startswith("x"):
            return delta(Wl, zj, ak)
        sk = T.sig(ak / T.NOISE)
        return Wl[None] * (sk * (1 - sk) / T.NOISE)[..., :, None] * np.ones_like(zj)[..., None, :]
    if DHAT not in ("sign", "xsign"):
        return delta(W, zj, ak)
    nz = W != 0
    mag = np.abs(W)[nz].mean() if nz.any() else 0.0
    if DHAT == "xsign":
        return delta(np.sign(W) * mag, zj, ak)
    sk = T.sig(ak / T.NOISE)
    return (np.sign(W) * mag)[None] * (sk * (1 - sk) / T.NOISE)[..., :, None] * np.ones_like(zj)[..., None, :]


SELECT = os.environ.get("TOY_SELECT", "") == "1"   # user 2026-12-21: selection with a KNOWN (code, action) table
# A candidate type c (4 binary features, 16 types) is shown per block: feature j present -> input quadrant j fires at 0.4
# (else 0.05). Output 0's probability is P(commit); the action a ~ Bernoulli(p0) is sampled per batch element and step.
# Known table: Q(c, commit) = +1 if features 0 and 1 are both present (good) else -1, Q(c, skip) = 0. The output's
# learning signal (carrier of output 0) = (Q(c, a) - V(c)) (a - p0), V = p0 Q(c, commit): policy gradient with the known
# table, no reward timing. Output 1 carries 0. The situation code (TOY_SHARED=ctxcode) is the candidate type.
NCTX = 16 if SELECT else 2


def sel_good(c):
    return (c & 1) and (c & 2)


def sel_rate(c):
    r = np.full((T.S, T.S), 0.05)
    h = T.S // 2
    for j, (ys, xs) in enumerate(((slice(0, h), slice(0, h)), (slice(0, h), slice(h, None)),
                                  (slice(h, None), slice(0, h)), (slice(h, None), slice(h, None)))):
        if (c >> j) & 1:
            r[ys, xs] = 0.4
    return r.ravel()


if SELECT:
    T.in_rate = sel_rate


def target(ctx):
    if FLIPRO:
        return np.array([0.9, 0.1])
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
    _FB_STATE.clear()   # per-job optimiser state (pool workers run several jobs)
    rng = np.random.default_rng(seed)
    net = T.make_net(rng, L)        # same network for every arm of a seed
    Wo0 = net["Wo"].copy()
    rng_fb = np.random.default_rng(1000 + seed)
    R = {f"E{l}": rng_fb.normal(size=(T.S * T.S, T.M)) for l in range(1, L + 1)}
    rng = np.random.default_rng(10_000 + seed)   # same dynamics noise stream start for every arm
    rng_sel = np.random.default_rng(5100 + seed)   # TOY_SELECT: action samples
    PH1_CAR = os.environ.get("TOY_PH1_CARRIER", "table")   # TOY_PHASE1 carriers: table / reward (TD error) / random
    SEL_RNOISE = float(os.environ.get("TOY_SEL_RNOISE", 0.5))
    sel_base = 0.0
    B = T.B
    mean = T.Stats(net, 1)
    learn = [l for l in range(1, L + 1) if plastic == "all" or l <= max(1, L // 2)]
    lpops = [f"E{l}" for l in learn]
    plastic_conns = [i for i, (s_, t_, W, m) in enumerate(net["conns"]) if t_ in lpops and (s_[0] == "E" or s_ == "IN")]
    WHAT.clear()
    WX2.clear()
    z = {p: (rng.random((B, net["size"][p])) < 0.1).astype(T.DT) for p in net["pops"]}
    p = {q: np.full((B, net["size"][q]), 0.1) for q in net["pops"]}
    zprev = z
    layers = T.eval_layers(L)
    eval_steps = set(np.linspace(T.WARM, steps - 2, n_eval).astype(int))
    Sbar = None
    src_a = float(arm[3:]) if arm.startswith("src") else None
    sp_w = float(arm[2:]) if arm.startswith("sp") else None
    fbl = arm in FBL or src_a is not None or sp_w is not None
    task_q = float(os.environ.get("TOY_TASK_Q", 1.0))
    sp_dend = os.environ.get("TOY_SP_MODE", "heads") == "dend"   # user 2026-12-13: no separate heads - every neuron of
    # the layer has a second, sparse set of lateral input synapses (a prediction dendrite that never drives its spikes);
    # each neuron predicts one input bit (a random permutation) and is itself the source of its prediction error
    H = (int(os.environ.get("TOY_SP_H", 8)) if not sp_dend else 0) if sp_w is not None else 0
    if sp_w is not None:
        sp_l = f"E{int(os.environ.get('TOY_SP_LAYER', max(1, L // 2)))}"
        sp_tgt = os.environ.get("TOY_SP_TARGET", "in")
        sp_eta = float(os.environ.get("TOY_SP_ETA", 0.05))
        rng_h = np.random.default_rng(2000 + seed)
        n_h = net["size"][sp_l]
        if sp_dend:
            H = n_h
        Wh = rng_h.normal(0, T.P["out"] / np.sqrt(n_h), (H, n_h))
        Wmask = np.ones_like(Wh)
        if sp_dend:   # sparse lateral prediction synapses, no self-connection
            Wmask = (rng_h.random((H, n_h)) < float(os.environ.get("TOY_SP_P", 0.3))).astype(float)
            np.fill_diagonal(Wmask, 0.0)
            Wh *= Wmask / np.sqrt(float(os.environ.get("TOY_SP_P", 0.3)))
        bh = np.zeros(H)
        tgt_pop = "IN" if sp_tgt in ("in", "rand") else f"E{L}"   # rand: placebo, an unpredictable Bernoulli(0.2) bit
        h_idx = (rng_h.permutation(net["size"][tgt_pop])[:H] if H <= net["size"][tgt_pop]
                 else rng_h.choice(net["size"][tgt_pop], H, replace=True))
        sp_rel = os.environ.get("TOY_SP_REL", "0") == "1"   # user 2026-12-13 "targeted / useful prediction"
        sp_host = os.environ.get("TOY_SP_REL", "0") == "host"   # dend: weight by the host neuron's own task credit
        sp_bw = os.environ.get("TOY_SP_REL", "0") == "bw"   # dend (user 2026-12-13): weight by the size of the host's task
        # feedback weights |B_k,task|^2 - a learned, delay-integrated (timing-free) task relevance
        host_c2 = np.zeros(net["size"][sp_l])
        sp_rel_tau = float(os.environ.get("TOY_SP_REL_TAU", 2000))
        ymu = np.zeros(H); rel_cov = np.zeros((H, T.M))
        sp_retarget = int(os.environ.get("TOY_SP_RETARGET", 0))   # >0: every N steps the predictors re-pick their targets
        n_tgt = net["size"][tgt_pop]                                  # with prob. proportional to each input's relevance
        ybar_all = np.zeros((B, n_tgt)); yall_mu = np.zeros(n_tgt); rel_all = np.zeros((n_tgt, T.M))
        vmask = np.zeros(H, bool)
        if sp_tgt == "reward":
            vmask[:] = True
        elif sp_tgt == "mix":
            vmask[1::2] = True
        gam = np.array([0.5, 0.8, 0.95, 0.99])[np.arange(H) % 4][vmask]
        sp_eta_v = float(os.environ.get("TOY_SP_ETA_V", 0.01))
        v_prev = r_prev = zsp_prev = None
        sp_vdirect = os.environ.get("TOY_SP_VDIRECT", "0") == "1"
        vtau = np.array([20.0, 100.0, 400.0, 1000.0])[np.arange(H) % 4][vmask]   # low-pass horizons of the reward
        rbar_v = np.zeros((B, int(vmask.sum())))
        d_rms = np.ones(int(vmask.sum()))
        if sp_tgt in ("reward", "mix"):
            tgt_pop = "IN"
        sp_tau = float(os.environ.get("TOY_SP_SMOOTH", 0))   # >0: the head predicts the low-pass (tau steps) of its bit
        ybar = np.zeros((B, H))
    if fbl:
        Bfb = {q: np.zeros((net["size"][q], T.M + H + CBIAS)) for q in net["pops"][1:]}
        Pcar = np.ones(T.M + H + CBIAS)
        L_PULSE = float(os.environ.get("TOY_L_PULSE", 1.0))
        rng_pulse = np.random.default_rng(5000 + seed)   # TOY_LOCAL_NORM: running power of each carrier, read by its own synapses
        if arm == "fblx":
            Bctx = {c: (Bfb if c == 0 else {q: v.copy() for q, v in Bfb.items()}) for c in range(NCTX)}
        if arm in ("fblin", "fblrate"):   # user 2026-12-20: links conditioned on the neuron's own local information
            KIN = 1 if arm == "fblrate" else int(os.environ.get("TOY_IN_K", 4))
            taus_f = np.array([float(x) for x in os.environ.get("TOY_IN_TAUS", os.environ.get("TOY_IN_TAU", "100")).split(",")])
            tau_m = 4000.0
            KF = KIN * len(taus_f)   # TOY_IN_TAUS "30,100,300": each group drive low-passed at every tau (user 2026-12-21)
            eta_u = float(os.environ.get("TOY_U_ETA", ETA_B))
            U_NORM = os.environ.get("TOY_U_NORM", "sum")   # "mean": normalise by the mean F^2 (rate independent of KF)
            TRUST = os.environ.get("TOY_TRUST", "") == "1"
            TRUST_TAU = float(os.environ.get("TOY_TRUST_TAU", 1000))
            rng_g = np.random.default_rng(4000 + seed)
            grp = {i: rng_g.integers(0, KIN, size=W.shape) for i, (src, tgt, W, _) in enumerate(net["conns"])}
            IN_GROUP = os.environ.get("TOY_IN_GROUP", "rand")
            if IN_GROUP in ("len", "len_i"):   # user 2026-12-20: compartments by connection length: long = crossing a layer
                lay = lambda p: 0 if p == "IN" else int(p[1:])   # (feedforward, incl. input), short = within the layer
                KIN = 2 if IN_GROUP == "len" else 3   # len_i: inhibitory (local) as its own third group
                KF = KIN * len(taus_f)
                grp = {i: np.full(W.shape, 2 if (IN_GROUP == "len_i" and src[0] == "I" and src != "IN")
                                  else int(lay(src) != lay(tgt)))
                       for i, (src, tgt, W, _) in enumerate(net["conns"])}
            if IN_GROUP == "ei":   # what the device already separates: excitatory (Isyn) vs inhibitory (ISynInh)
                KIN = 2
                KF = KIN * len(taus_f)
                grp = {i: np.full(W.shape, int(src[0] == "I" and src != "IN")) for i, (src, tgt, W, _) in enumerate(net["conns"])}
            if IN_GROUP == "src":   # groups by source kind (device-friendly): inh / recurrent / from below
                KIN = 3
                KF = KIN * len(taus_f)
                grp = {i: np.full(W.shape, 0 if src[0] == "I" else (1 if src == tgt else 2))
                       for i, (src, tgt, W, _) in enumerate(net["conns"])}
            Ufb = {q: np.zeros((net["size"][q], KF, T.M + H + CBIAS)) for q in Bfb}
            SHARED = os.environ.get("TOY_SHARED", "")   # "all" / "top" / "in" / "hid": which pops the broadcasts pool
            if SHARED == "ctxcode":   # user 2026-12-21: arbitrary slow state code; TOY_CODE_ACT active units of KIN
                rng_c = np.random.default_rng(7100 + seed)
                nact = int(os.environ.get("TOY_CODE_ACT", 2))
                Csh = {c: np.isin(np.arange(KIN), rng_c.choice(KIN, nact, replace=False)).astype(float) for c in range(NCTX)}
            elif SHARED == "drift":
                code_tau = float(os.environ.get("TOY_CODE_TAU", 400))
                rng_sd = np.random.default_rng(7200 + seed)
                xsh = rng_sd.standard_normal((B, KIN))
            elif SHARED:
                spops = {"all": net["pops"], "in": ["IN"], "top": [f"E{L}"],
                         "hid": [p for p in net["pops"] if p != "IN"]}[SHARED]
                rng_s = np.random.default_rng(7000 + seed)
                nsh = sum(net["size"][p] for p in spops)
                Psh = {p: rng_s.standard_normal((net["size"][p], KIN)) / np.sqrt(nsh) for p in spops}
            fbar = {q: np.zeros((B, net["size"][q], KIN, len(taus_f))) for q in Bfb}
            fmu = {q: np.zeros((net["size"][q], KF)) for q in Bfb}
            fvar = {q: np.ones((net["size"][q], KF)) for q in Bfb}
            Ep_t = {q: np.ones(net["size"][q]) for q in Bfb}
            Ec_t = {q: np.ones(net["size"][q]) for q in Bfb}
            alpha_t = {q: np.zeros(net["size"][q]) for q in Bfb}
            draw = {}
            REC = os.environ.get("TOY_REC", "")        # offline feature study: record Back, raw group drives, L, ctx
            rec_n, rec_every = int(os.environ.get("TOY_REC_N", 4000)), 2
            recd = {"ctx": [], "L": [], **{f"back_{q}": [] for q in Bfb if q[0] == "E"}, **{f"d_{q}": [] for q in Bfb if q[0] == "E"}}
        if arm == "fblr":   # user 2026-12-18: the bridge to e-prop - links start at random (e-prop's fixed feedback R on
            # the E layers, the same draw as the fa / fahop arms; I layers drawn alike) instead of 0, then learn as fbl
            rng_bi = np.random.default_rng(2000 + seed)
            sc = float(os.environ.get("TOY_BINIT", 1.0))
            for q in Bfb:
                Bfb[q][:, :T.M] = sc * (R[q] if q in R else rng_bi.normal(size=(net["size"][q], T.M)))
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
    if arm in BP:
        cbp = {q: np.zeros((B, net["size"][q])) for q in net["pops"][1:]}
        EL = f"E{L}"
    if arm == "bptt":
        EL = f"E{L}"
        bpw = BPTT_W or L + 3
        hist_bp = []   # per step: Delta list, psi of the plastic pops, presynaptic spikes z(t-1)
    in_info = float(os.environ.get("TOY_IN_INFO", 1.0))   # fraction of input neurons that carry the context
    if in_info < 1.0:
        rng_d = np.random.default_rng(3000 + seed)
        info_mask = rng_d.random(T.S * T.S) < in_info
        dstate = rng_d.random(T.S * T.S) < 0.5
    loss, acc, curve, align = [], [], [], {}
    for t in range(steps):
        if t == 0:   # TOY_CTX_RANDOM: each block's context drawn at random (else alternating, fully predictable)
            _nblk = steps // T.BLOCK + 2
            ctx_seq = (np.random.default_rng(7300 + seed).integers(0, 2, _nblk) if os.environ.get("TOY_CTX_RANDOM", "") == "1"
                       else np.arange(_nblk) % 2)
            if SELECT:
                ctx_seq = np.random.default_rng(7300 + seed).integers(0, NCTX, _nblk)
            L_DELAY = int(os.environ.get("TOY_L_DELAY", 0))   # carriers L reach the network L_DELAY steps late
            Lbuf = __import__("collections").deque(maxlen=L_DELAY + 1)
        ctx = int(ctx_seq[t // T.BLOCK])
        PH1 = int(os.environ.get("TOY_PHASE1", 0))   # user 2026-12-21: two phases - the feedback links (B, U) learn alone
        link_on = 1.0 if (PH1 == 0 or t < PH1) else 0.0   # for PH1 steps (hidden weights fixed), then freeze and the
        # hidden weights learn the task through the frozen (stationary) pathway; arms without links are unaffected
        RO_LAG = int(os.environ.get("TOY_RO_LAG", 0))   # delayed situation: the readout sign follows the context of
        ctx_ro = int(ctx_seq[max(t - RO_LAG, 0) // T.BLOCK])   # RO_LAG steps ago (the input shows the current one)
        if FLIPRO:
            net["Wo"] = Wo0 if ctx_ro == 0 else -Wo0
        if arm == "fblx":
            Bfb = Bctx[int(ctx_seq[max(t - L_DELAY, 0) // T.BLOCK]) if L_DELAY else ctx_ro]   # oracle: the carriers' context
        a, pnew, znew = T.step(net, z, ctx, rng)
        if fbl and DHAT.lstrip("x") in ("learn", "learnsign", "mlearn", "mlearnsign"):
            if t == 0:
                zbar_w = {q: np.full(net["size"][q], 0.1) for q in net["pops"]}
                abar_w = {q: np.zeros(net["size"][q]) for q in net["pops"]}
            for i, (src, tgt, W, _) in enumerate(net["conns"]):
                if src != "IN":
                    if DHAT.lstrip("x").startswith("m"):
                        learn_what_margin(i, W, z[src], p[src], a[tgt], abar_w[tgt])
                    else:
                        learn_what(i, W, z[src], p[src], pnew[tgt], znew[tgt], zbar_w[tgt])
            for q in a:
                if q in abar_w:
                    abar_w[q] = 0.999 * abar_w[q] + 0.001 * a[q].mean(0)
            for q in net["pops"]:
                if q in znew:
                    zbar_w[q] = 0.999 * zbar_w[q] + 0.001 * znew[q].mean(0)
        rin = T.in_rate(ctx)
        if in_info < 1.0:   # distractors: inputs outside the informative set follow their own slow random on/off state
            flip = rng_d.random(dstate.shape) < 1.0 / T.BLOCK
            dstate[flip] = ~dstate[flip]
            rin = np.where(info_mask, rin, np.where(dstate, 0.4, 0.05))
        pnew["IN"] = np.broadcast_to(rin, (B, T.S * T.S))
        znew["IN"] = (rng.random((B, T.S * T.S)) < rin).astype(T.DT)
        po = T.p_out(net, z)
        if SELECT:
            p0 = po[:, 0]
            act = (rng_sel.random(B) < p0).astype(float)                 # 1 = commit
            qc = 1.0 if sel_good(ctx) else -1.0
            adv = act * qc - p0 * qc                                      # Q(c, a) - V(c)
            if PH1_CAR == "reward" and PH1 and t < PH1:   # user's design: phase 1 carriers = the TD error of a one-step
                rew = act * qc + SEL_RNOISE * rng_sel.standard_normal(B)   # task (noisy reward - learned baseline)
                adv = rew - sel_base                                       # the pathway learns on these; the table
                sel_base += 0.01 * (rew.mean() - sel_base)                 # takes over in phase 2
            elif PH1_CAR == "random" and PH1 and t < PH1:   # task-free pathway: random carriers
                adv = rng_sel.standard_normal(B)
            err = np.zeros_like(po)
            err[:, 0] = adv * (act - p0)
            opt = 1.0 if sel_good(ctx) else 0.0
            loss.append(float(((p0 - opt) ** 2).mean()))
            acc.append(float(((p0 > 0.5) == (opt > 0.5)).mean()))
        else:
            err = target(ctx)[None] - po                            # (B, M)
            loss.append(float((err ** 2).mean()))
            tc = int(np.argmax(target(ctx)))   # the output the target favours (TOY_FLIPRO: always output 0)
            acc.append(float((po[:, tc] > po[:, 1 - tc]).mean()))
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
        if arm in BP:
            Dc = [(src, tgt, delta(W, z[src], a[tgt])) for (src, tgt, W, _) in net["conns"] if src != "IN"]
            ao = z[EL] @ net["Wo"].T
            inj = np.einsum("bmj,bm->bj", delta(net["Wo"], z[EL], ao), err)
            cin = {q: np.zeros_like(v) for q, v in cbp.items()} if arm == "bp" else cbp
            for _ in range(L + 3 if arm == "bp" else 1):
                nb = {q: np.zeros_like(v) for q, v in cbp.items()}
                for (src, tgt, D) in Dc:
                    nb[src] += np.einsum("bkj,bk->bj", D, cin[tgt])
                nb[EL] += inj
                cin = nb
            cbp = cin
        if arm == "bptt":
            Dc = [(src, tgt, delta(W, z[src], a[tgt]).astype(np.float32)) for (src, tgt, W, _) in net["conns"] if src != "IN"]
            hist_bp.append((Dc, {q: p[q] * (1 - p[q]) / T.NOISE for q in lpops}, {q: zprev[q] for q in net["pops"]}))
            if len(hist_bp) > bpw:
                hist_bp.pop(0)
            ao = z[EL] @ net["Wo"].T
            c = {q: np.zeros((B, net["size"][q]), np.float32) for q in net["pops"][1:]}
            c[EL] += np.einsum("bmj,bm->bj", delta(net["Wo"], z[EL], ao), err).astype(np.float32)
            cred = [c]   # cred[k]: credit of the spikes of step t - k
            for k in range(1, len(hist_bp)):
                Dk = hist_bp[-1 - k][0]
                nb = {q: np.zeros_like(v) for q, v in c.items()}
                for (src, tgt, D) in Dk:
                    nb[src] += np.einsum("bkj,bk->bj", D, c[tgt])
                c = nb
                cred.append(c)
            bnorm = {q: np.sqrt(sum((ck[q] ** 2).mean() for ck in cred)) + 1e-12 for q in lpops}
        if fbl:
            dmask = (rng.random((B, 1)) < task_q) if task_q < 1.0 else np.ones((B, 1), bool)
            errT = err * dmask                                                  # the task error that reaches the net
            Lall = errT
            if H:
                ah = z[sp_l] @ Wh.T + bh
                ph = T.sig(ah / T.NOISE)
                if sp_retarget:   # every input keeps its own low-pass and relevance; dendrites re-pick targets by relevance
                    ybar_all += (znew[tgt_pop] - ybar_all) / max(sp_tau, 1.0)
                    yall_mu += (ybar_all.mean(0) - yall_mu) / sp_rel_tau
                    rel_all += (np.einsum("bi,bm->im", ybar_all - yall_mu, errT) / B - rel_all) / sp_rel_tau
                    if t > T.WARM and t % sp_retarget == 0:
                        Ra = np.sqrt((rel_all ** 2).sum(1)) + 1e-12
                        h_idx = rng_h.choice(len(Ra), H, replace=True, p=Ra / Ra.sum())
                    ynext = ybar_all[:, h_idx]
                else:
                    ynext = (rng_h.random((B, H)) < 0.2).astype(float) if sp_tgt == "rand" else znew[tgt_pop][:, h_idx]
                    if sp_tau > 0:
                        ybar += (ynext - ybar) / sp_tau
                        ynext = ybar
                eh = ynext - ph                                       # next-step prediction error of each head
                if vmask.any():   # value dendrites (user 2026-12-13: local reward prediction, many value heads with
                    # their own discounts): linear v = ah, TD error of the previous step d = r + g v(t) - v(t-1), where
                    # r is the delivered reward (-|err|^2 / 2 on delivered steps, / q: unbiased); d (rms-normalised) is
                    # their error / source signal
                    r_obs = (-0.5 * (err ** 2).sum(1, keepdims=True)) * dmask / task_q
                    v = ah[:, vmask]
                    if sp_vdirect:   # user 2026-12-13: delay-free - regress v directly on the low-pass of the reward
                        rbar_v += (r_obs - rbar_v) / vtau[None]
                        d = rbar_v - v
                        Wh[vmask] += sp_eta_v * (d.T @ z[sp_l]) / B * Wmask[vmask]
                        bh[vmask] += sp_eta_v * d.mean(0)
                        d_rms += ((d ** 2).mean(0) - d_rms) / 1000.0
                        eh[:, vmask] = 0.2 * d / np.sqrt(d_rms + 1e-12)
                    elif v_prev is not None:
                        d = r_prev + gam[None] * v - v_prev
                        Wh[vmask] += sp_eta_v * (d.T @ zsp_prev) / B * Wmask[vmask]
                        bh[vmask] += sp_eta_v * d.mean(0)
                        d_rms += ((d ** 2).mean(0) - d_rms) / 1000.0
                        eh[:, vmask] = 0.2 * d / np.sqrt(d_rms + 1e-12)
                    else:
                        eh[:, vmask] = 0.0
                    v_prev, r_prev, zsp_prev = v, r_obs, z[sp_l].copy()
                eh_learn = np.where(vmask[None], 0.0, eh)   # value dendrites learn by TD above
                if sp_host and sp_dend:   # host k's slow mean task credit^2 (the task columns of its learned feedback)
                    ct = np.einsum("jm,bm->bj", Bfb[sp_l][:, :T.M], errT)
                    host_c2 += ((ct ** 2).mean(0) - host_c2) / sp_rel_tau
                    eh = eh * (host_c2 / (host_c2.mean() + 1e-30))[None]
                if sp_bw and sp_dend:
                    bw = (Bfb[sp_l][:, :T.M] ** 2).sum(1)
                    eh = eh * (bw / (bw.mean() + 1e-30))[None]
                if sp_rel:   # targeted prediction: weight each error by its target's relevance to the task
                    ymu += (ynext.mean(0) - ymu) / sp_rel_tau
                    rel_cov += (np.einsum("bh,bm->hm", ynext - ymu, errT) / B - rel_cov) / sp_rel_tau
                    Rrel = np.sqrt((rel_cov ** 2).sum(1))
                    eh = eh * (Rrel / (Rrel.mean() + 1e-12))[None]
                Lall = np.concatenate([errT, sp_w * eh], 1)
            if CBIAS:
                Lall = np.concatenate([Lall, np.ones((B, 1))], 1)
            if L_DELAY:   # delayed carriers: everything else (flip effects, eligibility, features) is current
                Lbuf.append(Lall.copy())
                Lall = Lbuf[0] if len(Lbuf) == L_DELAY + 1 else np.zeros_like(Lall)
            if L_PULSE < 1.0:   # snake-like pulsed carriers: present on a random fraction of steps (rescaled by 1/p)
                Lall = Lall * ((rng_pulse.random((B, 1)) < L_PULSE) / L_PULSE)
            Cf = {q: np.einsum("jm,bm->bj", Bfb[q], Lall) for q in Bfb}          # C_j = B_j . L (fast)
            if arm in ("fblin", "fblrate"):   # C_j += sum_k f_jk U_jk . L, f = centred slow features of j's own inputs
                if SHARED == "ctxcode":   # arbitrary fixed sparse code per context (same for the whole batch)
                    shared_d = np.repeat(Csh[ctx_ro if os.environ.get("TOY_CODE_LAG", "") == "1" else ctx][None], B, 0)
                elif SHARED == "drift":   # slow random code unrelated to the context (OU, tau TOY_CODE_TAU)
                    xsh += -xsh / code_tau + np.sqrt(2.0 / code_tau) * rng_sd.standard_normal(xsh.shape)
                    shared_d = xsh
                elif SHARED:
                    shared_d = sum(z[p] @ Psh[p] for p in Psh)                 # (B, KIN)
                for q in Bfb:
                    if os.environ.get("TOY_IN_ORACLE", "") == "1":   # diagnostic: the context itself as the feature
                        d = np.full((B, net["size"][q], KIN), 2.0 * ctx - 1.0)
                    elif SHARED:   # user 2026-12-21: shared situation signals - K broadcast random projections of
                        d = np.repeat(shared_d[:, None, :], net["size"][q], 1)   # population spikes, same for all
                    elif arm == "fblrate":
                        d = z[q][:, :, None]
                    else:
                        d = np.zeros((B, net["size"][q], KIN))
                        for i, (src, tgt, W, _) in enumerate(net["conns"]):
                            if tgt == q:
                                for k in range(KIN):
                                    d[:, :, k] += z[src] @ (W * (grp[i] == k)).T
                    if int(os.environ.get("TOY_BLANK_LAYER", 0)) == T.layer_of(q):   # bottleneck test: this
                        d = np.zeros_like(d)                                          # layer's features say nothing
                    draw[q] = d
                    fbar[q] += (d[..., None] - fbar[q]) / taus_f
                    ff = fbar[q].reshape(B, net["size"][q], KF)
                    fmu[q] += (ff.mean(0) - fmu[q]) / tau_m
                    fvar[q] += (((ff - fmu[q][None]) ** 2).mean(0) - fvar[q]) / tau_m
                fin = {q: (fbar[q].reshape(B, net["size"][q], KF) - fmu[q][None]) / np.sqrt(fvar[q][None] + 1e-6)
                       for q in Bfb}
                Cpl = dict(Cf)   # plain part (B . L), for the trust gate
                for q in Bfb:
                    Cf[q] = Cf[q] + np.einsum("bjk,jkm,bm->bj", fin[q], Ufb[q], Lall)
            send = Cf
            if arm in ("fblin", "fblrate") and TRUST:   # user 2026-12-20: use the conditioned part only as far as it
                # has been shown to reduce the error: alpha = clip((E_plain - E_cond) / E_plain, 0, 1), per neuron
                # (errors measured on Back below, one step late); U and B still learn on the full prediction
                send = {q: Cpl[q] + alpha_t[q][None] * (Cf[q] - Cpl[q]) for q in Bfb}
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
            for i, (src, tgt, W, _) in enumerate(net["conns"]):
                if src != "IN":
                    back[src] += np.einsum("bkj,bk->bj", delta_fb(W, z[src], a[tgt], key=i), send[tgt])
            ao = z[EL] @ net["Wo"].T
            back[EL] += np.einsum("bmj,bm->bj", delta_fb(net["Wo"], z[EL], ao), errT)
            if H:
                Dh = delta(Wh, z[sp_l], ah)
                if vmask.any():
                    Dh[:, vmask, :] = Wh[vmask][None]   # linear value readout: the flip effect is the weight itself
                back[sp_l] += np.einsum("bhj,bh->bj", Dh, sp_w * eh)
                Wh += sp_eta * (eh_learn.T @ z[sp_l] / B) * Wmask
                bh += sp_eta * eh_learn.mean(0)
            if LOCAL_NORM:   # user 2026-12-20: no neuron-level normalisation - each link synapse divides by the running
                # power of its OWN presynaptic carrier (diagonal normalisation), not by the sum over the neuron's links
                Pcar += ((Lall ** 2).mean(0) - Pcar) / 1000.0
                nl = ((Pcar[None] + Lall ** 2) if LOCAL_NORM_INST else (Pcar[None] + 0 * Lall))[:, None, :] + 1e-6
                # LOCAL_NORM_INST: + the synapse's own instantaneous L^2 (bounds the step when the carrier is sparse)
            else:
                nl = (Lall ** 2).sum(1)[:, None, None] + 1e-6
            for q in Bfb:
                fb_opt(("B", q), Bfb[q], np.mean((back[q] - Cf[q])[:, :, None] * Lall[:, None, :] / nl, 0), ETA_B * link_on,
                       np.mean(np.broadcast_to(Lall[:, None, :] ** 2 / nl, (B,) + Bfb[q].shape), 0))
            if arm in ("fblin", "fblrate"):   # same residual, NLMS on the feature x carrier regressor
                if TRUST:
                    for q in Bfb:
                        Ep_t[q] += (((back[q] - Cpl[q]) ** 2).mean(0) - Ep_t[q]) / TRUST_TAU
                        Ec_t[q] += (((back[q] - Cf[q]) ** 2).mean(0) - Ec_t[q]) / TRUST_TAU
                        alpha_t[q] = np.clip((Ep_t[q] - Ec_t[q]) / (Ep_t[q] + 1e-12), 0.0, 1.0)
                for q in Bfb:
                    if LOCAL_NORM:   # per feature x carrier: the features are standardised (<F^2> = 1), so only the
                        nf = nl[:, :, None, :]   # carrier's own power remains (nl: (B, 1, Mc))
                        if os.environ.get("TOY_U_FINST", "") == "1":   # + each feature's own instantaneous F^2 (local:
                            nf = nf * (1.0 + fin[q] ** 2)[:, :, :, None]   # one compartment's value; damps outliers)
                    else:
                        f2 = (fin[q] ** 2).sum(2) if U_NORM == "sum" else (fin[q] ** 2).mean(2)   # mean: eta per feature
                        nf = nl[:, :, :, None] * (f2[:, :, None, None] + 1e-6)
                    fb_opt(("U", q), Ufb[q], np.mean((back[q] - Cf[q])[:, :, None, None] * fin[q][:, :, :, None]
                                                     * Lall[:, None, None, :] / nf, 0), eta_u * link_on,
                           np.mean(fin[q][:, :, :, None] ** 2 * Lall[:, None, None, :] ** 2 / nf, 0))
                if REC and t >= steps - rec_n and t % rec_every == 0:
                    recd["ctx"].append(ctx); recd["L"].append(Lall.astype(np.float32))
                    for q in Bfb:
                        if q[0] == "E":
                            recd[f"back_{q}"].append(back[q].astype(np.float32)); recd[f"d_{q}"].append(draw[q].astype(np.float32))
        if t in eval_steps:
            z0 = {q: z[q][:1] for q in net["pops"]}
            a0 = {q: a[q][:1] for q in a}
            Cj = jac_credit(net, z0, a0, Sbar, [f"E{l}" for l in layers])
            for l in layers:
                J = T.truth(net, {q: z0[q][0] for q in z0}, ctx, f"E{l}", L - l + 5, rng)
                align.setdefault("jac", {}).setdefault(l, []).append(T.cos(Cj[f"E{l}"][0], J))
                align.setdefault("fa", {}).setdefault(l, []).append(T.cos(R[f"E{l}"], J))
                if fbl:
                    align.setdefault("online", {}).setdefault(l, []).append(T.cos(Bfb[f"E{l}"][:, :T.M], J))
                if arm in ONLINE:
                    Jp = J if arm == "vec" else (J @ (np.ones(T.M) if arm == "sc_one" else err[0]))[:, None]
                    align.setdefault("online", {}).setdefault(l, []).append(T.cos(msg[f"E{l}"][0], Jp))
        sched = ORACLE_EVERY == 0 or t % ORACLE_EVERY == 0
        if arm == "oracle" and t >= T.WARM and sched:
            rng_o = np.random.default_rng(seed * 7919 + t)
            Cor = {}
            for q in lpops:
                lq = int(q[1:])
                Cor[q] = np.zeros((B, net["size"][q]))
                for b in range(min(ORACLE_B, B)):
                    J = T.truth(net, {qq: z[qq][b] for qq in net["pops"]}, ctx, q, L - lq + 5, rng_o)
                    Cor[q][b] = J @ err[b]
        if arm != "frozen" and t >= T.WARM and sched and (PH1 == 0 or t >= PH1 or not fbl):
            if arm in ("jac", "jac+fa"):
                Cj = jac_credit(net, z, a, Sbar, lpops)
            elif arm in ("fahop", "fa+hop"):   # user 2026-12-18: e-prop with a first hop - the exact flip hop into the targets'
                # FIXED random feedback (no learning of the feedback); the top layer hops into the outputs' error
                Cj = jac_credit(net, z, a, {k: (R[k] if k in R else np.zeros_like(v)) for k, v in Sbar.items()}, lpops)
            for i in plastic_conns:
                src, tgt, W, m = net["conns"][i]
                if arm == "oracle":
                    Ls = Cor[tgt]
                if arm == "bptt":
                    dW = 0.0
                    for k, ck in enumerate(cred):
                        _, psik, zpk = hist_bp[-1 - k]
                        dW = dW + ((ck[tgt] / bnorm[tgt]) * psik[tgt]).T @ zpk[src] / B
                    W += eta * dW * m
                    np.clip(W, -WMAX if SIGNED else 0.0, WMAX, out=W)
                    if src == tgt:
                        np.fill_diagonal(W, 0.0)
                    continue
                if arm in BP:
                    Ls = unit(cbp[tgt])
                elif fbl:
                    Ls = unit(Cf[tgt] if arm == "fbl_c" else back[tgt])
                elif arm in ONLINE:
                    Cu = unit(msg[tgt])
                    Ls = (np.einsum("bkc,bc->bk", Cu, err) if arm == "vec" else
                          Cu[..., 0] * (err.sum(1)[:, None] if arm == "sc_one" else 1.0))
                elif arm in ("jac", "fahop"):
                    C = unit(Cj[tgt])
                elif arm == "fa+hop":   # user 2026-12-18: e-prop's own fixed feedback PLUS the propagated hop
                    C = unit(unit(R[tgt])[None] + unit(Cj[tgt]))
                elif arm == "fa":
                    C = np.broadcast_to(unit(R[tgt]), (B,) + R[tgt].shape)
                elif arm != "oracle":     # jac+fa (the oracle's Ls is set above)
                    C = unit(unit(Cj[tgt]) + unit(R[tgt])[None])
                if arm not in ONLINE and not fbl and arm not in BP and arm != "oracle":
                    Ls = np.einsum("bkm,bm->bk", C, err)
                psi = p[tgt] * (1 - p[tgt]) / T.NOISE
                if ORACLE_EVERY:    # sparse schedule: only the first ORACLE_B elements, credit scaled on them
                    nb_ = min(ORACLE_B, B)
                    Lsub = Ls[:nb_]
                    Lsub = Lsub / (np.sqrt((Lsub ** 2).mean()) + 1e-12)
                    dW = (Lsub * psi[:nb_]).T @ zprev[src][:nb_] / nb_
                else:
                    dW = (Ls * psi).T @ zprev[src] / B
                W += eta * dW * m
                np.clip(W, -WMAX if SIGNED else 0.0, WMAX, out=W)   # TOY_SIGNED=1: no sign constraint (Dale off)
                if src == tgt:
                    np.fill_diagonal(W, 0.0)
        if (t + 1) % WIN == 0:
            curve.append((float(np.mean(loss[-WIN:])), float(np.mean(acc[-WIN:]))))
        zprev, z, p = z, znew, pnew
    if fbl and arm in ("fblin", "fblrate") and REC:
        np.savez_compressed(f"{REC}/rec_{arm}_L{L}_{plastic}_s{seed}.npz", **{k: np.array(v) for k, v in recd.items()})
    rate = float(np.mean([z[f"E{l}"].mean() for l in range(1, L + 1)]))
    if WHAT:
        cw = [float(np.corrcoef(WHAT[i][W != 0], W[W != 0])[0, 1]) for i, (src, tgt, W, _) in enumerate(net["conns"])
              if i in WHAT and (W != 0).sum() > 2]
        print(f"    corr(What, W) per connection: " + " ".join(f"{v:+.2f}" for v in cw), flush=True)
    return dict(curve=curve, align={k: {l: v for l, v in d.items()} for k, d in align.items()}, rate=rate)


def _run_job(j):
    return j, run(j)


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
    res = {}
    with Pool(min(len(jobs), int(__import__("os").environ.get("TOY_POOL", 22)))) as pool:
        for j, o in pool.imap_unordered(_run_job, jobs):
            res[(j[1], j[6], j[0])] = o
            c = np.array(o["curve"])
            nb = len(c)
            print(f"[done] L {j[1]} {j[6]} seed {j[0]}: acc last 20% {c[int(0.8 * nb):, 1].mean():.3f}  "
                  f"({len(res)}/{len(jobs)})", flush=True)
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
