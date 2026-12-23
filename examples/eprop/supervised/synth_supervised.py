"""Supervised tasks with synthetic e-prop (user 2026-12-23): does the learned feedback (flip effect + NLMS links,
relayed layer by layer) train a deep RSNN on a supervised loss?

The modular compiler's synthetic e-prop only exists in its RL mode, so the supervised loss is fed through the RL
machinery: the policy head is the "generic" head (host-staged PG) and its PG is the output error y - y* of the step
(the gradient of the squared error w.r.t. the output, staged after step t, consumed at t + 1); every TD error is fixed
at 1 (compiler tde_fixed), the hidden trace lambda is 0 (the error is not delayed: dW = E e_filtered each step, plain
online e-prop) and the readout trace lambda is 0 too. The value head is required by RL mode and is frozen.

Tasks
  sines: 3 outputs, each a sum of 3 sines (2, 3, 5 Hz, random amplitudes / phases) over a 1000-step period; 20
         Poisson inputs in 5 groups, one group active per 200 steps (the e-prop pattern-generation task).
  mnist: latency/rate-coded MNIST, one digit per 100 steps (Poisson rates from the pixels), the error is the
         softmax output minus the one-hot label over the last 50 steps; accuracy from the summed output there.

Rules (--rule)
  eprop_rand: e-prop, random feedback into the lower layers, symmetric into the top layer (the Snake e-prop setup)
  synth:      synthetic e-prop: the top layer is the feedback source (e-prop on the readout's symmetric feedback);
              every lower layer learns from relayed learned links (jacobian r = 4, relay, 4 channels, flip-aligned)
  top:        only the top layer and the readout learn (the lower layers' input weights frozen) - the control

Voting head (--pools, user 2026-12-23: the Snake motor-pool setup, so there is no symmetric e-prop): the top layer's
neurons are split into fixed pools whose votes are the outputs, through fixed weights (train_readout off): regression
(sines) uses two pools per output, y_k = gain (r_k+ - r_k-); classification (MNIST) one pool per class, softmax over
the votes. The output's error reaches each pool neuron through a fixed feedback connection along the same membership
(weight = its vote weight): the exact gradient w.r.t. its filtered spikes, the regression / classification surrogate.
With pools, eprop_rand = the pools learn from that signal and the lower layers from random feedback; synth = the
pools are the feedback sources; top = only the pools learn.

Usage (from examples/eprop):
  python supervised/synth_supervised.py --task sines --rule synth --layers 3 --steps 300000 --out OUT.json
"""
import argparse
import json
import time

import numpy as np

from ml_genn import Connection, Network, Population
from ml_genn.compilers import PolicyTypes
from ml_genn.compilers.eprop import EPropCompiler
from ml_genn.compilers.eprop_compiler import default_params
from ml_genn.connectivity import Dense, Explicit, FixedProbability
from ml_genn.initializers import Normal
from ml_genn.neurons import AdaptiveLeakyIntegrateFire, LeakyIntegrate, PoissonInput
from ml_genn.optimisers import Adam

p = argparse.ArgumentParser()
p.add_argument("--task", choices=("sines", "upsines", "csines", "subsines", "mnist", "lmnist"), default="sines")
p.add_argument("--dense", action="store_true", help="dense connections, weights sd 1/sqrt(N) (upstream ml_genn's examples)")
p.add_argument("--beta", type=float, default=0.0174, help="ALIF adaptation strength (0: LIF-like)")
p.add_argument("--c_reg", type=float, default=0.0, help="firing-rate regulariser (f_target 10 Hz)")
p.add_argument("--pools", action="store_true", help="voting head: the top layer's neurons are fixed output pools")
p.add_argument("--cue_steps", type=int, default=0, help="csines: the parameters are shown for this many steps only (0: the whole trial)")
p.add_argument("--pop_code", type=int, default=10, help="csines: input neurons per parameter (Gaussian / circular tuning)")
p.add_argument("--n_comp", type=int, default=4, help="subsines: number of sine components / input groups")
p.add_argument("--top_extra", default="{}", help="synth: JSON overrides of the top layer's rule (diagnostics)")
p.add_argument("--clock", choices=("pulse", "frozen", "poisson"), default="pulse",
               help="subsines clock: upstream's synchronous pulses every 10 ms, a frozen Poisson pattern (drawn once, "
                    "replayed every trial) or fresh Poisson; all at 0.1 per ms in the group's 200 ms window")
p.add_argument("--clock_n", type=int, default=0, help="subsines: clock neurons per group (0: 20 for poisson, else 4)")
p.add_argument("--w_scale", type=float, default=1.0, help="scale of every hidden / input weight's initial s.d.")
p.add_argument("--rec_scale", type=float, default=1.0, help="extra scale of the recurrent weights' initial s.d.")
p.add_argument("--spike_cost", type=float, default=0.0, help="spike_cost_det of every hidden rule (0: off)")
p.add_argument("--spike_band", type=float, nargs=2, default=None, help="spike_cost_band lo hi, spikes per step")
p.add_argument("--clock_groups", type=int, default=5, help="subsines: clock groups (windows of 1000 / G ms)")
p.add_argument("--clock_shape", choices=("box", "gauss"), default="box",
               help="subsines clock rate profile: on in the group's window, or a Gaussian bump (s.d. = window) at its centre")
p.add_argument("--only", type=int, default=-1, help="subsines: train on component k alone (one fixed pattern, no held-out)")
p.add_argument("--holdout", type=int, default=3, help="subsines: component subsets never trained on (evaluated)")
p.add_argument("--eval_every", type=int, default=10, help="subsines: every this many trials is a held-out evaluation trial")
p.add_argument("--gain", type=float, default=2.0, help="pools: vote gain (output = gain x mean filtered pool spikes)")
p.add_argument("--gap", type=int, default=20, help="lmnist: silent steps after each digit")
p.add_argument("--rule", choices=("eprop_rand", "synth", "top"), default="synth")
p.add_argument("--layers", type=int, default=3)
p.add_argument("--hidden", type=int, default=256)
p.add_argument("--steps", type=int, default=300_000)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--log_sigma", type=float, default=-4.0, help="ln of the soma noise scale (synth)")
p.add_argument("--rate", type=float, default=0.1, help="active input rate per step")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--update_every", type=int, default=0,
               help="apply the optimiser once every this many periods (digits / sine cycles); gradients sum in between. 0: every step")
p.add_argument("--out", default=None)
p.add_argument("--log_every", type=int, default=10_000)
args = p.parse_args()
rng = np.random.default_rng(args.seed)

# ---------------- task ----------------
if args.task == "sines":
    N_IN, N_OUT, PERIOD = 20, 3, 1000
    t = np.arange(PERIOD)
    freq = np.array([2.0, 3.0, 5.0]) * 2.0 * np.pi / 1000.0
    ampl = rng.uniform(0.5, 2.0, (N_OUT, 3))
    phase = rng.uniform(0, 2 * np.pi, (N_OUT, 3))
    Y_STAR = np.stack([(ampl[i] * np.sin(np.outer(t, freq) + phase[i])).sum(1) for i in range(N_OUT)], 1)
    Y_STAR /= np.abs(Y_STAR).max()           # targets in [-1, 1]
    GROUP = np.arange(N_IN) // 4

    def input_rates(step):
        return (GROUP == (step % PERIOD) // 200).astype(np.float32) * args.rate
elif args.task == "upsines":
    # upstream ml_genn examples/eprop/pattern_recognition.py, exactly: np.random.seed(0) phases then amplitudes,
    # frequencies 2, 3, 5 x pi / 1000 per step, target sum_c ampl sin(w t) + phase (the phase is an offset there);
    # here each target's mean is removed (RL mode's head trains no output bias; R2 is measured around the mean).
    # Deterministic input: 5 groups of 4, group g spikes every 10 ms in [200 g, 200 g + 200); then a silent gap
    # (no error) standing in for upstream's reset between trials
    N_IN, N_OUT, PRES = 20, 3, 1000
    PERIOD = PRES + args.gap
    _r = np.random.RandomState(0)
    ophase = _r.random_sample((N_OUT, 3)) * 2.0 * np.pi
    oampl = 0.5 + _r.random_sample((N_OUT, 3)) * 1.5
    sins = np.sin(np.outer(np.arange(PRES), np.multiply([2.0, 3.0, 5.0], np.pi / 1000.0)))
    Y_STAR = np.stack([(oampl[i] * sins).sum(1) + ophase[i].sum() for i in range(N_OUT)], 1)
    Y_STAR -= Y_STAR.mean(0)
    if args.pools:              # pool rates cover a bounded range: targets in [-1, 1] (R2 is scale-free)
        Y_STAR /= np.abs(Y_STAR).max()
    GROUP = np.arange(N_IN) // 4
    ZERO = np.zeros(N_IN, np.float32)

    def input_rates(step):
        ph = step % PERIOD
        if ph >= PRES or ph % 10:
            return ZERO
        return (GROUP == ph // 200).astype(np.float32) * 50.0     # p(spike) ~ 1
elif args.task == "csines":
    # conditioned sines (user 2026-12-23: sines that depend on the input): every trial draws amplitudes a_c in
    # [0.5, 2] and phases phi_c in [0, 2 pi) for 2, 3, 5 Hz; the target is sum_c a_c sin(w_c t + phi_c) / 6 (in
    # [-1, 1]). Input: the parameters population-coded (pop_code neurons each: Gaussian tuning over the amplitude
    # range, circular tuning over the phase; Poisson, peak rate --rate per step), shown for the whole trial or the
    # first cue_steps; plus upstream's clock (5 groups of 4, group g spikes every 10 ms in [200 g, 200 g + 200)).
    # The output needs a_c cos(phi_c), a_c sin(phi_c) (nonlinear in the code) times time signals; every trial is new
    # (the running R2 is on unseen parameters). Then a silent gap (no error).
    N_OUT, PRES, NPC = 1, 1000, args.pop_code
    N_CLK, N_PAR = 20, 6 * NPC
    N_IN = N_CLK + N_PAR
    PERIOD = PRES + args.gap
    W = np.array([2.0, 3.0, 5.0]) * 2.0 * np.pi / 1000.0
    TT = np.arange(PRES)
    GROUP = np.arange(N_CLK) // 4
    a_cent = np.linspace(0.5, 2.0, NPC); a_w = (2.0 - 0.5) / (NPC - 1)
    p_cent = np.arange(NPC) * 2.0 * np.pi / NPC
    ZERO = np.zeros(N_IN, np.float32)
    TRIAL = {"k": -1}

    def _trial(k):
        if TRIAL["k"] != k:
            r = np.random.default_rng(args.seed * 1_000_003 + k)
            a, phi = r.uniform(0.5, 2.0, 3), r.uniform(0.0, 2.0 * np.pi, 3)
            code = np.concatenate([np.exp(-0.5 * ((a[c] - a_cent) / a_w) ** 2) for c in range(3)]
                                  + [np.exp(2.0 * (np.cos(phi[c] - p_cent) - 1.0)) for c in range(3)])
            TRIAL.update(k=k, code=(code * args.rate).astype(np.float32),
                         y=(np.sin(np.outer(TT, W) + phi) * a).sum(1)[:, None] / 6.0)
        return TRIAL

    def input_rates(step):
        ph = step % PERIOD
        if ph >= PRES:
            return ZERO
        tr = _trial(step // PERIOD)
        out = np.zeros(N_IN, np.float32)
        if args.clock == "pulse":
            if ph % 10 == 0:
                out[:N_CLK] = (RATE[ph] > 0.05) * 50.0
        elif args.clock == "frozen":
            out[:N_CLK] = FROZEN[ph] * 50.0           # p(spike) ~ 1 where the frozen pattern spikes
        else:
            out[:N_CLK] = RATE[ph]
        if args.cue_steps == 0 or ph < args.cue_steps:
            out[N_CLK:] = tr["code"]
        return out
elif args.task == "subsines":
    # composed sines (user 2026-12-23): K fixed components c_k(t) = a_k sin(w_k t + phi_k) (1, 2, 3, 5, 7, ... Hz,
    # random phases / amplitudes in [0.5, 2], seed 0); each trial switches a random subset on (each component with
    # p 0.5, never the empty set) and its input groups fire (pop_code Poisson neurons per component at --rate,
    # whole trial or the first cue_steps) with upstream's clock; the target is sum_{k on} c_k(t) / sum_k a_k.
    # The output needs (input group on) x (time signal) per component: an AND of the code and the clock.
    # --holdout subsets never appear in training; every eval_every-th trial is one of them, with no error signal.
    N_OUT, PRES, NPC, K = 1, 1000, args.pop_code, args.n_comp
    G_CLK = args.clock_groups
    N_CLK = G_CLK * (args.clock_n or (20 if args.clock == "poisson" else 4))
    N_IN = N_CLK + K * NPC
    PERIOD = PRES + args.gap
    _r = np.random.RandomState(0)
    # components = single sines (user 2026-12-23): component k is a_k sin(w_k t + phi_k) at upstream
    # pattern_recognition's frequencies 2, 3, 5 (then 7, 11, ...) x pi / 1000 per step, RandomState(0) amplitudes
    # in [0.5, 2] and phases; a subset's target is the sum of its sines. Scaled so any composition stays in [-1, 1]
    _w = np.multiply([2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0][:K], np.pi / 1000.0)
    _ph = _r.random_sample(K) * 2.0 * np.pi
    _am = 0.5 + _r.random_sample(K) * 1.5
    COMP = np.sin(np.outer(np.arange(PRES), _w) + _ph) * _am        # (T, K)
    COMP -= COMP.mean(0)
    COMP /= max(np.abs(COMP[:, [(m >> k) & 1 == 1 for k in range(K)]].sum(1)).max() for m in range(1, 2 ** K))
    SUBSETS = [np.array([(m >> k) & 1 for k in range(K)], bool) for m in range(1, 2 ** K)]
    _r.shuffle(SUBSETS)
    HOLD, TRAIN_SUBS = SUBSETS[:args.holdout], SUBSETS[args.holdout:]
    if args.only >= 0:          # one pattern alone (= upstream's task with a constant cue)
        args.holdout = 0
        HOLD, TRAIN_SUBS = [], [np.arange(K) == args.only]
    GROUP = np.arange(N_CLK) // (N_CLK // G_CLK)
    ZERO = np.zeros(N_IN, np.float32)
    TRIAL = {"k": -1}
    _wl = PRES / G_CLK
    if args.clock_shape == "gauss":   # rate profile per (ms, clock neuron), peak 0.1 per ms
        RATE = 0.1 * np.exp(-0.5 * ((np.arange(PRES)[:, None] - (GROUP[None, :] + 0.5) * _wl) / _wl) ** 2)
    else:
        RATE = 0.1 * (GROUP[None, :] == (np.arange(PRES) // _wl)[:, None].astype(int))
    # frozen clock: one Bernoulli(1 - exp(-0.1)) draw per (ms, neuron) inside the group's window, fixed (seed 12345)
    FROZEN = np.random.RandomState(12345).random_sample(RATE.shape) < 1.0 - np.exp(-RATE)
    print("subsines: held-out subsets", [np.flatnonzero(m).tolist() for m in HOLD], flush=True)

    def _trial(k):
        if TRIAL["k"] != k:
            r = np.random.default_rng(args.seed * 1_000_003 + k)
            ev = args.holdout > 0 and (k + 1) % args.eval_every == 0
            m = (HOLD if ev else TRAIN_SUBS)[r.integers(len(HOLD) if ev else len(TRAIN_SUBS))]
            TRIAL.update(k=k, eval=ev, code=(np.repeat(m, NPC) * args.rate).astype(np.float32),
                         y=COMP[:, m].sum(1)[:, None])
        return TRIAL

    def input_rates(step):
        ph = step % PERIOD
        if ph >= PRES:
            return ZERO
        tr = _trial(step // PERIOD)
        out = np.zeros(N_IN, np.float32)
        if args.clock == "pulse":
            if ph % 10 == 0:
                out[:N_CLK] = (RATE[ph] > 0.05) * 50.0
        elif args.clock == "frozen":
            out[:N_CLK] = FROZEN[ph] * 50.0           # p(spike) ~ 1 where the frozen pattern spikes
        else:
            out[:N_CLK] = RATE[ph]
        if args.cue_steps == 0 or ph < args.cue_steps:
            out[N_CLK:] = tr["code"]
        return out
else:
    import os
    import mnist
    # the package's download URL is gone (404): read a local copy of the idx .gz files
    mnist.temporary_dir = lambda: os.environ.get("MNIST_DIR", "/mnt/c/Users/norde/Projects/RSNN-eprop/data/MNIST/raw")
    N_IN, N_OUT, PERIOD, READ = 784, 10, 100, 50
    XRAW = mnist.train_images().reshape(-1, 784)
    X = XRAW.astype(np.float32) / 255.0
    LAB = mnist.train_labels()
    XT = mnist.test_images().reshape(-1, 784).astype(np.float32) / 255.0
    LABT = mnist.test_labels()
    order = rng.permutation(len(X))

    def input_rates(step):
        return X[order[(step // PERIOD) % len(X)]] * args.rate

    if args.task == "lmnist":
        # latency_mnist.py's code: one spike per pixel at T = 20 log(x / (x - 51)) ms (x > 51; 4.5-79 ms), then a
        # silent gap; the cross-entropy error is applied at every step of the presentation (ml_genn e-prop's
        # sparse_categorical_crossentropy applies softmax(V) - onehot every step of the example)
        PRES = 80
        PERIOD, READ = PRES + args.gap, PRES
        with np.errstate(divide="ignore", invalid="ignore"):
            xf = XRAW.astype(np.float64)
            TSPK = np.where(xf > 51, np.floor(20.0 * np.log(xf / (xf - 51.0))), -1).astype(np.int16)
        ZERO = np.zeros(N_IN, np.float32)

        def input_rates(step):
            ph = step % PERIOD
            if ph >= PRES:
                return ZERO
            return (TSPK[order[(step // PERIOD) % len(X)]] == ph).astype(np.float32) * 50.0   # p(spike) ~ 1

# ---------------- network ----------------
network = Network(default_params)
with network:
    inp = Population(PoissonInput(), N_IN)
    layers = [Population(AdaptiveLeakyIntegrateFire(v_thresh=0.61, tau_mem=20.0, tau_refrac=5.0, tau_adapt=300.0,
                                                    beta=args.beta), args.hidden) for _ in range(args.layers)]
    policy = Population(LeakyIntegrate(tau_mem=20.0, bias=0.0, readout="var"), N_OUT)
    value = Population(LeakyIntegrate(tau_mem=20.0, bias=0.0, readout="var"), 1)
    frozen = []
    in_conns = []
    def conn(n_pre, p, sc=1.0):
        sc = sc * args.w_scale
        return (Dense(Normal(sd=sc / np.sqrt(n_pre))) if args.dense
                else FixedProbability(p, Normal(sd=sc / np.sqrt(n_pre * p))))
    c = Connection(inp, layers[0], conn(N_IN, 0.5 if N_IN < 100 else 0.1))
    in_conns.append(c)
    if args.rule == "top" and args.layers > 1:
        frozen.append(c)
    for k, L in enumerate(layers):
        rc = Connection(L, L, conn(args.hidden, 0.1, args.rec_scale))
        if args.rule == "top" and k < args.layers - 1:
            frozen.append(rc)
        if k + 1 < args.layers:
            fc = Connection(L, layers[k + 1], conn(args.hidden, 0.2))
            in_conns.append(fc)
            if args.rule == "top" and k + 1 < args.layers - 1:
                frozen.append(fc)
    top = layers[-1]
    if args.pools:
        # pools: neuron i votes for output pool_out[i] with sign pool_sign[i] (regression: two pools per output, + / -)
        n_pool = 2 * N_OUT if args.task in ("sines", "upsines", "csines", "subsines") else N_OUT
        pool = np.arange(args.hidden) * n_pool // args.hidden            # contiguous pools of (almost) equal size
        size = np.bincount(pool, minlength=n_pool).astype(np.float64)
        if n_pool == 2 * N_OUT:
            pool_out, pool_sign = pool // 2, np.where(pool % 2 == 0, 1.0, -1.0)
        else:
            pool_out, pool_sign = pool, np.ones(args.hidden)
        vote = pool_sign * args.gain / size[pool]
        ro_conn = Connection(top, policy, Explicit(pre_ind=np.arange(args.hidden), post_ind=pool_out, weight=vote),
                             exc_inh_sign=None)
        # the output error back to each pool member along its membership: dL/d(its filtered spikes)
        fb = Connection(top, policy, Explicit(pre_ind=np.arange(args.hidden), post_ind=pool_out, weight=vote),
                        feedback_name="policy_feedback", exc_inh_sign=None)
        fb.frozen_feedback = True
    else:
        ro_conn = Connection(top, policy, Dense(Normal(sd=1.0 / np.sqrt(args.hidden))))
    Connection(top, value, Dense(Normal(sd=1.0 / np.sqrt(args.hidden))))
    # RL mode's TD-error transport into the value head (the TD error is fixed at 1 below)
    Connection(policy, value, Dense(weight=1.0), feedback_name="tde_transport")
    for L in layers:
        Connection(L, value, Dense(weight=1.0), feedback_name="tde_transport")
    # random feedback into the lower layers (e-prop; synthetic e-prop replaces their learning signal by the links)
    for L in layers[:-1]:
        for head, name in ((policy, "policy_feedback"), (value, "value_feedback")):
            Connection(L, head, Dense(Normal(sd=1.0 / np.sqrt(N_OUT))), feedback_name=name, exc_inh_sign=None)

base = {"preset": "proposed", "drift": 0.0, "gradient": 0.0, "center_drift": False, "center_gradient": False,
        "local": None, "eprop": 1.0, "trace_lambda": 0.0, "noise_site": "soma", "log_syn_sigma": args.log_sigma}
if args.spike_cost:
    base["spike_cost_det"] = args.spike_cost
    if args.spike_band:
        base["spike_cost_band"] = tuple(args.spike_band)
rules = {}
if args.rule == "synth":
    rules[top] = {**base, "jacobian": 0, "jacobian_source": True, "jacobian_flip_aligned": True,
                  **json.loads(args.top_extra)}
    for L in layers[:-1]:
        rules[L] = {**base, "jacobian": 4, "jacobian_credit": "back", "jacobian_relay": True,
                    "jacobian_relay_channels": 4, "jacobian_credit_norm": 0.0, "jacobian_flip_aligned": True}

compiler = EPropCompiler(
    example_timesteps=1, losses={policy: "mean_square_error", value: "mean_square_error"},
    optimiser=Adam(args.lr), hidden_rule=base, population_rules=rules, c_reg=args.c_reg, train_output_bias=False,
    # "top": the lower layers' incoming synapses get a zero-lr optimiser (frozen_connections cannot build these
    # synapses static, and the kept plastic model would train with the main optimiser)
    population_optimisers=({L: Adam(0.0) for L in layers[:-1]} if args.rule == "top" else None),
    feedback_type=("random" if args.pools else "symmetric"), train_readout=not args.pools, gamma=0.5, td_lambda=0.8, reward_decay=0.1, reset_time_between_batches=False,
    readout_lambda=0.0, tde_fixed=1.0, rng_seed=args.seed + 1,
    policy_heads={policy: PolicyTypes.GENERIC}, value_head=value)
cnet = compiler.compile(network, name=f"sup_{args.task}_{args.rule}_L{args.layers}_s{args.seed}")

# ---------------- online training ----------------
log = []
with cnet:
    model = cnet.genn_model
    has_gl = True   # dropped at the first call if the model has no GradientLearn group (fused optimiser)
    pol = cnet.neuron_populations[policy]
    hid = [cnet.neuron_populations[L] for L in layers]
    opt_step, last_in = 0, None
    def _g(cn):
        sg = cnet.connection_populations[cn]
        sg.vars["g"].pull_from_device()
        sg.pull_connectivity_from_device()   # (sparse connectivity is initialised on the device)
        return np.array(sg.vars["g"].values, dtype=np.float64)
    g0 = [_g(cn) for cn in in_conns]
    sq, n_sq, correct, n_dig, acc_out = 0.0, 0, 0, 0, np.zeros(N_OUT)
    sy = syy = 0.0
    hsq = hsy = hsyy = 0.0; hn = 0
    # subsines: the latest trial's output / target per subset (saved next to --out at every log)
    TRACES, ybuf = {}, np.zeros(PRES) if args.task == "subsines" else None
    spikes = np.zeros(args.layers)
    n_rate = 0
    top_cnt = np.zeros(args.hidden)
    if args.pools:
        n_pools = int(pool.max()) + 1
        pool_n = np.bincount(pool, minlength=n_pools)
        pool_spk = np.zeros(n_pools)
    t0 = time.perf_counter()
    for step in range(args.steps):
        r = input_rates(step)
        if last_in is None or not np.array_equal(r, last_in):
            cnet.set_input({inp: r})
            last_in = r
        cnet.step_time()
        if args.update_every == 0 or (step + 1) % (args.update_every * PERIOD) == 0:
            opt_step += 1
            for o, cus in cnet.optimisers:
                for cu in cus:
                    o.set_step(cu, opt_step)
            if has_gl:
                try:
                    model.custom_update("GradientLearn")
                except Exception:
                    has_gl = False
        pol.vars["V"].pull_from_device()
        y = np.asarray(pol.vars["V"].view, dtype=np.float64).reshape(-1)
        ph = step % PERIOD
        if args.task == "sines":
            err = y - Y_STAR[ph]
            sq += float(err @ err) / N_OUT; n_sq += 1
            pg = err
        elif args.task == "upsines":
            if ph < PRES:
                err = y - Y_STAR[ph]
                sq += float(err @ err) / N_OUT; n_sq += 1
                pg = err
            else:
                pg = np.zeros(N_OUT)
        elif args.task == "subsines":
            pg = np.zeros(N_OUT)
            if ph < PRES:
                tr = _trial(step // PERIOD)
                ys = tr["y"][ph]
                err = y - ys
                ybuf[ph] = y[0]
                if ph == PRES - 1:
                    key = "".join("1" if tr["code"][k * NPC] > 0 else "0" for k in range(K))
                    TRACES[key] = (ybuf.copy(), tr["y"][:, 0].copy(), tr["eval"])
                if tr["eval"]:          # held-out subset: scored, never trained on
                    hsq += float(err @ err); hsy += float(ys.sum()); hsyy += float(ys @ ys); hn += 1
                else:
                    sq += float(err @ err) / N_OUT; n_sq += 1
                    sy += float(ys.sum()); syy += float(ys @ ys)
                    pg = err
        elif args.task == "csines":
            if ph < PRES:
                ys = _trial(step // PERIOD)["y"][ph]
                err = y - ys
                sq += float(err @ err) / N_OUT; n_sq += 1
                sy += float(ys.sum()); syy += float(ys @ ys)
                pg = err
            else:
                pg = np.zeros(N_OUT)
        else:
            lab = LAB[order[(step // PERIOD) % len(X)]]
            in_read = (ph < READ) if args.task == "lmnist" else (ph >= PERIOD - READ)
            if in_read:
                pr = np.exp(y - y.max()); pr /= pr.sum()
                onehot = np.zeros(N_OUT); onehot[lab] = 1.0
                pg = pr - onehot
                acc_out += y
                sq += -np.log(pr[lab] + 1e-9); n_sq += 1
            else:
                pg = np.zeros(N_OUT)
            if ph == (READ - 1 if args.task == "lmnist" else PERIOD - 1):
                correct += int(np.argmax(acc_out) == lab); n_dig += 1; acc_out[:] = 0
        pol.vars["pre_PG"].view[:] = pg.astype(np.float32)
        pol.push_var_to_device("pre_PG")
        if step % 5 == 0:
            for li, hp in enumerate(hid):
                hp.vars["RefracTime"].pull_from_device()
                zz = np.asarray(hp.vars["RefracTime"].view).reshape(-1) > 4.5
                spikes[li] += zz.mean()
                if li == args.layers - 1:
                    top_cnt[:] += zz
                if li == args.layers - 1 and args.pools:
                    pool_spk[:] += np.bincount(pool, weights=zz, minlength=n_pools) / np.maximum(pool_n, 1)
            n_rate += 1
        if (step + 1) % args.log_every == 0:
            ro = cnet.connection_populations[ro_conn]
            ro.vars["g"].pull_from_device()
            rec = {"step": step + 1, "loss": sq / max(n_sq, 1), "ymean": float(y.mean()),
                   "dw_in": [float(np.nanmean(np.abs(_g(cn) - w0)) / (np.nanmean(np.abs(w0)) + 1e-12)) for cn, w0 in zip(in_conns, g0)],
                   "w_ro": float(np.abs(ro.vars["g"].values).mean()), "sps": (step + 1) / (time.perf_counter() - t0),
                   "nan_in": [int((~np.isfinite(_g(cn))).sum()) for cn in in_conns],
                   "hz": [round(1000.0 * v / max(n_rate, 1), 2) for v in spikes]}
            if args.pools:
                rec["pool_hz"] = [round(1000.0 * v / max(n_rate, 1), 2) for v in pool_spk]
                pool_spk[:] = 0.0
            tr_ = top_cnt / max(n_rate, 1)          # per-neuron spikes per step, top layer
            rec["top_sat"] = float((tr_ > 0.15).mean())     # > 150 Hz: pinned near the refractory limit
            rec["top_silent"] = float((tr_ < 0.002).mean())  # < 2 Hz
            top_cnt[:] = 0.0
            spikes[:] = 0.0; n_rate = 0
            if args.task == "upsines":
                rec["r2"] = 1.0 - rec["loss"] / float(Y_STAR.var(0).mean())
            if args.task == "subsines":
                vy = syy / max(n_sq, 1) - (sy / max(n_sq, 1)) ** 2
                rec["r2"] = 1.0 - rec["loss"] / max(vy, 1e-12)
                hv = hsyy / max(hn, 1) - (hsy / max(hn, 1)) ** 2
                rec["r2_heldout"] = (1.0 - (hsq / max(hn, 1)) / max(hv, 1e-12)) if hn else None
                sy = syy = hsq = hsy = hsyy = 0.0; hn = 0
                if args.out and TRACES:
                    np.savez(args.out.replace(".json", "") + "_traces.npz", step=step + 1, comp=COMP,
                             **{f"y_{k}": v[0] for k, v in TRACES.items()},
                             **{f"t_{k}": v[1] for k, v in TRACES.items()},
                             **{f"e_{k}": np.array(v[2]) for k, v in TRACES.items()})
            if args.task == "csines":     # R2 against the targets' variance over the window's (new) trials
                vy = syy / max(n_sq, 1) - (sy / max(n_sq, 1)) ** 2
                rec["r2"] = 1.0 - rec["loss"] / max(vy, 1e-12)
                sy, syy = 0.0, 0.0
            if args.task not in ("sines", "upsines", "csines", "subsines"):
                rec["acc"] = correct / max(n_dig, 1)
            log.append(rec)
            print(json.dumps(rec), flush=True)
            sq, n_sq, correct, n_dig = 0.0, 0, 0, 0
if args.out:
    json.dump({"args": vars(args), "log": log}, open(args.out, "w"), indent=1)
