"""Choices that select the e-prop variant.

Structural choices (how feedback reaches hidden neurons, which policy head, which output rule) are
enums. The hidden-layer rule of the RL / TD(lambda) variant is a small frozen config,
:class:`HiddenRuleConfig`, from which :mod:`.hidden_rule` generates a compact GeNN model that contains
only the terms the configuration uses (no commented-out alternatives, no ``0.0 *`` switches).
Named presets for the variants in the paper are in :data:`PRESETS`.

Decomposition used throughout (see the paper, Sec. 4.2 and Appendix D). The score of a synapse is
``kappa * gate * pi * xi / sigma^2`` with ``pi = ZFilter - Beta * epsilonA`` (e-prop's presynaptic factor),
``xi`` the synapse's noise trace and ``kappa = 1 - Alpha^2``. With ``psibar`` a running average of the
pseudo-derivative ``psi``:

* drift part      ``P = (psi - psibar) * pi * xi / sigma^2``   (perturbation-induced drift, Hebbian-like)
* gradient part   ``G = -psibar * pi * xi / sigma^2``          (perturbation gradient, REINFORCE sign)

The optimiser descends on ``DeltaG``; a rule adds ``delta * (c_P * trace(P) + c_G * trace(G))``.
``c_P = 1, c_G = -1`` is the original rule (gate ``psi``), ``c_P = c_G = 1`` the proposed rule
(gate ``psi - 2 psibar``).
"""

from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import Optional, Sequence, Tuple, Union


class FeedbackType(Enum):
    """How error/learning-signal feedback reaches hidden neurons."""
    SYMMETRIC = "symmetric"   # feedback weights tied to forward readout weights
    RANDOM = "random"         # fixed random feedback weights
    ADAPTIVE = "adaptive"     # learned feedback weights


class OutputRule(Enum):
    """Which rule an output (readout) synapse uses."""
    SUPERVISED_SYMMETRIC = auto()
    SUPERVISED_RANDOM = auto()
    SUPERVISED_ADAPTIVE_FEEDBACK = auto()

    VALUE_SYMMETRIC = auto()
    VALUE_RANDOM = auto()
    VALUE_ADAPTIVE_FEEDBACK = auto()

    POLICY_SYMMETRIC = auto()
    POLICY_RANDOM = auto()
    POLICY_ADAPTIVE_FEEDBACK = auto()


class FeedbackRule(Enum):
    """Which rule a pure feedback connection (conn.is_feedback) uses."""
    RANDOM_ERROR = auto()          # random feedback weights, targets E
    RANDOM_PLAIN = auto()          # random feedback weights, no post var ref needed
    POLICY_ADAPTIVE = auto()       # learned feedback into a policy head
    VALUE_ADAPTIVE = auto()        # learned feedback into the value head


class PolicyType(Enum):
    """Policy head output distribution (same values as the monolithic compiler's PolicyTypes)."""
    CATEGORICAL = "categorical"
    GAUSSIAN_TRACE = "gaussian_trace"
    GENERIC = "generic"


class HiddenRule(Enum):
    """Which hidden-layer model family a synapse uses (selected by the compiler from the neuron type
    and whether the RL variant is active)."""
    LIF = auto()             # LIF postsynaptic neuron (supervised, with a simple perturbation term)
    ALIF = auto()            # supervised ALIF e-prop
    ALIF_TD_LAMBDA = auto()  # RL / TD(lambda) ALIF rule, generated from a HiddenRuleConfig


# ----------------------------------------------------------------------------------------------
# Hidden RL rule configuration
# ----------------------------------------------------------------------------------------------

class NoisePlacement(Enum):
    """Where the exploration noise enters, and which trace the score uses."""
    NONE = auto()                # no noise (e-prop and baselines)
    WEIGHT_SHARED = auto()       # "weight dist": one sample per postsynaptic neuron and step,
                                 # delivered by every transmitting synapse; per-synapse noise trace
    WEIGHT_INDEPENDENT = auto()  # "weight dist ind noise": independent per-synapse noise (hash of the
                                 # pre/post noise samples, synapse indices and time); per-synapse trace
    NODE = auto()                # "node dist": noise added to the membrane; neuron-level trace


class Estimator(Enum):
    """How the noise enters the score."""
    TRACE = auto()   # gate x presynaptic factor x membrane-filtered noise trace (all rules in the paper)
    EXACT = auto()   # unbiased likelihood-ratio estimator: fresh noise x presynaptic spike, no gate, no
                     # filter; zero drift by construction (used with gradient > 0 only)


class LocalRoute(Enum):
    """How the neuron-local objectives (|dV|, voltage regulariser, firing-rate reward) are credited."""
    GRADIENT_INSTANT = auto()  # instantaneous gradient part G with a per-neuron running-mean baseline
                               # (the setting that achieved the objectives in the analyses)
    GRADIENT_TRACE = auto()    # lambda-trace of the gradient part
    WHOLE_TRACE = auto()       # the rule's whole trace (the original implementation; legacy)


class EpropScope(Enum):
    """Which hidden populations use the e-prop term."""
    ALL = auto()                # every hidden synapse combines e-prop with the perturbation terms (eprop_plus_*)
    SIGNAL_RECIPIENTS = auto()  # populations that receive an e-prop learning signal (a forward connection to a policy
                                # or value head under symmetric feedback, or a feedback connection to one) learn with
                                # e-prop only and without noise; all other hidden populations with the perturbation
                                # rule only (no e-prop)


class DVMode(Enum):
    """Definition of the |dV| term."""
    RESET = auto()     # |PrevV - V| with PrevV stored before the reset: the reset jump (original code)
    CORRECT = auto()   # |V - previous post-reset voltage|: the membrane change excluding the reset


@dataclass(frozen=True)
class LocalObjectives:
    route: LocalRoute = LocalRoute.GRADIENT_INSTANT
    dv: float = 0.01                 # weight of -|dV|
    vreg: Optional[float] = None     # weight of -VReg (None: the compiler's c_reg)
    rate: Optional[float] = None     # weight of the firing-rate reward (None: the compiler's c_reg)
    dv_mode: DVMode = DVMode.CORRECT
    baseline_decay: float = 0.999    # per-neuron running mean subtracted (GRADIENT_* routes only)
    learned_reward: float = 0.0      # weight of the reward the neuron RECEIVES from reward neurons (network.reward_pool):
                                     # RewIn, its reward synapses' input filtered like a presynaptic trace, is added to
                                     # the shared local reward (credited through the neuron's noise score like the other
                                     # terms, with the same baseline). The reward neurons are ordinary hidden neurons
                                     # under the same rule: nothing defines what they reward (needs a GRADIENT_* route)
    decorr: float = 0.0              # weight of the decorrelation reward -(z - zbar)(I_inh - Ibar_inh) / Ibar_inh:
                                     # penalises spiking in step with the inhibition the neuron receives (redundancy
                                     # with the cells that drive that inhibition). Neuron-local: its own spikes and
                                     # its own total inhibitory input (GRADIENT_* routes only)
    decorr_tau: float = 1000.0       # ... time constant (ms) of the running means zbar and Ibar_inh
    spike_cost: float = 0.0          # weight of the spike cost -(z - zbar): every spike is equally expensive (no rate
                                     # target, only the weight to tune); zbar (time constant decorr_tau) is just a
                                     # baseline, so the expected push is -d E[z] / dw. Credited per step through the
                                     # neuron's noise score with the other local terms (GRADIENT_* routes only)
    cancel: float = 0.0              # weight of the cancellation reward -|dV| / (|dI_exc| + cancel_eps * mean|dI_exc|):
                                     # the neuron's own membrane change relative to the change of its excitatory
                                     # drive. Small when inhibition / recurrence cancel input changes in time (a
                                     # predictive-coding-like balance); scaling the input weights down does not help
                                     # (dV and dI_exc shrink together), unlike the plain dV reward. Needs the separate
                                     # inhibitory channel (switched on automatically) and a GRADIENT_* route
    cancel_tau: float = 1000.0       # ... time constant (ms) of the running mean of |dI_exc|
    cancel_eps: float = 0.1          # ... floor of the denominator, as a fraction of that mean
    contrast: float = 0.0            # weight of the contrast reward, a TD-gated local reward:
                                     # r_i = (delta - mean delta) * trace[(zpost - mean zpost)^2] (zpost the
                                     # postsynaptic spike trace, its mean a running average with the rule's
                                     # hebb_decay; delta centred with the rule's center_drift). After a positive TD
                                     # error a neuron is rewarded for having been far from its usual activity, in
                                     # either direction; in expectation dW ~ delta (zpost - mean) psi pre (active
                                     # neurons up, near-threshold inactive ones down, nothing where psi = 0), plus
                                     # the gradient part weighted by the squared deviation. Credited like the other
                                     # local rewards (part of the same per-neuron reward and baseline), unless
                                     # contrast_route says otherwise
    contrast_route: Optional[LocalRoute] = None   # None: the contrast reward follows `route`; GRADIENT_INSTANT /
                                     # GRADIENT_TRACE: credited on its own (own running-mean baseline) through the
                                     # instantaneous score or the gradient score's lambda-trace, whatever `route` the
                                     # other local rewards use (GRADIENT_TRACE reproduces the runs of 2026-11-11)
    contrast_mod: str = "td"         # the contrast reward's modulator: "td" (the centred TD error, as above) or
                                     # "surprise": |delta| - its running mean (salience: be distinct around surprising
                                     # outcomes, good or bad). The reward is the neuron's own squared deviation, so its
                                     # Stein credit is a real derivative even where the outcome does not depend on the
                                     # neuron (unlike |delta| alone, whose noise correlation has zero mean there)
    contrast_baseline: str = "mean"  # baseline of the contrast reward on its own route (contrast_route), whose reward
                                     # is delta * ContrD: "mean": its running mean (ContrR - ContrMean);
                                     # "gated_mean": delta * (ContrD - running mean of ContrD); "gated_synapse":
                                     # delta * (ContrD - (CCritA + CCritU * ZFilter)), every synapse a linear critic of
                                     # the neuron's ContrD on its own presynaptic trace, learned by the reward-free
                                     # rule u += contrast_critic_eta * (ContrD - prediction) * x / (1 + x^2). The gated
                                     # baselines cut the variance of the drift-like part delta * dContrD/dW (6-8x in
                                     # the open-loop replay of 2026-11-13) but weight the task-gradient part
                                     # d delta/dW by the residual (ContrD - prediction) instead of ContrD: the
                                     # direction is then left to G / local.td
    contrast_critic_eta: float = 1e-3   # learning rate of the "gated_synapse" critics
    sensitivity: float = 0.0         # weight of the sensitivity reward, the drift as a TD-gated local reward:
                                     # r_i = -(delta - mean delta) * trace[psi - psibar] (delta centred with the rule's
                                     # center_drift): after a better-than-expected outcome a neuron is rewarded for
                                     # having been decisive (less time near threshold than usual), after a worse one
                                     # for having been sensitive. In expectation the gradient of the neuron's recent
                                     # sensitivity, as the drift, credited like the other local rewards (or on its own
                                     # sensitivity_route); the centred gate keeps its gradient part from pointing
                                     # against G
    sensitivity_route: Optional[LocalRoute] = None   # as contrast_route, for the sensitivity reward
    td: float = 0.0                  # weight of the TD error itself as a term of the local reward (delta, uncentred:
                                     # the shared baseline removes its mean). Credited through the noise score like
                                     # the other terms, it is the gradient part G on the local route: with every
                                     # term shared (no own routes), the neuron's whole update is one reward,
                                     # td * delta + delta * (contrast - sensitivity terms) + decorr ..., one baseline
    td_route: Optional[LocalRoute] = None   # two channels: the TD-dependent terms (td, contrast, sensitivity) form
                                     # a second reward with its own baseline, credited through this route (e.g.
                                     # GRADIENT_TRACE: the TD error judges the past window), while the terms of the
                                     # moment (dv, vreg, rate, decorr, cancel) stay on `route` with theirs (e.g.
                                     # GRADIENT_INSTANT). contrast_route / sensitivity_route must then be None
    critic_eta: float = 0.0          # > 0 (with td_route): every synapse is an actor-critic agent on the TD channel's
                                     # reward r_i (LocR2). Its critic V_ij = CritA + CritU * x_j (x_j its presynaptic
                                     # trace, which the neuron's own noise does not affect, so the estimate stays
                                     # unbiased) gives a local TD error d_ij = r_i + critic_gamma V_ij(t) - V_ij(t-1),
                                     # which replaces (LocR2 - Loc2Mean) in the update; the critic learns by TD(lambda)
                                     # with rate critic_eta (CritA += eta d, CritU += eta d CritC / (1 + CritC^2):
                                     # normalised so a large input trace cannot make it overshoot; CritC a
                                     # critic_lambda-trace of x_j). Slow critics predict only the state-level
                                     # expectation, so the trial-to-trial variation the selection learns from stays
    critic_level: str = "synapse"    # "synapse": the per-synapse critics above; "neuron": one linear critic per
                                     # neuron on slowly filtered features of its own state (bias, voltage relative to
                                     # the threshold, adaptation, the spike-trace mean, the inhibitory input's mean when
                                     # decorr is on), V_i = sum_f w_f phi_f, local TD error
                                     # d_i = r_i + critic_gamma V_i(t) - V_i(t-1) for all its synapses; TD(lambda) with
                                     # a step normalised by 1 + |eligibility|^2. The reward belongs to the neuron, so
                                     # its baseline does too; the credit stays in each synapse's noise-score trace
    critic_feature_decay: float = 0.99   # filter of the voltage and adaptation features (~100 ms): they then depend
                                     # only weakly on the current noise sample (a baseline must not track it)
    critic_gamma: float = 0.977      # per step (0.5 per 30-step move)
    critic_lambda: float = 0.977
    decorr_norm: str = "covariance"  # "covariance": the reward above (its size also shrinks when the neuron fires
                                     # less, so going quiet lowers the penalty); "correlation": divided by the
                                     # neuron's spiking spread sqrt(zbar (1 - zbar)) and its inhibition's s.d.:
                                     # only how aligned the firing is with the inhibition counts, not how much it fires

    def __post_init__(self):
        if self.contrast_mod not in ("td", "surprise"):
            raise ValueError(f"local.contrast_mod must be 'td' or 'surprise', not {self.contrast_mod!r}")

@dataclass(frozen=True)
class PlasticInhibitionConfig:
    """Anti-Hebbian inhibitory plasticity on I -> E synapses (cf. Vogels et al. 2011; King, Zylberberg & DeWeese
    2013): |w| += eta * x_I * (y_E - y0), x / y the pre / post spike traces (time constant tau, +1 per spike) and y0
    the post trace at the target rate. Co-active I and E cells (E above target) strengthen the inhibition, so E
    neurons that share drive come to inhibit each other through the I population (decorrelation). Local: pre and post
    spike traces only, no TD error; the weight is updated directly (own rate, no optimiser) and stays inhibitory."""
    eta: float = 1e-5
    rate: float = 10.0               # target postsynaptic rate (Hz) ("rate" mode)
    tau: float = 20.0                # trace time constant (ms)
    mode: str = "rate"               # "rate": |w| += eta * x * (y - y0), inhibition also pins the E rate at `rate`;
                                     # "covariance": |w| += eta * (x - xbar) * (y - ybar), xbar / ybar slow running
                                     # means of each neuron's own trace: only co-activity beyond what the two rates
                                     # predict strengthens inhibition (Foldiak decorrelation, no rate target);
                                     # "psi": |w| += eta * x * (psibar - psi_target), the hidden rule's homeostat
                                     # applied deterministically to the inhibitory synapses (psibar = running mean
                                     # of the postsynaptic pseudo-derivative): inhibition grows onto neurons that
                                     # sit near threshold more than the target and shrinks onto neurons held far
                                     # below it (psibar ~ 0), so it cannot drive V into a deep silent regime. Mostly
                                     # a homeostat: psibar averages over ~100 steps, so it barely sees co-activity;
                                     # "psi_fast": |w| += eta * x * (psi - psi_target) with the instantaneous psi:
                                     # the same homeostasis plus a co-activity term (I cells active while the E
                                     # neuron is near threshold gain weight), Vogels' rule with "near threshold" in
                                     # place of "just spiked"
    tau_mean: float = 1000.0         # running-mean time constant (ms) of the covariance mode
    psi_target: float = 0.1          # "psi" mode: target psibar (the homeostat's psi_target)
    psibar_decay: float = 0.99       # "psi" mode: per-step decay of psibar (as the hidden rule)
    w_max: Optional[float] = None    # cap on |w| (current-based inhibition can otherwise push V without limit; real
                                     # inhibition stops at its reversal potential)
    w_max_rel: Optional[float] = None    # ... the cap as a multiple of the connection's initial mean |w|
    normalise: bool = False          # keep each postsynaptic neuron's total inhibitory input (sum of |w| over its
                                     # incoming synapses of this connection) at its initial value: the rule then only
                                     # redistributes inhibition between I cells, it cannot raise or lower the total
                                     # (heterosynaptic normalisation; applied by the training loop, see
                                     # examples/eprop/inhibition_normaliser.py)
    normalise_every: int = 10        # ... every this many environment moves
    scaling: float = 0.0             # local alternative to `normalise` (synaptic scaling): every synapse multiplies
                                     # its weight by 1 - scaling * (InhAvg - InhTarget) / InhTarget, where InhAvg is
                                     # the postsynaptic neuron's running average of the inhibitory current it receives
                                     # through these synapses and InhTarget that average captured once after a
                                     # warm-up. Uses only the synapse's own weight and two variables of its neuron;
                                     # the plasticity rule then mostly redistributes inhibition. 0 = off
    scaling_tau: float = 1000.0      # ... time constant (ms) of InhAvg
    scaling_warmup: float = 3000.0   # ... InhTarget is captured at this time (ms); scaling acts from then on

    def __post_init__(self):
        if self.mode not in ("rate", "covariance", "psi", "psi_fast"):
            raise ValueError("plastic inhibition mode must be 'rate', 'covariance', 'psi' or 'psi_fast', "
                             f"not {self.mode!r}")


def plastic_inhibition_from(value):
    if isinstance(value, PlasticInhibitionConfig):
        return value
    if value is None or value is True:
        return PlasticInhibitionConfig()
    return PlasticInhibitionConfig(**value)


@dataclass(frozen=True)
class FactorNorm:
    """Normalise each factor of the update by its own running RMS, kept where the factor lives (all local):
    td (the TD error: a running RMS per postsynaptic neuron of the broadcast signal), post (the postsynaptic
    neuron's psi: its closeness to threshold), pre (the presynaptic trace ZFilter, from the presynaptic neuron's
    firing) and noise (the synapse's normalised noise trace, which also depends on the presynaptic firing).
    The TD terms use all four, the local-objective terms post, pre and noise, the firing-rate gradient post and
    pre, the voltage-regulariser gradient pre. Meant for an optimiser without its own per-weight normalisation
    (SGD with momentum). The running means are bias-corrected (they start at t = 0)."""
    td: bool = True
    post: bool = True
    pre: bool = True
    noise: bool = True
    decay: float = 0.9999            # per step (~10 s at dt = 1 ms)
    floor: float = 1e-3              # added in quadrature to each RMS (bounds the gain of near-silent factors)


@dataclass(frozen=True)
class HiddenRuleConfig:
    """Hidden-layer rule of the RL / TD(lambda) variant. Zero coefficients remove their terms; every learning term
    defaults to 0 (drift, gradient, e-prop and its value term), so a rule has exactly the terms its config or
    preset names (e.g. {"drift": 1.0, "gradient": 1.0} or {"preset": "proposed"} for the perturbation rule)."""
    noise: NoisePlacement = NoisePlacement.WEIGHT_SHARED
    estimator: Estimator = Estimator.TRACE
    drift: float = 0.0               # c_P: TD error x lambda-trace of the drift part
    gradient: float = 0.0            # c_G: TD error x lambda-trace of the gradient part
    center_drift: bool = False       # drift modulated by delta minus its running mean (critic bias removed)
    center_gradient: bool = False    # the gradient part G modulated by delta minus its running mean: the same
                                     # lambda-trace credit (TD error x trace of the noise score), with the critic's
                                     # bias removed (lower variance; the score has zero mean, so no change in
                                     # expectation). Needs gradient != 0 and the trace estimator
    split_optimiser: bool = False    # the gradient part (and the local objectives, credited through the same noise
                                     # score) accumulate in their own gradient variable DeltaGG with its own
                                     # optimiser state; the drift-trace terms stay in DeltaG. Both steps go to the same
                                     # weight, each normalised by its own statistics (one term's noise no longer sets
                                     # the other's step size). Needs the split traces (drift and gradient both used)
    center_eligibility: Optional[float] = None   # decay d of each synapse's running mean of its drift-eligibility
                                     # increment (psi - psibar) * pre * noise, subtracted before it enters the drift
                                     # trace: the part of the drift shared by all states (the state-independent
                                     # direction of the synapse) is removed, the per-state freeze is kept
                                     # (None: off; d should span many states, e.g. 0.9999)
    drift_td: float = 1.0            # weight of the TD error in the drift's modulator (0: no outcome sign)
    surprise_drift: float = 0.0      # c_S: adds c_S * (|delta| - mean|delta|) to the drift's modulator: the drift then
                                     # freezes responses around surprising moments (good or bad) and keeps routine
                                     # ones plastic (salience-gated consolidation); drift_td=0 leaves surprise only
    revive: float = 0.0              # c_R: deterministic revival of neurons outside the psi range, on worse-than-expected
                                     # outcomes: DeltaG -= c_R * max(0, -delta) * lambda-trace(d * ZFilter), with d the
                                     # signed distance outside the range where psi > 0 (in Vthresh, capped at +-1):
                                     # > 0 below it (inputs pushed up), < 0 above it (saturated: pushed down), 0 inside
                                     # and while refractory; dV/dW = ZFilter needs no psi, so it acts where the drift
                                     # and every psi-gated term vanish
    hebb: float = 0.0                # c_B: the potentiating half of the freeze, a TD-gated covariance Hebbian term:
                                     # dW += lr * c_B * delta * trace[(zpost - mean zpost) * ZFilter], zpost the
                                     # postsynaptic spike trace (decay alpha), its mean a running average per neuron
                                     # (hebb_decay); delta is centred with center_drift. A positive TD error
                                     # strengthens the active inputs of the neurons that fired above their average
                                     # (the drift only lowers the near-threshold ones); a negative one reverses it.
                                     # Needs no noise. Stays with the drift under split_optimiser
    hebb_decay: float = 0.9999       # decay of the running mean of the postsynaptic spike trace
    hebb_gate: str = "none"          # "none": the trace of (zpost - mean zpost) * ZFilter; "psi": times the
                                     # postsynaptic pseudo-derivative psi, trace[(zpost - mean) * psi * ZFilter]: the
                                     # contrast reward's expected local update computed directly (the derivative of
                                     # the squared deviation, d(dev^2)/dW ~ 2 dev * psi * pre, with e-prop's
                                     # eligibility psi * ZFilter in place of the noise-measured sensitivity), with
                                     # no noise and no gradient part
    contrast_drift: float = 0.0      # c_K: the contrast leg, a drift with the squared deviation as its gate:
                                     # dW = lr * c_K * delta * trace[(dev^2 - mean dev^2) * pre * xi / sigma^2],
                                     # dev = zpost - mean zpost (the postsynaptic spike trace and its running mean,
                                     # hebb_decay), mean dev^2 a running mean with the same decay; delta centred with
                                     # center_drift. By Stein's lemma its expectation is delta x the weight
                                     # derivative of the squared deviation through the true dynamics,
                                     # 2 dev x (firing sensitivity) x pre: after a positive TD error the response
                                     # sharpens (active neurons up, near-threshold quiet ones down), after a negative
                                     # one it relaxes towards the usual activity. The centred gate cancels the
                                     # REINFORCE part on average, as for the drift. The clean form of
                                     # local.contrast (one trace of the product instead of two traces multiplied).
                                     # Stays with the drift under split_optimiser
    contrast_drift_centre: float = 0.0   # kappa: the gate is dev^2 - kappa * mean dev^2. 0 (default): it keeps a
                                     # REINFORCE part weighted by the neuron's mean squared deviation, with the same
                                     # sign as G (both ascend the return; the drift instead descends its gate, which
                                     # is why its gate needs psi - psibar and G's -psibar has the opposite sign);
                                     # 1: centred, the REINFORCE part cancels on average (the pure local derivative)
    contrast_drift_gate: str = "covariance"   # "covariance": the gate dev^2 (its derivative has a positive mean: firing
                                     # more means more variance, so the mean TD error pushes every rate one way);
                                     # "rate_neutral": dev^2 - F * zpost, F = mean dev^2 / mean zpost (the trace's
                                     # Fano-like ratio, from the running means): a pure rate change leaves it
                                     # unchanged (Poisson-like firing), so the mean TD error has no rate to push and
                                     # the gate is centred by itself (use contrast_drift_centre 0). Expected update:
                                     # delta * (2 dev - F) * sensitivity * pre, a BCM-like threshold at
                                     # mean z + F / 2
    homeostat: float = 0.0           # c_H: c_H * mean|delta| * (psibar - psi_target) on the drift trace
    psi_target: float = 0.1
    psi_target_warmup: Optional[float] = None   # per-neuron homeostat target: each neuron captures its own psibar at
                                     # this time (ms) and the homeostat defends that value from then on (off before);
                                     # neuron-local, unlike a target taken from the population
    homeostat_floor: bool = False    # one-sided homeostat: c_H * mean|delta| * min(0, psibar - psi_target), i.e. it
                                     # only raises the sensitivity of neurons below psi_target (dying: silent or
                                     # saturated) and is zero for the rest, so it does not compete with local rewards
                                     # such as the decorrelation reward over the healthy range (use a low psi_target,
                                     # e.g. 0.02)
    psi_target_spread: float = 0.0   # heterogeneous homeostat targets: psi_target * exp(spread * z_i), z_i a fixed
                                     # standard-uniform-in-log draw per neuron (from its index, so every synapse
                                     # group targeting the neuron agrees); neurons settle at different sparseness
    eprop: float = 0.0               # e-prop learning signal: lambda-trace of eFiltered * (PG - eprop_value * VE)
    eprop_value: float = 0.0
    eprop_etrace: bool = False       # (2026-12-24, user) TD(lambda) with the error outside the trace: RLAcc is a
                                     # lambda-trace (trace_lambda) of e-prop's eligibility ALONE, and DeltaG += reward x
                                     # RLAcc x (PG - eprop_value VE) - the current credit (direct scheme: delta_t x the
                                     # learned mean Jacobian) meets the smeared past activity, n x E[dR/dn]. The smooth
                                     # counterpart of eprop_window's box
    eprop_window: bool = False       # per-move TD(0) (2026-12-23, user: RL as regression, timing left to the value
                                     # prediction): e-prop's eligibility is summed over a move (RLAcc) and latched at each
                                     # decision by the host's "MoveLatch" custom update (RLHeld = RLAcc; RLAcc = 0); during
                                     # the next move DeltaG += reward x RLHeld x (PG - eprop_value VE), so the move's
                                     # summed per-step credit (telescoping to the move's TD error) meets the eligibility
                                     # of the activity that made the decision. Replaces RLTrace (trace_lambda unused)
    eprop_broadcast: bool = False    # e-prop without feedback: the learning signal is the broadcast TD error for every
                                     # neuron, i.e. reward x lambda-trace of eFiltered (a three-factor rule, no noise)
    spike_cost_det: float = 0.0      # deterministic spike cost: w -= lr * c * (z - zbar) * e every step, with z this
                                     # step's spike, zbar its running mean (spike_cost_det_tau) and e e-prop's
                                     # eligibility (deterministic on ALIF; the Stein switch eligibility on latch
                                     # synapses). Local in space and time, and with the variance of the eligibility
                                     # rather than of a noise score, so it can balance the surprise e-prop
    spike_cost_det_tau: Optional[float] = 1000.0   # ms; None: no running mean, every spike costs the same (an
                                     # absolute cost: also taxes the average rate, so rates settle where the task
                                     # terms balance it instead of slowly adapting)
    spike_cost_abs_td: bool = False  # scale spike_cost_det by the neuron's running mean |TD error| (AbsTd): the cost
                                     # fades once the task is solved, so a selection rule (delta ~ 0 when solved) does
                                     # not slowly silence what it learned (ALIF toy, D1000: with lambda 1, 3/3 seeds
                                     # 0.81-0.84 and still firing at 40k trials; a constant cost collapses all 3)
    spike_cost_floor: Optional[float] = None   # spikes per step; spike_cost_det only taxes the rate above this floor:
                                     # cost x clip((r - f) / f, 0, 1), r the neuron's running rate (spike_cost_floor_tau).
                                     # Silence stops being absorbing (ALIF toy, D1000, lambda 1, 80k trials: |delta| cost
                                     # alone 1/3 seeds stable, 2/3 slowly silenced; + floor 0.02: 3/3 0.92-0.93, rates kept)
    spike_cost_floor_tau: float = 1000.0   # ms, the running rate's time constant (also spike_cost_band's)
    spike_cost_band: Optional[Tuple[float, float]] = None   # (lo, hi) spikes per step (user 2026-12-12): a two-sided
                                     # spike_cost_det - zero inside the band; above hi each spike is taxed (x clip((r -
                                     # hi) / hi, 0, 1)), below lo each spike is rewarded (x -clip((lo - r) / lo, 0, 1)),
                                     # r the neuron's running rate (spike_cost_floor_tau). Replaces spike_cost_floor
    eprop_mod: str = "td"            # eprop_broadcast's learning signal: "td" (the TD error) or "surprise": |delta| minus
                                     # its running mean, w += lr * eprop * (|delta| - mean|delta|) * lambda-trace(e):
                                     # writes made around surprising outcomes become more likely (salience storage).
                                     # E[update] = Cov(|delta|, dz/dW) != 0 even where the outcome does not depend on
                                     # the neuron, since e = z x noise trace estimates dz/dW (unlike G, whose psibar
                                     # does not depend on the noise)
    eprop_center_value: bool = False     # the critic part of e-prop's update uses delta minus its running mean: a
                                         # biased critic (E[delta] != 0) otherwise pushes every neuron's incoming
                                         # weights coherently (the eligibility is >= 0), by the sign of its value
                                         # feedback weight; the policy part keeps delta (its score has zero mean)
    eprop_center_td: bool = False        # the whole e-prop update uses delta minus its running mean: the critic part
                                         # as above, and for the policy part a baseline (no change in expectation,
                                         # lower variance, since the score has zero mean)
    eprop_scope: "EpropScope" = None     # None = EpropScope.ALL
    diagnose_gradients: bool = False     # diagnostic: synapses with an e-prop term (and noise) also accumulate
                                         # AccE = sum delta * e-prop trace, AccG = sum delta * gradient-part trace
                                         # (gate -PsiBar) and AccG1 (gate -1), without using G or G1 to learn
    diagnose_parts: bool = False         # diagnostic: synapses with drift and gradient parts also keep each part's
                                         # own lambda-trace (same lambda, normalisation and episodic reset as the
                                         # learning trace) and accumulate AccP = sum delta * drift-part trace and
                                         # AccGp = sum delta * gradient-part trace, the two parts' contributions to
                                         # the TD-driven update (unscaled by factor_norm); learning is unchanged
    recipient_homeostat: bool = False    # SIGNAL_RECIPIENTS: the e-prop populations keep the noise and the homeostat
                                         # (keeps them alive; their learning signal stays e-prop only)
    backprop: float = 0.0            # c_B: TD error x lambda-trace of eFiltered * L, where L is the backward projection
                                     # of the downstream hidden neurons' gradient scores through the forward weights
    backprop_signal: str = "noise"   # what each hidden neuron sends back through its incoming weights: "noise", its
                                     # gradient score -psibar * xi / sigma^2 (symmetric e-prop with perturbation-
                                     # estimated learning signals); "activity", its spike-trace deviation from its
                                     # running mean (zpost - mean zpost, as for hebb): the upstream neuron then gets
                                     # dW = lr * c_B * delta * trace[e * sum_k w_kj (z_k - mean z_k)] (a positive TD
                                     # error makes it drive the targets that fired above their average more); no
                                     # noise needed; delta centred with center_drift
    back_link_eta: float = 0.0       # backprop_source "links": the links into this rule's neurons adapt, g += eta (ZDev_pre
                                     # ZDev_post - g): each link tracks the covariance of the motor neuron's and this
                                     # neuron's activity deviations (its measured influence); 0: fixed links
    backprop_source: str = "weights" # where the backward signal Back comes from: "weights" (the downstream hidden
                                     # neurons send it back through their incoming weights, as above) or "links"
                                     # (fixed links carry the motor neurons' activity deviation ZDev = spike trace -
                                     # its running mean, network.reward_links channel "back", e.g. topology "direct":
                                     # one hop from the motor pools to every neuron in their cone of influence;
                                     # e-prop with direct feedback of the motor neurons' own variability, no head)
    local: Optional[LocalObjectives] = None
    track_rate: bool = True   # keep the postsynaptic running rate FAvg (for logging) without the firing-rate regulariser
    fire_rate_gradient: bool = False # e-prop-style firing-rate regulariser c_reg (F - F*) eFiltered
    vreg_gradient: float = 0.0       # e-prop-style voltage regulariser (gradient, not noise-credited): the derivative of
                                     # the squared hinge 1/2 [max(0, V - th)^2 + max(0, -V - th)^2], th = Vthresh +
                                     # Beta A (dV/dW = ZFilter, dA/dW = epsA): pulls saturated neurons' input
                                     # weights down and strongly hyperpolarised ones' up
    factor_norm: Optional[FactorNorm] = None   # normalise every factor of the update locally (see FactorNorm)
    noise_proxy: bool = False        # WEIGHT_SHARED: the noise is still injected, but the score does not read it; each
                                     # neuron estimates it from its own voltage (the per-step change with the reset
                                     # undone, minus its running mean, over its running RMS) and every synapse that
                                     # transmitted adds that estimate to its noise trace (scaled by SynSig)
    noise_proxy_delay: int = 1       # synapse-dynamics steps between a presynaptic spike and the voltage change that
                                     # carries the noise it delivered (1 or 2)
    noise_proxy_decay: float = 0.999 # running mean / variance of the voltage change
    inject_noise: bool = True        # False (noise_proxy only): no noise is injected; the proxy then sees only the
                                     # network's own variability (Poisson inputs, spiking); SynSig only sets its scale
    score_adaptation: Union[bool, str] = False  # presynaptic factor of the noise scores: ZFilter alone (default) or,
                                     # True, ZFilter - Beta epsA (e-prop's ALIF factor; the rule until 2026-10-28);
                                     # "drift" / "gradient": only that part keeps epsA. Stein's lemma already
                                     # differentiates the gate through the adaptation; in the drift, epsA added the
                                     # weight derivative of the adaptation trace, which lowered firing rates by
                                     # ~10-15 Hz without a clear purpose (the regularisers keep epsA)
    kappa: bool = True               # multiply the score by 1 - Alpha^2
    log_syn_sigma: float = -5.0      # initial LogSynSig; SynSig = exp(LogSynSig) (weight noise; -5: SynSig ~ 6.7e-3)
    event_driven: int = 0            # > 0: the event-driven version of the perturbation rule with windows of this
                                     # many steps (event_rule.py): the same traces, updated at spike delivery and
                                     # at each window's end; the optimiser runs at those updates (k-step AdaBelief)
    event_check: bool = False        # event_driven debug: also keep per-step reference traces (RefP, RefG, RefDG)
    trace_aligned: bool = True      # (2026-12-17, user) the per-step synapse code reads the presynaptic trace of the
                                     # step BEFORE (ZFilterPrev = zbar(s - 1)): GeNN runs the synapse code before the
                                     # neuron update, so the postsynaptic state it reads (Psi, noise, margins: V(s))
                                     # holds the presynaptic spikes up to s - 1, while ZFilter already holds z(s).
                                     # False: the old pairing psi(s) zbar(s) (all runs before 2026-12-17); also
                                     # needed for spike_event (its event-driven traces use the old pairing)
    prune_unused_traces: bool = False   # leave out e-prop's eligibility (epsilonA, e, eFiltered) when nothing in
                                     # the generated rule reads it (e.g. the perturbation rule without e-prop,
                                     # firing-rate gradient or adaptation factor): same results, 16 bytes less
                                     # memory traffic per synapse per step; scripts reading vars["epsilonA"] need False
    const_syn_sigma: bool = False    # SynSig as a constant model parameter instead of the per-synapse LogSynSig /
                                     # SynSig variables (never learned): same values, 8 bytes less memory traffic
                                     # per synapse per step; scripts that read vars["SynSig"] need it False
    noise_site: str = "synapse"      # WEIGHT_SHARED: where the neuron's noise sample Noise1 enters the membrane.
                                     # "synapse": every transmitting synapse delivers SynSig * Noise1 (the injected
                                     # noise grows with the number of inputs firing in a step). "soma": the neuron adds
                                     # sigma * Noise1 every step (uniform with activity; sigma = exp(log_syn_sigma)
                                     # * soma_noise_gain), and the synapses only keep the bookkeeping: a synapse adds
                                     # sigma * Noise1 to its noise trace when it transmits (the steps at which its
                                     # weight enters the membrane, where Stein's identity needs the noise), so the
                                     # scores keep their per-synapse form. Same sample and step as the synapse path
    soma_noise_gain: float = 1.0     # "soma": the somatic amplitude in units of exp(log_syn_sigma) (e.g. the mean
                                     # number of inputs firing per step, to match the synapse path's total noise)
    soma_noise_scaling: str = "constant"   # "soma": "constant" (sigma * Noise1); "input": the amplitude follows a slow,
                                     # noise-free estimate of the neuron's input activity (like the ALIF threshold):
                                     # NoiseAct = d NoiseAct + (1 - d) (|Isyn| + |ISynInh|), amplitude sigma_unit *
                                     # soma_noise_gain * NoiseAct (sigma_unit = exp(log_syn_sigma); NoiseAct starts
                                     # at 1 / soma_noise_gain, one synapse's worth), so busy neurons explore more, as with
                                     # synapse noise. The bookkeeping then adds SynSig^2 * Noise1 / amplitude (each
                                     # step's noise over its own variance: Stein's identity stays exact)
    soma_noise_tau: float = 1000.0   # "input": time constant (ms) of NoiseAct
    noise_adapt_tau: Optional[float] = None   # WEIGHT noise: also a slow noise trace (decay noise_adapt_tau ms, e.g.
                                     # tau_adapt) for the effects of noise that act through the adaptation (a noise-
                                     # driven spike raises A and lowers later firing), which the membrane-filtered
                                     # normXi misses: the residual normXiR = kappa (NoiseTraceL - NoiseTrace) / SynSig^2
                                     # (the noise older than the membrane window) gets its own lambda-trace(s) (drift, G and contrast), credited
                                     # with noise_adapt_lr_scale. normXi + normXiR is the slow trace, ~unbiased for the
                                     # drift's de/dW on ALIF (FD toy 2026-12-01: normXi alone 0.36-0.55x, rate-dependent)
    noise_adapt_terms: tuple = ("drift", "contrast")   # the terms that get the residual: the drift and contrast pair
                                     # psi now with the noise (their target de/dW needs the adaptation window);
                                     # "gradient" (G = REINFORCE x PsiBar) already gets the adaptation path through
                                     # lambda (each noise sample meets every later TD error), so adding it there only
                                     # adds variance
    noise_adapt_lr_scale: float = 1.0   # the residual's credit relative to the short part's (1: unbiased sum; < 1:
                                     # slower, less noisy adaptation credit; the residual needs ~2-7x the samples of the
                                     # short part for the drift, ~70x for dz/dW)
    latch_trace: str = "pathwise"    # synapses onto ml_genn.neurons.LatchLIF: "pathwise" (e-prop's exact latch form
                                     # psi (ZFilter + Kappa epsP); the noise scores use ZFilter * normXi) or "switch":
                                     # the switch noise trace, which keeps the noise that could have caused a write or
                                     # a forget. N = sum of x n / sigma^2 over the synapse's transmissions, split by a
                                     # predictable gate (the latch's band, from the state before the noise): samples
                                     # in the band go to LatchL (decay latch_hold_tau), the rest to LatchE (decay
                                     # latch_fast_tau). For the drift and G it is the latch's credit trace: it replaces
                                     # normXi (scores keep the presynaptic factor, ZFilter * N). For e-prop it is the
                                     # Stein estimate of dz/dW, eligibility z N. Checked against finite differences
                                     # (2026-12-01 toys: unbiased up to the hold-tau decay, bounded variance). Needs
                                     # weight noise (see __post_init__). "stein" is the old name of "switch".
                                     # "wipe": the switch trace without a decaying long part - a buffer LatchF (every
                                     # sample since the last band period ended, decaying with latch_fast_tau only
                                     # outside the band) and an undecayed long trace LatchL; when a band period ends the
                                     # buffer overwrites LatchL if the latch state changed (a write or a forget: older
                                     # noise no longer matters) or is added to it (a near miss kept the state). Credit
                                     # normXi + LatchL (FD toy 2026-12-01: 0.85-0.88, flat in the number of earlier
                                     # events, bounded variance). latch_hold_tau is not used.
    latch_band: float = 0.02         # "switch": a step is in the latch's band when 4 s (1 - s) > latch_band, s the
                                     # latch sigmoid at Alpha Vd + Kappa P (low enough to catch near-misses)
    latch_fast_tau: float = 200.0    # "switch": decay (ms) of LatchE, the noise outside the band
    latch_hold_tau: float = 1920.0   # "switch": decay (ms) of LatchL, the noise inside the band (~10x the longest
                                     # hold that matters gives ~10% bias; 1920 = 64 moves of 30 steps)
    latch_write: float = 0.0         # latch neurons (2026-12-06, user): the last write is the neuron's action, credited
                                     # like any action. When the latch turns on (P crosses 0.5) each incoming synapse
                                     # tags the input that produced it (WriteTag = ZFilter, the filtered presynaptic
                                     # activity at that moment); the tag is held while the neuron stays latched and
                                     # cleared when it forgets. Every step w += lr * latch_write * delta * WriteTag:
                                     # a held write followed by better-than-expected outcomes becomes more likely in
                                     # the same situation, a useless or harmful one less likely (so in similar states
                                     # the neuron stops latching and older memories can survive). No dynamics model
                                     # and no gradient estimate; needs no noise. 0: off
    latch_write_tag: str = "zf"      # latch_write's tag: "zf" (ZFilter at the switch) or "gate" (the gate's own
                                     # eligibility E <- rho E + (1 - rho) sigma'(u)/S ZFilter, read at the switch, no
                                     # kappa feedback: self-limiting, small for writes driven far past threshold; toy
                                     # 2026-12-06: raw zf ran away in 4/4 seeds, gate 0.92-0.98 in 3/4)
    latch_write_cost: float = 0.0    # latch_write: each write pays this once, at the write (w -= lr * latch_write *
                                     # cost * tag): writing is not free, so useless writes fade and older memories
                                     # survive (toy 2026-12-06: without it the slot random-walks; 0.1 of a reward)
    latch_write_mod: str = "td"      # latch_write's modulator: "td" (signed delta: store what paid off) or "surprise"
                                     # (|delta| - its running mean AbsTd: store what predicts outcomes, good or bad;
                                     # Pearce-Hall associability / salience-gated storage, 2026-12-07)
    latch_write_trace: str = "held"  # latch_write's credit trace. "held": the tag of the write that produced the
                                     # current latch state, held while latched, cleared at the forget. "events"
                                     # (2026-12-08, user): a long decaying trace of every switch, WriteTag <- l WriteTag
                                     # + (write - forget) tag: writes add their tag, forgets subtract it, nothing else
                                     # enters, and it is never wiped (credit can reach a write long after it was
                                     # overwritten or released). The cost is still paid once per write
    latch_write_lambda: Optional[float] = None   # "events": per-step decay of the switch trace (None: the TD lambda);
                                     # switches are rare, so it can be very long (e.g. 0.9999)
    latch_write_back: bool = False   # latch_write (2026-12-08, user): the latch's switches are routed one step back.
                                     # At every write (+1) or forget (-1) each incoming synapse sends g * (+-1) to its
                                     # presynaptic neuron (ISynBack -> Back). A fast layer feeding the latch has no
                                     # credit of its own for the writes it caused; with event_credit on its rule it
                                     # gets the chain-rule factor dP_i/dZ_j ~ g_ij at the switch (not symmetric
                                     # feedback: the forward weight itself). Its presynaptic rule needs event_credit
    spike_back: bool = False         # ordinary (ALIF) neurons, events only (2026-12-08, user): at every spike each incoming
                                     # synapse sends g to its presynaptic neuron (ISynBack -> Back; no centring, no p:
                                     # the realised spike, like spike_write's selection). Upstream rules with
                                     # event_credit then credit their eligibility at the spikes they drove
    relevance_prop: bool = False     # propagated relevance (2026-12-09, user: online, sign-free "how much do I move the
                                     # action"): the neuron's RelR is the slow RMS of the hop signal it receives (Back),
                                     # RelMS <- d RelMS + (1 - d) Back^2, RelR = min(max, sqrt(RelMS) / scale), and its
                                     # spike_back send is scaled by RelR - so relevance travels upstream through the same
                                     # messages (motor pools, without it, send at R 1). Starts at R 1 (the plain hop)
    relevance_prop_decay: float = 0.9999   # per step (relevance moves slowly: the hop delay barely biases it)
    relevance_prop_scale: float = 1.0      # RMS of Back that means R 1
    relevance_prop_max: float = 4.0
    relevance_prop_learn: bool = False     # also gate the neuron's own learning by its relevance (spike_event): its step
                                     # size (Adam normalises the gradient, so the gate scales the rate) times
                                     # 2 R^p / (R^p + half^p): 1 at R = half, up to 2 for relevant, towards 0 for idle
    relevance_prop_half: float = 1.0
    relevance_prop_power: float = 4.0
    relevance_rank: bool = False     # local ranking relevance (2026-12-09, user): at this neuron's spikes each outgoing
                                     # synapse sends |g| x the target's RkPR (= psibar R~) back into its trace (ISynBack);
                                     # per-spike value ps = slow trace / rate; RkR (R~) = 2 ps / (ps + mean of K random
                                     # partners' ps) in [0, 2), 1 = average (partners: network.rank, weightless, ISynRank).
                                     # Uses the backward channel: not with spike_back / backprop / prop_back.
    relevance_rank_source: bool = False   # this population is where relevance starts (the motor pools): R~ = 1
    relevance_rank_decay: float = 0.999   # per step: trace, partner mean, psibar and rate
    relevance_rank_k: int = 8             # random partners per neuron (must match network.rank.k)
    relevance_rank_learn: bool = False    # spike_event step size x R~ (relevant neurons learn faster)
    relevance_pivot: bool = False    # pivotal-spike relevance (2026-12-09, user: "could my spike have changed yours"):
                                     # at this neuron's spike each outgoing synapse sends the target's RpR back (ISynBack)
                                     # if the spike could flip the target (not refractory, threshold within |g| above its
                                     # noisy V); RpR = 1 - exp(-slow trace / rate) in [0, 1] = P(my spike reaches the
                                     # output), noisy-OR over paths, bounded with loops. No surrogate, no partners.
    relevance_rewire: bool = False   # "servants" (2026-12-09): on each "RelRewire" pass (the runner triggers it every
                                     # relevance_rewire_every episodes) each neuron of this population, with probability
                                     # relevance_rewire_p, drops its outgoing synapse to the target with the lowest RpR
                                     # and adds one to a random target it does not reach yet (sparse connections into
                                     # relevance_pivot populations; new weight: sign x init x the row's mean |g|).
                                     # Toy: relevance_servant_toy.py (+0.04 paired; random rewiring -0.10)
    relevance_rewire_p: float = 0.1
    relevance_rewire_init: float = 0.3
    relevance_rewire_random: bool = False   # control: drop a random outgoing synapse instead of the lowest-RpR one
    relevance_pivot_source: bool = False   # where relevance starts (the motor pools): RpR = 1
    relevance_pivot_decay: float = 0.999   # per step: trace and rate
    relevance_pivot_learn: bool = False    # spike_event step size x 2 R / (R + half)
    relevance_pivot_half: float = 0.5
    relevance_pivot_channel: str = "back"  # "back": the forward synapses send the check into ISynBack (exclusive).
                                           # "shadow" (2026-12-10): a weightless dense shadow group per forward
                                           # connection (weights synced from the host) sends it into ISynRp, so the
                                           # backward channel stays free for the hop (spike_back / event_credit)
    spike_back_signal: str = "spike"       # what the hop sends back: "spike" (g z, the default) or "score" (2026-12-10):
                                           # g (z - p), p = the firing probability from the pre-noise membrane (BernP,
                                           # needs noise_site soma): g at the spike, -g p every step (synapse dynamics).
                                           # Zero-mean given the inputs, so no Hebbian part (what j caused k to fire)
    relevance_hop_gate: bool = False       # servants: the spike_back send x the sender's own RpR (only relevant
                                           # neurons pass their credit back); needs relevance_pivot channel shadow
    relevance_pivot_mode: str = "spike"    # "spike": checked at the sender's spikes, R = 1 - exp(-trace / rate) (per
                                           # spike). "pot" (2026-12-09): every step, would a spike of the sender NOW flip
                                           # the target (0 <= margin < |g|: V_post is read after the reset),
                                           # R = 1 - exp(-trace) - defined for silent senders (per-step synapse sweep)
    back_centre: Optional[float] = None    # receiver: centre the arriving backward signal on its running mean,
                                     # Back <- Back - BackMean, BackMean <- d BackMean + (1 - d) Back (d this decay per
                                     # step; None: raw). Equals each sender sending g (z - its rate) when the weights move
                                     # slowly, but stays event-driven (toy: own-rate centring 0.87-0.93 vs raw 0.57-0.77)
    jacobian: int = 0                # learned sparse feedback = the mean Jacobian (2026-12-10, user; toys
                                     # learn_jacobian_toy / learn_sketch_toy "fbl"): r random feedback links per neuron
                                     # from every jacobian_source population (the outputs, or other important neurons -
                                     # an output is just defined by a link) (0: off). Link weights B learn the mean
                                     # Jacobian: C_j = sum_m B_jm L_m (L = the source's learning signal PG). ONE scalar
                                     # goes back over every forward synapse j -> k (a weightless shadow, weights synced
                                     # from the host): Back_j = sum_k Delta_kj C_k, Delta_kj = P(k fires | z_j = 1) -
                                     # P(k fires | z_j = 0) from k's pre-noise margin (exact flip effect; the sources
                                     # send their own L). B learns by NLMS on it: dB_jm = eta (Back_j - C_j) L_m /
                                     # sum_{m in links(j)} L_m^2 (fixed point: the mean Jacobian, bootstrapped like TD;
                                     # Back and C compared on the same L, two steps old). Hidden credit PG = Back_j (the
                                     # current first hop) or C_j (jacobian_credit); the e-prop term (eprop) learns with
                                     # it. Needs noise_site soma and ALIF neurons
    jacobian_source: bool = False    # a feedback source (the motor pools): sends its own PG back and into the links;
                                     # its own learning is unchanged
    jacobian_source_signal: str = "pg"   # a source's learning signal L (what it sends back and into the links):
                                     # "pg" its PG (snake: the pool's softmax surrogate score); "bern" its own Bernoulli
                                     # score (z - p) / (p (1 - p)) (TdE removed 2026-12-14: the hidden update applies it) (no policy definition: dynamics + the TD error);
                                     # "contrast" TdE (z - zbar) (the contrast reward's expected update); "hebb"
                                     # z - zbar (no TD error: selection only). z, p of the previous step, zbar a running
                                     # mean (jacobian_source_decay); "ve" its VE, the value error fed back through
                                     # the value readout (user 2026-12-12: the value field as a source)
    jacobian_source_pooled: bool = False   # a source (soma noise): every pool member injects its pool's shared noise
                                     # sample (headless pool_credit relay, variance 1 / pool size), so the exploration is a
                                     # pool-level perturbation of the same size as n independent samples (2026-12-14)
    jacobian_source_gain: float = 1.0   # a source publishes gain x its signal (user 2026-12-12: the value field's credit
                                     # overtook the pools' ~14x in amplitude; the source speaks more quietly)
    jacobian_source_decay: float = 0.99  # per step: zbar of the "contrast" / "hebb" source signals
    jacobian_eta: float = 0.002      # NLMS rate of the feedback links B (per step)
    jacobian_flip_aligned: bool = True    # on a population (2026-12-17; default since 2026-12-17, user): the forward
                                     # synapses INTO it pair the target's margin with the source spike that is actually
                                     # in it (GeNN runs the synapse update before the neuron update: the margin read is
                                     # the last neuron step's, which holds the source spike of the step before). False:
                                     # the old timing (all runs before 2026-12-17), the margin paired with the spike
                                     # delivered now - one step stale, corrected for the wrong spike
    jacobian_hop_weight: str = ""    # on a population (2026-12-17, user: "how do I affect this neighbour", forward-only
                                     # synapses): the weight in the flip formula of the synapses INTO it. "": the
                                     # forward weight g; "learn": a per-synapse stand-in What, learned online by NLMS
                                     # regression of the target's synaptic input (minus its running mean) on z_j - p_j,
                                     # the source's own noise residual (toys/jac_chain_toy.py TOY_DHAT=xmlearn); implies
                                     # jacobian_flip_aligned
    jacobian_hop_route: str = ""     # with jacobian_hop_weight "learn" (2026-12-18, user: only the locality prior of the
                                     # connectivity should be needed): where the backward value travels. "": over the
                                     # forward synapses themselves; "mirror": separate backward connections k -> j on
                                     # exactly the forward pairs (a check: must equal ""); "separate": separate backward
                                     # connections drawn independently from the same connectivity prior (the forward
                                     # connection's sampler, another seed) - a backward link carries credit only where a
                                     # forward synapse j -> k happens to exist, elsewhere its What learns ~0
    jacobian_hop_eta: float = 2e-5   # NLMS rate of What (2e-5: unbiased at any rate, spread ~ sqrt(eta); at 3%
                                     # source rates with 100 other inputs 2e-3 left a spread of 2x the weight, 2e-5
                                     # 0.2x, settling in ~50k steps)
    jacobian_tag_decay: float = 0.0  # on a population (2026-12-11; toys/learn_latch_src_toy.py "tag"): the forward
                                     # synapses INTO it hold their flip effect, T <- d T + (1 - d) Delta (per synapse), and send
                                     # T C back instead of Delta C: credit for how the source's recent activity moved
                                     # this population (latches / slow neurons: d ~ their hold). 0: the instantaneous
                                     # rule
    jacobian_latch_learn: bool = False   # synapses onto PlateauALIF / LatchLIF neurons (others: no effect; LatchLIF: its Phi) (2026-12-11; latch toy "+L"): the e-prop term of the
                                     # synapses INTO it learns with the plateau switch eligibility instead of the spike
                                     # one: JacE <- d JacE + (1 - d) PSlope ZFilter (PSlope = dP/dV, d =
                                     # jacobian_tag_decay; 0: instantaneous), RLTrace += JacE PG (the latch's credit)
    jacobian_relay: bool = False     # (2026-12-11, user: no wiring from the outputs; toys/jac_depth_toy.py "relay") the
                                     # feedback links of this population come from the populations ONE STEP CLOSER to
                                     # the sources (its forward targets with a smaller distance to a source), not from
                                     # the sources: each neuron's r links read those neurons' carriers (a source's
                                     # carrier is its L), and the neuron publishes its own carrier, the normalised sum
                                     # of the carriers it receives (a random projection of L, one step older per hop).
                                     # B learns by the same NLMS on its carriers.
    jacobian_relay_pick: bool = False   # with jacobian_relay (user 2026-12-11): each step the carrier is ONE of the
                                     # neuron's incoming carriers, drawn at random every step (all relayed over time, never
                                     # averaged), instead of their normalised sum
    jacobian_relay_gate: str = ""   # with jacobian_relay (user 2026-12-11; toys/jac_chain_toy.py "relaybern"): every
                                     # feedback link is gated by an independent random gate each step ("exp": exponential,
                                     # mean 1; "unif": uniform [0, 2]); the gate scales what the link delivers (B L into C,
                                     # and the carrier, which is the plain gated sum of the linked carriers, no
                                     # normalisation) and its NLMS step (the gate of the delivery the regressor came from).
                                     # The gate is a hash of (pre, post, step): the same in all twin groups, nothing stored
    jacobian_relay_sign: bool = False   # with jacobian_relay (2026-12-14; toys/relay_rank_toy.py): every carrier link has a
                                       # fixed random sign (+-1), so the carrier is a signed sum. Positive sums compose into
                                       # an ergodic product that converges to one weighted mean of the sources (usable rank
                                       # lost with depth); signed links keep the composed projections decorrelated at any
                                       # depth (rank K r per neuron). Not with relay_pick / relay_gate; no effect without jacobian_relay
    jacobian_relay_mix: float = 0.0   # with jacobian_relay (user 2026-12-14: carriers not only from layer to layer;
                                      # toys/jac_chain_toy.py "relayrec"): lambda > 0 draws each neuron's r carrier links
                                      # (per channel) from ALL jacobian populations at the same distance from the sources
                                      # or closer (its own population without itself, the layers above, the sources), with
                                      # probability per neuron exp(-(layer distance) / lambda); the carrier is then the
                                      # MEAN of its r linked carriers (recurrent positive sums would amplify the shared
                                      # component through cycles). 0: links only from one step closer (the layered relay)
    jacobian_relay_sign_from: int = 0   # with jacobian_relay_sign (user 2026-12-14): populations at most this many forward
                                        # steps from the sources keep positive carrier links, deeper ones are signed
                                        # (chain toy: positive relays learn faster near the top, signed ones lead deep)
    jacobian_relay_channels: int = 1   # with jacobian_relay (user 2026-12-12, credit embeddings; toys/jac_chain_toy.py
                                       # "relayk"): K relay channels per neuron. Each channel is the same relay (one scalar
                                       # carrier, r gated links) with its own independent random links into the SAME
                                       # channel of the population above (from a source: its L); the neuron's B reads all
                                       # K r links jointly (one C, one NLMS normaliser, one Back). 1: the plain relay
    jacobian_relay_iv: Union[bool, str] = False   # with jacobian_relay_gate (user 2026-12-12; toy TOY_IV): instrumental-
                                       # variable NLMS - a link's B step uses a second, independent gate draw (True) or the
                                       # gate's mean ("mean": 1, the B step ungated - noise for delivery, expectation for
                                       # learning) instead of the gate its regressor was delivered with, removing the
                                       # errors-in-variables shrink of B from the gate noise (toy: deep credit size x2,
                                       # direction 0.87 -> 0.92 rand / 0.89 mean at 4 below)
    jacobian_local_norm: bool = False   # (user 2026-12-20: updates local to the synapse) the links' NLMS divides by the
                                     # synapse's OWN presynaptic carrier power: running <L_m^2> (synapse var JacPw, tau
                                     # 10000 steps; 1000 NaN at ep 27.7k in lnormq_s1) plus its instantaneous L_m^2 (bounds the step for sparse / pulsed
                                     # carriers; without it snake NaN'd), not the sum over the neuron's links (ISynNL
                                     # twins). Input-conditioned U: the same, and / (1 + F_f^2) (own feature value; toy TOY_U_FINST). Ungated only
    jacobian_in_feat: str = ""    # (user 2026-12-20; toys/learn_jacobian_infeat.txt) input-conditioned feedback links:
                                     # each link's weight is g + sum_f U_f F_f, F the neuron's standardised local features,
                                     # U learned by the same NLMS error (rate jacobian_in_eta, normalised by sum F^2).
                                     # "ei": excitatory and inhibitory input (turns on the inhibitory channel), "in": the
                                     # total input, "rate": own spikes; each low-passed at every jacobian_in_taus
    jacobian_in_taus: tuple = (30.0, 100.0, 300.0)
    # "sitd" (user 2026-12-22, toy arm tsel MT_TFEAT): the state decoder's sparse features with PER-NEURON weights
    # (toy uf): C_j = sum_m g_m L_m + (sum_f u_jf F_jf) Ls_j (Ls = sum_m L_m, a twin into ISynLs); u_jf learns from
    # the neuron's link residual (own-power normalised); the residual's projection jerr Ls u_jf (JacImp<k>) returns
    # to the decoder through the same channel synapse it reads (addToPre)
    jacobian_sit_k: int = 4       # jacobian_in_feat "sit" (user 2026-12-21): number of situation-code channels ISynSit<k>
                                  # (each a fixed random projection of a situation population; credit only, never the membrane)
    jacobian_in_eta: float = 0.01
    jacobian_relay_clip: float = 0.0   # >0 (user 2026-12-11): the relay carrier saturates, JacL = c tanh(x / c) - bounds the
                                       # carriers (they compound ~16x in power per layer with exp gates); 0: off
    jacobian_credit_norm: float = 0.0  # >0 (user 2026-12-12, credit vanishing at depth; toy TOY_CSEND var): tau (steps) of
                                       # per-neuron running means of C^2 and Back^2; the C a hidden neuron sends back is
                                       # C sqrt(<Back^2> / <C^2>) (then the credit clip, if any). Undoes the regression
                                       # shrink (C^2 ~ R^2 Back^2, ~x1e-4 per hop on relay8) but keeps relative sizes
                                       # across neurons (C / own RMS lost direction in the toy). B learns on the raw C; 0: off
    jacobian_credit_clip: float = 0.0  # >0 (user 2026-12-11): the C a hidden neuron sends back through its synapses saturates,
                                       # c tanh(C / c) (a separate copy JacCs; B still learns on the raw C) - a safety bound
                                       # on Back, which can grow layer by layer going down; 0: off
    jacobian_chain: bool = False     # (2026-12-11, user: chains of feedback) every neuron has exactly `jacobian` links,
                                     # drawn uniformly from the neurons of the populations at the same distance from the
                                     # sources or closer (the sources, its own population, its peers, the layers above;
                                     # never itself). A source link reads its L, a hidden link that neuron's C (published
                                     # as JacL, the regressor two steps late as for relay carriers). NLMS and Back unchanged
    jacobian_credit: str = "back"    # hidden credit: "back" (first hop into the neighbours' C) or "c" (C_j alone)
    jacobian_credit_scramble: bool = False   # control (2026-12-14): every neuron's own credit is multiplied by a fixed
                                     # random sign (a hash of its id): same size, no direction. What it sends down is unchanged
    jacobian_predict: float = 0.0    # >0 (user 2026-12-13, self-prediction dendrites; toy learn_jacobian_toy TOY_SP_MODE=dend:
                                     # 0.966 vs fbl 0.61): every neuron of this population gets a sparse lateral PREDICTION
                                     # dendrite (synapses from its own population, p = jacobian_predict_p, no self, never
                                     # drives spikes) predicting one input neuron (a fixed random pick, one-to-one link): the
                                     # low-pass (jacobian_predict_tau) of its spikes, p = sigmoid(sum w z + b), error
                                     # e = ybar - p, delta rule (jacobian_predict_eta). The errors are extra credit sources of
                                     # weight w (this value): the dendrite synapses send their flip effect x e back to their
                                     # presynaptic neurons (PdBack, exact first hop); a neuron's credit is Back + w PdBack, the
                                     # C it sends down is C + w PdBack, and (relay) its carrier is relay + w e so the layers
                                     # below can learn to carry it. 0: off. Needs jacobian (hidden, not a source)
    jacobian_predict_p: float = 0.3
    jacobian_predict_tau: float = 20.0
    jacobian_predict_eta: float = 0.01
    jacobian_predict_task: float = 1.0   # with jacobian_predict (user 2026-12-13: self-supervised bottom, task top): scale of
                                     # the task credit in this population's own e-prop signal, PG = task x Back + w PdBack
                                     # (0: it learns from its prediction errors only; what it sends down is unchanged)
    jacobian_predict_from: str = ""  # the input population predicted ("": the only Input population feeding the network)
    spike_back_gain: float = 1.0     # scale of the spike_back send (uniform control for relevance_terms "send")
    prop_back: bool = False          # propagated learning signal (2026-12-08, user: online backprop with delay). Each
                                     # neuron holds its learning signal L <- clip(prop_kappa L + Back, +-prop_bound)
                                     # (Back: what arrived this step) and passes on, once, only what L absorbed this
                                     # step times its Psi (+ its own event, prop_inject): every incoming synapse sends
                                     # g * Psi * (L - prop_kappa L_prev) to its presynaptic neuron (ISynBack -> Back).
                                     # Nothing is re-sent, and a saturated L passes nothing on, so recurrent loops
                                     # cannot blow up. Without the clip L_j = sum_i g_ij Psi_i L_i is backprop's
                                     # recursion, one step late per layer. Upstream rules credit it with event_credit
    prop_kappa: float = 0.5          # per-step decay of the held L (also the receiver's, event_credit_signal "held")
    prop_inject: Union[str, Sequence[str]] = "none"   # the neuron's own learning signal(s), sent once (the machinery is
                                     # agnostic: any signal). One term or a list, summed: "spike" (1 at each spike),
                                     # "switch" (latch targets: +1 write, -1 forget; none on other targets) or any C
                                     # expression over the synapse model's post-side names, evaluated every step
                                     # after Psi (e.g. "Psi", "V_post - Vthresh_post", "Back_post"); "none": nothing
    prop_gain: float = 1.0           # attenuation of the relay per hop (PropS = gain Psi absorbed): with a small
                                     # prop_kappa a short-reach, fast-decaying partial backprop (k hops ~ gain^k)
    prop_relay: bool = True          # also pass on what the held L absorbed this step, times Psi (the chain rule);
                                     # False: send only the own signal (prop_inject), e.g. spike_back as a special case
    prop_bound: Optional[float] = None   # |L| <= prop_bound (None: unbounded)
    prop_psi_decay: float = 0.0      # the Psi that scales what is sent is a running mean, PsiP <- d PsiP + (1 - d) Psi:
                                     # the signal reaches the next layer a step later, so a smoothed Psi matches the
                                     # step that produced it better (toy 2026-12-08: d 0.8 raises the alignment with
                                     # lag-free backprop 2-3x at depth 4-6; L4 accuracy 0.83 -> 0.97). 0: this step's Psi
    event_credit: float = 0.0        # receiver of latch_write_back / spike_back / prop_back: RLEventBackTrace <- l RLEventBackTrace + eFiltered *
                                     # Back (this neuron's e-prop eligibility at the downstream switches, signed by
                                     # write/forget and the weight it drove them through); w += lr * event_credit *
                                     # delta * RLEventBackTrace. Shares ISynBack with backprop (use one or the other)
    event_credit_signal: str = "back"   # what event_credit multiplies: "back" (this step's arrivals) or "held" (the
                                     # neuron's held, decayed and bounded L, prop_kappa / prop_bound: a late signal
                                     # still meets the current eligibility)
    event_credit_mod: str = "td"     # event_credit's modulator: "td" (delta: policy-gradient-like), "surprise"
                                     # (|delta| - its mean) or "none" (the routed signal is itself the credit, e.g. a
                                     # downstream local-reward gradient; w += lr * event_credit * trace)
    event_credit_lambda: Optional[float] = None  # per-step decay of RLEventBackTrace (None: the TD lambda); long, like
                                     # latch_write_lambda, so a write's upstream cause is credited long after it
    spike_write_mod: str = "td"      # the same choice for spike_write (and spike_event)
    spike_write_kappa: float = 1.0   # "bern": (z - kappa p); 1 = unbiased REINFORCE, < 1 adds (1 - kappa) p G dV/dW,
                                     # a spike-selection (correlational) bias; 0 credits every spike and no silence
    spike_write_spike_credit: bool = False   # "bern": write only the fired half, z (1 - p) G dV/dW (spikes take all
                                     # the credit: pure positive bias, each spike weighted by how much noise decided it)
    spike_write_score: str = "spike" # what spike_write writes into SpkTrace each step. "spike": z e (selection of the
                                     # spikes that happened). "bern": the spike as a Bernoulli action (REINFORCE):
                                     # (z - p) phi(m) / (sigma p (1 - p)) (ZFilter - Beta epsA), p = Phi(m) the firing
                                     # probability from the PRE-NOISE membrane, m = (V - noise - thr) / sigma, sigma the
                                     # soma noise amplitude (needs noise_site "soma"). The -p part credits the spikes
                                     # that could have happened (toy 2026-12-07: p must come from the pre-noise V; a
                                     # surrogate on the noisy V learns the wrong way)
    spike_write: float = 0.0         # "was it worth firing" (2026-12-06, user): each spike is the neuron's action.
                                     # e-prop's eligibility e = psi (ZFilter - beta epsA) is written into a TD trace
                                     # ONLY on the steps the neuron spikes: SpkTrace <- l SpkTrace + z e, and every
                                     # step w += lr * spike_write * delta * SpkTrace. Deterministic and biased like
                                     # the drift; the argument is selection (good spikes become more likely, bad
                                     # ones less), not gradient estimation. Pair with spike_cost_det (tau None) as the
                                     # per-spike cost. ALIF synapses only (latch synapses: latch_write). 0: off
    spike_event: bool = False        # strict event-driven spike selection (2026-12-07): no per-step synapse code at all.
                                     # Each postsynaptic neuron accumulates K = sum lambda^k delta since its last spike;
                                     # at its spike every incoming synapse collects T * K, writes the tag psi * ZFilter
                                     # (epsA dropped), pays spike_cost_det (absolute cost) and applies a lazy Adam step
                                     # (moments decayed by beta^steps since its last update, skipped momentum steps as
                                     # a geometric series; no bias correction; SGD when the optimiser has no betas).
                                     # Needs spike_write and every other learning term off.
    spike_write_lambda: Optional[float] = None   # per-step decay of SpkTrace (None: the TD lambda); credit is
                                     # sparse (only spikes write), so it can be much longer than the TD lambda
    latch_split: bool = False        # "wipe" only: split the latch credit by time scale (2026-12-06, user). The short
                                     # part (normXi, the membrane-filtered noise) stays the drift / G / contrast credit
                                     # (TD-signed: did this cause something?); the long part (kappa x LatchL, the noise
                                     # held since the last switch) goes only into e-prop's eligibility e = z x LatchL,
                                     # so with eprop_broadcast + eprop_mod "surprise" the memory writes are reinforced
                                     # by surprise whether or not they caused the outcome. False: latchN = normXi +
                                     # LatchL for every term
    drift_centre: str = "psibar"     # centre of the drift gate psi - c: "psibar" (its running mean, which carries the
                                     # neuron's recent noise, so it also centres the drift in expectation) or "shadow":
                                     # psi of the neuron's noise-free shadow (same inputs and dynamics, no injected
                                     # noise). The shadow term is independent of the noise, so it drops out of the
                                     # drift's expectation (Stein): the drift estimates d E[psi pi] / dW with much less
                                     # variance (~10x SNR in the open-loop replay of 2026-11-13)
    shadow_align_rate: float = 0.0   # kappa: per step, the shadow's adaptation is pulled towards a slow average of the
                                     # real neuron's (ShadowA += kappa (Abar - ShadowA)), so the shadow keeps the real
                                     # neuron's slow state while its fast state runs noise-free (it would otherwise drift
                                     # away: every spike one has and the other not leaves a ~tau_adapt difference in A).
                                     # Abar holds the recent noise with weight ~ (trace memory) / shadow_align_tau, so the
                                     # noise reaching the shadow (the gate's bias) scales like kappa * that. 0: free-running
    shadow_align_tau: float = 1000.0 # time constant (ms) of Abar
                                     # "shadow_cv": the current gate minus its noise-free counterpart,
                                     # (psi - psibar) - (psiS - psibarS): the subtracted term is independent of the
                                     # noise, so the drift keeps exactly its current expectation (centring included)
                                     # with less variance (a control variate)
    trace_lambda: Optional[float] = None   # per-step lambda of this rule's eligibility / score traces (None: the
                                     # compiler's td_lambda). E.g. a population rule with a much longer horizon for
                                     # neurons whose effect on the task is slow (the reward neurons)
    credit: float = 0.0              # weight c of a learned learning signal (the e-prop form with learned feedback):
                                     # every hidden neuron keeps a trace of its own noise samples, H = lambda H + Noise1,
                                     # and the perturbation estimate of its credit Y = delta * H (unbiased, noisy). Its
                                     # credit connections (network.credit: plastic weights u from other populations,
                                     # into ISynCredit) give a prediction L = alpha L + sum u z; u learns to predict Y
                                     # (normalised LMS, rate credit_eta, reward-free). Each synapse then adds
                                     # Delta w = c * L * ZFilter: a dense, denoised, state-dependent version of the
                                     # gradient part, biased where the prediction is wrong. 0: off
    credit_eta: float = 1e-3         # learning rate of the credit connections
    explore_noise: float = 0.0       # s.d. of extra membrane noise per step, NOT credited (its own draw, never in
                                     # Noise1 or the noise trace): exploration the rule does not see (e.g. motor
                                     # pools that need to move the action more than the credited noise does). 0: off
    frustration_noise: float = 0.0   # k: the credited noise sample is scaled by 1 + k F, F a running mean (time
                                     # constant frustration_tau) of max(0, -delta), delta the broadcast TD error.
                                     # Every neuron sees the same delta, so this is one global "things are going badly
                                     # -> explore more" gain; it fades as the task is solved. A candidate generator for
                                     # spike selection (spike_write) from a silent start. The noise traces still divide
                                     # by the nominal sigma, so the noise-estimated terms (drift, G) are biased while F
                                     # > 0. 0: off
    frustration_tau: float = 5000.0  # ms
    random_walk: float = 0.0         # control: a reward-free random walk of the weights with the structure of the
                                     # noise-credited terms, Delta w ~ random_walk * ZFilter * normXi (zero mean, no
                                     # task, no local reward); what those terms reduce to when the noise is too small
                                     # to carry a signal (AdaBelief makes its steps ~ lr whatever the weight). Needs
                                     # weight noise. 0: off
    credit_td: bool = False          # True: the learned signal S (ISynCredit, e.g. from learning-signal neurons,
                                     # network.reward_pool channel "signal") is a policy-gradient-like factor and
                                     # the TD error multiplies it, e-prop style: RLCreditTrace = Lambda RLCreditTrace
                                     # + S x eligibility, Delta w = credit (TdE - TdMean) RLCreditTrace (centred with
                                     # center_drift) - as the surrogate's TdE x PG with S in place of PG
    credit_trace: str = "zfilter"    # the eligibility the learned signal multiplies: "zfilter" (Delta w = c L
                                     # ZFilter) or "eprop" (Delta w = c L eFiltered, e-prop's eligibility with the
                                     # adaptation term, psi (ZFilter - Beta epsA), kappa-filtered: the e-prop motor
                                     # rule with the learned L in place of the surrogate's TdE * PG)
    link_eta: float = 0.0            # reward / learning-signal links INTO this rule's neurons (network.reward_links,
                                     # network.reward_pool) learn when > 0: u += link_eta * (ZF_sender * C_receiver -
                                     # link_decay * u), C = delta * H the receiver's perturbation credit (first-order
                                     # meta-gradient: a link grows where its sender's activity coincides with the
                                     # receiver's credit, i.e. it becomes a learned local feedback pathway). 0: fixed
    link_decay: float = 0.0          # per-step weight decay of the trained links
    credit_lambda: Optional[float] = None   # decay of the noise trace H per step (None: the compiler's td_lambda)
    # learned credit relevance gate: every neuron learns, from the state, whether its noise matters for the TD error
    # now, and the gate multiplies where the chosen TD-credited terms enter their traces (the noise itself never
    # changes). Relevance connections (network.relevance: plastic weights from other populations, two kinds, into
    # ISynRel and ISynRelP) learn by normalised LMS to predict Y = dn * H * sqrt(1 - lambda^2) (H = lambda H + Noise1,
    # dn the TD error centred by its running mean, scaled by its running mean absolute deviation, clipped to +-3) and
    # the same for a PLACEBO noise trace (a normal sample drawn every step and never injected). z = F^2 / mean(Y^2),
    # its placebo zP likewise; gate = floor + (1 - floor) z^p / (z^p + (K mean(zP))^p), 1 during the warm-up. The gate
    # is set from the state before the noise it weighs, so it adds no bias to the gated term's own target; where
    # the neuron's noise does not move the TD error it removes only variance (G). The drift's target delta * de/dW
    # does not vanish there, so gating the drift changes what it computes (de/dW only where the neuron matters).
    relevance: bool = False
    relevance_terms: Tuple[str, ...] = ("gradient",)   # the TD-credited terms the gate multiplies: "gradient", "drift"
                                     # "send" (2026-12-09, user: relevant units recruit "servants"): the gate multiplies
                                     # what this neuron sends back with spike_back (its own learning is not gated)
    relevance_eta: float = 1e-3      # (0: no learning, so no evidence: the gate is fixed at 1, as relevance False)
                                     # LMS step of the relevance connections per neuron: each synapse gets relevance_eta /
                                     # (the neuron's relevance in-degree), normalised by its own trace (1 + ZFilter^2).
                                     # The per-step targets are correlated over ~1 / (1 - lambda) steps, so the gain per
                                     # correlation time must stay well below 2 (unnormalised 1e-3 with ~100 inputs and
                                     # lambda 0.993 diverged in the delayed-cue network)
    relevance_stats_rate: float = 1e-3   # running TD centre / scale and the per-neuron second moments of Y, YP
    relevance_null_rate: float = 1e-4    # running mean of the placebo z (each update capped at 10x the current mean)
    relevance_signal: str = "noise"  # what the relevance target correlates with the TD error: "noise" (the neuron's own
                                     # noise, Noise1) or "spike" (its spikes centred by its running rate: "do my spikes make
                                     # a difference?"; larger signal, biased by shared drive; placebo: a Bernoulli train)
    relevance_k: float = 4.0         # the gate is half open at z = K * mean placebo z
    relevance_power: float = 4.0     # sharpness p of the soft gate (toy: p 4 beat binary)
    relevance_floor: float = 0.0     # minimum gate (a leak, e.g. so that dormant neurons keep some credit)
    relevance_warmup: int = 40000    # steps with the gate open while the relevance connections learn
    relevance_lambda: Optional[float] = None   # decay of H and the placebo trace (None: this rule's trace lambda)
    # routed credit (computation sensitivities): every neuron learns, reward-free, how its own noise moves the input
    # of the neurons it projects to (route links, network.route_links: reversed along the forward wiring, weight S
    # regresses the target's input deviation on the sender's noise score psi * filtered noise, normalised LMS at
    # rate route_eta). Each step a neuron sends back Msg = its noise + RtW * psi * Route (recursive) and receives
    # Route = sum_k S_kj Msg_k. Each synapse adds route * RtW * delta * trace(psi * Route * ZFilter), RtW the
    # neuron's trust in its routed credit: the regression of its own perturbation credit on the routed one, starting
    # from the equal-scale weight (prior of route_prior steps) and taken over by its own evidence (stats rate
    # route_stats_rate). 0: off.
    pool_noise: bool = False         # headless motor pools: the eligibility records the pool's mean noise sample (received
                                     # through fixed relay synapses within the pool, network.headless pool_credit) instead
                                     # of the neuron's own; the injected noise stays the neuron's own. Every member then
                                     # credits the pool's perturbation (the vote pathway's feedback; ~pool-size less
                                     # variance than its own noise)
    pool_noise_inject: bool = False  # with pool_noise: the injected noise is also the received (locally coherent) noise,
                                     # so the perturbation itself is a multi-neuron pattern and the trace records exactly
                                     # what was injected (network.local_noise mode "inject"; synapse noise only)
    route: float = 0.0
    route_eta: float = 1e-3          # learning rate of the route links (normalised LMS)
    route_prior: float = 1e5         # steps of prior trust (equal-scale weight) before the neuron's own evidence dominates
    route_stats_rate: float = 1e-4   # per-step rate of the trust statistics and of the score's mean square
    route_in_decay: float = 0.99     # per-step decay of the running mean of a neuron's input (its deviation is regressed)
    route_recursive: bool = True     # forward the routed credit upstream (whole computation) or only the own noise
    route_link_signal: str = "noise" # what the links regress their sender's input on: "noise" (the receiver's noise
                                     # score psi * filtered noise: unbiased, very low signal in spiking networks) or
                                     # "spike" (the receiver's centred spike of the previous step: the transport per
                                     # spike, high signal, biased where inputs are correlated)
    route_score_decay: float = 0.0   # links regress on the sender's noise score filtered with this per-step decay (0: the
                                     # previous step's score only, direct influences; > 0 also slower, indirect ones, e.g.
                                     # links between neurons that are not directly connected)
    # headless generalised e-prop (pooled motor credit routed back through the learned links): the motor neurons send
    # their pool's mean noise sample when their rule has pool_noise (automatic); the hidden neurons relay only what
    # they receive (route_msg_own False), gated by their own recent activity (route_gate "activity"), at a fixed
    # scale (route_trust "scale"). Toy: 2 spiking hidden layers, 0.63 vs 0.50 frozen and 0.525 own-noise credit
    route_msg_own: bool = True       # the neuron sends its own noise along its route links (plus the relayed credit when
                                     # route_recursive); False: only the relayed credit (it is a relay, not a source)
    route_gate: str = "psi"          # gate of the routed credit (in the synapse trace and in the relayed message): "psi"
                                     # (pseudo-derivative) or "activity" (min(1, a), a = route_gate_decay * a + spike:
                                     # "fired recently", the toys' count gate; psi gates were worse there)
    route_gate_decay: float = 0.9    # per-step decay of the activity gate's spike trace
    route_trust: str = "learned"     # RtW: "learned" (prior equal-scale weight, then the neuron's own regression evidence)
                                     # or "scale" (the equal-scale weight only, sqrt(var own / var routed): routed credit
                                     # at the scale of the neuron's own perturbation credit, without the evidence, which
                                     # is weak where own-noise credit is weak)
    gradient_gate: str = "psibar"    # weight of the gradient score -c * pi * xi: "psibar" or "shadow" (the shadow's
                                     # instantaneous psi: a time-resolved, noise-independent pseudo-derivative)
    # shadow (drift_centre or gradient_gate "shadow"): every hidden neuron also integrates its input without the
    # injected noise. With synapse noise the compiler adds a static relay connection per plastic hidden connection
    # (same indices, weight 1, into ISynCount) so the neuron can subtract SynSig * Noise1 * (inputs transmitting);
    # with soma noise the input carries no noise. The shadow's psi (PsiS) is computed like Psi.
    psibar_decay: float = 0.99
    coactivity_decay: Optional[float] = None   # per-synapse co-activity trace CoAct = d CoAct + (1 - d) ZFilter Psi
                                     # (presynaptic activity while the postsynaptic neuron is eligible) and an age
                                     # counter, for activity-dependent rewiring (None: off)
    td_stats_decay: float = 0.999    # running mean and mean |.| of the TD error (centring, homeostat)
    trace_norm: bool = False         # lambda-traces as running averages, X = lambda X + (1 - lambda) score, instead of
                                     # X = lambda X + score: the same geometric weighting of past steps (the same credit),
                                     # but a step size independent of lambda, so the learning rate and the balance with
                                     # the instantaneous local rewards do not change when lambda does

    @property
    def uses_shadow(self) -> bool:
        """Whether the hidden neurons need the noise-free shadow membrane."""
        return self.drift_centre in ("shadow", "shadow_cv") or self.gradient_gate == "shadow"

    @property
    def prop_inject_terms(self):
        """prop_inject as a list of terms ("none" dropped)."""
        terms = [self.prop_inject] if isinstance(self.prop_inject, str) else list(self.prop_inject)
        return [t for t in terms if t != "none"]

    def __post_init__(self):
        if self.split_optimiser and self.estimator is Estimator.EXACT:
            raise ValueError("split_optimiser: the exact estimator has no drift part")
        uses_noise = (self.drift != 0 or self.gradient != 0 or self.homeostat != 0
                      or (self.local is not None))
        if uses_noise and self.noise is NoisePlacement.NONE:
            raise ValueError("drift, gradient, homeostat and local objectives need noise "
                             "(noise=NoisePlacement.NONE)")
        if self.estimator is Estimator.EXACT:
            if self.drift != 0 or self.homeostat != 0 or self.center_drift or self.center_eligibility is not None:
                raise ValueError("the exact estimator has no drift: use drift=0, homeostat=0")
            if self.noise is NoisePlacement.NODE:
                raise ValueError("the exact estimator is implemented for weight noise only")
        if self.eprop_scope is EpropScope.SIGNAL_RECIPIENTS and (
                self.eprop == 0 or (self.drift == 0 and self.gradient == 0)):
            raise ValueError("eprop_scope=SIGNAL_RECIPIENTS splits the network between e-prop and the perturbation "
                             "rule: it needs eprop != 0 and a drift or gradient part")
        if self.noise_proxy and (self.noise is not NoisePlacement.WEIGHT_SHARED or self.estimator is Estimator.EXACT
                                 or self.noise_proxy_delay not in (1, 2)):
            raise ValueError("noise_proxy needs WEIGHT_SHARED noise, the trace estimator and noise_proxy_delay 1 or 2")
        if self.spike_write_score not in ("spike", "bern"):
            raise ValueError(f"spike_write_score must be 'spike' or 'bern', not {self.spike_write_score!r}")
        if self.spike_write_score == "bern" and self.noise_site != "soma":
            raise ValueError("spike_write_score 'bern' needs noise_site 'soma' (the neuron must know its noise sample)")
        for k in ("latch_write_mod", "spike_write_mod"):
            if getattr(self, k) not in ("td", "surprise"):
                raise ValueError(f"{k} must be 'td' or 'surprise', not {getattr(self, k)!r}")
        if self.eprop_mod not in ("td", "surprise"):
            raise ValueError(f"eprop_mod must be 'td' or 'surprise', not {self.eprop_mod!r}")
        if self.eprop_mod == "surprise" and not self.eprop_broadcast:
            raise ValueError("eprop_mod 'surprise' is a broadcast learning signal: set eprop_broadcast")
        if self.eprop_broadcast and (self.eprop == 0 or self.eprop_center_value):
            raise ValueError("eprop_broadcast needs eprop != 0 and no eprop_center_value (there is no critic part)")
        if self.eprop_window and self.eprop_etrace:
            raise ValueError("eprop_window and eprop_etrace: choose one (box or exponential eligibility)")
        if self.eprop_etrace and (self.eprop == 0 or self.eprop_broadcast or self.eprop_center_td
                                  or self.eprop_center_value):
            raise ValueError("eprop_etrace needs eprop != 0, no eprop_broadcast and no eprop centring")
        if self.eprop_window and (self.eprop == 0 or self.eprop_broadcast or self.eprop_center_td
                                  or self.eprop_center_value):
            raise ValueError("eprop_window needs eprop != 0, no eprop_broadcast and no eprop centring")
        if self.score_adaptation not in (True, False, "drift", "gradient"):
            raise ValueError("score_adaptation must be true, false, 'drift' or 'gradient'")
        if self.noise_site not in ("synapse", "soma"):
            raise ValueError(f"noise_site must be 'synapse' or 'soma', not {self.noise_site!r}")
        if self.noise_site == "soma" and (self.noise is not NoisePlacement.WEIGHT_SHARED or self.noise_proxy
                                          or not self.inject_noise or self.estimator is Estimator.EXACT):
            raise ValueError("noise_site 'soma' needs WEIGHT_SHARED noise, the trace estimator, no noise_proxy and "
                             "inject_noise")
        terms = tuple(self.noise_adapt_terms) if not isinstance(self.noise_adapt_terms, str) else (self.noise_adapt_terms,)
        if set(terms) - {"drift", "gradient", "contrast"}:
            raise ValueError(f"noise_adapt_terms: drift, gradient, contrast (not {terms})")
        object.__setattr__(self, "noise_adapt_terms", terms)
        if self.noise_adapt_tau is not None:
            if self.noise not in (NoisePlacement.WEIGHT_SHARED, NoisePlacement.WEIGHT_INDEPENDENT):
                raise ValueError("noise_adapt_tau needs WEIGHT noise (it is a second synaptic noise trace)")
            if self.noise_adapt_tau <= 0:
                raise ValueError("noise_adapt_tau must be > 0 (ms)")
            if (self.estimator is Estimator.EXACT or self.noise_proxy or self.pool_noise or self.event_driven
                    or self.split_optimiser or self.center_eligibility is not None):
                raise NotImplementedError("noise_adapt_tau is implemented for the trace estimator only (no exact "
                                          "estimator, noise_proxy, pool_noise, event_driven, split_optimiser or "
                                          "center_eligibility)")
        if self.latch_trace == "stein":     # old name (configs before 2026-12-01 evening)
            object.__setattr__(self, "latch_trace", "switch")   # (frozen dataclass)
        if self.latch_trace not in ("pathwise", "switch", "wipe"):
            raise ValueError(f"latch_trace must be 'pathwise', 'switch' or 'wipe', not {self.latch_trace!r}")
        if self.latch_trace in ("switch", "wipe"):
            if self.noise is NoisePlacement.NONE:
                raise ValueError("latch_trace 'switch' is a noise trace, but this rule has "
                                 "no noise (noise=NONE): give it WEIGHT_SHARED (synapse or soma site) or WEIGHT_INDEPENDENT noise")
            if self.noise not in (NoisePlacement.WEIGHT_INDEPENDENT, NoisePlacement.WEIGHT_SHARED):
                raise ValueError("latch_trace 'switch' needs WEIGHT_SHARED or WEIGHT_INDEPENDENT noise")
            # WEIGHT_SHARED at the synapse site (the post sample delivered by each of the k transmitting inputs):
            # every score is the soma-noise target x ~E[k | the synapse transmits] (FD toy 2026-12-01: 1.65-2.0)
            if self.event_driven:
                raise NotImplementedError("latch_trace 'switch' is not implemented for the event-driven rule")
            if self.latch_band <= 0 or self.latch_fast_tau <= 0 or self.latch_hold_tau <= 0:
                raise ValueError("latch_band, latch_fast_tau and latch_hold_tau must be > 0")
        if self.latch_write_tag not in ("zf", "gate"):
            raise ValueError(f"latch_write_tag must be 'zf' or 'gate', not {self.latch_write_tag!r}")
        if self.latch_write_trace not in ("held", "events"):
            raise ValueError(f"latch_write_trace must be 'held' or 'events', not {self.latch_write_trace!r}")
        if self.latch_write_lambda is not None and not 0.0 <= self.latch_write_lambda <= 1.0:
            raise ValueError("latch_write_lambda must be in [0, 1]")
        if self.latch_write_lambda is not None and self.latch_write_trace != "events":
            raise ValueError("latch_write_lambda is the decay of the 'events' trace: set latch_write_trace 'events'")
        if self.latch_write_back and self.latch_write == 0:
            raise ValueError("latch_write_back routes the latch_write switches back: set latch_write")
        if self.event_credit != 0 and self.backprop != 0:
            raise ValueError("event_credit and backprop share the backward input (ISynBack): use one")
        if self.jacobian < 0:
            raise ValueError("jacobian: the number of feedback links per neuron, >= 0")
        if (self.jacobian or self.jacobian_source) and self.noise_site != "soma":
            raise ValueError("jacobian needs noise_site 'soma' (the flip effect uses the pre-noise margin)")
        if self.jacobian and self.jacobian_source:
            raise ValueError("jacobian (feedback links into this population) and jacobian_source: pick one")
        if self.jacobian and self.eprop == 0:
            raise ValueError("jacobian replaces the e-prop learning signal: set eprop on the hidden rule")
        if self.jacobian_chain and not self.jacobian:
            raise ValueError("jacobian_chain needs jacobian (the links per neuron)")
        if self.jacobian_credit_norm < 0 or (self.jacobian_credit_norm > 0 and not self.jacobian):
            raise ValueError("jacobian_credit_norm must be >= 0 and needs jacobian")
        if self.jacobian_credit_clip < 0 or (self.jacobian_credit_clip > 0 and not self.jacobian):
            raise ValueError("jacobian_credit_clip must be >= 0 and needs jacobian")
        if self.jacobian_in_feat not in ("", "ei", "in", "rate", "sit", "sitd"):
            raise ValueError("jacobian_in_feat: '', 'ei', 'in', 'rate', 'sit' or 'sitd'")
        if self.jacobian_in_feat == "sitd" and self.jacobian and self.jacobian_chain:
            raise ValueError("jacobian_in_feat 'sitd': not with jacobian_chain")
        if self.jacobian_local_norm and self.jacobian and self.jacobian_relay_gate:
            raise ValueError("jacobian_local_norm: ungated links only (not with jacobian_relay_gate)")
        if self.jacobian_in_feat and self.jacobian and self.jacobian_relay_gate:   # no jacobian: unused (rules derived
            raise ValueError("jacobian_in_feat: ungated links only (not with jacobian_relay_gate)")   # from the hidden one)
        object.__setattr__(self, "jacobian_in_taus", tuple(float(t) for t in self.jacobian_in_taus))
        if self.jacobian_relay_clip < 0 or (self.jacobian_relay_clip > 0 and not self.jacobian_relay):
            raise ValueError("jacobian_relay_clip must be >= 0 and needs jacobian_relay")
        if self.spike_cost_band is not None:
            object.__setattr__(self, "spike_cost_band", tuple(float(v) for v in self.spike_cost_band))
            lo, hi = self.spike_cost_band
            if not (0 < lo < hi) or self.spike_cost_det == 0 or self.spike_cost_floor:
                raise ValueError("spike_cost_band (lo, hi): 0 < lo < hi, needs spike_cost_det, not with spike_cost_floor")
        if self.jacobian_relay_iv not in (False, True, "mean"):
            raise ValueError("jacobian_relay_iv: False, True (independent draw) or 'mean'")
        if self.jacobian_relay_iv and not self.jacobian_relay_gate:
            raise ValueError("jacobian_relay_iv needs jacobian_relay_gate")
        if self.jacobian_relay_channels < 1 or (self.jacobian_relay_channels > 1 and not self.jacobian_relay):
            raise ValueError("jacobian_relay_channels must be >= 1 and > 1 needs jacobian_relay")
        if self.jacobian_relay_channels > 1 and self.jacobian_relay_pick:
            raise ValueError("jacobian_relay_channels > 1: not with jacobian_relay_pick")
        if self.jacobian_relay_mix < 0:
            raise ValueError("jacobian_relay_mix must be >= 0")
        if self.jacobian_relay_mix and self.jacobian_relay_pick:
            raise ValueError("jacobian_relay_mix: not with relay_pick")
        if self.jacobian_relay_sign_from < 0:
            raise ValueError("jacobian_relay_sign_from must be >= 0")
        if self.jacobian_relay_sign_from and not self.jacobian_relay_sign:
            raise ValueError("jacobian_relay_sign_from: needs jacobian_relay_sign")
        if self.jacobian_relay_sign and (self.jacobian_relay_pick or self.jacobian_relay_gate):
            raise ValueError("jacobian_relay_sign: not with relay_pick / relay_gate")
        if self.jacobian_relay_gate not in ("", "exp", "unif"):
            raise ValueError("jacobian_relay_gate: '', 'exp' or 'unif'")
        if self.jacobian_relay_gate and (not self.jacobian_relay or self.jacobian_relay_pick):
            raise ValueError("jacobian_relay_gate needs jacobian_relay (and replaces jacobian_relay_pick)")
        if self.jacobian_relay_pick and not self.jacobian_relay:
            raise ValueError("jacobian_relay_pick needs jacobian_relay")
        if self.jacobian_chain and self.jacobian_relay:
            raise ValueError("jacobian_chain and jacobian_relay: pick one")
        if self.jacobian_eta < 0:
            raise ValueError("jacobian_eta must be >= 0")
        if self.jacobian_source_pooled and (not self.jacobian_source or self.noise_site != "soma"):
            raise ValueError("jacobian_source_pooled needs jacobian_source and noise_site 'soma'")
        if self.jacobian_source_signal not in ("pg", "bern", "hebb", "ve", "ve_tde", "noise_g"):
            raise ValueError("jacobian_source_signal: 'pg', 'bern', 'hebb' or 've' ('contrast' removed 2026-12-14: "
                             "TdE (z - zbar) times the hidden update's own TD error gave TdE^2, no reward sign; "
                             "'hebb' is the TD-modulated contrast once the hidden update applies TdE)")
        if not 0.0 <= self.jacobian_source_decay < 1.0:
            raise ValueError("jacobian_source_decay must be in [0, 1)")
        if not 0.0 <= self.jacobian_tag_decay < 1.0:
            raise ValueError("jacobian_tag_decay must be in [0, 1)")
        if self.jacobian_hop_weight not in ("", "learn"):
            raise ValueError("jacobian_hop_weight: '' (the forward weight) or 'learn'")
        if self.jacobian_hop_eta <= 0:
            raise ValueError("jacobian_hop_eta must be > 0")
        if self.jacobian_hop_route not in ("", "mirror", "separate"):
            raise ValueError("jacobian_hop_route: '', 'mirror' or 'separate'")
        if self.jacobian_hop_route and self.jacobian_hop_weight != "learn":
            raise ValueError("jacobian_hop_route needs jacobian_hop_weight 'learn' (a separate connection cannot read g)")
        if self.jacobian_credit not in ("back", "c"):
            raise ValueError("jacobian_credit: 'back' or 'c'")
        if self.jacobian_credit_scramble and (not self.jacobian or self.jacobian_source):
            raise ValueError("jacobian_credit_scramble needs jacobian on a hidden (not source) population")
        if self.jacobian_predict < 0 or (self.jacobian_predict > 0 and (not self.jacobian or self.jacobian_source)):
            raise ValueError("jacobian_predict: >= 0, and needs jacobian on a hidden (not source) population")
        if self.jacobian_predict > 0 and not (0 < self.jacobian_predict_p <= 1 and self.jacobian_predict_tau >= 1):
            raise ValueError("jacobian_predict_p in (0, 1], jacobian_predict_tau >= 1")
        if self.jacobian_relay and not self.jacobian:
            raise ValueError("jacobian_relay needs jacobian (the number of links per neuron)")
        if self.jacobian_latch_learn and self.eprop == 0:
            raise ValueError("jacobian_latch_learn replaces the e-prop eligibility: set eprop")
        if self.spike_back_signal not in ("spike", "score"):
            raise ValueError("spike_back_signal: 'spike' or 'score'")
        if self.spike_back_signal == "score" and not (self.spike_back and self.noise_site == "soma"):
            raise ValueError("spike_back_signal 'score' needs spike_back and noise_site 'soma' (p from the pre-noise V)")
        if self.relevance_pivot_channel not in ("back", "shadow"):
            raise ValueError("relevance_pivot_channel: 'back' or 'shadow'")
        if self.relevance_hop_gate and not (self.relevance_pivot and self.relevance_pivot_channel == "shadow"
                                            and self.spike_back):
            raise ValueError("relevance_hop_gate gates the spike_back send by RpR: needs spike_back and relevance_pivot "
                             "with relevance_pivot_channel 'shadow'")
        if (self.relevance_pivot or self.relevance_pivot_source) and self.relevance_pivot_channel == "back":
            if (self.backprop != 0 or self.prop_back or self.latch_write_back or self.relevance_prop or self.spike_back
                    or self.relevance_rank or self.relevance_rank_source):
                raise ValueError("relevance_pivot uses the backward channel (ISynBack): not with backprop, prop_back, "
                                 "latch_write_back, relevance_prop, spike_back or relevance_rank")
            if self.back_centre is not None:
                raise ValueError("relevance_pivot: back_centre would centre the relevance trace")
        if (self.relevance_pivot or self.relevance_pivot_source) and not 0.0 < self.relevance_pivot_decay < 1.0:
                raise ValueError("relevance_pivot_decay in (0, 1)")
        if self.relevance_pivot_mode not in ("spike", "pot"):
            raise ValueError("relevance_pivot_mode: 'spike' or 'pot'")
        if self.relevance_rewire and not self.relevance_pivot:
            raise ValueError("relevance_rewire reads the targets' RpR: needs relevance_pivot")
        if self.relevance_rewire and not (0.0 < self.relevance_rewire_p <= 1.0 and self.relevance_rewire_init >= 0.0):
            raise ValueError("relevance_rewire_p in (0, 1], relevance_rewire_init >= 0")
        if self.relevance_pivot and self.relevance_pivot_source:
            raise ValueError("relevance_pivot_source is the fixed R 1 end: not also relevance_pivot")
        if self.relevance_pivot_learn and not (self.relevance_pivot and self.spike_event and self.relevance_pivot_half > 0):
            raise ValueError("relevance_pivot_learn gates the spike_event step size: needs relevance_pivot, spike_event "
                             "and relevance_pivot_half > 0")
        if self.relevance_rank or self.relevance_rank_source:
            if self.backprop != 0 or self.prop_back or self.latch_write_back or self.relevance_prop:
                raise ValueError("relevance_rank uses the backward channel (ISynBack): not with backprop, prop_back, "
                                 "latch_write_back or relevance_prop")
            if self.spike_back:
                raise ValueError("relevance_rank uses the backward channel (ISynBack): not with spike_back")
            if self.back_centre is not None:
                raise ValueError("relevance_rank: back_centre would centre the relevance trace")
            if not 0.0 < self.relevance_rank_decay < 1.0 or self.relevance_rank_k < 1:
                raise ValueError("relevance_rank_decay in (0, 1), relevance_rank_k >= 1")
        if self.relevance_rank and self.relevance_rank_source:
            raise ValueError("relevance_rank_source is the fixed R~ 1 end: not also relevance_rank")
        if self.relevance_rank_learn and not (self.relevance_rank and self.spike_event):
            raise ValueError("relevance_rank_learn gates the spike_event step size: needs relevance_rank and spike_event")
        if self.back_centre is not None and not 0.0 < self.back_centre < 1.0:
            raise ValueError("back_centre is a per-step decay in (0, 1)")
        if self.relevance_prop and not self.spike_back:
            raise ValueError("relevance_prop scales the spike_back send: needs spike_back")
        if self.relevance_prop and (not 0.0 < self.relevance_prop_decay < 1.0 or self.relevance_prop_scale <= 0
                                    or self.relevance_prop_max <= 0):
            raise ValueError("relevance_prop_decay in (0, 1), relevance_prop_scale and relevance_prop_max > 0")
        if self.relevance_prop_learn and not (self.relevance_prop and self.spike_event):
            raise ValueError("relevance_prop_learn gates the spike_event step size by RelR: needs relevance_prop and "
                             "spike_event")
        if self.relevance_prop_learn and (self.relevance_prop_half <= 0 or self.relevance_prop_power <= 0):
            raise ValueError("relevance_prop_half and relevance_prop_power must be > 0")
        if self.spike_back and self.backprop != 0:
            raise ValueError("spike_back and backprop both send through ISynBack: use one")
        if self.prop_back and (self.backprop != 0 or self.spike_back or self.latch_write_back):
            raise ValueError("prop_back sends through ISynBack: not with backprop, spike_back or latch_write_back")
        if self.event_credit_signal not in ("back", "held"):
            raise ValueError(f"event_credit_signal must be 'back' or 'held', not {self.event_credit_signal!r}")
        if self.event_credit_mod not in ("td", "surprise", "none"):
            raise ValueError(f"event_credit_mod must be 'td', 'surprise' or 'none', not {self.event_credit_mod!r}")
        if self.prop_gain < 0:
            raise ValueError("prop_gain must be >= 0")
        if not 0.0 <= self.prop_kappa < 1.0:
            raise ValueError("prop_kappa must be in [0, 1)")
        if not all(isinstance(t, str) and t.strip() for t in self.prop_inject_terms):
            raise ValueError(f"prop_inject: every term must be a non-empty string, not {self.prop_inject!r}")
        if not 0.0 <= self.prop_psi_decay < 1.0:
            raise ValueError("prop_psi_decay must be in [0, 1)")
        if self.prop_bound is not None and self.prop_bound <= 0:
            raise ValueError("prop_bound must be > 0")
        if self.latch_write_back and self.backprop != 0:
            raise ValueError("latch_write_back and backprop both send through ISynBack: use one")
        if self.event_credit_lambda is not None and not 0.0 <= self.event_credit_lambda <= 1.0:
            raise ValueError("event_credit_lambda must be in [0, 1]")
        if self.event_credit_lambda is not None and self.event_credit == 0:
            raise ValueError("event_credit_lambda is the decay of the event_credit trace: set event_credit")
        if self.spike_event:
            if self.spike_write == 0:
                raise ValueError("spike_event is the event-driven spike_write: set spike_write")
            dense = {k: getattr(self, k) for k in ("drift", "gradient", "eprop", "hebb", "homeostat", "contrast_drift",
                                                     "route", "credit", "revive", "backprop", "vreg_gradient",
                                                     "latch_write") if getattr(self, k, 0)}
            if dense:
                raise ValueError(f"spike_event: only spike_write (+ spike_cost_det) may learn; set to 0: {sorted(dense)}")
            if self.spike_cost_det != 0 and self.spike_cost_det_tau is not None:
                raise ValueError("spike_event: the spike cost must be absolute (spike_cost_det_tau None)")
            if self.fire_rate_gradient:
                raise ValueError("spike_event: fire_rate_gradient needs per-step synapse code")
            if self.prop_back or self.latch_write_back:
                raise ValueError("spike_event: prop_back / latch_write_back send every step (per-step synapse code); "
                                 "the event-driven form supports only spike_back (sent at the spike)")
        if self.spike_write_lambda is not None and not 0.0 <= self.spike_write_lambda <= 1.0:
            raise ValueError("spike_write_lambda is a per-step decay in [0, 1]")
        if self.latch_split and self.latch_trace != "wipe":
            raise ValueError("latch_split splits the wipe trace: needs latch_trace 'wipe'")
        if self.soma_noise_gain <= 0:
            raise ValueError("soma_noise_gain must be > 0")
        if self.soma_noise_scaling not in ("constant", "input"):
            raise ValueError(f"soma_noise_scaling must be 'constant' or 'input', not {self.soma_noise_scaling!r}")
        if self.soma_noise_tau <= 0:
            raise ValueError("soma_noise_tau must be > 0")
        if self.drift_centre not in ("psibar", "shadow", "shadow_cv"):
            raise ValueError(f"drift_centre must be 'psibar', 'shadow' or 'shadow_cv', not {self.drift_centre!r}")
        if self.gradient_gate not in ("psibar", "shadow"):
            raise ValueError(f"gradient_gate must be 'psibar' or 'shadow', not {self.gradient_gate!r}")
        if (self.local is not None and self.local.learned_reward != 0
                and self.local.route not in (LocalRoute.GRADIENT_INSTANT, LocalRoute.GRADIENT_TRACE)):
            raise ValueError("learned_reward needs a GRADIENT_* local route (it is part of the shared local reward)")
        if self.trace_lambda is not None and not 0.0 <= self.trace_lambda < 1.0:
            raise ValueError("trace_lambda must be in [0, 1)")   # 0: no trace (the teacher's student: per-step update)
        if self.link_eta < 0 or self.link_decay < 0:
            raise ValueError("link_eta and link_decay must be >= 0")
        if self.link_eta != 0 and (self.noise is not NoisePlacement.WEIGHT_SHARED or self.estimator is Estimator.EXACT):
            raise ValueError("link_eta needs WEIGHT_SHARED noise (the receiver's credit) and the trace estimator")
        if self.credit < 0 or self.credit_eta < 0:
            raise ValueError("credit and credit_eta must be >= 0")
        object.__setattr__(self, "relevance_terms", tuple(self.relevance_terms))   # JSON gives lists
        if self.relevance:
            bad = set(self.relevance_terms) - {"gradient", "drift", "send"}
            if bad or not self.relevance_terms:
                raise ValueError(f"relevance_terms must be a non-empty subset of ('gradient', 'drift', 'send'), not "
                                 f"{self.relevance_terms}")
            if self.noise is not NoisePlacement.WEIGHT_SHARED or self.estimator is Estimator.EXACT:
                raise ValueError("relevance needs WEIGHT_SHARED noise (the neuron's Noise1) and the trace estimator")
            if "send" in self.relevance_terms and not self.spike_back:
                raise ValueError("relevance_terms 'send' gates the spike_back send: needs spike_back")
            if self.relevance_signal not in ("noise", "spike"):
                raise ValueError("relevance_signal must be 'noise' or 'spike'")
            if not 0.0 <= self.relevance_floor <= 1.0 or self.relevance_k <= 0 or self.relevance_power <= 0:
                raise ValueError("relevance_floor must be in [0, 1], relevance_k and relevance_power > 0")
            if self.relevance_eta < 0 or not 0 < self.relevance_stats_rate < 1 or not 0 < self.relevance_null_rate < 1:
                raise ValueError("relevance_eta must be >= 0, relevance_stats_rate and relevance_null_rate in (0, 1)")
            if self.relevance_lambda is not None and not 0.0 <= self.relevance_lambda < 1.0:
                raise ValueError("relevance_lambda must be in [0, 1)")
        if self.credit != 0 and (self.noise is not NoisePlacement.WEIGHT_SHARED or self.estimator is Estimator.EXACT):
            raise ValueError("credit needs WEIGHT_SHARED noise (the neuron's Noise1) and the trace estimator")
        if self.pool_noise and (self.noise is not NoisePlacement.WEIGHT_SHARED or self.estimator is Estimator.EXACT
                                or self.noise_proxy):
            raise ValueError("pool_noise needs WEIGHT_SHARED noise, the trace estimator and no noise_proxy")
        if self.pool_noise_inject and (not self.pool_noise or self.noise_site != "synapse"):
            raise ValueError("pool_noise_inject needs pool_noise and noise_site 'synapse'")
        if self.route < 0 or self.route_eta < 0 or self.route_prior < 0 or not 0.0 < self.route_stats_rate <= 1.0:
            raise ValueError("route, route_eta, route_prior must be >= 0 and route_stats_rate in (0, 1]")
        if self.route_link_signal not in ("noise", "spike"):
            raise ValueError("route_link_signal must be 'noise' or 'spike'")
        if not 0.0 <= self.route_score_decay < 1.0:
            raise ValueError("route_score_decay must be in [0, 1)")
        if self.center_gradient and (self.gradient == 0 or self.estimator is Estimator.EXACT
                                     or self.noise is NoisePlacement.NONE):
            raise ValueError("center_gradient needs gradient != 0, noise and the trace estimator")
        if self.route_gate not in ("psi", "activity"):
            raise ValueError("route_gate must be 'psi' or 'activity'")
        if not 0.0 <= self.route_gate_decay < 1.0:
            raise ValueError("route_gate_decay must be in [0, 1)")
        if self.route_trust not in ("learned", "scale"):
            raise ValueError("route_trust must be 'learned' or 'scale'")
        if not self.route_msg_own and not self.route_recursive and not self.pool_noise:
            raise ValueError("route_msg_own False needs route_recursive (otherwise the neuron sends nothing)")
        if not 0.0 <= self.route_in_decay < 1.0:
            raise ValueError("route_in_decay must be in [0, 1)")
        if self.route != 0 and (self.noise is not NoisePlacement.WEIGHT_SHARED or self.estimator is Estimator.EXACT):
            raise ValueError("route needs WEIGHT_SHARED noise (the neuron's Noise1) and the trace estimator")
        if not 0.0 <= self.shadow_align_rate <= 1.0 or self.shadow_align_tau <= 0:
            raise ValueError("shadow_align_rate must be in [0, 1] and shadow_align_tau > 0")
        if self.uses_shadow and (self.noise is not NoisePlacement.WEIGHT_SHARED or self.noise_proxy
                                 or not self.inject_noise or self.estimator is Estimator.EXACT):
            raise ValueError("the shadow (drift_centre / gradient_gate 'shadow') needs WEIGHT_SHARED noise, the "
                             "trace estimator, no noise_proxy and inject_noise")
        if not self.inject_noise and not self.noise_proxy:
            raise ValueError("inject_noise=False needs noise_proxy (the score would read noise that is never injected)")
        if (self.backprop != 0 and self.backprop_signal == "noise" and self.backprop_source == "weights"
                and (self.noise is NoisePlacement.NONE or self.estimator is Estimator.EXACT)):
            raise ValueError("backprop propagates the trace estimator's gradient score: it needs noise and "
                             "estimator=TRACE")
        if self.back_link_eta < 0:
            raise ValueError("back_link_eta must be >= 0")
        if self.backprop_source not in ("weights", "links"):
            raise ValueError(f"backprop_source must be 'weights' or 'links', not {self.backprop_source!r}")
        if self.backprop_signal not in ("noise", "activity"):
            raise ValueError(f"backprop_signal must be 'noise' or 'activity', not {self.backprop_signal!r}")
        has_contrast = self.local is not None and self.local.contrast != 0
        if self.explore_noise < 0:
            raise ValueError("explore_noise must be >= 0")
        if self.frustration_noise < 0 or self.frustration_tau <= 0:
            raise ValueError("frustration_noise must be >= 0 and frustration_tau > 0")
        if self.credit_trace not in ("zfilter", "eprop"):
            raise ValueError(f"credit_trace must be 'zfilter' or 'eprop', not {self.credit_trace!r}")
        if self.hebb_gate not in ("none", "psi"):
            raise ValueError(f"hebb_gate must be 'none' or 'psi', not {self.hebb_gate!r}")
        if self.contrast_drift_gate not in ("covariance", "rate_neutral"):
            raise ValueError(f"contrast_drift_gate must be 'covariance' or 'rate_neutral', not {self.contrast_drift_gate!r}")
        if not 0.0 <= self.contrast_drift_centre <= 1.0:
            raise ValueError("contrast_drift_centre must be in [0, 1]")
        if self.contrast_drift != 0 and (self.noise is NoisePlacement.NONE or self.estimator is Estimator.EXACT):
            raise ValueError("contrast_drift needs noise and estimator=TRACE")
        if (self.center_drift and self.drift == 0 and self.hebb == 0 and not has_contrast and self.contrast_drift == 0
                and not (self.local is not None and self.local.sensitivity != 0)
                and not (self.backprop != 0 and (self.backprop_signal == "activity"
                                                 or self.backprop_source == "links"))
                and not (self.credit != 0 and self.credit_td)):
            raise ValueError("center_drift needs drift != 0 (or hebb / contrast / credit_td != 0)")
        if self.local is not None and self.local.critic_level not in ("synapse", "neuron"):
            raise ValueError("critic_level must be 'synapse' or 'neuron'")
        if self.local is not None and self.local.critic_eta != 0 and self.local.td_route is None:
            raise ValueError("critic_eta needs td_route (the critics act on the TD channel)")
        if self.local is not None and self.local.td_route is not None:
            if self.local.td_route is LocalRoute.WHOLE_TRACE or self.local.route is LocalRoute.WHOLE_TRACE:
                raise ValueError("td_route needs GRADIENT_* routes")
            if self.local.contrast_route is not None or self.local.sensitivity_route is not None:
                raise ValueError("with td_route, contrast_route and sensitivity_route must be None (one TD channel)")
        if self.local is not None and self.local.contrast_baseline not in ("mean", "gated_mean", "gated_synapse"):
            raise ValueError("contrast_baseline must be 'mean', 'gated_mean' or 'gated_synapse', not "
                             f"{self.local.contrast_baseline!r}")
        if self.local is not None and self.local.contrast_baseline != "mean" and not (
                has_contrast and self.local.contrast_route is not None
                and self.local.contrast_route is not self.local.route):
            raise ValueError("a gated contrast_baseline needs the contrast reward on its own route (contrast != 0 and "
                             "contrast_route set, different from route)")
        has_sens = self.local is not None and self.local.sensitivity != 0
        if has_sens and self.estimator is Estimator.EXACT:
            raise ValueError("the sensitivity reward is credited through the gradient score: it needs estimator=TRACE")
        if has_sens and (self.local.sensitivity_route is LocalRoute.WHOLE_TRACE or
                         (self.local.sensitivity_route is None and self.local.route is LocalRoute.WHOLE_TRACE)):
            raise ValueError("the sensitivity reward needs a GRADIENT_* route (or its own sensitivity_route)")
        if has_contrast and self.estimator is Estimator.EXACT:
            raise ValueError("the contrast reward is credited through the gradient score: it needs estimator=TRACE")
        if has_contrast and self.local.contrast_route is LocalRoute.WHOLE_TRACE:
            raise ValueError("contrast_route must be None, GRADIENT_INSTANT or GRADIENT_TRACE")
        if has_contrast and self.local.contrast_route is None and self.local.route is LocalRoute.WHOLE_TRACE:
            raise ValueError("the contrast reward needs a GRADIENT_* route (or its own contrast_route)")
        if self.factor_norm is not None and (self.eprop != 0 or self.backprop != 0 or self.diagnose_gradients
                                             or self.estimator is Estimator.EXACT):
            raise ValueError("factor_norm is implemented for the perturbation rule (trace estimator, no e-prop, "
                             "backprop or gradient diagnostics)")


PRESETS = {
    # original, empirically found rule: gate psi (= drift - gradient), local rewards through the
    # whole trace, |dV| as implemented
    "original": HiddenRuleConfig(drift=1.0, gradient=-1.0, score_adaptation=True,
                                 local=LocalObjectives(route=LocalRoute.WHOLE_TRACE, dv_mode=DVMode.RESET)),
    "proposed": HiddenRuleConfig(drift=1.0, gradient=1.0),
    "proposed_homeostat": HiddenRuleConfig(drift=1.0, gradient=1.0, homeostat=1.0),
    "proposed_full": HiddenRuleConfig(drift=1.0, gradient=1.0, homeostat=1.0,
                                      local=LocalObjectives(route=LocalRoute.GRADIENT_INSTANT)),
    "drift_only": HiddenRuleConfig(drift=1.0, gradient=0.0),
    "gradient_only": HiddenRuleConfig(drift=0.0, gradient=1.0),
    "gradient_only_homeostat": HiddenRuleConfig(drift=0.0, gradient=1.0, homeostat=1.0),
    "unbiased": HiddenRuleConfig(estimator=Estimator.EXACT, drift=0.0, gradient=1.0),
    "node_proposed": HiddenRuleConfig(noise=NoisePlacement.NODE, drift=1.0, gradient=1.0),
    "ind_noise_proposed": HiddenRuleConfig(noise=NoisePlacement.WEIGHT_INDEPENDENT, drift=1.0, gradient=1.0),
    # e-prop (feedback learning signal, no noise) and its combination with the perturbation gradient
    "eprop": HiddenRuleConfig(noise=NoisePlacement.NONE, drift=0.0, gradient=0.0, eprop=1.0, eprop_value=0.1),
    "eprop_plus_gradient": HiddenRuleConfig(drift=0.0, gradient=1.0, eprop=1.0, eprop_value=0.1),
    # backward propagation of the perturbation gradient through the forward weights (hidden -> hidden)
    "proposed_backprop": HiddenRuleConfig(drift=1.0, gradient=1.0, backprop=1.0),
    # symmetric e-prop where the readout gradient reaches (populations connected to the heads), the proposed rule
    # with the homeostat (centred) everywhere else; compile with feedback_type="symmetric" and no explicit feedback
    # connections, so that the forward readout weights are the only e-prop signal
    "symmetric_hybrid": HiddenRuleConfig(drift=1.0, gradient=1.0, eprop=1.0, 
                                         eprop_value=1.0, eprop_scope=EpropScope.SIGNAL_RECIPIENTS),
    "symmetric_hybrid_homeostat": HiddenRuleConfig(drift=1.0, gradient=1.0, homeostat=1.0, center_drift=True,
                                                   eprop=1.0, eprop_value=1.0, recipient_homeostat=True,
                                                   eprop_scope=EpropScope.SIGNAL_RECIPIENTS),
    "proposed_homeostat_backprop": HiddenRuleConfig(drift=1.0, gradient=1.0, homeostat=1.0, center_drift=True,
                                                    backprop=1.0),
    "eprop_plus_drift": HiddenRuleConfig(drift=1.0, gradient=0.0, eprop=1.0, eprop_value=0.1),
    "eprop_plus_proposed": HiddenRuleConfig(drift=1.0, gradient=1.0, eprop=1.0, eprop_value=0.1),
    "eprop_plus_proposed_homeostat": HiddenRuleConfig(drift=1.0, gradient=1.0, homeostat=1.0, eprop=10.0, eprop_value=0.1),
    "eprop_plus_homeostat": HiddenRuleConfig(drift=0.0, gradient=0.0, homeostat=1.0, eprop=1.0, eprop_value=0.1),
    # hidden layer learns only the firing-rate regulariser (the "baseline"; set f_target in the compiler)
    "baseline": HiddenRuleConfig(noise=NoisePlacement.NONE, drift=0.0, gradient=0.0),
    # reservoir: no hidden learning at all (the weights stay at their initial values); only the readout learns
    "reservoir": HiddenRuleConfig(noise=NoisePlacement.NONE, drift=0.0, gradient=0.0, fire_rate_gradient=False),
}


def receives_eprop_signal(pop, policy_heads, value_head) -> bool:
    """Whether a hidden population receives an e-prop learning signal: it has a connection (forward or feedback,
    not the TD-error transport) to a policy or value head."""
    heads = set(policy_heads or ()) | ({value_head} if value_head is not None else set())
    for ref in pop.outgoing_connections:
        conn = ref()
        if conn is None or conn.target() not in heads:
            continue
        if conn.is_feedback and not (conn.name.endswith("policy_feedback") or conn.name.endswith("value_feedback")):
            continue
        return True
    return False


def rule_for_population(rule: HiddenRuleConfig, pop, policy_heads, value_head) -> HiddenRuleConfig:
    """The rule used by the synapses targeting `pop` (EpropScope.SIGNAL_RECIPIENTS splits the network)."""
    if rule.eprop_scope is not EpropScope.SIGNAL_RECIPIENTS:
        return rule
    if receives_eprop_signal(pop, policy_heads, value_head):
        if rule.diagnose_gradients:       # keep the noise so that both estimators can be compared
            return replace(rule, drift=0.0, gradient=0.0, homeostat=0.0, center_drift=False, backprop=0.0,
                           local=None, eprop_scope=None, recipient_homeostat=False)
        if rule.recipient_homeostat and rule.homeostat != 0:
            return replace(rule, drift=0.0, gradient=0.0, center_drift=False, backprop=0.0, local=None,
                           eprop_scope=None, recipient_homeostat=False)
        return replace(rule, noise=NoisePlacement.NONE, drift=0.0, gradient=0.0, homeostat=0.0,
                       center_drift=False, backprop=0.0, local=None, eprop_scope=None, recipient_homeostat=False)
    return replace(rule, eprop=0.0, eprop_scope=None, diagnose_gradients=False)


def get_hidden_rule(rule) -> HiddenRuleConfig:
    """Accept a HiddenRuleConfig, a preset name or a dict (see :func:`hidden_rule_from_dict`)."""
    if isinstance(rule, HiddenRuleConfig):
        return rule
    if isinstance(rule, dict):
        return hidden_rule_from_dict(rule)
    try:
        return PRESETS[rule]
    except KeyError:
        raise ValueError(f"unknown hidden rule preset '{rule}'; available: {sorted(PRESETS)}")


_ENUM_FIELDS = {"noise": NoisePlacement, "estimator": Estimator, "route": LocalRoute, "contrast_route": LocalRoute, "sensitivity_route": LocalRoute, "td_route": LocalRoute,
                "dv_mode": DVMode,
                "eprop_scope": EpropScope}


def _from_plain(cls, d):
    kw = {}
    for k, v in d.items():
        if k not in cls.__dataclass_fields__:
            raise ValueError(f"{cls.__name__} has no field '{k}'")
        kw[k] = _ENUM_FIELDS[k][v] if k in _ENUM_FIELDS and isinstance(v, str) else v
    return kw


def hidden_rule_from_dict(d: dict) -> HiddenRuleConfig:
    """Build a rule from plain JSON-like data: ``{"preset": "proposed", "homeostat": 5.0,
    "noise": "NODE", "local": {"route": "GRADIENT_INSTANT", "dv": 0.01}}``. Fields override the preset
    (default: the HiddenRuleConfig defaults); enums are given by member name; ``"local": null`` removes
    the local objectives."""
    d = dict(d)
    base = get_hidden_rule(d.pop("preset")) if "preset" in d else HiddenRuleConfig()
    kw = _from_plain(HiddenRuleConfig, d)
    if isinstance(kw.get("local"), dict):
        kw["local"] = LocalObjectives(**_from_plain(LocalObjectives, kw["local"]))
    if kw.get("factor_norm") is True:
        kw["factor_norm"] = FactorNorm()
    elif isinstance(kw.get("factor_norm"), dict):
        kw["factor_norm"] = FactorNorm(**_from_plain(FactorNorm, kw["factor_norm"]))
    return replace(base, **kw)


def hidden_rule_to_dict(rule: HiddenRuleConfig) -> dict:
    """Inverse of :func:`hidden_rule_from_dict` (all fields, enums by name)."""
    plain = lambda v: v.name if isinstance(v, Enum) else v
    out = {k: plain(getattr(rule, k)) for k in rule.__dataclass_fields__}
    if rule.local is not None:
        out["local"] = {k: plain(getattr(rule.local, k)) for k in rule.local.__dataclass_fields__}
    if rule.factor_norm is not None:
        out["factor_norm"] = {k: getattr(rule.factor_norm, k) for k in rule.factor_norm.__dataclass_fields__}
    return out


def as_policy_type(value) -> PolicyType:
    """Accept PolicyType, the monolithic compiler's PolicyTypes, or their string values."""
    if isinstance(value, PolicyType):
        return value
    return PolicyType(getattr(value, "value", value))
