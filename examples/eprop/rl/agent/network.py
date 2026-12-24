"""Snake's network, built from a declarative spec instead of code in snake.py.

    NetworkSpec  -> build_network(spec) -> Built (network, input, layers, fields, heads, labels, population_rules)

The default spec (spec_from_hparams with the default hyperparameters) reproduces the network snake.py used to build:
input -> stacked excitatory/inhibitory (EI) recurrent layers -> policy and value fields -> policy and value heads,
with TD-error transport connections into the value head and, optionally, explicit random feedback connections.

Config ("network" key of the RL config, rl/config.py), any subset, e.g.
    {"layers": [{"e": 30}, {"e": 20}, {"e": 10, "i": 8, "rule": {"preset": "eprop"}}],
     "fields": {"shape": 6}, "input": {"fan_in": 200}}
The layers list sets the depth: one entry per layer, {} for a layer with default settings (with ei_layers other than
1 the two must agree). Shapes given as an int n mean (n, n, channels). A layer or the fields may carry their own learning rule ("rule"), passed
to the compiler as population_rules (the layer split: e.g. perturbation-based in wide layers, e-prop in narrow ones).
A layer or the fields may also carry their own optimiser ("optimiser": {"type": "adam", "lr": 1e-5, "betas": [...]},
unset keys from the main optimiser), passed as population_optimisers: e.g. fast field layers (a nonlinear readout) on
slow reservoir layers.
"""
from dataclasses import dataclass, field, fields as dc_fields, replace
from typing import Optional, Tuple, Union

import numpy as np

from ml_genn import Connection, Network, Population
from ml_genn.connectivity import Dense, Explicit, FixedProbability, LocalPermutation, ToroidalGaussian2D
from ml_genn.initializers import Normal, Uniform
from ml_genn.neurons import (AdaptiveLeakyIntegrateFire, BlackBoxALIF, BooleanUnit, LeakyIntegrate, PlateauALIF,
                             DualWeightLIF, LatchLIF,
                             PoissonInput, ResonatorALIF, TeacherCode)

Shape = Tuple[int, int, int]


@dataclass
class ConnSpec:
    """How one population connects to another (sign given by the source: E +1, I -1, readout None)."""
    type: str = "toroidal"           # "toroidal" | "fixed" | "permutation" | "none" (no connection; e.g. to_next_i)
    centre_shift: int = 0            # p_max kernels: every target's Gaussian is centred on a cell up to this many
                                     # cells away (a local permutation of the centres; 0: centred on itself)
    perm_radius: int = 1             # permutation: one-to-one, every cell moved at most this many cells per axis
                                     # (a random local permutation, ml_genn LocalPermutation); between grids of
                                     # different shape (e.g. into an I population) the toroidal settings are used
    fan_in: Optional[float] = None   # toroidal: requested fan-in (None: the layer's default)
    sigma: Optional[float] = None    # toroidal: Gaussian width in units of the grid (None: the layer's sigma)
    p: float = 0.01                  # fixed: connection probability
    mean_scale: float = 0.1          # weight mean = sign * mean_scale / sqrt(fan_in) (x3 for inhibitory, toroidal)
    sd_scale: float = 0.05           # weight s.d. = sd_scale / sqrt(fan_in)  (1 / sqrt(fan_in) without a sign)
    inh_scale: float = 3.0           # toroidal: inhibitory sources use mean_scale * inh_scale
    exact: bool = True               # toroidal sampler (ToroidalGaussian2D exact)
    weight_fan_in: Optional[float] = None   # fan-in used for the 1/sqrt(fan_in) weight scale (None: the fan-in)
    match_legacy: bool = False       # exact sampler with the fan-in the legacy sampler actually realised for this
                                     # connection, weights scaled by the requested fan-in: the legacy network's
                                     # density, locality and drive on an even torus without duplicates
    p_max: Optional[float] = None    # distance-dependent connectivity: each pair connected with probability
                                     # p_max * exp(-d^2 / 2 sigma^2); fan_in is then a consequence (ignored) and the
                                     # weights are scaled by the expected fan-in
    sigma_cells: Optional[float] = None     # ... sigma in cells (None: sigma * grid side)
    sigma_ref: str = "coarser"       # ... cells of the coarser of the two grids (big -> small: pooling, every source
                                     # used), "source" (big -> small: subsampling) or "sheet" (cells of the layers'
                                     # sheets = their E grids: the coarser sheet sets the neighbourhood, E and I of a
                                     # layer cover the same area, a sparser I population contributes fewer inputs)
    p_global: float = 0.0            # ... plus this probability for every pair: random long-range connections
    p_surround: float = 0.0          # ... plus a broader Gaussian (sigma * surround_ratio, peak p_surround): a sparse
    surround_ratio: float = 3.0      #     wide surround around the narrow centre (centre-surround kernel)
    mean_norm: str = "sqrt"          # ... mean weight mean_scale / sqrt(K) ("sqrt": total mean input grows as sqrt(K),
                                     # so pooling connections over-drive their targets) or mean_scale * sqrt(K_ref) / K
                                     # ("mean_field": total mean input independent of K; K_ref = the fan-in of the same
                                     # connection between equal-size grids, so equal-size connections are unchanged)


@dataclass
class NeuronSpec:
    v_thresh: float = 0.61
    tau_mem: float = 10.0
    tau_refrac: float = 3.0
    tau_adapt: float = 300.0
    beta: float = 0.0174


@dataclass
class SlowSpec:
    """A slow excitatory sub-population of a layer (a filter bank: fast and slow neurons side by side). It sits on the
    layer's E sheet, receives what the layer's E population receives (the input or the previous layer's projection),
    is recurrently connected with the layer's E, I and itself (the layer's internal spec), and projects forward like E
    (to the next layer, or to the fields). Its own neuron settings, typically a longer tau_mem."""
    shape: Optional[Shape] = None    # None: the layer's E shape
    neuron: NeuronSpec = field(default_factory=lambda: NeuronSpec(tau_mem=40.0))
    in_gain: float = 1.0             # factor on the excitatory weights into it from outside the layer (a slow neuron
                                     # integrates more, so it needs its own calibration)


@dataclass
class VolumeSpec:
    """A layer as a 3D volume (a randomly connected 3D graph): the layer's E and I populations are read as (x, y, z)
    blocks, the third shape axis being depth (`depth` slabs) instead of channels. Both populations cover the same
    volume (an I grid coarser in x, y is spread over the E sheet). Every pair of neurons is connected with probability
    p_max * exp(-d^2 / 2 sigma^2) + p_global, d the 3D distance in E-sheet cells (toroidal in x, y; open in z, slabs
    `z_spacing` cells apart). The input reaches only the first `input_depth` slabs and the fields read only the last
    `output_depth` slabs, so information must cross (depth - input_depth - output_depth) slabs, through local
    connections or the sparse random long-range ones, to reach the motor output. Weights as the toroidal p_max
    connections: mean = sign * mean_scale (x inh_scale for I sources) / sqrt(expected fan-in), from the layer's
    `internal` (E sources) / `internal_i` (I sources) ConnSpecs, the network's `input` ConnSpec (input -> front slabs)
    and the fields' `conn` / `conn_i` (back slabs -> fields), so the rate calibration of the input and the field
    connections works unchanged. Only for a network with a single hidden layer and no slow sub-population."""
    depth: int = 8
    z_spacing: float = 1.0           # distance between slabs, in E-sheet cells
    sigma_cells: float = 1.0         # local kernel width (E-sheet cells), connections from E sources
    inh_sigma_ratio: float = 1.0     # ... from I sources: sigma_cells * this
    z_shift: float = 0.0             # E sources: the kernel is centred z_shift slabs deeper than the source (a net
                                     # front -> back flow on top of the recurrence; 0: isotropic)
    p_max: float = 0.8
    p_global: float = 0.01           # every pair, whatever the distance (random long-range connections)
    k_global: Optional[float] = None  # instead of p_global (which is then ignored): long-range connections as a count,
                                     # placed on top of the local ones (never duplicating one, no self-connections);
                                     # a fractional part is a per-neuron Bernoulli, so k_global is the exact mean
    k_global_mode: str = "in"        # "in": every target neuron receives k_global from E sources drawn uniformly over
                                     # the volume; "out": every E source sends k_global to uniform random targets
    k_global_i: Optional[float] = None  # the same for I sources; None: as p_global would give, i.e. "in": k_global *
                                     # n_I / n_E per target, "out": k_global per I source
    input_depth: int = 1             # input -> slabs z < input_depth
    input_sigma_cells: float = 1.0   # input -> front slabs: 2D kernel width in E-sheet cells
    input_p_max: float = 0.8
    output_depth: int = 1            # slabs z >= depth - output_depth -> fields
    field_sigma_cells: float = 1.0   # back slabs -> fields: 2D kernel width in E-sheet cells
    field_p_max: float = 0.8


@dataclass
class LayerSpec:
    e_shape: Shape = (20, 20, 3)
    i_shape: Shape = (15, 15, 3)
    neuron: NeuronSpec = field(default_factory=NeuronSpec)
    sigma: float = 0.05
    fan_in_e: float = 300            # fan-in of connections whose source is an E population (E->E, E->I, E->next)
    fan_in_i: float = 300            # fan-in of connections whose source is an I population
    internal: ConnSpec = field(default_factory=lambda: ConnSpec(p=0.005))   # the four recurrent E/I connections
                                                                            # (type "none": no recurrence)
    internal_i: Optional[ConnSpec] = None                      # ... the two from the I population (None: internal)
    to_next: ConnSpec = field(default_factory=ConnSpec)        # this layer -> next layer (E and I sources)
    to_skip: ConnSpec = field(default_factory=lambda: ConnSpec(type="none"))   # this layer -> layer k + 2's E and I
                                                               # (skipping the next layer; "none": no skip). A dict
                                                               # starts from to_next's settings. E.g. [M1, L1, M2]:
                                                               # M1 -> L1 -> M2 plus M1 -> M2 (2026-12-06)
    to_skip_i: Optional[ConnSpec] = None                       # ... from the I population (None: to_next_i, the
                                                               # forward I projection's settings, else to_skip)
    to_next_i: Optional[ConnSpec] = None                       # ... from the I population only (None: to_next). The
                                                               # inhibitory scale is x3, so with equal rates the
                                                               # feedforward inhibition outweighs the excitation 3:1;
                                                               # mean_scale 0.033 here balances it
    rule: Optional[Union[str, dict]] = None                    # learning rule of this layer (None: the default)
    optimiser: Optional[dict] = None                           # {"type", "lr", "betas"}: own optimiser for the
                                                               # synapses onto this layer (None: the main optimiser)
    optimiser_i: Optional[dict] = None                         # own optimiser for the synapses onto this layer's I
                                                               # population only (e.g. lr 0: E -> I and I -> I fixed)
    ip: Optional[Union[dict, bool]] = None                     # this layer's intrinsic plasticity: None inherits the
                                                               # run's intrinsic_plasticity, False switches it off
                                                               # here, a dict overrides keys of it (or is the whole
                                                               # setting when the run has none)
    to_next_targets: str = "both"                             # "both": this layer projects to the next layer's E and
                                                               # I populations (disynaptic feedforward inhibition:
                                                               # E_n -> I_n+1 -> E_n+1); "e": to its E population only,
                                                               # so the next layer's I cells are driven by their own
                                                               # layer (feedback inhibition only)
    to_prev: ConnSpec = field(default_factory=lambda: ConnSpec(type="none"))   # this layer -> previous layer's E and I
                                                               # (backward, E and I sources; "none": strictly
                                                               # feedforward). With to_next and the recurrence it makes
                                                               # the stack a 3D volume whose depth axis is the layer index
    to_prev_i: Optional[ConnSpec] = None                       # ... from the I population only (None: to_prev)
    to_prev_targets: str = "both"                              # "both": onto the previous layer's E and I; "i": onto
                                                               # its I population only (top-down signals then regulate
                                                               # the previous layer through its inhibition, never drive it)
    slow: Optional[SlowSpec] = None                            # a slow excitatory sub-population (None: none)
    plateau: Optional[Union[dict, bool]] = None                # this layer's bistable memory neurons: None inherits the
                                                               # network's plateau (every population), False switches it
                                                               # off here, a dict ({"g", "theta_p", "s", "tau_p",
                                                               # "gain"}) makes this layer's E population PlateauALIF
                                                               # while its I population stays standard (it can release
                                                               # them): a memory layer whose hold is built in
    volume: Optional[VolumeSpec] = None                        # the layer as a 3D volume (see VolumeSpec)
    from_input: bool = False                                   # layer k >= 1 also receives the input directly (the same
                                                               # input projection as layer 0, its own fan-in / sigma):
                                                               # e.g. a memory module as layer 0 written from the input,
                                                               # read by layer 1, which also sees the input itself
    latch: Optional[dict] = None                               # this layer's E population as LatchLIF: a self-latch P
                                                               # in the threshold with per-neuron gain kappa (negative:
                                                               # adapting; small: fading; >= ~0.6: bistable memory
                                                               # cell). Keys: kappa (0), kappa_sd (0: all equal; > 0:
                                                               # drawn N(kappa, kappa_sd) per neuron; kappa_range
                                                               # [lo, hi]: uniform per neuron), learn (per-neuron
                                                               # kappa learning: eta, sigma, eprop, drift, gradient,
                                                               # lam, k_min, k_max), theta_p (0.45),
                                                               # s (0.05), tau_p (30)
    dual: Optional[dict] = None                                # this layer's E population as DualWeightLIF (two
                                                               # integrators: V and the threshold integrator M,
                                                               # z = H(V - Vthresh + M)); every connection into it gets
                                                               # a threshold twin (same pre/post pairs, own signed
                                                               # weight into M). Keys: tau_thr (300), m_min (-Vthresh),
                                                               # m_max (0.9 Vthresh), sd_scale (0.05: twin weights
                                                               # N(b_post / sqrt(fan), sd_scale / sqrt(fan-in))),
                                                               # init "iid" (b = 0) / "neuron" (b per neuron) /
                                                               # "smooth" (b a smooth field, smooth_sigma cells),
                                                               # bias_scale (s.d. of b); src_mean {"rec_e", "rec_i",
                                                               # "ff"}: absolute twin mean per source kind


@dataclass
class FieldSpec:
    shape: Shape = (15, 15, 3)       # each field (policy, value)
    neuron: NeuronSpec = field(default_factory=lambda: NeuronSpec(beta=0.0174))
    conn: ConnSpec = field(default_factory=lambda: ConnSpec(p=0.005))   # last layer -> field
    conn_i: Optional[ConnSpec] = None                                   # ... from the I population only (None: conn)
    readout_p: float = 0.99999       # field -> head (fixed probability, weights N(0, 1 / sqrt(fan_in)))
    rule: Optional[Union[str, dict]] = None
    optimiser: Optional[dict] = None   # {"type", "lr", "betas"}: own optimiser for the synapses onto the fields
    internal: Optional[ConnSpec] = None    # None: plain fields; else each field is an E/I layer: the field (E) and its
                                           # own inhibitory population, recurrently connected like a hidden layer's
                                           # four internal connections (E->E, E->I, I->E, I->I)
    internal_ei: Optional[ConnSpec] = None  # ... the field's E -> its I population (None: internal)
    internal_i: Optional[ConnSpec] = None  # ... the connections from the field's I population (None: internal)
    i_shape: Optional[Shape] = None        # ... the field I population's shape (None: the field's)
    fan_in: Optional[float] = None         # ... their fan-in (toroidal connectivity without p_max; None: the last layer's)
    value_latch: Optional[dict] = None     # the value field as LatchLIF (same keys as a layer's "latch": kappa, kappa_sd,
                                           # kappa_range, theta_p, s, tau_p, learn): a held reward expectation. The
                                           # policy field stays standard. Put the latch_* rule keys in value_rule
    value_rule: Optional[Union[str, dict]] = None   # the value field's own rule (None: the fields' rule)
    value_pools: Optional[dict] = None     # (2026-12-23, user: the composed-sines voting head for the critic) {"gain": g,
                                           # "seed": s}: the value field's neurons are split at random into a + and a -
                                           # pool of equal size, V = g (mean rate+ - mean rate-) through fixed votes
                                           # +-g / size (set train_readout false: the votes never learn); with symmetric
                                           # feedback each neuron's VE is exactly its vote
    value_from_input: Optional[Union[bool, dict]] = None   # (2026-12-23, user) input -> value field connections (E,
                                           # plastic under the value field's rule): the critic reads the observation
                                           # directly, a shallow pathway beside the deep one (the egocentric oracle
                                           # critic nearly matched the full-state one). True: the network's input
                                           # projection (spec.input, the first layer's fan-in / sigma); a dict: overrides
    value_branch: Optional[dict] = None    # (2026-12-24, user: a better critic) the critic's own tower: {"layers": [layer
                                           # dicts as in network.layers], "input": ConnSpec overrides of the input
                                           # projection into its first layer (None: the network's), "detach": true}.
                                           # input -> V1 -> ... -> Vn -> value field, plain E/I layers (internal, to_next,
                                           # neuron, rule, optimiser, ip; no slow / volume / latch / dual / skip / to_prev)
                                           # under the hidden rule unless their own rule is set. detach (default true):
                                           # the value field no longer reads the policy tower (last layer, skip_from),
                                           # so the policy layers' links see only the motor pools and the branch's links
                                           # only the value field - the branch learns only to regress V
    skip_from: Optional[list] = None       # skip connections: earlier layers (1-based, not the last) that also project
                                           # to the fields, E (and slow) and I populations, as the last layer does. With
                                           # [1] the fields read L1 exactly as in the 1-layer network (same conn), so a
                                           # deep network with the skip contains the shallow one
    skip_conn: Optional[ConnSpec] = None   # ... their E connection (None: conn)
    skip_conn_i: Optional[ConnSpec] = None  # ... their I connection (None: conn_i, else the skip E connection)
                                            # (set skip_conn_i too when skip_conn changes the E weights)


@dataclass
class RelaySpec:
    """Reward relay: the value head's decaying reward variable (the reward context, like tonic dopamine) relayed to the
    first layer by its own set of connections. ON neurons fire with max(r, 0), OFF neurons with max(-r, 0) (rates set
    from the value head every step by the training script); fixed-probability excitatory connections into the first
    layer's E and I populations, plastic under the hidden rule like every other synapse."""
    n: int = 10                      # neurons per channel (ON, OFF)
    p: float = 0.5                   # connection probability to every first-layer neuron
    mean_scale: float = 0.1          # weight mean mean_scale / sqrt(fan-in), fan-in = p * 2n
    sd_scale: float = 0.05


@dataclass
class BooleanSpec:
    """Boolean head: one fixed random logic unit (ml_genn.neurons.BooleanUnit) per field neuron position, reading k
    field neurons from its local neighbourhood (radius cells, any channel); the heads read these units instead of the
    fields, so no gradient path leads from the heads into the network. The fields keep the TD-error transport and the
    e-prop feedback connections."""
    k: int = 2
    window: int = 10                 # input window [timesteps]
    hold: Optional[int] = None       # None: windowed inputs; else held bits, no window: a spike sets its bit for hold steps
    tables: str = "random"           # truth-table family: "random", "unate" (fixed-sign effects) or "parity" (XOR / XNOR)
    heads: str = "both"              # "both": both heads read logic units; "policy": only the policy head (the value
                                     # head reads its field directly, so the critic keeps a linear view of the network)
    position: str = "after_fields"   # "after_fields": fields -> logic -> heads; "before_fields": last layer's excitatory
                                     # populations -> logic -> fields -> heads (the learned fields can re-code the logic
                                     # outputs for the linear heads; the last layer reaches the fields only through it:
                                     # its inhibitory population does not project to the fields)
    period: Optional[int] = None     # output spike interval while 1 (None: the field neurons' refractory period)
    radius: int = 1                  # neighbourhood of each unit's inputs on the field sheet [cells]
    seed: int = 0


def motor_pools(n, num_actions, seed, layout="random", shape=None):
    """headless: the motor pool (action) of each of the n motor neurons. "random": a balanced random partition;
    "contiguous": contiguous regions of the motor sheet (shape (h, w[, c]), flat C order, every channel of a location in
    the same pool): quadrants for 4 actions on a sheet with even sides, else stripes along the second axis."""
    if layout == "random":
        return np.random.default_rng(seed).permutation(n) % num_actions
    if layout != "contiguous":
        raise ValueError(f"headless pools must be 'random' or 'contiguous', not {layout!r}")
    if shape is None or int(np.prod(shape)) != n:
        raise ValueError("contiguous motor pools need the motor population's shape")
    sh = tuple(shape) + (1,) * (3 - len(shape))
    h, w, c = sh
    y, x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    if num_actions == 4 and h % 2 == 0 and w % 2 == 0:
        cell = (y >= h // 2) * 2 + (x >= w // 2)
    else:
        cell = np.minimum(x * num_actions // w, num_actions - 1)
    return np.repeat(cell.ravel(), c).astype(np.int64)


def pool_relay(built, pop, pools):
    """headless pool credit: every member of a motor pool receives the pool's noise sample (marked is_pool; the
    compiler routes it to ISynPool): one member's own sample Noise1 / sqrt(pool size), the same distribution as the
    pool's mean sample (the mean of n independent N(0, 1) is N(0, 1 / n)). One relay synapse per member (from the
    pool's first member), instead of all pairs: n synapses per pool rather than n^2, and each target receives one
    (no contended atomic additions)."""
    size = np.bincount(pools).astype(np.float64)
    pre, post = [], []
    for k in range(len(size)):
        idx = np.nonzero(pools == k)[0]
        if len(idx) == 0:
            continue
        pre.append(np.full(len(idx), idx[0])); post.append(idx)
    pre, post = np.concatenate(pre), np.concatenate(post)
    with built.network:
        c = Connection(pop, pop, Explicit(pre_ind=pre, post_ind=post, weight=1.0 / np.sqrt(size[pools[post]])),
                       name="pool_relay", exc_inh_sign=None)
        c.is_pool = True


def boolean_inputs(shape, k, radius, rng):
    """Explicit wiring of a Boolean layer on a field sheet of shape (h, w, c): for every unit (one per field neuron),
    k distinct field neurons within radius cells (toroidal, any channel), with the weights 1, 2, ..., 2^(k-1)."""
    h, w, c = shape
    offsets = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]
    pre, post, weight = [], [], []
    for y in range(h):
        for x in range(w):
            cand = np.array([(((y + dy) % h) * w + (x + dx) % w) * c + ch for dy, dx in offsets for ch in range(c)])
            for ch in range(c):
                unit = (y * w + x) * c + ch
                chosen = rng.choice(cand, size=k, replace=False)
                pre += list(chosen); post += [unit] * k; weight += [float(2 ** j) for j in range(k)]
    return np.array(pre), np.array(post), np.array(weight)


@dataclass
class CueSpec:
    """Context cue (cued foraging): a Poisson population of two groups of n neurons, one per context, the active group
    firing at the input rate (set every move by the training script). Fixed-probability excitatory connections into
    the first layer's E and I populations, plastic under the hidden rule like the input; without hidden layers (ei_layers
    0) the cue projects to the heads, like the input."""
    n: int = 10                      # neurons per context
    p: float = 0.5                   # connection probability to every first-layer neuron
    mean_scale: float = 0.1          # weight mean mean_scale / sqrt(fan-in), fan-in = p * 2n
    sd_scale: float = 0.05


@dataclass
class TeacherSpec:
    """The teacher (user 2026-12-21; mini_table_toy MT_CRITIC grad, built from neurons): a code population (a fixed
    random sparse expansion of the input, TeacherCode units with a homeostatic threshold) and plastic teacher synapses
    from it onto every motor-pool neuron, learning G ~ E[TdE x trace(PG) | code] by the delta rule; the motor neurons
    then learn from G (the run fixes TdE at 1). links_k > 0: the code also feeds the input-conditioned feedback links
    (k static channels into every hidden population's ISynSit<k>, as SituationSpec) - the teacher's code as the
    situation code."""
    n: int = 256                     # code units
    p_in: float = 0.2                # input connection probability
    w_in: float = 1.0                # input weight sd x 1 / sqrt(fan-in)
    target: float = 0.02             # code units' target spikes per step
    tau_mem: float = 10.0
    tau_tr: float = 20.0
    th_eta: float = 0.01
    eta: float = 1e-3                # teacher synapse rate
    links_k: int = 0                 # situation channels from the code into the hidden populations (0: none)
    links_p: float = 0.1
    signal: str = "pg"               # the teacher's target per motor neuron, TdE x trace(signal): "pg" the surrogate
                                     # PG; "bern" the exact spike score (z - p) phi / (sigma p (1 - p)) of its own soma
                                     # noise (no surrogate); "contrast" z - zbar (activity deviation, no noise model)
    lam: float = 0.9                 # decay of that trace per step
    direct: bool = False             # control: the motor neurons learn from TdE x trace(PG) itself (no regression on the code)
    direct_sign: float = 1.0         # diagnostic: sign of the direct source
    fix_value: bool = False          # the value field also gets TdE = 1 (the first teacher runs' behaviour; read by run.py)


@dataclass
class StateCodeSpec:
    """State code (user 2026-12-22; mini_table_toy arms pkg / tsel): a code population (TeacherCode units: static random
    sparse inputs, homeostatic threshold) driven by the NETWORK's own spikes - "motor": the motor pools only (the
    outputs' own state, toy arm pkg); "all": every hidden E population + the motor pools (the state-selecting teacher
    with a random projection, toy arm tsel TLEARN 0). k static channels into every hidden population's ISynSit<k>, read
    only by the input-conditioned feedback links (hidden_rule.jacobian_in_feat "sit", jacobian_sit_k = k): every
    neuron sees a random projection of the same shared code."""
    source: str = "motor"            # "motor" | "all"
    n: int = 64                      # code units
    p_in: float = 0.2
    w_in: float = 1.0                # input weight sd x 1 / sqrt(fan-in)
    target: float = 0.05             # code units' target spikes per step
    tau_mem: float = 10.0
    tau_tr: float = 20.0
    th_eta: float = 0.01
    k: int = 4                       # channels
    p: float = 0.2                   # channel connection probability
    eta: float = 0.0                 # > 0 (user 2026-12-22, toy arm tsel MT_TFEAT): a learned state decoder - its input
                                     # weights learn dg = eta (Imp x - decay g) from the residual the hidden neurons
                                     # return through the same channel synapses (hidden_rule.jacobian_in_feat "sitd")
    decay: float = 1e-3
    tau_x: float = 20.0              # presynaptic spike trace of the decoder's input synapses
    direct_k: float = 16.0           # source "direct": inputs per neuron and channel (no decoder population)


@dataclass
class SituationSpec:
    """Situation code for credit only (user 2026-12-21): a Poisson population of `states` groups of n neurons, the
    current situation's group firing (set every move by the training script). k static connections into every hidden
    population, connection j into its ISynSit<j> (fixed random weights: each neuron sees its own random projection of
    the situation), read only by the input-conditioned feedback links (hidden_rule.jacobian_in_feat "sit",
    jacobian_sit_k = k) - never by the membrane, so the network itself never sees the situation."""
    states: int = 16                 # situations (snake: apple direction relative to the heading x heading = 4 x 4)
    n: int = 8                       # neurons per situation
    k: int = 4                       # channels
    p: float = 0.5                   # connection probability
    kind: str = "apple_heading"      # how the training script labels the situation
    shuffle: bool = False            # control: the labels are permuted at random every episode (same dwell statistics,
                                     # no consistency across episodes)


@dataclass
class NetworkSpec:
    input_shape: Shape = (20, 20, 3)
    input: ConnSpec = field(default_factory=lambda: ConnSpec(fan_in=300, sigma=0.1))   # input -> first layer
    layers: list = field(default_factory=lambda: [LayerSpec()])
    fields: Optional[FieldSpec] = field(default_factory=FieldSpec)   # None: heads read the last layer directly
    num_actions: int = 4
    head_tau_mem: float = 10.0
    direct_readout_p: float = 0.1    # without fields: last layer -> heads (fixed probability)
    explicit_feedback: bool = True   # random feedback connections from every hidden population to the heads
    # (headless: the motor pools' membership feedback, which carries the surrogate's policy error to the motor
    # field, is built whatever explicit_feedback says; False then only drops the hidden layers' random feedback)
    motor_feedback_fixed: bool = False   # headless: keep the motor pools' membership feedback at 1 (not adapted)
    feedback_p: float = 1.0          # ... from the EI layers (from the fields: readout_p)
    node_sigma: float = 1e-2         # membrane-noise s.d. of every hidden neuron (used by node-noise rules only)
    integrate_during_refrac: bool = True  # False: hidden ALIF neurons discard their input while refractory
    resonator: Optional[dict] = None  # {"period": P, "gain": k}: every hidden ALIF population is a ResonatorALIF
    plateau: Optional[dict] = None  # {"g", "theta_p", "s", "tau_p", "gain"}: every hidden ALIF population is a PlateauALIF
    black_box: Optional[dict] = None  # {"h": heterogeneity, "seed": s}: every hidden ALIF population (fields too) is a
                                      # BlackBoxALIF with per-neuron dynamics the learning rules are not told about
    reward_relay: Optional[RelaySpec] = None   # None: no relay of the value head's reward to the network
    reward_links: Optional[dict] = None   # the network's own neurons send reward or learning signals: {"channel":
                                     # "reward" | "signal", "topology": "random" | "mirror" (one link per existing
                                     # synapse between hidden populations: the network's own wiring) | "reverse" (the
                                     # same, backwards: each synapse i -> j gets a link j -> i), "sources":
                                     # "all" | [labels], "targets": "all" | [labels],
                                     # "k": 8, "scale": 1.0, "seed": 0} - every target neuron receives k fixed random
                                     # links (weights N(0, scale / sqrt(k)), both signs, never from itself) from the
                                     # source populations' neurons, into ISynReward (local.learned_reward) or
                                     # ISynCredit (hidden_rule.credit)
    reward_pool: Optional[dict] = None   # reward neurons (local.learned_reward) or, "channel": "signal", learning-
                                     # signal neurons (hidden_rule.credit: Delta w = c * L * ZFilter): {"n": 64, "in_from": ["L1_E"],
                                     # "k_in": 16, "in_mean": 1.0, "in_sd": 0.1, "targets": "all" | [labels], "k_out": 8,
                                     # "out_scale": 1.0, "seed": 0} - a population of ordinary hidden ALIF neurons (the
                                     # same rule as the others) reading the network through plastic excitatory synapses
                                     # and sending fixed random reward synapses (both signs) into the targets' ISynReward
    credit: Optional[dict] = None    # learned learning signal (hidden_rule.credit): {"sources": ["policy_field",
                                     # "value_field"], "k": 16, "self_k": 16, "seed": 0, "targets": "all"} - every
                                     # hidden ALIF neuron (or only the "targets" populations, labels, e.g.
                                     # ["policy_field"]: the motor neurons) gets k credit connections from each source
                                     # population (labels) and self_k from its own population (random, no
                                     # self-connection), weights 0, into ISynCredit
    relevance: Optional[dict] = None   # learned credit relevance gate (hidden_rule.relevance): same keys as credit
                                     # (default sources: every hidden population, k 16, self_k 0). Each wiring is made
                                     # twice, with the same sources: relevance connections (ISynRel) and their placebo
                                     # twins (ISynRelP), weights 0
    rank: Optional[dict] = None      # local ranking partners (hidden_rule.relevance_rank): {"pops": [labels], "k": 8,
                                     # "seed": 0} - every neuron of the listed populations gets exactly k weightless
                                     # connections from random other neurons of all of them (ISynRank)
    cue: Optional[CueSpec] = None    # None: no context-cue input (set by cued_foraging)
    situation: Optional[SituationSpec] = None   # None: no situation code (hp "situation_code"; credit only)
    teacher: Optional[TeacherSpec] = None       # None: no teacher (hp "teacher")
    state_code: Optional[StateCodeSpec] = None  # None: no state code (hp "state_code")
    boolean_head: Optional[BooleanSpec] = None   # None: the heads read the fields; else Boolean units in between
    headless: Optional[int] = None   # None: the policy head reads its field through random weights; an int (seed): the
                                     # policy field is split at random into num_actions motor pools and the policy
                                     # head only sums each pool (fixed weights 1 / pool size; the training script acts
                                     # on the most active pool), with the exact pool membership as its feedback
    motor_rule: Optional[Union[str, dict]] = None   # headless: own rule for the policy field (the motor pools), e.g.
                                                    # stronger weight noise; None: as the other fields
    motor_optimiser: Optional[dict] = None   # headless: own optimiser for the synapses onto the policy field
    local_noise: Optional[dict] = None       # locally coherent noise: {"sigma": 1.5 (sheet cells), "radius": 3 sigma,
                                             # "mode": "credit" | "inject", "populations": "all" or labels}: fixed relay
                                             # synapses within each population from its spatial neighbours (Gaussian,
                                             # toroidal in the sheet; weights summing to 1 for "credit", unit sum of
                                             # squares for "inject"); the rule needs pool_noise (and pool_noise_inject)
    motor_pool_layout: str = "random"        # headless: "random" or "contiguous" motor pools (motor_pools)
    motor_pool_credit: bool = False          # headless: relay synapses within each pool (the motor rule's pool_noise)
    motor_pool_bias: bool = False            # headless: the motor neurons get a PoolBias current (pool homeostasis)
    code: Optional[int] = None       # ei_layers 0 only: the heads read a code population of this size (Poisson, rates
                                     # set by the training script from a non-differentiable transform of the input and
                                     # the cue) instead of the input itself


@dataclass
class Built:
    network: Network
    input: Population
    layers: list          # [(e, i), ...]
    fields: Optional[tuple]   # (policy_field, value_field) or None
    policy: Population
    value: Population
    labels: dict          # Population -> name used in logs (L1_E, L1_I, ..., policy_field, value_field)
    population_rules: dict    # Population -> rule (only populations with their own rule)
    inhibitory_to_e: list = field(default_factory=list)   # the I -> E connection of every layer
    inhibitory_to_i: list = field(default_factory=list)   # the I -> I connection of every layer
    slow: list = field(default_factory=list)              # per layer: its slow sub-population, or None
    inhibitory_to_slow: list = field(default_factory=list)   # I -> slow connections (I onto excitatory, like I -> E)
    reward_relay: Optional[Population] = None              # the relay population (ON then OFF neurons) or None
    cue: Optional[Population] = None                       # the context-cue population (one group per context) or None
    code: Optional[Population] = None                      # the code population the heads read (ei_layers 0) or None
    situation: Optional[Population] = None                 # the situation-code population (credit only) or None
    teacher: Optional[Population] = None                   # the teacher's code population or None
    state_code: Optional[Population] = None                # the state-code population or None
    boolean: list = field(default_factory=list)            # Boolean head populations (policy, value), if any
    population_optimisers: dict = field(default_factory=dict)   # Population -> (owner, settings), e.g. ("L2", {...})
    extra_hidden: list = field(default_factory=list)       # further hidden populations (e.g. the reward pool)
    input_connections: list = field(default_factory=list)  # input -> first layer (excitatory, exc_inh_sign +1)

    @property
    def hidden(self):
        pops = []
        for k, layer in enumerate(self.layers):
            pops += list(layer)
            if k < len(self.slow) and self.slow[k] is not None:
                pops.append(self.slow[k])
        return pops + list(self.fields or ()) + list(self.extra_hidden)

    def layer_pops(self, k):
        """Every population of layer k: E, I and the slow sub-population if any."""
        s = self.slow[k] if k < len(self.slow) else None
        return list(self.layers[k]) + ([s] if s is not None else [])


# --------------------------------------------------------------------------------------------------------------
_LEGACY_FAN_IN = {}


def legacy_fan_in(src_shape, tgt_shape, sigma, fan_in, same):
    """Mean fan-in the legacy sampler realises for this connection (estimated once, with the global numpy random
    state saved and restored so that seeded network construction is unaffected)."""
    import contextlib, io
    from types import SimpleNamespace
    key = (tuple(src_shape), tuple(tgt_shape), float(sigma), float(fan_in), bool(same))
    if key not in _LEGACY_FAN_IN:
        state = np.random.get_state()
        try:
            np.random.seed(12345)
            c = ToroidalGaussian2D(sigma=sigma, fan_in=fan_in, weight=0.0, exact=False)
            src = SimpleNamespace(shape=tuple(src_shape))
            tgt = src if same else SimpleNamespace(shape=tuple(tgt_shape))
            with contextlib.redirect_stdout(io.StringIO()):
                c.connect(src, tgt)
            _LEGACY_FAN_IN[key] = max(1, int(round(len(c.post_ind) / int(np.prod(tgt_shape)))))
        finally:
            np.random.set_state(state)
    return _LEGACY_FAN_IN[key]


def connectivity(conn: ConnSpec, src_shape, sign, fan_in=None, sigma=None, tgt_shape=None, same=False,
                 src_sheet=None, tgt_sheet=None, centre_offsets=None):
    """The connectivity object of one connection (same weight scaling as snake.py's make_connectivity)."""
    mean_scale, sd_scale = conn.mean_scale, conn.sd_scale
    if conn.type == "permutation":
        if tgt_shape is not None and tuple(src_shape) == tuple(tgt_shape):
            m = mean_scale * (conn.inh_scale if sign == -1 else 1.0)    # fan-in 1: no 1 / sqrt(fan_in)
            return LocalPermutation(conn.perm_radius, Normal(mean=(sign or 0) * m, sd=sd_scale))
        conn = replace(conn, type="toroidal")                          # different grids: the toroidal fallback
    if conn.type == "fixed":
        fan = conn.p * np.prod(src_shape)
        if sign is None:
            sd_scale = 1.0
        return FixedProbability(conn.p, Normal(mean=(sign or 0) * mean_scale / np.sqrt(fan), sd=sd_scale / np.sqrt(fan)))
    if conn.type != "toroidal":
        raise ValueError(f"unknown connectivity type {conn.type}")
    fan = conn.fan_in if conn.fan_in is not None else fan_in
    sig = conn.sigma if conn.sigma is not None else sigma
    if fan is None or sig is None:
        raise ValueError("toroidal connectivity needs fan_in and sigma")
    if sign == -1:
        mean_scale *= conn.inh_scale
    elif sign is None:
        sd_scale = 1.0
    if conn.p_max is not None:
        if tgt_shape is None:
            raise ValueError("p_max connectivity needs the target shape")
        sigma_cells, sigma_ref = conn.sigma_cells, conn.sigma_ref
        if conn.sigma_ref == "sheet" and sigma_cells is not None:
            # sigma in cells of the sheets (a layer's E grid), on the coarser of the two sheets; every population samples
            # that neighbourhood at its own density (an I population sparser than its sheet gets fewer inputs)
            src_sheet, tgt_sheet = src_sheet or src_shape, tgt_sheet or tgt_shape
            sheet_sigma = sigma_cells * max(1.0, src_sheet[0] / tgt_sheet[0])
            sigma_cells, sigma_ref = sheet_sigma * src_shape[0] / src_sheet[0], "source"
        kw = dict(sigma=sig, fan_in=0, p_max=conn.p_max, sigma_cells=sigma_cells, sigma_ref=sigma_ref,
                  p_global=conn.p_global, p_surround=conn.p_surround, surround_ratio=conn.surround_ratio,
                  centre_shift=conn.centre_shift, centre_offsets=centre_offsets)
        probe = ToroidalGaussian2D(weight=0.0, **kw)
        w_fan = conn.weight_fan_in
        if w_fan is None:
            w_fan = max(1.0, probe.expected_fan_in(src_shape, tgt_shape))
        mean = mean_scale / np.sqrt(w_fan)
        if conn.mean_norm == "mean_field":
            k_ref = max(1.0, probe.expected_fan_in(src_shape, src_shape[:2]))
            mean = mean_scale * np.sqrt(k_ref) / w_fan
        elif conn.mean_norm != "sqrt":
            raise ValueError(f"mean_norm must be 'sqrt' or 'mean_field', not {conn.mean_norm!r}")
        return ToroidalGaussian2D(weight=Normal(mean=(sign or 0) * mean, sd=sd_scale / np.sqrt(w_fan)), **kw)
    w_fan = conn.weight_fan_in if conn.weight_fan_in is not None else fan
    sample_fan, exact = fan, conn.exact
    if conn.match_legacy:
        if tgt_shape is None:
            raise ValueError("match_legacy needs the target shape")
        sample_fan, exact = legacy_fan_in(src_shape, tgt_shape, sig, fan, same), True
    return ToroidalGaussian2D(sigma=sig, fan_in=sample_fan, weight=Normal(mean=(sign or 0) * mean_scale / np.sqrt(w_fan),
                                                                           sd=sd_scale / np.sqrt(w_fan)),
                              exact=exact)


def volume_positions(shape, sheet_side, depth_axis, z_spacing=1.0):
    """(N, 3) positions of a population's neurons in E-sheet cells, flat C order: x, y from the first two axes (scaled
    to the sheet), z = index * z_spacing along the third axis if it is depth, else 0 (channels share a location)."""
    a, b, c = shape
    i, j, k = np.meshgrid(np.arange(a), np.arange(b), np.arange(c), indexing="ij")
    pos = np.stack([(i + 0.5) * sheet_side / a, (j + 0.5) * sheet_side / b,
                    k * z_spacing if depth_axis else np.zeros_like(k, dtype=float)], -1).reshape(-1, 3)
    return pos.astype(float)


def _global_pairs(rng, n_from, pool, k, exclude_keys, key_of, same_idx=None, max_rounds=50):
    """Exactly k (fractional part: Bernoulli) distinct partners per element of n_from (an index array), drawn
    uniformly from `pool`, avoiding keys in exclude_keys (existing pairs) and self (same_idx: the element's own index
    in pool space). key_of(a, b) -> int64 pair key. Returns (from, to) index arrays."""
    if k is None or k <= 0 or len(n_from) == 0 or len(pool) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    base = int(np.floor(k))
    counts = base + (rng.random_sample(len(n_from)) < (k - base)).astype(int)
    counts = np.minimum(counts, len(pool) - (1 if same_idx is not None else 0))
    a = np.repeat(n_from, counts)
    b = pool[rng.randint(0, len(pool), len(a))]
    excl = np.unique(np.asarray(exclude_keys, np.int64))
    for _ in range(max_rounds):
        keys = key_of(a, b)
        bad = np.isin(keys, excl)
        if same_idx is not None:
            bad |= a == b
        order = np.argsort(keys, kind="stable")      # duplicates within the draw: keep the first
        dup = np.zeros(len(keys), bool)
        ks = keys[order]
        dup[order[1:]] = ks[1:] == ks[:-1]
        bad |= dup
        if not bad.any():
            break
        b[bad] = pool[rng.randint(0, len(pool), int(bad.sum()))]
    keep = ~bad
    return a[keep], b[keep]


def volume_connectivity(src_pos, tgt_pos, period, sigma, p_max, p_global, sign, mean_scale, sd_scale, inh_scale,
                        src_mask=None, tgt_mask=None, same=False, rng=None, chunk=512, z_shift=0.0,
                        k_global=None, k_global_mode="in"):
    """Explicit 3D distance-dependent connectivity (toroidal in x, y with `period`, open in z), p = p_max exp(-d^2 /
    2 sigma^2) + p_global (at most 1), no self-connections when `same`; only sources in src_mask and targets in
    tgt_mask. Weights Normal(sign * m / sqrt(K), sd_scale / sqrt(K)), m = mean_scale (x inh_scale for sign -1), K the
    expected fan-in of a connected target (at least 1). With k_global (p_global must then be 0): long-range
    connections as a count on top of the local ones, k_global per target ("in") or per source ("out"), see
    VolumeSpec.k_global."""
    rng = np.random if rng is None else rng
    ns, nt = len(src_pos), len(tgt_pos)
    src_ok = np.ones(ns, bool) if src_mask is None else np.asarray(src_mask, bool)
    tgt_idx = np.flatnonzero(np.ones(nt, bool) if tgt_mask is None else np.asarray(tgt_mask, bool))
    pre, post, k_sum = [], [], 0.0
    for c0 in range(0, len(tgt_idx), chunk):
        t = tgt_idx[c0:c0 + chunk]
        d = tgt_pos[t, None, :] - src_pos[None, :, :]
        d[..., 2] -= z_shift                    # the kernel's centre: z_shift deeper than the source
        d = np.abs(d)
        d[..., :2] = np.minimum(d[..., :2], period - d[..., :2])
        p = np.minimum(p_max * np.exp(-(d ** 2).sum(-1) / (2.0 * sigma ** 2)) + p_global, 1.0) * src_ok[None, :]
        if same:
            p[np.arange(len(t)), t] = 0.0
        k_sum += p.sum()
        ti, si = np.nonzero(rng.random_sample(p.shape) < p)
        pre.append(si); post.append(t[ti])
    pre, post = np.concatenate(pre) if pre else np.zeros(0, int), np.concatenate(post) if post else np.zeros(0, int)
    if k_global is not None and k_global > 0:
        if p_global:
            raise ValueError("volume_connectivity: give p_global or k_global, not both")
        src_idx = np.flatnonzero(src_ok)
        key = lambda s_, t_: np.asarray(t_, np.int64) * ns + np.asarray(s_, np.int64)
        existing = key(pre, post)
        if k_global_mode == "in":
            gt, gs = _global_pairs(rng, tgt_idx, src_idx, k_global, existing, lambda t_, s_: key(s_, t_),
                                   same_idx=True if same else None)
        elif k_global_mode == "out":
            gs, gt = _global_pairs(rng, src_idx, tgt_idx, k_global, existing, key, same_idx=True if same else None)
        else:
            raise ValueError(f"k_global_mode: 'in' or 'out', not {k_global_mode!r}")
        pre, post = np.concatenate([pre, gs]), np.concatenate([post, gt])
        k_sum += len(gs)
    k = max(1.0, k_sum / max(1, len(tgt_idx)))
    m = mean_scale * (inh_scale if sign == -1 else 1.0)
    w = rng.normal((sign or 0) * m / np.sqrt(k), sd_scale / np.sqrt(k), len(pre))
    return Explicit(pre_ind=pre, post_ind=post, weight=w)


def _alif(neuron: NeuronSpec, node_sigma, black_box=None, integrate_during_refrac=True, resonator=None,
         plateau=None, dual=None, latch=None):
    if latch is not None:
        if dual is not None or plateau is not None or resonator is not None or black_box is not None:
            raise ValueError("latch: not together with dual / plateau / resonator / black_box")
        k, ksd = float(latch.get("kappa", 0.0)), float(latch.get("kappa_sd", 0.0))
        if latch.get("kappa_range") is not None:          # uniform over [lo, hi] per neuron
            lo, hi = (float(v) for v in latch["kappa_range"])
            kinit = Uniform(min=lo, max=hi)
        else:
            kinit = Normal(mean=k, sd=ksd) if ksd > 0 else k
        return LatchLIF(v_thresh=neuron.v_thresh, tau_mem=neuron.tau_mem, tau_refrac=neuron.tau_refrac,
                        integrate_during_refrac=integrate_during_refrac,
                        kappa=kinit, learn=latch.get("learn"), theta_p=float(latch.get("theta_p", 0.45)),
                        s=float(latch.get("s", 0.05)), tau_p=float(latch.get("tau_p", 30.0)))
    if dual is not None:
        if plateau is not None or resonator is not None or black_box is not None:
            raise ValueError("dual: not together with plateau / resonator / black_box")
        return DualWeightLIF(v_thresh=neuron.v_thresh, tau_mem=neuron.tau_mem, tau_refrac=neuron.tau_refrac,
                             integrate_during_refrac=integrate_during_refrac,
                             tau_thr=float(dual.get("tau_thr", 300.0)),
                             m_min=float(dual.get("m_min", -neuron.v_thresh)),
                             m_max=float(dual.get("m_max", 0.9 * neuron.v_thresh)))
    kw = dict(v_thresh=neuron.v_thresh, tau_mem=neuron.tau_mem, tau_refrac=neuron.tau_refrac,
              tau_adapt=neuron.tau_adapt, beta=neuron.beta, perturbation_eps_std=node_sigma,
              integrate_during_refrac=integrate_during_refrac)
    if plateau is not None:
        return PlateauALIF(**{k: float(v) for k, v in plateau.items()}, **kw)
    if resonator is not None:
        return ResonatorALIF(period=float(resonator["period"]), gain=float(resonator.get("gain", 1.0)), **kw)
    if black_box is not None:
        return BlackBoxALIF(heterogeneity=float(black_box.get("h", 0.0)), black_box_seed=int(black_box.get("seed", 0)),
                            **kw)
    return AdaptiveLeakyIntegrateFire(**kw)


def _volume_k_global(vs, sign, n_e, n_i):
    """The long-range count of a volume projection from E (sign > 0) or I sources (see VolumeSpec.k_global_i)."""
    if vs.k_global is None:
        return None
    if sign > 0:
        return float(vs.k_global)
    if vs.k_global_i is not None:
        return float(vs.k_global_i)
    return float(vs.k_global) * (n_i / n_e if vs.k_global_mode == "in" else 1.0)


def _gain(conn: ConnSpec, g: float) -> ConnSpec:
    return conn if g == 1.0 else replace(conn, mean_scale=conn.mean_scale * g, sd_scale=conn.sd_scale * g)


def build_network(spec: NetworkSpec, default_params) -> Built:
    network = Network(default_params)
    labels, rules, optimisers, i_to_e, i_to_i, i_to_s = {}, {}, {}, [], [], []
    booleans = []
    slows = []
    field_inh = []
    value_layers = []                    # fields.value_branch: the critic's own E/I layers
    motor_pop = None
    with network:
        inp = Population(PoissonInput(), spec.input_shape)
        layers = []

        def into(target, conn, k, sign):
            """A projection's spec into a population of layer k: the slow sub-population's external excitatory
            inputs carry its in_gain."""
            s = slows[k] if k < len(slows) else None
            return _gain(conn, spec.layers[k].slow.in_gain) if (s is not None and target is s and sign > 0) else conn
        for k, ls in enumerate(spec.layers):
            if ls.volume is not None:
                if len(spec.layers) != 1 or ls.slow is not None:
                    raise ValueError("volume: only for a network with a single hidden layer and no slow population")
                vs = ls.volume
                ls = replace(ls, e_shape=tuple(ls.e_shape[:2]) + (vs.depth,), i_shape=tuple(ls.i_shape[:2]) + (vs.depth,))
                spec = replace(spec, layers=[ls])
            pl_e = spec.plateau if ls.plateau is None else (None if ls.plateau is False else ls.plateau)
            pl_i = spec.plateau if ls.plateau is None else None      # a memory layer's I population stays standard
            special = ls.dual is not None or ls.latch is not None
            if special:
                pl_e = None
            e = Population(_alif(ls.neuron, spec.node_sigma, None if special else spec.black_box,
                                 spec.integrate_during_refrac, None if special else spec.resonator,
                                 pl_e, dual=ls.dual, latch=ls.latch), ls.e_shape)
            i = Population(_alif(ls.neuron, spec.node_sigma, spec.black_box, spec.integrate_during_refrac, spec.resonator,
                         pl_i), ls.i_shape)
            for pre, post, src_shape, fan, sign in ((e, e, ls.e_shape, ls.fan_in_e, +1), (e, i, ls.e_shape, ls.fan_in_e, +1),
                                                    (i, e, ls.i_shape, ls.fan_in_i, -1), (i, i, ls.i_shape, ls.fan_in_i, -1)):
                spec_c = ls.internal_i if (sign < 0 and ls.internal_i is not None) else ls.internal
                if spec_c.type == "none":                # no recurrent connection (e.g. a frozen input copy)
                    continue
                if ls.volume is not None:
                    vs, side = ls.volume, ls.e_shape[0]
                    c = Connection(pre, post, volume_connectivity(
                        volume_positions(pre.shape, side, True, vs.z_spacing),
                        volume_positions(post.shape, side, True, vs.z_spacing), side,
                        vs.sigma_cells * (vs.inh_sigma_ratio if sign < 0 else 1.0), vs.p_max,
                        vs.p_global if vs.k_global is None else 0.0, sign,
                        spec_c.mean_scale, spec_c.sd_scale, spec_c.inh_scale, same=pre is post,
                        z_shift=vs.z_shift * vs.z_spacing if sign > 0 else 0.0,
                        k_global=_volume_k_global(vs, sign, int(np.prod(ls.e_shape)), int(np.prod(ls.i_shape))),
                        k_global_mode=vs.k_global_mode), exc_inh_sign=sign)
                    if pre is i and post is e:
                        i_to_e.append(c)
                    elif pre is i and post is i:
                        i_to_i.append(c)
                    continue
                c = Connection(pre, post, connectivity(spec_c, src_shape, sign, fan, ls.sigma, tgt_shape=post.shape,
                                                       same=pre is post, src_sheet=ls.e_shape, tgt_sheet=ls.e_shape),
                               exc_inh_sign=sign)
                if pre is i and post is e:
                    i_to_e.append(c)
                elif pre is i and post is i:
                    i_to_i.append(c)
            labels[e], labels[i] = f"L{k + 1}_E", f"L{k + 1}_I"
            if ls.rule is not None:
                rules[e] = rules[i] = ls.rule
            if ls.optimiser is not None:
                optimisers[e] = optimisers[i] = (f"L{k + 1}", ls.optimiser)
            if ls.optimiser_i is not None:                # own optimiser for the synapses onto the I population
                optimisers[i] = (f"L{k + 1}_I", ls.optimiser_i)
            s = None
            if ls.slow is not None:                  # slow sub-population: recurrent with E, I and itself
                s_shape = ls.slow.shape or ls.e_shape
                s = Population(_alif(ls.slow.neuron, spec.node_sigma, spec.black_box, spec.integrate_during_refrac, spec.resonator,
                         spec.plateau), s_shape)
                for pre, post, src_shape, fan, sign in ((e, s, ls.e_shape, ls.fan_in_e, +1), (s, e, s_shape, ls.fan_in_e, +1),
                                                        (s, s, s_shape, ls.fan_in_e, +1), (s, i, s_shape, ls.fan_in_e, +1),
                                                        (i, s, ls.i_shape, ls.fan_in_i, -1)):
                    spec_c = ls.internal_i if (sign < 0 and ls.internal_i is not None) else ls.internal
                    if spec_c.type == "none":
                        continue
                    c = Connection(pre, post, connectivity(spec_c, src_shape, sign, fan, ls.sigma, tgt_shape=post.shape,
                                                           same=pre is post, src_sheet=ls.e_shape,
                                                           tgt_sheet=ls.e_shape), exc_inh_sign=sign)
                    if pre is i:
                        i_to_s.append(c)
                labels[s] = f"L{k + 1}_S"
                if ls.rule is not None:
                    rules[s] = ls.rule
                if ls.optimiser is not None:
                    optimisers[s] = (f"L{k + 1}", ls.optimiser)
            slows.append(s)
            layers.append((e, i))
        lpops = lambda k: list(layers[k]) + ([slows[k]] if slows[k] is not None else [])
        src_pops = lambda k: [(layers[k][0], spec.layers[k].e_shape, spec.layers[k].fan_in_e, +1)] + (
            [(slows[k], slows[k].shape, spec.layers[k].fan_in_e, +1)] if slows[k] is not None else [])

        fields = None
        if spec.fields is not None:
            fs = spec.fields
            fields = (Population(_alif(fs.neuron, spec.node_sigma, spec.black_box, spec.integrate_during_refrac, spec.resonator,
                         spec.plateau), fs.shape),
                      Population(_alif(fs.neuron, spec.node_sigma, None if fs.value_latch else spec.black_box,
                                       spec.integrate_during_refrac, None if fs.value_latch else spec.resonator,
                                       None if fs.value_latch else spec.plateau, latch=fs.value_latch), fs.shape))
            labels[fields[0]], labels[fields[1]] = "policy_field", "value_field"
            if fs.rule is not None:
                rules[fields[0]] = rules[fields[1]] = fs.rule
            if fs.value_rule is not None:
                rules[fields[1]] = fs.value_rule
            if spec.motor_rule is not None:
                rules[fields[0]] = spec.motor_rule
            if fs.optimiser is not None:
                optimisers[fields[0]] = optimisers[fields[1]] = ("fields", fs.optimiser)
            if fs.internal is not None:          # fields as E/I layers: each with its own inhibitory population
                last_spec = spec.layers[-1]
                fan = fs.fan_in if fs.fan_in is not None else last_spec.fan_in_e
                i_shape = fs.i_shape or fs.shape
                for fld in fields:
                    fi = Population(_alif(fs.neuron, spec.node_sigma, spec.black_box, spec.integrate_during_refrac,
                                          spec.resonator, spec.plateau), i_shape)
                    labels[fi] = f"{labels[fld]}_I"
                    field_inh.append(fi)
                    for pre, post, sign in ((fld, fld, +1), (fld, fi, +1), (fi, fld, -1), (fi, fi, -1)):
                        spec_c = (fs.internal_i if (sign < 0 and fs.internal_i is not None) else
                                  fs.internal_ei if (post is fi and fs.internal_ei is not None) else fs.internal)
                        if spec_c.type == "none":
                            continue
                        c = Connection(pre, post, connectivity(spec_c, pre.shape, sign, fan, last_spec.sigma,
                                                               tgt_shape=post.shape, same=pre is post,
                                                               src_sheet=fs.shape, tgt_sheet=fs.shape),
                                       exc_inh_sign=sign)
                        if pre is fi and post is fld:
                            i_to_e.append(c)
                        elif pre is fi and post is fi:
                            i_to_i.append(c)
            if spec.motor_optimiser is not None:
                optimisers[fields[0]] = ("motor", spec.motor_optimiser)
            for fld, fi in zip(fields, field_inh):   # a field's I population learns like the field
                if fld in rules:
                    rules[fi] = rules[fld]
                if fld in optimisers:
                    optimisers[fi] = optimisers[fld]

        policy = Population(LeakyIntegrate(tau_mem=spec.head_tau_mem, bias=0.0, readout="var"), spec.num_actions)
        value = Population(LeakyIntegrate(tau_mem=spec.head_tau_mem, bias=0.0, readout="var"), 1)

        cue = Population(PoissonInput(), (2 * spec.cue.n,)) if spec.cue is not None else None
        if not layers:
            # no hidden layers (ei_layers 0): the heads read the input directly, fully connected, and learn with the
            # readout rule alone - the strictly online counterpart of a linear policy / value on the raw frame
            if spec.fields is not None or spec.reward_relay is not None:
                raise ValueError("ei_layers 0: the heads read the input directly; set network.fields to null and use "
                                 "no reward relay")
            # the heads read the input (and the cue) directly, or a code population computed from them by the
            # training script (spec.code: the cue then enters only through the code)
            code = Population(PoissonInput(), (int(spec.code),)) if spec.code else None
            sources = [code] if code is not None else [inp] + ([cue] if cue is not None else [])
            for head in (policy, value):
                for src in sources:
                    Connection(src, head, connectivity(ConnSpec(type="fixed", p=1.0), src.shape, None),
                               exc_inh_sign=None)
            Connection(policy, value, Dense(weight=1.0), feedback_name="tde_transport")
            return Built(network, inp, layers, None, policy, value, labels, rules, i_to_e, i_to_i,
                         slow=slows, inhibitory_to_slow=i_to_s, population_optimisers=optimisers, cue=cue, code=code)
        # input -> first layer (excitatory)
        first = spec.layers[0]
        input_conns = []
        for target in (lpops(0) if first.volume is None else []):
            input_conns.append(Connection(inp, target, connectivity(into(target, spec.input, 0, +1), spec.input_shape,
                                                                    +1, first.fan_in_e, first.sigma,
                                                                    tgt_shape=target.shape, tgt_sheet=first.e_shape),
                                          exc_inh_sign=+1))
        for k in range(1, len(spec.layers)):  # direct input into later layers (from_input)
            lk = spec.layers[k]
            if not lk.from_input:
                continue
            if lk.volume is not None:
                raise ValueError("from_input: not for volume layers")
            for target in lpops(k):
                input_conns.append(Connection(inp, target, connectivity(into(target, spec.input, k, +1),
                                                                        spec.input_shape, +1, lk.fan_in_e, lk.sigma,
                                                                        tgt_shape=target.shape, tgt_sheet=lk.e_shape),
                                              exc_inh_sign=+1))
        if first.volume is not None:          # input -> the volume's front slabs (2D kernel on the sheet)
            vs, side = first.volume, first.e_shape[0]
            for target in layers[0]:
                tp = volume_positions(target.shape, side, True, vs.z_spacing)
                input_conns.append(Connection(inp, target, volume_connectivity(
                    volume_positions(spec.input_shape, side, False), tp * np.array([1.0, 1.0, 0.0]), side,
                    vs.input_sigma_cells, vs.input_p_max, 0.0, +1, spec.input.mean_scale, spec.input.sd_scale,
                    spec.input.inh_scale, tgt_mask=tp[:, 2] < vs.input_depth * vs.z_spacing - 1e-9),
                    exc_inh_sign=+1))
        # reward relay -> first layer (its own connections; excitatory, plastic like the input)
        relay = None
        if spec.reward_relay is not None:
            rs = spec.reward_relay
            relay = Population(PoissonInput(), (2 * rs.n,))
            for target in layers[0]:
                Connection(relay, target, connectivity(ConnSpec(type="fixed", p=rs.p, mean_scale=rs.mean_scale,
                                                                sd_scale=rs.sd_scale), (2 * rs.n,), +1),
                           exc_inh_sign=+1)
        # context cue -> first layer (its own connections; excitatory, plastic like the input)
        if cue is not None:
            cs = spec.cue
            for target in layers[0]:
                Connection(cue, target, connectivity(ConnSpec(type="fixed", p=cs.p, mean_scale=cs.mean_scale,
                                                              sd_scale=cs.sd_scale), cue.shape, +1),
                           exc_inh_sign=+1)
        # layer k -> layer k+1 (centre_shift: one displacement field per step, on the target layer's sheet, shared by
        # all its populations so that neighbouring E, I and slow neurons are displaced together)
        from ml_genn.connectivity.local_permutation import local_shift_field
        for k in range(len(layers) - 1):
            ls = spec.layers[k]
            shift = max(ls.to_next.centre_shift, (ls.to_next_i or ls.to_next).centre_shift)
            sheet = spec.layers[k + 1].e_shape
            offsets = local_shift_field(sheet[0], sheet[1], shift, np.random) if shift > 0 else None
            sources = [(p, sh, f, sg, ls.to_next) for p, sh, f, sg in src_pops(k)] + [
                (layers[k][1], ls.i_shape, ls.fan_in_i, -1, ls.to_next_i or ls.to_next)]
            for src, src_shape, fan, sign, conn in sources:
                if conn.type == "none":
                    continue
                if ls.to_next_targets not in ("both", "e"):
                    raise ValueError(f"to_next_targets must be 'both' or 'e', not {ls.to_next_targets!r}")
                targets = lpops(k + 1) if ls.to_next_targets == "both" else [t for t in lpops(k + 1)
                                                                              if t is not layers[k + 1][1]]
                for target in targets:
                    Connection(src, target, connectivity(into(target, conn, k + 1, sign), src_shape, sign, fan, ls.sigma,
                                                         tgt_shape=target.shape, src_sheet=ls.e_shape,
                                                         tgt_sheet=spec.layers[k + 1].e_shape,
                                                         centre_offsets=offsets),
                               exc_inh_sign=sign)
        # layer k -> layer k+2 (skip: e.g. M1 -> M2 past L1), into every population of layer k+2
        for k in range(len(layers)):
            ls = spec.layers[k]
            if ls.to_skip.type == "none" and (ls.to_skip_i is None or ls.to_skip_i.type == "none"):
                continue
            if k + 2 >= len(layers):
                raise ValueError(f"to_skip: layer {k + 1} has no layer k + 2 (only {len(layers)} layers)")
            # from I only as the forward projection does (feedforward_inhibition False: to_next_i "none")
            skip_i = ls.to_skip_i if ls.to_skip_i is not None else (
                ls.to_next_i if ls.to_next_i is not None else ls.to_skip)
            sources = [(p, sh, f, sg, ls.to_skip) for p, sh, f, sg in src_pops(k)] + [
                (layers[k][1], ls.i_shape, ls.fan_in_i, -1, skip_i)]
            for src, src_shape, fan, sign, conn in sources:
                if conn.type == "none":
                    continue
                for target in lpops(k + 2):
                    Connection(src, target, connectivity(into(target, conn, k + 2, sign), src_shape, sign, fan,
                                                         ls.sigma, tgt_shape=target.shape, src_sheet=ls.e_shape,
                                                         tgt_sheet=spec.layers[k + 2].e_shape),
                               exc_inh_sign=sign)
        # layer k -> layer k-1 (backward: with to_next a 3D volume with local connections in both depth directions)
        for k in range(1, len(layers)):
            ls = spec.layers[k]
            for src, src_shape, fan, sign, conn in ((layers[k][0], ls.e_shape, ls.fan_in_e, +1, ls.to_prev),
                                                    (layers[k][1], ls.i_shape, ls.fan_in_i, -1, ls.to_prev_i or ls.to_prev)):
                if conn.type == "none":
                    continue
                if ls.to_prev_targets not in ("both", "i"):
                    raise ValueError(f"to_prev_targets must be 'both' or 'i', not {ls.to_prev_targets!r}")
                for target in (layers[k - 1] if ls.to_prev_targets == "both" else layers[k - 1][1:]):
                    Connection(src, target, connectivity(conn, src_shape, sign, fan, ls.sigma, tgt_shape=target.shape,
                                                         src_sheet=ls.e_shape, tgt_sheet=spec.layers[k - 1].e_shape),
                               exc_inh_sign=sign)
        last, last_spec = layers[-1], spec.layers[-1]
        if spec.headless is not None and spec.boolean_head is not None and (
                fields is None or spec.boolean_head.position != "before_fields"):
            raise ValueError("headless: a boolean_head only before the fields")
        if spec.boolean_head is not None and fields is None:
            raise ValueError("boolean_head: the Boolean units read the field layers (network.fields must be set)")
        if spec.boolean_head is not None and spec.boolean_head.heads not in ("both", "policy"):
            raise ValueError(f"boolean_head heads must be 'both' or 'policy', not {spec.boolean_head.heads!r}")
        if spec.boolean_head is not None and spec.boolean_head.position not in ("after_fields", "before_fields"):
            raise ValueError(f"boolean_head position must be 'after_fields' or 'before_fields', not "
                             f"{spec.boolean_head.position!r}")
        logic_first = spec.boolean_head is not None and spec.boolean_head.position == "before_fields"
        if fields is not None:
            fs = spec.fields
            field_sources = ([(p, sh, f, sg, fs.conn) for p, sh, f, sg in src_pops(len(layers) - 1)]
                             + [(last[1], last_spec.i_shape, last_spec.fan_in_i, -1, fs.conn_i or fs.conn)])
            if logic_first:
                # before_fields: one logic unit per excitatory neuron of the last layer, reading k of them locally; the
                # fields read the logic units (signed weights: a logic output carries no sign) and nothing else
                bs = spec.boolean_head
                period = bs.period if bs.period is not None else int(round(fs.neuron.tau_refrac or 3))
                logic_sources = []
                for src, src_shape, fan, sign, conn in field_sources:
                    if sign < 0:
                        continue
                    bpop = Population(BooleanUnit(k=bs.k, window=bs.window, period=period, hold=bs.hold,
                                                  tables=bs.tables, seed=bs.seed + len(booleans)), src_shape)
                    pre, post, w = boolean_inputs(src_shape, bs.k, bs.radius,
                                                  np.random.default_rng(bs.seed + 100 + len(booleans)))
                    Connection(src, bpop, Explicit(pre_ind=pre, post_ind=post, weight=w), exc_inh_sign=None)
                    labels[bpop] = f"logic_{len(booleans)}"
                    booleans.append(bpop)
                    logic_sources.append((bpop, src_shape, fan, None, conn))
                field_sources = logic_sources
            vb = fs.value_branch
            detach = vb is not None and vb.get("detach", True)
            for fld in (fields[:1] if detach else fields):       # last layer (or its logic units) -> fields
                for src, src_shape, fan, sign, conn in field_sources:
                    if conn.type == "none":
                        continue
                    if last_spec.volume is not None and not logic_first:     # the volume's back slabs -> fields
                        vs, side = last_spec.volume, last_spec.e_shape[0]
                        sp = volume_positions(src.shape, side, True, vs.z_spacing)
                        Connection(src, fld, volume_connectivity(
                            sp * np.array([1.0, 1.0, 0.0]), volume_positions(fld.shape, side, False), side,
                            vs.field_sigma_cells, vs.field_p_max, 0.0, sign, conn.mean_scale, conn.sd_scale,
                            conn.inh_scale, src_mask=sp[:, 2] >= (vs.depth - vs.output_depth) * vs.z_spacing - 1e-9),
                                   exc_inh_sign=sign)
                        continue
                    Connection(src, fld, connectivity(conn, src_shape, sign, fan, last_spec.sigma, tgt_shape=fld.shape,
                                                      src_sheet=last_spec.e_shape, tgt_sheet=fs.shape),
                               exc_inh_sign=sign)
            for kk in (fs.skip_from or ()):                      # skip connections: earlier layers -> fields
                if not 1 <= kk < len(layers):
                    raise ValueError(f"fields skip_from {kk}: needs a layer before the last (1..{len(layers) - 1})")
                if logic_first:
                    raise ValueError("fields skip_from cannot be combined with a boolean_head before the fields")
                ks = spec.layers[kk - 1]
                se = fs.skip_conn or fs.conn
                si = fs.skip_conn_i or fs.conn_i or se
                srcs = ([(p_, sh, f, sg, se) for p_, sh, f, sg in src_pops(kk - 1)]
                        + [(layers[kk - 1][1], ks.i_shape, ks.fan_in_i, -1, si)])
                for fld in (fields[:1] if detach else fields):
                    for src, src_shape, fan, sign, conn in srcs:
                        if conn.type == "none":
                            continue
                        Connection(src, fld, connectivity(conn, src_shape, sign, fan, ks.sigma, tgt_shape=fld.shape,
                                                          src_sheet=ks.e_shape, tgt_sheet=fs.shape),
                                   exc_inh_sign=sign)
            if fs.value_from_input:                             # input -> value field (the shallow critic pathway)
                first = spec.layers[0]
                vfi = spec.input if fs.value_from_input is True else _merge(spec.input, fs.value_from_input)
                Connection(inp, fields[1], connectivity(vfi, spec.input_shape, +1, first.fan_in_e,
                                                        first.sigma, tgt_shape=fields[1].shape, tgt_sheet=fs.shape),
                           exc_inh_sign=+1)
            if vb is not None:                                  # the critic's own tower: input -> V1 .. Vn -> value
                bls = vb["layers"]
                for k, ls in enumerate(bls):
                    if any(getattr(ls, a) is not None for a in ("slow", "volume", "latch", "dual")) or \
                            ls.to_prev.type != "none" or ls.to_skip.type != "none" or ls.from_input:
                        raise ValueError("value_branch layers: plain E/I layers only (no slow / volume / latch / dual /"
                                         " to_prev / to_skip / from_input)")
                    e = Population(_alif(ls.neuron, spec.node_sigma, spec.black_box, spec.integrate_during_refrac,
                                         spec.resonator, spec.plateau), ls.e_shape)
                    i = Population(_alif(ls.neuron, spec.node_sigma, spec.black_box, spec.integrate_during_refrac,
                                         spec.resonator, spec.plateau), ls.i_shape)
                    for pre, post, src_shape, fan, sign in ((e, e, ls.e_shape, ls.fan_in_e, +1),
                                                            (e, i, ls.e_shape, ls.fan_in_e, +1),
                                                            (i, e, ls.i_shape, ls.fan_in_i, -1),
                                                            (i, i, ls.i_shape, ls.fan_in_i, -1)):
                        spec_c = ls.internal_i if (sign < 0 and ls.internal_i is not None) else ls.internal
                        if spec_c.type == "none":
                            continue
                        c = Connection(pre, post, connectivity(spec_c, src_shape, sign, fan, ls.sigma,
                                                               tgt_shape=post.shape, same=pre is post,
                                                               src_sheet=ls.e_shape, tgt_sheet=ls.e_shape),
                                       exc_inh_sign=sign)
                        if pre is i and post is e:
                            i_to_e.append(c)
                        elif pre is i and post is i:
                            i_to_i.append(c)
                    labels[e], labels[i] = f"V{k + 1}_E", f"V{k + 1}_I"
                    if ls.rule is not None:
                        rules[e] = rules[i] = ls.rule
                    if ls.optimiser is not None:
                        optimisers[e] = optimisers[i] = (f"V{k + 1}", ls.optimiser)
                    if k == 0:                                  # input -> V1 (E and I)
                        vin = vb["input"] or spec.input
                        for target in (e, i):
                            input_conns.append(Connection(inp, target, connectivity(
                                vin, spec.input_shape, +1, ls.fan_in_e, ls.sigma, tgt_shape=target.shape,
                                tgt_sheet=ls.e_shape), exc_inh_sign=+1))
                    else:                                       # V_k-1 -> V_k
                        ps, (pe, pi) = bls[k - 1], value_layers[-1]
                        for src, src_shape, fan, sign, conn in ((pe, ps.e_shape, ps.fan_in_e, +1, ps.to_next),
                                                                (pi, ps.i_shape, ps.fan_in_i, -1,
                                                                 ps.to_next_i or ps.to_next)):
                            if conn.type == "none":
                                continue
                            for target in ((e, i) if ps.to_next_targets == "both" else (e,)):
                                Connection(src, target, connectivity(conn, src_shape, sign, fan, ps.sigma,
                                                                     tgt_shape=target.shape, src_sheet=ps.e_shape,
                                                                     tgt_sheet=ls.e_shape), exc_inh_sign=sign)
                    value_layers.append((e, i))
                ls, (e, i) = bls[-1], value_layers[-1]          # Vn -> value field (the fields' conn / conn_i)
                for src, src_shape, fan, sign, conn in ((e, ls.e_shape, ls.fan_in_e, +1, fs.conn),
                                                        (i, ls.i_shape, ls.fan_in_i, -1, fs.conn_i or fs.conn)):
                    if conn.type == "none":
                        continue
                    Connection(src, fields[1], connectivity(conn, src_shape, sign, fan, ls.sigma,
                                                            tgt_shape=fields[1].shape, src_sheet=ls.e_shape,
                                                            tgt_sheet=fs.shape), exc_inh_sign=sign)
            for fld, head, name in ((fields[0], policy, "policy_feedback"), (fields[1], value, "value_feedback")):
                if (spec.boolean_head is not None and not logic_first
                        and (spec.boolean_head.heads == "both" or head is policy)):
                    bs = spec.boolean_head
                    period = bs.period if bs.period is not None else int(round(fs.neuron.tau_refrac or 3))
                    bpop = Population(BooleanUnit(k=bs.k, window=bs.window, period=period, hold=bs.hold,
                                                  tables=bs.tables, seed=bs.seed + len(booleans)), fs.shape)
                    pre, post, w = boolean_inputs(fs.shape, bs.k, bs.radius,
                                                  np.random.default_rng(bs.seed + 100 + len(booleans)))
                    Connection(fld, bpop, Explicit(pre_ind=pre, post_ind=post, weight=w), exc_inh_sign=None)
                    labels[bpop] = name.replace("_feedback", "_boolean")
                    booleans.append(bpop)
                    readout_src = bpop
                else:
                    readout_src = fld
                if spec.headless is not None and head is policy:
                    n_field = int(np.prod(fs.shape))
                    pools = motor_pools(n_field, spec.num_actions, spec.headless, spec.motor_pool_layout, fs.shape)
                    motor_pop = (fld, pools)
                    size = np.bincount(pools, minlength=spec.num_actions).astype(np.float64)
                    Connection(readout_src, head, Explicit(pre_ind=np.arange(n_field), post_ind=pools,
                                                           weight=1.0 / size[pools]), exc_inh_sign=None)
                    # the surrogate's policy error back to the motor field through the pool membership: always built
                    # (the motor pools learn only through it), whatever explicit_feedback says
                    fb = Connection(fld, head, Explicit(pre_ind=np.arange(n_field), post_ind=pools,
                                                        weight=np.ones(n_field)), feedback_name=name, exc_inh_sign=None)
                    if spec.motor_feedback_fixed:
                        fb.frozen_feedback = True          # the compiler leaves it out of the optimiser
                    continue
                if head is value and fs.value_pools:      # the voting critic: fixed +- pools
                    n_field = int(np.prod(fs.shape))
                    vp = dict(fs.value_pools)
                    sign = np.where(np.random.default_rng(int(vp.get("seed", 0))).permutation(n_field) < n_field // 2,
                                    1.0, -1.0)
                    size = np.where(sign > 0, (sign > 0).sum(), (sign < 0).sum()).astype(np.float64)
                    Connection(readout_src, head, Explicit(pre_ind=np.arange(n_field), post_ind=np.zeros(n_field, int),
                                                           weight=sign * float(vp.get("gain", 2.0)) / size),
                               exc_inh_sign=None)
                else:
                    Connection(readout_src, head, connectivity(ConnSpec(type="fixed", p=fs.readout_p), fs.shape, None),
                               exc_inh_sign=None)
                if spec.explicit_feedback and not (head is value and fs.value_pools):   # voting critic: VE = its vote
                    Connection(fld, head, FixedProbability(fs.readout_p, Normal(sd=1.0 / np.sqrt(spec.num_actions))),
                               feedback_name=name, exc_inh_sign=None)
        else:                                                    # heads read the last layer directly
            for src, src_shape in [(p, sh) for p, sh, _, _ in src_pops(len(layers) - 1)] + [(last[1], last_spec.i_shape)]:
                for head in (policy, value):
                    if spec.headless is not None and head is policy:
                        continue
                    Connection(src, head, connectivity(ConnSpec(type="fixed", p=spec.direct_readout_p), src_shape, None),
                               exc_inh_sign=None)
            if spec.headless is not None and spec.motor_optimiser is not None:
                raise ValueError("headless without fields: motor_optimiser acts on the policy field (set network.fields)")
            if spec.headless is not None and spec.motor_rule is not None:
                rules[last[0]] = spec.motor_rule   # the motor pools are the last layer's E neurons
            if spec.headless is not None:
                # headless without fields: the motor pools are the last layer's E neurons (the layer is the motor
                # population); the value head reads the last layer as usual
                n_e = int(np.prod(last_spec.e_shape))
                pools = motor_pools(n_e, spec.num_actions, spec.headless, spec.motor_pool_layout, last_spec.e_shape)
                motor_pop = (last[0], pools)
                size = np.bincount(pools, minlength=spec.num_actions).astype(np.float64)
                Connection(last[0], policy, Explicit(pre_ind=np.arange(n_e), post_ind=pools, weight=1.0 / size[pools]),
                           exc_inh_sign=None)          # (e-prop's feedback: the EI layers' random feedback below)

        # TD-error transport into the value head: from the policy head and every hidden population
        Connection(policy, value, Dense(weight=1.0), feedback_name="tde_transport")
        for k in range(len(layers)):
            for pop in lpops(k):
                Connection(pop, value, Dense(weight=1.0), feedback_name="tde_transport")
        for fld in list(fields or ()) + field_inh:
            Connection(fld, value, Dense(weight=1.0), feedback_name="tde_transport")
        for pop in [p for l in value_layers for p in l]:        # the critic's tower
            Connection(pop, value, Dense(weight=1.0), feedback_name="tde_transport")

        # explicit random feedback from the EI layers
        if spec.explicit_feedback:
            for k in range(len(layers)):
                for pop in lpops(k):
                    for head, name in ((policy, "policy_feedback"), (value, "value_feedback")):
                        Connection(pop, head, FixedProbability(spec.feedback_p,
                                                               Normal(sd=1.0 / np.sqrt(spec.num_actions))),
                                   feedback_name=name, exc_inh_sign=None)
            for pop in [p for l in value_layers for p in l]:    # the critic's tower: value feedback only
                Connection(pop, value, FixedProbability(spec.feedback_p, Normal(sd=1.0 / np.sqrt(spec.num_actions))),
                           feedback_name="value_feedback", exc_inh_sign=None)
    built = Built(network, inp, layers, fields, policy, value, labels, rules, i_to_e, i_to_i, reward_relay=relay,
                  slow=slows, inhibitory_to_slow=i_to_s, population_optimisers=optimisers, cue=cue, boolean=booleans)
    built.input_connections = input_conns
    built.value_layers = value_layers
    if any(ls.dual is not None for ls in spec.layers):
        add_threshold_twins(built, spec)
    if spec.reward_pool is not None:
        add_reward_pool(built, spec, spec.reward_pool)
    built.motor_population = motor_pop[0] if motor_pop is not None else None   # headless: the vote population
    if spec.reward_links is not None:
        add_reward_links(built, spec.reward_links, spec)
    if spec.local_noise is not None:
        add_local_noise(built, spec.local_noise, spec)
    if spec.motor_pool_credit or spec.motor_pool_bias:
        if motor_pop is None:
            raise ValueError("headless pool_credit / pool_homeo need headless motor pools")
        if spec.motor_pool_credit:
            pool_relay(built, *motor_pop)
        if spec.motor_pool_bias:
            motor_pop[0].pool_bias = True
    if spec.credit is not None:
        add_credit_connections(built, spec.credit)
    if spec.relevance is not None:
        add_relevance_connections(built, spec.relevance)
    if spec.rank is not None:
        add_rank_connections(built, spec.rank)
    if spec.situation is not None:
        add_situation(built, spec.situation)
    if spec.teacher is not None:
        add_teacher(built, spec.teacher)
    if spec.state_code is not None:
        add_state_code(built, spec.state_code)
    return built


def add_state_code(built, sc):
    """StateCodeSpec: the code population, its static random inputs from the network's own spikes and its k situation
    channels into every hidden E / I population."""
    if sc.source not in ("motor", "all", "direct", "local"):
        raise ValueError("state_code.source: 'motor', 'all', 'direct' or 'local'")
    if sc.source == "local":   # (user 2026-12-22) direct reads from the neighbour layers only, one channel per relation:
        # channel 0 = the layer below (the input for layer 0), 1 = its own layer, 2 = the layer above (the motor pools for
        # the top layer); ~direct_k inputs per neuron and channel. 3 connection groups per target population at any depth
        # (needs hidden_rule.jacobian_sit_k = 3)
        if sc.k != 3:
            raise ValueError("state_code.source 'local': k must be 3 (below / own / above)")
        es = [e for e, _ in built.layers]
        with built.network:
            for li, (e, i) in enumerate(built.layers):
                below = es[li - 1] if li > 0 else built.input
                above = es[li + 1] if li + 1 < len(es) else (built.fields[0] if built.fields else None)
                for pop in (e, i):
                    if pop is None:
                        continue
                    for j, src in enumerate((below, e, above)):
                        if src is None:
                            continue
                        n_s = int(np.prod(src.shape))
                        c = Connection(src, pop, FixedProbability(min(1.0, sc.direct_k / n_s),
                                                                  Normal(sd=1.0 / np.sqrt(max(1.0, sc.direct_k)))),
                                       exc_inh_sign=None, name=f"scl{j}_{built.labels.get(pop, id(pop))}")
                        c.is_sit = True
                        c.sit_channel = j
        return
    if sc.source == "direct":   # no decoder (user 2026-12-22, toy MT_DREAD): every hidden population's k situation
        # channels read the network state directly - static sparse random connections from every hidden E population
        # and the motor pools, ~direct_k inputs per neuron and channel (linear: the link features low-pass and
        # standardise them)
        srcs = [e for e, _ in built.layers if e is not None] + ([built.fields[0]] if built.fields else [])
        n_in = sum(int(np.prod(p.shape)) for p in srcs)
        pd = min(1.0, sc.direct_k / n_in)
        with built.network:
            for e, i in built.layers:
                for pop in (e, i):
                    if pop is None:
                        continue
                    for j in range(sc.k):
                        for q, src in enumerate(srcs):
                            c = Connection(src, pop, FixedProbability(pd, Normal(sd=1.0 / np.sqrt(max(1.0, sc.direct_k)))),
                                           exc_inh_sign=None,
                                           name=f"scd{j}_{q}_{built.labels.get(pop, id(pop))}")
                            c.is_sit = True
                            c.sit_channel = j
        return
    srcs = [built.fields[0]] if built.fields else []   # the motor pools
    if sc.source == "all":
        srcs = [e for e, _ in built.layers if e is not None] + srcs
    if not srcs:
        raise ValueError("state_code: no source populations (needs the motor pools for 'motor')")
    n_in = sum(int(np.prod(p.shape)) for p in srcs)
    fan = max(1.0, sc.p_in * n_in)
    with built.network:
        code = Population(TeacherCode(tau_mem=sc.tau_mem, tau_tr=sc.tau_tr, target=sc.target, th_eta=sc.th_eta),
                          (int(sc.n),))
        for q, src in enumerate(srcs):
            c = Connection(src, code, FixedProbability(sc.p_in, Normal(sd=sc.w_in / np.sqrt(fan))),
                           exc_inh_sign=None, name=f"sc_in{q}")
            c.is_tch_in = True
            c.sd_eta, c.sd_decay, c.sd_tau = float(sc.eta), float(sc.decay), float(sc.tau_x)
        fan_s = max(1.0, sc.p * sc.n)
        for e, i in built.layers:
            for pop in (e, i):
                if pop is None:
                    continue
                for j in range(sc.k):
                    c = Connection(code, pop, FixedProbability(sc.p, Normal(sd=1.0 / np.sqrt(fan_s))),
                                   exc_inh_sign=None, name=f"scsit{j}_{built.labels.get(pop, id(pop))}")
                    c.is_sit = True
                    c.sit_channel = j
                    c.sitd = True   # returns the residual to the decoder when the target's links are "sitd"
    built.state_code = code


def add_teacher(built, ts):
    """TeacherSpec: the code population, its static random inputs, the teacher synapses onto the motor pools and
    (links_k > 0) the code's situation channels into the hidden populations."""
    if not built.fields:
        raise ValueError("teacher: needs the headless motor pools (fields)")
    n_in = int(np.prod(built.input.shape))
    fan = max(1.0, ts.p_in * n_in)
    with built.network:
        code = Population(TeacherCode(tau_mem=ts.tau_mem, tau_tr=ts.tau_tr, target=ts.target, th_eta=ts.th_eta),
                          (int(ts.n),))
        c = Connection(built.input, code, FixedProbability(ts.p_in, Normal(sd=ts.w_in / np.sqrt(fan))),
                       exc_inh_sign=None, name="tch_in")
        c.is_tch_in = True
        c = Connection(code, built.fields[0], Dense(0.0), exc_inh_sign=None, name="tch_motor")
        c.is_tch = True
        c.tch_eta = float(ts.eta)
        if ts.links_k:
            fan_s = max(1.0, ts.links_p * ts.n)
            for e, i in built.layers:
                for pop in (e, i):
                    if pop is None:
                        continue
                    for j in range(ts.links_k):
                        c = Connection(code, pop, FixedProbability(ts.links_p, Normal(sd=1.0 / np.sqrt(fan_s))),
                                       exc_inh_sign=None, name=f"tchsit{j}_{built.labels.get(pop, id(pop))}")
                        c.is_sit = True
                        c.sit_channel = j
    built.teacher = code


def add_situation(built, ss):
    """SituationSpec: the situation population and its k static channels into every hidden E / I population."""
    size = ss.states * ss.n
    fan = max(1.0, ss.p * size)
    with built.network:
        sit = Population(PoissonInput(), (size,))
        for e, i in built.layers:
            for pop in (e, i):
                if pop is None:
                    continue
                for j in range(ss.k):
                    c = Connection(sit, pop, FixedProbability(ss.p, Normal(sd=1.0 / np.sqrt(fan))), exc_inh_sign=None,
                                   name=f"sit{j}_{built.labels.get(pop, id(pop))}")
                    c.is_sit = True
                    c.sit_channel = j
    built.situation = sit


def _hidden_positions(built, spec, pops):
    """Positions (E-sheet cells) of the given hidden populations for the 'local' link topology: per layer, each
    population on the layer's E sheet; a volume layer adds its depth axis (z_spacing). Returns ({pop: (N, 3)}, side,
    open-z flag)."""
    pos, side = {}, None
    for k, layer in enumerate(built.layers):
        ls = spec.layers[k] if spec is not None and k < len(spec.layers) else None
        vol = ls.volume if ls is not None else None
        side_k = int(layer[0].shape[0])
        side = side_k if side is None else side
        for p in layer:
            if p is None or p not in pops:
                continue
            shape = tuple(p.shape) + (1,) * (3 - len(p.shape))
            q = volume_positions(shape, side_k, vol is not None, vol.z_spacing if vol is not None else 1.0)
            if vol is None:                     # stacked 2D layers: a layer's own plane, one cell per layer apart
                q[:, 2] = float(k)
            pos[p] = q
    top = max((float(q[:, 2].max()) for q in pos.values()), default=0.0)
    for p in (built.fields or ()):          # the fields read the top of the network: on the sheet, at the top
        if p is not None and p in pops and p not in pos:
            shape = tuple(p.shape) + (1,) * (3 - len(p.shape))
            q = volume_positions(shape, side, False); q[:, 2] = top
            pos[p] = q
    missing = [p for p in pops if p not in pos]
    if missing:
        raise NotImplementedError("reward_links local: populations without a position (" +
                                  ", ".join(built.labels.get(p, str(p)) for p in missing) + ")")
    return pos, side


def add_local_noise(built, cfg, spec):
    """Locally coherent noise (see NetworkSpec.local_noise): per population, fixed relay synapses (is_pool, into
    ISynPool) from every neuron within `radius` of each neuron (self included), Gaussian weights of width sigma."""
    unknown = set(cfg) - {"sigma", "radius", "mode", "populations"}
    if unknown:
        raise KeyError(f"network.local_noise: unknown keys {sorted(unknown)}")
    mode = cfg.get("mode", "credit")
    if mode not in ("credit", "inject"):
        raise ValueError(f"network.local_noise.mode must be 'credit' or 'inject', not {mode!r}")
    sig = float(cfg.get("sigma", 1.5)); rad = float(cfg.get("radius", 3.0 * sig))
    by_label = {lab: pop for pop, lab in built.labels.items()}
    alif = [p for p in built.hidden if isinstance(p.neuron, AdaptiveLeakyIntegrateFire)]
    v = cfg.get("populations", "all")
    pops = alif if v == "all" else [by_label[lab] for lab in v]
    if spec is not None and spec.motor_pool_credit and built.fields is not None:
        pops = [p for p in pops if p is not built.fields[0]]       # the motor pools relay within their pools
    pos, side = _hidden_positions(built, spec, set(pops))
    with built.network:
        for p in pops:
            q = pos[p]; posts, pres, ws = [], [], []
            for a in range(0, len(q), 512):                   # row chunks (large populations)
                d = np.abs(q[a:a + 512, None, :] - q[None, :, :])
                d[:, :, :2] = np.minimum(d[:, :, :2], side - d[:, :, :2])
                dist2 = (d * d).sum(2)
                w = np.exp(-dist2 / (2.0 * sig * sig)) * (dist2 <= rad * rad)
                w = w / (w.sum(1, keepdims=True) if mode == "credit" else np.sqrt((w * w).sum(1, keepdims=True)))
                r, cidx = np.nonzero(w > 0)                   # w[post, pre]
                posts.append(r + a); pres.append(cidx); ws.append(w[r, cidx])
            post, pre, wv = np.concatenate(posts), np.concatenate(pres), np.concatenate(ws)
            c = Connection(p, p, Explicit(pre_ind=pre, post_ind=post, weight=wv),
                           name=f"noise_relay_{built.labels[p]}", exc_inh_sign=None)
            c.is_pool = True


def _forward_hops(built, target):
    """Forward hops from every population to `target` along the network's own (non-feedback, non-special)
    connections: the length of the shortest path (target itself 0); populations that cannot reach it are absent."""
    special = ("is_relay", "is_credit", "is_reward", "is_signal", "is_route", "is_pool", "is_back",
               "is_relevance", "is_relevance_placebo", "is_rank", "is_pivot_shadow", "is_jac_fb", "is_sit", "is_tch", "is_tch_in")
    into = {}
    for c in built.network.connections:
        if c.is_feedback or any(getattr(c, a, False) for a in special):
            continue
        into.setdefault(c.target(), set()).add(c.source())
    hops, frontier = {target: 0}, [target]
    while frontier:
        nxt = []
        for t in frontier:
            for src in into.get(t, ()):
                if src not in hops:
                    hops[src] = hops[t] + 1
                    nxt.append(src)
        frontier = nxt
    return hops


def add_reward_links(built, cfg, spec=None):
    """Reward / learning-signal / route links between the network's own neurons (see NetworkSpec.reward_links).
    topology: "random" (k senders per target from all sources), "mirror" / "reverse" (along / back along the network's
    own wiring) or "local" (k senders per target drawn without replacement with probability ~ exp(-d^2 / 2 sigma^2),
    d the distance in E-sheet cells, toroidal in x, y; sigma = cfg["sigma"], default 1.5) or "direct" (headless,
    channel "route": direct feedback from the motor population to every hidden population that can influence it,
    one hop whatever the depth, as e-prop's feedback without a head. The links of a neuron fill the cone of its
    possible influence: h = forward hops from its population to the motor population (shortest path over the
    network's wiring), cone width sigma_h = sigma + sigma_per_hop * (h - 1) sheet cells; k motor senders drawn
    without replacement within cutoff * sigma_h (sheet distance, toroidal), probability ~ exp(-d^2 / 2 sigma_h^2).
    init "random" with hidden_rule.route_eta 0: fixed random feedback (DFA); init "zero" with route_eta > 0 (and
    route_score_decay > 0 for the delayed, indirect influence): learned direct sensitivities)."""
    unknown = set(cfg) - {"channel", "sources", "targets", "k", "scale", "seed", "topology", "init", "sigma",
                          "sigma_per_hop", "cutoff"}
    if cfg.get("init", "random") not in ("random", "zero"):
        raise ValueError("network.reward_links.init must be 'random' or 'zero'")
    zero = cfg.get("init", "random") == "zero"     # trained links (hidden_rule.link_eta) start harmless
    topology = cfg.get("topology", "random")
    if topology not in ("random", "mirror", "reverse", "local", "direct"):
        raise ValueError("network.reward_links.topology must be 'random', 'mirror', 'reverse', 'local' or 'direct', "
                         f"not {topology!r}")
    if unknown:
        raise KeyError(f"network.reward_links: unknown keys {sorted(unknown)}")
    channel = cfg.get("channel", "reward")
    if channel not in ("reward", "signal", "route", "back"):
        raise ValueError(f"network.reward_links.channel must be 'reward', 'signal', 'route' or 'back', not {channel!r}")
    by_label = {lab: pop for pop, lab in built.labels.items()}
    alif = [p for p in built.hidden if isinstance(p.neuron, AdaptiveLeakyIntegrateFire)]
    pick = lambda v: alif if v == "all" else [by_label[lab] for lab in v]
    for key in ("sources", "targets"):
        v = cfg.get(key, "all")
        if v != "all":
            missing = [lab for lab in v if lab not in by_label]
            if missing:
                raise KeyError(f"network.reward_links.{key}: unknown populations {missing} (have {sorted(by_label)})")
    sources, targets = pick(cfg.get("sources", "all")), pick(cfg.get("targets", "all"))
    k, scale = int(cfg.get("k", 8)), float(cfg.get("scale", 1.0))
    rng = np.random.default_rng(int(cfg.get("seed", 0)))

    def link(src, tgt, pre, post, indeg):
        w = (np.zeros(len(pre)) if zero else
             rng.normal(0.0, 1.0, len(pre)) * scale / np.sqrt(np.maximum(indeg[post], 1)))
        c = Connection(src, tgt, Explicit(pre, post, w), name=f"{channel}link_{built.labels[src]}_to_{built.labels[tgt]}")
        if channel == "reward":
            c.is_reward = True
        elif channel == "route":      # routed credit: learned computation sensitivities (hidden_rule.route)
            c.is_route = True
        elif channel == "back":       # the sender's activity deviation into the receiver's ISynBack (backprop_source links)
            c.is_back = True
        else:
            c.is_signal = True

    if topology in ("mirror", "reverse"):   # along the network's own wiring (reverse: back along each synapse)
        special = ("is_relay", "is_credit", "is_reward", "is_signal", "is_route", "is_pool", "is_back",
               "is_relevance", "is_relevance_placebo", "is_rank", "is_pivot_shadow", "is_jac_fb", "is_sit", "is_tch", "is_tch_in")
        plan = []
        for c in list(built.network.connections):
            src_, tgt_ = (c.source(), c.target()) if topology == "mirror" else (c.target(), c.source())
            if (c.is_feedback or any(getattr(c, a, False) for a in special) or src_ not in sources
                    or tgt_ not in targets):
                continue
            pre, post = getattr(c.connectivity, "pre_ind", None), getattr(c.connectivity, "post_ind", None)
            if (pre is None or post is None) and type(c.connectivity).__name__ == "Dense":   # all-to-all
                n_s, n_t = int(np.prod(c.source().shape)), int(np.prod(c.target().shape))
                pre, post = np.repeat(np.arange(n_s), n_t), np.tile(np.arange(n_t), n_s)
            if pre is None or post is None:
                raise NotImplementedError(f"reward_links {topology}: {c.name} ({type(c.connectivity).__name__}) has "
                                          "no explicit indices")
            pre, post = np.asarray(pre), np.asarray(post)
            plan.append((src_, tgt_, pre, post) if topology == "mirror" else (src_, tgt_, post, pre))
        indeg = {}
        for src, tgt, pre, post in plan:      # in-degree over all mirrored links into each target neuron
            indeg[tgt] = indeg.get(tgt, 0) + np.bincount(post, minlength=int(np.prod(tgt.shape)))
        with built.network:
            for src, tgt, pre, post in plan:
                link(src, tgt, pre, post, indeg[tgt])
        return
    if topology == "direct":
        if channel not in ("route", "back"):
            raise ValueError("network.reward_links topology 'direct' is for the route and back channels")
        motor = getattr(built, "motor_population", None)
        if motor is None:
            raise ValueError("network.reward_links topology 'direct' needs headless motor pools (its source)")
        sig0, sig_hop = float(cfg.get("sigma", 1.5)), float(cfg.get("sigma_per_hop", 1.0))
        cut = float(cfg.get("cutoff", 2.5))
        if sig0 <= 0 or sig_hop < 0 or cut <= 0:
            raise ValueError("network.reward_links direct: sigma, cutoff > 0 and sigma_per_hop >= 0")
        hops = _forward_hops(built, motor)
        tgts = [p for p in targets if p is not motor and p in hops]
        pos, side = _hidden_positions(built, spec, set(tgts) | {motor})
        mp = pos[motor][:, :2]
        with built.network:
            for tgt in tgts:
                sg = sig0 + sig_hop * (hops[tgt] - 1)
                pre_l, post_l = [], []
                for j, q in enumerate(pos[tgt][:, :2]):
                    d = np.abs(mp - q)
                    d = np.minimum(d, side - d)                                  # toroidal sheet
                    d2 = (d * d).sum(1)
                    inside = np.nonzero(d2 <= (cut * sg) ** 2)[0]
                    if len(inside) == 0:
                        continue
                    kk = min(k, len(inside))
                    g = -d2[inside] / (2.0 * sg * sg) - np.log(-np.log(rng.random(len(inside))))   # Gumbel top-k
                    pre_l.append(inside[np.argpartition(-g, kk - 1)[:kk]]); post_l.append(np.full(kk, j))
                if not pre_l:
                    continue
                pre, post = np.concatenate(pre_l), np.concatenate(post_l)
                link(motor, tgt, pre, post, np.bincount(post, minlength=int(np.prod(tgt.shape))))
        return
    sizes = [int(np.prod(p.shape)) for p in sources]
    offs = np.concatenate([[0], np.cumsum(sizes)])
    if topology == "local":
        pos, side = _hidden_positions(built, spec, set(sources) | set(targets))
        src_pos = np.concatenate([pos[p] for p in sources])
        sig = float(cfg.get("sigma", 1.5))
        with built.network:
            for tgt in targets:
                tp = pos[tgt]; n_t = len(tp)
                own = sources.index(tgt) if tgt in sources else None
                kk = min(k, int(offs[-1]) - (1 if own is not None else 0))
                order = np.empty((n_t, kk), dtype=np.int64)
                for j in range(n_t):
                    d = np.abs(src_pos - tp[j])
                    d[:, :2] = np.minimum(d[:, :2], side - d[:, :2])           # toroidal sheet
                    logp = -(d * d).sum(1) / (2.0 * sig * sig)
                    if own is not None:
                        logp[offs[own] + j] = -np.inf                           # never the target itself
                    g = logp - np.log(-np.log(rng.random(len(logp))))         # Gumbel top-k: sampling w/o replacement
                    order[j] = np.argpartition(-g, kk - 1)[:kk]
                for si, src in enumerate(sources):
                    sel = (order >= offs[si]) & (order < offs[si + 1])
                    if not sel.any():
                        continue
                    post = np.nonzero(sel)[0]
                    pre = order[sel] - offs[si]
                    link(src, tgt, pre, post, np.full(n_t, kk))
        return
    with built.network:
        for tgt in targets:
            n_t = int(np.prod(tgt.shape))
            own = sources.index(tgt) if tgt in sources else None
            n_all = int(offs[-1])
            # k distinct sources per target over the concatenated source neurons, never the target itself
            kk = min(k, n_all - (1 if own is not None else 0))
            order = np.empty((n_t, kk), dtype=np.int64)
            for j in range(n_t):
                if own is None:
                    order[j] = rng.choice(n_all, kk, replace=False)
                else:                       # draw from n_all - 1 and skip the target's own index
                    me = offs[own] + j
                    x = rng.choice(n_all - 1, kk, replace=False)
                    order[j] = x + (x >= me)
            for si, src in enumerate(sources):
                sel = (order >= offs[si]) & (order < offs[si + 1])
                if not sel.any():
                    continue
                post = np.nonzero(sel)[0]
                pre = order[sel] - offs[si]
                link(src, tgt, pre, post, np.full(n_t, kk))


def add_reward_pool(built, spec, cfg):
    """Reward neurons (see NetworkSpec.reward_pool): added to built.extra_hidden with the label "reward_pool"; their
    reward synapses are marked is_reward (the compiler routes them to ISynReward and keeps them fixed)."""
    unknown = set(cfg) - {"n", "in_from", "k_in", "in_mean", "in_sd", "targets", "k_out", "out_scale", "seed", "rule",
                          "channel"}
    channel = cfg.get("channel", "reward")
    if channel not in ("reward", "signal"):
        raise ValueError(f"network.reward_pool.channel must be 'reward' or 'signal', not {channel!r}")
    if unknown:
        raise KeyError(f"network.reward_pool: unknown keys {sorted(unknown)}")
    by_label = {lab: pop for pop, lab in built.labels.items()}
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    n = int(cfg.get("n", 64))
    in_from = list(cfg.get("in_from", ["L1_E"]))
    targets_cfg = cfg.get("targets", "all")
    missing = [lab for lab in in_from + ([] if targets_cfg == "all" else list(targets_cfg)) if lab not in by_label]
    if missing:
        raise KeyError(f"network.reward_pool: unknown populations {missing} (have {sorted(by_label)})")
    targets = ([p for p in built.hidden if isinstance(p.neuron, AdaptiveLeakyIntegrateFire)] if targets_cfg == "all"
               else [by_label[lab] for lab in targets_cfg])
    k_in, k_out = int(cfg.get("k_in", 16)), int(cfg.get("k_out", 8))
    m, sd, out_scale = float(cfg.get("in_mean", 1.0)), float(cfg.get("in_sd", 0.1)), float(cfg.get("out_scale", 1.0))
    layer = spec.layers[0]
    with built.network:
        pool = Population(_alif(layer.neuron, spec.node_sigma, spec.black_box, spec.integrate_during_refrac,
                                spec.resonator, spec.plateau), (n, 1, 1))
        built.labels[pool] = "reward_pool"
        for lab in in_from:                 # the network -> the reward neurons: plastic, excitatory
            src = by_label[lab]
            n_s = int(np.prod(src.shape)); kk = min(k_in, n_s)
            pre = rng.random((n, n_s)).argsort(1)[:, :kk].ravel()
            post = np.repeat(np.arange(n), kk)
            w = rng.normal(m / np.sqrt(kk), sd / np.sqrt(kk), len(pre))
            Connection(src, pool, Explicit(pre, post, w), name=f"reward_pool_from_{lab}", exc_inh_sign=+1)
        for tgt in targets:                 # the reward neurons -> every target's reward input: fixed, both signs
            n_t = int(np.prod(tgt.shape)); kk = min(k_out, n)
            pre = rng.random((n_t, n)).argsort(1)[:, :kk].ravel()
            post = np.repeat(np.arange(n_t), kk)
            w = rng.normal(0.0, out_scale / np.sqrt(kk), len(pre))
            c = Connection(pool, tgt, Explicit(pre, post, w), name=f"{channel}_to_{built.labels[tgt]}")
            if channel == "reward":         # a reward the target credits through its noise score (local.learned_reward)
                c.is_reward = True
            else:                           # a learning signal the target uses e-prop style (hidden_rule.credit)
                c.is_signal = True
        # the TD error reaches the reward neurons like every other hidden population (without it their TD-gated
        # terms - drift, contrast - are zero and they are never rewarded for what works)
        if built.value is not None:
            Connection(pool, built.value, Dense(weight=1.0), feedback_name="tde_transport")
        built.extra_hidden.append(pool)
        if cfg.get("rule") is not None:     # the reward neurons' own rule (replaces the global one for them)
            built.population_rules[pool] = cfg["rule"]


def add_credit_connections(built, cfg):
    """Credit connections for the learned learning signal (see NetworkSpec.credit and HiddenRuleConfig.credit): fixed
    in-degree, uniformly random sources, weight 0, marked is_credit (the compiler gives them their own learning rule and
    routes them to ISynCredit)."""
    unknown = set(cfg) - {"sources", "k", "self_k", "seed", "targets"}
    if unknown:
        raise KeyError(f"network.credit: unknown keys {sorted(unknown)}")
    by_label = {lab: pop for pop, lab in built.labels.items()}
    sources = list(cfg.get("sources", ["policy_field", "value_field"]))
    missing = [lab for lab in sources if lab not in by_label]
    if missing:
        raise KeyError(f"network.credit: unknown source populations {missing} (have {sorted(by_label)})")
    k, self_k = int(cfg.get("k", 16)), int(cfg.get("self_k", 16))
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    targets = [p for p in built.hidden if isinstance(p.neuron, AdaptiveLeakyIntegrateFire)]
    if cfg.get("targets", "all") != "all":   # e.g. ["policy_field"]: only the motor neurons learn a signal
        wanted = list(cfg["targets"])
        bad = [lab for lab in wanted if lab not in by_label or by_label[lab] not in targets]
        if bad:
            raise KeyError(f"network.credit.targets: {bad} are not hidden ALIF populations "
                           f"(have {sorted(built.labels[p] for p in targets)})")
        targets = [by_label[lab] for lab in wanted]
    with built.network:
        for tgt in targets:
            n_t = int(np.prod(tgt.shape))
            plan = [(by_label[lab], k, lab) for lab in sources] + ([(tgt, self_k, "self")] if self_k > 0 else [])
            for src, kk, lab in plan:
                n_s = int(np.prod(src.shape))
                same = src is tgt
                kk = min(kk, n_s - (1 if same else 0))
                if kk <= 0:
                    continue
                order = rng.random((n_t, n_s)).argsort(1)
                if same:   # drop each target's own index, keep the first kk of the rest
                    order = np.stack([row[row != j][:kk] for j, row in enumerate(order)])
                else:
                    order = order[:, :kk]
                pre = order.ravel()
                post = np.repeat(np.arange(n_t), kk)
                c = Connection(src, tgt, Explicit(pre, post, 0.0), name=f"credit_{lab}_to_{built.labels[tgt]}")
                c.is_credit = True


def add_relevance_connections(built, cfg):
    """Relevance connections for the learned credit relevance gate (see NetworkSpec.relevance and
    HiddenRuleConfig.relevance): as the credit connections (fixed in-degree, uniformly random sources, weight 0), each
    wiring made twice - marked is_relevance (ISynRel, predicting the neuron's relevance target) and
    is_relevance_placebo (ISynRelP, predicting its placebo); the same sources, so the placebo is a fair null."""
    unknown = set(cfg) - {"sources", "k", "self_k", "seed", "targets"}
    if unknown:
        raise KeyError(f"network.relevance: unknown keys {sorted(unknown)}")
    by_label = {lab: pop for pop, lab in built.labels.items()}
    alif = [p for p in built.hidden if isinstance(p.neuron, AdaptiveLeakyIntegrateFire)]
    sources = list(cfg.get("sources", [built.labels[p] for p in built.hidden]))
    missing = [lab for lab in sources if lab not in by_label]
    if missing:
        raise KeyError(f"network.relevance: unknown source populations {missing} (have {sorted(by_label)})")
    k, self_k = int(cfg.get("k", 16)), int(cfg.get("self_k", 0))
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    targets = alif
    if cfg.get("targets", "all") != "all":
        wanted = list(cfg["targets"])
        bad = [lab for lab in wanted if lab not in by_label or by_label[lab] not in alif]
        if bad:
            raise KeyError(f"network.relevance.targets: {bad} are not hidden ALIF populations "
                           f"(have {sorted(built.labels[p] for p in alif)})")
        targets = [by_label[lab] for lab in wanted]
    with built.network:
        for tgt in targets:
            n_t = int(np.prod(tgt.shape))
            plan = [(by_label[lab], k, lab) for lab in sources if by_label[lab] is not tgt]
            plan += [(tgt, self_k if built.labels[tgt] not in sources else max(self_k, k), "self")]
            for src, kk, lab in plan:
                n_s = int(np.prod(src.shape))
                same = src is tgt
                kk = min(kk, n_s - (1 if same else 0))
                if kk <= 0:
                    continue
                order = rng.random((n_t, n_s)).argsort(1)
                if same:   # drop each target's own index, keep the first kk of the rest
                    order = np.stack([row[row != j][:kk] for j, row in enumerate(order)])
                else:
                    order = order[:, :kk]
                pre, post = order.ravel(), np.repeat(np.arange(n_t), kk)
                name = f"relevance_{lab}_to_{built.labels[tgt]}"
                c = Connection(src, tgt, Explicit(pre, post, 0.0), name=name)
                c.is_relevance = True
                c = Connection(src, tgt, Explicit(pre, post, 0.0), name=f"{name}_placebo")
                c.is_relevance_placebo = True


def add_rank_connections(built, cfg):
    """Local ranking partners (see NetworkSpec.rank): every neuron of the listed populations gets exactly k incoming
    weightless connections (is_rank, ISynRank) from neurons drawn uniformly at random from all of them (not itself),
    so its partners are a random sample of the whole ranked network and their mean is the sum / k."""
    from ml_genn.connectivity import Explicit
    unknown = set(cfg) - {"pops", "k", "seed"}
    if unknown:
        raise KeyError(f"network.rank: unknown keys {sorted(unknown)}")
    by_label = {lab: pop for pop, lab in built.labels.items()}
    labs = list(cfg["pops"])
    missing = [lab for lab in labs if lab not in by_label]
    if missing:
        raise KeyError(f"network.rank: unknown populations {missing} (have {sorted(by_label)})")
    pops = [by_label[lab] for lab in labs]
    sizes = [int(np.prod(p.shape)) for p in pops]
    off = np.concatenate([[0], np.cumsum(sizes)])
    n, k = int(off[-1]), int(cfg.get("k", 8))
    if k >= n:
        raise ValueError(f"network.rank: k {k} must be below the number of ranked neurons {n}")
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    src = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        others = rng.choice(n - 1, k, replace=False)
        src[i] = others + (others >= i)            # skip the neuron itself
    tgt = np.repeat(np.arange(n), k)
    src = src.ravel()
    with built.network:
        for a, pa in enumerate(pops):
            for b, pb in enumerate(pops):
                m = (src >= off[a]) & (src < off[a + 1]) & (tgt >= off[b]) & (tgt < off[b + 1])
                if not m.any():
                    continue
                c = Connection(pa, pb, Explicit(src[m] - off[a], tgt[m] - off[b], 0.0),
                               name=f"rank_{labs[a]}_to_{labs[b]}")
                c.is_rank = True


# --------------------------------------------------------------------------------------------------------------
def _shape(x, channels):
    if isinstance(x, int):
        return (x, x, channels)
    return tuple(x)


def _merge(obj, d):
    """Recursively update a dataclass from a plain dict (unknown keys are an error)."""
    if d is None:
        return obj
    kw = {}
    names = {f.name for f in dc_fields(obj)}
    late = ("skip_conn", "skip_conn_i")             # merged after the connections they start from
    for k, v in sorted(d.items(), key=lambda kv: kv[0] in late):
        if k not in names:
            raise KeyError(f"{type(obj).__name__} has no field '{k}' (fields: {sorted(names)})")
        cur = getattr(obj, k)
        off = cur is None or getattr(cur, "type", None) == "none"
        if off and k in ("to_next_i", "to_prev", "to_skip") and isinstance(v, dict):
            cur = obj.to_next                   # inhibitory feedforward / backward: start from the to_next settings
        if off and k == "to_skip_i" and isinstance(v, dict):
            cur = kw.get("to_skip", obj.to_skip) if getattr(kw.get("to_skip", obj.to_skip), "type", "none") != "none" \
                else obj.to_next
        if off and k == "to_prev_i" and isinstance(v, dict):
            cur = obj.to_prev if getattr(obj.to_prev, "type", "none") != "none" else obj.to_next
        if off and k == "conn_i" and isinstance(v, dict):
            cur = obj.conn
        if off and k == "skip_conn" and isinstance(v, dict):
            cur = kw.get("conn", obj.conn)
        if off and k == "skip_conn_i" and isinstance(v, dict):
            cur = kw.get("skip_conn", obj.skip_conn) or kw.get("conn_i", obj.conn_i) or kw.get("conn", obj.conn)
        if off and k == "internal_i" and isinstance(v, dict):
            cur = kw.get("internal", obj.internal) or ConnSpec()
        if cur is None and k in ("internal", "internal_ei") and isinstance(v, dict):
            cur = ConnSpec()                        # e.g. FieldSpec.internal (None by default: plain fields)
        if cur is None and k == "slow" and isinstance(v, dict):
            cur = SlowSpec()
        if cur is None and k == "volume" and isinstance(v, dict):
            cur = VolumeSpec()
        kw[k] = _merge(cur, v) if hasattr(cur, "__dataclass_fields__") and isinstance(v, dict) else v
    return replace(obj, **kw)


# "toroidal": "local" -- distance-dependent connectivity: each pair connected with probability
# p_max * exp(-d^2 / 2 sigma^2), d in cells of the source grid. sigma_cells 1.75 with p_max 1 (every source in a ~2-cell
# neighbourhood) reproduces the realised statistics of the legacy network (45-75 inputs at a median ~2 cells; the
# legacy input projection was wider, ~2.5 cells). Connections into depth k use p_max * p_max_decay^k and
# sigma_cells * sigma_decay^k (k = 0 the first layer, the fields at depth ei_layers): decays < 1 = fan-in descending
# with depth. Weights are scaled by the expected fan-in. Between layers of different sizes sigma is measured in cells of
# the coarser grid (ConnSpec.sigma_ref): big -> small pools (fan-in grows with the size ratio; lower that connection's
# p_max for sparse pooling), small -> big upsamples (neighbouring targets share most inputs). p_global adds random
# long-range connections between hidden layers (not the input projection): a small-world graph.
# inhibition_sigma_ratio: spread of the recurrent connections from the I population (I -> E, I -> I) relative to
# sigma_cells (None: the same). > 1: excitation narrower than inhibition (lateral inhibition, a "Mexican hat").
# feedforward_inhibition False (default): projections between layers and into the fields come from the E populations
# only (long-range projections excitatory, inhibition local, as in cortex). With inhibitory feedforward at x3 weight
# and I rates >= E rates, every layer after the first and the fields start silent (legacy networks included).
# ff_gain / field_gain: mean_scale of the excitatory projections between layers / into the fields (weights
# gain / sqrt(fan-in); the recurrent connections keep 0.1). At 0.1 activity fades with depth (3 layers: L2 < 1 Hz, L3
# and the fields silent); ff_gain 0.5-0.6 keeps every layer at ~10-15 Hz. The fields have no inhibitory population of
# their own, so they need a lower gain (0.6 drives them to ~70 Hz).
# sigma_ref "sheet" (default): sigma is in cells of the layers' sheets (their E grids). With "coarser" the 15x15 I
# population pooled the 20x20 input and E layer as if it were a coarser layer: ~1.5x the excitatory drive of legacy,
# I at ~30 Hz holding E at ~12 Hz (legacy E ~ I ~ 30 Hz); with sheet-referenced sigma E ~ I ~ 20 Hz.
# input_sigma_ref "source": the input projection samples the input (sigma in input cells) instead of pooling it; a
# 6x6 layer under a 20x20 input otherwise reads ~2/3 of the whole input per neuron (fan-in ~770).
# weight_fan_in: scale every weight by 1/sqrt(weight_fan_in) instead of the expected fan-in. 300 = the legacy weight
# scale (legacy scaled by the requested 300 but realised 45-147 inputs: ~2.3x weaker synapses than "local", with the
# fixed-size weight noise correspondingly larger relative to the weights).
# backward_gain: projections from every layer back to the previous one (E sources; I sources too with
# feedforward_inhibition), with the same connectivity as the forward projection into the previous layer and
# mean_scale backward_gain (0: none, strictly feedforward). backward_gain = ff_gain makes the stack a symmetric 3D volume
# (depth = layer index, spread one layer in depth); smaller values bias the volume towards the forward direction.
# mean_norm "mean_field": each neuron's total mean input does not depend on its fan-in. Not the default: with "sqrt"
# pooling connections over-drive their targets (a 20 -> 8 input puts an 8x8 layer at ~40 Hz), but the E/I balance of
# the standard 20/15 layers relies on it (E 20x20 -> I 15x15 pools); "mean_field" weakens I and every layer runs hotter.
LOCAL_DEFAULTS = {"p_max": 1.0, "sigma_cells": 1.75, "input_sigma_cells": 2.5, "p_max_decay": 1.0, "sigma_decay": 1.0,
                  "p_global": 0.0, "feedforward_inhibition": False, "ff_gain": 0.5, "inhibition_sigma_ratio": None,
                  "field_gain": 0.25, "mean_norm": "sqrt",
                  "input_sigma_ref": "coarser", "weight_fan_in": None,
                  "sigma_ref": "sheet", "inhibition_scale": 3.0, "backward_gain": 0.0}


def spec_from_hparams(hp, input_shape, num_actions, channels=3):
    """The spec of snake.py's network from the hyperparameters; the optional "network" key overrides any part.

    Layer shortcuts in "network": {"layers": [{"e": 30, "i": 20, "rule": ...}, ...]} (sizes as ints) or full LayerSpec
    fields; "fields": null removes the fields; {"fields": {"shape": 6}} resizes them."""
    mode = hp.get("toroidal", "exact")
    if mode not in ("exact", "legacy", "matched", "local"):
        raise ValueError(f"toroidal must be 'exact', 'legacy', 'matched' or 'local', not {mode!r}")
    exact = mode in ("exact", "matched")
    matched = mode == "matched"
    if mode == "local":
        loc = {**LOCAL_DEFAULTS, **(hp.get("local") or {})}
        unknown = set(loc) - set(LOCAL_DEFAULTS)
        if unknown:
            raise KeyError(f"local: unknown keys {sorted(unknown)} (keys: {sorted(LOCAL_DEFAULTS)})")

        def conn(k, ff=False, **kw):   # connections into depth k (0: the first layer): p_max * p_max_decay^k
            if ff:
                kw["mean_scale"] = loc["field_gain" if ff == "field" else "ff_gain"]
            return ConnSpec(p_max=loc["p_max"] * loc["p_max_decay"] ** k,
                            sigma_cells=loc["sigma_cells"] * loc["sigma_decay"] ** k, p_global=loc["p_global"],
                            mean_norm=loc["mean_norm"], weight_fan_in=loc["weight_fan_in"], sigma_ref=loc["sigma_ref"],
                            inh_scale=loc["inhibition_scale"], **kw)
        input_conn = ConnSpec(p_max=loc["p_max"], sigma_cells=loc["input_sigma_cells"], mean_norm=loc["mean_norm"],
                              sigma_ref=loc["input_sigma_ref"], weight_fan_in=loc["weight_fan_in"])
        if loc["input_sigma_ref"] == "coarser" and loc["sigma_ref"] == "sheet":
            input_conn = replace(input_conn, sigma_ref="sheet")
    else:
        def conn(k, ff=False, **kw):
            return ConnSpec(exact=exact, match_legacy=matched, **kw)
        input_conn = ConnSpec(fan_in=hp["fan_in"], sigma=0.1, exact=exact, match_legacy=matched)

    ff_i = None
    if mode == "local" and not loc["feedforward_inhibition"]:
        ff_i = ConnSpec(type="none")

    def base_layer(k):
        internal_i = None
        if mode == "local" and loc["inhibition_sigma_ratio"] is not None:     # I -> E / I -> I spread: ratio x E's
            internal_i = replace(conn(k), sigma_cells=conn(k).sigma_cells * loc["inhibition_sigma_ratio"])
        to_prev, to_prev_i = ConnSpec(type="none"), None
        if mode == "local" and loc["backward_gain"] and k > 0:    # into depth k - 1, like the forward projection there
            to_prev, to_prev_i = replace(conn(k - 1), mean_scale=loc["backward_gain"]), ff_i
        return LayerSpec(e_shape=(hp["hid_e"],) * 2 + (channels,), i_shape=(hp["hid_i"],) * 2 + (channels,),
                         fan_in_e=hp["fan_in"], fan_in_i=hp["fan_in"], internal=conn(k), internal_i=internal_i,
                         to_next=conn(k + 1, ff=True),
                         to_next_i=ff_i, to_next_targets=hp.get("feedforward_targets", "both"),
                         to_prev=to_prev, to_prev_i=to_prev_i)
    spec = NetworkSpec(input_shape=input_shape, num_actions=num_actions, input=input_conn,
                       layers=[base_layer(k) for k in range(hp["ei_layers"])],
                       fields=FieldSpec(shape=(hp["hid_i"],) * 2 + (channels,), conn=conn(hp["ei_layers"], ff="field", p=0.005),
                                        conn_i=ff_i),
                       explicit_feedback=hp["explicit_feedback"], node_sigma=hp["node_sigma"],
                       black_box=hp.get("black_box"),
                       integrate_during_refrac=bool(hp.get("integrate_during_refrac", True)),
                       resonator=hp.get("resonator"), plateau=hp.get("plateau"))
    net = dict(hp.get("network") or {})
    if "layers" in net:
        if hp["ei_layers"] != 1 and len(net["layers"]) != hp["ei_layers"]:
            # the list sets the depth (one entry per layer, {} = defaults): a mismatch with an explicit ei_layers is
            # almost always an entry dropped by mistake (e.g. a trailing {} removed), which would silently change depth
            raise ValueError(f"network.layers has {len(net['layers'])} entries but ei_layers is {hp['ei_layers']}: "
                             f"give one entry per layer ({{}} for a layer with default settings)")
        layers = []
        for depth, ld in enumerate(net.pop("layers")):
            ld = dict(ld)
            short = {}
            if "e" in ld:
                short["e_shape"] = _shape(ld.pop("e"), channels)
            if "i" in ld:
                short["i_shape"] = _shape(ld.pop("i"), channels)
            elif "e_shape" in short:      # default inhibitory size: 3/4 of the excitatory side (20 -> 15)
                short["i_shape"] = (max(1, round(short["e_shape"][0] * 0.75)),) * 2 + (channels,)
            for k in ("e_shape", "i_shape"):
                if k in ld:
                    ld[k] = _shape(ld[k], channels)
            if isinstance(ld.get("slow"), dict) and ld["slow"].get("shape") is not None:
                ld["slow"] = {**ld["slow"], "shape": _shape(ld["slow"]["shape"], channels)}
            layers.append(_merge(replace(base_layer(depth), **short), ld))
        spec = replace(spec, layers=layers)
    if hp.get("cued_foraging"):
        spec = replace(spec, cue=_merge(CueSpec(), dict(hp["cued_foraging"].get("cue") or {})))
    if hp.get("situation_code"):
        spec = replace(spec, situation=_merge(SituationSpec(), dict(hp["situation_code"])))
    if hp.get("teacher"):
        spec = replace(spec, teacher=_merge(TeacherSpec(), dict(hp["teacher"])))
    if hp.get("state_code"):
        spec = replace(spec, state_code=_merge(StateCodeSpec(), dict(hp["state_code"])))
    if hp.get("boolean_head"):
        spec = replace(spec, boolean_head=_merge(BooleanSpec(), dict(hp["boolean_head"])))
    if hp.get("headless"):
        spec = replace(spec, headless=int(hp["headless"].get("seed", 0)))
        hl = hp["headless"]
        if hl.get("motor_log_syn_sigma") is not None or hl.get("motor_local") is False:
            # the motor pools' own rule: the fields' rule (or the network's hidden rule) with stronger weight noise
            # and / or without the local objectives (which push the pools toward quiet, stable activity)
            base = (hp.get("network") or {}).get("fields", {}) or {}
            base = base.get("rule") or hp.get("hidden_rule") or {"preset": "proposed"}
            base = {"preset": base} if isinstance(base, str) else dict(base)
            if hl.get("motor_log_syn_sigma") is not None:
                base["log_syn_sigma"] = float(hl["motor_log_syn_sigma"])
            if hl.get("motor_local") is False:
                base["local"] = None
            spec = replace(spec, motor_rule=base)
        if hl.get("motor_optimiser") is not None:
            spec = replace(spec, motor_optimiser=dict(hl["motor_optimiser"]))
        spec = replace(spec, motor_feedback_fixed=bool(hl.get("feedback_fixed", False)))
        spec = replace(spec, motor_pool_layout=hl.get("pools", "random"),
                       motor_pool_credit=bool(hl.get("pool_credit", False)),
                       motor_pool_bias=float(hl.get("pool_homeo", 0.0)) > 0 or float(hl.get("joints_balance", 0.0)) > 0)
        if hl.get("pool_credit"):   # the motor pools' own rule records their pool's noise (needs a separate motor rule)
            mr = spec.motor_rule
            if mr is None:
                base = (hp.get("network") or {}).get("fields", {}) or {}
                mr = base.get("rule") or hp.get("hidden_rule") or {"preset": "proposed"}
            mr = {"preset": mr} if isinstance(mr, str) else dict(mr)
            mr.pop("spike_event", None)
            mr["pool_noise"] = True
            spec = replace(spec, motor_rule=mr)
        if hl.get("motor_rule"):    # overrides of the motor pools' own rule (on top of the fields' / hidden rule)
            mr = spec.motor_rule
            if mr is None:
                base = (hp.get("network") or {}).get("fields", {}) or {}
                mr = base.get("rule") or hp.get("hidden_rule") or {"preset": "proposed"}
            mr = {"preset": mr} if isinstance(mr, str) else dict(mr)
            mr.pop("spike_event", None)   # the strict event-only hidden mode cannot carry the pools' own terms
            mr.update(dict(hl["motor_rule"]))
            spec = replace(spec, motor_rule=mr)
        if spec.motor_rule is not None and (hl.get("pool_credit") or hl.get("motor_rule")):
            from ml_genn.compilers.eprop.variants import get_hidden_rule
            try:
                get_hidden_rule(spec.motor_rule)
            except ValueError as e:
                raise ValueError(
                    "headless pool_credit / motor_rule build the motor pools' rule from the hidden (or fields') rule "
                    f"and add to it; the result is invalid: {e}. With a noise-free rule (e.g. the e-prop surrogate) "
                    "drop pool_credit and any noise terms in motor_rule: the surrogate already feeds back the pools' "
                    "exact score (pool_homeo and pools work without noise); or give the motor rule its own noise "
                    "(motor_rule noise 'WEIGHT_SHARED', pool_noise_inject) and headless pool_score") from e
    if hp.get("code"):
        if hp["ei_layers"] != 0:
            raise ValueError("code: only with ei_layers 0 (the heads read the code instead of the input)")
        spec = replace(spec, code=int(hp["code"]["n"]))
    if "reward_relay" in net:
        rr = net.pop("reward_relay")
        spec = replace(spec, reward_relay=None if rr is None else _merge(RelaySpec(), rr))
    if "fields" in net:
        fd = net.pop("fields")
        if fd is None:
            spec = replace(spec, fields=None)
        else:
            fd = dict(fd)
            if "shape" in fd:
                fd["shape"] = _shape(fd["shape"], channels)
            spec = replace(spec, fields=_merge(spec.fields, fd))
            vb = spec.fields.value_branch
            if vb is not None:                  # the critic's own layers: LayerSpecs like network.layers' entries
                vb = dict(vb)
                unknown = set(vb) - {"layers", "input", "detach"}
                if unknown or not vb.get("layers"):
                    raise ValueError(f"fields.value_branch: give layers (a non-empty list), optional input and detach "
                                     f"(unknown keys: {sorted(unknown)})")
                vls = []
                for depth, ld in enumerate(vb["layers"]):
                    ld = dict(ld)
                    short = {}
                    if "e" in ld:
                        short["e_shape"] = _shape(ld.pop("e"), channels)
                        short["i_shape"] = (max(1, round(short["e_shape"][0] * 0.75)),) * 2 + (channels,)
                    if "i" in ld:
                        short["i_shape"] = _shape(ld.pop("i"), channels)
                    vls.append(_merge(replace(base_layer(depth), **short), ld))
                vb["layers"] = vls
                vb["input"] = None if vb.get("input") is None else _merge(spec.input, vb["input"])
                spec = replace(spec, fields=replace(spec.fields, value_branch=vb))
    spec = _merge(spec, net)
    fe = hp.get("field_ei")
    if fe is not None:
        # fields as E/I layers with the last hidden layer's internal connectivity (sigma in field cells), weights scaled
        # by gain_ee (E -> E, 0: none), gain_ei (E -> I) and gain_i (I -> E, I -> I); the I population is as much
        # smaller than the field as the layer's I is than its E
        if spec.fields is None or not spec.layers:
            raise ValueError("field_ei needs fields and at least one hidden layer")
        ls, fs = spec.layers[-1], spec.fields
        side = fe.get("i_side") or max(1, int(round(fs.shape[0] * ls.i_shape[0] / ls.e_shape[0])))
        spec = replace(spec, fields=replace(
            fs, internal=(_gain(ls.internal, float(fe.get("gain_ee", 1.0))) if fe.get("gain_ee", 1.0)
                          else ConnSpec(type="none")),
            internal_ei=_gain(ls.internal, float(fe.get("gain_ei", 1.0))),
            internal_i=_gain(ls.internal_i or ls.internal, float(fe.get("gain_i", 1.0))),
            i_shape=(int(side), int(side), fs.shape[2])))
    return spec


def _twin_bias(dual, shape, rng):
    """The mean threshold-twin weight of every target neuron (times sqrt(fan-in)), flattened like the population:
    init "iid" (default): 0; "neuron": N(0, bias_scale) per neuron (each neuron leans towards remembering or
    forgetting); "smooth": a smooth random field over the sheet (white noise filtered by a toroidal Gaussian of
    smooth_sigma cells along the two sheet axes, each channel its own field), scaled to standard deviation
    bias_scale (regions that remember and regions that forget)."""
    init, scale = dual.get("init", "iid"), float(dual.get("bias_scale", 0.0))
    n = int(np.prod(shape))
    if init == "iid" or scale == 0.0:
        return np.zeros(n)
    if init == "neuron":
        return rng.normal(0.0, scale, n)
    if init != "smooth":
        raise ValueError(f"dual init: 'iid', 'neuron' or 'smooth', not {init!r}")
    shp = tuple(shape) + (1,) * (3 - len(shape))
    h, w, c = shp
    sig = float(dual.get("smooth_sigma", 1.5))
    ky, kx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    kernel = np.exp(-2.0 * (np.pi * sig) ** 2 * (ky ** 2 + kx ** 2))       # Gaussian on the torus, in Fourier space
    field = np.stack([np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((h, w))) * kernel)) for _ in range(c)], -1)
    field = (field - field.mean()) / (field.std() + 1e-12)
    return scale * field.reshape(-1)


def add_threshold_twins(built, spec, seed=12345):
    """Every plastic connection into a DualWeightLIF population gets a threshold twin: the same (pre, post) pairs,
    its own signed weight (no Dale sign: each synapse decides whether it writes or forgets), added to the target's
    threshold integrator M (connection flag is_threshold; the compiler routes it to ISynM)."""
    from ml_genn.connectivity import Explicit
    rng = np.random.default_rng(seed)
    skip = ("is_relay", "is_credit", "is_reward", "is_signal", "is_back", "is_route", "is_pool", "is_threshold",
            "is_relevance", "is_relevance_placebo", "is_rank", "is_pivot_shadow", "is_jac_fb", "is_sit", "is_tch", "is_tch_in")
    with built.network:
        for k, ls in enumerate(spec.layers):
            if ls.dual is None:
                continue
            e = built.layers[k][0]
            sd = float(ls.dual.get("sd_scale", 0.05))
            bias = _twin_bias(ls.dual, e.shape, rng)        # per target neuron: its tendency to remember (+) / forget (-)
            made = []
            for c in list(built.network.connections):
                if c.target() is not e or c.is_feedback or any(getattr(c, f, False) for f in skip):
                    continue
                conn = c.connectivity
                pre, post = getattr(conn, "pre_ind", None), getattr(conn, "post_ind", None)
                if pre is None or post is None:
                    raise NotImplementedError(f"dual: connectivity {type(conn).__name__} of {c.name} has no explicit "
                                              "indices (pre_ind / post_ind)")
                pre, post = np.asarray(pre), np.asarray(post)
                fan = max(1.0, len(pre) / max(1, int(np.prod(e.shape))))
                # per source kind, an absolute mean added to every twin (a designed initial write / forget pattern):
                # "rec_e" this layer's E (self-sustaining hold when > 0), "rec_i" this layer's I (competition / release
                # when < 0), "ff" any other source (what is written)
                src = c.source()
                kind = "rec_e" if src is e else ("rec_i" if src is built.layers[k][1] else "ff")
                m0 = float((ls.dual.get("src_mean") or {}).get(kind, 0.0))
                w = rng.normal(bias[post] / np.sqrt(fan) + m0, sd / np.sqrt(fan), len(pre))
                t = Connection(c.source(), e, Explicit(pre_ind=pre, post_ind=post, weight=w),
                               name=f"{c.name}_thr", exc_inh_sign=None)
                t.is_threshold = True
                made.append(f"{built.labels.get(c.source(), '?')}:{len(pre)}")
            print(f"[dual] {built.labels.get(e, e)}: threshold twins of {made}", flush=True)
