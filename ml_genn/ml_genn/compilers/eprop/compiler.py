import logging
import numpy as np

from copy import deepcopy
from typing import Optional, Sequence
from pygenn import SynapseMatrixConnectivity, SynapseMatrixType, VarAccess, create_var_ref, create_wu_var_ref

from .. import Compiler
from ..compiled_training_network import CompiledTrainingNetwork
from ..deep_r import RewiringRecord, add_deep_r
from ..dale_rewiring import add_dale_rewiring, local_rewiring_geometry
from ..activity_rewiring import add_activity_rewiring
from ..compiler import create_reset_custom_update
from ... import Connection, Population, Network
from ...callbacks import (BatchProgressBar, CustomUpdateOnBatchBegin,
                          CustomUpdateOnBatchEnd, CustomUpdateOnEpochBegin,
                          CustomUpdateOnTimestepEnd)
from ...communicators import Communicator
from ...losses import Loss, SparseCategoricalCrossentropy, default_losses
from ...metrics import MetricsType
from ...neurons import (AdaptiveLeakyIntegrateFire, BlackBoxALIF, ResonatorALIF, PlateauALIF, DualWeightLIF, LatchLIF, BooleanUnit, TeacherCode, Input, LeakyIntegrate,
                        LeakyIntegrateFire, LeakyIntegrateFireInput)
from ...optimisers import Optimiser, default_optimisers
from ...synapses import Delta
from ...utils.callback_list import CallbackList
from ...utils.model import CustomUpdateModel, NeuronModel, SynapseModel, WeightUpdateModel
from ...utils.module import get_object, get_object_mapping
from ...utils.network import get_underlying_conn
from ...utils.snippet import ConnectivitySnippet
from ...utils.value import is_value_constant

from .fused_optimiser import fusable_optimiser, fuse_optimiser as fuse_optimiser_into
from .variants import (FeedbackType, PolicyType, HiddenRuleConfig, NoisePlacement,
                       get_hidden_rule, as_policy_type, rule_for_population, plastic_inhibition_from)
from .models import GRADIENT_BATCH_REDUCE_MODEL
from . import neuron_logic
from . import connection_logic as conn_logic

logger = logging.getLogger(__name__)

# hidden spiking neurons the RL rules support: ALIF and the dual-weight LIF (threshold Vthresh - M, see
# neuron_logic.retarget_dual_threshold / connection_logic.retarget_dual_synapse)
_HIDDEN = (AdaptiveLeakyIntegrateFire, DualWeightLIF, LatchLIF)

default_params = {
    AdaptiveLeakyIntegrateFire: {"relative_reset": True,
                                 "integrate_during_refrac": True},
    DualWeightLIF: {"relative_reset": True, "integrate_during_refrac": True},
    LatchLIF: {"relative_reset": True, "integrate_during_refrac": True},
    LeakyIntegrate: {"scale_i": False},
    LeakyIntegrateFire: {"relative_reset": True,
                         "integrate_during_refrac": True,
                         "scale_i": False},
    LeakyIntegrateFireInput: {"relative_reset": True,
                              "integrate_during_refrac": True,
                              "scale_i": False}}


def _has_connection_to_output(pop):
    for c in pop.outgoing_connections:
        if c().target().neuron.readout is not None:
            return True
    return False


def _has_feedback_from_output(pop):
    for c in pop.outgoing_connections:
        if c().is_feedback:
            return True
    return False



# neurons the learned Jacobian supports: the flip effect needs V, the soma noise and the adaptive threshold (a
# PlateauALIF's persistent current is part of its V)
_JAC_NEURONS = (AdaptiveLeakyIntegrateFire, PlateauALIF, LatchLIF)   # LatchLIF: its threshold Vthresh - Kappa PThr
# replaces Vthresh + Beta A in the margins (retarget_latch_threshold rewrites them last)

def _align_wum_trace(wum):
    """trace_aligned (2026-12-17) for every weight-update model with the shared presynaptic trace ZFilter (readouts,
    feedback copies, credit links; the hidden rule is aligned when it is built): the per-step synapse code reads
    ZFilterPrev = zbar(s - 1), the trace whose spikes are in the postsynaptic state it is paired with (GeNN runs the
    synapse code before the neuron update). Models already aligned, with a per-synapse trace, or without a per-step
    use of ZFilter are left as they are."""
    import re
    if wum is None or not isinstance(getattr(wum, "model", None), dict):
        return
    m = wum.model
    code = m.get("synapse_dynamics_code", "") or ""
    if ("ZFilterPrev" in code or "ZFilterS" in code or not re.search(r"\bZFilter\b", code)
            or not any(v[0] == "ZFilter" for v in m.get("pre_vars", []))):
        return
    m = dict(m)
    m["synapse_dynamics_code"] = re.sub(r"\bZFilter\b", "ZFilterPrev", code)
    m["pre_dynamics_code"] = "ZFilterPrev = ZFilter;\n" + (m.get("pre_dynamics_code", "") or "")
    m["pre_vars"] = list(m["pre_vars"]) + [("ZFilterPrev", "scalar")]
    wum.model = m
    wum.pre_var_vals = dict(wum.pre_var_vals)
    wum.pre_var_vals["ZFilterPrev"] = 0.0


class CompileState:
    def __init__(self, losses, readouts):
        self.losses = get_object_mapping(losses, readouts,
                                         Loss, "Loss", default_losses)
        self._tau_mem = None
        self._tau_adapt = None

        self.feedback_connections = []
        self.sigma_eps_connections = []
        self.tde_transport_connections = []
        self.policy_reward_connections = []
        self.pert_eps_transport_connections = []
        self.backprop_connections = []           # hidden -> hidden synapses sending the backward signal
        self.inhibitory_connections = []         # inhibitory hidden synapses (conductance-like inhibition)
        self.threshold_connections = []          # synapses onto a DualWeightLIF's threshold integrator (ISynM)
        self.pi_scaled_connections = []          # plastic inhibitory synapses with local scaling (-> ISynPI)
        self.value_feedback_connections = []
        self.policy_feedback_connections = []
        self.value_regularisation_connections = []
        self.policy_regularisation_connections = []

        self.weight_optimiser_connections = []
        self.readout_optimiser_connections = set()   # readout / feedback weights (readout_optimiser, if given)
        self.bias_optimiser_populations = []
        self.softmax_populations = []
        self._neuron_reset_vars = {}
        self.checkpoint_connection_vars = []
        self.checkpoint_population_vars = []

    def add_neuron_readout_reset_vars(self, pop):
        reset_vars = pop.neuron.readout.reset_vars
        if len(reset_vars) > 0:
            assert pop not in self._neuron_reset_vars
            self._neuron_reset_vars[pop] = reset_vars

    def create_reset_custom_updates(self, compiler, genn_model, neuron_pops):
        for i, (pop, reset_vars) in enumerate(self._neuron_reset_vars.items()):
            model = create_reset_custom_update(
                reset_vars,
                lambda name: create_var_ref(neuron_pops[pop], name))
            compiler.add_custom_update(genn_model, model,
                                       "Reset", f"CUResetNeuron{i}")

    @property
    def is_reset_custom_update_required(self):
        return len(self._neuron_reset_vars) > 0

    @property
    def tau_mem(self):
        assert self._tau_mem is not None
        return self._tau_mem

    # The first hidden population's time constants: only a fallback. Every connection's eligibility decays with
    # its own TARGET population's constants (alpha = exp(-dt / tau_mem), rho = exp(-dt / tau_adapt), see
    # target_alpha / connection_logic.build_hidden_wum): the presynaptic trace of synapse i -> j is filtered with
    # neuron j's membrane decay, so populations with different time constants are supported.
    @tau_mem.setter
    def tau_mem(self, tau_mem):
        if self._tau_mem is None:
            self._tau_mem = tau_mem

    @property
    def tau_adapt(self):
        assert self._tau_adapt is not None
        return self._tau_adapt

    @tau_adapt.setter
    def tau_adapt(self, tau_adapt):
        if self._tau_adapt is None:
            self._tau_adapt = tau_adapt


def target_alpha(conn, dt, compile_state):
    """Membrane decay of the connection's target population (the decay of the presynaptic trace in its
    eligibility); the first hidden population's tau_mem when the target has none."""
    tau = getattr(conn.target().neuron, "tau_mem", None)
    if tau is None or not is_value_constant(tau):
        tau = compile_state.tau_mem
    return float(np.exp(-dt / float(tau)))


class EPropCompiler(Compiler):
    """Compiler for training models using e-prop [Bellec2020]_.

    The e-prop compiler supports :class:`ml_genn.neurons.LeakyIntegrateFire` and
    :class:`ml_genn.neurons.AdaptiveLeakyIntegrateFire` hidden neuron models; and
    :class:`ml_genn.losses.SparseCategoricalCrossentropy` loss functions for classification
    and :class:`ml_genn.losses.MeanSquareError` for regression.

    e-prop is derived from Real-Time Recurrent Learning (RTRL) so does not require a
    backward pass meaning that its memory overhead does not scale with sequence length.
    However, e-prop requires a per-connection eligibility trace meaning that it is
    incompatible with connectivity like convolutions with shared weights. Furthermore,
    because each connection has to be updated every timestep, training performance is not
    improved by sparse activations.

    Args:
        example_timesteps:          How many timesteps each example will be
                                    presented to the network for
        losses:                     Either a dictionary mapping loss functions
                                    to output populations or a single loss
                                    function to apply to all outputs
        optimiser:                  Optimiser to use when applying weights
        tau_reg:                    Time constant with which hidden neuron
                                    spike trains are filtered to obtain the
                                    firing rate used for regularisation [ms]
        c_reg:                      Regularisation strength
        f_target:                   Target hidden neuron firing rate used for
                                    regularisation [Hz]
        train_output_bias:          Should output neuron biases be trained?
        dt:                         Simulation timestep [ms]
        batch_size:                 What batch size should be used for
                                    training? In our experience, e-prop works
                                    well with very large batch sizes (512)
        rng_seed:                   What value should GeNN's GPU RNG be seeded
                                    with? This is used for all GPU randomness
                                    e.g. weight initialisation and Poisson
                                    spike train generation
        kernel_profiling:           Should GeNN record the time spent in each
                                    GPU kernel? These values can be extracted
                                    directly from the GeNN model which can be
                                    accessed via the ``genn_model`` property
                                    of the compiled model.
        reset_time_between_batches: Should time be reset to zero at the start
                                    of each example or allowed to run
                                    continously?
        communicator:               Communicator used for inter-process
                                    communications when training across
                                    multiple GPUs.
        feedback_type:              One of "symmetric", "random", "adaptive"
                                    (see :class:`.variants.FeedbackType`)
        policy_heads:                Mapping from readout Population to a
                                    :class:`.variants.PolicyType`, required
                                    when running the RL variant.
        value_head:                  The value-head readout Population,
                                    required when running the RL variant.
        hidden_rule:                 Hidden-layer rule of the RL/TD(lambda)
                                    variant: a :class:`.variants.HiddenRuleConfig`
                                    or a preset name from
                                    :data:`.variants.PRESETS` ("proposed",
                                    "original", "drift_only", "gradient_only",
                                    "unbiased", "eprop", ...). Ignored outside
                                    the RL variant.
        dale_local_rewiring:         Dale rewiring of topographic (ToroidalGaussian2D) connections draws new
                                    synapses around the presynaptic neuron with the connection's own spread
                                    instead of uniformly (keeps the connectivity local; see dale_rewiring)
        dale_connections:           if given, Dale rewiring applies only to these connections (e.g. every layer's
                                    I -> E, so the inhibition a neuron receives stays inhibitory); None: every
                                    connection with an excitatory / inhibitory sign
        intrinsic_plasticity:       None (default) or {"eta": 1e-5, "psi_target": 0.07, "decay": 0.999,
                                    "max_bias": 1.0}: a slow per-neuron bias in every hidden ALIF population
                                    (plain ALIF only), homeostatic on the neuron's own psi (neuron_logic.
                                    add_intrinsic_plasticity): keeps neurons near threshold without touching
                                    the weights
        population_ip:              {Population: dict or None}: that population's own intrinsic plasticity
                                    (None: off there), replacing intrinsic_plasticity for it (e.g. IP off in
                                    deep drift layers, on in the layers near the output)
        inhibitory_reversal:         None (default): current-based synapses. A value E_inh < 0
                                    (rest 0, threshold ~0.61): inhibitory hidden synapses
                                    (exc_inh_sign -1) act through the driving force
                                    (V - E_inh) / -E_inh, so inhibition cannot push V below E_inh
        value_feedback_ret_e:        RetE of the value feedback connections, which
                                    deliver VE to the hidden neurons (used only by
                                    the e-prop term). 0.0: VE = B^V, the critic
                                    part of e-prop's learning signal (Bellec et al.
                                    2020); 1.0: VE = B^V * TD error, as in the
                                    original code, which makes the critic part
                                    ~ delta^2 B^V e (a biased push, not a gradient).
        population_rules:            {Population: rule} learning rules for individual hidden populations
                                    (presets, dicts or HiddenRuleConfig); others use hidden_rule
        plastic_inhibition:          {Connection: settings} hidden I -> E connections with anti-Hebbian
                                    inhibitory plasticity instead of the hidden rule (PlasticInhibitionConfig,
                                    a dict of its fields, or True for the defaults)
        train_readout:               False keeps the readout (policy / value) weights at their
                                    initial values, to test what the hidden rule learns on its own;
                                    "value" trains only the value head's readout (the policy readout
                                    is frozen, e.g. when an external actor chooses the actions)
        readout_optimiser:           Optimiser for the readout weights, the output biases and
                                    the optimised feedback weights (None: ``optimiser``), e.g.
                                    Adam on the raw readout gradient when the hidden rule is
                                    factor-normalised and uses SGD
        frozen_connections:         connections built as static synapses (never trained), e.g. the input projection
        population_optimisers:       {Population: Optimiser} own optimiser for the hidden synapses onto a
                                    population (e.g. a fast optimiser for the field layers of a nonlinear
                                    readout, a slow one for the reservoir layers); readout and feedback
                                    weights keep readout_optimiser, every other synapse uses ``optimiser``
        external_td:                 The value head's TD error E is read from its ExtTd variable, set by the
                                    training loop (e.g. from a host-side critic), instead of being computed
                                    from the value readout; everything downstream of E is unchanged
        count_spikes:                Every hidden ALIF neuron counts its spikes in SpkCount (for the training
                                    loop to read and zero, e.g. as the input of a host-side head)
        readout_lambda:              Trace decay (per step) of the policy head's readout weights and of
                                    the feedback weights that mirror them (None: td_lambda). The decoupled
                                    actor trace decays with lambda alone, so a long td_lambda makes the
                                    readout's credit Monte-Carlo-like; a shorter readout_lambda keeps it
                                    precise while the hidden layers keep the long trace. The value head's
                                    trace decays with gamma and is unaffected.
        episodic:                    Episodic learning: a "TraceReset" custom update that zeros every
                                    synapse's lambda-traces (hidden rule and readout), for the training
                                    loop to call at each episode start, and an episode mode in the value
                                    head (EpMode: 0 within an episode, 1 terminal - the terminal value is
                                    0 -, 2 the first step of an episode - no TD error across episodes).
                                    Neuron states, short filters, running baselines and optimiser states
                                    are kept.
        fuse_weight_updates:         Let GeNN fuse identical pre/postsynaptic weight-update code
                                    (faster; False keeps every group's pre/post variables readable,
                                    e.g. for diagnostics)
        freeze_zero_lr:              Build a hidden connection whose optimiser has a zero learning rate as
                                    a static synapse with the rule's forward transmission (the same
                                    weights and weight noise, so the same activity) and no eligibility
                                    traces, gradient or optimiser (default True)
        fuse_optimiser:              Apply the weight optimiser inside the hidden connections' synapse
                                    dynamics instead of a separate "GradientLearn" custom update (one pass
                                    over the synapses per step; the same rule and weights, see
                                    fused_optimiser.py). Only for hidden-rule connections whose optimiser
                                    takes its step from the model time (step_from_time), with batch size 1
                                    and no Deep-R / Dale / activity rewiring or split optimiser; the training
                                    loop must still step the model every timestep. Other connections keep
                                    their custom updates.
        activity_rewiring:           {"max_add": n, "headroom": h}: add the activity-dependent rewiring pass
                                    ("ActRewire", ml_genn.compilers.activity_rewiring) to every sparse
                                    connection with a co-activity trace (None: off)
        optimise_feedback:           Optimise adaptive feedback connections
                                    (False reproduces the original
                                    implementation, where they are not).
        value_reg:                   Weight of the value head's smoothness
                                    regulariser (0.0 as in the original
                                    implementation).
        value_afterglow:             {"lr": eta, "max": w_max}: learned weight of
                                    the remaining reward trace in the value head
                                    (None: off, as in the original implementation).
        value_transform:             "sqrt": the value head learns h(V) with a
                                    compressive transformed TD target and the
                                    network receives that (compressed) TD error;
                                    "sqrt_head": the network receives the TD error
                                    in the original units (None: off).
        value_centring:              {"mode": "reward" | "td", "rate": r}: the value
                                    head's TD error uses the reward minus a running
                                    estimate of its average (reward centring; None: off).
        value_trace_decay:           per-step decay of the value readout's eligibility
                                    trace (None: gamma, as in the original
                                    implementation). With gamma = 1 (average-reward
                                    TD with value_centring) a decay < 1 is required,
                                    or the trace never decays.
        value_reward_feature:        {"decays": [d, ...], "lr": eta, "init": w0}: reward
                                    traces with learned weights added to the value
                                    (VEff = output + sum W_k R_k), so the value can
                                    drop by a collected reward without the network
                                    detecting it (None: off).
    """
    def __init__(self, example_timesteps: int, losses, optimiser="adam",
                 tau_reg: float = 500.0, c_reg: float = 0.001,
                 f_target: float = 10.0, train_output_bias: bool = True,
                 dt: float = 1.0, batch_size: int = 1,
                 rng_seed: int = 0, kernel_profiling: bool = False,
                 reset_time_between_batches: bool = True,
                 communicator: Communicator = None,
                 deep_r_conns: Sequence = [],
                 deep_r_l1_strength: float = 0.01,
                 deep_r_record_rewirings={},
                 dale_rewiring_l1_strength: float = 0,
                 feedback_type: str = "symmetric",
                 reward_decay: float = 0.9,
                 gamma: float = None,
                 td_lambda: float = None,
                 entropy_coeff: float = 1e-4,
                 entropy_coeff_decay: float = 0.99,
                 entropy_coeff_min: float = 1e-6,
                 policy_heads: Population = None,
                 value_head: Population = None,
                 hidden_rule="proposed",
                 value_feedback_ret_e: float = 0.0,
                 inhibitory_reversal: Optional[float] = None,
                 intrinsic_plasticity: Optional[dict] = None,
                 population_ip: Optional[dict] = None,
                 dale_local_rewiring: bool = False,
                 activity_rewiring: dict = None,
                 dale_connections=None,
                 optimise_feedback: bool = False,
                 train_readout=True,
                 readout_optimiser=None,
                 population_optimisers: dict = None,
                 frozen_connections=None,
                 readout_lambda: float = None,
                 external_td: bool = False,
                 count_spikes: bool = False,
                 episodic: bool = False,
                 fuse_weight_updates: bool = True,
                 freeze_zero_lr: bool = True,
                 fuse_optimiser: bool = False,
                 narrow_sparse_ind: bool = False,
                 spike_threads: int = 0,
                 event_spike_threads: int = 32,
                 independent_batch: bool = False,
                 step_record: int = 0,
                 population_rules: dict = None,
                 plastic_inhibition: dict = None,
                 value_reg: float = 0.0,
                 value_afterglow: dict = None,
                 value_transform: str = None,
                 value_centring: dict = None,
                 value_trace_decay: float = None,
                 value_reward_feature: dict = None,
                 value_reward_input: bool = False,
                 policy_pg_input: bool = False,
                 tde_fixed: float = None,
                 tch_lambda: float = 0.9,
                 tch_signal: str = "pg",
                 tch_direct: bool = False,
                 tch_direct_sign: float = 1.0,
                 tde_fixed_exclude=(),
                 tde_fixed_only=None,
                 model_extension=None,
                 **genn_kwargs):
        supported_matrix_types = [SynapseMatrixType.SPARSE,
                                  SynapseMatrixType.DENSE]
        super(EPropCompiler, self).__init__(supported_matrix_types, dt,
                                            batch_size, rng_seed,
                                            kernel_profiling,
                                            communicator,
                                            **genn_kwargs)
        self.example_timesteps = example_timesteps
        self.losses = losses
        self._optimiser = get_object(optimiser, Optimiser, "Optimiser",
                                     default_optimisers)
        self.reward_decay = reward_decay
        self.tau_reg = tau_reg
        self.c_reg = c_reg
        self.f_target = f_target
        self.train_output_bias = train_output_bias
        self.reset_time_between_batches = reset_time_between_batches
        self.deep_r_conns = set(get_underlying_conn(c) for c in deep_r_conns)
        self.deep_r_l1_strength = deep_r_l1_strength
        self.deep_r_record_rewirings = {get_underlying_conn(c): k
                                        for c, k in deep_r_record_rewirings.items()}

        self.dale_rewiring_l1_strength = dale_rewiring_l1_strength
        self.feedback_type = feedback_type

        self.gamma = gamma
        self.td_lambda = td_lambda
        self.gamma_lambda = None
        self.entropy_coeff = entropy_coeff
        self.entropy_coeff_decay = entropy_coeff_decay
        self.entropy_coeff_min = entropy_coeff_min
        self.policy_heads = ({p: as_policy_type(t) for p, t in policy_heads.items()}
                             if policy_heads is not None else None)
        self.value_head = value_head
        self.hidden_rule = get_hidden_rule(hidden_rule)
        # per-population rules (e.g. perturbation-based in wide layers, e-prop in narrow ones); they take precedence
        self.population_rules = {p: get_hidden_rule(r) for p, r in (population_rules or {}).items()}
        self.plastic_inhibition = {c: plastic_inhibition_from(v) for c, v in (plastic_inhibition or {}).items()}
        # populations whose incoming plastic inhibition uses local synaptic scaling: they track their inhibition
        rules = [r for r in (self.hidden_rule, *self.population_rules.values()) if r is not None]
        # an inhibitory input channel (ISynInh) when inhibition acts through a reversal potential or a rule needs
        # to know the inhibition its neurons receive (decorrelation reward)
        self.inhibitory_channel = (inhibitory_reversal is not None or
                                   any(r.local is not None and (r.local.decorr != 0 or r.local.cancel != 0)
                                       for r in rules)
                                   or any(getattr(r, "jacobian_in_feat", "") == "ei" for r in rules))
        self.inhibition_scaling = {}
        for c, cfg in self.plastic_inhibition.items():
            if cfg.scaling > 0:
                prev = self.inhibition_scaling.setdefault(c.target(), (cfg.scaling_tau, cfg.scaling_warmup))
                if prev != (cfg.scaling_tau, cfg.scaling_warmup):
                    raise ValueError("plastic inhibition scaling: one scaling_tau / scaling_warmup per population")
        self.value_feedback_ret_e = value_feedback_ret_e
        self.inhibitory_reversal = inhibitory_reversal
        for ip in [intrinsic_plasticity, *(population_ip or {}).values()]:
            if ip is not None:
                unknown = set(ip) - {"eta", "psi_target", "decay", "max_bias", "mode"}
                if unknown:
                    raise ValueError(f"intrinsic_plasticity: unknown keys {sorted(unknown)}")
        self.intrinsic_plasticity = intrinsic_plasticity
        self.population_ip = dict(population_ip or {})
        self.dale_local_rewiring = dale_local_rewiring
        # {"max_add": 8, "headroom": 1.5}: an "ActRewire" pass on every sparse optimised connection whose rule keeps
        # a co-activity trace (hidden rule coactivity_decay), planned on the host (examples/eprop/activity_rewiring.py)
        self.activity_rewiring = activity_rewiring
        self.dale_connections = None if dale_connections is None else set(dale_connections)
        self.optimise_feedback = optimise_feedback
        self.train_readout = train_readout
        self.fuse_weight_updates = fuse_weight_updates
        self.freeze_zero_lr = freeze_zero_lr
        self.fuse_optimiser = fuse_optimiser
        self.narrow_sparse_ind = narrow_sparse_ind
        self.spike_threads = spike_threads
        self.event_spike_threads = event_spike_threads
        # batch_size > 1 as independent learners (seeds) instead of one learner averaging over a batch: every
        # plastic weight is per batch member (duplicated), gradients are not reduced across the batch
        self.independent_batch = independent_batch
        # step_record K > 0: the value head writes its E, readout V and PrevVal of every step into a device ring
        # buffer of K steps (extra global parameter "StepRec", [slot][neuron][3], slot = timestep mod K), so the
        # host can read per-step values once per move instead of synchronising every step
        self.step_record = int(step_record)
        self.fused_optimiser_connections = []
        self._readout_optimiser = (None if readout_optimiser is None else
                                   get_object(readout_optimiser, Optimiser, "Optimiser", default_optimisers))
        self.episodic = episodic
        self.readout_lambda = readout_lambda
        self.external_td = external_td
        self.count_spikes = count_spikes
        # one Optimiser object per distinct setting: populations sharing an object share one optimiser group
        self._population_optimisers = {p: get_object(o, Optimiser, "Optimiser", default_optimisers)
                                       for p, o in (population_optimisers or {}).items()}
        # hidden connections built as static synapses (their initial weights, never trained), e.g. the input
        # projection, whatever the optimiser of their target population
        self.frozen_connections = set(frozen_connections or [])
        self.value_reg = value_reg
        self.value_afterglow = value_afterglow
        self.value_transform = value_transform
        self.value_centring = value_centring
        if value_trace_decay is not None and not 0.0 <= value_trace_decay <= 1.0:
            raise ValueError(f"value_trace_decay must be in [0, 1], not {value_trace_decay}")
        self.value_trace_decay = value_trace_decay
        self.value_reward_feature = value_reward_feature
        self.value_reward_input = value_reward_input     # the value head adds a synaptic RewardIn to its reward
        self.policy_pg_input = policy_pg_input           # a generic policy head adds a synaptic PGIn to its PG
        if tch_signal not in ("pg", "bern", "contrast"):
            raise ValueError(f"tch_signal must be 'pg', 'bern' or 'contrast', not {tch_signal!r}")
        self.tch_direct_sign = float(tch_direct_sign)   # diagnostic: sign of the direct source
        self.tch_direct = bool(tch_direct)               # PG = the teacher's target itself (no regression)
        self.tch_signal = tch_signal                     # what the teacher's target traces (see add_teacher_target)
        self.tch_lambda = tch_lambda                     # teacher target: TdE x trace of PG (decay tch_lambda per step)
        self.tde_fixed, self.tde_fixed_exclude = tde_fixed, set(tde_fixed_exclude or ())   # hidden pops kept on the TD error
        self.tde_fixed_only = None if tde_fixed_only is None else set(tde_fixed_only)   # None: every pop not excluded
        neuron_logic.TDE_FIXED = tde_fixed               # table teacher: every TdE is this constant (None: the TD error)
        self.model_extension = model_extension           # f(genn_model, neuron_populations, connection_populations):
                                                         # adds raw GeNN groups (e.g. a device-side environment)
        self._configure_rl(gamma, td_lambda, self.policy_heads, value_head)

    @property
    def readout_td_lambda(self):
        """Trace decay of the policy head's readout (and its feedback weights): readout_lambda, else td_lambda."""
        return self.td_lambda if self.readout_lambda is None else self.readout_lambda

    def _configure_rl(self, gamma, td_lambda, policy_heads, value_head):
        """Validate and derive RL-specific configuration. Either both gamma
        and td_lambda (plus heads) are given, activating the RL/TD(lambda)
        variant, or neither is, keeping the compiler in supervised mode.
        """
        rl_requested = (gamma is not None) and (td_lambda is not None)
        heads_given = (policy_heads is not None) or (value_head is not None)

        if rl_requested:
            self.gamma_lambda = gamma * td_lambda
            if policy_heads is None or value_head is None:
                raise ValueError("Policy and value heads must be specified "
                                 "when activating the RL Eprop variant")
        elif heads_given:
            raise ValueError("Neither policy nor value heads must be "
                             "specified when not running the RL Eprop variant")

    # ------------------------------------------------------------------
    # Compiler hooks
    # ------------------------------------------------------------------

    def pre_compile(self, network: Network, genn_model, **kwargs) -> CompileState:
        readouts = [p for p in network.populations
                    if p.neuron.readout is not None]
        self._tch_targets = {c.target() for c in network.connections if getattr(c, "is_tch", False)}
        self._add_shadow_relays(network)
        self._add_pivot_shadows(network)
        self._mark_jac_back(network)
        self._add_jac_back_links(network)
        self._add_jac_feedback(network)
        self._add_jac_predict(network)
        compile_state = CompileState(self.losses, readouts)
        compile_state.pivot_shadow_connections = []
        compile_state.jac_back_connections = []
        compile_state.jac_bk_connections = []
        compile_state.jac_fb_connections = []
        compile_state.jac_pd_connections = []
        compile_state.jac_pt_connections = []
        compile_state.relay_connections = []
        compile_state.credit_connections = []
        compile_state.sit_connections = []
        compile_state.tch_connections = []
        compile_state.sitd_connections = []
        compile_state.relevance_connections = []
        compile_state.relevance_placebo_connections = []
        compile_state.rank_connections = []
        # relevance connections: each target population's mean relevance in-degree per neuron (real connections; the
        # placebo twins have the same), which normalises their LMS step (relevance_eta is the step per neuron)
        self._relevance_fanin = {}
        for c in network.connections:
            if getattr(c, "is_relevance", False):
                post = getattr(c.connectivity, "post_ind", None)
                n_t = int(np.prod(c.target().shape))
                n_syn = len(post) if post is not None else n_t * int(np.prod(c.source().shape))
                self._relevance_fanin[c.target()] = self._relevance_fanin.get(c.target(), 0.0) + n_syn / n_t
        compile_state.reward_connections = []
        compile_state.signal_connections = []
        compile_state.route_connections = []
        compile_state.pool_connections = []
        return compile_state

    @staticmethod
    def _link_wum(rule, alpha, connect_snippet):
        """Reward / learning-signal link: fixed (link_eta 0) or trained by the first-order alignment rule
        u += link_eta (ZF_sender * C_receiver - link_decay * u), C = the receiver's credit (CreditY)."""
        if rule.link_eta == 0:
            return WeightUpdateModel(model={"vars": [("g", "scalar", VarAccess.READ_ONLY)],
                                            "pre_spike_syn_code": "addToPost(g);"},
                                     var_vals={"g": connect_snippet.weight})
        return WeightUpdateModel(
            model={"params": [("Alpha", "scalar"), ("Eta", "scalar"), ("Decay", "scalar")],
                   "vars": [("g", "scalar")],
                   "pre_vars": [("ZFilter", "scalar")],
                   "post_neuron_var_refs": [("CreditY_post", "scalar")],
                   "pre_spike_code": "ZFilter += 1.0;",
                   "pre_dynamics_code": "ZFilter *= Alpha;",
                   "pre_spike_syn_code": "addToPost(g);",
                   "synapse_dynamics_code": "g += Eta * (ZFilter * CreditY_post - Decay * g);"},
            param_vals={"Alpha": alpha, "Eta": rule.link_eta, "Decay": rule.link_decay},
            var_vals={"g": connect_snippet.weight}, pre_var_vals={"ZFilter": 0.0},
            post_neuron_var_refs={"CreditY_post": "CreditY"})

    def _add_shadow_relays(self, network: Network):
        """Shadow with synapse noise: one static relay connection per plastic hidden connection into a population whose
        rule uses the shadow (same pre/post indices, weight 1, into the target's ISynCount), so every hidden neuron
        knows how many of its inputs transmitted in a step (each delivered SynSig * Noise1). Added once per network
        (marked is_relay; other code that walks the connections should skip them)."""
        from ...connectivity import Explicit
        made = {c.name for c in network.connections if getattr(c, "is_relay", False)}
        new = []
        for c in list(network.connections):
            tgt = c.target()
            if (getattr(c, "is_relay", False) or getattr(c, "is_credit", False) or getattr(c, "is_sit", False)
                    or getattr(c, "is_tch", False) or isinstance(tgt.neuron, TeacherCode)
                    or getattr(c, "is_relevance", False) or getattr(c, "is_relevance_placebo", False)
                    or getattr(c, "is_rank", False) or getattr(c, "is_pivot_shadow", False)
                    or getattr(c, "is_jac_fb", False) or getattr(c, "is_jac_pd", False) or getattr(c, "is_jac_pt", False)
                    or getattr(c, "is_reward", False) or getattr(c, "is_signal", False) or getattr(c, "is_back", False)
                    or getattr(c, "is_route", False) or getattr(c, "is_pool", False) or c.is_feedback
                    or c in self.plastic_inhibition
                    or type(tgt.neuron) is not AdaptiveLeakyIntegrateFire or tgt.neuron.readout is not None
                    or isinstance(c.source().neuron, BooleanUnit)):
                continue
            rule = self.rule_for(tgt)
            if not (rule.uses_shadow and rule.noise_site == "synapse"):
                continue
            name = f"{c.name}_relay"
            if name in made:
                continue
            conn = c.connectivity
            pre, post = getattr(conn, "pre_ind", None), getattr(conn, "post_ind", None)
            if pre is None and type(conn).__name__ == "Dense":     # all-to-all: every source onto every target
                n_src, n_tgt = int(np.prod(c.source().shape)), int(np.prod(tgt.shape))
                pre, post = np.repeat(np.arange(n_src), n_tgt), np.tile(np.arange(n_tgt), n_src)
            if pre is None or post is None:
                raise NotImplementedError(f"shadow relay: connectivity {type(conn).__name__} of {c.name} has no "
                                          "explicit indices (pre_ind / post_ind)")
            new.append((c, name, np.asarray(pre), np.asarray(post)))
        if new:
            with network:
                for c, name, pre, post in new:
                    r = Connection(c.source(), c.target(), Explicit(pre, post, 1.0), name=name)
                    r.is_relay = True

    def _add_pivot_shadows(self, network: Network):
        """relevance_pivot_channel "shadow": one weightless DENSE copy of every forward connection from a relevance_pivot
        population (channel shadow) into an ALIF population with relevance_pivot or relevance_pivot_source. At the
        source's spikes it runs the pivot check into the source's ISynRp; its g is a copy of the real weights
        (absent synapses 0, so they never pass), refreshed by sync_pivot_shadows (the host, every few episodes).
        Marked is_pivot_shadow, recorded in self.pivot_shadow_pairs as (real, shadow)."""
        from ...connectivity import Dense
        self.pivot_shadow_pairs = getattr(self, "pivot_shadow_pairs", [])
        made = {c.name for c in network.connections if getattr(c, "is_pivot_shadow", False)}
        new = []
        for c in list(network.connections):
            if (self.gamma_lambda is None or c.is_feedback or getattr(c, "is_pivot_shadow", False)
                    or any(getattr(c, a, False) for a in self._SPECIAL_CONNS)):
                continue
            src, tgt = c.source(), c.target()
            rs, rt = self.rule_for(src), self.rule_for(tgt)
            if (rs is None or rt is None or not rs.relevance_pivot or rs.relevance_pivot_channel != "shadow"
                    or not (rt.relevance_pivot or rt.relevance_pivot_source)
                    or type(src.neuron) is not AdaptiveLeakyIntegrateFire
                    or type(tgt.neuron) is not AdaptiveLeakyIntegrateFire):
                continue
            name = f"{c.name}_pivshadow"
            if name not in made:
                new.append((c, name))
        if new:
            with network:
                for c, name in new:
                    sh = Connection(c.source(), c.target(), Dense(weight=0.0), name=name)
                    sh.is_pivot_shadow = True
                    self.pivot_shadow_pairs.append((c, sh))
                    print(f"[pivot_shadow] {c.name}")

    def _mark_jac_back(self, network: Network):
        """rule.jacobian: mark every forward connection from a jacobian population (not a source) into a jacobian
        population (hidden or a source); its own synapses send the backward scalar (_add_jac_back)."""
        n = 0
        self._jac_hop_ext = False
        self._jac_hop_learn = False
        for c in network.connections:
            if (self.gamma_lambda is None or c.is_feedback
                    or any(getattr(c, a, False) for a in self._SPECIAL_CONNS)):
                continue
            src, tgt = c.source(), c.target()
            rs, rt = self.rule_for(src), self.rule_for(tgt)
            if (rs is not None and rt is not None and rs.jacobian and (rt.jacobian or rt.jacobian_source)
                    and type(src.neuron) in _JAC_NEURONS and type(tgt.neuron) in _JAC_NEURONS):
                c.jac_back = True
                c.jac_route = str(getattr(rt, "jacobian_hop_route", "") or "")
                n += 1
                if rt.jacobian_flip_aligned or rt.jacobian_hop_weight:
                    self._jac_hop_ext = True   # every jacobian neuron keeps its last spike and residual
                if rt.jacobian_hop_weight == "learn":
                    self._jac_hop_learn = True   # every jacobian neuron records its synaptic input
        if n:
            print(f"[jac_back] {n} forward connections send the backward scalar")

    def _add_jac_back_links(self, network: Network):
        """rule.jacobian_hop_route "mirror" / "separate" (2026-12-18): for every forward connection j -> k marked
        jac_back, a separate backward connection k -> j that computes the flip effect with its own learned weight What
        and sends Delta_kj C_k into j's ISynJ (the forward synapses then send nothing back). "mirror": on exactly the
        forward pairs (a check); "separate": the forward connection's sampler drawn again with another seed (same
        locality prior, independent pairs), transposed."""
        import copy
        from ...connectivity import Explicit
        made = {c.name for c in network.connections if getattr(c, "jac_bk", False)}
        new = []
        for c in list(network.connections):
            route = getattr(c, "jac_route", "") if getattr(c, "jac_back", False) else ""
            if not route:
                continue
            name = f"JacBk_{c.name}"
            if name in made:
                continue
            conn = c.connectivity
            if route == "mirror":
                if not hasattr(conn, "pre_ind"):
                    raise NotImplementedError(f"{c.name}: jacobian_hop_route 'mirror' needs explicit / sampled sparse "
                                              "connectivity (pre_ind / post_ind)")
                pre_f, post_f = np.asarray(conn.pre_ind), np.asarray(conn.post_ind)
            else:
                if isinstance(conn, Explicit) or not hasattr(conn, "connect") or not hasattr(conn, "pre_ind"):
                    raise NotImplementedError(f"{c.name}: jacobian_hop_route 'separate' needs a sampled sparse "
                                              "connectivity to draw again")
                twin = copy.deepcopy(conn)
                seed = int.from_bytes(f"bk:{c.name}".encode()[-8:].ljust(8, b"\0"), "little") % (2 ** 32)
                state = np.random.get_state()
                np.random.seed(seed)
                try:
                    twin.connect(c.source(), c.target())
                finally:
                    np.random.set_state(state)
                pre_f, post_f = np.asarray(twin.pre_ind), np.asarray(twin.post_ind)
            new.append((c, name, post_f, pre_f))   # backward: pre = the forward target k, post = the forward source j
        if new:
            with network:
                for c, name, pre, post in new:
                    b = Connection(c.target(), c.source(), Explicit(pre, post, 0.0), name=name)
                    b.is_jac_fb = True        # excluded wherever the feedback links are (rules, optimisers, relays)
                    b.jac_bk = True
                    b.jac_bk_of = c
                    b.jac_norm = False
                    b.jac_car = False
                    b.jac_relay_pre = False
                    b.jac_ch = 0
            n_f = sum(len(np.asarray(c.connectivity.pre_ind)) for c, *_ in new)
            n_b = sum(len(p) for _, _, p, _ in new)
            print(f"[jac_bk] {len(new)} backward connections ({new[0][0].jac_route}): {n_b} links for {n_f} forward "
                  "synapses", flush=True)

    def _jac_bk_model(self, conn, compile_state):
        """the backward connection k -> j of jacobian_hop_route: What learned by the same NLMS as on the forward
        synapse (k's synaptic input minus its running mean on j's residual), the flip with What, Delta C_k into j's
        ISynJ. Timing as on the forward synapse: k's margin of the last update holds j's spike of the step before"""
        k_pop = conn.source()
        tr = self.rule_for(k_pop)
        csend = "JacCs" if (tr.jacobian and not tr.jacobian_source
                            and (tr.jacobian_credit_clip > 0 or tr.jacobian_credit_norm > 0
                                 or tr.jacobian_predict > 0)) else "JacC"
        eta = float(tr.jacobian_hop_eta)
        compile_state.jac_bk_connections.append(conn)
        code = ("WX2 = 0.999f * WX2 + 0.001f * JacS_post * JacS_post;\n"
                f"What += {eta!r} * ((JacIn_pre - JacInM_pre) - What * JacS_post) * JacS_post / (WX2 + 1e-6f);\n"
                "const scalar jr = 0.70710678f / JacSig_pre;\n"
                "const scalar jd = 0.5 * erfc(-(JacM_pre + What * (1.0 - JacZPrev_post)) * jr)"
                " - 0.5 * erfc(-(JacM_pre - What * JacZPrev_post) * jr);\n"
                "addToPost(jd * JacC_pre);\n")
        return WeightUpdateModel(
            model={"vars": [("g", "scalar", VarAccess.READ_ONLY), ("What", "scalar"), ("WX2", "scalar")],
                   "pre_neuron_var_refs": [("JacM_pre", "scalar"), ("JacSig_pre", "scalar"), ("JacC_pre", "scalar"),
                                           ("JacIn_pre", "scalar"), ("JacInM_pre", "scalar")],
                   "post_neuron_var_refs": [("JacZPrev_post", "scalar"), ("JacS_post", "scalar")],
                   "synapse_dynamics_code": code},
            var_vals={"g": 0.0, "What": 0.0, "WX2": 1e-3},
            pre_neuron_var_refs={"JacM_pre": "JacM", "JacSig_pre": "JacSig", "JacC_pre": csend,
                                 "JacIn_pre": "JacIn", "JacInM_pre": "JacInM"},
            post_neuron_var_refs={"JacZPrev_post": "JacZPrev", "JacS_post": "JacS"})

    def _add_jac_back(self, conn, wum, compile_state):
        """rule.jacobian on a forward connection: every step its own synapses send Delta_kj C_k to the presynaptic
        neuron's ISynJ (synapse dynamics, the live weight g; Delta from the target's pre-noise margin JacM and the
        source's last spike JacZ). A synapse group adds into one presynaptic variable only: a rule that already sends
        something back over these synapses is refused."""
        if getattr(conn, "jac_route", ""):   # a separate backward connection carries it (_add_jac_back_links)
            return
        m = wum.model
        if any("addToPre" in str(m.get(k, "")) for k in ("synapse_dynamics_code", "pre_spike_syn_code",
                                                         "pre_event_syn_code", "post_spike_syn_code")):
            raise NotImplementedError(f"{conn.name}: jacobian sends its backward scalar over the forward synapses, "
                                      "but this hidden rule already sends something back over them (addToPre)")
        if self.inhibitory_reversal is not None and conn.exc_inh_sign == -1:   # (a plain ISynInh adds g like Isyn)
            raise NotImplementedError("jacobian with inhibitory_reversal: the flip effect assumes a current synapse")
        if "g" not in [v[0] for v in m.get("vars", [])]:
            raise NotImplementedError(f"{conn.name}: jacobian needs the weight variable g")
        # own copies: the model dict and the reference dicts may be shared templates / defaults
        wum.model = m = {k: (list(v) if isinstance(v, list) else v) for k, v in m.items()}
        wum.pre_neuron_var_refs = dict(wum.pre_neuron_var_refs)
        wum.post_neuron_var_refs = dict(wum.post_neuron_var_refs)
        tr = self.rule_for(conn.target()) if type(getattr(conn.target(), "neuron", None)) in _JAC_NEURONS else None
        csend = "JacCs" if (tr is not None and tr.jacobian and not tr.jacobian_source
                            and (tr.jacobian_credit_clip > 0 or tr.jacobian_credit_norm > 0
                                 or tr.jacobian_predict > 0)) else "JacC"   # saturated / normalised credit
        for v in ("JacM", "JacSig", "JacC"):
            wum.add_post_neuron_var_ref(f"{v}_post", "scalar", csend if v == "JacC" else v)
        rt = self.rule_for(conn.target())
        lam = float(getattr(rt, "jacobian_tag_decay", 0.0) or 0.0)
        hop = str(getattr(rt, "jacobian_hop_weight", "") or "")
        aligned = bool(getattr(rt, "jacobian_flip_aligned", True)) or bool(hop)
        # GeNN runs the synapse update before the neuron update: here JacM_post is the target's margin of the last
        # neuron step, which holds the source spike of the step before (JacZPrev), not the one delivered now (JacZ)
        zj = "JacZPrev_pre" if aligned else "JacZ_pre"
        w = "g"
        learn = ""
        if aligned:
            wum.add_pre_neuron_var_ref("JacZPrev_pre", "scalar", "JacZPrev")
        else:
            wum.add_pre_neuron_var_ref("JacZ_pre", "scalar", "JacZ")
        if hop == "learn":
            # What: NLMS regression of the target's synaptic input (minus its running mean) on the source's noise
            # residual z_j - p_j of the step before (the spike that is in this input): the input holds w z_j exactly,
            # so the slope is w (toys/jac_chain_toy.py TOY_DHAT=xmlearn, where the margin has no memory: corr 1.00;
            # regressing the target's spike on psi_k (z_j - p_j) instead saturated at ~0.85). WX2: running mean of x^2
            wum.var_vals = dict(wum.var_vals)
            wum.add_var("What", "scalar", 0.0)
            wum.add_var("WX2", "scalar", 1e-3)
            wum.add_pre_neuron_var_ref("JacS_pre", "scalar", "JacS")
            wum.add_post_neuron_var_ref("JacIn_post", "scalar", "JacIn")
            wum.add_post_neuron_var_ref("JacInM_post", "scalar", "JacInM")
            eta = float(rt.jacobian_hop_eta)
            # regression target: the target's synaptic input of the last update (holds w z_j(s-1) exactly; the
            # margin's own history drowned the slope on the device). Every step (the input is defined while
            # refractory too)
            learn = ("{\n"
                     "WX2 = 0.999f * WX2 + 0.001f * JacS_pre * JacS_pre;\n"
                     f"What += {eta!r} * ((JacIn_post - JacInM_post) - What * JacS_pre) * JacS_pre / (WX2 + 1e-6f);\n"
                     "}\n")
            w = "What"
        flip = (learn + "const scalar jr = 0.70710678f / JacSig_post;\n"
                f"const scalar jd = 0.5 * erfc(-(JacM_post + {w} * (1.0 - {zj})) * jr)"
                f" - 0.5 * erfc(-(JacM_post - {w} * {zj}) * jr);\n")
        if lam > 0.0:
            # held flip effect (rule.jacobian_tag_decay on the target): T <- lam T + (1 - lam) Delta (a running mean: the
            # instantaneous rule's scale - a plain sum is 1 / (1 - lam) larger and blew up), and T C goes back - credit
            # for how the source's recent activity moved the target (the latch toy's held write tag)
            wum.var_vals = dict(wum.var_vals)
            wum.add_var("JacT", "scalar", 0.0)
            wum.append_synapse_dynamics(
                "\n{\n" + (f"JacT *= {lam!r};\n" "if (g != 0.0) {\n" + flip + f"JacT += {1.0 - lam!r} * jd;\n}}\n")
                + "addToPre(JacT * JacC_post);\n}\n")
        else:
            wum.append_synapse_dynamics("\nif (g != 0.0) {\n" + flip + "addToPre(jd * JacC_post);\n}\n")
        compile_state.jac_back_connections.append(conn)

    # per-population tables read only while the models are built (the collapser may merge populations that differ
    # in them: their effect is already in the built models)
    _collapse_build_only = ("_jac_dist", "_jac_relay_from")

    def _relay_signed(self, pop) -> bool:
        """jacobian_relay_sign, restricted to populations more than jacobian_relay_sign_from steps from the sources."""
        r = self.rule_for(pop)
        return bool(r.jacobian_relay_sign) and self._jac_dist.get(pop, np.inf) > r.jacobian_relay_sign_from

    def _jac_relay_plan(self, network: Network):
        """jacobian_relay: for every relay population, the populations its links come from (its forward targets one step
        closer to a source: distance by the forward connections between jacobian populations, sources at 0) and its
        number of incoming carrier links (the carrier normaliser)."""
        rule = lambda p: self.rule_for(p) if type(p.neuron) in _JAC_NEURONS else None
        pops = [p for p in network.populations if rule(p) is not None and (rule(p).jacobian or rule(p).jacobian_source)]
        edges = [(c.source(), c.target()) for c in network.connections
                 if not (c.is_feedback or any(getattr(c, a, False) for a in self._SPECIAL_CONNS))
                 and c.source() in pops and c.target() in pops and rule(c.source()).jacobian]
        dist = {p: (0 if rule(p).jacobian_source else np.inf) for p in pops}
        for _ in range(len(pops)):
            for a, b in edges:
                dist[a] = min(dist[a], dist[b] + 1)
        self._jac_dist = dist
        plan = {}
        for h in pops:
            if rule(h).jacobian and rule(h).jacobian_relay and rule(h).jacobian_relay_mix > 0:
                # mixed relay: every population at the same distance or closer (own population included)
                plan[h] = sorted([p for p in pops if dist[p] <= dist[h]], key=lambda p: p.name)
                continue
            if rule(h).jacobian and rule(h).jacobian_relay:
                frm = sorted({b for a, b in edges if a is h and dist[b] == dist[h] - 1}, key=lambda p: p.name)
                if not frm:
                    raise ValueError(f"jacobian_relay: {h.name} has no forward target closer to a source")
                plan[h] = frm
        return plan

    def _add_jac_feedback(self, network: Network):
        """rule.jacobian = r: r random links per neuron of every jacobian population from every jacobian_source
        population (without replacement, at most its size; seeded by the population names). Two groups on the same
        links: the learned one (weights B, start 0) sends B L_pre into ISynC and learns by NLMS; a weightless twin
        sends L_pre^2 into ISynNL (the NLMS normaliser). jacobian_relay: the links come from the populations one step
        closer to a source instead (their carriers JacL), and a third twin sends the carriers themselves into ISynCar
        (the neuron's own carrier)."""
        from ...connectivity import Explicit
        made = {c.name for c in network.connections if getattr(c, "is_jac_fb", False)}
        rule = lambda p: self.rule_for(p) if type(p.neuron) in _JAC_NEURONS else None
        sources = [p for p in network.populations if rule(p) is not None and rule(p).jacobian_source]
        hidden = [p for p in network.populations if rule(p) is not None and rule(p).jacobian]
        if hidden and not sources:
            raise ValueError("jacobian: no jacobian_source population (the outputs the feedback links come from)")
        if hidden and self.full_batch_size != 1 and not self.independent_batch:
            raise NotImplementedError("jacobian: the feedback links learn per step - batch 1 or independent_batch")
        chain = any(rule(h).jacobian_chain for h in hidden)
        plan = self._jac_relay_plan(network) if chain or any(rule(h).jacobian_relay for h in hidden) else {}
        self._jac_relay_from = plan
        self._jac_chain_pub = set()
        new = []
        for h in hidden:
            if not rule(h).jacobian_chain:
                continue
            # chain: exactly r links per neuron from the union of the populations at the same distance or closer
            dist = self._jac_dist
            if not np.isfinite(dist[h]):
                raise ValueError(f"jacobian_chain: {h.name} has no forward path to a source")
            cands = sorted([p for p in dist if dist[p] <= dist[h]], key=lambda p: p.name)
            sizes = [int(np.prod(p.shape)) for p in cands]
            offs = np.concatenate([[0], np.cumsum(sizes)])
            r, n_h = int(rule(h).jacobian), int(np.prod(h.shape))
            seed = int.from_bytes(f"chain->{h.name}".encode()[-8:].ljust(8, b"\0"), "little") % (2 ** 32)
            rng = np.random.default_rng(seed)
            own = offs[cands.index(h)] if h in cands else -1
            picks = []
            for j in range(n_h):
                pool = np.delete(np.arange(offs[-1]), own + j) if own >= 0 else np.arange(offs[-1])
                picks.append(rng.choice(pool, min(r, len(pool)), replace=False))
            for ci, s_ in enumerate(cands):
                pre, post = [], []
                for j, pk in enumerate(picks):
                    sel = pk[(pk >= offs[ci]) & (pk < offs[ci + 1])] - offs[ci]
                    pre += list(sel); post += [j] * len(sel)
                if not pre:
                    continue
                if not rule(s_).jacobian_source:
                    self._jac_chain_pub.add(s_)
                name = f"JacFb_{s_.name}_{h.name}"
                if name not in made:
                    new.append((s_, h, name, np.array(pre), np.array(post), False, not rule(s_).jacobian_source, None))
        for h in hidden:
            if rule(h).jacobian_chain:
                continue
            r, n_h = int(rule(h).jacobian), int(np.prod(h.shape))
            grp = []
            nch = int(rule(h).jacobian_relay_channels) if h in plan else 1
            for ch in range(nch):   # relay channels (channel 0: the original names and links)
                sfx = f"_k{ch}" if ch else ""
                if h in plan and rule(h).jacobian_relay_mix > 0:
                    # mixed relay: r links per neuron from the union of plan[h], p ~ exp(-layer distance / lambda)
                    cands = plan[h]
                    sizes = [int(np.prod(p.shape)) for p in cands]
                    offs = np.concatenate([[0], np.cumsum(sizes)])
                    lam = float(rule(h).jacobian_relay_mix)
                    wu = np.concatenate([np.full(n_, np.exp(-(self._jac_dist[h] - self._jac_dist[p]) / lam))
                                         for p, n_ in zip(cands, sizes)])
                    own = offs[cands.index(h)] if h in cands else -1
                    seed = int.from_bytes(f"mix->{h.name}{sfx}".encode()[-8:].ljust(8, b"\0"), "little") % (2 ** 32)
                    rng = np.random.default_rng(seed)
                    picks = []
                    for j in range(n_h):
                        w_ = wu.copy()
                        if own >= 0:
                            w_[own + j] = 0.0
                        picks.append(rng.choice(offs[-1], min(r, int((w_ > 0).sum())), replace=False, p=w_ / w_.sum()))
                    for ci, s in enumerate(cands):
                        name = f"JacFb_{s.name}_{h.name}{sfx}"
                        if name in made:
                            continue
                        pre, post = [], []
                        for j, pk in enumerate(picks):
                            sel = pk[(pk >= offs[ci]) & (pk < offs[ci + 1])] - offs[ci]
                            pre += list(sel); post += [j] * len(sel)
                        if not pre:
                            continue
                        pre, post = np.array(pre), np.array(post)
                        sgn = rng.choice([-1.0, 1.0], len(pre)) if self._relay_signed(h) else None
                        grp.append([s, h, name, pre, post, True, not rule(s).jacobian_source, sgn, ch])
                    continue
                for s in plan.get(h, sources):
                    name = f"JacFb_{s.name}_{h.name}{sfx}"
                    if name in made:
                        continue
                    n_s = int(np.prod(s.shape))
                    k = min(r, n_s)
                    seed = int.from_bytes(f"{s.name}->{h.name}{sfx}".encode()[-8:].ljust(8, b"\0"), "little") % (2 ** 32)
                    if ch:
                        seed = (seed * 2654435761 + ch * 40503) % (2 ** 32)
                    rng = np.random.default_rng(seed)
                    pre = np.concatenate([rng.choice(n_s, k, replace=False) for _ in range(n_h)])
                    post = np.repeat(np.arange(n_h), k)
                    # jacobian_relay_sign: a fixed random sign per carrier link (the carrier twin's weight)
                    sgn = (rng.choice([-1.0, 1.0], len(pre)) if h in plan and self._relay_signed(h) else None)
                    grp.append([s, h, name, pre, post, h in plan, not rule(s).jacobian_source, sgn, ch])
            if h in plan and rule(h).jacobian_relay_pick and grp:
                # relay pick (user 2026-12-11): each step the neuron relays ONE of its incoming carriers, drawn at random
                # every step (all are relayed over time, never averaged). The carrier twin's weight is the link's slot
                # (0 .. n_in - 1 among the neuron's carrier links); the neuron draws JacPick each step
                cnt = np.zeros(n_h, dtype=int)
                for g in grp:
                    slots = np.empty(len(g[4]))
                    for i, j in enumerate(g[4]):
                        slots[i] = cnt[j]; cnt[j] += 1
                    g[7] = slots
            new += [tuple(g) for g in grp]
        if new:
            with network:
                for s, h, name, pre, post, relay, hidden_pre, car, *chx in new:
                    sitd = rule(h).jacobian_in_feat == "sitd"
                    for twin in (False, True) + (("car",) if relay else ()) + (("ls",) if sitd else ()):
                        suffix = {False: "", True: "_n", "car": "_r", "ls": "_s"}[twin]
                        wv = car if (twin == "car" and car is not None) else 0.0
                        c = Connection(s, h, Explicit(pre, post, wv), name=name + suffix)
                        c.is_jac_fb = True
                        c.jac_norm = twin is True
                        c.jac_car = twin == "car"
                        c.jac_ls = twin == "ls"
                        c.jac_relay_pre = hidden_pre   # the pre is a relay carrier / chain neuron, not a source
                        c.jac_ch = chx[0] if chx else 0   # relay channel (jacobian_relay_channels)
            print(f"[jac_fb] {len(new)} feedback link groups" + (f" ({len(plan)} relay populations)" if plan and not chain else "")
                  + (f" (chain: {sum(len(g[4]) for g in new)} links, {len(self._jac_chain_pub)} hidden populations read)" if chain else ""))

    def _add_jac_predict(self, network: Network):
        """rule.jacobian_predict (2026-12-13): for every jacobian hidden population with it, a sparse lateral prediction
        dendrite (itself -> itself, p = jacobian_predict_p, no self-connections, weights N(0, 0.5 / sqrt(n p)), seeded by
        the name) into ISynPd, and a one-to-one target link from the predicted input population (each neuron a random
        input neuron, a permutation when it is large enough) into ISynPt."""
        from ...connectivity import Explicit
        self._jac_pd_pops = set()
        if self.gamma_lambda is None:
            return
        made = {c.name for c in network.connections}
        inputs = [p for p in network.populations if isinstance(p.neuron, Input)]
        new = []
        for h in network.populations:
            if type(h.neuron) not in _JAC_NEURONS:
                continue
            rule = self.rule_for(h)
            if rule is None or not rule.jacobian or rule.jacobian_source or rule.jacobian_predict <= 0:
                continue
            if rule.jacobian_predict_from:
                src = [p for p in inputs if p.name == rule.jacobian_predict_from]
            else:
                feeding = {c.source() for c in network.connections if isinstance(c.source().neuron, Input)
                           and not c.is_feedback and not any(getattr(c, a, False) for a in self._SPECIAL_CONNS)}
                src = [p for p in inputs if p in feeding]
            if len(src) != 1:
                raise ValueError(f"jacobian_predict on {h.name}: {len(src)} candidate input populations "
                                 f"({[p.name for p in src]}); set jacobian_predict_from")
            src = src[0]
            n, n_in, pp = int(np.prod(h.shape)), int(np.prod(src.shape)), float(rule.jacobian_predict_p)
            seed = int.from_bytes(f"pred->{h.name}".encode()[-8:].ljust(8, b"\0"), "little") % (2 ** 32)
            rng = np.random.default_rng(seed)
            mask = rng.random((n, n)) < pp            # [pre, post]
            np.fill_diagonal(mask, False)
            pre, post = np.nonzero(mask)
            w = rng.normal(0.0, 0.5 / np.sqrt(n * pp), len(pre))
            tpre = rng.permutation(n_in)[:n] if n_in >= n else rng.integers(0, n_in, n)
            self._jac_pd_pops.add(h)
            if f"JacPd_{h.name}" not in made:
                new.append((h, src, pre, post, w, tpre))
        if new:
            with network:
                for h, src, pre, post, w, tpre in new:
                    c = Connection(h, h, Explicit(pre, post, w), name=f"JacPd_{h.name}")
                    c.is_jac_pd = True
                    c = Connection(src, h, Explicit(tpre, np.arange(len(tpre)), 1.0), name=f"JacPt_{h.name}")
                    c.is_jac_pt = True
                    print(f"[jac_predict] {h.name}: {len(pre)} dendrite synapses, targets from {src.name}")

    def build_neuron_model(self, pop: Population, model: NeuronModel,
                           compile_state: CompileState) -> NeuronModel:
        model_copy = deepcopy(model)

        if pop.neuron.readout is not None:
            self._build_output_neuron_model(pop, model_copy, compile_state)
            if self.step_record and pop is self.value_head:
                if self.full_batch_size != 1:
                    raise NotImplementedError("step_record: batch size 1 only")
                n, K = int(np.prod(pop.shape)), self.step_record
                model_copy.add_egp("StepRec", "scalar*", np.zeros(K * n * 3, dtype=np.float32))
                model_copy.append_sim_code(f"""
{{
const int srI = ((int)((unsigned int)rint(t / dt) % {int(K)}u) * {n} + id) * 3;
StepRec[srI] = E;
StepRec[srI + 1] = {"VEff" if self.value_reward_feature else "V"};
StepRec[srI + 2] = PrevVal;
}}""")
        elif isinstance(pop.neuron, TeacherCode):
            # the teacher's code: fixed expansion, no rule code; a state decoder also receives the returned residual
            if any(getattr(c(), "sitd", False) for c in pop.outgoing_connections):
                model_copy.add_additional_input_var("ISynImp", "scalar", 0.0)
                model_copy.add_var("Imp", "scalar", 0.0)
                model_copy.append_sim_code("Imp = ISynImp;")
        elif isinstance(pop.neuron, BooleanUnit):
            # fixed logic units: no learning code, nothing to reset or regularise. When they feed hidden neurons, those
            # synapses address their presynaptic ISynPertEps (as from an input population; the rule sends nothing
            # there), so the unit gets that input as an unused sink
            if self.gamma_lambda is not None:
                model_copy.add_additional_input_var("ISynPertEps", "scalar", 0.0)
        elif not isinstance(pop.neuron, Input):
            self._build_hidden_neuron_model(pop, model_copy, compile_state)
            if getattr(self, "_jac_hop_learn", False) and model_copy.has_var("JacS"):   # learned hop weight: the
                # step's synaptic input, after every input edit
                neuron_logic.add_hop_input(model_copy)
            r = self.rule_for(pop) if type(pop.neuron) in _JAC_NEURONS else None
            if r is not None and r.jacobian and r.jacobian_in_feat and model_copy.has_var("JacBack"):
                frm = getattr(self, "_jac_relay_from", {}).get(pop) if r.jacobian_relay else None
                rule_f = lambda f: self.rule_for(f) if type(f.neuron) in _JAC_NEURONS else None
                aligned = bool(frm) and any(rule_f(f) is None or not rule_f(f).jacobian_source for f in frm)
                neuron_logic.add_link_features(model_copy, r.jacobian_in_feat, r.jacobian_in_taus,
                                               sit_k=r.jacobian_sit_k, eta_uf=r.jacobian_in_eta, aligned=aligned)
        else:
            neuron_logic.add_input_noise_code(model_copy)

        return model_copy

    def build_synapse_model(self, conn: Connection, model: SynapseModel,
                            compile_state: CompileState) -> SynapseModel:
        if not isinstance(conn.synapse, Delta):
            raise NotImplementedError("E-prop compiler only "
                                      "supports Delta synapses")
        return model

    def build_weight_update_model(self, conn: Connection,
                                  connect_snippet: ConnectivitySnippet,
                                  compile_state: CompileState) -> WeightUpdateModel:
        wum = self._build_weight_update_model(conn, connect_snippet, compile_state)
        rule = self.rule_for(conn.target()) if not conn.is_feedback else None
        if getattr(rule if rule is not None else self.hidden_rule, "trace_aligned", True):
            _align_wum_trace(wum)
        return wum

    def _build_weight_update_model(self, conn: Connection,
                                   connect_snippet: ConnectivitySnippet,
                                   compile_state: CompileState) -> WeightUpdateModel:
        if not is_value_constant(connect_snippet.delay):
            raise NotImplementedError("E-prop compiler only "
                                      "support heterogeneous delays")

        alpha = target_alpha(conn, self.dt, compile_state)
        target_pop = conn.target()
        target_neuron = target_pop.neuron
        if getattr(conn, "is_threshold", False):
            # a threshold synapse feeds the target's M integrator: its presynaptic (and noise) trace decays with AlphaM,
            # so the rules' psi * trace is the exact eligibility psi * xbar_M
            if not isinstance(target_neuron, DualWeightLIF):
                raise ValueError(f"{conn.name}: threshold synapses need a DualWeightLIF target")
            if conn.is_feedback or self.gamma_lambda is None:
                raise NotImplementedError("threshold synapses: RL hidden rules only, not feedback connections")
            alpha = float(np.exp(-self.dt / float(target_neuron.tau_thr)))
            if getattr(self.rule_for(target_pop), "vreg_gradient", 0.0):
                raise NotImplementedError("threshold synapses: vreg_gradient's derivative differs (dV/du = 0)")

        if getattr(conn, "is_pool", False):    # pool relay: a member's noise sample to every member (1 / pool size)
            rule = self.rule_for(target_pop) if self.gamma_lambda is not None else None
            if rule is None or not rule.pool_noise:
                raise ValueError(f"{conn.name}: pool relay synapses need the RL rule with hidden_rule.pool_noise for "
                                 "their target (the motor pools)")
            compile_state.pool_connections.append(conn)
            return WeightUpdateModel(
                model={"vars": [("g", "scalar", VarAccess.READ_ONLY)],
                       "pre_neuron_var_refs": [("Noise1_pre", "scalar")],
                       "synapse_dynamics_code": "addToPost(g * Noise1_pre);"},
                var_vals={"g": connect_snippet.weight}, pre_neuron_var_refs={"Noise1_pre": "Noise1"})
        if getattr(conn, "is_route", False):   # route link k -> j: carries S * Msg_k back to j, learns S reward-free
            rule = self.rule_for(target_pop) if self.gamma_lambda is not None else None
            src_rule = self.rule_for(conn.source()) if self.gamma_lambda is not None else None
            if rule is None or rule.route == 0 or src_rule is None or src_rule.route == 0:
                raise ValueError(f"{conn.name}: route links need the RL rule with hidden_rule.route != 0 for both "
                                 "their source and their target")
            compile_state.route_connections.append(conn)
            compile_state.checkpoint_connection_vars.append((conn, "g"))
            # S regresses the source's input deviation on the target's previous-step noise score (normalised LMS)
            return WeightUpdateModel(
                model={"params": [("Eta", "scalar")],
                       "vars": [("g", "scalar")],
                       "pre_neuron_var_refs": [("RtMsg_pre", "scalar"), ("RtIn_pre", "scalar"),
                                               ("RtInBar_pre", "scalar")],
                       "post_neuron_var_refs": [("RtScoreP_post", "scalar"), ("RtScSq_post", "scalar")],
                       "synapse_dynamics_code": (
                           "addToPost(g * RtMsg_pre);\n"
                           "g += Eta * ((RtIn_pre - RtInBar_pre) - g * RtScoreP_post) * RtScoreP_post"
                           " / (RtScSq_post + RtScoreP_post * RtScoreP_post + 1e-9);")},
                param_vals={"Eta": rule.route_eta}, var_vals={"g": connect_snippet.weight},
                pre_neuron_var_refs={"RtMsg_pre": "RtMsg", "RtIn_pre": "RtIn", "RtInBar_pre": "RtInBar"},
                post_neuron_var_refs={"RtScoreP_post": "RtScoreP", "RtScSq_post": "RtScSq"})
        if getattr(conn, "is_back", False):    # back link: a motor neuron's activity deviation into ISynBack, fixed
            rule = self.rule_for(target_pop) if self.gamma_lambda is not None else None
            if rule is None or rule.backprop == 0 or rule.backprop_source != "links":
                raise ValueError(f"{conn.name}: back links need the RL rule with backprop != 0 and backprop_source "
                                 "'links' for their target")
            if not hasattr(compile_state, "back_link_connections"):
                compile_state.back_link_connections = []
            compile_state.back_link_connections.append(conn)
            if rule.back_link_eta > 0:         # adaptive: the link tracks Cov(ZDev_pre, ZDev_post)
                compile_state.checkpoint_connection_vars.append((conn, "g"))
                return WeightUpdateModel(
                    model={"params": [("Eta", "scalar")], "vars": [("g", "scalar")],
                           "pre_neuron_var_refs": [("ZDev_pre", "scalar")],
                           "post_neuron_var_refs": [("ZDev_post", "scalar")],
                           "synapse_dynamics_code": "addToPost(g * ZDev_pre);\n"
                                                    "g += Eta * (ZDev_pre * ZDev_post - g);"},
                    param_vals={"Eta": rule.back_link_eta}, var_vals={"g": connect_snippet.weight},
                    pre_neuron_var_refs={"ZDev_pre": "ZDev"}, post_neuron_var_refs={"ZDev_post": "ZDev"})
            return WeightUpdateModel(model={"vars": [("g", "scalar", VarAccess.READ_ONLY)],
                                            "pre_neuron_var_refs": [("ZDev_pre", "scalar")],
                                            "synapse_dynamics_code": "addToPost(g * ZDev_pre);"},
                                     var_vals={"g": connect_snippet.weight}, pre_neuron_var_refs={"ZDev_pre": "ZDev"})
        r_t = self.rule_for(target_pop) if type(target_neuron) in _JAC_NEURONS else None
        if (getattr(conn, "is_sit", False) and getattr(conn, "sitd", False) and r_t is not None and r_t.jacobian
                and r_t.jacobian_in_feat == "sitd"):
            # state decoder channel (user 2026-12-22): static code -> ISynSit<k>; every step the SAME synapse returns
            # g x the neuron's JacImp<k> to its decoder unit (addToPre into ISynImp) - no mirrored connection
            compile_state.sit_connections.append(conn)
            compile_state.sitd_connections.append(conn)
            k = int(conn.sit_channel)
            return WeightUpdateModel(model={"vars": [("g", "scalar", VarAccess.READ_ONLY)],
                                            "post_neuron_var_refs": [("Imp_post", "scalar")],
                                            "pre_spike_syn_code": "addToPost(g);",
                                            "synapse_dynamics_code": "addToPre(g * Imp_post);"},
                                     var_vals={"g": connect_snippet.weight},
                                     post_neuron_var_refs={"Imp_post": f"JacImp{k}"})
        if getattr(conn, "is_sit", False):   # situation code (user 2026-12-21): static, into ISynSit<k>, read only by
            compile_state.sit_connections.append(conn)   # the input-conditioned feedback links (jacobian_in_feat "sit")
            return WeightUpdateModel(model={"vars": [("g", "scalar", VarAccess.READ_ONLY)],
                                            "pre_spike_syn_code": "addToPost(g);"},
                                     var_vals={"g": connect_snippet.weight})
        if getattr(conn, "is_signal", False):  # learning-signal synapse: fixed, into the target's ISynCredit (L)
            rule = self.rule_for(target_pop) if self.gamma_lambda is not None else None
            if rule is None or (rule.credit == 0 and rule.link_eta == 0):
                raise ValueError(f"{conn.name}: learning-signal synapses need the RL rule with credit != 0 (the credit "
                                 "term uses the signal) or link_eta != 0 (trained but unused: observation only)")
            compile_state.signal_connections.append(conn)
            if rule.link_eta != 0:          # trained links are saved with the checkpoints (structure analysis)
                compile_state.checkpoint_connection_vars.append((conn, "g"))
            return self._link_wum(rule, alpha, connect_snippet)
        if getattr(conn, "is_reward", False):  # reward synapse: fixed, delivers the reward neurons' spikes as reward
            rule = self.rule_for(target_pop) if self.gamma_lambda is not None else None
            if rule is None or rule.local is None or rule.local.learned_reward == 0:
                raise ValueError(f"{conn.name}: reward synapses need the RL rule with local.learned_reward != 0 "
                                 "for their target")
            compile_state.reward_connections.append(conn)
            if rule.link_eta != 0:          # trained links are saved with the checkpoints (structure analysis)
                compile_state.checkpoint_connection_vars.append((conn, "g"))
            return self._link_wum(rule, alpha, connect_snippet)
        if getattr(conn, "is_credit", False):  # credit connection: u learns to predict the target's credit Y
            if self.gamma_lambda is None or self.rule_for(target_pop).credit == 0:
                raise ValueError(f"{conn.name}: credit connections need the RL rule with hidden_rule.credit != 0 "
                                 "for their target")
            compile_state.credit_connections.append(conn)
            return WeightUpdateModel(
                model={"params": [("Alpha", "scalar"), ("Eta", "scalar")],
                       "vars": [("g", "scalar")],
                       "pre_vars": [("ZFilter", "scalar")],
                       "post_neuron_var_refs": [("CreditY_post", "scalar"), ("CreditL_post", "scalar")],
                       "pre_spike_code": "ZFilter += 1.0;",
                       "pre_dynamics_code": "ZFilter *= Alpha;",
                       "pre_spike_syn_code": "addToPost(g);",
                       "synapse_dynamics_code": "g += Eta * (CreditY_post - CreditL_post) * ZFilter"
                                                " / (1.0 + ZFilter * ZFilter);"},
                param_vals={"Alpha": alpha, "Eta": self.rule_for(target_pop).credit_eta},
                var_vals={"g": connect_snippet.weight}, pre_var_vals={"ZFilter": 0.0},
                post_neuron_var_refs={"CreditY_post": "CreditY", "CreditL_post": "CreditL"})
        if getattr(conn, "is_rank", False):
            # local ranking partners: weightless; at the source's spike its per-spike carrier RkS goes to the target
            if (self.gamma_lambda is None or not self.rule_for(target_pop).relevance_rank
                    or not self.rule_for(conn.source()).relevance_rank):
                raise ValueError(f"{conn.name}: rank connections need relevance_rank on both populations")
            compile_state.rank_connections.append(conn)
            return WeightUpdateModel(model={"pre_neuron_var_refs": [("RkS_pre", "scalar")],
                                            "pre_spike_syn_code": "addToPost(RkS_pre);"},
                                     pre_neuron_var_refs={"RkS_pre": "RkS"})
        placebo = getattr(conn, "is_relevance_placebo", False)
        if getattr(conn, "is_relevance", False) or placebo:
            # relevance connection: u learns to predict the target's relevance target RelY (placebo: RelYP)
            if self.gamma_lambda is None or not self.rule_for(target_pop).relevance:
                raise ValueError(f"{conn.name}: relevance connections need the RL rule with hidden_rule.relevance "
                                 "for their target")
            (compile_state.relevance_placebo_connections if placebo
             else compile_state.relevance_connections).append(conn)
            y, f = ("RelYP", "RelFP") if placebo else ("RelY", "RelF")
            return WeightUpdateModel(
                model={"params": [("Alpha", "scalar"), ("Eta", "scalar")],
                       "vars": [("g", "scalar")],
                       "pre_vars": [("ZFilter", "scalar")],
                       "post_neuron_var_refs": [("Y_post", "scalar"), ("F_post", "scalar")],
                       "pre_spike_code": "ZFilter += 1.0;",
                       "pre_dynamics_code": "ZFilter *= Alpha;",
                       "pre_spike_syn_code": "addToPost(g);",
                       "synapse_dynamics_code": "g += Eta * (Y_post - F_post) * ZFilter / (1.0 + ZFilter * ZFilter);"},
                param_vals={"Alpha": alpha, "Eta": self.rule_for(target_pop).relevance_eta
                            / max(1.0, self._relevance_fanin.get(target_pop, 1.0))},
                var_vals={"g": connect_snippet.weight}, pre_var_vals={"ZFilter": 0.0},
                post_neuron_var_refs={"Y_post": y, "F_post": f})
        if getattr(conn, "is_pivot_shadow", False):
            # pivot shadow: weightless copy of a forward connection; at the source's spike, could it flip the target?
            compile_state.pivot_shadow_connections.append(conn)
            return WeightUpdateModel(
                model={"params": [("Vthresh_post", "scalar")],
                       "vars": [("g", "scalar")],
                       "post_neuron_var_refs": [("RefracTime_post", "scalar"), ("V_post", "scalar"),
                                                ("A_post", "scalar"), ("Beta_post", "scalar"), ("RpR_post", "scalar")],
                       "pre_spike_syn_code": "addToPre((RefracTime_post <= 0.0 && (Vthresh_post + Beta_post * A_post"
                                             " - V_post) < fabs(g)) ? RpR_post : 0.0);"},
                param_vals={"Vthresh_post": float(target_neuron.v_thresh)},
                var_vals={"g": 0.0},
                post_neuron_var_refs={"RefracTime_post": "RefracTime", "V_post": "V", "A_post": "A",
                                      "Beta_post": "Beta", "RpR_post": "RpR"})
        if getattr(conn, "is_jac_pt", False):   # prediction target: the input neuron's spike into ISynPt
            compile_state.jac_pt_connections.append(conn)
            return WeightUpdateModel(model={"vars": [("g", "scalar", VarAccess.READ_ONLY)],
                                            "pre_spike_syn_code": "addToPost(g);"},
                                     var_vals={"g": connect_snippet.weight})
        if getattr(conn, "is_jac_pd", False):
            # prediction dendrite j -> h (same population): drives h's prediction with j's last spike (into ISynPd); sends
            # the flip effect of j's spike on h's prediction x h's error back to j (into ISynPdB); delta rule. At step s+1
            # the post's PdA / PdE are from step s, whose prediction used z_j(s-1) = PdZ_pre
            compile_state.jac_pd_connections.append(conn)
            return WeightUpdateModel(
                model={"params": [("Eta", "scalar")], "vars": [("g", "scalar")],
                       "pre_neuron_var_refs": [("JacZ_pre", "scalar"), ("PdZ_pre", "scalar")],
                       "post_neuron_var_refs": [("PdA_post", "scalar"), ("PdE_post", "scalar")],
                       "synapse_dynamics_code": (
                           "addToPost(g * JacZ_pre);\n"
                           "const scalar pd1 = 1.0 / (1.0 + exp(-(PdA_post + g * (1.0 - PdZ_pre))));\n"
                           "const scalar pd0 = 1.0 / (1.0 + exp(-(PdA_post - g * PdZ_pre)));\n"
                           "addToPre((pd1 - pd0) * PdE_post);\n"
                           "g += Eta * PdE_post * PdZ_pre;\n")},
                param_vals={"Eta": float(self.rule_for(target_pop).jacobian_predict_eta)},
                var_vals={"g": connect_snippet.weight},
                pre_neuron_var_refs={"JacZ_pre": "JacZ", "PdZ_pre": "PdZ"},
                post_neuron_var_refs={"PdA_post": "PdA", "PdE_post": "PdE"})
        if getattr(conn, "jac_bk", False):
            return self._jac_bk_model(conn, compile_state)
        if getattr(conn, "is_jac_fb", False):
            compile_state.jac_fb_connections.append(conn)
            relay_pre = getattr(conn, "jac_relay_pre", False)
            gate_kind = self.rule_for(target_pop).jacobian_relay_gate if self.rule_for(target_pop).jacobian_relay else ""
            # timing of the NLMS step (read at step s+1, post values from the end of step s). From a source: Back(s) and
            # C(s-1) both carry L(s-2) = the source's JacCPrev. From a relay carrier (one hop more): Back(s) and C(s)
            # both carry L(s-2) = the carrier's JacLOld, so the error is Back - C with this step's NL and the gate of
            # step s (fix 2026-12-11: JacCPrev / JacLReg was one step off, exactly 0 with a pulsed L as in snake)
            relay_al = relay_pre and self.rule_for(target_pop).jacobian_relay and not self.rule_for(target_pop).jacobian_chain
            jch = getattr(conn, "jac_ch", 0)
            csfx = str(jch) if (jch and relay_pre) else ""   # a relay pre's channel carrier (a source: its one L)
            reg_pre = "JacLOld" + csfx if relay_al else ("JacLReg" if relay_pre else "JacCPrev")
            post_refs = ({"JacBack_post": "JacBack", "JacCPrev_post": "JacC", "JacNLPrev_post": "JacNL"} if relay_al
                         else {"JacBack_post": "JacBack", "JacCPrev_post": "JacCPrev", "JacNLPrev_post": "JacNLPrev"})
            if gate_kind:
                # one random gate per link per step, a hash of (pre, post, step, group pair): identical in the twin
                # groups (same links), nothing stored. JG(k): the gate of step n - k
                seed = (int.from_bytes(f"{conn.source().name}->{target_pop.name}".encode()[-4:].ljust(4, b"\0"), "little")
                        + 2654435761 * jch) % (2 ** 24)   # a param (exact in float): the groups share one model and merge

                def gate(var, k, salt=0):   # inline: var = the gate of step n - k (salt: an independent draw)
                    d = f"(-log({var}u))" if gate_kind == "exp" else f"(2.0 * {var}u)"
                    return (f"unsigned int {var}h = (id_pre * 73856093u) ^ (id_post * 19349663u) ^ "
                            f"(((unsigned int)rint(t / dt) - {int(k)}u) * 83492791u) ^ ((unsigned int)JSeed * 2654435761u)"
                            + (f" ^ {int(salt)}u" if salt else "") + ";\n"
                            f"{var}h = {var}h ^ ({var}h / 65536u); {var}h = {var}h * 2146121005u; "
                            f"{var}h = {var}h ^ ({var}h / 32768u); {var}h = {var}h * 2221713035u; "
                            f"{var}h = {var}h ^ ({var}h / 65536u);\n"
                            f"const scalar {var}u = ((scalar)({var}h / 256u) + 0.5) * (1.0 / 16777216.0);\n"
                            f"const scalar {var} = {d};\n")
            if getattr(conn, "jac_car", False) and gate_kind:   # gated carrier: plain gated sum, no normalisation
                return WeightUpdateModel(model={"params": [("JSeed", "scalar")], "vars": [("g", "scalar", VarAccess.READ_ONLY)],
                                                "pre_neuron_var_refs": [("PG_pre", "scalar")],
                                                "synapse_dynamics_code": gate("jg0", 0) + "addToPost(jg0 * PG_pre);\n"},
                                         param_vals={"JSeed": float(seed)}, var_vals={"g": 0.0}, pre_neuron_var_refs={"PG_pre": "JacL" + csfx})
            if conn.jac_norm and gate_kind:
                return WeightUpdateModel(model={"params": [("JSeed", "scalar")], "vars": [("g", "scalar", VarAccess.READ_ONLY)],
                                                "pre_neuron_var_refs": [("PG_pre", "scalar")],
                                                "synapse_dynamics_code": gate("jg0", 0) + "addToPost(jg0 * jg0 * PG_pre * PG_pre);\n"},
                                         param_vals={"JSeed": float(seed)}, var_vals={"g": 0.0}, pre_neuron_var_refs={"PG_pre": "JacL" + csfx})
            if gate_kind:
                return WeightUpdateModel(
                    model={"params": [("Eta", "scalar"), ("JSeed", "scalar")], "vars": [("g", "scalar")],
                           "pre_neuron_var_refs": [("PG_pre", "scalar"), ("JacCPrev_pre", "scalar")],
                           "post_neuron_var_refs": [("JacBack_post", "scalar"), ("JacCPrev_post", "scalar"),
                                                    ("JacNLPrev_post", "scalar")],
                           "synapse_dynamics_code": (
                               gate("jg0", 0) + ("const scalar jgr = 1.0;\n" if self.rule_for(target_pop).jacobian_relay_iv == "mean"   # both gate kinds: mean 1
                                                else gate("jgr", 1 if relay_al else 2, 0x5bd1e995 if self.rule_for(target_pop).jacobian_relay_iv else 0))
                               + "addToPost(jg0 * g * PG_pre);\n"
                               "g += Eta * (JacBack_post - JacCPrev_post) * jgr * JacCPrev_pre / (JacNLPrev_post + 1e-6);\n")},
                    param_vals={"Eta": float(self.rule_for(target_pop).jacobian_eta), "JSeed": float(seed)}, var_vals={"g": 0.0},
                    pre_neuron_var_refs={"PG_pre": "JacL" + csfx, "JacCPrev_pre": reg_pre}, post_neuron_var_refs=post_refs)
            if getattr(conn, "jac_car", False):   # jacobian_relay: the received carriers into ISynCar
                if self.rule_for(target_pop).jacobian_relay_pick:   # only the slot the neuron drew this step (g = slot)
                    return WeightUpdateModel(model={"vars": [("g", "scalar", VarAccess.READ_ONLY)],
                                                    "pre_neuron_var_refs": [("PG_pre", "scalar")],
                                                    "post_neuron_var_refs": [("Pick_post", "scalar")],
                                                    "synapse_dynamics_code":
                                                        "if (fabs(g - Pick_post) < 0.5) addToPost(PG_pre);"},
                                             var_vals={"g": connect_snippet.weight},
                                             pre_neuron_var_refs={"PG_pre": "JacL" + csfx},
                                             post_neuron_var_refs={"Pick_post": "JacPick"})
                if self._relay_signed(target_pop):   # signed relay: g = the link's fixed sign
                    return WeightUpdateModel(model={"vars": [("g", "scalar", VarAccess.READ_ONLY)],
                                                    "pre_neuron_var_refs": [("PG_pre", "scalar")],
                                                    "synapse_dynamics_code": "addToPost(g * PG_pre);"},
                                             var_vals={"g": connect_snippet.weight},
                                             pre_neuron_var_refs={"PG_pre": "JacL" + csfx})
                return WeightUpdateModel(model={"vars": [("g", "scalar", VarAccess.READ_ONLY)],
                                                "pre_neuron_var_refs": [("PG_pre", "scalar")],
                                                "synapse_dynamics_code": "addToPost(PG_pre);"},
                                         var_vals={"g": 0.0}, pre_neuron_var_refs={"PG_pre": "JacL" + csfx})
            if conn.jac_norm:   # the NLMS normaliser: sum of the linked sources' L^2 into ISynNL
                return WeightUpdateModel(model={"vars": [("g", "scalar", VarAccess.READ_ONLY)],
                                                "pre_neuron_var_refs": [("PG_pre", "scalar")],
                                                "synapse_dynamics_code": "addToPost(PG_pre * PG_pre);"},
                                         var_vals={"g": 0.0}, pre_neuron_var_refs={"PG_pre": "JacL" + csfx})
            # learned feedback link: C_j += B L_m (L one step late); NLMS on the first hop, both sides on the L of
            # two steps ago (JacBack_post, JacCPrev_post, JacNLPrev_post, JacCPrev_pre)
            r_in = self.rule_for(target_pop)
            if getattr(conn, "jac_ls", False):   # sitd: the plain carrier sum Ls = sum_m L_m into ISynLs
                return WeightUpdateModel(model={"vars": [("g", "scalar", VarAccess.READ_ONLY)],
                                                "pre_neuron_var_refs": [("PG_pre", "scalar")],
                                                "synapse_dynamics_code": "addToPost(PG_pre);"},
                                         var_vals={"g": 0.0}, pre_neuron_var_refs={"PG_pre": "JacL" + csfx})
            if r_in.jacobian_in_feat == "sitd":   # state decoder: per-neuron feature weights (neuron code learns them)
                nf = len(r_in.jacobian_in_taus) * r_in.jacobian_sit_k
                eff = "g + " + " + ".join(f"JacUf{f}_post * JacFs{f}_post" for f in range(nf))
                ln = bool(r_in.jacobian_local_norm)
                gup = ("JacPw += 0.0001 * (JacCPrev_pre * JacCPrev_pre - JacPw);\n"
                       "g += Eta * (JacBack_post - JacCPrev_post) * JacCPrev_pre / (JacPw + JacCPrev_pre * JacCPrev_pre + 1e-6);"
                       if ln else "g += Eta * (JacBack_post - JacCPrev_post) * JacCPrev_pre / (JacNLPrev_post + 1e-6);")
                return WeightUpdateModel(
                    model={"params": [("Eta", "scalar")], "vars": [("g", "scalar")] + ([("JacPw", "scalar")] if ln else []),
                           "pre_neuron_var_refs": [("PG_pre", "scalar"), ("JacCPrev_pre", "scalar")],
                           "post_neuron_var_refs": [("JacBack_post", "scalar"), ("JacCPrev_post", "scalar"),
                                                    ("JacNLPrev_post", "scalar")]
                                                   + [(f"{v}{f}_post", "scalar") for f in range(nf) for v in ("JacUf", "JacFs")],
                           "synapse_dynamics_code": (
                               f"addToPost(({eff}) * PG_pre);\n" + gup)},
                    param_vals={"Eta": float(r_in.jacobian_eta)}, var_vals={"g": 0.0, **({"JacPw": 1.0} if ln else {})},
                    pre_neuron_var_refs={"PG_pre": "JacL" + csfx, "JacCPrev_pre": reg_pre},
                    post_neuron_var_refs={**post_refs, **{f"{v}{f}_post": f"{v}{f}" for f in range(nf) for v in ("JacUf", "JacFs")}})
            if r_in.jacobian_in_feat:   # input-conditioned link (user 2026-12-20): weight g + sum_f U_f F_f
                nf = len(r_in.jacobian_in_taus) * (2 if r_in.jacobian_in_feat == "ei" else
                                                   r_in.jacobian_sit_k if r_in.jacobian_in_feat == "sit" else 1)
                eff = "g + " + " + ".join(f"U{f} * JacFs{f}_post" for f in range(nf))
                ln = bool(r_in.jacobian_local_norm)
                upd = "\n".join((f"U{f} += EtaU * jerr * JacFs{f}_post / (1.0 + JacFs{f}_post * JacFs{f}_post);" if ln else
                                  f"U{f} += EtaU * jerr * JacFs{f}_post / (JacFn_post + 1e-6);") for f in range(nf))
                return WeightUpdateModel(
                    model={"params": [("Eta", "scalar"), ("EtaU", "scalar")],
                           "vars": [("g", "scalar")] + [(f"U{f}", "scalar") for f in range(nf)] + ([("JacPw", "scalar")] if ln else []),
                           "pre_neuron_var_refs": [("PG_pre", "scalar"), ("JacCPrev_pre", "scalar")],
                           "post_neuron_var_refs": [("JacBack_post", "scalar"), ("JacCPrev_post", "scalar"),
                                                    ("JacNLPrev_post", "scalar"), ("JacFn_post", "scalar")]
                                                   + [(f"JacFs{f}_post", "scalar") for f in range(nf)],
                           "synapse_dynamics_code": (
                               f"addToPost(({eff}) * PG_pre);\n"
                               + ("JacPw += 0.0001 * (JacCPrev_pre * JacCPrev_pre - JacPw);\n"
                                  "const scalar jerr = (JacBack_post - JacCPrev_post) * JacCPrev_pre / (JacPw + JacCPrev_pre * JacCPrev_pre + 1e-6);\n" if ln else
                                  "const scalar jerr = (JacBack_post - JacCPrev_post) * JacCPrev_pre / (JacNLPrev_post + 1e-6);\n")
                               + "g += Eta * jerr;\n" + upd)},
                    param_vals={"Eta": float(r_in.jacobian_eta), "EtaU": float(r_in.jacobian_in_eta)},
                    var_vals={"g": 0.0, **{f"U{f}": 0.0 for f in range(nf)}, **({"JacPw": 1.0} if ln else {})},
                    pre_neuron_var_refs={"PG_pre": "JacL" + csfx, "JacCPrev_pre": reg_pre},
                    post_neuron_var_refs={**post_refs, "JacFn_post": "JacFn", **{f"JacFs{f}_post": f"JacFs{f}" for f in range(nf)}})
            if r_in.jacobian_local_norm:   # synapse-local normalisation: own carrier's running power
                return WeightUpdateModel(
                    model={"params": [("Eta", "scalar")], "vars": [("g", "scalar"), ("JacPw", "scalar")],
                           "pre_neuron_var_refs": [("PG_pre", "scalar"), ("JacCPrev_pre", "scalar")],
                           "post_neuron_var_refs": [("JacBack_post", "scalar"), ("JacCPrev_post", "scalar"),
                                                    ("JacNLPrev_post", "scalar")],
                           "synapse_dynamics_code": (
                               "addToPost(g * PG_pre);\n"
                               "JacPw += 0.0001 * (JacCPrev_pre * JacCPrev_pre - JacPw);\n"
                               "g += Eta * (JacBack_post - JacCPrev_post) * JacCPrev_pre / (JacPw + JacCPrev_pre * JacCPrev_pre + 1e-6);")},
                    param_vals={"Eta": float(r_in.jacobian_eta)}, var_vals={"g": 0.0, "JacPw": 1.0},
                    pre_neuron_var_refs={"PG_pre": "JacL" + csfx, "JacCPrev_pre": reg_pre}, post_neuron_var_refs=post_refs)
            return WeightUpdateModel(
                model={"params": [("Eta", "scalar")], "vars": [("g", "scalar")],
                       "pre_neuron_var_refs": [("PG_pre", "scalar"), ("JacCPrev_pre", "scalar")],
                       "post_neuron_var_refs": [("JacBack_post", "scalar"), ("JacCPrev_post", "scalar"),
                                                ("JacNLPrev_post", "scalar")],
                       "synapse_dynamics_code": (
                           "addToPost(g * PG_pre);\n"
                           "g += Eta * (JacBack_post - JacCPrev_post) * JacCPrev_pre / (JacNLPrev_post + 1e-6);")},
                param_vals={"Eta": float(self.rule_for(target_pop).jacobian_eta)}, var_vals={"g": 0.0},
                pre_neuron_var_refs={"PG_pre": "JacL" + csfx, "JacCPrev_pre": reg_pre}, post_neuron_var_refs=post_refs)
        if getattr(conn, "is_relay", False):   # shadow relay: one count per transmitting input, nothing learned
            compile_state.relay_connections.append(conn)
            return WeightUpdateModel(model={"vars": [("g", "scalar", VarAccess.READ_ONLY)],
                                            "pre_spike_syn_code": "addToPost(g);"},
                                     var_vals={"g": connect_snippet.weight})
        if isinstance(target_neuron, TeacherCode) and getattr(conn, "sd_eta", 0.0) > 0:
            # learned state decoder input (user 2026-12-22, toy tsel): dg = Eta (Imp_post x - Dec g), x the synapse's
            # own trace of the presynaptic spikes, Imp the residual returned through the decoder's channel synapses
            return WeightUpdateModel(
                model={"params": [("Eta", "scalar"), ("Dec", "scalar"), ("XDec", "scalar")],
                       "vars": [("g", "scalar"), ("Xp", "scalar")],
                       "post_neuron_var_refs": [("Imp_post", "scalar")],
                       "pre_spike_syn_code": "addToPost(g);\nXp += 1.0;",
                       "synapse_dynamics_code": "Xp *= XDec;\ng += Eta * (Imp_post * Xp - Dec * g);"},
                param_vals={"Eta": float(conn.sd_eta), "Dec": float(conn.sd_decay),
                            "XDec": float(np.exp(-1.0 / float(conn.sd_tau)))},
                var_vals={"g": connect_snippet.weight, "Xp": 0.0}, post_neuron_var_refs={"Imp_post": "Imp"})
        if isinstance(target_neuron, TeacherCode):   # the teacher code's inputs: static random weights
            return WeightUpdateModel(model={"vars": [("g", "scalar", VarAccess.READ_ONLY)],
                                            "pre_spike_syn_code": "addToPost(g);"},
                                     var_vals={"g": connect_snippet.weight})
        if getattr(conn, "is_tch", False):   # teacher synapse (user 2026-12-21): code unit -> output neuron, G = sum g Xtr
            compile_state.tch_connections.append(conn)   # into ISynTch; delta rule toward the neuron's own signal TchT
            return WeightUpdateModel(model={"vars": [("g", "scalar")], "params": [("Eta", "scalar")],
                                            "pre_neuron_var_refs": [("Xtr_pre", "scalar")],
                                            "post_neuron_var_refs": [("TchT_post", "scalar"), ("TchG_post", "scalar")],
                                            "synapse_dynamics_code": "addToPost(g * Xtr_pre);\n"
                                                                     "g += Eta * (TchT_post - TchG_post) * Xtr_pre;"},
                                     param_vals={"Eta": float(getattr(conn, "tch_eta", 1e-3))},
                                     var_vals={"g": 0.0}, pre_neuron_var_refs={"Xtr_pre": "Xtr"},
                                     post_neuron_var_refs={"TchT_post": "TchT", "TchG_post": "TchG"})
        if isinstance(target_neuron, BooleanUnit):
            # the inputs of a logic unit are static: fixed weights (1, 2, 4, ... = the unit's input bits), no learning
            return WeightUpdateModel(model={"vars": [("g", "scalar", VarAccess.READ_ONLY)],
                                            "pre_spike_syn_code": "addToPost(g);"},
                                     var_vals={"g": connect_snippet.weight})
        if conn.is_feedback:
            wum = conn_logic.build_feedback_wum(
                conn, connect_snippet, self, compile_state, target_pop, alpha)
        elif isinstance(target_neuron, (LeakyIntegrateFire, *_HIDDEN)):
            wum = conn_logic.build_hidden_wum(
                conn, connect_snippet, self, compile_state, target_neuron, alpha)
        elif target_neuron.readout is not None:
            wum = conn_logic.build_output_wum(
                conn, connect_snippet, self, compile_state, target_pop, alpha)
        else:
            raise NotImplementedError(
                f"E-prop compiler doesn't support connections targeting "
                f"{type(target_neuron).__name__} neurons")

        if getattr(conn, "is_threshold", False):
            compile_state.threshold_connections.append(conn)    # into the threshold integrator (ISynM)
        elif (self.inhibitory_channel and not conn.is_feedback and conn.exc_inh_sign == -1
                and isinstance(target_neuron, _HIDDEN)):
            compile_state.inhibitory_connections.append(conn)
        elif conn in self.plastic_inhibition and self.plastic_inhibition[conn].scaling > 0:
            compile_state.pi_scaled_connections.append(conn)
        compile_state.checkpoint_connection_vars.append((conn, "g"))
        # adaptive feedback connections have DeltaG; they are optimised only on request
        # (the original implementation never optimised them)
        readout_conn = (not conn.is_feedback and target_neuron.readout is not None)
        frozen = (not self.train_readout
                  or (self.train_readout == "value" and target_pop is not self.value_head))
        if readout_conn and frozen:
            pass                               # frozen readout: the readout weights keep their initial values
        elif conn in self.plastic_inhibition:
            pass                               # updated by its own local rule, not the optimiser
        elif getattr(wum, "frozen", False):
            pass                               # zero learning rate: a static synapse (freeze_zero_lr)
        elif getattr(wum, "optimiser_inside", False):
            self.fused_optimiser_connections.append(conn)   # event-driven rule: its updates apply the optimiser
        elif self._try_fuse_optimiser(conn, wum, readout_conn):
            self.fused_optimiser_connections.append(conn)   # the synapse dynamics apply the optimiser
        elif not conn.is_feedback or (self.optimise_feedback and not getattr(conn, "frozen_feedback", False) and
                                    "DeltaG" in [v[0] for v in wum.model["vars"]]):
            compile_state.weight_optimiser_connections.append(conn)
            if readout_conn or conn.is_feedback:
                compile_state.readout_optimiser_connections.add(conn)

        if self.independent_batch and self.full_batch_size > 1:
            names = [v[0] for v in wum.model.get("vars", [])]
            if "DeltaG" in names:       # plastic: one weight per batch member
                wum.model["vars"] = [(v[0], v[1], VarAccess.READ_WRITE) if v[0] == "g" else v
                                     for v in wum.model["vars"]]
        if getattr(conn, "jac_back", False):
            self._add_jac_back(conn, wum, compile_state)
        return wum

    def _try_fuse_optimiser(self, conn, wum, readout_conn) -> bool:
        """Fuse the optimiser into this hidden connection's synapse dynamics if that leaves the rule unchanged."""
        if not self.fuse_optimiser or conn.is_feedback or readout_conn or \
                (self.full_batch_size != 1 and not self.independent_batch):
            return False
        names = [v[0] for v in wum.model.get("vars", [])]
        if ("DeltaG" not in names or "DeltaGG" in names or "synapse_dynamics_code" not in wum.model
                or not wum.model["synapse_dynamics_code"].strip()):
            return False
        if conn in self.deep_r_conns or conn in self.plastic_inhibition or self.activity_rewiring is not None:
            return False
        # (Dale pruning / rewiring runs between episodes: with the fused update it sees the weight before the last
        # step's pending update, which is as valid a time to prune at as one step later)
        optimiser = self._population_optimisers.get(conn.target(), self._optimiser)
        if not fusable_optimiser(optimiser):
            return False
        fuse_optimiser_into(wum, optimiser)
        return True

    # ------------------------------------------------------------------
    # Neuron-model construction (split out of build_neuron_model)
    # ------------------------------------------------------------------

    def _build_output_neuron_model(self, pop, model_copy, compile_state):
        loss = compile_state.losses[pop]

        if isinstance(loss, SparseCategoricalCrossentropy):
            neuron_logic.add_softmax_output_var(model_copy, compile_state, pop)

        model_copy = pop.neuron.readout.add_readout_logic(
            model_copy, example_timesteps=self.example_timesteps, dt=self.dt)
        compile_state.add_neuron_readout_reset_vars(pop)

        model_copy.add_var("E", "scalar", 0.0)
        loss.add_to_neuron(model_copy, pop.shape, self.batch_size,
                           self.example_timesteps)

        if self.gamma_lambda is not None:
            neuron_logic.add_rl_output_head_code(model_copy, pop, self)
        else:
            neuron_logic.add_supervised_error_code(model_copy)

        if self.train_output_bias:
            neuron_logic.add_output_bias_training_code(model_copy, compile_state, pop)

    def _build_hidden_neuron_model(self, pop, model_copy, compile_state):
        neuron_logic.add_hidden_feedback_code(model_copy)
        if self.count_spikes and isinstance(pop.neuron, _HIDDEN):
            model_copy.add_var("SpkCount", "scalar", 0.0)
            model_copy.append_reset_code("SpkCount += 1.0;")

        if self.gamma_lambda is not None:
            any_backprop = any(r.backprop != 0 or r.event_credit != 0 or r.prop_back or r.relevance_rank
                               or r.relevance_pivot
                               for r in [self.hidden_rule, *self.population_rules.values()])
            neuron_logic.add_hidden_rl_input_refs(model_copy, backprop=any_backprop)
            if (self.tde_fixed is not None and pop.name not in self.tde_fixed_exclude          # the student: no TD error
                    and (self.tde_fixed_only is None or pop.name in self.tde_fixed_only)):
                model_copy.append_sim_code(f"TdE = {float(self.tde_fixed)!r};")
            if pop in getattr(self, "_tch_targets", ()):   # a teacher-taught output neuron: its signal becomes the
                neuron_logic.add_teacher_target(model_copy, self.tch_lambda, self.tch_signal, self.tch_direct, self.tch_direct_sign)   # teacher's G (before any PG reader)
            pop_rule = self.rule_for(pop)
            if any_backprop and pop_rule.back_centre is not None:
                neuron_logic.add_back_centre(model_copy, pop_rule.back_centre)
            if (pop_rule.noise is NoisePlacement.NODE
                    and isinstance(pop.neuron, _HIDDEN)):
                neuron_logic.enable_node_noise(model_copy)
            if pop_rule.noise_site == "soma":
                # LatchLIF: the same membrane line, and its reset-free drive Vd follows V's input, so the noise
                # reaches the latch as well
                if not isinstance(pop.neuron, (AdaptiveLeakyIntegrateFire, LatchLIF)):
                    raise NotImplementedError("noise_site 'soma' supports ALIF and LatchLIF hidden neurons only")
                unit = float(np.exp(pop_rule.log_syn_sigma))
                neuron_logic.add_soma_noise(model_copy, unit * pop_rule.soma_noise_gain,
                                            scaling=pop_rule.soma_noise_scaling, sigma_unit=unit,
                                            gain=pop_rule.soma_noise_gain, tau=pop_rule.soma_noise_tau, dt=self.dt,
                                            inhibitory_channel=self.inhibitory_channel)
            if (any(getattr(c(), "is_back", False) for c in pop.outgoing_connections)    # back-link source, or
                    or (pop_rule.back_link_eta > 0                                         # adaptive back-link target
                        and any(getattr(c(), "is_back", False) for c in pop.incoming_connections))):
                if not isinstance(pop.neuron, AdaptiveLeakyIntegrateFire):
                    raise NotImplementedError("back links: the source must be ALIF")
                neuron_logic.add_activity_deviation(model_copy)
            if (((pop_rule.spike_write != 0 and pop_rule.spike_write_score == "bern")
                 or (pop_rule.spike_back and pop_rule.spike_back_signal == "score") or pop_rule.jacobian or pop_rule.jacobian_source)
                    and (isinstance(pop.neuron, AdaptiveLeakyIntegrateFire)
                         or ((pop_rule.jacobian or pop_rule.jacobian_source) and isinstance(pop.neuron, LatchLIF)))):
                neuron_logic.add_bernoulli_score(model_copy)
            if pop_rule.jacobian or pop_rule.jacobian_source:
                if type(pop.neuron) not in _JAC_NEURONS:
                    raise NotImplementedError("jacobian supports ALIF, PlateauALIF and LatchLIF neurons only")
                relay_norm, relay_pick, relay_aligned = None, 0, False
                if pop_rule.jacobian and pop_rule.jacobian_relay and not pop_rule.jacobian_chain:   # the carrier: sum of the received / sqrt(count)
                    frm = getattr(self, "_jac_relay_from", {}).get(pop, [])
                    n_in = sum(min(int(pop_rule.jacobian), int(np.prod(f.shape))) for f in frm)
                    relay_norm = (1.0 if (pop_rule.jacobian_relay_pick or pop_rule.jacobian_relay_gate)
                                  else 1.0 / np.sqrt(max(n_in, 1)))
                    if pop_rule.jacobian_relay_mix > 0:   # mixed relay: r links per neuron, carrier = their mean
                        n_in = int(pop_rule.jacobian)
                        relay_norm = 1.0 if pop_rule.jacobian_relay_gate else 1.0 / max(n_in, 1)
                    relay_pick = n_in if pop_rule.jacobian_relay_pick else 0
                    rule_f = lambda f: self.rule_for(f) if type(f.neuron) in _JAC_NEURONS else None
                    relay_aligned = any(rule_f(f) is None or not rule_f(f).jacobian_source for f in frm)
                neuron_logic.add_jacobian(model_copy, source=pop_rule.jacobian_source,
                                          credit=pop_rule.jacobian_credit, signal=pop_rule.jacobian_source_signal,
                                          decay=pop_rule.jacobian_source_decay, relay_norm=relay_norm,
                                          source_gain=pop_rule.jacobian_source_gain,
                                          pooled=pop_rule.jacobian_source_pooled,
                                          chain_pub=pop in getattr(self, "_jac_chain_pub", set()),
                                          relay_pick=relay_pick,
                                          relay_clip=pop_rule.jacobian_relay_clip if relay_norm is not None else 0.0,
                                          relay_channels=(int(pop_rule.jacobian_relay_channels)
                                                          if relay_norm is not None else 1),
                                          relay_aligned=relay_aligned,
                                          credit_clip=(pop_rule.jacobian_credit_clip
                                                       if pop_rule.jacobian and not pop_rule.jacobian_source else 0.0),
                                          credit_norm=(pop_rule.jacobian_credit_norm
                                                       if pop_rule.jacobian and not pop_rule.jacobian_source else 0.0),
                                          hop_ext=getattr(self, "_jac_hop_ext", False))
                if pop_rule.jacobian_credit_scramble:   # control: a fixed random sign per neuron on its own credit
                    model_copy.append_sim_code("PG *= (((((unsigned int)id) * 2654435761u) / 65536u) % 2u == 1u) ? 1.0 : -1.0;")
                if pop in getattr(self, "_jac_pd_pops", set()):
                    neuron_logic.add_jacobian_predict(model_copy, pop_rule.jacobian_predict, pop_rule.jacobian_predict_tau,
                                                      pop_rule.jacobian_predict_eta, relay=relay_norm is not None,
                                                      task=pop_rule.jacobian_predict_task)
            if pop_rule.frustration_noise > 0 and isinstance(pop.neuron, _HIDDEN):
                neuron_logic.add_frustration_noise(model_copy, pop_rule.frustration_noise,
                                                   pop_rule.frustration_tau, self.dt)
            if pop_rule.explore_noise > 0:
                if not isinstance(pop.neuron, AdaptiveLeakyIntegrateFire):
                    raise NotImplementedError("explore_noise supports ALIF hidden neurons only")
                neuron_logic.add_explore_noise(model_copy, pop_rule.explore_noise)
        if self.inhibitory_reversal is not None and isinstance(pop.neuron, _HIDDEN):
            neuron_logic.add_inhibitory_reversal(model_copy, self.inhibitory_reversal)
        elif self.inhibitory_channel and isinstance(pop.neuron, _HIDDEN):
            neuron_logic.add_inhibitory_channel(model_copy)
        if self.gamma_lambda is not None and isinstance(pop.neuron, _HIDDEN):
            local = self.rule_for(pop).local
            if local is not None and local.decorr != 0:
                neuron_logic.add_decorr_tracking(model_copy, local.decorr_tau, self.dt)
            if local is not None and local.cancel != 0:
                neuron_logic.add_cancel_tracking(model_copy, local.cancel_tau, self.dt)
        ip = self.population_ip[pop] if pop in self.population_ip else self.intrinsic_plasticity
        if ip is not None and isinstance(pop.neuron, _HIDDEN):
            if type(pop.neuron) not in (AdaptiveLeakyIntegrateFire, DualWeightLIF, LatchLIF):
                raise NotImplementedError("intrinsic_plasticity supports the plain ALIF and the dual-weight LIF only")
            neuron_logic.add_intrinsic_plasticity(model_copy, **ip)
        if pop in self.inhibition_scaling and isinstance(pop.neuron, _HIDDEN):
            tau, warmup = self.inhibition_scaling[pop]
            neuron_logic.add_inhibition_tracking(model_copy, tau, warmup, self.dt,
                                                 reversal=self.inhibitory_channel)

        if not isinstance(pop.neuron, (*_HIDDEN, LeakyIntegrateFire)):
            raise NotImplementedError(f"E-prop compiler doesn't support "
                                      f"{type(pop.neuron).__name__} neurons")

        if not pop.neuron.integrate_during_refrac:
            logger.warning("E-prop learning works best with (A)LIF "
                           "neurons which continue to integrate "
                           "during their refractory period")
        if not pop.neuron.relative_reset:
            logger.warning("E-prop learning works best with (A)LIF "
                           "neurons with a relative reset mechanism")

        compile_state.tau_mem = pop.neuron.tau_mem
        if isinstance(pop.neuron, AdaptiveLeakyIntegrateFire):
            compile_state.tau_adapt = pop.neuron.tau_adapt
        if (self.gamma_lambda is not None and self.rule_for(pop).local is not None
                and self.rule_for(pop).local.learned_reward != 0):
            neuron_logic.add_reward_input(model_copy)
        if self.gamma_lambda is not None and (self.rule_for(pop).credit != 0 or self.rule_for(pop).link_eta != 0):
            rule = self.rule_for(pop)   # the credit trace (CreditH, CreditY) serves both the credit term and links
            if not isinstance(pop.neuron, AdaptiveLeakyIntegrateFire):
                raise NotImplementedError("the learned learning signal (credit) supports ALIF hidden neurons only")
            neuron_logic.add_credit(model_copy, rule.credit_lambda if rule.credit_lambda is not None
                                    else self.td_lambda)
        if self.gamma_lambda is not None and self.rule_for(pop).relevance:
            rule = self.rule_for(pop)
            if not isinstance(pop.neuron, AdaptiveLeakyIntegrateFire):
                raise NotImplementedError("the relevance gate supports ALIF hidden neurons only")
            lam = (rule.relevance_lambda if rule.relevance_lambda is not None
                   else rule.trace_lambda if rule.trace_lambda is not None else self.td_lambda)
            neuron_logic.add_relevance(model_copy, lam, stats_rate=rule.relevance_stats_rate,
                                       null_rate=rule.relevance_null_rate, k=rule.relevance_k,
                                       power=rule.relevance_power, floor=rule.relevance_floor,
                                       # relevance_eta 0 (nothing learned, no evidence): the gate stays at 1
                                       # (ungated) - an endless warm-up; the connections and statistics are kept
                                       warmup=rule.relevance_warmup if rule.relevance_eta > 0 else 1e30,
                                       # no relevance connections: no gate state at all, RelGate fixed at 1
                                       active=pop in getattr(self, "_relevance_fanin", {}),
                                       signal=rule.relevance_signal)
        if self.gamma_lambda is not None and self.rule_for(pop).relevance_prop:
            rule = self.rule_for(pop)   # propagated relevance: slow RMS of the received hop signal
            neuron_logic.add_relevance_prop(model_copy, rule.relevance_prop_decay, rule.relevance_prop_scale,
                                            rule.relevance_prop_max,
                                            learn=((rule.relevance_prop_half, rule.relevance_prop_power)
                                                   if rule.relevance_prop_learn else None))
        if self.gamma_lambda is not None and (self.rule_for(pop).relevance_pivot
                                              or self.rule_for(pop).relevance_pivot_source):
            rule = self.rule_for(pop)   # pivotal-spike relevance (the motor pools: the source, R 1)
            if not isinstance(pop.neuron, AdaptiveLeakyIntegrateFire):
                raise NotImplementedError("relevance_pivot supports ALIF neurons only")
            neuron_logic.add_relevance_pivot(model_copy, rule.relevance_pivot_decay, source=rule.relevance_pivot_source,
                                             learn_half=rule.relevance_pivot_half if rule.relevance_pivot_learn else None,
                                             pot=rule.relevance_pivot_mode == "pot",
                                             shadow=rule.relevance_pivot_channel == "shadow")
        if self.gamma_lambda is not None and (self.rule_for(pop).relevance_rank
                                              or self.rule_for(pop).relevance_rank_source):
            rule = self.rule_for(pop)   # local ranking relevance (the motor pools: the source, R~ 1)
            if not isinstance(pop.neuron, AdaptiveLeakyIntegrateFire):
                raise NotImplementedError("relevance_rank supports ALIF neurons only")
            neuron_logic.add_relevance_rank(model_copy, rule.relevance_rank_decay, rule.relevance_rank_k,
                                            source=rule.relevance_rank_source)
        if self.gamma_lambda is not None and (self.rule_for(pop).pool_noise or self.rule_for(pop).jacobian_source_pooled):
            if self.rule_for(pop).jacobian_source_pooled and not any(getattr(c(), "is_pool", False)
                                                                      for c in pop.incoming_connections):
                raise ValueError("jacobian_source_pooled needs the pool relay (headless pool_credit)")
            neuron_logic.add_pool_noise(model_copy)
        if self.gamma_lambda is not None and self.rule_for(pop).route != 0:
            rule = self.rule_for(pop)
            if not isinstance(pop.neuron, AdaptiveLeakyIntegrateFire):
                raise NotImplementedError("routed credit (route) supports ALIF hidden neurons only")
            neuron_logic.add_route(model_copy, rule.trace_lambda if rule.trace_lambda is not None else self.td_lambda,
                                   prior=rule.route_prior, stats_rate=rule.route_stats_rate,
                                   in_decay=rule.route_in_decay, recursive=rule.route_recursive,
                                   own_scale=1.0 / float(np.exp(rule.log_syn_sigma)),
                                   score_decay=rule.route_score_decay, link_signal=rule.route_link_signal,
                                   msg_base=("ISynPool" if rule.pool_noise       # motor pools: the pool's noise
                                             else "Noise1" if rule.route_msg_own else "0.0"),
                                   gate=rule.route_gate, gate_decay=rule.route_gate_decay, trust=rule.route_trust)
        if self.gamma_lambda is not None and self.rule_for(pop).uses_shadow:
            rule = self.rule_for(pop)
            if type(pop.neuron) is not AdaptiveLeakyIntegrateFire:
                raise NotImplementedError("the shadow supports the plain ALIF neuron only")
            if self.inhibitory_reversal is not None:
                raise NotImplementedError("the shadow does not support inhibition through a reversal potential")
            neuron_logic.add_shadow(model_copy,
                                    relay_sigma=(float(np.exp(rule.log_syn_sigma))
                                                 if rule.noise_site == "synapse" else None),
                                    refrac=pop.neuron.tau_refrac is not None,
                                    integrate_during_refrac=pop.neuron.integrate_during_refrac,
                                    relative_reset=pop.neuron.relative_reset,
                                    inhibitory_channel=self.inhibitory_channel,
                                    intrinsic_plasticity=self.intrinsic_plasticity is not None,
                                    pool_bias=bool(getattr(pop, "pool_bias", False)),
                                    align_rate=rule.shadow_align_rate, align_tau=rule.shadow_align_tau, dt=self.dt)
        if getattr(pop, "pool_bias", False):   # headless pool homeostasis: a current on the final integration line,
            neuron_logic.add_pool_bias(model_copy)   # after every other edit of its input, before the neuron-type rewrites
        if isinstance(pop.neuron, BlackBoxALIF):   # last: it rewrites the final integration line
            neuron_logic.apply_black_box(model_copy, pop.neuron.coefficients(pop, self.dt))
        elif isinstance(pop.neuron, ResonatorALIF):
            neuron_logic.apply_resonator(model_copy, *pop.neuron.rotation(self.dt))
        elif isinstance(pop.neuron, PlateauALIF):
            pl = pop.neuron.plateau
            neuron_logic.apply_plateau(model_copy, pl["g"], pl["theta_p"], pl["s"], pl["tau_p"], pl["gain"],
                                       slope=bool(getattr(self.rule_for(pop) if self.gamma_lambda is not None else None,
                                                          "jacobian_latch_learn", False)))
        if isinstance(pop.neuron, DualWeightLIF):   # last: every edit above wrote the ALIF threshold Vthresh + Beta A
            neuron_logic.retarget_dual_threshold(model_copy)
        elif isinstance(pop.neuron, LatchLIF):
            neuron_logic.retarget_latch_threshold(model_copy)
            if pop.neuron.learn and self.gamma_lambda is not None:
                if pop.neuron.tau_refrac is None:
                    raise NotImplementedError("latch kappa learning: needs a refractory period (RefracTime)")
                neuron_logic.add_latch_kappa_learning(model_copy, pop.neuron.learn)

    def readout_kappa(self):
        """Membrane decay of the readout heads (the policy head's; the value head's if there is none), or None.
        It filters the eligibility for learning signals that arrive through the leaky readout (F_kappa in e-prop)."""
        heads = list(self.policy_heads or {}) + ([self.value_head] if self.value_head is not None else [])
        taus = [getattr(p.neuron, "tau_mem", None) for p in heads]
        taus = [float(t) for t in taus if t is not None and is_value_constant(t)]
        if not taus:
            return None
        if len(set(taus)) > 1:
            logger.warning(f"readout heads with different time constants {sorted(set(taus))}: "
                           f"the eligibility filter uses the first ({taus[0]} ms)")
        return float(np.exp(-self.dt / taus[0]))

    def rule_for(self, pop):
        """The hidden rule of the synapses targeting `pop`: its own rule if given in population_rules, else the
        global rule (split by EpropScope if that is set)."""
        if pop in self.population_rules:
            return self.population_rules[pop]
        return rule_for_population(self.hidden_rule, pop, self.policy_heads, self.value_head)

    # ------------------------------------------------------------------
    # Network assembly
    # ------------------------------------------------------------------

    def create_compiled_network(self, genn_model, neuron_populations: dict,
                                connection_populations: dict,
                                compile_state: CompileState) -> CompiledTrainingNetwork:
        genn_model.fuse_postsynaptic_models = True
        genn_model.fuse_pre_post_weight_update_models = self.fuse_weight_updates
        if self.model_extension is not None:      # raw GeNN populations / synapses next to the network, before the build
            self.model_extension(genn_model, neuron_populations, connection_populations)
        # 16-bit postsynaptic indices for sparse connectivity where the target has < 65536 neurons (GeNN falls
        # back to 32 bits otherwise): half the index traffic of every per-synapse kernel, same results
        if self.narrow_sparse_ind:     # (the populations exist already: set it on each group, before the build)
            for genn_pop in genn_model.synapse_populations.values():
                if genn_pop.matrix_type & SynapseMatrixConnectivity.SPARSE:
                    genn_pop.narrow_sparse_ind_enabled = True
        if self.independent_batch and self.full_batch_size > 1:
            # per-copy (duplicated) variables with explicit initial values need one row per batch member; every
            # copy starts from the same values (same weights; the copies differ in their noise and their inputs)
            for genn_pop in list(genn_model.synapse_populations.values()) + \
                    list(genn_model.neuron_populations.values()):
                for var in genn_pop.vars.values():
                    iv = getattr(var, "init_values", None)
                    if getattr(var, "init_required", False) and isinstance(iv, np.ndarray) and iv.ndim == 1:
                        access = dict((v.name, v.access) for v in genn_pop.wu_initialiser.snippet.get_vars()) \
                            if hasattr(genn_pop, "wu_initialiser") else {}
                        if access.get(var.name, VarAccess.READ_WRITE) != VarAccess.READ_ONLY:
                            var.init_values = np.tile(iv, (self.full_batch_size, 1))
        if self.spike_threads:
            # spike delivery with PRESYNAPTIC parallelism: each spiking presynaptic neuron gets spike_threads
            # threads for its row. At low firing rates and many small groups (deep stacks) this does work only for
            # the rows that spiked, instead of GeNN's default (a block per group looping over its spikes); same
            # results up to the order of the floating-point additions into the postsynaptic input
            from pygenn import ParallelismHint
            for genn_pop in genn_model.synapse_populations.values():
                if genn_pop.matrix_type & SynapseMatrixConnectivity.SPARSE:
                    genn_pop.parallelism_hint = ParallelismHint.PRESYNAPTIC
                    # event-driven groups do their catch-up per delivered spike: a full warp per spiking row
                    event_group = "EvArc" in genn_pop.extra_global_params
                    genn_pop.num_threads_per_spike = int(self.event_spike_threads if event_group
                                                         else self.spike_threads)

        self._wire_feedback_targets(connection_populations, compile_state)

        optimiser_custom_updates = []
        readout_custom_updates = []          # stays empty without a readout_optimiser
        population_custom_updates = {}       # id(optimiser) -> (optimiser, custom updates) for population_optimisers
        deep_r_record_rewirings_ccus = []
        split_custom_updates = {}
        dale_rewiring_required = self._add_weight_optimisers(
            genn_model, connection_populations, compile_state, optimiser_custom_updates,
            readout_custom_updates, deep_r_record_rewirings_ccus, population_custom_updates,
            split_custom_updates)
        split_updates = [u for _, ups in split_custom_updates.values() for u in ups]
        population_updates = [u for _, ups in population_custom_updates.values() for u in ups]

        self._add_bias_optimisers(genn_model, neuron_populations, compile_state,
                                  optimiser_custom_updates, readout_custom_updates)
        if self.gamma_lambda is not None:
            self._add_relevance_rewiring(genn_model, neuron_populations, connection_populations)

        for p, o, s in compile_state.softmax_populations:
            genn_pop = neuron_populations[p]
            self.add_softmax_custom_updates(genn_model, genn_pop, o, s)

        compile_state.create_reset_custom_updates(self, genn_model, neuron_populations)
        if self.episodic:
            self._add_trace_reset(genn_model, connection_populations)
        self._add_move_latch(genn_model, connection_populations)

        base_train_callbacks, base_validate_callbacks = self._build_callbacks(
            compile_state, optimiser_custom_updates + readout_custom_updates + population_updates,
            deep_r_record_rewirings_ccus, dale_rewiring_required)
        if split_updates:
            if self.full_batch_size > 1 and not self.independent_batch:
                base_train_callbacks.append(CustomUpdateOnBatchEnd("GradientBatchReduceG"))
            base_train_callbacks.append(CustomUpdateOnBatchEnd("GradientLearnG"))

        optimisers = []
        if len(optimiser_custom_updates) > 0:
            optimisers.append((self._optimiser, optimiser_custom_updates))
        if len(readout_custom_updates) > 0:
            optimisers.append((self._readout_optimiser, readout_custom_updates))
        optimisers += [(o, ups) for o, ups in population_custom_updates.values() if ups]
        optimisers += [(o, ups) for o, ups in split_custom_updates.values() if ups]

        return CompiledTrainingNetwork(
            genn_model, neuron_populations, connection_populations,
            self.communicator, compile_state.losses,
            self.example_timesteps, base_train_callbacks,
            base_validate_callbacks, optimisers,
            compile_state.checkpoint_connection_vars,
            compile_state.checkpoint_population_vars, self.reset_time_between_batches)

    def _wire_feedback_targets(self, connection_populations, compile_state):
        """Point each feedback-carrying connection's pre/post target var at
        the correct ISyn* input on the receiving neuron.
        """
        for c in compile_state.feedback_connections:
            connection_populations[c].pre_target_var = "ISynFeedback"
        for c in compile_state.inhibitory_connections:
            connection_populations[c].post_target_var = "ISynInh"
        for c in compile_state.threshold_connections:
            connection_populations[c].post_target_var = "ISynM"
        for c in getattr(compile_state, "relay_connections", []):
            connection_populations[c].post_target_var = "ISynCount"
        for c in getattr(compile_state, "credit_connections", []):
            connection_populations[c].post_target_var = "ISynCredit"
        for c in getattr(compile_state, "sit_connections", []):
            connection_populations[c].post_target_var = f"ISynSit{c.sit_channel}"
        for c in getattr(compile_state, "sitd_connections", []):
            connection_populations[c].pre_target_var = "ISynImp"
        for c in getattr(compile_state, "tch_connections", []):
            connection_populations[c].post_target_var = "ISynTch"
        for c in getattr(compile_state, "relevance_connections", []):
            connection_populations[c].post_target_var = "ISynRel"
        for c in getattr(compile_state, "rank_connections", []):
            connection_populations[c].post_target_var = "ISynRank"
        for c in getattr(compile_state, "pivot_shadow_connections", []):
            connection_populations[c].pre_target_var = "ISynRp"
        for c in getattr(compile_state, "jac_fb_connections", []):
            connection_populations[c].post_target_var = ("ISynCar" + (str(c.jac_ch) if getattr(c, "jac_ch", 0) else "")
                                                         if getattr(c, "jac_car", False)
                                                         else "ISynNL" if c.jac_norm
                                                         else "ISynLs" if getattr(c, "jac_ls", False) else "ISynC")
        for c in getattr(compile_state, "jac_pd_connections", []):
            connection_populations[c].post_target_var = "ISynPd"
            connection_populations[c].pre_target_var = "ISynPdB"
        for c in getattr(compile_state, "jac_pt_connections", []):
            connection_populations[c].post_target_var = "ISynPt"
        for c in getattr(compile_state, "relevance_placebo_connections", []):
            connection_populations[c].post_target_var = "ISynRelP"
        for c in getattr(compile_state, "reward_connections", []):
            connection_populations[c].post_target_var = "ISynReward"
        for c in getattr(compile_state, "signal_connections", []):
            connection_populations[c].post_target_var = "ISynCredit"
        for c in getattr(compile_state, "back_link_connections", []):
            connection_populations[c].post_target_var = "ISynBack"
        for c in getattr(compile_state, "route_connections", []):
            connection_populations[c].post_target_var = "ISynRoute"
        for c in getattr(compile_state, "pool_connections", []):
            connection_populations[c].post_target_var = "ISynPool"
        for c in compile_state.pi_scaled_connections:
            connection_populations[c].post_target_var = "ISynPI"

        if self.gamma_lambda is None:
            return

        target_map = [
            (compile_state.sigma_eps_connections, "post_target_var", "ISynSigmaEps"),
            (compile_state.sigma_eps_connections, "pre_target_var", "ISynPertEps"),
            (compile_state.tde_transport_connections, "pre_target_var", "ISynTdE"),
            (compile_state.policy_feedback_connections, "pre_target_var", "ISynPolicyReward"),
            (compile_state.pert_eps_transport_connections, "pre_target_var", "ISynPertEps"),
            (compile_state.policy_feedback_connections, "pre_target_var", "ISynPolicyGradient"),
            (compile_state.policy_regularisation_connections, "pre_target_var", "ISynPolicyRegularisation"),
            (compile_state.value_feedback_connections, "pre_target_var", "ISynValueError"),
            (compile_state.value_regularisation_connections, "pre_target_var", "ISynValueRegularisation"),
            (compile_state.backprop_connections, "pre_target_var", "ISynBack"),
        ]
        for conns, attr, target_var in target_map:
            for c in conns:
                setattr(connection_populations[c], attr, target_var)
        # last: a forward connection carrying the Jacobian's backward scalar is also on the sigma_eps list, whose
        # presynaptic target would otherwise win (its rule sends nothing back: _add_jac_back checks for addToPre)
        for c in getattr(compile_state, "jac_back_connections", []):
            connection_populations[c].pre_target_var = "ISynJ"
        for c in getattr(compile_state, "jac_bk_connections", []):
            connection_populations[c].post_target_var = "ISynJ"

    def _add_weight_optimisers(self, genn_model, connection_populations, compile_state,
                               optimiser_custom_updates, readout_custom_updates,
                               deep_r_record_rewirings_ccus, population_custom_updates=None,
                               split_custom_updates=None):
        """Add Deep-R / Dale rewiring infrastructure and an optimiser custom
        update for every weight that needs one. Returns whether Dale
        rewiring was used anywhere.
        """
        dale_rewiring_required = False
        for i, c in enumerate(compile_state.weight_optimiser_connections):
            genn_pop = connection_populations[c]
            dale_sign = c.exc_inh_sign
            delta_g_var_ref = create_wu_var_ref(genn_pop, "DeltaG")
            weight_var_ref = create_wu_var_ref(genn_pop, "g")

            if (self.activity_rewiring is not None and "CoAct" in genn_pop.vars
                    and genn_pop.matrix_type & SynapseMatrixConnectivity.SPARSE):
                self._refuse_rewiring_into_dual(c, "activity rewiring")
                add_activity_rewiring(genn_pop, genn_model, self, dale_sign, weight_var_ref,
                                      max_add=int(self.activity_rewiring.get("max_add", 8)),
                                      headroom=float(self.activity_rewiring.get("headroom", 1.5)),
                                      norm_stat_ref=(create_wu_var_ref(genn_pop, "XiSq")
                                                     if "XiSq" in genn_pop.vars else None))

            if c in self.deep_r_conns:
                self._refuse_rewiring_into_dual(c, "Deep-R")
                deep_r_2_ccu = add_deep_r(genn_pop, genn_model,
                                          self, self.deep_r_l1_strength,
                                          delta_g_var_ref, weight_var_ref)
                if c in self.deep_r_record_rewirings:
                    deep_r_record_rewirings_ccus.append(
                        (deep_r_2_ccu, self.deep_r_record_rewirings[c]))

            dale_rewiring_required |= self._add_dale(c, genn_pop, genn_model, weight_var_ref)

            readout = (self._readout_optimiser is not None
                       and c in compile_state.readout_optimiser_connections)
            own = (not readout and c not in compile_state.readout_optimiser_connections
                   and c.target() in self._population_optimisers)
            if readout:
                optimiser, updates = self._readout_optimiser, readout_custom_updates
            elif own:
                optimiser = self._population_optimisers[c.target()]
                updates = population_custom_updates.setdefault(id(optimiser), (optimiser, []))[1]
            else:
                optimiser, updates = self._optimiser, optimiser_custom_updates
            updates.append(self._create_optimiser_custom_update(
                f"Weight{i}", weight_var_ref, delta_g_var_ref, genn_model, True, optimiser))
            if "DeltaGG" in genn_pop.vars and split_custom_updates is not None:
                # split_optimiser: the gradient-score terms get their own copy of the optimiser (own moments) on
                # the same weight, in their own update group (no two updates of one weight in one kernel)
                o2, ups2 = split_custom_updates.setdefault(id(optimiser), (deepcopy(optimiser), []))
                ups2.append(self._create_optimiser_custom_update(
                    f"WeightG{i}", weight_var_ref, create_wu_var_ref(genn_pop, "DeltaGG"), genn_model, True, o2,
                    group="GradientLearnG"))

        # connections whose optimiser runs inside their synapse dynamics (fused or event-driven) get the same Dale
        # pruning / rewiring (it runs between episodes; the event rule's state of an added synapse starts at zero,
        # which contributes nothing until its next update, and its optimiser records its initial weight then)
        for c in self.fused_optimiser_connections:
            genn_pop = connection_populations[c]
            dale_rewiring_required |= self._add_dale(c, genn_pop, genn_model, create_wu_var_ref(genn_pop, "g"))
        return dale_rewiring_required

    _SPECIAL_CONNS = ("is_relay", "is_credit", "is_reward", "is_signal", "is_route", "is_pool", "is_back",
                      "is_relevance", "is_relevance_placebo", "is_rank", "is_threshold", "is_pivot_shadow",
                      "is_jac_fb", "is_jac_pd", "is_jac_pt", "is_sit", "is_tch", "is_tch_in")

    def _add_relevance_rewiring(self, genn_model, neuron_populations, connection_populations):
        """rule.relevance_rewire ("servants"): a "RelRewire" custom connectivity update on every sparse connection
        from a population with relevance_rewire into a relevance_pivot population. Per presynaptic row (the sender's
        own outgoing synapses), with probability P: remove the synapse onto the target with the lowest RpR and add one
        onto a random target the row does not reach yet (up to 8 draws), weight Sign x Init x the row's mean |g|."""
        from pygenn import SynapseMatrixConnectivity, create_var_ref, create_wu_var_ref
        from ...utils.model import CustomConnectivityUpdateModel
        for c, genn_pop in connection_populations.items():
            if self.rule_for(c.source()) is None or not self.rule_for(c.source()).relevance_rewire:
                continue
            if c.is_feedback or any(getattr(c, a, False) for a in self._SPECIAL_CONNS):
                continue
            tgt = c.target()
            if not self.rule_for(tgt).relevance_pivot or "RpR" not in neuron_populations[tgt].vars:
                continue
            if not genn_pop.matrix_type & SynapseMatrixConnectivity.SPARSE:
                print(f"[relevance_rewire] {c.name}: not sparse, skipped")
                continue
            self._refuse_rewiring_into_dual(c, "relevance rewiring")
            rule = self.rule_for(c.source())
            model = CustomConnectivityUpdateModel(
                {"params": [("P", "scalar"), ("Init", "scalar"), ("Sign", "scalar"), ("Rand", "scalar")],
                 "var_refs": [("g", "scalar")],
                 "post_var_refs": [("Rp", "scalar")],
                 "row_update_code": """
    if (gennrand_uniform() < P) {
        scalar minR = 1000.0;
        scalar sumG = 0.0;
        unsigned int nSyn = 0;
        unsigned int tgt = 0;
        bool found = false;
        for_each_synapse {
            sumG += fabs(g);
            nSyn++;
            const scalar key = (Rand > 0.5) ? gennrand_uniform() : Rp;
            if (key < minR) { minR = key; tgt = id_post; found = true; }
        }
        if (found) {
            unsigned int nt = 0;
            bool ok = false;
            for (int k = 0; k < 8 && !ok; k++) {
                nt = (unsigned int)(gennrand_uniform() * (scalar)num_post) % num_post;
                ok = true;
                for_each_synapse {
                    if (id_post == nt) { ok = false; }
                }
            }
            if (ok) {
                bool done = false;
                for_each_synapse {
                    if (!done && id_post == tgt) { remove_synapse(); done = true; }
                }
                const scalar s = (Sign != 0.0) ? Sign : ((sumG > 0.0) ? 1.0 : 1.0);
                add_synapse(nt, s * Init * sumG / (scalar)nSyn);
            }
        }
    }
    """},
                param_vals={"P": float(rule.relevance_rewire_p), "Init": float(rule.relevance_rewire_init),
                            "Sign": float(c.exc_inh_sign or 0),
                            "Rand": 1.0 if rule.relevance_rewire_random else 0.0},
                var_refs={"g": create_wu_var_ref(genn_pop, "g")},
                post_var_refs={"Rp": create_var_ref(neuron_populations[tgt], "RpR")})
            self.add_custom_connectivity_update(genn_model, model, genn_pop, "RelRewire", "RelRewire_" + genn_pop.name)
            print(f"[relevance_rewire] {c.name}")

    @staticmethod
    def _refuse_rewiring_into_dual(c, what):
        """Connections into a DualWeightLIF population come in pairs (a voltage synapse and its threshold twin on the
        same pre / post pair); rewiring moves one synapse of a pair without the other, so it is not allowed there."""
        if isinstance(c.target().neuron, DualWeightLIF):
            raise NotImplementedError(f"{c.name}: {what} is not supported for connections into a DualWeightLIF "
                                      "population (it would separate voltage synapses from their threshold twins)")

    def _add_dale(self, c, genn_pop, genn_model, weight_var_ref) -> bool:
        """Dale pruning / rewiring for connection c if it has a sign to keep; returns whether it was added."""
        dale_sign = c.exc_inh_sign
        if dale_sign is None or not (self.dale_connections is None or c in self.dale_connections):
            return False
        self._refuse_rewiring_into_dual(c, "Dale rewiring")
        geometry = None
        con = c.connectivity
        if (self.dale_local_rewiring and getattr(con, "pre_ind", None) is not None
                and type(con).__name__ == "ToroidalGaussian2D"):
            geometry = local_rewiring_geometry(c.source().shape, c.target().shape, con.pre_ind, con.post_ind)
        add_dale_rewiring(synapse_group=genn_pop, genn_model=genn_model, compiler=self,
                          l1_strength=self.dale_rewiring_l1_strength, sign=dale_sign,
                          weight_var_ref=weight_var_ref, geometry=geometry)
        return True

    # the lambda-traces that carry credit over time (hidden rule and readout); short filters such as ZFilter,
    # epsilonA, NoiseTrace and eFiltered follow the neuron's own state and are not reset
    TRACE_RESET_VARS = ("RLRouteTrace", "RLTrace", "RLAcc", "RLHeld", "RLValueTrace", "RLBackTrace", "RLEventBackTrace", "RLNoiseTrace", "RLNoisePtrace", "RLNoiseGtrace", "RLHebbTrace", "RLContrTrace",
                        "ReviveTrace", "DiagGtrace", "DiagG1trace", "PartPtrace", "PartGtrace")

    def _add_trace_reset(self, genn_model, connection_populations):
        for i, genn_pop in enumerate(connection_populations.values()):
            names = [n for n in self.TRACE_RESET_VARS if n in genn_pop.vars]
            if names:
                model = create_reset_custom_update([(n, "scalar", 0.0) for n in names],
                                                   lambda name, g=genn_pop: create_wu_var_ref(g, name))
                self.add_custom_update(genn_model, model, "TraceReset", f"CUTraceReset{i}")

    def _add_move_latch(self, genn_model, connection_populations):
        """eprop_window (per-move TD(0)): the "MoveLatch" custom update the host runs at each decision -
        RLHeld = RLAcc (the move's summed eligibility), then RLAcc = 0."""
        for i, genn_pop in enumerate(connection_populations.values()):
            if "RLAcc" in genn_pop.vars and "RLHeld" in genn_pop.vars:
                model = create_reset_custom_update([("RLHeld", "scalar", "RLAcc"), ("RLAcc", "scalar", 0.0)],
                                                   lambda name, g=genn_pop: create_wu_var_ref(g, name))
                self.add_custom_update(genn_model, model, "MoveLatch", f"CUMoveLatch{i}")

    def _add_bias_optimisers(self, genn_model, neuron_populations, compile_state,
                             optimiser_custom_updates, readout_custom_updates):
        # only the output populations have trainable biases
        readout = self._readout_optimiser is not None
        for i, p in enumerate(compile_state.bias_optimiser_populations):
            genn_pop = neuron_populations[p]
            (readout_custom_updates if readout else optimiser_custom_updates).append(
                self._create_optimiser_custom_update(
                    f"Bias{i}", create_var_ref(genn_pop, "Bias"),
                    create_var_ref(genn_pop, "DeltaBias"),
                    genn_model, False,
                    self._readout_optimiser if readout else self._optimiser))

    def _build_callbacks(self, compile_state, optimiser_custom_updates,
                         deep_r_record_rewirings_ccus, dale_rewiring_required):
        train_callbacks = []
        validate_callbacks = []
        deep_r_required = (len(self.deep_r_conns) > 0)

        if deep_r_required and self.deep_r_l1_strength > 0.0:
            train_callbacks.append(CustomUpdateOnBatchEnd("DeepRL1"))
        if dale_rewiring_required and self.dale_rewiring_l1_strength > 0.0:
            train_callbacks.append(CustomUpdateOnBatchEnd("DaleRL1"))

        if len(optimiser_custom_updates) > 0:
            if self.full_batch_size > 1 and not self.independent_batch:
                train_callbacks.append(CustomUpdateOnBatchEnd("GradientBatchReduce"))
            train_callbacks.append(CustomUpdateOnBatchEnd("GradientLearn"))

        if compile_state.is_reset_custom_update_required:
            train_callbacks.append(CustomUpdateOnBatchBegin("Reset"))
            validate_callbacks.append(CustomUpdateOnBatchBegin("Reset"))

        if deep_r_required:
            train_callbacks.append(CustomUpdateOnEpochBegin("DeepRInit", lambda e: e == 0))
            train_callbacks.append(CustomUpdateOnBatchEnd("DeepR1"))
            train_callbacks.append(CustomUpdateOnBatchEnd("DeepR2"))

        for c, k in deep_r_record_rewirings_ccus:
            train_callbacks.append(RewiringRecord(c, k))

        if len(compile_state.softmax_populations) > 0:
            for cb_name in ("Softmax1", "Softmax2", "Softmax3"):
                train_callbacks.append(CustomUpdateOnTimestepEnd(cb_name))
                validate_callbacks.append(CustomUpdateOnTimestepEnd(cb_name))

        if dale_rewiring_required:
            train_callbacks.append(CustomUpdateOnEpochBegin("DaleInit", lambda e: e == 0))
            train_callbacks.append(CustomUpdateOnBatchEnd("DalePrune"))
            train_callbacks.append(CustomUpdateOnBatchEnd("DaleRewire"))

        return train_callbacks, validate_callbacks

    def _create_optimiser_custom_update(self, name_suffix, var_ref,
                                        gradient_ref, genn_model, wu, optimiser, group="GradientLearn"):
        if self.full_batch_size > 1 and not self.independent_batch:
            reduction_optimiser_model = CustomUpdateModel(
                GRADIENT_BATCH_REDUCE_MODEL, {}, {"ReducedGradient": 0.0},
                {"Gradient": gradient_ref})

            genn_reduction = self.add_custom_update(
                genn_model, reduction_optimiser_model,
                group.replace("GradientLearn", "GradientBatchReduce"), "CUBatchReduce" + name_suffix)
            reduced_gradient = (create_wu_var_ref(genn_reduction, "ReducedGradient") if wu
                                else create_var_ref(genn_reduction, "ReducedGradient"))
            optimiser_model = optimiser.get_model(reduced_gradient, var_ref, False, None)
        else:
            optimiser_model = optimiser.get_model(gradient_ref, var_ref, True, None)

        return self.add_custom_update(genn_model, optimiser_model,
                                      group, "CUGradientLearn" + name_suffix)


def sync_pivot_shadows(compiled_net, pairs):
    """Copy the real weights into their shadows (dense shadows: absent synapses 0; sparse shadows - rule.jacobian on
    host-built connectivity - the same synapses, matched by (pre, post)). pairs: [(real, shadow)] Connections."""
    def dense_of(group, n_pre, n_post, values):
        try:
            group.pull_connectivity_from_device()
            pre = np.asarray(group.get_sparse_pre_inds()); post = np.asarray(group.get_sparse_post_inds())
            return pre * n_post + post, values[:len(pre)]
        except Exception:      # dense connection: row-major layout
            return None, values[:n_pre * n_post]
    for real, sh in pairs:
        rg, sg = compiled_net.connection_populations[real], compiled_net.connection_populations[sh]
        n_post = int(np.prod(real.target().shape))
        n_pre = int(np.prod(real.source().shape))
        rg.vars["g"].pull_from_device()
        w = np.asarray(rg.vars["g"].values).ravel()
        dense = np.zeros(n_pre * n_post, dtype=np.float32)
        keys, vals = dense_of(rg, n_pre, n_post, w)
        if keys is None:
            dense[:] = vals
        else:
            dense[keys] = vals
        sg.vars["g"].pull_from_device()
        skeys, _ = dense_of(sg, n_pre, n_post, np.asarray(sg.vars["g"].values).ravel())
        sg.vars["g"].values = dense if skeys is None else dense[skeys]
        sg.vars["g"].push_to_device()
