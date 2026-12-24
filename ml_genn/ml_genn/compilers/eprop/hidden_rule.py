"""Generate the hidden-layer weight-update model of the RL / TD(lambda) e-prop variant from a
:class:`.variants.HiddenRuleConfig`.

The generated model contains only what the configuration uses. Update order (same as the original
monolithic implementation, ``eprop_compiler.eprop_alif_td_model``):

1. ``DeltaG`` accumulates each term from the traces *before* they are updated this step;
2. e-prop's ALIF eligibility ``e = Psi * (ZFilter - Beta * epsilonA)`` with the old ``epsilonA``;
3. ``eFiltered`` (used by the firing-rate gradient and the e-prop learning signal);
4. the trace updates; 5. the noise trace decays by ``Alpha``.

GeNN runs the weight update's ``post_dynamics_code`` after the neuron's integration and before its
threshold/reset, and the synapse dynamics after the reset (see the paper's Appendix D.6).
"""

import re

import numpy as np
from pygenn import VarAccess

from .variants import (HiddenRuleConfig, NoisePlacement, Estimator, LocalRoute, DVMode)


def _floor_gate(cfg):
    """spike_cost_floor: the cost only taxes the running rate above the floor, clip((SCRate - f) / f, 0, 1).
    spike_cost_band (lo, hi): two-sided, zero inside the band - clip((SCRate - hi) / hi, 0, 1) above it (a cost),
    -clip((lo - SCRate) / lo, 0, 1) below it (the sign flips: spikes are rewarded)."""
    if getattr(cfg, "spike_cost_band", None):
        lo, hi = (_f(v) for v in cfg.spike_cost_band)
        return (f"(fmin(fmax((SCRate - {hi}) / {hi}, 0.0), 1.0) - fmin(fmax(({lo} - SCRate) / {lo}, 0.0), 1.0)) * ")
    if not cfg.spike_cost_floor:
        return ""
    f = _f(cfg.spike_cost_floor)
    return f"fmin(fmax((SCRate - {f}) / {f}, 0.0), 1.0) * "


def _prune_unused_eligibility(syn, vars_, var_vals, others):
    """Drops e-prop's eligibility lines (and variables) that nothing else in the generated code reads: eFiltered,
    then e, then epsilonA (each may be read only by the next). `vars_` / `var_vals` are edited in place."""
    import re
    roles = {"eF": lambda l: l.startswith("eFiltered = "), "e": lambda l: l.startswith("const scalar e = "),
             "epsA_upd": lambda l: l.startswith("epsilonA = "), "epsA_def": lambda l: l == "const scalar epsA = epsilonA;"}
    def rest(exclude):
        return [l for l in syn if not any(roles[r](l) for r in exclude)] + [o for o in others if o]
    dropped = set()
    if not any("eFiltered" in l for l in rest({"eF"})):
        dropped.add("eF")
    if not any(re.search(r"\be\b", l) for l in rest(dropped | {"e"})):
        dropped.add("e")
    if not any(re.search(r"\b(epsA|epsilonA)\b", l) for l in rest(dropped | {"epsA_upd", "epsA_def"})):
        dropped |= {"epsA_upd", "epsA_def"}
    syn = [l for l in syn if not any(roles[r](l) for r in dropped)]
    for name, role in (("eFiltered", "eF"), ("epsilonA", "epsA_upd")):
        if role in dropped:
            vars_[:] = [v for v in vars_ if v[0] != name]
            var_vals.pop(name, None)
    return syn


def _prune_unused_noise_trace(syn, pre_spike_syn, vars_, var_vals, others):
    """Drops the synapse noise trace where nothing reads it (e.g. e-prop / learned feedback with soma noise: no drift
    or gradient term): the normXi definition if unused, then NoiseTrace (its decay, its accumulation at a spike, the
    variable) and the spike's eps if nothing else uses it. Same arithmetic for everything that remains (2026-12-14,
    readable generated rules). Returns (syn, pre_spike_syn); `vars_` / `var_vals` are edited in place."""
    import re
    is_def = lambda l: l.startswith("const scalar normXi = ")
    if any(is_def(l) for l in syn) and not any(re.search(r"\bnormXi\b", l) for l in syn + others if not is_def(l)):
        syn = [l for l in syn if not is_def(l)]
    own_syn, own_spk = "NoiseTrace *= Alpha;", "NoiseTrace += eps;"
    spk = pre_spike_syn.split("\n")
    if (own_spk in spk and not any(re.search(r"\bNoiseTrace\b", l) for l in syn + others if l != own_syn)
            and not any(re.search(r"\bNoiseTrace\b", l) for l in spk if l != own_spk)):
        syn = [l for l in syn if l != own_syn]
        spk = [l for l in spk if l != own_spk]
        vars_[:] = [v for v in vars_ if v[0] != "NoiseTrace"]
        var_vals.pop("NoiseTrace", None)
        if not any(re.search(r"\beps\b", l) for l in spk if not l.startswith("const scalar eps = ")):
            spk = [l for l in spk if not l.startswith("const scalar eps = ")]
    return syn, "\n".join(spk)


def _f(x: float) -> str:
    """Float literal for generated code (12 significant digits, always with a decimal point)."""
    t = f"{float(x):.12g}"
    return t if any(c in t for c in ".eEn") else t + ".0"



def _minus(x):
    """'- c' for a coefficient subtracted in generated code; a negative c prints '+ |c|' (C reads '- -c' as '--c')."""
    x = float(x)
    return f"- {_f(x)}" if x >= 0 else f"+ {_f(-x)}"

def _scaled(coef: float, expr: str) -> str:
    """'coef * (expr)' with unit coefficients simplified."""
    if coef == 1.0:
        return f"({expr})"
    if coef == -1.0:
        return f"-({expr})"
    return f"{_f(coef)} * ({expr})"


# Independent per-synapse noise: a hash of the pre/post noise samples, the synapse indices and time
# (from the original implementation's commented-out block; '>>' is written as division because
# GeNN's transpiler does not support shifts).
_HASH_NOISE = """
uint32_t bitsPre  = (uint32_t)((Noise1_pre + 20.0) * 1e6);
uint32_t bitsPost = (uint32_t)((Noise1 + 20.0) * 1e6);
uint32_t tBits;
{ scalar tOff = t + 20.0; tBits = (uint32_t)(tOff * 1e6); }
uint32_t synId = (uint32_t)id_pre * 73856093u ^ (uint32_t)id_post * 19349663u;
uint32_t s0 = bitsPre ^ bitsPost ^ synId ^ tBits;
uint32_t x = s0;
x = x ^ (x / 65536u); x = x * 0x7feb352du;
x = x ^ (x / 32768u); x = x * 0x846ca68bu;
x = x ^ (x / 65536u);
uint32_t h1 = x;
x = s0 + 0x9E3779B9u;
x = x ^ (x / 65536u); x = x * 0x7feb352du;
x = x ^ (x / 32768u); x = x * 0x846ca68bu;
x = x ^ (x / 65536u);
uint32_t h2 = x;
const scalar u1 = (h1 + 0.5) / 4294967296.0;
const scalar u2 = (h2 + 0.5) / 4294967296.0;
const scalar synNoise = sqrt(-2.0 * log(u1)) * cos(2.0 * 3.14159265359 * u2);
"""


_LAMBDA_TRACES = ("RLRouteTrace", "RLNoiseTrace", "RLNoisePtrace", "RLNoiseGtrace", "RLTrace", "RLValueTrace", "RLBackTrace", "RLHebbTrace",
                  "RLContrTrace", "RLNoiseRtrace", "RLNoisePRtrace", "RLNoiseGRtrace", "RLContrRtrace",
                  "ReviveTrace", "DiagGtrace", "DiagG1trace", "PartPtrace", "PartGtrace")


def _normalise_traces(lines):
    """trace_norm: every lambda-trace update "X = Lambda * X +/- inc;" becomes "X = Lambda * X +/- (1.0 - Lambda) *
    (inc);" (a running average with the same geometric weights; the step size no longer grows with lambda)."""
    import re
    pat = re.compile(r"^(" + "|".join(_LAMBDA_TRACES) + r") = Lambda \* \1 ([+-]) (.*);$")
    out = []
    for line in lines:
        m = pat.match(line)
        out.append(f"{m.group(1)} = Lambda * {m.group(1)} {m.group(2)} (1.0 - Lambda) * ({m.group(3)});" if m else line)
    return out


def build_td_hidden_model(cfg: HiddenRuleConfig, *, c_reg: float, alpha: float, rho: float,
                          f_target: float, alpha_fav: float, v_thresh: float, td_lambda: float,
                          send_back: bool = False, readout_kappa: float = None, local_params: bool = False,
                          refrac_gated: bool = False, latch: dict = None, optimiser=None):
    """Return the keyword arguments of a ``WeightUpdateModel`` (model dict and initial values).

    send_back: this synapse's presynaptic neuron is a hidden neuron that receives the backward signal
    (``ISynBack``); the synapse then adds ``g * score_post`` to it with ``addToPre``. Only valid when the
    compiler sets the connection's ``pre_target_var`` to ``ISynBack``.

    local_params: the postsynaptic neuron is a black-box neuron (ml_genn.neurons.BlackBoxALIF) with per-neuron
    parameters; every term then uses that neuron's own threshold (Thr), effective leak (AlphaEff) and adaptation
    (RhoJ, Beta) instead of the population constants, and the presynaptic trace is kept per synapse, decaying with
    the postsynaptic neuron's leak (ZFilterS, fed by ZSpk, the presynaptic spike of the previous update). With the
    coefficients of heterogeneity 0 the arithmetic is identical to the standard rule.

    refrac_gated: the postsynaptic neuron discards its input while refractory (integrate_during_refrac=False); the
    presynaptic trace is then per synapse and takes no input delivered while the postsynaptic neuron is refractory
    (it keeps decaying), which is that neuron's actual dV/dW. Without it the arithmetic is the standard rule's."""
    weight_noise = cfg.noise in (NoisePlacement.WEIGHT_SHARED, NoisePlacement.WEIGHT_INDEPENDENT)
    node_noise = cfg.noise is NoisePlacement.NODE
    exact = cfg.estimator is Estimator.EXACT
    # latch: the postsynaptic neuron is a LatchLIF ({"theta_p", "s", "dt"}); with cfg.latch_trace "switch" the scores
    # and e-prop's eligibility use the switch noise trace latchN = LatchE + LatchL (see variants.latch_trace)
    switch_band = latch is not None and cfg.latch_trace == "switch"   # band-gated, decaying long part
    wipe = latch is not None and cfg.latch_trace == "wipe"            # buffer + undecayed long trace, overwritten at switches
    use_write = latch is not None and cfg.latch_write != 0             # the held write as the neuron's action
    write_gate = use_write and cfg.latch_write_tag == "gate"           # the tag is the gate's eligibility at the switch
    use_sw = latch is None and cfg.spike_write != 0                    # "was it worth firing": e at spikes, TD trace
    write_back = send_back and use_write and cfg.latch_write_back      # route this latch's switches to the inputs
    spike_back = send_back and latch is None and cfg.spike_back           # route this neuron's spikes to the inputs
    rank_send = send_back and latch is None and (cfg.relevance_rank or cfg.relevance_rank_source)   # relevance traces
    pivot_send = (send_back and latch is None and (cfg.relevance_pivot or cfg.relevance_pivot_source)
                  and cfg.relevance_pivot_channel == "back")
    hop_gate = spike_back and cfg.relevance_hop_gate   # servants: only relevant senders pass their credit back
    hop_score = spike_back and cfg.spike_back_signal == "score"   # send g (z - p): -g p every step
    prop_back = send_back and cfg.prop_back                            # pass on the learning signal it absorbs
    prop_hold = prop_back or (cfg.event_credit != 0 and cfg.event_credit_signal == "held")   # PropL: held, bounded
    prop_terms = cfg.prop_inject_terms if prop_back else []
    prop_switch = "switch" in prop_terms and latch is not None   # (a layer's I neurons: none)
    prop_exprs = [t for t in prop_terms if t not in ("spike", "switch")]   # any expression, evaluated after Psi
    use_wc = cfg.event_credit != 0                                     # receive them: e-prop trace at their switches
    switch = switch_band or wipe
    if switch and cfg.noise not in (NoisePlacement.WEIGHT_INDEPENDENT, NoisePlacement.WEIGHT_SHARED):
        raise ValueError("latch_trace 'switch' needs WEIGHT_SHARED or WEIGHT_INDEPENDENT noise")
    local = cfg.local
    route = local.route if local is not None else None
    diag = cfg.diagnose_gradients and cfg.eprop != 0 and cfg.noise is not NoisePlacement.NONE and not exact
    parts = cfg.diagnose_parts and cfg.noise is not NoisePlacement.NONE and not exact

    # --- which traces ---------------------------------------------------------------------------
    # A single combined trace suffices when drift and gradient share the TD-error modulator and no
    # term needs one of them separately.
    use_contrast = local is not None and local.contrast != 0
    # the contrast reward's credit: inside the shared local reward (LocR, its route), or on its own route
    contrast_route = (local.contrast_route or local.route) if use_contrast else None
    contrast_own = use_contrast and local.contrast_route is not None and local.contrast_route is not local.route
    c_gate = contrast_own and local.contrast_baseline != "mean"        # delta-gated contrast baseline
    c_syn = c_gate and local.contrast_baseline == "gated_synapse"      # ... from per-synapse critics of ContrD
    use_sens = local is not None and local.sensitivity != 0
    td_route = local.td_route if local is not None else None      # the second (TD) channel, if any
    use_critic = td_route is not None and local.critic_eta != 0      # actor-critics on that channel
    ncrit = use_critic and local.critic_level == "neuron"            # one critic per neuron (post variables)
    use_critic = use_critic and not ncrit                            # per-synapse critics
    sens_route = (local.sensitivity_route or local.route) if use_sens else None
    sens_own = use_sens and local.sensitivity_route is not None and local.sensitivity_route is not local.route
    use_cdrift = cfg.contrast_drift != 0
    cdrift_rate_neutral = use_cdrift and cfg.contrast_drift_gate == "rate_neutral"
    use_dev_mean = use_cdrift and (cfg.contrast_drift_centre != 0.0 or cdrift_rate_neutral)
    needs_split = (cfg.center_drift or cfg.center_gradient or cfg.center_eligibility is not None or cfg.split_optimiser
                   or cfg.homeostat != 0 or exact
                   or use_cdrift
                   or contrast_route is LocalRoute.GRADIENT_TRACE or sens_route is LocalRoute.GRADIENT_TRACE
                   or td_route is LocalRoute.GRADIENT_TRACE
                   or route is LocalRoute.GRADIENT_TRACE or cfg.surprise_drift != 0 or cfg.drift_td != 1.0)
    use_abs_td = (cfg.homeostat != 0 or cfg.surprise_drift != 0 or (use_contrast and local.contrast_mod == "surprise")
                  or (cfg.eprop != 0 and cfg.eprop_mod == "surprise")
                  or (cfg.spike_cost_det != 0 and cfg.spike_cost_abs_td)
                  or (cfg.latch_write != 0 and cfg.latch_write_mod == "surprise")
                  or (cfg.spike_write != 0 and cfg.spike_write_mod == "surprise")
                  or (cfg.event_credit != 0 and cfg.event_credit_mod == "surprise"))
    use_P = needs_split and (cfg.drift != 0 or cfg.homeostat != 0)
    use_G = needs_split and (cfg.gradient != 0 or route is LocalRoute.GRADIENT_TRACE
                             or contrast_route is LocalRoute.GRADIENT_TRACE or sens_route is LocalRoute.GRADIENT_TRACE
                             or td_route is LocalRoute.GRADIENT_TRACE)
    use_combined = (not needs_split) and (cfg.drift != 0 or cfg.gradient != 0)
    # noise_adapt_tau: the residual of a slow noise trace over normXi (the noise acting through the adaptation)
    # (not on latch synapses with the switch trace, whose long noise trace already covers it)
    slow_noise = cfg.noise_adapt_tau is not None and weight_noise and not exact and not switch
    # which terms get the residual (noise_adapt_terms): the drift and contrast pair psi now with the noise, so they need
    # the adaptation window; G (REINFORCE x PsiBar) gets it through lambda already
    sn_drift = slow_noise and "drift" in cfg.noise_adapt_terms and cfg.drift != 0
    sn_grad = slow_noise and "gradient" in cfg.noise_adapt_terms and cfg.gradient != 0
    sn_contr = slow_noise and "contrast" in cfg.noise_adapt_terms and cfg.contrast_drift != 0
    slow_noise = sn_drift or sn_grad or sn_contr
    uses_psibar = (cfg.homeostat != 0 or use_P or (use_G and not exact) or send_back or diag or parts
                   or (use_combined and cfg.drift + cfg.gradient != 0)
                   or (route is LocalRoute.GRADIENT_INSTANT and not exact))
    use_eprop = cfg.eprop != 0
    use_local_post = route in (LocalRoute.GRADIENT_INSTANT, LocalRoute.GRADIENT_TRACE)
    use_cancel = local is not None and local.cancel != 0
    use_dvc = local is not None and ((local.dv != 0 and local.dv_mode is DVMode.CORRECT) or use_cancel)
    use_prevv = local is not None and (local.dv != 0 or use_cancel)
    vreg_w = (c_reg if local is None or local.vreg is None else local.vreg)
    rate_w = (c_reg if local is None or local.rate is None else local.rate)
    use_rate_local = local is not None and rate_w != 0
    use_decorr = local is not None and local.decorr != 0
    use_spike_cost = local is not None and local.spike_cost != 0
    use_zdec = use_decorr or use_spike_cost    # ZDec: this step's spike, ZDecMean its running mean
    if use_spike_cost and not use_local_post:
        raise ValueError("the spike cost needs a GRADIENT_INSTANT or GRADIENT_TRACE local route")
    proxy = cfg.noise_proxy
    use_revive = cfg.revive != 0
    if use_decorr and local.decorr_norm not in ("covariance", "correlation"):
        raise ValueError(f"decorr_norm must be 'covariance' or 'correlation', not {local.decorr_norm!r}")
    if use_decorr and not use_local_post:
        raise ValueError("the decorrelation reward needs a GRADIENT_INSTANT or GRADIENT_TRACE local route")
    if use_cancel and not use_local_post:
        raise ValueError("the cancellation reward needs a GRADIENT_INSTANT or GRADIENT_TRACE local route")
    use_favg = cfg.fire_rate_gradient or use_rate_local or cfg.track_rate
    use_hebb = cfg.hebb != 0
    if use_hebb and cfg.factor_norm is not None:
        raise NotImplementedError("hebb is not implemented with factor_norm")
    back_links = cfg.backprop != 0 and cfg.backprop_source == "links"
    back_activity = cfg.backprop != 0 and cfg.backprop_signal == "activity" and not back_links
    use_ztrace = use_hebb or use_contrast or back_activity or use_cdrift or (
        local is not None and local.td_route is not None and local.critic_eta != 0 and local.critic_level == "neuron")
    use_backprop = cfg.backprop != 0
    send_back = send_back and use_backprop and not back_links
    use_efiltered = (cfg.fire_rate_gradient or use_eprop or use_backprop or use_wc
                     or (cfg.credit != 0 and cfg.credit_trace == "eprop"))
    fn = cfg.factor_norm
    fn_td, fn_post, fn_pre = (fn is not None and fn.td), (fn is not None and fn.post), (fn is not None and fn.pre)
    
    # presynaptic factor of each part of the score: with or without e-prop's adaptation term
    adapt = "(ZFilter - Beta_post * epsA)"
    pre_P = adapt if cfg.score_adaptation in (True, "drift") else "ZFilter"
    pre_G = adapt if cfg.score_adaptation in (True, "gradient") else "ZFilter"
    pre = pre_G

    # --- normalised noise trace and the two scores -------------------------------------------------
    kappa = "(1.0 - Alpha * Alpha) * " if cfg.kappa else ""
    if exact:
        norm_xi = None                     # the exact estimator uses only the fresh noise
    elif weight_noise:
        norm_xi = f"{kappa}NoiseTrace / (SynSig * SynSig + 1e-6)"
    elif node_noise:
        norm_xi = f"{pre} * {kappa}PertEpsTrace_post / (Sigma_post * Sigma_post + 1e-6)"
    else:
        norm_xi = None
    # the residual of the slow noise trace over normXi (same normalisation): the noise acting through the adaptation
    norm_xi_r = f"{kappa}(NoiseTraceL - NoiseTrace) / (SynSig * SynSig + 1e-6)" if slow_noise else None

    # centres of the drift gate and weight of the gradient score: the running mean psibar or the shadow's psi
    c_drift = "PsiS" if cfg.drift_centre == "shadow" else "PsiBar"
    c_grad = "PsiS" if cfg.gradient_gate == "shadow" else "PsiBar"
    d_gate = ("(Psi - PsiBar - PsiS + PsiBarS)" if cfg.drift_centre == "shadow_cv"   # gate minus its noise-free twin
              else f"(Psi - {c_drift})")
    if exact:
        g_score = "-freshEps / (SynSig * SynSig + 1e-6)"            # REINFORCE sign, no gate, no filter
    elif norm_xi is not None:
        g_score = f"-{c_grad} * {pre} * normXi"
    else:
        g_score = None
    p_score = f"{d_gate} * {pre_P} * normXi" if norm_xi is not None else None
    if switch:   # the latch synapse's switch noise trace in place of the normalised noise trace; the presynaptic factor
        # stays: the noise trace (recorded at transmissions) gives one factor of pi, the explicit one the second, so
        # the scores keep pi * pi * dpsi/dV = de/dW as in the standard rule (soma noise needs both explicitly)
        g_score = f"-{c_grad} * {pre} * latchN"
        p_score = f"{d_gate} * {pre_P} * latchN"
    fn_noise = fn is not None and fn.noise and norm_xi is not None

    # learned credit relevance gate (cfg.relevance): RelGate_post multiplies where the chosen TD-credited terms enter
    # their traces; the local objectives (LocR, contrast, sensitivity, TD route) are never gated
    rel_terms = set(cfg.relevance_terms) if cfg.relevance else set()
    rgD = " * RelGate_post" if "drift" in rel_terms and cfg.drift != 0 else ""
    rgG = " * RelGate_post" if "gradient" in rel_terms and cfg.gradient != 0 else ""
    rgS = " * RelGate_post" if "send" in rel_terms else ""   # relevance-gated spike_back send
    send_f = (f" * {_f(cfg.spike_back_gain)}" if cfg.spike_back_gain != 1.0 else "") + rgS + (" * RelR_post" if cfg.relevance_prop else "") + (" * RpR_post" if hop_gate else "")
    if rgD and cfg.homeostat != 0:
        raise NotImplementedError("relevance gating of the drift with the homeostat (which shares its trace)")
    if rgG and use_G and (route is LocalRoute.GRADIENT_TRACE or contrast_route is LocalRoute.GRADIENT_TRACE
                          or sens_route is LocalRoute.GRADIENT_TRACE or td_route is LocalRoute.GRADIENT_TRACE):
        raise NotImplementedError("relevance gating of the gradient when its trace also carries a local objective "
                                  "(a GRADIENT_TRACE local route)")
    if rel_terms and (exact or norm_xi is None):
        raise ValueError("relevance needs the trace estimator with weight noise")

    # --- model pieces ----------------------------------------------------------------------------
    params = [("CReg", "scalar"), ("Alpha", "scalar"), ("Rho", "scalar"), ("FTarget", "scalar"),
              ("AlphaFAv", "scalar"), ("Vthresh_post", "scalar"), ("Lambda", "scalar")]
    param_vals = {"CReg": c_reg, "Alpha": alpha, "Rho": rho, "FTarget": f_target,
                  "AlphaFAv": alpha_fav, "Vthresh_post": v_thresh, "Lambda": td_lambda}
    # kappa: the readout's membrane decay, which low-pass filters the eligibility for learning signals that come
    # through the leaky readout (e-prop: e_bar = F_kappa(e), Bellec et al. 2020); alpha (the target neuron's decay)
    # filters the presynaptic trace inside e. Equal by default (heads and hidden neurons 10 ms).
    params.append(("Kappa", "scalar"))
    param_vals["Kappa"] = alpha if readout_kappa is None else readout_kappa
    vars_ = [("g", "scalar", VarAccess.READ_ONLY), ("DeltaG", "scalar"), ("epsilonA", "scalar")]
    var_vals = {"DeltaG": 0.0, "epsilonA": 0.0}
    if cfg.split_optimiser:
        vars_.append(("DeltaGG", "scalar")); var_vals["DeltaGG"] = 0.0
    if use_efiltered:
        vars_.append(("eFiltered", "scalar")); var_vals["eFiltered"] = 0.0
    if weight_noise:
        log_sig = cfg.log_syn_sigma + (float(np.log(cfg.soma_noise_gain)) if cfg.noise_site == "soma" else 0.0)
        if cfg.const_syn_sigma:   # a (dynamic, so never constant-folded) parameter: no per-synapse storage, no
            # per-step rewrite; SynSig is recomputed locally by the same expression, so the values are bit-identical
            params.append(("LogSynSig", "scalar"))
            param_vals["LogSynSig"] = log_sig
        else:
            # per synapse: LogSynSig is a (learnable) deviation from the rule's base LogSigBase = log_syn_sigma, starting
            # at 0, so a synapse created later (rewiring: new synapses' variables start at 0) gets the base noise
            params.append(("LogSigBase", "scalar"))
            param_vals["LogSigBase"] = log_sig
            vars_ += [("LogSynSig", "scalar"), ("SynSig", "scalar")]
            # soma noise: SynSig is the bookkeeping amplitude, equal to the soma's (exact Stein scaling of the score)
            var_vals.update({"LogSynSig": 0.0, "SynSig": 0.0})
        if not exact:
            vars_.append(("NoiseTrace", "scalar")); var_vals["NoiseTrace"] = 0.0
        if slow_noise:   # the slow noise trace (decay NoiseDL per 1 ms step)
            vars_.append(("NoiseTraceL", "scalar")); var_vals["NoiseTraceL"] = 0.0
            params.append(("NoiseDL", "scalar")); param_vals["NoiseDL"] = float(np.exp(-1.0 / cfg.noise_adapt_tau))
        if proxy:
            vars_ += [("ProxyFlag1", "scalar"), ("ProxyFlag2", "scalar")]
            var_vals.update({"ProxyFlag1": 0.0, "ProxyFlag2": 0.0})
    if exact:
        vars_.append(("FreshEps", "scalar")); var_vals["FreshEps"] = 0.0
    if switch:
        # names = (("LatchFresh", "LatchE", "LatchL", "LatchBand") if switch_band else
        #          ("LatchFresh", "LatchF", "LatchL", "LatchBand", "LatchBandPrev", "LatchSt0"))
        # variables (wipe): no LatchF, LatchBandPrev or LatchSt0
        names = (("LatchFresh", "LatchE", "LatchL", "LatchBand") if switch_band else
                ("LatchFresh", "LatchT", "LatchL", "LatchBand", "LatchPrevOn"))
        for name in names:
            vars_.append((name, "scalar")); var_vals[name] = 0.0
        dt = float(latch.get("dt", 1.0))
        plist = [("LatchThetaP", float(latch["theta_p"])), ("LatchS", float(latch["s"])),
                 ("LatchEps", float(cfg.latch_band)), ("LatchDE", float(np.exp(-dt / cfg.latch_fast_tau)))]
        if switch_band:
            plist.append(("LatchDL", float(np.exp(-dt / cfg.latch_hold_tau))))
        for name, val in plist:
            params.append((name, "scalar")); param_vals[name] = val
    if use_write:
        vars_ += [("WriteTag", "scalar"), ("WritePrevOn", "scalar")]
        var_vals.update({"WriteTag": 0.0, "WritePrevOn": 0.0})
        if cfg.latch_write_trace == "events" and cfg.latch_write_lambda is not None:
            params.append(("WLambda", "scalar")); param_vals["WLambda"] = float(cfg.latch_write_lambda)
    if use_wc:
        vars_.append(("RLEventBackTrace", "scalar")); var_vals["RLEventBackTrace"] = 0.0
        if cfg.event_credit_lambda is not None:
            params.append(("ECLambda", "scalar")); param_vals["ECLambda"] = float(cfg.event_credit_lambda)
    if write_gate:   # the gate's eligibility, decaying with the latch's P (Rho = exp(-dt / tau_p))
        vars_.append(("WriteE", "scalar")); var_vals["WriteE"] = 0.0
        params.append(("WriteRho", "scalar")); param_vals["WriteRho"] = float(np.exp(-latch["dt"] / latch["tau_p"]))
    if use_sw:
        vars_.append(("SpkTrace", "scalar")); var_vals["SpkTrace"] = 0.0
        if cfg.spike_write_lambda is not None:
            params.append(("SWLambda", "scalar")); param_vals["SWLambda"] = float(cfg.spike_write_lambda)
    for name, used in (("RLNoiseTrace", use_combined), ("RLNoisePtrace", use_P),
                       ("RLNoiseGtrace", use_G), ("RLTrace", use_eprop and not (cfg.eprop_window or cfg.eprop_etrace)), ("RLAcc", use_eprop and (cfg.eprop_window or cfg.eprop_etrace)), ("RLHeld", use_eprop and cfg.eprop_window), ("RLBackTrace", use_backprop),
                       ("RLValueTrace", use_eprop and cfg.eprop_center_value),
                       ("DiagGtrace", diag), ("DiagG1trace", diag), ("AccE", diag), ("AccG", diag), ("AccG1", diag),
                       ("PartPtrace", parts), ("PartGtrace", parts), ("AccP", parts), ("AccGp", parts), ("AccPx", parts),
                       ("EligMean", use_P and cfg.center_eligibility is not None),
                       ("RLHebbTrace", use_hebb), ("RLContrTrace", use_cdrift),
                       ("RLNoiseRtrace", (sn_drift or sn_grad) and use_combined), ("RLNoisePRtrace", sn_drift and use_P),
                       ("RLNoiseGRtrace", sn_grad and use_G),
                       ("RLContrRtrace", sn_contr),
                       ("CritA", use_critic), ("CritU", use_critic), ("CritC", use_critic), ("CritV", use_critic),
                       ("CCritA", c_syn), ("CCritU", c_syn),
                       ("XiSq", fn_noise), ("ReviveTrace", use_revive),
                       ("CoAct", cfg.coactivity_decay is not None), ("Age", cfg.coactivity_decay is not None),
                       ("RLRouteTrace", cfg.route != 0), ("RLCreditTrace", cfg.credit != 0 and cfg.credit_td)):
        if used:
            vars_.append((name, "scalar")); var_vals[name] = 0.0

    post_vars = [("Psi", "scalar")]
    post_var_vals = {"Psi": 0.0}
    if switch:   # this step's postsynaptic spike, for e-prop's eligibility z * latchN (Stein)
        post_vars.append(("LatchZ", "scalar")); post_var_vals["LatchZ"] = 0.0
    use_scdet = cfg.spike_cost_det != 0
    sc_mean = use_scdet and cfg.spike_cost_det_tau is not None   # None: an absolute cost (every spike), no mean
    if use_scdet or use_sw or spike_back:   # this step's spike (and, for the deterministic spike cost, its running mean)
        post_vars.append(("SCZ", "scalar")); post_var_vals["SCZ"] = 0.0
        if sc_mean:
            post_vars.append(("SCZMean", "scalar")); post_var_vals["SCZMean"] = 0.0
        if use_scdet and (cfg.spike_cost_floor or cfg.spike_cost_band):
            post_vars.append(("SCRate", "scalar"))
            post_var_vals["SCRate"] = float(cfg.spike_cost_floor or 0.5 * sum(cfg.spike_cost_band))
    if prop_hold:
        post_vars.append(("PropL", "scalar")); post_var_vals["PropL"] = 0.0
        if __import__("os").environ.get("RL_PROP_DEBUG"):   # debug: sum of PropL^2 over steps (read by run.py)
            post_vars.append(("PropSS", "scalar")); post_var_vals["PropSS"] = 0.0
    if prop_back:
        post_vars.append(("PropS", "scalar")); post_var_vals["PropS"] = 0.0
        if cfg.prop_psi_decay != 0 and cfg.prop_relay:
            post_vars.append(("PropPsi", "scalar")); post_var_vals["PropPsi"] = 0.0
        if prop_switch:
            post_vars.append(("PropPrevOn", "scalar")); post_var_vals["PropPrevOn"] = 0.0
    if cfg.uses_shadow:
        post_vars.append(("PsiS", "scalar")); post_var_vals["PsiS"] = 0.0
    if cfg.drift_centre == "shadow_cv":
        post_vars.append(("PsiBarS", "scalar")); post_var_vals["PsiBarS"] = 0.0
    for name, used in (("FAvg", use_favg), ("FAvgTrace", use_rate_local), ("Z", use_dvc),
                       ("PrevV", use_prevv), ("DVc", use_dvc), ("PsiBar", uses_psibar),
                       ("PsiTargetN", cfg.homeostat != 0 and cfg.psi_target_warmup is not None),
                       ("TdMean", cfg.center_drift or cfg.center_gradient
                        or (use_eprop and (cfg.eprop_center_value or cfg.eprop_center_td))),
                       ("AbsTd", use_abs_td), ("HebbZ", use_ztrace), ("HebbMean", use_ztrace),
                       ("DevMean", use_dev_mean),
                       ("ContrD", use_contrast), ("ContrR", use_contrast), ("ContrMean", contrast_own),
                       ("ContrQ", c_gate), ("ContrMod", c_gate), ("ContrQMean", c_gate and not c_syn),
                       ("SensD", use_sens), ("SensR", use_sens), ("SensMean", sens_own),
                       ("LocR", use_local_post), ("LocMean", use_local_post),
                       ("LocR2", td_route is not None), ("Loc2Mean", td_route is not None),
                       ("NCritFV", ncrit), ("NCritFA", ncrit), ("NCritV", ncrit), ("NCritD", ncrit),
                       *[(f"NCritW{f}", ncrit) for f in range(5)], *[(f"NCritE{f}", ncrit) for f in range(5)],
                       ("ZDec", use_zdec), ("ZDecMean", use_zdec), ("TdSq", fn_td), ("PsiSq", fn_post), ("DeadDist", use_revive),
                       ("ProxyPrevV", proxy), ("ProxyZ", proxy), ("ProxyMean", proxy), ("ProxyVar", proxy),
                       ("ProxyDev", proxy), ("ProxyInv", proxy)):
        if used:
            post_vars.append((name, "scalar")); post_var_vals[name] = 0.0

    post_refs = {"RefracTime_post": "RefracTime", "V_post": "V", "A_post": "A",
                 "Beta_post": "Beta", "TdE_post": "TdE", "PRew_post": "PRew"}
    if weight_noise:
        post_refs["Noise1"] = "Noise1"
    if cfg.noise_site == "soma":
        post_refs["NoiseAmp_post"] = "NoiseAmp"
    if use_sw and cfg.spike_write_score == "bern":
        post_refs.update({"BernP_post": "BernP", "BernG_post": "BernG"})
    if cfg.uses_shadow:
        post_refs.update({"ShadowV_post": "ShadowV", "ShadowA_post": "ShadowA", "ShadowRef_post": "ShadowRef"})
    if cfg.pool_noise:
        post_refs["PoolNoise_post"] = "PoolNoise"
    if cfg.route != 0:
        post_refs["RtW_post"] = "RtW"; post_refs["RtRoute_post"] = "RtRoute"
        if cfg.route_gate == "activity":
            post_refs["RtGate_post"] = "RtGate"
    if cfg.credit != 0:
        post_refs["CreditL_post"] = "CreditL"
    if rgD or rgG or (rgS and spike_back):
        post_refs["RelGate_post"] = "RelGate"
    if cfg.relevance_prop and spike_back:
        post_refs["RelR_post"] = "RelR"
    if cfg.relevance_prop_learn:
        post_refs["RelLG_post"] = "RelLG"
    if rank_send:
        post_refs["RkPR_post"] = "RkPR"
    if pivot_send or hop_gate:
        post_refs["RpR_post"] = "RpR"
    if hop_score:
        post_refs["BernP_post"] = "BernP"
    if cfg.relevance_pivot_learn:
        post_refs["RpLG_post"] = "RpLG"
    if cfg.relevance_rank_learn:
        post_refs["RkR_post"] = "RkR"
    if local is not None and local.learned_reward != 0 and use_local_post:
        post_refs["RewIn_post"] = "RewIn"
    if node_noise:
        post_refs.update({"PertEpsTrace_post": "PertEpsTrace", "Sigma_post": "Sigma"})
    if use_eprop:
        post_refs.update({"PG_post": "PG", "VE_post": "VE"})
    if switch:
        post_refs.update({"Vd_post": "Vd", "P_post": "P", "Kappa_post": "Kappa"})
    if use_write or prop_switch:
        post_refs["P_post"] = "P"
    if write_gate:
        post_refs["Phi_post"] = "Phi"
    if use_backprop or use_wc or prop_hold:
        post_refs["Back_post"] = "Back"
    pre_refs = {"Noise1_pre": "Noise1"} if cfg.noise is NoisePlacement.WEIGHT_INDEPENDENT else {}

    # post spike / dynamics code
    post_spike = []
    if "spike" in prop_terms:   # the neuron's own spike, sent once (at the spike)
        post_spike.append("PropS += 1.0;")
    if proxy:
        post_spike.append("ProxyZ = 1.0;")
    if use_favg:
        post_spike.append("FAvg += (1.0 - AlphaFAv);")
    if use_dvc:
        post_spike.append("Z = 1.0;")
    if use_ztrace:
        post_spike.append("HebbZ += 1.0;")
    if use_zdec:
        post_spike.append("ZDec = 1.0;")
    if use_decorr:
        post_refs.update({"InhNow_post": "InhNow", "InhMean_post": "InhMean", "InhVar_post": "InhVar"})
    post_dyn = []
    if switch:   # cleared before the spike code of the same update sets it, so the synapses see the latest spike
        post_spike.append("LatchZ = 1.0;")
        post_dyn.append("LatchZ = 0.0;")
    if use_scdet or use_sw or spike_back:   # cleared before the spike code of the same update sets it (as LatchZ)
        if sc_mean:
            dsc = float(np.exp(-1.0 / cfg.spike_cost_det_tau))
            post_dyn.append(f"SCZMean = {dsc!r} * SCZMean + {1.0 - dsc!r} * SCZ;")
        if use_scdet and (cfg.spike_cost_floor or cfg.spike_cost_band):
            dfl = float(np.exp(-1.0 / cfg.spike_cost_floor_tau))
            post_dyn.append(f"SCRate = {dfl!r} * SCRate + {1.0 - dfl!r} * SCZ;")
        post_dyn.append("SCZ = 0.0;")
        post_spike.append("SCZ = 1.0;")
    if use_dvc:   # change from the previous post-reset voltage (relative reset by Vthresh)
        post_dyn.append("DVc = fabs(V_post - (PrevV - Vthresh_post * Z));")
        post_dyn.append("Z = 0.0;")
    if use_favg:
        post_dyn.append("FAvg *= AlphaFAv;")
    if use_contrast:   # the neuron's reward: the TD error times the trace of its squared deviation from its mean
        mod_c = "(TdE_post + PRew_post - TdMean)" if cfg.center_drift else "(TdE_post + PRew_post)"
        if local.contrast_mod == "surprise":   # salience: |delta| above its running mean
            mod_c = "(fabs(TdE_post + PRew_post) - AbsTd)"
        if c_gate:   # the factors of ContrR for a delta-gated baseline (the mean of past ContrD, excluding this one)
            if not c_syn:
                post_dyn.append(f"ContrQMean = {_f(cfg.td_stats_decay)} * ContrQMean + "
                                f"{_f(1 - cfg.td_stats_decay)} * ContrQ;")
            post_dyn.append(f"ContrQ = ContrD;\nContrMod = {mod_c};")
        post_dyn.append(f"ContrR = {mod_c} * ContrD;")
        if contrast_own:
            post_dyn.append(f"ContrMean = {_f(cfg.td_stats_decay)} * ContrMean + {_f(1 - cfg.td_stats_decay)} * ContrR;")
        post_dyn.append("ContrD = Lambda * ContrD + (HebbZ - HebbMean) * (HebbZ - HebbMean);")
    if use_dev_mean:   # running mean of the squared deviation (the gate's centre, the Fano-like ratio's numerator)
        post_dyn.append(f"DevMean = {_f(cfg.hebb_decay)} * DevMean + {_f(1 - cfg.hebb_decay)} * "
                        "(HebbZ - HebbMean) * (HebbZ - HebbMean);")
    if use_ztrace:   # the postsynaptic spike trace (like ZFilter for the presynaptic side) and its running mean
        post_dyn.append(f"HebbMean = {_f(cfg.hebb_decay)} * HebbMean + {_f(1 - cfg.hebb_decay)} * HebbZ;")
        post_dyn.append("HebbZ *= Alpha;")
    if use_rate_local:
        post_dyn.append("FAvgTrace = Lambda * FAvgTrace + (1.0 - Lambda) * fabs(FAvg - FTarget);")
    post_dyn.append("""if (RefracTime_post > 0.0) {
    Psi = 0.0;
}
else {
    Psi = (1.0 / Vthresh_post) * 0.3 * fmax(0.0, 1.0 - fabs((V_post - (Vthresh_post + (Beta_post * A_post))) / Vthresh_post));
}""")
    if prop_hold:   # the held learning signal L <- clip(kappa L + Back); only what L absorbs this step is passed on
        k = _f(cfg.prop_kappa)
        held = (f"fmax(-{_f(cfg.prop_bound)}, fmin({_f(cfg.prop_bound)}, pPrev + Back_post))"
                if cfg.prop_bound is not None else "pPrev + Back_post")
        upd = f"{{\nconst scalar pPrev = {k} * PropL;\nPropL = {held};\n"
        if __import__("os").environ.get("RL_PROP_DEBUG"):
            upd += "PropSS += PropL * PropL;\n"
        if prop_back and cfg.prop_relay and cfg.prop_psi_decay != 0:
            pd = cfg.prop_psi_decay
            upd += (f"PropPsi = {_f(pd)} * PropPsi + {_f(1.0 - pd)} * Psi;\nPropS = "
                    + (f"{_f(cfg.prop_gain)} * " if cfg.prop_gain != 1.0 else "") + "PropPsi * (PropL - pPrev);\n")
        elif prop_back and cfg.prop_relay:
            upd += "PropS = " + (f"{_f(cfg.prop_gain)} * " if cfg.prop_gain != 1.0 else "") + "Psi * (PropL - pPrev);\n"
        elif prop_back:
            upd += "PropS = 0.0;\n"
        for x in prop_exprs:
            upd += f"PropS += ({x});\n"
        if prop_switch:
            upd += ("const bool pOn = P_post > 0.5;\n"
                    "PropS += (pOn == (PropPrevOn > 0.5)) ? 0.0 : (pOn ? 1.0 : -1.0);\n"
                    "PropPrevOn = pOn ? 1.0 : 0.0;\n")
        post_dyn.append(upd + "}")
    if cfg.uses_shadow:   # the same for the neuron's noise-free shadow (read at the same point of the step)
        post_dyn.append("""if (ShadowRef_post > 0.0) {
    PsiS = 0.0;
}
else {
    PsiS = (1.0 / Vthresh_post) * 0.3 * fmax(0.0, 1.0 - fabs((ShadowV_post - (Vthresh_post + (Beta_post * ShadowA_post))) / Vthresh_post));
}""")
    if proxy:   # noise estimate: the voltage change not explained by the leak (reset undone), standardised
        d = _f(cfg.noise_proxy_decay); d1 = _f(1 - cfg.noise_proxy_decay)
        post_dyn.append(f"""{{
    const scalar inn = (RefracTime_post > 0.0) ? ProxyMean : V_post - Alpha * ProxyPrevV + Vthresh_post * ProxyZ;
    const scalar dev = inn - ProxyMean;
    ProxyMean = {d} * ProxyMean + {d1} * inn;
    ProxyVar = {d} * ProxyVar + {d1} * dev * dev;
    ProxyDev = dev;
    ProxyInv = 1.0 / sqrt(ProxyVar + 1e-12);
    ProxyPrevV = V_post;
    ProxyZ = 0.0;
}}""")
    if use_revive:   # signed distance outside the psi range (in Vthresh, capped at +-1): > 0 below it, < 0 above
        # it (saturated); 0 inside it and while refractory
        post_dyn.append("DeadDist = (RefracTime_post > 0.0) ? 0.0 : "
                        "fmin(1.0, fmax(0.0, Beta_post * A_post - V_post) / Vthresh_post) - "
                        "fmin(1.0, fmax(0.0, V_post - (2.0 * Vthresh_post + Beta_post * A_post)) / Vthresh_post);")
    if fn_post:   # factor normalisation: running mean square of each factor where it lives
        post_dyn.append(f"PsiSq = {_f(fn.decay)} * PsiSq + {_f(1 - fn.decay)} * Psi * Psi;")
    if fn_td:
        post_dyn.append(f"TdSq = {_f(fn.decay)} * TdSq + {_f(1 - fn.decay)} * (TdE_post + PRew_post) * (TdE_post + PRew_post);")
    if uses_psibar:
        post_dyn.append(f"PsiBar = {_f(cfg.psibar_decay)} * PsiBar + {_f(1 - cfg.psibar_decay)} * Psi;")
        if cfg.drift_centre == "shadow_cv":   # the shadow's psibar, updated exactly like psibar
            post_dyn.append(f"PsiBarS = {_f(cfg.psibar_decay)} * PsiBarS + {_f(1 - cfg.psibar_decay)} * PsiS;")
        if cfg.homeostat != 0 and cfg.psi_target_warmup is not None:
            # the neuron's own psibar at the warm-up time becomes its homeostat target (identical in every synapse
            # group of the neuron: they all compute the same PsiBar from the same postsynaptic state)
            post_dyn.append(f"if (PsiTargetN == 0.0 && t >= {float(cfg.psi_target_warmup)!r}) {{ "
                            "PsiTargetN = fmax(PsiBar, 1e-4); }")
    if cfg.center_drift or cfg.center_gradient or (use_eprop and (cfg.eprop_center_value or cfg.eprop_center_td)):
        post_dyn.append(f"TdMean = {_f(cfg.td_stats_decay)} * TdMean + {_f(1 - cfg.td_stats_decay)} * (TdE_post + PRew_post);")
    if use_abs_td:
        post_dyn.append(f"AbsTd = {_f(cfg.td_stats_decay)} * AbsTd + {_f(1 - cfg.td_stats_decay)} * fabs(TdE_post + PRew_post);")
    if use_sens:   # the drift as a reward: minus the TD error times the trace of the centred sensitivity
        mod_s = "(TdE_post + PRew_post - TdMean)" if cfg.center_drift else "(TdE_post + PRew_post)"
        post_dyn.append(f"SensR = -{mod_s} * SensD;")
        if sens_own:
            post_dyn.append(f"SensMean = {_f(cfg.td_stats_decay)} * SensMean + {_f(1 - cfg.td_stats_decay)} * SensR;")
        post_dyn.append("SensD = Lambda * SensD + (Psi - PsiBar);")
    if use_local_post:
        terms = []
        if local.dv != 0:
            terms.append(f"{_minus(local.dv)} * " + ("DVc" if local.dv_mode is DVMode.CORRECT
                                                    else "fabs(PrevV - V_post)"))
        if vreg_w != 0:
            post_dyn.append("const scalar thrL = Vthresh_post + Beta_post * A_post;")
            terms.append(f"{_minus(vreg_w)} * (fmax(0.0, V_post - thrL) + fmax(0.0, -V_post - thrL))")
        if rate_w != 0:
            terms.append(f"+ {_f(rate_w)} * (FAvgTrace - fabs(FAvg - FTarget))")
        if use_cancel:
            # the membrane change left over from the change of the excitatory drive: small when it is cancelled in time
            post_refs.update({"DExc_post": "DExc", "DExcMean_post": "DExcMean"})
            terms.append(f"{_minus(local.cancel)} * DVc / (DExc_post + {_f(local.cancel_eps)} * DExcMean_post + 1e-6)")
        if local.learned_reward != 0:   # the reward this neuron receives from the reward neurons
            terms.append(f"+ {_f(local.learned_reward)} * RewIn_post")
        if use_decorr:
            # spiking in step with the received inhibition = redundancy with the cells that drive it
            if local.decorr_norm == "correlation":
                terms.append(f"{_minus(local.decorr)} * (ZDec - ZDecMean) * (InhNow_post - InhMean_post)"
                             " / ((sqrt(ZDecMean * (1.0 - ZDecMean)) + 1e-4) * (sqrt(InhVar_post) + 1e-6))")
            else:
                terms.append(f"{_minus(local.decorr)} * (ZDec - ZDecMean) * (InhNow_post - InhMean_post)"
                             " / (InhMean_post + 1e-6)")
        if use_spike_cost:   # every spike costs the same: -(z - zbar), zbar only a baseline (same expected push)
            terms.append(f"{_minus(local.spike_cost)} * (ZDec - ZDecMean)")
        td_terms = []       # the TD-dependent terms: in the shared reward, or in the second channel (td_route)
        if use_contrast and not contrast_own:
            td_terms.append(f"+ {_f(local.contrast)} * ContrR")
        if use_sens and not sens_own:
            td_terms.append(f"+ {_f(local.sensitivity)} * SensR")
        if local.td != 0:   # the TD error as a local reward term (G on the local route)
            td_terms.append(f"+ {_f(local.td)} * (TdE_post + PRew_post)")
        if td_route is None:
            terms += td_terms
        else:
            post_dyn.append("LocR2 = 0.0 " + " ".join(td_terms) + ";")
            post_dyn.append(f"Loc2Mean = {_f(local.baseline_decay)} * Loc2Mean + {_f(1 - local.baseline_decay)} * LocR2;")
            if ncrit:   # the neuron's critic of its TD-channel reward: linear in slow features of its own state
                fd, fd1 = _f(local.critic_feature_decay), _f(1 - local.critic_feature_decay)
                feats = ["1.0", "NCritFV", "NCritFA", "HebbMean", "InhMean_post" if use_decorr else "0.0"]
                cg, ce, cl = _f(local.critic_gamma), _f(local.critic_eta), _f(local.critic_lambda)
                code = [f"NCritFV = {fd} * NCritFV + {fd1} * (V_post - (Vthresh_post + Beta_post * A_post));",
                        f"NCritFA = {fd} * NCritFA + {fd1} * A_post;",
                        "const scalar ncV = " + " + ".join(f"NCritW{f} * {x}" for f, x in enumerate(feats)) + ";",
                        f"NCritD = LocR2 + {cg} * ncV - NCritV;",
                        "const scalar ncN = 1.0 + " + " + ".join(f"NCritE{f} * NCritE{f}" for f in range(5)) + ";"]
                code += [f"NCritW{f} += {ce} * NCritD * NCritE{f} / ncN;" for f in range(5)]
                code += [f"NCritE{f} = {cl} * NCritE{f} + {x};" for f, x in enumerate(feats)]
                code += ["NCritV = ncV;"]
                post_dyn.append("{\n" + "\n".join(code) + "\n}")
        post_dyn.append("LocR = 0.0 " + " ".join(terms) + ";")
        post_dyn.append(f"LocMean = {_f(local.baseline_decay)} * LocMean + {_f(1 - local.baseline_decay)} * LocR;")
        if use_zdec:
            zd = float(np.exp(-1.0 / local.decorr_tau))          # dt = 1 ms
            post_dyn.append(f"ZDecMean = {zd!r} * ZDecMean + {1.0 - zd!r} * ZDec;")
            post_dyn.append("ZDec = 0.0;")
    if use_prevv:
        post_dyn.append("PrevV = V_post;")

    # presynaptic spike: noise delivery
    set_sig = ("const scalar SynSig = exp(LogSynSig);\n" if cfg.const_syn_sigma
               else "SynSig = exp(LogSigBase + LogSynSig);\n")
    accumulate = "FreshEps += eps;" if exact else ("NoiseTrace += eps;\nNoiseTraceL += eps;" if slow_noise else "NoiseTrace += eps;")
    if cfg.noise is NoisePlacement.WEIGHT_SHARED:
        eps_expr = ("SynSig * SynSig * Noise1 / (NoiseAmp_post + 1e-12)" if cfg.noise_site == "soma"
                    else "SynSig * Noise1")   # soma: the step's noise over its own variance (Stein), x SynSig^2
        if cfg.pool_noise_inject:   # inject the received (coherent) noise and record exactly that
            eps_expr = eps_expr.replace("Noise1", "PoolNoise_post"); eps_t = ""
        elif cfg.pool_noise:   # the trace records the pool's mean noise sample; the injected noise stays the neuron's
            accumulate = accumulate.replace("eps;", "epsT;")
            eps_t = "const scalar epsT = " + eps_expr.replace("Noise1", "PoolNoise_post") + ";\n"
        else:
            eps_t = ""
        pre_spike_syn = (f"{set_sig}const scalar eps = {eps_expr};\n" + eps_t
                         + ("addToPost(g + eps);\n" if cfg.inject_noise and cfg.noise_site == "synapse"
                            else "addToPost(g);\n")       # soma: the neuron injects it; the trace still records it
                         + ("ProxyFlag1 = 1.0;" if proxy else accumulate))
        if switch:   # the noise sample of this transmission (soma: SynSig^2 x the step's noise over its variance)
            pre_spike_syn += "\nLatchFresh += eps;"
    elif cfg.noise is NoisePlacement.WEIGHT_INDEPENDENT:
        pre_spike_syn = (_HASH_NOISE + set_sig + "const scalar eps = SynSig * synNoise;\n"
                         f"addToPost(g + eps);\n{accumulate}")
        if switch:   # this synapse's own perturbation of its weight: the exact Stein sample (checked vs FD 2026-12-01)
            pre_spike_syn += "\nLatchFresh += eps;"
    else:
        pre_spike_syn = "addToPost(g);"
    pivot_pot = pivot_send and cfg.relevance_pivot_mode == "pot"
    # V_post here is after this step's reset, so a target is never above threshold: both signs test "within |g|
    # below threshold" (one spike could push it over or, inhibitory, hold it back), as the per-spike check
    pivot_pot_line = ("{\nconst scalar pvM = Vthresh_post + Beta_post * A_post - V_post;   // margin to threshold\n"
                      "addToPre((RefracTime_post <= 0.0 && pvM >= 0.0 && pvM < fabs(g))"
                      " ? RpR_post : 0.0);\n}")
    if pivot_send and not pivot_pot:   # could this spike flip the target? (not refractory, threshold within |g| above V)
        pre_spike_syn += ("\naddToPre((RefracTime_post <= 0.0 && (Vthresh_post + Beta_post * A_post - V_post) < fabs(g))"
                          " ? RpR_post : 0.0);")
    if rank_send:   # this spike reached the target: its relevance x sensitivity, through |g|, into the sender's trace
        pre_spike_syn += "\naddToPre(fabs(g) * RkPR_post);"

    # synapse dynamics
    syn = ["const scalar reward = TdE_post + PRew_post;", "const scalar epsA = epsilonA;"]
    if weight_noise:
        syn.append(set_sig.strip())
    if switch:
        # switch noise trace of the latch synapse: the fresh noise of its transmissions over sigma^2 (x n / sigma^2), split by
        # the band flag computed in the previous update from the state before that noise reached the neuron
        # (predictable: a gate that depends on the noise it gates is selection-biased), then the band of the
        # current state for the next sample
        syn.append("const scalar latchS = LatchFresh / (SynSig * SynSig);\nLatchFresh = 0.0;")
        if switch_band:
            syn.append("LatchE = LatchDE * LatchE + ((LatchBand > 0.5) ? 0.0 : latchS);")
            syn.append("LatchL = LatchDL * LatchL + ((LatchBand > 0.5) ? latchS : 0.0);")
        else:
            # wipe (FD toy latch_sym_nt.py, 2026-12-01): a band period is the run of steps whose predicted band flag is
            # on; at its start the latch state (P > 0.5) is recorded; at its end the buffer LatchF (all the samples
            # since, decaying only outside the band) overwrites the undecayed long trace LatchL if the state changed
            # (a write or a forget: the noise before it no longer matters) or is added to it (a near miss that kept the
            # state); then the buffer restarts
            # syn.append("{\nconst bool lc = LatchBand > 0.5, lp = LatchBandPrev > 0.5, lon = P_post > 0.5;\n"
            #            "if (lc && !lp) { LatchSt0 = lon ? 1.0 : 0.0; }\n"
            #            "if (!lc && lp) { if (lon != (LatchSt0 > 0.5)) { LatchL = LatchF; } else { LatchL += LatchF; }"
            #            " LatchF = 0.0; }\n"
            #            "LatchF = (lc ? 1.0 : LatchDE) * LatchF + latchS;\n"
            #            "LatchBandPrev = LatchBand;\n}")
            # wipe (FD toy latch_sym_nt.py): LatchT holds the perturbations that can still affect the latch's switching
            # (the sigmoid's integration window, decay LatchDE, tau = latch_fast_tau). When the state (P > 0.5) switches,
            # LatchT becomes the credit and the earlier credit is wiped: the previous state no longer matters. While the
            # state is maintained, only in-band samples (the predicted flag) are added to LatchL, undecayed over the
            # whole period. (Option: decay that maintenance part with its own trace, wiped at switches.)
            syn.append("LatchT = LatchDE * LatchT + latchS;")
            syn.append("const bool latchOn = P_post > 0.5;")
            syn.append("if (latchOn != (LatchPrevOn > 0.5)) { LatchL = LatchT; }\n"
                       "else if (LatchBand > 0.5) { LatchL += latchS; }")
            syn.append("LatchPrevOn = latchOn ? 1.0 : 0.0;")

        syn.append("{\nconst scalar lsg = 1.0 / (1.0 + exp(-(Alpha * Vd_post + Kappa_post * P_post - LatchThetaP) / LatchS));"
                   "\nLatchBand = (4.0 * lsg * (1.0 - lsg) > LatchEps) ? 1.0 : 0.0;\n}")
        if switch_band:
            syn.append("const scalar latchN = LatchE + LatchL;")
        # wipe: latchN = normXi + the long trace, defined after normXi below
    if proxy:   # the synapses that transmitted add the neuron's noise estimate once it is in the voltage
        last = "ProxyFlag2" if cfg.noise_proxy_delay == 2 else "ProxyFlag1"
        # minus the synapse's own transmitted weight, which arrives in the voltage with the noise
        syn.append(f"NoiseTrace += {last} * SynSig * (ProxyDev - g) * ProxyInv;")
        syn.append("ProxyFlag2 = ProxyFlag1;\nProxyFlag1 = 0.0;" if cfg.noise_proxy_delay == 2 else "ProxyFlag1 = 0.0;")
    if norm_xi is not None:
        syn.append(f"const scalar normXi = {norm_xi};")
        if wipe and cfg.latch_split:   # the short trace for the TD-credited terms, the long one for e-prop only
            syn.append("const scalar latchN = normXi;")
            syn.append(f"const scalar latchLong = {kappa}LatchL;")
        elif wipe:   # credit: the short noise trace (normXi) + the long trace, in normXi's normalisation
            syn.append(f"const scalar latchN = normXi + {kappa}LatchL;")
    if slow_noise:
        syn.append(f"const scalar normXiR = {norm_xi_r};")
    lr_r = _f(cfg.noise_adapt_lr_scale)
    if fn_noise:
        syn.append(f"XiSq = {_f(fn.decay)} * XiSq + {_f(1 - fn.decay)} * normXi * normXi;")
    if exact:
        syn.append("const scalar freshEps = FreshEps;\nFreshEps = 0.0;")
    if write_gate:   # dP/dW without the kappa feedback: E <- Rho E + (1 - Rho) sigma'(u)/S dVd/dW (Vd is reset-free)
        syn.append("WriteE = WriteRho * WriteE + (1.0 - WriteRho) * Phi_post * ZFilter;")
    if prop_back:    # the decayed learning signal through the forward weight to the presynaptic neuron
        syn.append("addToPre(g * PropS);")
    if spike_back:   # this step's spike through the forward weight to the presynaptic neuron (events only)
        syn.append(f"addToPre(g * (SCZ - BernP_post){send_f});" if hop_score else f"addToPre(g * SCZ{send_f});")
    if write_back:   # this step's switch (+1 write, -1 forget) through the forward weight to the presynaptic neuron
        syn.append("addToPre(g * ((P_post > 0.5) == (WritePrevOn > 0.5) ? 0.0 : ((P_post > 0.5) ? 1.0 : -1.0)));")
    if use_write and cfg.latch_write_trace == "events":   # every switch: + tag at writes, - tag at forgets, decaying
        w_src = "WriteE" if write_gate else "ZFilter"
        w_lam = "WLambda" if cfg.latch_write_lambda is not None else "Lambda"
        syn.append("{\nconst bool wOn = P_post > 0.5;\n"
                   "const scalar wEv = (wOn && WritePrevOn < 0.5) ? 1.0 : ((!wOn && WritePrevOn > 0.5) ? -1.0 : 0.0);\n"
                   f"WriteTag = {w_lam} * WriteTag + wEv * {w_src};\n"
                   + (f"if (wEv > 0.0) {{ DeltaG += {_f(cfg.latch_write * cfg.latch_write_cost)} * {w_src}; }}\n"
                      if cfg.latch_write_cost != 0 else "")
                   + "WritePrevOn = wOn ? 1.0 : 0.0;\n}")
    elif use_write:   # the write that produced the current latch state: its tag, held while latched
        syn.append("{\nconst bool wOn = P_post > 0.5;\n"
                   "if (wOn && WritePrevOn < 0.5) { WriteTag = " + ("WriteE" if write_gate else "ZFilter") + ";"
                   + (f" DeltaG += {_f(cfg.latch_write * cfg.latch_write_cost)} * WriteTag;" if cfg.latch_write_cost != 0
                      else "") + " }\n"
                   "else if (!wOn) { WriteTag = 0.0; }\n"
                   "WritePrevOn = wOn ? 1.0 : 0.0;\n}")
    dg = []
    g_terms = set()     # split_optimiser: the indices of the terms credited through the gradient score (DeltaGG)
    if use_combined:
        dg.append("reward * RLNoiseTrace")
        if sn_drift or sn_grad:
            dg.append(f"{lr_r} * reward * RLNoiseRtrace")
    if use_P and cfg.drift != 0:
        mod = "(reward - TdMean)" if cfg.center_drift else "reward"
        if cfg.drift_td != 1.0:
            mod = f"{_f(cfg.drift_td)} * {mod}" if cfg.drift_td != 0 else ""
        if cfg.surprise_drift != 0:   # salience: |delta| above its running mean freezes, below it sensitises
            surprise = f"{_f(cfg.surprise_drift)} * (fabs(reward) - AbsTd)"
            mod = f"{mod} + {surprise}" if mod else surprise
        mod = f"({mod})" if mod else "0.0"
        dg.append(_scaled(cfg.drift, f"{mod} * RLNoisePtrace"))
        if sn_drift:
            dg.append(_scaled(cfg.drift * cfg.noise_adapt_lr_scale, f"{mod} * RLNoisePRtrace"))
    if cfg.route != 0:   # routed credit through the learned computation sensitivities, weighted by the neuron's trust
        dg.append(f"{_f(cfg.route)} * RtW_post * reward * RLRouteTrace")
    if use_G and cfg.gradient != 0:
        dg.append(_scaled(cfg.gradient, ("(reward - TdMean)" if cfg.center_gradient else "reward") + " * RLNoiseGtrace"))
        g_terms.add(len(dg) - 1)
        if sn_grad:
            dg.append(_scaled(cfg.gradient * cfg.noise_adapt_lr_scale,
                              ("(reward - TdMean)" if cfg.center_gradient else "reward") + " * RLNoiseGRtrace"))
    if cfg.homeostat != 0:
        target = _f(cfg.psi_target)
        if cfg.psi_target_spread != 0:
            # z in [-sqrt(3), sqrt(3)] (unit variance) from a hash of the neuron index, identical in every group
            syn.append("const scalar zPsi = 1.7320508 * (2.0 * (sin((scalar)id_post * 12.9898) * 43758.5453"
                       " - floor(sin((scalar)id_post * 12.9898) * 43758.5453)) - 1.0);")
            target = f"({target} * exp({_f(cfg.psi_target_spread)} * zPsi))"
        deviation = (f"(PsiBar - {target})" if cfg.psi_target_warmup is None
                     else "(PsiTargetN > 0.0 ? (PsiBar - PsiTargetN) : 0.0)")
        if cfg.homeostat_floor:   # one-sided: only neurons below the target are pushed (up)
            deviation = f"fmin({deviation}, 0.0)"
        dg.append(f"{_f(cfg.homeostat)} * AbsTd * {deviation} * RLNoisePtrace")
    if use_hebb:     # w -= lr * DeltaG: a positive TD error raises the weights with a positive Hebbian trace
        dg.append(f"{_minus(cfg.hebb)} * " + ("(reward - TdMean)" if cfg.center_drift else "reward") + " * RLHebbTrace")
    if use_cdrift:   # w -= lr * DeltaG: a positive TD error ascends the squared deviation (sharpens the response)
        dg.append(f"{_minus(cfg.contrast_drift)} * " + ("(reward - TdMean)" if cfg.center_drift else "reward")
                  + " * RLContrTrace")
        if sn_contr:   # the contrast's adaptation-path credit (same gate, the residual noise trace)
            dg.append(f"{_minus(cfg.contrast_drift * cfg.noise_adapt_lr_scale)} * "
                      + ("(reward - TdMean)" if cfg.center_drift else "reward") + " * RLContrRtrace")
    if use_revive:   # worse-than-expected outcomes push neurons outside the psi range back into it (dV/dW = ZFilter)
        dg.append(f"{_minus(cfg.revive)} * fmax(0.0, -reward) * ReviveTrace")
    if use_wc:      # ascent: w += lr * event_credit * delta * RLEventBackTrace
        mod_ec = {"td": "reward * ", "surprise": "(fabs(reward) - AbsTd) * ", "none": ""}[cfg.event_credit_mod]
        dg.append(f"{_minus(cfg.event_credit)} * {mod_ec}RLEventBackTrace")
    if use_write:   # ascent: DeltaG is descended, so w += lr * latch_write * delta * WriteTag
        dg.append(f"{_minus(cfg.latch_write)} * "
                  + ("(fabs(reward) - AbsTd)" if cfg.latch_write_mod == "surprise" else "reward") + " * WriteTag")
    n_td = len(dg)                                  # the TD terms (factor normalisation: all four factors)
    if use_eprop and cfg.eprop_center_td:         # both parts with delta - its mean (one combined trace)
        dg.append(_scaled(cfg.eprop, "(reward - TdMean) * RLTrace"))
    elif use_eprop and cfg.eprop_center_value:    # policy part with delta, critic part with delta - its mean
        dg.append(_scaled(cfg.eprop, f"(reward * RLTrace - {_f(cfg.eprop_value)} * (reward - TdMean) * RLValueTrace)"))
    elif use_eprop and cfg.eprop_mod == "surprise":   # w -= lr * DeltaG: positive surprise raises dz/dW (e >= 0 on
        # average for excitatory inputs, so the centring by mean |delta| is what keeps routine moments from pushing
        # every write pathway up)
        dg.append(f"{_minus(cfg.eprop)} * (fabs(reward) - AbsTd) * RLTrace")
    elif use_eprop and cfg.eprop_window:          # per-move TD(0): the latched decision-time eligibility
        _sig = "PG_post" if cfg.eprop_value == 0 else f"(PG_post - {_f(cfg.eprop_value)} * VE_post)"
        dg.append(_scaled(cfg.eprop, f"reward * RLHeld * {_sig}"))
    elif use_eprop and cfg.eprop_etrace:          # TD(lambda), error outside: the current credit x the e-trace
        _sig = "PG_post" if cfg.eprop_value == 0 else f"(PG_post - {_f(cfg.eprop_value)} * VE_post)"
        dg.append(_scaled(cfg.eprop, f"reward * RLAcc * {_sig}"))
    elif use_eprop:
        dg.append(_scaled(cfg.eprop, "reward * RLTrace"))
    if use_backprop and (cfg.backprop_signal == "activity" or back_links):   # w -= lr * DeltaG: a positive TD error raises the drive
        dg.append(f"{_minus(cfg.backprop)} * " + ("(reward - TdMean)" if cfg.center_drift else "reward") + " * RLBackTrace")
    elif use_backprop:
        dg.append(_scaled(cfg.backprop, "reward * RLBackTrace"))
    if diag:   # same timing as the learning terms: accumulate with the traces before this step's update
        syn.append("AccE += reward * RLTrace;\nAccG += reward * DiagGtrace;\nAccG1 += reward * DiagG1trace;")
    if parts:  # same timing as the learning terms: the traces before this step's update
        syn.append("AccP += reward * PartPtrace;\nAccGp += reward * PartGtrace;")
    if route is LocalRoute.WHOLE_TRACE:
        # original implementation: local rewards computed here (after the reset) on the whole trace
        whole = ("RLNoiseTrace" if use_combined else
                 " + ".join(x for x in (("RLNoisePtrace" if use_P else ""), ("RLNoiseGtrace" if use_G else "")) if x))
        loc = []
        if local.dv != 0:
            loc.append(f"{_minus(local.dv)} * " + ("DVc" if local.dv_mode is DVMode.CORRECT else "fabs(PrevV - V_post)"))
        if vreg_w != 0:
            syn.append("const scalar thrL = Vthresh_post + Beta_post * A_post;")
            loc.append(f"{_minus(vreg_w)} * (fmax(0.0, V_post - thrL) + fmax(0.0, -V_post - thrL))")
        if rate_w != 0:
            loc.append(f"+ {_f(rate_w)} * (FAvgTrace - fabs(FAvg - FTarget))")
        dg.append(f"(0.0 {' '.join(loc)}) * ({whole})")
    elif route is LocalRoute.GRADIENT_INSTANT:
        dg.append(f"(LocR - LocMean) * ({g_score})")
        g_terms.add(len(dg) - 1)
    elif route is LocalRoute.GRADIENT_TRACE:
        dg.append("(LocR - LocMean) * RLNoiseGtrace")
        g_terms.add(len(dg) - 1)
    if td_route is not None:   # the second channel: the TD-dependent reward with its own baseline (or local critics)
        if use_critic and not ncrit:
            cg, ce, cl = _f(local.critic_gamma), _f(local.critic_eta), _f(local.critic_lambda)
            syn.append(f"const scalar critVNow = CritA + CritU * ZFilter;\n"
                       f"const scalar critD = LocR2 + {cg} * critVNow - CritV;\n"
                       f"CritA += {ce} * critD;\nCritU += {ce} * critD * CritC / (1.0 + CritC * CritC);\n"
                       f"CritC = {cl} * CritC + ZFilter;\nCritV = critVNow;")
            adv = "critD"
        elif ncrit:
            adv = "NCritD"
        else:
            adv = "(LocR2 - Loc2Mean)"
        dg.append(f"{adv} * " + ("RLNoiseGtrace" if td_route is LocalRoute.GRADIENT_TRACE else f"({g_score})"))
        g_terms.add(len(dg) - 1)
    if sens_own:       # the sensitivity reward on its own route (as the contrast reward's)
        score_s = "RLNoiseGtrace" if sens_route is LocalRoute.GRADIENT_TRACE else f"({g_score})"
        dg.append(("FnTd * " if fn is not None else "") + f"{_f(local.sensitivity)} * (SensR - SensMean) * {score_s}")
        g_terms.add(len(dg) - 1)
    if contrast_own:   # the contrast reward on its own route (factor_norm: a local objective plus the TD factor)
        score_c = "RLNoiseGtrace" if contrast_route is LocalRoute.GRADIENT_TRACE else f"({g_score})"
        if c_syn:    # every synapse a linear critic of the neuron's ContrD on its own presynaptic trace
            syn.append("const scalar cCritQ = CCritA + CCritU * ZFilter;")
            adv_c = "ContrMod * (ContrQ - cCritQ)"
        elif c_gate:
            adv_c = "ContrMod * (ContrQ - ContrQMean)"
        else:
            adv_c = "(ContrR - ContrMean)"
        dg.append(("FnTd * " if fn is not None else "") + f"{_f(local.contrast)} * {adv_c} * {score_c}")
        g_terms.add(len(dg) - 1)
    if cfg.random_walk != 0:   # reward-free random walk (control), the noise-credited terms' structure
        if norm_xi is None:
            raise ValueError("random_walk needs weight noise (the noise trace)")
        dg.append(f"+ {_f(cfg.random_walk)} * ZFilter * normXi")
        g_terms.add(len(dg) - 1)
    if cfg.credit != 0 and cfg.credit_td:   # L = TdE x S (S the learned signal), e-prop form as the surrogate's TdE x PG
        dg.append(f"{_minus(cfg.credit)} * " + ("(reward - TdMean)" if cfg.center_drift else "reward") + " * RLCreditTrace")
        g_terms.add(len(dg) - 1)
    elif cfg.credit != 0:   # learned learning signal: Delta w = credit * L * ZFilter (w -= lr DeltaG)
        dg.append(f"{_minus(cfg.credit)} * CreditL_post * " + ("eFiltered" if cfg.credit_trace == "eprop" else "ZFilter"))
        g_terms.add(len(dg) - 1)
    if fn is not None:
        # each factor divided by its running RMS (bias-corrected: the means start at t = 0, dt = 1 ms) plus the floor
        syn.append(f"const scalar fnBias = 1.0 - pow({_f(fn.decay)}, t + 1.0);")
        fl2 = _f(fn.floor * fn.floor)
        for name, var, used in (("FnTd", "TdSq", fn_td), ("FnPost", "PsiSq", fn_post), ("FnPre", "ZSq", fn_pre),
                                ("FnXi", "XiSq", fn_noise)):
            syn.append(f"const scalar {name} = " + (f"1.0 / sqrt({var} / fnBias + {fl2});" if used else "1.0;"))
        dg = ([f"FnTd * FnPost * FnPre * FnXi * ({x})" for x in dg[:n_td]]
              + [f"FnPost * FnPre * FnXi * ({x})" for x in dg[n_td:]])
    if cfg.split_optimiser:
        dgg = [x for k, x in enumerate(dg) if k in g_terms]
        dg = [x for k, x in enumerate(dg) if k not in g_terms]
        if dgg:
            syn.append("DeltaGG += " + "\n    + ".join(dgg) + ";")
    if dg:
        syn.append("DeltaG += " + "\n    + ".join(dg) + ";")
    if c_syn:   # the critics learn after their prediction was used (reward-free: the target is the neuron's ContrD)
        ce = _f(local.contrast_critic_eta)
        syn.append(f"{{\nconst scalar cCritErr = ContrQ - cCritQ;\nCCritA += {ce} * cCritErr;\n"
                   f"CCritU += {ce} * cCritErr * ZFilter / (1.0 + ZFilter * ZFilter);\n}}")
    if send_back:
        # the postsynaptic neuron's gradient score (the gradient part without the presynaptic factor), sent back
        # through this synapse's own weight: the presynaptic neuron receives sum_post g * score_post
        syn.append("addToPre(g * (HebbZ - HebbMean));" if back_activity else "addToPre(g * (-PsiBar * normXi));")
    syn.append(("const scalar e = LatchZ * latchLong;" if (wipe and cfg.latch_split) else "const scalar e = LatchZ * latchN;")
               if switch
               else "const scalar e = Psi * ZFilter - Psi * Beta_post * epsA;")
    if use_sw:   # "was it worth firing": e-prop's eligibility enters the trace only at this neuron's spikes; ascent
        lam_sw = "SWLambda" if cfg.spike_write_lambda is not None else "Lambda"
        syn.append(f"DeltaG -= {_f(cfg.spike_write)} * "
                   + ("(fabs(reward) - AbsTd)" if cfg.spike_write_mod == "surprise" else "reward") + " * SpkTrace;")
        if cfg.spike_write_score == "bern":   # REINFORCE on the spike: (z - p) x score weight x dV/dW
            dz = ("SCZ * (1.0 - BernP_post)" if cfg.spike_write_spike_credit
                  else "(SCZ - BernP_post)" if cfg.spike_write_kappa == 1.0
                  else f"(SCZ - {_f(cfg.spike_write_kappa)} * BernP_post)")
            syn.append(f"SpkTrace = {lam_sw} * SpkTrace + {dz} * BernG_post * (ZFilter - Beta_post * epsA);")
        else:
            syn.append(f"SpkTrace = {lam_sw} * SpkTrace + SCZ * e;")
    if use_scdet:   # w -= lr * DeltaG: a spike above the neuron's usual rate lowers the weights that drove it,
        # along e-prop's eligibility (deterministic on ALIF; the switch/wipe Stein eligibility on latch synapses)
        syn.append(f"DeltaG += {_f(cfg.spike_cost_det)} * " + ("AbsTd * " if cfg.spike_cost_abs_td else "")
                   + _floor_gate(cfg) + ("(SCZ - SCZMean)" if sc_mean else "SCZ") + " * e;")
    syn.append("epsilonA = Psi * ZFilter + (Rho * epsA) - Psi * Beta_post * epsA;")
    if use_efiltered:
        syn.append("eFiltered = (eFiltered * Kappa) + e;")
    if cfg.fire_rate_gradient and c_reg != 0:   # (a zero coefficient would still read FAvg every step)
        syn.append("DeltaG += " + ("FnPost * FnPre * " if fn is not None else "") + "CReg * (FAvg - FTarget) * eFiltered;")
    if cfg.vreg_gradient != 0:
        # d/dW of 1/2 [max(0, V - th)^2 + max(0, -V - th)^2], th = Vthresh + Beta A, with dV/dW = ZFilter and
        # dA/dW = epsA: p (ZFilter - Beta epsA) - n (ZFilter + Beta epsA) (th rises with A on both sides)
        syn.append("const scalar thV = Vthresh_post + Beta_post * A_post;")
        syn.append("const scalar vregP = fmax(0.0, V_post - thV);\nconst scalar vregN = fmax(0.0, -V_post - thV);")
        syn.append("DeltaG += " + ("FnPre * " if fn is not None else "")
                   + f"{_f(cfg.vreg_gradient)} * ((vregP - vregN) * ZFilter - (vregP + vregN) * Beta_post * epsA);")
    if use_combined:
        # gate = drift * (Psi - c_drift) - gradient * c_grad (both centres psibar: drift * Psi - (drift + gradient) *
        # PsiBar, the original form)
        terms = []
        if cfg.drift_centre == "shadow_cv":
            if cfg.drift != 0:
                terms.append(_scaled(cfg.drift, d_gate))
            if cfg.gradient != 0:
                terms.append(f"{_minus(cfg.gradient)} * {c_grad}")
        elif cfg.drift != 0:
            terms.append(_scaled(cfg.drift, "Psi"))
        if cfg.drift_centre == "shadow_cv":
            pass
        elif c_drift == c_grad:
            if cfg.drift + cfg.gradient != 0:
                terms.append(f"{_minus(cfg.drift + cfg.gradient)} * {c_drift}")
        else:
            if cfg.drift != 0:
                terms.append(f"{_minus(cfg.drift)} * {c_drift}")
            if cfg.gradient != 0:
                terms.append(f"{_minus(cfg.gradient)} * {c_grad}")
        if rgD or rgG:   # gated: the drift and the gradient part separately (same value ungated)
            terms = []
            if cfg.drift != 0:
                terms.append(_scaled(cfg.drift, d_gate) + rgD)
            if cfg.gradient != 0:
                terms.append(f"{_minus(cfg.gradient)} * {c_grad}{rgG}")
        gate = " ".join(terms)
        if pre_P == pre_G:
            syn.append(f"RLNoiseTrace = Lambda * RLNoiseTrace + ({gate}) * "
                       + (f"{pre} * latchN;" if switch else f"{pre} * normXi;"))
            if sn_drift or sn_grad:
                if sn_drift and sn_grad:
                    gate_r = gate
                elif sn_drift:   # the drift part only: drift * (its gate)
                    gate_r = _scaled(cfg.drift, d_gate) + rgD
                else:
                    gate_r = f"{_minus(cfg.gradient)} * {c_grad}{rgG}"
                syn.append(f"RLNoiseRtrace = Lambda * RLNoiseRtrace + ({gate_r}) * {pre} * normXiR;")
        else:   # the drift and gradient parts with different presynaptic factors
            score = " ".join(x for x in ((_scaled(cfg.drift, f"(Psi - PsiBar) * {pre_P}") + rgD if cfg.drift != 0 else ""),
                                         (f"{_minus(cfg.gradient)} * PsiBar * {pre_G}{rgG}" if cfg.gradient != 0 else "")) if x)
            syn.append(f"RLNoiseTrace = Lambda * RLNoiseTrace + ({score or '0.0'}) * "
                       + ("latchN;" if switch else "normXi;"))
            if sn_drift or sn_grad:
                score_r = " ".join(x for x in ((_scaled(cfg.drift, f"(Psi - PsiBar) * {pre_P}") + rgD if sn_drift else ""),
                                               (f"{_minus(cfg.gradient)} * PsiBar * {pre_G}{rgG}" if sn_grad else "")) if x)
                syn.append(f"RLNoiseRtrace = Lambda * RLNoiseRtrace + ({score_r}) * normXiR;")
    if use_revive:
        syn.append("ReviveTrace = Lambda * ReviveTrace + DeadDist * ZFilter;")
    if cfg.coactivity_decay is not None:   # for activity-dependent rewiring: co-activity and age of the synapse
        d = cfg.coactivity_decay
        syn.append(f"CoAct = {_f(d)} * CoAct + {_f(1 - d)} * ZFilter * Psi;\nAge += 1.0;")
    if use_P:
        if cfg.center_eligibility is not None:   # minus the synapse's running mean increment (shared by all states)
            d = cfg.center_eligibility
            syn.append(f"const scalar pInc = {p_score}{rgD};")
            syn.append("RLNoisePtrace = Lambda * RLNoisePtrace + (pInc - EligMean);")
            syn.append(f"EligMean = {_f(d)} * EligMean + {_f(1 - d)} * pInc;")
        else:
            syn.append(f"RLNoisePtrace = Lambda * RLNoisePtrace + {p_score}{rgD};")
        if sn_drift:
            syn.append(f"RLNoisePRtrace = Lambda * RLNoisePRtrace + {d_gate} * {pre_P} * normXiR{rgD};")
    if cfg.route != 0:
        rgate = "RtGate_post" if cfg.route_gate == "activity" else "Psi"
        syn.append(f"RLRouteTrace = Lambda * RLRouteTrace + {rgate} * RtRoute_post * {pre_P};")
    if cfg.credit != 0 and cfg.credit_td:
        syn.append("RLCreditTrace = Lambda * RLCreditTrace + CreditL_post * "
                   + ("eFiltered;" if cfg.credit_trace == "eprop" else "ZFilter;"))
    if use_hebb:
        gate_h = " * Psi" if cfg.hebb_gate == "psi" else ""
        syn.append(f"RLHebbTrace = Lambda * RLHebbTrace + (HebbZ - HebbMean){gate_h} * ZFilter;")
    if use_cdrift:   # the gate times the noise score, as the drift's (psi - psibar) * pre * xi
        k = cfg.contrast_drift_centre
        centre = "" if k == 0.0 else (" - DevMean" if k == 1.0 else f" - {_f(k)} * DevMean")
        if cdrift_rate_neutral:   # minus the rate's share of the variance: F * z, F = mean dev^2 / mean z
            centre += " - DevMean / fmax(HebbMean, 1e-4) * HebbZ"
        syn.append(f"RLContrTrace = Lambda * RLContrTrace + ((HebbZ - HebbMean) * (HebbZ - HebbMean){centre})"
                   f" * {pre_P} * " + ("latchN;" if switch else "normXi;"))   # latch synapses: the switch credit
        if sn_contr:
            syn.append(f"RLContrRtrace = Lambda * RLContrRtrace + ((HebbZ - HebbMean) * (HebbZ - HebbMean){centre})"
                       f" * {pre_P} * normXiR;")
    if use_G:
        syn.append(f"RLNoiseGtrace = Lambda * RLNoiseGtrace + {g_score}{rgG};")
        if sn_grad:
            syn.append(f"RLNoiseGRtrace = Lambda * RLNoiseGRtrace - {c_grad} * {pre} * normXiR{rgG};")
    if use_eprop and cfg.eprop_window:
        syn.append("RLAcc += eFiltered;")
    elif use_eprop and cfg.eprop_etrace:
        syn.append("RLAcc = Lambda * RLAcc + eFiltered;")
    elif use_eprop:
        if cfg.eprop_broadcast:   # no feedback: every neuron's learning signal is the broadcast TD error itself
            syn.append("RLTrace = Lambda * RLTrace + eFiltered;")
        elif cfg.eprop_center_value and not cfg.eprop_center_td:   # separate traces: the policy and the critic part
            syn.append("RLTrace = Lambda * RLTrace + eFiltered * PG_post;")
            syn.append("RLValueTrace = Lambda * RLValueTrace + eFiltered * VE_post;")
        else:
            syn.append("RLTrace = Lambda * RLTrace + eFiltered * PG_post;" if cfg.eprop_value == 0 else
                       f"RLTrace = Lambda * RLTrace + eFiltered * (PG_post - {_f(cfg.eprop_value)} * VE_post);")
    if use_backprop:
        syn.append("RLBackTrace = Lambda * RLBackTrace + eFiltered * Back_post;")
    if use_wc:
        lam_wc = "ECLambda" if cfg.event_credit_lambda is not None else "Lambda"
        sig = "PropL" if cfg.event_credit_signal == "held" else "Back_post"
        syn.append(f"RLEventBackTrace = {lam_wc} * RLEventBackTrace + eFiltered * {sig};")
    if parts:   # the drift and gradient parts of the score, each scaled by its weight in the rule
        syn.append(f"PartPtrace = Lambda * PartPtrace + {_f(cfg.drift)} * (Psi - PsiBar) * {pre_P} * normXi;")
        # the drift part's eligibility increments without the TD error (what one state contributes to the trace)
        syn.append(f"AccPx += {_f(cfg.drift)} * (Psi - PsiBar) * {pre_P} * normXi;")
        syn.append(f"PartGtrace = Lambda * PartGtrace - {_f(cfg.gradient)} * PsiBar * {pre_G} * normXi;")
    if diag:
        syn.append(f"DiagGtrace = Lambda * DiagGtrace - PsiBar * {pre} * normXi;")
        syn.append(f"DiagG1trace = Lambda * DiagG1trace - {pre} * normXi;")
    if weight_noise and not exact:
        syn.append("NoiseTrace *= Alpha;")
    if slow_noise:
        syn.append("NoiseTraceL *= NoiseDL;")

    pre_vars, pre_var_vals, pre_dyn = [("ZFilter", "scalar")], {"ZFilter": 0.0}, "ZFilter *= Alpha;"
    if fn_pre:
        pre_vars.append(("ZSq", "scalar")); pre_var_vals["ZSq"] = 0.0
        pre_dyn += f"\nZSq = {_f(fn.decay)} * ZSq + {_f(1 - fn.decay)} * ZFilter * ZFilter;"
    if cfg.prune_unused_traces:
        syn = _prune_unused_eligibility(syn, vars_, var_vals,
                                        others=[pre_dyn, "\n".join(post_dyn), "\n".join(post_spike), pre_spike_syn])
        syn, pre_spike_syn = _prune_unused_noise_trace(syn, pre_spike_syn, vars_, var_vals,
                                                       others=[pre_dyn, "\n".join(post_dyn), "\n".join(post_spike)])
    model = {
        "params": params,
        "vars": vars_,
        "pre_vars": pre_vars,
        "post_vars": post_vars,
        "post_neuron_var_refs": [(k, "scalar") for k in post_refs],
        "pre_spike_code": "ZFilter += 1.0;",
        "pre_dynamics_code": pre_dyn,
        "post_spike_code": "\n".join(post_spike),
        "post_dynamics_code": "\n".join(post_dyn),
        "pre_spike_syn_code": pre_spike_syn,
        "synapse_dynamics_code": "\n".join(_normalise_traces(syn) if cfg.trace_norm else syn),
    }
    if pre_refs:
        model["pre_neuron_var_refs"] = [(k, "scalar") for k in pre_refs]
    if local_params or refrac_gated:   # per-synapse presynaptic trace
        if fn_pre:
            raise NotImplementedError("factor_norm with a presynaptic factor is not implemented with a per-synapse "
                                      "presynaptic trace (black-box or non-integrating refractory neurons)")
        import re
        if local_params:
            sub_params = lambda code: re.sub(r"\bRho\b", "Rho_post", re.sub(r"\bAlpha\b", "Alpha_post", code))
        else:
            sub_params = lambda code: code
        sub = lambda code: re.sub(r"\bZFilter\b", "ZFilterS", sub_params(code))
        decay = "Alpha_post" if local_params else "Alpha"
        # an input delivered while the postsynaptic neuron is refractory is discarded by it (RefracTime_post is the
        # value the neuron's next update tests)
        inp = "((RefracTime_post > 0.0) ? 0.0 : ZSpk)" if refrac_gated else "ZSpk"
        model["synapse_dynamics_code"] = (f"ZFilterS = {decay} * ZFilterS + {inp};\n"
                                          + sub(model["synapse_dynamics_code"]))
        model["post_dynamics_code"] = sub(model["post_dynamics_code"])
        model["post_spike_code"] = sub(model["post_spike_code"])
        model["pre_spike_code"] += "\nZSpk = 1.0;"
        model["pre_dynamics_code"] = "ZSpk = 0.0;\n" + model["pre_dynamics_code"]
        model["pre_vars"] = pre_vars + [("ZSpk", "scalar")]; pre_var_vals["ZSpk"] = 0.0
        model["vars"] = vars_ + [("ZFilterS", "scalar")]; var_vals["ZFilterS"] = 0.0
        if local_params:
            model["params"] = [p for p in params if p[0] != "Vthresh_post"]; param_vals.pop("Vthresh_post")
            post_refs.update({"Vthresh_post": "Thr", "Alpha_post": "AlphaEff", "Rho_post": "RhoJ"})
        model["post_neuron_var_refs"] = [(k, "scalar") for k in post_refs]
    if cfg.spike_event and latch is None:
        _make_spike_event(model, params, param_vals, vars_, var_vals, post_vars, post_var_vals, post_dyn, post_spike,
                          cfg, optimiser, td_lambda, dg_terms=[x for x in dg if "RLEventBackTrace" not in x],
                          local_params=local_params, refrac_gated=refrac_gated, spike_back=spike_back,
                          receive=use_wc, send_f=send_f)
    if hop_score and cfg.spike_event and latch is None:   # the -g p half of the score, every step (+g at the spike)
        model["synapse_dynamics_code"] = (model.get("synapse_dynamics_code", "")
                                          + f"\naddToPre(-g * BernP_post{send_f});").strip()
    if pivot_pot:   # every step (the event-driven rule keeps only this per-step line)
        model["synapse_dynamics_code"] = (model.get("synapse_dynamics_code", "") + "\n" + pivot_pot_line).strip()
    return dict(model=model, param_vals=param_vals, var_vals=var_vals,
                dynamic_params=["LogSynSig"] if (weight_noise and cfg.const_syn_sigma) else [],
                pre_var_vals=pre_var_vals, post_var_vals=post_var_vals,
                pre_neuron_var_refs=pre_refs, post_neuron_var_refs=post_refs)


def align_presyn_trace(kw, cfg):
    """rule.trace_aligned (2026-12-17): the per-step synapse code reads zbar(s - 1), the presynaptic trace whose
    spikes are in the postsynaptic state it pairs them with (GeNN: synapse code, then the neuron update). Applied to
    the finished model kwargs (after the latch / dual / plateau rewrites, which match the plain ZFilter strings).
    Shared trace: ZFilterPrev = ZFilter at the start of the presynaptic update (before the decay and the spike).
    Per-synapse trace (ZFilterS): its update moves after the terms. spike_event: the post-spike learning code too."""
    if not getattr(cfg, "trace_aligned", False):
        return
    import re as _re
    m = kw["model"]
    code = m.get("synapse_dynamics_code", "")
    if "ZFilterS" in code:
        lines = code.split("\n")
        k = [n for n, l in enumerate(lines) if l.startswith("ZFilterS = ")]
        assert len(k) == 1, "per-synapse trace update not found exactly once"
        upd = lines.pop(k[0])
        m["synapse_dynamics_code"] = "\n".join(lines + [upd])
        return
    # the per-step code and the post-spike learning code (spike_event: run in the synapse update after the neuron
    # update that emitted the post spike, so ZFilter already holds the presynaptic spike of that update too)
    changed = False
    for key in ("synapse_dynamics_code", "post_spike_syn_code"):
        if _re.search(r"\bZFilter\b", m.get(key, "")):
            m[key] = _re.sub(r"\bZFilter\b", "ZFilterPrev", m[key])
            changed = True
    if not changed or any(v[0] == "ZFilterPrev" for v in m.get("pre_vars", [])):
        return
    m["pre_dynamics_code"] = "ZFilterPrev = ZFilter;\n" + m.get("pre_dynamics_code", "")
    m["pre_vars"] = list(m["pre_vars"]) + [("ZFilterPrev", "scalar")]
    kw["pre_var_vals"] = dict(kw["pre_var_vals"])
    kw["pre_var_vals"]["ZFilterPrev"] = 0.0


def _make_spike_event(model, params, param_vals, vars_, var_vals, post_vars, post_var_vals, post_dyn, post_spike,
                      cfg, optimiser, td_lambda, *, dg_terms, local_params, refrac_gated, spike_back=False,
                      receive=False, send_f=""):
    """spike_event: replace the per-step synapse dynamics by work done only at postsynaptic spikes (in place).

    Per postsynaptic neuron, every step: SwK += SwLam * delta; SwLam *= l (the delta since its last spike, each
    weighted by the decay its synapses' traces have reached). At its spike: SwKp/SwLp/SwPsi snapshot them and they
    restart. Per incoming synapse at that spike (post_spike_syn_code): credit -T * SwKp, then T <- SwLp T + e with
    e = SwPsi * ZFilter, cost + C e, then a lazy Adam (or SGD) step on g. This equals the per-step spike_write
    (without epsA) for the trace and its credit; the optimiser differs (Adam, applied at the neuron's spikes).

    spike_back (sender): at the spike every incoming synapse also sends g to its presynaptic neuron (addToPre in the
    post-spike code; arrives as Back the next step), so the routed one-step hop costs nothing between spikes.
    event_credit (receiver, signal "back"): the routed arrivals credit this neuron's spike trace T on a second trace
    R <- l (R + Back T) (same l as T), w += lr * event_credit * delta * R. Between spikes T is the stored T times the
    decay, so R needs only per-neuron sums: SwK2 += SwLam * delta * SwB, then SwB += Back (before SwLam *= l); at
    the spike every synapse collects R SwKp + T SwK2p and sets R <- SwLp (R + T SwBp) before T's update."""
    if local_params or refrac_gated:
        raise NotImplementedError("spike_event needs the shared presynaptic trace (no per-synapse ZFilterS)")
    if dg_terms:
        raise ValueError(f"spike_event: other learning terms are on ({len(dg_terms)} TD terms)")
    if receive:
        if cfg.event_credit_signal != "back":
            raise NotImplementedError("spike_event + event_credit: only event_credit_signal 'back'")
        if cfg.event_credit_lambda is not None and cfg.event_credit_lambda != cfg.spike_write_lambda:
            raise ValueError("spike_event + event_credit: the routed trace shares SpkTrace's decay "
                             "(event_credit_lambda None or equal to spike_write_lambda)")
        if cfg.event_credit_mod != cfg.spike_write_mod:
            raise ValueError("spike_event + event_credit: event_credit_mod must equal spike_write_mod (one accumulator)")
    dense = [l.strip() for l in model.get("synapse_dynamics_code", "").split("\n")
             if "DeltaG" in l and "SCZ * e" not in l and "SpkTrace" not in l and "RLEventBackTrace" not in l]
    if dense:
        raise ValueError("spike_event: per-step learning terms remain (local objectives / regularisers): "
                         + " | ".join(dense)[:300])
    lam = cfg.spike_write_lambda if cfg.spike_write_lambda is not None else td_lambda
    b1, b2 = getattr(optimiser, "beta1", None), getattr(optimiser, "beta2", None)
    adam = b1 is not None and b2 is not None
    lr = float(getattr(optimiser, "alpha", 1e-3)) if optimiser is not None else 1e-3
    eps = float(getattr(optimiser, "epsilon", 1e-8)) if optimiser is not None else 1e-8
    pre_code = model.get("pre_spike_syn_code", "")
    keep = {"g"} | {n for n, *_ in vars_ if re.search(rf"\b{n}\b", pre_code)}
    vars_[:] = [(v[0], v[1]) if v[0] == "g" else v for v in vars_ if v[0] in keep]   # g: written here (own optimiser)
    for k in list(var_vals):
        if k not in keep:
            del var_vals[k]
    new_vars = ["SpT", "SwTL"] + (["SwM", "SwV"] if adam else []) + (["SwR"] if receive else [])
    for n in new_vars:
        vars_.append((n, "scalar")); var_vals[n] = 0.0
    for n in ("SwK", "SwLam", "SwKp", "SwLp", "SwPsi") + (("SwB", "SwK2", "SwBp", "SwK2p") if receive else ()):
        post_vars.append((n, "scalar")); post_var_vals[n] = 1.0 if n == "SwLam" else 0.0
    if receive:
        params.append(("ECc", "scalar")); param_vals["ECc"] = float(cfg.event_credit)
    for n, v in (("SWLam", float(lam)), ("SWc", float(cfg.spike_write)), ("SWCost", float(cfg.spike_cost_det)),
                 ("SWAlpha", lr), ("SWEps", eps)) + ((("SWB1", float(b1)), ("SWB2", float(b2))) if adam else ()):
        params.append((n, "scalar")); param_vals[n] = v
    mod_sw = ("(fabs(TdE_post + PRew_post) - AbsTd)" if cfg.spike_write_mod == "surprise"
              else "(TdE_post + PRew_post)")
    model["post_dynamics_code"] = (model.get("post_dynamics_code", "")
                                   + f"\nSwK += SwLam * {mod_sw};"
                                   + (f"\nSwK2 += SwLam * {mod_sw} * SwB;\nSwB += Back_post;" if receive else "")
                                   + "\nSwLam *= SWLam;")
    model["post_spike_code"] = (model.get("post_spike_code", "")
                                + "\nSwKp = SwK;\nSwLp = SwLam;\nSwPsi = Psi;\nSwK = 0.0;\nSwLam = 1.0;"
                                + ("\nSwK2p = SwK2;\nSwBp = SwB;\nSwK2 = 0.0;\nSwB = 0.0;" if receive else ""))
    step = """const scalar e = SwPsi * ZFilter;
const scalar grad = -SWc * SpT * SwKp + SWCost * COSTSCALEe;   // DeltaG convention: descended
SpT = SwLp * SpT + e;
const scalar nowS = rint(t / dt);
const scalar dS = fmax(nowS - SwTL, 1.0);
SwTL = nowS;
"""
    if receive:   # routed one-step credit on the spike trace (before T's update)
        step = step.replace("SWCost * COSTSCALEe;   // DeltaG convention: descended\n",
                            "SWCost * COSTSCALEe   // DeltaG convention: descended\n"
                            "    - ECc * (SwR * SwKp + SpT * SwK2p);\nSwR = SwLp * (SwR + SpT * SwBp);\n")
    step = step.replace("COSTSCALE", ("AbsTd * " if cfg.spike_cost_abs_td else "") + _floor_gate(cfg))
    if adam:
        step += """if (dS > 1.0 && SwV > 0.0) {   // the zero-gradient steps since the last update: momentum only
    const scalar r = SWB1 / sqrt(SWB2);
    g -= SWAlpha * (r * (1.0 - pow(r, dS - 1.0)) / (1.0 - r)) * SwM / (sqrt(SwV) + SWEps);
}
SwM = pow(SWB1, dS) * SwM + (1.0 - SWB1) * grad;
SwV = pow(SWB2, dS) * SwV + (1.0 - SWB2) * grad * grad;
g -= SWAlpha * SwM / (sqrt(SwV) + SWEps);"""
    else:
        step += "g -= SWAlpha * grad;"
    if cfg.relevance_prop_learn:   # relevance-gated step size (the neuron's propagated relevance)
        step = step.replace("SWAlpha *", "SWAlpha * RelLG_post *")
    if cfg.relevance_pivot_learn:   # relevance-gated step size, 2 R / (R + half)
        step = step.replace("SWAlpha *", "SWAlpha * RpLG_post *")
    if cfg.relevance_rank_learn:   # rank-gated step size (R~ in [0, 2), 1 = average)
        step = step.replace("SWAlpha *", "SWAlpha * RkR_post *")
    if spike_back:   # the routed one-step hop: this spike through each incoming weight (before this update)
        step = f"addToPre(g{send_f});\n" + step
    model["post_spike_syn_code"] = step
    model.pop("synapse_dynamics_code", None)
    model["vars"] = vars_
    model["params"] = params
    model["post_vars"] = post_vars
