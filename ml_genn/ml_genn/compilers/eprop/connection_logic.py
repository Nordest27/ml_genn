"""Helpers for choosing and building the weight-update model for a
connection, given its role (feedback / hidden / output) and the
compiler's configuration (RL vs supervised, feedback type, etc.).

This replaces the large if/elif ladder that used to live inline in
`EPropCompiler.build_weight_update_model`.
"""

import numpy as np

from .variants import FeedbackType, FeedbackRule, HiddenRule, OutputRule, rule_for_population
from .models import get_hidden_model, get_output_model, get_feedback_model
from .hidden_rule import build_td_hidden_model
from ...neurons import AdaptiveLeakyIntegrateFire, BlackBoxALIF, LeakyIntegrateFire
from ...utils.model import WeightUpdateModel


def _build_rl_feedback_wum(conn, connect_snippet, compiler, compile_state,
                           target_pop, alpha):
    """Feedback connections (conn.is_feedback) under the RL / TD(lambda)
    configuration. Dispatches on the connection's name suffix and whether
    its target is a policy head.
    """
    name = conn.name

    if name.endswith("tde_transport"):
        compile_state.tde_transport_connections.append(conn)
        # the transported TD error: the value head's E, or its original-unit TD error when only the head's
        # values are transformed (value_transform "sqrt_head")
        source = "TdBroadcast" if getattr(compiler, "value_transform", None) == "sqrt_head" else "E"
        return WeightUpdateModel(
            model=get_feedback_model(FeedbackRule.RANDOM_ERROR),
            var_vals={"g": connect_snippet.weight},
            post_neuron_var_refs={"E_post": source})

    if name.endswith("policy_reward"):
        compile_state.policy_reward_connections.append(conn)
        return WeightUpdateModel(
            model=get_feedback_model(FeedbackRule.RANDOM_ERROR),
            var_vals={"g": connect_snippet.weight},
            post_neuron_var_refs={"E_post": "PRew"})

    if name.endswith("pert_eps_feedback"):
        compile_state.pert_eps_transport_connections.append(conn)
        return WeightUpdateModel(
            model=get_feedback_model(FeedbackRule.RANDOM_ERROR),
            var_vals={"g": connect_snippet.weight},
            post_neuron_var_refs={"E_post": "PertEpsTrace"})

    if target_pop in compiler.policy_heads:
        if name.endswith("policy_feedback"):
            compile_state.policy_feedback_connections.append(conn)
            post_var_name = "PG"
        elif name.endswith("policy_regularisation"):
            compile_state.policy_regularisation_connections.append(conn)
            post_var_name = "E"
        else:
            raise ValueError(f"Unrecognised policy feedback connection name: {name}")

        return WeightUpdateModel(
            model=get_feedback_model(FeedbackRule.POLICY_ADAPTIVE),
            param_vals={"Alpha": alpha, "Lambda": compiler.readout_td_lambda},
            var_vals={"g": connect_snippet.weight, "DeltaG": 0.0, "RLTrace": 0.0},
            pre_var_vals={"ZFilter": 0.0},
            post_neuron_var_refs={"E_post": "E", "PG_post": "PG",
                                 "TdE_post": "TdE", "F_post": post_var_name})

    # Value-head feedback
    if name.endswith("value_feedback"):
        compile_state.value_feedback_connections.append(conn)
        post_var_name = "E"
    elif name.endswith("value_regularisation"):
        compile_state.value_regularisation_connections.append(conn)
        post_var_name = "ValReg"
    else:
        raise ValueError(f"Unrecognised value feedback connection name: {name}")

    return WeightUpdateModel(
        model=get_feedback_model(FeedbackRule.VALUE_ADAPTIVE),
        param_vals={"RetE": compiler.value_feedback_ret_e, "Alpha": alpha,
                    "GammaLambda": compiler.gamma_lambda},
        var_vals={"g": connect_snippet.weight, "DeltaG": 0.0, "RLTrace": 0.0},
        pre_var_vals={"ZFilter": 0.0},
        post_neuron_var_refs={"E_post": "E", "ValReg_post": "ValReg", "F_post": post_var_name})


def _build_supervised_feedback_wum(conn, connect_snippet, compiler, compile_state, alpha):
    """Feedback connection under plain (non-RL) adaptive e-prop."""
    compile_state.feedback_connections.append(conn)
    return WeightUpdateModel(
        model=get_output_model(OutputRule.SUPERVISED_ADAPTIVE_FEEDBACK),
        param_vals={"Alpha": alpha},
        var_vals={"g": connect_snippet.weight, "DeltaG": 0.0},
        pre_var_vals={"ZFilter": 0.0},
        post_neuron_var_refs={"E_post": "E"})


def build_feedback_wum(conn, connect_snippet, compiler, compile_state, target_pop, alpha):
    """Entry point for any connection with conn.is_feedback == True."""
    if compiler.gamma_lambda is not None:
        return _build_rl_feedback_wum(conn, connect_snippet, compiler,
                                      compile_state, target_pop, alpha)
    return _build_supervised_feedback_wum(conn, connect_snippet, compiler,
                                          compile_state, alpha)


def build_plastic_inhibition_wum(cfg, weight, dt, target_neuron=None):
    """I -> E synapses with anti-Hebbian inhibitory plasticity (PlasticInhibitionConfig): |g| += eta * x_pre *
    (y_post - y0), applied directly every timestep, g kept <= 0. No DeltaG, so the optimiser leaves it alone."""
    decay = float(np.exp(-dt / cfg.tau))
    y0 = cfg.rate * (dt / 1000.0) / (1.0 - decay)        # mean post trace at the target rate
    model = {
        "params": [("Eta", "scalar"), ("Decay", "scalar"), ("Y0", "scalar")],
        "vars": [("g", "scalar")],
        "pre_vars": [("XTrace", "scalar")],
        "post_vars": [("YTrace", "scalar")],
        "pre_spike_code": "XTrace += 1.0;",
        "pre_dynamics_code": "XTrace *= Decay;",
        "post_spike_code": "YTrace += 1.0;",
        "post_dynamics_code": "YTrace *= Decay;",
        "pre_spike_syn_code": "addToPost(g);",
        "synapse_dynamics_code": "g = fmin(0.0, g - Eta * XTrace * (YTrace - Y0));",
    }
    w_max = cfg.w_max
    if cfg.w_max_rel is not None:
        mean = getattr(weight, "mean", None)
        if mean is None:
            mean = float(np.mean(np.abs(weight)))
        w_max = cfg.w_max_rel * abs(float(mean))
    floor = "" if w_max is None else f"g = fmax(g, {-float(w_max)!r});"
    param_vals = {"Eta": cfg.eta, "Decay": decay, "Y0": y0}
    pre_var_vals, post_var_vals = {"XTrace": 0.0}, {"YTrace": 0.0}
    if cfg.mode == "covariance":
        # running means start at the trace of a ~10 Hz neuron, so the first seconds do not see a large covariance
        start = 10.0 * (dt / 1000.0) / (1.0 - decay)
        model["params"].append(("MeanDecay", "scalar"))
        model["pre_vars"].append(("XMean", "scalar"))
        model["post_vars"].append(("YMean", "scalar"))
        model["pre_dynamics_code"] += "\nXMean = MeanDecay * XMean + (1.0 - MeanDecay) * XTrace;"
        model["post_dynamics_code"] += "\nYMean = MeanDecay * YMean + (1.0 - MeanDecay) * YTrace;"
        model["synapse_dynamics_code"] = "g = fmin(0.0, g - Eta * (XTrace - XMean) * (YTrace - YMean));"
        param_vals["MeanDecay"] = float(np.exp(-dt / cfg.tau_mean))
        pre_var_vals["XMean"], post_var_vals["YMean"] = start, start
    post_refs = {}
    if cfg.mode in ("psi", "psi_fast"):
        if not isinstance(target_neuron, AdaptiveLeakyIntegrateFire):
            raise ValueError(f"plastic inhibition '{cfg.mode}' mode needs an ALIF target")
        # the hidden rule's pseudo-derivative and its running mean, computed here from the postsynaptic state
        model["params"] += [("Vthresh_post", "scalar"), ("PsiTarget", "scalar"), ("PsiBarDecay", "scalar")]
        model["post_vars"] += [("Psi", "scalar"), ("PsiBar", "scalar")]
        post_refs = {"V_post": "V", "A_post": "A", "Beta_post": "Beta", "RefracTime_post": "RefracTime"}
        model["post_neuron_var_refs"] = [(k, "scalar") for k in post_refs]
        model["post_dynamics_code"] += """
if (RefracTime_post > 0.0) {
    Psi = 0.0;
}
else {
    Psi = (1.0 / Vthresh_post) * 0.3 * fmax(0.0, 1.0 - fabs((V_post - (Vthresh_post + (Beta_post * A_post))) / Vthresh_post));
}
PsiBar = PsiBarDecay * PsiBar + (1.0 - PsiBarDecay) * Psi;"""
        psi = "Psi" if cfg.mode == "psi_fast" else "PsiBar"
        model["synapse_dynamics_code"] = f"g = fmin(0.0, g - Eta * XTrace * ({psi} - PsiTarget));"
        param_vals.update({"Vthresh_post": target_neuron.v_thresh, "PsiTarget": cfg.psi_target,
                           "PsiBarDecay": cfg.psibar_decay})
        post_var_vals.update({"Psi": 0.0, "PsiBar": cfg.psi_target})
    if cfg.scaling > 0:
        # local synaptic scaling: the synapse's own weight and two variables of its postsynaptic neuron
        model["params"].append(("EtaS", "scalar"))
        param_vals["EtaS"] = cfg.scaling
        post_refs.update({"InhAvg_post": "InhAvg", "InhTarget_post": "InhTarget"})
        model["post_neuron_var_refs"] = [(k, "scalar") for k in post_refs]
        model["synapse_dynamics_code"] += (
            "\nif (InhTarget_post > 0.0) {\n"
            "    g *= fmax(0.0, 1.0 - EtaS * (InhAvg_post - InhTarget_post) / InhTarget_post);\n"
            "}")
    if floor:
        model["synapse_dynamics_code"] += "\n" + floor
    return WeightUpdateModel(model=model, param_vals=param_vals, var_vals={"g": weight},
                             pre_var_vals=pre_var_vals, post_var_vals=post_var_vals,
                             post_neuron_var_refs=post_refs)


_FROZEN_SET_SIG = "const scalar SynSig = exp(LogSynSig);"
_FROZEN_IGNORED = ("NoiseTrace += eps;", "FreshEps += eps;", "ProxyFlag1 = 1.0;", "NoiseTrace += epsT;",
                   "FreshEps += epsT;")


def _frozen_transmission(kw):
    """The forward transmission of hidden-rule model `kw` when its weights never change, as (code, needs): code is
    the static presynaptic spike code (exactly what the rule's spike code delivers to the postsynaptic neuron),
    `needs` the parameters / neuron variables it reads. None and the reason when the form is not one this knows."""
    stmts = [st.strip() + ";" for st in kw["model"].get("pre_spike_syn_code", "").replace("\n", " ").split(";")
             if st.strip()]
    stmts = [st for st in stmts if st not in _FROZEN_IGNORED]          # trace bookkeeping: not transmitted
    if stmts == ["addToPost(g);"]:
        return "addToPost(g);", (), None
    soma = ["const scalar eps = SynSig * SynSig * Noise1 / (NoiseAmp_post + 1e-12);", "addToPost(g);"]
    if stmts in ([_FROZEN_SET_SIG] + soma, soma):                      # soma noise: the neuron injects it
        return "addToPost(g);", (), None
    if stmts == [_FROZEN_SET_SIG, "const scalar eps = SynSig * Noise1;", "addToPost(g + eps);"]:
        if "LogSynSig" not in kw["param_vals"]:
            return None, None, "the weight noise's LogSynSig is a per-synapse variable (const_syn_sigma off)"
        return f"{_FROZEN_SET_SIG}\naddToPost(g + SynSig * Noise1);", ("LogSynSig", "Noise1"), None
    return None, None, "its spike code is not a known transmission form"


def freeze_hidden_wum(kw, weight):
    """A static weight-update model with the same forward transmission as hidden-rule model `kw` (and the same
    running rate FAvg, which the logs read), for a connection whose optimiser has a zero learning rate: no
    eligibility traces, no gradient, no optimiser. Returns (WeightUpdateModel or None, reason)."""
    from pygenn import VarAccess
    code, needs, why = _frozen_transmission(kw)
    if code is None:
        return None, why
    params, param_vals, dynamic = [], {}, []
    if "LogSynSig" in needs:
        params.append(("LogSynSig", "scalar"))
        param_vals["LogSynSig"] = kw["param_vals"]["LogSynSig"]
        if "LogSynSig" in kw.get("dynamic_params", []):
            dynamic.append("LogSynSig")
    model = {"params": params, "vars": [("g", "scalar", VarAccess.READ_ONLY)], "pre_spike_syn_code": code}
    post_refs = {"Noise1": kw["post_neuron_var_refs"]["Noise1"]} if "Noise1" in needs else {}
    if post_refs:
        model["post_neuron_var_refs"] = [(k, "scalar") for k in post_refs]
    post_var_vals = {}
    if any(v[0] == "FAvg" for v in kw["model"].get("post_vars", [])):   # the logged running rate, as the rule keeps it
        model["params"].append(("AlphaFAv", "scalar"))
        param_vals["AlphaFAv"] = kw["param_vals"]["AlphaFAv"]
        model["post_vars"] = [("FAvg", "scalar")]
        model["post_spike_code"] = "FAvg += (1.0 - AlphaFAv);"
        model["post_dynamics_code"] = "FAvg *= AlphaFAv;"
        post_var_vals["FAvg"] = kw["post_var_vals"].get("FAvg", 0.0)
    wum = WeightUpdateModel(model=model, param_vals=param_vals, var_vals={"g": weight},
                            post_var_vals=post_var_vals, post_neuron_var_refs=post_refs)
    for name in dynamic:
        wum.set_param_dynamic(name)
    wum.frozen = True
    return wum, None


def build_hidden_wum(conn, connect_snippet, compiler, compile_state, target_neuron, alpha):
    """Weight-update model for a connection targeting a hidden LIF/ALIF neuron."""
    if conn in compiler.plastic_inhibition:
        return build_plastic_inhibition_wum(compiler.plastic_inhibition[conn], connect_snippet.weight, compiler.dt,
                                            target_neuron)
    if isinstance(target_neuron, LeakyIntegrateFire):
        return WeightUpdateModel(
            model=get_hidden_model(HiddenRule.LIF),
            param_vals={"CReg": compiler.c_reg, "Alpha": alpha,
                        "FTarget": (compiler.f_target * compiler.dt) / 1000.0,
                        "AlphaFAv": np.exp(-compiler.dt / compiler.tau_reg),
                        "Vthresh_post": target_neuron.v_thresh},
            var_vals={"g": connect_snippet.weight, "eFiltered": 0.0,
                      "DeltaG": 0.0, "NoiseTrace": 0.0, "RLNoiseTrace": 0.0},
            pre_var_vals={"ZFilter": 0.0},
            post_var_vals={"Psi": 0.0, "FAvg": 0.0},
            post_neuron_var_refs={"RefracTime_post": "RefracTime", "V_post": "V",
                                 "E_post": "E", "Ebase_post": "Ebase", "Noise": "Noise"})

    # AdaptiveLeakyIntegrateFire
    # A synapse group has one presynaptic target. Hidden -> hidden synapses that send the backward gradient
    # signal target ISynBack; all others keep ISynPertEps (the hidden rule sends nothing there).
    rule = compiler.rule_for(conn.target()) if compiler.gamma_lambda is not None else compiler.hidden_rule
    send_back = (compiler.gamma_lambda is not None and rule.backprop != 0 and rule.backprop_source == "weights"
                 and isinstance(conn.source().neuron, AdaptiveLeakyIntegrateFire))
    if (compiler.gamma_lambda is not None and rule.latch_write_back and rule.latch_write != 0
            and type(target_neuron).__name__ == "LatchLIF"
            and type(conn.source().neuron).__name__ in ("AdaptiveLeakyIntegrateFire", "LatchLIF")
            and compiler.rule_for(conn.source()).event_credit != 0):   # the latch's switches, one step back
        send_back = True
    if (compiler.gamma_lambda is not None and rule.spike_back
            and isinstance(target_neuron, AdaptiveLeakyIntegrateFire)
            and type(conn.source().neuron).__name__ in ("AdaptiveLeakyIntegrateFire", "LatchLIF")
            and compiler.rule_for(conn.source()).event_credit != 0):   # ordinary spikes, one step back
        send_back = True
    if (compiler.gamma_lambda is not None and rule.prop_back
            and type(conn.source().neuron).__name__ in ("AdaptiveLeakyIntegrateFire", "LatchLIF")
            and compiler.rule_for(conn.source()).event_credit != 0):   # the decayed learning signal, one step back
        send_back = True
    if (compiler.gamma_lambda is not None and (rule.relevance_pivot or rule.relevance_pivot_source)
            and isinstance(target_neuron, AdaptiveLeakyIntegrateFire)
            and isinstance(conn.source().neuron, AdaptiveLeakyIntegrateFire)
            and compiler.rule_for(conn.source()).relevance_pivot):   # pivotal-spike relevance, at the source's spikes
        send_back = True
        src_mode = compiler.rule_for(conn.source()).relevance_pivot_mode
        if src_mode != rule.relevance_pivot_mode:   # how the check is sent is the sender's (R's owner) choice
            from dataclasses import replace as _replace
            rule = _replace(rule, relevance_pivot_mode=src_mode)
    if (compiler.gamma_lambda is not None and (rule.relevance_rank or rule.relevance_rank_source)
            and isinstance(target_neuron, AdaptiveLeakyIntegrateFire)
            and isinstance(conn.source().neuron, AdaptiveLeakyIntegrateFire)
            and compiler.rule_for(conn.source()).relevance_rank):   # relevance traces, at the source's spikes
        send_back = True
    if send_back:
        compile_state.backprop_connections.append(conn)
    elif compiler.gamma_lambda is not None:
        compile_state.pert_eps_transport_connections.append(conn)
    # adaptation decay of the TARGET neuron (the eligibility's epsilonA follows the postsynaptic adaptation)
    dual = type(target_neuron).__name__ == "DualWeightLIF"
    latch = type(target_neuron).__name__ == "LatchLIF"
    tau_a = None if (dual or latch) else getattr(target_neuron, "tau_adapt", None)
    if tau_a is None and not (dual or latch):
        tau_a = compile_state._tau_adapt
    if latch:
        tau_a = target_neuron.tau_p                 # the eligibility's epsP decays with the latch
    rho = float(np.exp(-compiler.dt / float(tau_a))) if tau_a is not None else 0.0   # dual: no adaptation
    base_params = {"CReg": compiler.c_reg, "Alpha": alpha, "Rho": rho,
                  "FTarget": (compiler.f_target * compiler.dt) / 1000.0,
                  "AlphaFAv": np.exp(-compiler.dt / compiler.tau_reg),
                  "Vthresh_post": target_neuron.v_thresh}

    if compiler.gamma_lambda is None:
        if dual or latch:
            raise NotImplementedError("dual-weight LIF: RL hidden rules only (gamma_lambda)")
        return WeightUpdateModel(
            model=get_hidden_model(HiddenRule.ALIF),
            param_vals={**base_params, "Beta_post": target_neuron.beta},
            var_vals={"g": connect_snippet.weight, "eFiltered": 0.0,
                      "DeltaG": 0.0, "epsilonA": 0.0},
            pre_var_vals={"ZFilter": 0.0},
            post_var_vals={"Psi": 0.0, "FAvg": 0.0},
            post_neuron_var_refs={"RefracTime_post": "RefracTime", "V_post": "V",
                                 "A_post": "A", "E_post": "E"})

    kw = build_td_hidden_model(
        rule, c_reg=compiler.c_reg, alpha=alpha, rho=rho, readout_kappa=compiler.readout_kappa(),
        f_target=(compiler.f_target * compiler.dt) / 1000.0,
        alpha_fav=np.exp(-compiler.dt / compiler.tau_reg),
        v_thresh=target_neuron.v_thresh,
        td_lambda=rule.trace_lambda if rule.trace_lambda is not None else compiler.td_lambda, send_back=send_back,
        local_params=isinstance(target_neuron, BlackBoxALIF),
        refrac_gated=((isinstance(target_neuron, AdaptiveLeakyIntegrateFire) or dual or latch)
                      and target_neuron.tau_refrac is not None and not target_neuron.integrate_during_refrac),
        latch=({"theta_p": target_neuron.theta_p, "s": target_neuron.s, "tau_p": target_neuron.tau_p,
               "dt": compiler.dt} if latch else None),
        optimiser=compiler._population_optimisers.get(conn.target(), compiler._optimiser))
    spike_event = bool(getattr(rule, "spike_event", False)) and not latch   # applies its own optimiser at spikes
    kw["var_vals"]["g"] = connect_snippet.weight
    if dual:
        retarget_dual_synapse(kw)
    if latch:
        retarget_latch_synapse(kw)
    if getattr(rule, "jacobian_latch_learn", False) and type(target_neuron).__name__ in ("PlateauALIF", "LatchLIF"):
        if spike_event:
            raise NotImplementedError(f"{conn.name}: jacobian_latch_learn needs the per-step rule (not spike_event)")
        # LatchLIF: the switch sensitivity is its exported Phi = sigmoid' / S of the latch gate (dP/dVd up to 1 - Rho)
        retarget_plateau_learn(kw, float(rule.jacobian_tag_decay), slope="Phi" if latch else "PSlope")
    from .hidden_rule import align_presyn_trace
    align_presyn_trace(kw, rule)   # after every rewrite above (they match the plain ZFilter strings)
    optimiser = compiler._population_optimisers.get(conn.target(), compiler._optimiser)
    if (compiler.freeze_zero_lr and getattr(optimiser, "alpha", None) == 0.0) or conn in compiler.frozen_connections:
        # a zero learning rate: the weights never change, so only the forward transmission is built
        why = ("activity rewiring changes the connectivity" if compiler.activity_rewiring is not None
               else "deep rewiring changes the connectivity" if conn in compiler.deep_r_conns
               else "it sends the backward signal (addToPre)" if send_back else None)
        frozen, why = (None, why) if why else freeze_hidden_wum(kw, connect_snippet.weight)
        if frozen is not None:
            return frozen
        if conn in compiler.frozen_connections and getattr(optimiser, "alpha", None) != 0.0:
            # (2026-12-23) the kept plastic model trains with the population's optimiser: a frozen_connections entry
            # would silently keep learning. Freeze through a zero-lr optimiser on the target population instead
            raise NotImplementedError(f"frozen_connections: {conn.name} cannot be built static ({why}) and its "
                                      f"optimiser has lr {getattr(optimiser, 'alpha', None)}: give the target "
                                      f"population a zero-lr optimiser (population_optimisers) instead")
        print(f"[frozen] {conn.name}: lr 0 but the plastic model is kept ({why})")
    event = spike_event
    if rule.event_driven and not spike_event:
        from .event_rule import make_event_driven, event_supported
        from .event_eprop import make_event_driven_eprop, eprop_supported
        lam = rule.trace_lambda if rule.trace_lambda is not None else compiler.td_lambda
        optimiser = compiler._population_optimisers.get(conn.target(), compiler._optimiser)
        num_post = int(np.prod(conn.target().shape))
        why = None
        if compiler.full_batch_size != 1 or compiler.episodic:
            why = "batch size 1 and no episodic trace resets are required"
        elif event_supported(kw, rule) is None:
            make_event_driven(kw, window=rule.event_driven, num_post=num_post, alpha=alpha, lam=lam,
                              log_syn_sigma=rule.log_syn_sigma, optimiser=optimiser, check=rule.event_check)
            event = True
        elif eprop_supported(kw, rule) is None:
            make_event_driven_eprop(kw, rule=rule, window=rule.event_driven, num_post=num_post, alpha=alpha, lam=lam,
                                    kappa=kw["param_vals"].get("Kappa", alpha), optimiser=optimiser,
                                    check=rule.event_check)
            event = True
        else:
            why = f"{event_supported(kw, rule)}; e-prop: {eprop_supported(kw, rule)}"
        if not event:
            print(f"[event_driven] {conn.name}: per-step rule kept ({why})")
    dynamic = kw.pop("dynamic_params", [])
    wum = WeightUpdateModel(**kw)
    for name in dynamic:          # dynamic: read at run time, so the compiler cannot constant-fold expressions of it
        wum.set_param_dynamic(name)
    wum.optimiser_inside = event   # the event-driven model applies its own optimiser (no custom update)
    return wum


def _register_symmetric_feedback(conn, compiler, compile_state, target_pop):
    """When feedback_type == symmetric, the forward output connection
    itself doubles as the feedback path, so register it as such.
    """
    if conn.is_feedback:
        return
    if compiler.gamma_lambda is None:
        compile_state.feedback_connections.append(conn)
    elif target_pop in compiler.policy_heads:
        compile_state.policy_feedback_connections.append(conn)
    else:
        compile_state.value_feedback_connections.append(conn)


def build_output_wum(conn, connect_snippet, compiler, compile_state, target_pop, alpha):
    """Weight-update model for a connection targeting a readout population."""
    symmetric = (compiler.feedback_type == FeedbackType.SYMMETRIC.value)

    if compiler.gamma_lambda is not None:
        if target_pop in compiler.policy_heads:
            rule = OutputRule.POLICY_SYMMETRIC if symmetric else OutputRule.POLICY_RANDOM
            wum = WeightUpdateModel(
                model=get_output_model(rule),
                param_vals={"Alpha": alpha, "Lambda": compiler.readout_td_lambda},
                var_vals={"g": connect_snippet.weight, "DeltaG": 0.0, "RLTrace": 0.0},
                pre_var_vals={"ZFilter": 0.0},
                post_neuron_var_refs={"E_post": "E", "PG_post": "PG", "TdE_post": "TdE"})
        else:
            rule = OutputRule.VALUE_SYMMETRIC if symmetric else OutputRule.VALUE_RANDOM
            wum = WeightUpdateModel(
                model=get_output_model(rule),
                param_vals={"RetE": 0.0, "Alpha": alpha, "GammaLambda": (compiler.gamma if getattr(compiler, "value_trace_decay", None) is None
                                                                     else compiler.value_trace_decay)},
                var_vals={"g": connect_snippet.weight, "DeltaG": 0.0, "RLTrace": 0.0},
                pre_var_vals={"ZFilter": 0.0},
                post_neuron_var_refs={"E_post": "E", "ValReg_post": "ValReg"})
    else:
        rule = OutputRule.SUPERVISED_SYMMETRIC if symmetric else OutputRule.SUPERVISED_RANDOM
        wum = WeightUpdateModel(
            model=get_output_model(rule),
            param_vals={"Alpha": alpha},
            var_vals={"g": connect_snippet.weight, "DeltaG": 0.0},
            pre_var_vals={"ZFilter": 0.0},
            post_neuron_var_refs={"E_post": "E"})

    if symmetric:
        _register_symmetric_feedback(conn, compiler, compile_state, target_pop)

    return wum


def retarget_dual_synapse(kw):
    """A hidden-rule synapse onto an ml_genn.neurons.DualWeightLIF (voltage or threshold synapse): the threshold is
    Vthresh - M and M does not depend on the neuron's own spikes, so e-prop's adaptation eligibility epsilonA is
    identically 0 and every ALIF term reduces to its exact form (e = Psi * ZFilter; the threshold synapses' ZFilter
    decays with AlphaM, set by the compiler). Edits the WeightUpdateModel keyword arguments in place."""
    import re
    model = kw["model"]
    for key, code in list(model.items()):
        if not isinstance(code, str):
            continue
        if "ShadowA_post" in code:
            raise NotImplementedError("dual-weight LIF: the shadow is not supported")
        code = code.replace("Beta_post * A_post", "(-M_post)")
        code = code.replace("const scalar epsA = epsilonA;", "const scalar epsA = 0.0;")
        code = re.sub(r"Beta_post \* epsA", "0.0", code)
        code = "\n".join(l for l in code.split("\n") if not l.strip().startswith("epsilonA = "))
        if re.search(r"\b(A_post|Beta_post|epsilonA)\b", code):
            raise RuntimeError(f"dual-weight LIF: an ALIF adaptation reference is left in the synapse's {key}")
        model[key] = code
    model["vars"] = [v for v in model.get("vars", []) if v[0] != "epsilonA"]
    kw.get("var_vals", {}).pop("epsilonA", None)
    refs = dict(kw.get("post_neuron_var_refs", {}))
    refs.pop("A_post", None)
    refs.pop("Beta_post", None)
    refs["M_post"] = "M"
    kw["post_neuron_var_refs"] = refs
    model["post_neuron_var_refs"] = [r for r in model.get("post_neuron_var_refs", [])
                                     if r[0] not in ("A_post", "Beta_post")] + [("M_post", "scalar")]



def retarget_plateau_learn(kw, lam, slope="PSlope"):
    """jacobian_latch_learn (latch toy "+L"): a synapse onto a PlateauALIF learns its e-prop term with the plateau
    switch eligibility, JacE <- lam JacE + (1 - lam) PSlope_post ZFilter (held like the jacobian tag; lam 0: the
    instantaneous PSlope ZFilter), in place of eFiltered in RLTrace. The other terms are unchanged."""
    model = kw["model"]
    code = model["synapse_dynamics_code"]
    old = "RLTrace = Lambda * RLTrace + eFiltered * PG_post;"
    if old not in code:
        raise NotImplementedError("jacobian_latch_learn: the plain e-prop trace line was not found (value / broadcast "
                                  "e-prop variants are not supported)")
    upd = (f"JacE = {lam!r} * JacE + {1.0 - lam!r} * {slope}_post * ZFilter;" if lam > 0.0
           else f"JacE = {slope}_post * ZFilter;")
    model["synapse_dynamics_code"] = code.replace(old, upd + "\nRLTrace = Lambda * RLTrace + JacE * PG_post;")
    model["vars"] = list(model["vars"]) + [("JacE", "scalar")]
    kw["var_vals"] = dict(kw["var_vals"]); kw["var_vals"]["JacE"] = 0.0
    refs = dict(kw.get("post_neuron_var_refs", {}))
    if f"{slope}_post" not in refs:
        refs[f"{slope}_post"] = slope
        model["post_neuron_var_refs"] = list(model.get("post_neuron_var_refs", [])) + [(f"{slope}_post", "scalar")]
    kw["post_neuron_var_refs"] = refs


def retarget_latch_synapse(kw):
    """A hidden-rule synapse onto an ml_genn.neurons.LatchLIF: threshold Vthresh - Kappa P; e-prop's eligibility
    becomes the exact latch form e = Psi (ZFilter + Kappa epsP), epsP <- (Rho + (1 - Rho) Kappa Phi) epsP
    + (1 - Rho) Phi ZFilter (epsilonA holds epsP; Rho is the latch's decay, set by the compiler). Terms that use only
    ZFilter (drift, G) keep it, as they do for ALIF."""
    import re
    model = kw["model"]
    for key, code in list(model.items()):
        if not isinstance(code, str):
            continue
        if "ShadowA_post" in code:
            raise NotImplementedError("latch LIF: the shadow is not supported")
        if "vregP" in code and "epsA" in code:
            raise NotImplementedError("latch LIF: vreg_gradient is not supported")
        code = code.replace("const scalar e = Psi * ZFilter - Psi * Beta_post * epsA;",
                            "const scalar e = Psi * ZFilter + Psi * Kappa_post * epsA;")
        code = code.replace("epsilonA = Psi * ZFilter + (Rho * epsA) - Psi * Beta_post * epsA;",
                            "epsilonA = (Rho + (1.0 - Rho) * Kappa_post * Phi_post) * epsA + (1.0 - Rho) * Phi_post * ZFilter;")
        code = code.replace("(ZFilter - Beta_post * epsA)", "(ZFilter + Kappa_post * epsA)")
        code = code.replace("Beta_post * A_post", "(-Kappa_post * PThr_post)")
        if re.search(r"\b(A_post|Beta_post)\b", code):
            raise RuntimeError(f"latch LIF: an ALIF adaptation reference is left in the synapse's {key}")
        model[key] = code
    refs = dict(kw.get("post_neuron_var_refs", {}))
    refs.pop("A_post", None); refs.pop("Beta_post", None)
    refs.update({"Kappa_post": "Kappa", "PThr_post": "PThr", "Phi_post": "Phi"})
    kw["post_neuron_var_refs"] = refs
    added = ("Kappa_post", "PThr_post", "Phi_post")     # (the Stein latch trace may already reference Kappa)
    model["post_neuron_var_refs"] = [r for r in model.get("post_neuron_var_refs", [])
                                     if r[0] not in ("A_post", "Beta_post") + added] + [(k, "scalar") for k in added]
