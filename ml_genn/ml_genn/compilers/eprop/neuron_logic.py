"""Helpers for building per-neuron GeNN model modifications for e-prop.

These were previously all inlined in one long `build_neuron_model` method.
Splitting them up means each policy-head flavour, output flavour, and hidden
flavour is independently readable and testable.
"""

import numpy as np

from .variants import PolicyType, as_policy_type

# tde_fixed (2026-12-21, table teacher): when set, every neuron's TdE is this constant instead of the transported TD
# error, so the learning signals come from the staged PG (e.g. a known table's expected gradient) alone
TDE_FIXED = None


def _tde_fix(model_copy):
    if TDE_FIXED is not None:
        model_copy.append_sim_code(f"TdE = {float(TDE_FIXED)!r};")


def add_softmax_output_var(model_copy, compile_state, pop):
    """If this output uses cross-entropy loss, add a softmax'd output var
    and register the population for later softmax custom-update creation.
    """
    output_var = model_copy.output_var
    softmax_var_name = output_var[0] + "Softmax"
    model_copy.add_var(softmax_var_name, output_var[1], 0)
    model_copy.output_var_name = softmax_var_name
    compile_state.softmax_populations.append((pop, output_var[0], softmax_var_name))


def add_categorical_policy_code(model_copy, entropy_coeff, entropy_coeff_decay,
                                entropy_coeff_min):
    """Reward-based policy gradient + entropy regularisation for a
    categorical (softmax) policy head.
    """
    model_copy.add_additional_input_var("ISynTdE", "scalar", 0.0)
    model_copy.add_var("PG", "scalar", 0.0)
    model_copy.add_var("pre_PG", "scalar", 0.0)
    model_copy.add_var("TdE", "scalar", 0.0)
    model_copy.add_var("entropyCoeff", "scalar", entropy_coeff)

    model_copy.append_sim_code(
        f"""
        TdE = ISynTdE;

        const scalar p = {model_copy.output_var_name};
        const scalar logp = log(fmax(p, (scalar)1e-8));
        const scalar entropyGrad = p * (logp + 1.0);

        E = entropyCoeff * entropyGrad;
        entropyCoeff = fmax(
            {entropy_coeff_decay} * entropyCoeff,
            {entropy_coeff_min}
        );

        if (actionTaken != 0) {{
            PG = (p - yTrue);
        }}
        else {{
            PG = 0;
        }}
        actionTaken = 0;
        tdError = 0;
        """
    )
    _tde_fix(model_copy)


def add_gaussian_trace_policy_code(model_copy):
    """Continuous Gaussian policy head with a learned log-sigma and an
    exploration-noise eligibility trace (tanh-squashed action).
    """
    model_copy.add_additional_input_var("ISynTdE", "scalar", 0.0)
    model_copy.add_var("TanhOut", "scalar", 0.0)
    model_copy.add_var("TdE", "scalar", 0.0)
    model_copy.add_var("LogSigma", "scalar", np.log(0.01))
    model_copy.add_var("Action", "scalar", 0.0)
    model_copy.add_var("SigmaTrace", "scalar", 0.0)
    model_copy.add_var("SigmaLR", "scalar", 1e-4)
    model_copy.add_var("EpsTrace", "scalar", 0.0)
    model_copy.add_var("PG", "scalar", 0.0)

    model_copy.append_sim_code(
        f"""
        TdE = ISynTdE;

        const scalar mu = {model_copy.output_var_name};
        const scalar sigma = exp(LogSigma);

        const scalar eps = sigma * gennrand_normal();
        EpsTrace = EpsTrace * Alpha + eps;

        {model_copy.output_var_name} = {model_copy.output_var_name} + eps;
        TanhOut = tanh({model_copy.output_var_name});

        const scalar tanh_sq = TanhOut * TanhOut;
        PG = (EpsTrace / (sigma * sigma)) * (1.0 - tanh_sq);
        """
    )
    _tde_fix(model_copy)


def add_generic_policy_code(model_copy):
    """Generic policy head: consumes CPU-staged PG/E/PRew values for exactly
    one timestep at a time (used when the policy gradient is computed off
    of GPU, e.g. by an external environment/agent loop).
    """
    model_copy.add_additional_input_var("ISynTdE", "scalar", 0.0)
    model_copy.add_var("PG", "scalar", 0.0)
    model_copy.add_var("pre_PG", "scalar", 0.0)
    model_copy.add_var("TdE", "scalar", 0.0)
    model_copy.add_var("pre_E", "scalar", 0.0)
    model_copy.add_var("pre_PRew", "scalar", 0.0)

    model_copy.append_sim_code(
        """
        TdE = ISynTdE;

        // Consume CPU-written values for exactly one timestep,
        // then zero the staging vars so they don't accumulate.
        PG = pre_PG;
        pre_PG = 0.0;

        E = pre_E;
        pre_E = 0.0;

        PRew = pre_PRew;
        pre_PRew = 0;
        """
    )
    _tde_fix(model_copy)


# Compressive value transform (Pohlen et al. 2018): h(x) = sign(x) (sqrt(|x| + 1) - 1) + eps x and its exact inverse.
# The head learns V_h ~ h(V) with the transformed TD target h(r + gamma h^-1(V_h)): returns are unchanged (exact for
# deterministic transitions), large values are compressed, and the broadcast TD error is compressed with them.
VALUE_TRANSFORM_EPS = 1e-3


def value_transform_h(x, eps=VALUE_TRANSFORM_EPS):
    return np.sign(x) * (np.sqrt(np.abs(x) + 1.0) - 1.0) + eps * x


def value_transform_h_inv(y, eps=VALUE_TRANSFORM_EPS):
    return np.sign(y) * (((np.sqrt(1.0 + 4.0 * eps * (np.abs(y) + 1.0 + eps)) - 1.0) / (2.0 * eps)) ** 2 - 1.0)


def _h_code(x, eps):
    return f"(copysign(sqrt(fabs({x}) + 1.0) - 1.0, {x}) + {eps!r} * ({x}))"


def _h_inv_code(y, eps):
    root = f"((sqrt(1.0 + {4.0 * eps!r} * (fabs({y}) + {1.0 + eps!r})) - 1.0) / {2.0 * eps!r})"
    return f"copysign({root} * {root} - 1.0, {y})"


def add_value_head_code(model_copy, gamma, reward_decay, value_reg=0.0, afterglow=None, transform=None,
                        centring=None, episodic=False, external_td=False, reward_feature=None):
    """reward_feature = {"decays": [d_1, ...], "lr": eta, "init": w0} (differential TD only: gamma 1 with centring):
    the reward is given to the value directly.
    Each R_k is a trace of the delivered reward, R_k <- d_k R_k + r (per step, the current step's reward included),
    and the head's value is VEff = output + sum_k W_k R_k, used wherever the value enters the TD error. W_k (start w0)
    is learned by semi-gradient TD, W_k += eta E R_k(previous step): at an eat the value can drop by the collected
    reward at once (W ~ -1), deterministic, without the network having to detect the eat; the network's output only
    has to predict the rest."""
    if reward_feature is None:
        _add_value_head_code(model_copy, gamma, reward_decay, value_reg, afterglow, transform, centring, episodic,
                             external_td)
        return
    if external_td or afterglow or transform is not None:
        raise ValueError("value reward_feature cannot be combined with external_td, value_afterglow or value_transform")
    if gamma != 1.0 or not centring or episodic:
        # differential TD only: there the reward is the increment of V's integrated reward (r - RhoBar in the TD
        # error = the reward injected into V permanently), and the feature reshapes how that injection appears
        raise ValueError("value reward_feature needs differential TD: gamma 1 with value centring (and no episodic "
                         f"values), not gamma {gamma}, centring {centring}, episodic {episodic}")
    decays = [float(d) for d in reward_feature.get("decays", [])]
    if not decays or any(not 0.0 <= d < 1.0 for d in decays):
        raise ValueError(f"value reward_feature decays must be a non-empty list in [0, 1), not {decays}")
    lr, w0 = float(reward_feature.get("lr", 1e-4)), float(reward_feature.get("init", 0.0))
    out = model_copy.output_var_name
    model_copy.add_var("VEff", "scalar", 0.0)
    pre, post = "", ""
    for k, d in enumerate(decays):
        model_copy.add_var(f"Rf{k}", "scalar", 0.0)
        model_copy.add_var(f"PrevRf{k}", "scalar", 0.0)
        model_copy.add_var(f"Wf{k}", "scalar", w0)
        pre += f"PrevRf{k} = Rf{k};\nRf{k} = {d!r} * Rf{k} + reward;\n"
        post += f"Wf{k} += {lr!r} * E * PrevRf{k};\n"
    feat = " + ".join(f"Wf{k} * Rf{k}" for k in range(len(decays)))
    model_copy.append_sim_code(f"{pre}VEff = {out} + {feat};\n")
    _add_value_head_code(model_copy, gamma, reward_decay, value_reg, None, None, centring, episodic, False,
                         out_name="VEff")
    model_copy.append_sim_code(post)


def _add_value_head_code(model_copy, gamma, reward_decay, value_reg=0.0, afterglow=None, transform=None,
                         centring=None, episodic=False, external_td=False, out_name=None):
    """TD error of the value (critic) head: E = gamma V_t + r_t - V_{t-1}, with the reward decaying by
    reward_decay per step. value_reg > 0 adds a smoothness regulariser value_reg * (V_t - V_{t-1})
    (ValReg, used by the value readout's update); 0 reproduces the original implementation.

    afterglow = {"lr": eta, "max": w_max}: the head's value is V = output + AgW * reward, where the decaying reward
    variable is the reward still to come from past rewards (its exact value is gamma d / (1 - gamma d) * reward). AgW
    starts at 0 and is learned by TD on that one feature, clipped to [0, w_max]: while AgW is small the reward trace
    spreads credit over the following steps, as it approaches the exact value the TD error approaches that of an
    instantaneous reward (eta sets how fast credit goes from coarse to fine)."""
    model_copy.add_var("ValReg", "scalar", 0.0)
    model_copy.add_var("PrevVal", "scalar", 0.0)
    out = out_name or model_copy.output_var_name
    if external_td:
        # the TD error is computed outside the network (e.g. by a host-side head) and written to ExtTd by the
        # training loop; the value head only passes it on (to the TD-error transport and the feedback)
        if centring or transform is not None or afterglow:
            raise ValueError("external_td cannot be combined with value_centring, value_transform or value_afterglow")
        model_copy.add_var("ExtTd", "scalar", 0.0)
        model_copy.append_sim_code(
            f"""
            E = ExtTd; // TD error supplied by the training loop
            PrevVal = {out};
            reward *= {reward_decay};
            tdError = 0;
            """
        )
        return
    if episodic and (centring or transform is not None or afterglow):
        raise ValueError("episodic value learning cannot be combined with value_centring, value_transform or "
                         "value_afterglow (continuing-task variants)")
    reg = f"ValReg = {value_reg!r} * ({out} - PrevVal);\n" if value_reg != 0 else ""
    if centring:
        # reward centring (continuing tasks): the TD error uses r - RhoBar, RhoBar a running estimate of the reward per
        # step, so the value function only has to learn values relative to the average (no r / (1 - gamma) offset).
        # mode "reward": RhoBar = running mean of the reward; "td": RhoBar += rate * TD error (it also absorbs the
        # critic's mean error, so the broadcast TD error becomes ~zero-mean)
        mode, rate = centring.get("mode", "reward"), float(centring.get("rate", 1e-4))
        if mode not in ("reward", "td"):
            raise ValueError(f"value centring mode must be 'reward' or 'td', not {mode!r}")
        if transform is not None or afterglow:
            raise ValueError("value centring cannot be combined with value_transform or value_afterglow")
        model_copy.add_var("RhoBar", "scalar", 0.0)
        pre = f"RhoBar = {1.0 - rate!r} * RhoBar + {rate!r} * reward;\n" if mode == "reward" else ""
        post = f"RhoBar += {rate!r} * E;\n" if mode == "td" else ""
        model_copy.append_sim_code(
            f"""
            {pre}E = {out} * {gamma} + (reward - RhoBar) - PrevVal; // TD error with the centred reward
            {post}{reg}PrevVal = {out};
            reward *= {reward_decay};
            tdError = 0;
            """
        )
        return
    if transform is not None:
        # "sqrt": the TD error is in transformed units everywhere (the broadcast is compressed too);
        # "sqrt_head": the readout learns from the transformed error, the network receives the TD error in the
        # original units, r + gamma h^-1(V_h) - h^-1(V_h previous) (TdBroadcast, read by the TD-error transport)
        if transform not in ("sqrt", "sqrt_head"):
            raise ValueError(f"value transform must be None, 'sqrt' or 'sqrt_head', not {transform!r}")
        if afterglow:
            raise ValueError("value_afterglow and value_transform cannot be combined")
        eps = VALUE_TRANSFORM_EPS
        target = _h_code(f"(reward + {gamma} * {_h_inv_code(out, eps)})", eps)
        broadcast = ""
        if transform == "sqrt_head":
            model_copy.add_var("TdBroadcast", "scalar", 0.0)
            broadcast = (f"TdBroadcast = reward + {gamma} * {_h_inv_code(out, eps)} - "
                         f"{_h_inv_code('PrevVal', eps)};\n")
        model_copy.append_sim_code(
            f"""
            E = {target} - PrevVal; // TD error in transformed units
            {broadcast}{reg}PrevVal = {out};
            reward *= {reward_decay};
            tdError = 0;
            """
        )
        return
    if afterglow:
        model_copy.add_var("AgW", "scalar", 0.0)
        model_copy.add_var("PrevRew", "scalar", 0.0)
        lr, w_max = float(afterglow.get("lr", 1e-4)), float(afterglow.get("max", 1e6))
        model_copy.append_sim_code(
            f"""
            const scalar valNow = {out} + AgW * reward;
            E = valNow * {gamma} + reward - PrevVal; // TD error
            {reg.replace(out, "valNow")}PrevVal = valNow;
            AgW = fmin(fmax(AgW + {lr!r} * E * PrevRew, 0.0), {w_max!r});
            PrevRew = reward;
            reward *= {reward_decay};
            tdError = 0;
            """
        )
        return
    if episodic:
        # EpMode, set by the training loop: 0 within an episode; 1 terminal (from the step the episode ends, through
        # its drain): the terminal state's value is 0, no bootstrap; 2 the first step of a new episode: no TD error
        # across the boundary, the current value is only recorded
        model_copy.add_var("EpMode", "scalar", 0.0)
        model_copy.append_sim_code(
            f"""
            const scalar boot = (EpMode > 0.5 && EpMode < 1.5) ? 0.0 : {out};
            E = (EpMode > 1.5) ? 0.0 : boot * {gamma} + reward - PrevVal; // TD error
            {reg}PrevVal = boot;
            reward *= {reward_decay};
            tdError = 0;
            """
        )
        return
    model_copy.append_sim_code(
        f"""
        E = {out} * {gamma} + reward - PrevVal; // TD error
        {reg}PrevVal = {out};
        reward *= {reward_decay};
        tdError = 0;
        """
    )


_POLICY_HEAD_BUILDERS = {
    PolicyType.CATEGORICAL: add_categorical_policy_code,
    PolicyType.GAUSSIAN_TRACE: lambda model_copy, **_: add_gaussian_trace_policy_code(model_copy),
    PolicyType.GENERIC: lambda model_copy, **_: add_generic_policy_code(model_copy),
}


def add_rl_output_head_code(model_copy, pop, compiler):
    """Dispatch to the correct RL output-head code builder (policy or value)
    based on whether `pop` is registered as a policy head or the value head.
    """
    model_copy.add_var("PRew", "scalar", 0.0)

    policy_type = compiler.policy_heads.get(pop)
    if policy_type is not None:
        policy_type = as_policy_type(policy_type)
        builder = _POLICY_HEAD_BUILDERS[policy_type]
        builder(model_copy,
               entropy_coeff=compiler.entropy_coeff,
               entropy_coeff_decay=compiler.entropy_coeff_decay,
               entropy_coeff_min=compiler.entropy_coeff_min)
        if getattr(compiler, "policy_pg_input", False):
            # the policy error from device-side synapses (a GPU environment's surrogate, the motor pools' noise score):
            # added to the host-staged PG of the same step
            if policy_type is not PolicyType.GENERIC:
                raise NotImplementedError("policy_pg_input needs the generic policy head")
            model_copy.add_additional_input_var("PGIn", "scalar", 0.0)
            model_copy.append_sim_code("PG += PGIn;")
    else:
        add_value_head_code(model_copy, compiler.gamma, compiler.reward_decay, compiler.value_reg,
                            getattr(compiler, "value_afterglow", None), getattr(compiler, "value_transform", None),
                            getattr(compiler, "value_centring", None), getattr(compiler, "episodic", False),
                            getattr(compiler, "external_td", False), getattr(compiler, "value_reward_feature", None))
        if getattr(compiler, "value_reward_input", False):
            # the reward from a device-side environment (e.g. the GPU arm): a synaptic input added to the decaying
            # reward at the start of the step, as the training loop's host-side update would before the step
            model_copy.add_additional_input_var("RewardIn", "scalar", 0.0)
            model_copy.prepend_sim_code("reward += RewardIn;")


def add_supervised_error_code(model_copy):
    """Plain supervised E = output - target error code (non-RL path)."""
    model_copy.append_sim_code(f"E = {model_copy.output_var_name} - yTrue;")


def add_output_bias_training_code(model_copy, compile_state, pop):
    """Make Bias trainable and accumulate its gradient (DeltaBias)."""
    model_copy.make_param_var("Bias")
    model_copy.add_var("DeltaBias", "scalar", 0.0)
    model_copy.append_sim_code("DeltaBias += E;")
    compile_state.bias_optimiser_populations.append(pop)
    compile_state.checkpoint_population_vars.append((pop, "Bias"))


def add_hidden_feedback_code(model_copy):
    """Feedback-receiving code common to every hidden (non-output,
    non-input) neuron: consume ISynFeedback into E, track a running
    baseline, and draw the per-timestep noise samples used by the
    perturbation-based (distributed) rules.
    """
    model_copy.add_additional_input_var("ISynFeedback", "scalar", 0.0)
    model_copy.add_var("E", "scalar", 0.0)
    model_copy.add_var("Ebase", "scalar", 0.0)
    model_copy.add_var("Noise1", "scalar", 0.0)
    model_copy.add_var("Noise2", "scalar", 0.0)
    model_copy.add_var("Noise3", "scalar", 0.0)
    model_copy.add_var("Noise4", "scalar", 0.0)

    model_copy.append_sim_code(
        """
        E = ISynFeedback;
        Ebase = Ebase * 0.999 + E * 0.001;
        Noise1 = gennrand_normal();
        Noise2 = gennrand_uniform();
        Noise3 = gennrand_normal();
        Noise4 = gennrand_normal();
        """
    )


def add_teacher_target(model_copy, lam, signal="pg", direct=False, direct_sign=1.0):
    """Teacher-taught output neuron (user 2026-12-21): the teacher's synapses (code units -> this neuron) deliver
    G = sum g Xtr into ISynTch and learn by the delta rule toward TchT = (transported TD error) x (trace of this
    neuron's own signal, decay lam). The neuron then learns from G alone: PG = G (with TdE fixed at 1 by the
    compiler's tde_fixed), so its update and the feedback links it sources depend on the current code, not on when
    a reward arrived.
    signal "pg": the surrogate's PG. Without a surrogate (user 2026-12-21: "drop the surrogate"):
    "bern": the exact score of the neuron's last spike under its own soma noise, (z - p) BernG, BernG = phi(m) /
    (NoiseAmp p (1 - p)), p from the pre-noise margin (needs add_bernoulli_score after this code: BernP / BernG read
    here are still the previous step's, the step z was decided in); "contrast": z - zbar (activity deviation, zbar a
    running mean, decay 0.999) - no noise model."""
    model_copy.add_additional_input_var("ISynTch", "scalar", 0.0)
    for v in ("TchG", "TchT", "TchPGTr"):
        model_copy.add_var(v, "scalar", 0.0)
    if signal == "pg":
        sig = "PG"
    else:
        model_copy.add_var("TchZ", "scalar", 0.0)
        model_copy.append_reset_code("TchZ = 1.0;")
        if signal == "bern":
            sig = "tchS"
            pre = "const scalar tchS = -(TchZ - BernP) * BernG;"   # minus: PG is a loss gradient (softmax - onehot)
        elif signal == "contrast":
            model_copy.add_var("TchZBar", "scalar", 0.0)
            sig = "tchS"
            pre = "const scalar tchS = -(TchZ - TchZBar); TchZBar = 0.999 * TchZBar + 0.001 * TchZ;"
        else:
            raise ValueError(f"teacher signal must be 'pg', 'bern' or 'contrast', not {signal!r}")
    # direct (user 2026-12-21, the teacher's control): the neuron learns from its target itself, PG = TdE x trace(PG) -
    # the reward-weighted output error as the link source (relevance to the reward by the chain rule), no regression
    code = (f"TchPGTr = {float(lam)!r} * TchPGTr + {sig}; TchT = ISynTdE * TchPGTr; TchG = ISynTch; "
            + ((f"PG = {float(direct_sign)!r} * TchT;" if direct_sign != 1.0 else "PG = TchT;") if direct else "PG = TchG;"))
    if signal != "pg":
        code = "{ " + pre + " TchZ = 0.0; " + code + " }"
    model_copy.append_sim_code(code)


def add_hidden_rl_input_refs(model_copy, backprop=False):
    """RL-specific additional input vars/state for a hidden neuron, plus
    the sim-code that unpacks each ISyn* channel into its named variable.
    """
    for isyn_name in ("ISynSigmaEps", "ISynPolicyGradient", "ISynValueError",
                      "ISynPolicyRegularisation", "ISynValueRegularisation",
                      "ISynTdE", "ISynPolicyReward", "ISynPertEps"):
        model_copy.add_additional_input_var(isyn_name, "scalar", 0.0)

    model_copy.add_var("PG", "scalar", 0.0)
    model_copy.add_var("PRew", "scalar", 0.0)
    model_copy.add_var("VE", "scalar", 0.0)
    model_copy.add_var("PR", "scalar", 0.0)
    model_copy.add_var("VR", "scalar", 0.0)
    model_copy.add_var("PGEps", "scalar", 0.0)
    if not model_copy.has_var("TdE"):          # the ALIF neuron model already declares TdE
        model_copy.add_var("TdE", "scalar", 0.0)

    model_copy.append_sim_code(
        """
        PG = ISynPolicyGradient;
        VE = ISynValueError;
        PR = ISynPolicyRegularisation;
        VR = ISynValueRegularisation;
        TdE = ISynTdE;
        PRew = ISynPolicyReward;
        PGEps = ISynPertEps;
        """
    )
    if backprop:
        # backward gradient signal: sum over this neuron's postsynaptic hidden neurons of g * score_post
        model_copy.add_additional_input_var("ISynBack", "scalar", 0.0)
        model_copy.add_var("Back", "scalar", 0.0)
        model_copy.append_sim_code("Back = ISynBack;")


def add_back_centre(model_copy, decay):
    """rule.back_centre: the arriving backward signal centred on its running mean (before the mean's update), so a
    receiver sees sum_k g_jk (z_k - rate_k) without the senders sending anything between their spikes."""
    d = float(decay)
    model_copy.add_var("BackMean", "scalar", 0.0)
    model_copy.append_sim_code(f"""
        {{
        const scalar backRaw = Back;
        Back = backRaw - BackMean;
        BackMean = {d!r} * BackMean + {1.0 - d!r} * backRaw;
        }}
        """)


def add_relevance_prop(model_copy, decay, scale, rmax, learn=None):
    """Propagated relevance (rule.relevance_prop), online: RelMS <- d RelMS + (1 - d) Back^2 (Back: the hop signal
    received this step, already scaled by the senders' own RelR), RelR = min(max, sqrt(RelMS) / scale). Starts at
    RelR 1. Needs Back (the backward input), so it is appended after the RL input refs."""
    d, sc, rm = float(decay), float(scale), float(rmax)
    model_copy.add_var("RelMS", "scalar", sc * sc)
    model_copy.add_var("RelR", "scalar", 1.0)
    model_copy.append_sim_code(f"""
        RelMS = {d!r} * RelMS + {1.0 - d!r} * Back * Back;
        RelR = fmin({rm!r}, sqrt(RelMS) / {sc!r});
        """)
    if learn is not None:   # learning gate 2 R^p / (R^p + half^p), as 2 / (1 + (half / R)^p)
        half, pw = (float(x) for x in learn)
        model_copy.add_var("RelLG", "scalar", 1.0)
        model_copy.append_sim_code(f"RelLG = 2.0 / (1.0 + pow({half!r} / fmax(RelR, 1e-12), {pw!r}));")


def add_relevance_rank(model_copy, decay, k, source):
    """Local ranking relevance (rule.relevance_rank). Every step: RkPsi <- slow mean of the neuron's own surrogate
    derivative, RkRate <- slow mean of its spikes. Ranked neurons (not source): RkTr <- slow mean of Back (the sum of
    |g| RkPR_k over the targets its spikes reached, sent by their synapses at its spikes), ps = RkTr / rate (the
    per-spike value), RkNb <- slow mean of ISynRank (its K random partners' RkS = ps / rate, sent at their spikes, so
    E = sum of their ps), R~ = RkR = 2 ps / (ps + RkNb / K) (1 when both are 0). Source (motor pools): RkR = 1.
    RkPR = RkPsi RkR is what its incoming synapses send back."""
    d = float(decay)
    for n, v in (("RkPsi", 0.0), ("RkRate", 0.02), ("RkZ", 0.0), ("RkR", 1.0), ("RkPR", 0.0)):
        model_copy.add_var(n, "scalar", v)
    code = f"""
        {{
        const scalar rkPsi = (1.0 / Vthresh) * 0.3 * fmax(0.0, 1.0 - fabs((V - (Vthresh + (Beta * A))) / Vthresh));
        RkPsi = {d!r} * RkPsi + {1.0 - d!r} * rkPsi;
        RkRate = {d!r} * RkRate + {1.0 - d!r} * RkZ;
        RkZ = 0.0;
        """
    if not source:
        model_copy.add_additional_input_var("ISynRank", "scalar", 0.0)
        for n in ("RkTr", "RkNb", "RkS"):
            model_copy.add_var(n, "scalar", 0.0)
        code += f"""
        RkTr = {d!r} * RkTr + {1.0 - d!r} * Back;
        RkNb = {d!r} * RkNb + {1.0 - d!r} * ISynRank;
        const scalar rkPs = RkTr / fmax(RkRate, 1e-3);
        const scalar rkSum = rkPs + RkNb / {float(k)!r};
        RkR = (rkSum > 1e-12) ? 2.0 * rkPs / rkSum : 1.0;
        RkS = rkPs / fmax(RkRate, 1e-3);
        """
    code += """
        RkPR = RkPsi * RkR;
        }
        """
    model_copy.append_sim_code(code)
    model_copy.append_reset_code("RkZ = 1.0;")


def add_relevance_pivot(model_copy, decay, source, learn_half=None, pot=False, shadow=False):
    """Pivotal-spike relevance (rule.relevance_pivot). RpRate <- slow mean of the neuron's spikes. Not source: RpT <-
    slow mean of Back (at its spikes, the sum of R_k over the targets its spike could have flipped), RpR = 1 -
    exp(-RpT / rate) (noisy-OR of the per-spike sum). Source (motor pools): RpR = 1. learn_half: RpLG = 2 R / (R + half)."""
    d = float(decay)
    for n, v in (("RpRate", 0.02), ("RpZ", 0.0), ("RpR", 1.0)):
        model_copy.add_var(n, "scalar", v)
    code = f"""
        RpRate = {d!r} * RpRate + {1.0 - d!r} * RpZ;
        RpZ = 0.0;
        """
    if not source:
        model_copy.add_var("RpT", "scalar", 0.0)
        code += f"""
        RpT = {d!r} * RpT + {1.0 - d!r} * Back;
        RpR = 1.0 - exp(-RpT / fmax(RpRate, 1e-3));
        """
        if shadow:   # the checks arrive on their own input (the shadow groups), not the backward channel
            model_copy.add_additional_input_var("ISynRp", "scalar", 0.0)
            code = code.replace(f"{1.0 - d!r} * Back;", f"{1.0 - d!r} * ISynRp;")
        if pot:   # Back is sent every step (would a spike now flip the target): a per-step rate already
            code = code.replace("exp(-RpT / fmax(RpRate, 1e-3))", "exp(-RpT)")
    if learn_half is not None:
        model_copy.add_var("RpLG", "scalar", 1.0)
        code += f"RpLG = 2.0 * RpR / (RpR + {float(learn_half)!r});\n"
    model_copy.append_sim_code(code)
    model_copy.append_reset_code("RpZ = 1.0;")


def add_frustration_noise(model_copy, k, tau, dt):
    """Global frustration gain on the credited noise: Frust <- d Frust + (1 - d) max(0, -(TdE + PRew)) and the
    sample just drawn becomes Noise1 * (1 + k Frust). Appended after the RL input refs, so TdE/PRew are this
    step's; Noise1 is drawn earlier in the same sim code, so every use (soma or synapses) sees the scaled sample."""
    d = float(np.exp(-dt / tau))
    model_copy.add_var("Frust", "scalar", 0.0)
    model_copy.append_sim_code(f"""
        Frust = {d!r} * Frust + {1.0 - d!r} * fmax(0.0, -(TdE + PRew));
        Noise1 *= 1.0 + {float(k)!r} * Frust;
        """)


def add_bernoulli_score(model_copy):
    """spike_write_score "bern": the neuron's firing probability this step from its PRE-NOISE membrane. The soma noise
    added this step is captured (BernNz) in the membrane update, then (appended, so before the threshold check)
    m = (V - BernNz - (Vthresh + Beta A)) / NoiseAmp, BernP = Phi(m), BernG = phi(m) / (NoiseAmp p (1 - p)); a
    refractory neuron cannot fire (p = 0, no score). The synapses write (z - BernP) BernG dV/dW."""
    sim = model_copy.model.get("sim_code", "")
    if sim.count("NoiseAmp * Noise1") != 1:
        raise RuntimeError("bern score: the soma-noise membrane term was not found exactly once")
    model_copy.add_var("BernNz", "scalar", 0.0)
    model_copy.add_var("BernP", "scalar", 0.0)
    model_copy.add_var("BernG", "scalar", 0.0)
    model_copy.replace_sim_code("NoiseAmp * Noise1", "(BernNz = NoiseAmp * Noise1)")
    refr = "RefracTime > 0.0" if model_copy.has_var("RefracTime") else "false"
    model_copy.append_sim_code(f"""
        {{
        const scalar bm = (V - BernNz - (Vthresh + (Beta * A))) / NoiseAmp;
        const scalar bp = fmin(fmax(0.5 * erfc(-bm * 0.70710678f), 1e-6f), 1.0f - 1e-6f);
        BernP = ({refr}) ? 0.0 : bp;
        BernG = ({refr}) ? 0.0 : 0.39894228f * exp(-0.5f * bm * bm) / (NoiseAmp * bp * (1.0 - bp));
        }}
        """)


def add_jacobian(model_copy, source, credit="back", signal="pg", decay=0.99, source_gain=1.0, relay_norm=None, chain_pub=False, relay_pick=0,
                 relay_clip=0.0, relay_aligned=False, credit_clip=0.0, relay_channels=1,
                 credit_norm=0.0, pooled=False, hop_ext=False):
    """rule.jacobian (2026-12-10): learned sparse feedback = the mean Jacobian.
    Every jacobian neuron publishes, for its incoming shadows, its pre-noise margin JacM = V - BernNz - (Vthresh + Beta A)
    (very negative while refractory: no flip possible), its noise amplitude JacSig, whether it spiked last step (JacZ,
    for its outgoing shadows) and JacC, the value its shadows send back (Delta_kj JacC_k into ISynJ of j).
    source (an output): JacL = its learning signal (signal: "pg" PG; "bern" TdE (z - p) / (p (1 - p)); "contrast"
    TdE (z - zbar); "hebb" z - zbar; "noise_g" psibar NzF, the perturbation gradient G of its own soma noise in
    noise units (NzF = Alpha NzF + n, n the step's unit noise sample; psibar = decay psibar + (1 - decay) psi, psi =
    NoiseAmp dP/dV from the pre-noise margin: dimensionless, ~ the other sources' scale); z, p the previous step's, zbar = decay zbar + (1 - decay) z), read by its feedback
    links; JacC = JacL one step late (JacCPrev two steps late, for the links' NLMS).
    otherwise: JacC = ISynC = sum_m B_jm L_m (its feedback links, L one step late), JacBack = ISynJ (the first hop
    into the neighbours' C, L two steps late), JacNL = ISynNL = sum_m L_m^2 over its links; JacCPrev / JacNLPrev the
    previous step's (same L as JacBack, for the NLMS). JacSCC / JacSBB / JacSCB: running sums of C^2, Back^2 and C Back
    on the same L (diagnostics, read and zeroed by the host). The e-prop learning signal is replaced: PG = JacBack (credit
    "back") or JacC ("c"). Needs add_bernoulli_score first (BernNz)."""
    if not model_copy.has_var("BernNz"):
        raise RuntimeError("jacobian: add_bernoulli_score must run first (pre-noise margin)")
    if not model_copy.has_var("PG"):
        raise RuntimeError("jacobian: the RL inputs (PG) must be added first")
    for v, init in (("JacM", -1e9), ("JacSig", 1.0), ("JacZ", 0.0), ("JacC", 0.0), ("JacCPrev", 0.0)):
        model_copy.add_var(v, "scalar", init)
    refr = "RefracTime > 0.0" if model_copy.has_var("RefracTime") else "false"
    pre = "JacZ = 0.0;"
    if source:
        model_copy.add_var("JacL", "scalar", 0.0)
        model_copy.add_var("JacLOld", "scalar", 0.0)
        if pooled:   # every pool member injects the pool's shared sample (PoolNoise, variance 1 / pool size: the
            # pool-level perturbation has the variance of n independent samples; add_pool_noise wires ISynPool)
            if model_copy.model.get("sim_code", "").count("(BernNz = NoiseAmp * Noise1)") != 1:
                raise RuntimeError("jacobian_source_pooled: the soma noise injection was not found exactly once")
            model_copy.replace_sim_code("(BernNz = NoiseAmp * Noise1)", "(BernNz = NoiseAmp * PoolNoise)")
        if signal == "noise_g":
            model_copy.add_var("JacNzF", "scalar", 0.0)
            model_copy.add_var("JacPsiBar", "scalar", 0.0)
        if signal not in ("pg", "ve", "ve_tde", "noise_g"):
            if signal == "bern":
                model_copy.add_var("JacBP", "scalar", 0.5)
                # no TdE (fixed 2026-12-14): the hidden update multiplies the credit by the TD error itself
                # (DeltaG = reward x RLTrace), so a source carrying TdE gave TdE^2 - credit with no reward sign
                expr = "(jz - JacBP) / (JacBP * (1.0 - JacBP) + 1e-3)"
            else:
                model_copy.add_var("JacZBar", "scalar", 0.0)
                expr = ("TdE * (jz - JacZBar)" if signal == "contrast" else "(jz - JacZBar)")
            zbar = (f"JacZBar = {decay!r} * JacZBar + {1.0 - decay!r} * jz;" if signal != "bern" else "")
            pre = f"{{ const scalar jz = JacZ; JacZ = 0.0; JacL = {expr if source_gain == 1.0 else f'{float(source_gain)!r} * ({expr})'}; {zbar} }}"
    model_copy.prepend_sim_code(pre)
    if hop_ext:   # jacobian_flip_aligned / jacobian_hop_weight: last step's spike (JacZPrev), its noise residual
        # JacS = z - p (BernP still holds that step's probability here)
        for v, init in (("JacZPrev", 0.0), ("JacS", 0.0)):
            model_copy.add_var(v, "scalar", init)
        model_copy.prepend_sim_code("JacZPrev = JacZ; JacS = JacZ - BernP;")
    model_copy.append_reset_code("JacZ = 1.0;")
    code = [f"JacM = ({refr}) ? -1e9 : (V - BernNz - (Vthresh + (Beta * A)));", "JacSig = NoiseAmp;",
            "JacCPrev = JacC;"]
    if source:
        code += ["JacC = JacLOld;"]
        sg = "" if source_gain == 1.0 else f"{float(source_gain)!r} * "
        if signal == "pg":
            code += [f"JacL = {sg}PG;"]
        elif signal == "ve":   # minus: the critic term enters e-prop as PG - eprop_value VE (fixed 2026-12-13; it was +VE,
            # which pushed the hidden layers to increase the value error)
            code += [f"JacL = -{sg}VE;"]
        elif signal == "ve_tde":   # 2026-12-22, direct scheme (hidden TdE fixed at 1): the critic term coupled to the
            # transported TD error at the source, -VE x TdE (the value-side counterpart of the direct TdE x trace(PG))
            code += [f"JacL = -{sg}VE * ISynTdE;"]
        elif signal == "bern":
            code += ["JacBP = BernP;"]
        elif signal == "noise_g":
            d = float(decay)
            code += ["JacNzF = Alpha * JacNzF + BernNz / NoiseAmp;",
                     f"JacPsiBar = {d!r} * JacPsiBar + {1.0 - d!r} * 0.39894228f * exp(-0.5f * (JacM / NoiseAmp) * (JacM / NoiseAmp));",
                     f"JacL = {sg}JacPsiBar * JacNzF;"]
        code += ["JacLOld = JacL;"]
    else:
        for v in ("JacBack", "JacNL", "JacNLPrev", "JacSCC", "JacSBB", "JacSCB"):
            model_copy.add_var(v, "scalar", 0.0)
        for v in ("ISynJ", "ISynC", "ISynNL"):
            model_copy.add_additional_input_var(v, "scalar", 0.0)
        if relay_norm is not None:   # jacobian_relay: publish a carrier (the normalised sum of the received carriers)
            for v in ("JacL", "JacLOld", "JacLReg"):
                model_copy.add_var(v, "scalar", 0.0)
            model_copy.add_additional_input_var("ISynCar", "scalar", 0.0)
            model_copy.add_var("JacSLL", "scalar", 0.0)   # debug: running sum of the carrier^2 (RL_JAC_DEBUG)
            code += ["JacLReg = JacLOld;", "JacLOld = JacL;", (f"JacL = {float(relay_clip)!r} * tanh(ISynCar * {float(relay_norm)!r} / {float(relay_clip)!r});" if relay_clip > 0
                      else f"JacL = ISynCar * {float(relay_norm)!r};"),
                     "JacSLL += JacL * JacL;"]
            for ch in range(1, int(relay_channels)):   # extra relay channels: the same carrier, own links
                for v in ("JacL", "JacLOld", "JacLReg"):
                    model_copy.add_var(f"{v}{ch}", "scalar", 0.0)
                model_copy.add_additional_input_var(f"ISynCar{ch}", "scalar", 0.0)
                code += [f"JacLReg{ch} = JacLOld{ch};", f"JacLOld{ch} = JacL{ch};",
                         (f"JacL{ch} = {float(relay_clip)!r} * tanh(ISynCar{ch} * {float(relay_norm)!r} / {float(relay_clip)!r});"
                          if relay_clip > 0 else f"JacL{ch} = ISynCar{ch} * {float(relay_norm)!r};")]
            if relay_pick:   # relay pick: draw next step's carrier slot (the carrier synapses read it)
                model_copy.add_var("JacPick", "scalar", 0.0)
                code += [f"JacPick = fmin(floor(gennrand_uniform() * {int(relay_pick)}), {float(relay_pick - 1)!r});"]
        elif chain_pub:   # jacobian_chain: publish its own C for the links that read it
            for v in ("JacL", "JacLOld", "JacLReg"):
                model_copy.add_var(v, "scalar", 0.0)
            code += ["JacLReg = JacLOld;", "JacLOld = JacL;", "JacL = ISynC;"]
        # debug stats (RL_JAC_DEBUG): C against the Back carrying the same L - one step later for links from sources,
        # the same step for links from relay carriers (see the NLMS timing in compiler.py)
        if credit_clip > 0 or credit_norm > 0:   # the saturated / normalised copy of C the Back synapses read
            model_copy.add_var("JacCs", "scalar", 0.0)
        if credit_norm > 0:
            model_copy.add_var("JacCRms", "scalar", 0.0)
            model_copy.add_var("JacBRms", "scalar", 0.0)
        cs = "ISynC" if relay_aligned else "JacCPrev"
        code += [f"JacSCC += {cs} * {cs};", "JacSBB += ISynJ * ISynJ;", f"JacSCB += {cs} * ISynJ;",
                 "JacC = ISynC;"] + _credit_send(credit_clip, credit_norm) + ["JacBack = ISynJ;", "JacNLPrev = JacNL;", "JacNL = ISynNL;",
                 "PG = JacBack;" if credit == "back" else "PG = JacC;"]
    model_copy.append_sim_code("\n".join(code))


def add_hop_input(model_copy):
    """jacobian_hop_weight "learn" (2026-12-17): JacIn = the synaptic input of this step (Isyn, plus ISynInh when
    inhibition has its own channel), JacInM its running mean. The input holds w_kj z_j(s-1) exactly, without the
    membrane's memory, noise, reset or adaptation (the regression target of What; the margin was dominated by its own
    history on the device: corr(What, w) ~ 0)."""
    names = [v[0] for v in model_copy.model.get("additional_input_vars", [])]
    inp = "Isyn + ISynInh" if "ISynInh" in names else "Isyn"
    model_copy.add_var("JacIn", "scalar", 0.0)
    model_copy.add_var("JacInM", "scalar", 0.0)
    model_copy.append_sim_code(f"JacIn = {inp};\nJacInM = 0.999 * JacInM + 0.001 * JacIn;")


def add_link_features(model_copy, kind, taus, tau_stat=4000.0, sit_k=0, eta_uf=0.01, aligned=False):
    """jacobian_in_feat (user 2026-12-20): the local features the input-conditioned feedback links read. Raw drives
    ("ei": Isyn and ISynInh, "in": their sum, "rate": own spikes JacZ), each low-passed at every tau, standardised by
    a slow running mean / variance (tau_stat): JacFs<j>; JacFn = sum_j JacFs<j>^2 (the NLMS normaliser of U).
    Runs after every input edit (reads the step's synaptic input)."""
    names = [v[0] for v in model_copy.model.get("additional_input_vars", [])]
    if kind == "ei":
        if "ISynInh" not in names:
            raise RuntimeError("jacobian_in_feat 'ei' needs the inhibitory channel")
        raw = ["Isyn", "ISynInh"]
    elif kind == "in":
        raw = ["Isyn + ISynInh" if "ISynInh" in names else "Isyn"]
    elif kind in ("sit", "sitd"):   # situation code (user 2026-12-21): ISynSit<k> from the situation population, read only here
        raw = []
        for k in range(sit_k):
            model_copy.add_additional_input_var(f"ISynSit{k}", "scalar", 0.0)
            raw.append(f"ISynSit{k}")
    else:
        raw = ["JacZ"]
    pre, code, j = [], [], 0
    for r, x in enumerate(raw):
        for tau in taus:
            a = 1.0 / float(tau)
            for v, init in ((f"JacFr{j}", 0.0), (f"JacFm{j}", 0.0), (f"JacFv{j}", 1.0), (f"JacFs{j}", 0.0)):
                model_copy.add_var(v, "scalar", init)
            upd = f"JacFr{j} += {a!r} * (({x}) - JacFr{j});"
            (pre if kind == "rate" else code).append(upd)   # rate: before add_jacobian's prepended "JacZ = 0.0"
            b = 1.0 / float(tau_stat)
            code += [f"JacFm{j} += {b!r} * (JacFr{j} - JacFm{j});",
                     f"JacFv{j} += {b!r} * ((JacFr{j} - JacFm{j}) * (JacFr{j} - JacFm{j}) - JacFv{j});",
                     f"JacFs{j} = fmax(-4.0, fmin(4.0, (JacFr{j} - JacFm{j}) / sqrt(JacFv{j} + 1e-6)));"]   # clipped: a near-constant drive
            # (variance ~ 0) would give huge standardised values (all-local localin_s0 NaN'd at ep ~360)
            j += 1
    model_copy.add_var("JacFn", "scalar", 0.0)
    code.append("JacFn = " + " + ".join(f"JacFs{i} * JacFs{i}" for i in range(j)) + ";")
    if kind == "sitd":   # state decoder (user 2026-12-22, toy arm tsel MT_TFEAT): per-neuron feature weights JacUf<f>;
        # the links send (g + sum_f JacUf_f JacFs_f) L, so C = sum g L + (u . F) Ls. Timing (end of step s): JacCPrev =
        # C(s-1), computed with the features of the end of step s-2 (JacFsQ) and Ls(s-1) (JacLsP); JacBack(s) carries
        # the same L. jerr = Back - CPrev; u_f learns on x_f = F_f Ls (own running power, no neuron-wide normaliser);
        # JacImp<k> = jerr Ls sum_{taus of k} u_f, the residual the decoder unit feeding channel k would explain
        model_copy.add_additional_input_var("ISynLs", "scalar", 0.0)
        model_copy.add_var("JacLsP", "scalar", 0.0)
        nt = len(taus)
        # aligned (links from relay carriers): Back(s) and C(s) carry the same L, so jerr = Back - C with the
        # features of the end of step s-1 (JacFsP) and this step's Ls
        fq, lsp = ("JacFsP", "ISynLs") if aligned else ("JacFsQ", "JacLsP")
        up = ["{", "const scalar jerr = JacBack - " + ("JacC;" if aligned else "JacCPrev;")]
        for f in range(j):
            for v, init in ((f"JacUf{f}", 0.0), (f"JacFsP{f}", 0.0), (f"JacFsQ{f}", 0.0), (f"JacUPw{f}", 1.0)):
                model_copy.add_var(v, "scalar", init)
        for k in range(sit_k):
            model_copy.add_var(f"JacImp{k}", "scalar", 0.0)
            up.append(f"JacImp{k} = jerr * {lsp} * (" + " + ".join(f"JacUf{k * nt + t}" for t in range(nt)) + ");")
        for f in range(j):
            up += [f"{{ const scalar x = {fq}{f} * {lsp};",
                   f"JacUPw{f} += 0.0001 * (x * x - JacUPw{f});",
                   f"JacUf{f} += {float(eta_uf)!r} * jerr * x / (JacUPw{f} + x * x + 1e-6); }}",
                   f"JacFsQ{f} = JacFsP{f}; JacFsP{f} = JacFs{f};"]
        up += ["JacLsP = ISynLs;", "}"]
        code += up
    if pre:
        model_copy.prepend_sim_code("\n".join(pre))
    model_copy.append_sim_code("\n".join(code))
    return j


def add_jacobian_predict(model_copy, weight, tau, eta, relay, task=1.0):
    """rule.jacobian_predict (2026-12-13): the prediction dendrite of a jacobian hidden neuron (after add_jacobian).
    ISynPd = sum w z_pre (its lateral dendrite, last step's spikes), ISynPt = its target input's spike (one-to-one),
    ISynPdB = sum over the dendrites it feeds of flip effect x error (PdBack). PdY low-passes the target, PdP =
    sigmoid(ISynPd + PdBias), PdE = PdY - PdP (the dendrite synapses learn on it). PdZ = the neuron's spike of the
    step before (the z the current prediction used: the synapses' delta rule and flip effect read it). Credit PG +=
    weight PdBack, the sent C (JacCs) = C + weight PdBack, the relay carrier += weight PdE. PdSEE / PdSYY: running
    sums of PdE^2 and (PdY - its mean)^2 (diagnostics)."""
    for v, init in (("PdZ", 0.0), ("PdY", 0.0), ("PdYM", 0.0), ("PdBias", 0.0), ("PdA", 0.0), ("PdP", 0.5), ("PdE", 0.0),
                    ("PdBack", 0.0), ("PdSEE", 0.0), ("PdSYY", 0.0), ("PdSBB", 0.0)):
        model_copy.add_var(v, "scalar", init)
    for v in ("ISynPd", "ISynPdB", "ISynPt"):
        model_copy.add_additional_input_var(v, "scalar", 0.0)
    model_copy.prepend_sim_code("PdZ = JacZ;")   # before add_jacobian's "JacZ = 0.0;" (prepended earlier, so later)
    d = float(np.exp(-1.0 / tau))
    w = float(weight)
    code = [f"PdY = {d!r} * PdY + {1.0 - d!r} * ISynPt;",
            "PdYM = 0.999 * PdYM + 0.001 * PdY;",
            "PdA = ISynPd + PdBias;", "PdP = 1.0 / (1.0 + exp(-PdA));",
            "PdE = PdY - PdP;",
            f"PdBias += {float(eta)!r} * PdE;",
            "PdSEE += PdE * PdE;", "PdSYY += (PdY - PdYM) * (PdY - PdYM);",
            "PdBack = ISynPdB;", "PdSBB += PdBack * PdBack;",
            (f"PG += {w!r} * PdBack;" if task == 1.0 else f"PG = {float(task)!r} * PG + {w!r} * PdBack;")]
    if model_copy.has_var("JacCs"):
        code.append(f"JacCs += {w!r} * PdBack;")
    else:
        model_copy.add_var("JacCs", "scalar", 0.0)
        code.append(f"JacCs = JacC + {w!r} * PdBack;")
    if relay:
        code.append(f"JacL += {w!r} * PdE;")
    model_copy.append_sim_code("\n".join(code))


def _credit_send(clip, norm_tau):
    """The copy of C a hidden neuron sends back (JacCs): C sqrt(<Back^2> / <C^2>) (credit_norm: running means over
    tau steps, both the neuron's own - undoes only the regression shrink C^2 ~ R^2 Back^2, keeps the relative sizes
    across neurons), then c tanh(x / c) (credit_clip)."""
    if clip <= 0 and norm_tau <= 0:
        return []
    out, x = [], "JacC"
    if norm_tau > 0:
        d = float(np.exp(-1.0 / norm_tau))
        out += [f"JacCRms = {d!r} * JacCRms + {1.0 - d!r} * JacC * JacC;",
                f"JacBRms = {d!r} * JacBRms + {1.0 - d!r} * ISynJ * ISynJ;"]
        x = "(JacC * sqrt(JacBRms / (JacCRms + 1e-36)))"
    out.append(f"JacCs = {float(clip)!r} * tanh({x} / {float(clip)!r});" if clip > 0 else f"JacCs = {x};")
    return out


def add_input_noise_code(model_copy):
    """Per-timestep noise samples for an Input-neuron population (needed
    so that downstream distributed/perturbation rules have noise to draw
    on even at the input layer).
    """
    model_copy.add_additional_input_var("ISynPertEps", "scalar", 0.0)
    model_copy.add_var("Noise1", "scalar", 0.0)
    model_copy.add_var("Noise2", "scalar", 0.0)
    model_copy.add_var("Noise3", "scalar", 0.0)
    model_copy.add_var("Noise4", "scalar", 0.0)

    model_copy.append_sim_code(
        """
        Noise1 = gennrand_normal();
        Noise2 = gennrand_normal();
        Noise3 = gennrand_normal();
        Noise4 = gennrand_normal();
        """
    )


# Switches in the ALIF neuron model (ml_genn.neurons.AdaptiveLeakyIntegrateFire) that keep membrane
# noise off by default.
_NODE_NOISE_SWITCHES = (("Sigma = 0.0 * exp(LogSigma);", "Sigma = exp(LogSigma);"),
                        ("V = Alpha * V + Isyn + 0.0 * PertEps;", "V = Alpha * V + Isyn + PertEps;"))


def add_inhibitory_reversal(model_copy, e_inh):
    """Conductance-like inhibition: inhibitory synapses (routed to ISynInh) act through the driving force
    (V - E_inh) / (0 - E_inh), unchanged at rest (V = 0) for small inputs, vanishing at the reversal potential
    E_inh (< 0), so inhibition cannot push V below E_inh (shunting instead of unlimited subtraction)."""
    if e_inh >= 0:
        raise ValueError(f"inhibitory reversal potential must be below rest (0), not {e_inh}")
    model_copy.add_additional_input_var("ISynInh", "scalar", 0.0)
    sim = model_copy.model.get("sim_code", "")
    source = "V = Alpha * V + Isyn"
    if sim.count(source) != 1:
        raise RuntimeError("inhibitory reversal: the ALIF membrane update was not found exactly once")
    # exact step of a conductance G = ISynInh / E_inh (>= 0): V relaxes towards E_inh by (E_inh - V)(1 - exp(-G)),
    # = ISynInh (V - E_inh) / -E_inh for small inputs, and never past E_inh however many inhibitory spikes arrive
    model_copy.replace_sim_code(source, f"V = Alpha * V + Isyn + ({e_inh!r} - V) * (1.0 - exp(-fmax(0.0, ISynInh / ({e_inh!r}))))")


def add_intrinsic_plasticity(model_copy, eta=1e-5, psi_target=0.07, decay=0.999, max_bias=1.0, mode="target"):
    """Intrinsic plasticity: a slow per-neuron bias current IPBias in the membrane update, homeostatic on the
    neuron's own closeness to threshold. psi (the pseudo-derivative, as the hidden rule computes it) is averaged
    into IPPsiBar, the voltage relative to the adaptive threshold (outside refractoriness) into IPVBar; every step
    IPBias += eta * (psi_target - IPPsiBar) * (IPVBar < 0 ? +1 : -1), clipped to +-max_bias. A neuron that spends
    too little time near threshold is moved towards it: up when it sits below (silent), down when it sits above
    (saturated); one that spends too much time there is moved away. No synapse changes, so the learned weights (and
    their ratios) are untouched; only the neuron's operating point moves (cf. intrinsic plasticity, Turrigiano).
    mode "floor": psi_target is a floor; the bias moves only while IPPsiBar is below it (towards threshold, by
    eta * (psi_target - IPPsiBar)) and is left alone otherwise, so neurons are kept from losing all sensitivity
    but their activity level (silenced, sparse) is not otherwise changed."""
    if mode not in ("target", "floor"):
        raise ValueError(f"intrinsic plasticity mode must be 'target' or 'floor', not {mode!r}")
    model_copy.add_var("IPBias", "scalar", 0.0)
    model_copy.add_var("IPPsiBar", "scalar", float(psi_target))
    model_copy.add_var("IPVBar", "scalar", 0.0)
    sim = model_copy.model.get("sim_code", "")
    source = "V = Alpha * V + Isyn"
    if sim.count(source) != 1:
        raise RuntimeError("intrinsic plasticity: the ALIF membrane update was not found exactly once")
    model_copy.replace_sim_code(source, "V = Alpha * V + IPBias + Isyn")
    d, d1 = float(decay), 1.0 - float(decay)
    refrac = "(RefracTime > 0.0)" if model_copy.has_var("RefracTime") else "false"   # no refractory period: never
    model_copy.append_sim_code(f"""
        {{
        const scalar ipThr = Vthresh + (Beta * A);
        const scalar ipPsi = {refrac} ? 0.0
            : (1.0 / Vthresh) * 0.3 * fmax(0.0, 1.0 - fabs((V - ipThr) / Vthresh));
        IPPsiBar = {d!r} * IPPsiBar + {d1!r} * ipPsi;
        if (!{refrac}) {{
            IPVBar = {d!r} * IPVBar + {d1!r} * (V - ipThr);
        }}
        IPBias += {float(eta)!r} * {"fmax(0.0, " if mode == "floor" else "("}{float(psi_target)!r} - IPPsiBar) * ((IPVBar < 0.0) ? 1.0 : -1.0);
        IPBias = fmin(fmax(IPBias, {-float(max_bias)!r}), {float(max_bias)!r});
        }}
        """)


def add_soma_noise(model_copy, sigma, scaling="constant", sigma_unit=None, gain=1.0, tau=1000.0, dt=1.0,
                   inhibitory_channel=False):
    """noise_site "soma": the neuron's own noise sample enters the membrane directly, NoiseAmp * Noise1 every step
    (instead of SynSig * Noise1 per transmitting synapse). Noise1 is still the previous step's sample here (it is
    redrawn by the code appended after the membrane update), the one the synapses would have delivered.
    scaling "constant": NoiseAmp = sigma. "input": NoiseAmp = sigma_unit * gain * NoiseAct, NoiseAct a slow running
    average (time constant tau) of the noise-free synaptic input magnitude |Isyn| (+ |ISynInh|), updated after the
    membrane update, so the amplitude used in a step is the one the synapses read for their bookkeeping."""
    sim = model_copy.model.get("sim_code", "")
    source = "V = Alpha * V + Isyn"
    if sim.count(source) != 1:
        raise RuntimeError("soma noise: the ALIF membrane update was not found exactly once")
    model_copy.add_var("NoiseAmp", "scalar", float(sigma) if scaling == "constant" else float(sigma_unit))
    model_copy.replace_sim_code(source, "V = Alpha * V + Isyn + NoiseAmp * Noise1")
    if scaling == "input":
        model_copy.add_var("NoiseAct", "scalar", 1.0 / float(gain))
        d = float(np.exp(-dt / tau))
        drive = "fabs(Isyn)" + (" + fabs(ISynInh)" if inhibitory_channel else "")
        model_copy.append_sim_code(f"""
        NoiseAct = {d!r} * NoiseAct + {1.0 - d!r} * ({drive});
        NoiseAmp = fmax({float(sigma_unit) * float(gain)!r} * NoiseAct, 1e-9);
        """)
    elif scaling != "constant":
        raise ValueError(f"unknown soma noise scaling {scaling!r}")


def add_shadow(model_copy, *, relay_sigma=None, refrac=True, integrate_during_refrac=True, relative_reset=True,
               inhibitory_channel=False, intrinsic_plasticity=False, align_rate=0.0, align_tau=1000.0, dt=1.0,
               pool_bias=False):
    """The neuron's noise-free shadow: a second membrane (ShadowV, ShadowA, ShadowRef) with the same input, leak,
    adaptation, threshold, reset and refractoriness, but without the injected noise. It is prepended to the step, where
    Noise1 still holds the sample the synapses delivered in this step (it is redrawn later in the step).
    relay_sigma: synapse noise (SynSig * Noise1 per transmitting synapse): the shadow subtracts relay_sigma * Noise1 *
    ISynCount, ISynCount the number of inputs transmitting in this step (the relay connections); None: the input
    carries no noise (soma noise). Inhibition through a reversal potential is not supported."""
    model_copy.add_var("ShadowV", "scalar", 0.0)
    model_copy.add_var("ShadowA", "scalar", 0.0)
    model_copy.add_var("ShadowRef", "scalar", 0.0)
    drive = ("Isyn" + (" + ISynInh" if inhibitory_channel else "") + (" + IPBias" if intrinsic_plasticity else "")
             + (" + PoolBias" if pool_bias else ""))
    if relay_sigma is not None:
        model_copy.add_additional_input_var("ISynCount", "scalar", 0.0)
        drive += f" - {float(relay_sigma)!r} * Noise1 * ISynCount"
    if refrac and not integrate_during_refrac:
        update = f"""if (ShadowRef > 0.0) {{
            ShadowRef -= dt;
            ShadowV = Alpha * ShadowV;
            ShadowA *= Rho;
        }}
        else {{
            ShadowV = Alpha * ShadowV + shIn;
            ShadowA *= Rho;
        }}"""
    else:
        update = """ShadowV = Alpha * ShadowV + shIn;
        ShadowA *= Rho;""" + ("""
        if (ShadowRef > 0.0) {
            ShadowRef -= dt;
        }""" if refrac else "")
    reset = "ShadowV -= (Vthresh - Vreset);" if relative_reset else "ShadowV = Vreset;"
    cond = "ShadowV >= (Vthresh + (Beta * ShadowA))" + (" && ShadowRef <= 0.0" if refrac else "")
    align = ""
    if align_rate > 0:   # the shadow's slow state follows a slow average of the real one (A of the previous step)
        model_copy.add_var("ShadowABar", "scalar", 0.0)
        d = float(np.exp(-dt / align_tau))
        align = (f"ShadowABar = {d!r} * ShadowABar + {1.0 - d!r} * A;\n        "
                 f"ShadowA += {float(align_rate)!r} * (ShadowABar - ShadowA);")
    model_copy.prepend_sim_code(f"""
        {{   // noise-free shadow of this neuron
        {align}
        const scalar shIn = {drive};
        {update}
        if ({cond}) {{
            {reset}
            ShadowA += 1.0;
            {"ShadowRef = TauRefrac;" if refrac else ""}
        }}
        }}
        """)


def add_credit(model_copy, lam):
    """Learned learning signal (rule.credit): the neuron's noise trace H (its own samples, the one delivered in this
    step: prepended, before Noise1 is redrawn), the perturbation estimate of its credit Y = TdE * H (TdE of the
    previous step) and the prediction L of its credit connections (ISynCredit), filtered like a presynaptic trace."""
    model_copy.add_additional_input_var("ISynCredit", "scalar", 0.0)
    for v in ("CreditH", "CreditY", "CreditL"):
        model_copy.add_var(v, "scalar", 0.0)
    model_copy.prepend_sim_code(f"""
        CreditH = {float(lam)!r} * CreditH + Noise1;
        CreditY = TdE * CreditH;
        CreditL = Alpha * CreditL + ISynCredit;
        """)


def add_relevance(model_copy, lam, *, stats_rate, null_rate, k, power, floor, warmup, active=True, signal="noise"):
    """Learned credit relevance gate (rule.relevance). Prepended like add_credit (Noise1: the sample delivered in this
    step; TdE: the previous step's TD error).
    RelH = lambda RelH + Noise1 and RelHP = lambda RelHP + (a normal sample never injected: the placebo), both
    standardised by sqrt(1 - lambda^2). relDn: TdE centred by its running mean RelDm, scaled by its running mean
    absolute deviation RelDa, clipped to +-3. Targets of the relevance connections: RelY = relDn * RelH (ISynRel)
    and RelYP = relDn * RelHP (ISynRelP); their predictions RelF / RelFP are the inputs filtered like a presynaptic
    trace (as CreditL). RelV / RelVP: running second moments of the targets. z = RelF^2 / RelV, zP likewise;
    RelZp: running mean of zP (each step's zP capped at 10x it). RelGate = floor + (1 - floor) z^p / (z^p + (K RelZp)^p),
    1 for the first `warmup` steps."""
    if not active:   # no relevance connections into this population: no evidence, so ungated (RelGate stays 1)
        model_copy.add_var("RelGate", "scalar", 1.0)
        return
    model_copy.add_additional_input_var("ISynRel", "scalar", 0.0)
    model_copy.add_additional_input_var("ISynRelP", "scalar", 0.0)
    for v, init in (("RelH", 0.0), ("RelHP", 0.0), ("RelY", 0.0), ("RelYP", 0.0), ("RelF", 0.0), ("RelFP", 0.0),
                    ("RelV", 1.0), ("RelVP", 1.0), ("RelDm", 0.0), ("RelDa", 1.0), ("RelZp", 1.0), ("RelGate", 1.0),
                    ("RelAge", 0.0)):
        model_copy.add_var(v, "scalar", init)
    lam, a, nr = float(lam), float(stats_rate), float(null_rate)
    c = float(np.sqrt(1.0 - lam * lam))
    p, kk, fl = float(power), float(k), float(floor)
    if signal == "spike":   # "do my spikes make a difference?": the previous step's spike centred by the neuron's
        # running rate RelZm (biased: shared drive makes bystanders look relevant); placebo: a never-used Bernoulli
        # train at the same rate (same variance, no relation to the task)
        for v in ("RelZ", "RelZm"):
            model_copy.add_var(v, "scalar", 0.0)
        model_copy.append_reset_code("RelZ = 1.0;")
        h_in = f"(RelZ - RelZm)"
        hp_in = "((gennrand_uniform() < RelZm ? 1.0 : 0.0) - RelZm)"
        pre = f"RelZm += {a!r} * (RelZ - RelZm);\n        "
        post = "RelZ = 0.0;\n        "
    else:
        h_in, hp_in, pre, post = "Noise1", "gennrand_normal()", "", ""
    model_copy.prepend_sim_code(f"""
        {{
        RelH = {lam!r} * RelH + {h_in};
        RelHP = {lam!r} * RelHP + {hp_in};
        {pre}{post}        RelDm += {a!r} * (TdE - RelDm);
        RelDa += {a!r} * (fabs(TdE - RelDm) - RelDa);
        const scalar relDn = fmin(3.0, fmax(-3.0, (TdE - RelDm) / (RelDa + 1e-6)));
        RelY = relDn * RelH * {c!r};
        RelYP = relDn * RelHP * {c!r};
        RelV += {a!r} * (RelY * RelY - RelV);
        RelVP += {a!r} * (RelYP * RelYP - RelVP);
        RelF = Alpha * RelF + ISynRel;
        RelFP = Alpha * RelFP + ISynRelP;
        const scalar relZ = RelF * RelF / fmax(RelV, 1e-12);
        const scalar relZp = RelFP * RelFP / fmax(RelVP, 1e-12);
        RelZp += {nr!r} * (fmin(relZp, 10.0 * RelZp) - RelZp);
        RelAge += 1.0;
        if (RelAge > {float(warmup)!r}) {{
            // z^p / (z^p + t^p) as 1 / (1 + (t / z)^p): overflow gives 0 or 1, never inf / inf
            const scalar relR = {kk!r} * RelZp / fmax(relZ, 1e-30);
            RelGate = {fl!r} + {1.0 - fl!r} / (1.0 + pow(relR, {p!r}));
        }}
        else {{
            RelGate = 1.0;
        }}
        }}
        """)


def add_route(model_copy, lam, *, prior, stats_rate, in_decay, recursive, own_scale=1.0, score_decay=0.0,
              link_signal="noise", msg_base="Noise1", gate="psi", gate_decay=0.9, trust="learned"):
    """Routed credit (rule.route): the neuron's state for its route links.
    RtScore = psi * RtNz (its noise score: pseudo-derivative times its membrane-filtered noise). RtScoreP is what the
    route links into this neuron regress their sender's input on: link_signal "noise": the previous step's noise score
    (filtered with score_decay); "spike": its centred spike of the previous step (filtered), RtSpk being set by the
    reset code. RtScSq: running mean square of that regressor (bias-corrected). RtIn / RtInBar: its input and running
    mean; RtRoute: the routed signal it receives (ISynRoute); RtOwn / RtRtr: lambda-traces of its own perturbation score
    ((psi - mean psi) * RtNz * own_scale, the neuron-level counterpart of the drift's (psi - psibar) * normXi) and of its
    routed score (psi * RtRoute); RtW: its trust in the routed credit (regression of TD * own on TD * routed, prior: the
    equal-scale weight for `prior` steps); RtMsg = Noise1 (+ RtW * psi * RtRoute if recursive), sent back along its
    route links. Prepended: Noise1 is the sample delivered in this step (as add_credit), TdE the previous step's.
    Headless generalised e-prop: msg_base is what the neuron sends as its own source ("Noise1"; "ISynPool": its motor
    pool's mean noise sample; "0.0": a pure relay); gate "activity" replaces psi in the relayed message and in RtRtr by
    RtGate = min(1, RtAct), RtAct = gate_decay * RtAct + (spike of the previous step); trust "scale": RtW is the
    equal-scale weight sqrt(RtVarO / RtVarR) only."""
    model_copy.add_additional_input_var("ISynRoute", "scalar", 0.0)
    for v in ("RtNz", "RtScore", "RtScoreF", "RtScoreP", "RtScSq", "RtScSqRaw", "RtIn", "RtInBar", "RtRoute", "RtOwn",
              "RtRtr", "RtCov", "RtVarR", "RtVarO", "RtAge", "RtW", "RtMsg", "RtPsiBar", "RtSpk", "RtSpkBar",
              "RtAct", "RtFired", "RtGate"):
        model_copy.add_var(v, "scalar", 0.0)
    a, lam, di, sd = float(stats_rate), float(lam), float(in_decay), float(score_decay)
    if gate not in ("psi", "activity") or trust not in ("learned", "scale"):
        raise ValueError("route gate must be 'psi' or 'activity', trust 'learned' or 'scale'")
    if gate == "activity":
        gate_code = (f"RtAct = {float(gate_decay)!r} * RtAct + RtFired;\n"
                     f"        RtFired = 0.0;\n"
                     f"        RtGate = fmin(1.0, RtAct);")
        model_copy.append_reset_code("RtFired = 1.0;")
        g = "RtGate"
    else:
        gate_code = "RtGate = rtPsi;"
        g = "rtPsi"
    if trust == "scale":
        rtw = "RtW = (RtVarR > 1e-30) ? sqrt(RtVarO / RtVarR) : 0.0;"
    else:
        rtw = (f"RtW = (RtVarR > 1e-30) ? (RtAge * fmax(RtCov, 0.0) / RtVarR + {float(prior)!r} * sqrt(RtVarO / RtVarR))\n"
               f"                                 / (RtAge + {float(prior)!r}) : 0.0;")
    if link_signal == "spike":
        score = (f"RtNz = Alpha * RtNz + Noise1;\n"
                 f"        RtScore = rtPsi * RtNz;\n"
                 f"        RtSpkBar = {1.0 - a!r} * RtSpkBar + {a!r} * RtSpk;\n"
                 f"        RtScoreF = {sd!r} * RtScoreF + (RtSpk - RtSpkBar);\n"
                 f"        RtScoreP = RtScoreF;\n"            # the previous step's spike reaches its targets now
                 f"        RtSpk = 0.0;")
        model_copy.append_reset_code("RtSpk = 1.0;")
    else:
        score = (f"RtScoreP = RtScoreF;\n"
                 f"        RtNz = Alpha * RtNz + Noise1;\n"
                 f"        RtScore = rtPsi * RtNz;\n"
                 f"        RtScoreF = {sd!r} * RtScoreF + RtScore;")
    model_copy.prepend_sim_code(f"""
        {{
        const scalar rtPsi = (1.0 / Vthresh) * 0.3 * fmax(0.0, 1.0 - fabs((V - (Vthresh + (Beta * A))) / Vthresh));
        RtPsiBar = {1.0 - a!r} * RtPsiBar + {a!r} * rtPsi;
        {score}
        RtScSqRaw = {1.0 - a!r} * RtScSqRaw + {a!r} * RtScoreP * RtScoreP;
        RtScSq = RtScSqRaw / (1.0 - pow({1.0 - a!r}, RtAge + 1.0));
        RtRoute = ISynRoute;
        RtOwn = {lam!r} * RtOwn + (rtPsi - RtPsiBar) * RtNz * {float(own_scale)!r};
        {gate_code}
        RtRtr = {lam!r} * RtRtr + {g} * RtRoute;
        const scalar rtTd2 = TdE * TdE;
        RtCov += {a!r} * (rtTd2 * RtOwn * RtRtr - RtCov);
        RtVarR += {a!r} * (rtTd2 * RtRtr * RtRtr - RtVarR);
        RtVarO += {a!r} * (rtTd2 * RtOwn * RtOwn - RtVarO);
        RtAge += 1.0;
        {rtw}
        RtMsg = {msg_base}{f" + RtW * {g} * RtRoute" if recursive else ""};
        RtIn = Isyn;
        RtInBar = {di!r} * RtInBar + {1.0 - di!r} * Isyn;
        }}
        """)


def add_pool_noise(model_copy):
    """headless pool credit: PoolNoise = the pool's mean noise sample this step (ISynPool, from the fixed relay synapses
    within the motor pool, each carrying 1 / pool size * Noise1 of a member)."""
    model_copy.add_additional_input_var("ISynPool", "scalar", 0.0)
    model_copy.add_var("PoolNoise", "scalar", 0.0)
    model_copy.prepend_sim_code("PoolNoise = ISynPool;")


def add_pool_bias(model_copy):
    """headless pool homeostasis: PoolBias, a current added to the input, set by the training script per motor pool
    (each pool's bias moves toward its fair share of the decisions). Added to the input of the final integration line
    "V = Alpha * V + <input>;", whatever earlier edits put there (intrinsic plasticity, soma noise, inhibitory channel
    or reversal); the neuron-type rewrites (black box, resonator, plateau) come after and wrap it with the input."""
    import re
    model_copy.add_var("PoolBias", "scalar", 0.0)
    code = model_copy.model.get("sim_code", "")
    found = list(re.finditer(r"V = Alpha \* V \+ (.*?);", code))
    if len(found) != 1:
        raise RuntimeError(f"pool bias: expected one membrane integration line 'V = Alpha * V + ...;', found "
                           f"{len(found)}")
    m = found[0]
    model_copy.model["sim_code"] = code[:m.start()] + f"V = Alpha * V + {m.group(1)} + PoolBias;" + code[m.end():]


def add_reward_input(model_copy):
    """The reward a neuron receives from reward neurons (local.learned_reward): ISynReward filtered like a presynaptic
    trace, RewIn = Alpha RewIn + ISynReward (it does not enter the membrane)."""
    model_copy.add_additional_input_var("ISynReward", "scalar", 0.0)
    model_copy.add_var("RewIn", "scalar", 0.0)
    model_copy.append_sim_code("""
        RewIn = Alpha * RewIn + ISynReward;
        """)


def add_inhibitory_channel(model_copy):
    """Route inhibitory synapses to their own input ISynInh, added to the membrane like Isyn (current-based, as
    before); used when the neuron needs to know the inhibition it receives (decorrelation reward)."""
    model_copy.add_additional_input_var("ISynInh", "scalar", 0.0)
    sim = model_copy.model.get("sim_code", "")
    source = "V = Alpha * V + Isyn"
    if sim.count(source) != 1:
        raise RuntimeError("inhibitory channel: the ALIF membrane update was not found exactly once")
    model_copy.replace_sim_code(source, "V = Alpha * V + Isyn + ISynInh")


def add_cancel_tracking(model_copy, tau, dt):
    """Neuron state for the cancellation reward: DExc, the change of the excitatory drive this step (with the
    inhibitory channel, Isyn holds the excitatory input only), and DExcMean, its running average (time constant tau)."""
    model_copy.add_var("PrevExc", "scalar", 0.0)
    model_copy.add_var("DExc", "scalar", 0.0)
    model_copy.add_var("DExcMean", "scalar", 0.0)
    decay = float(np.exp(-dt / tau))
    model_copy.append_sim_code(f"""
        DExc = fabs(Isyn - PrevExc);
        DExcMean = {decay!r} * DExcMean + {1.0 - decay!r} * DExc;
        PrevExc = Isyn;
        """)


def add_decorr_tracking(model_copy, tau, dt):
    """Neuron state for the decorrelation reward: InhNow, the magnitude of the inhibitory input this step, and
    InhMean, its running average (time constant tau)."""
    model_copy.add_var("InhNow", "scalar", 0.0)
    model_copy.add_var("InhMean", "scalar", 0.0)
    model_copy.add_var("InhVar", "scalar", 0.0)
    decay = float(np.exp(-dt / tau))
    model_copy.append_sim_code(f"""
        InhNow = fabs(ISynInh);
        InhMean = {decay!r} * InhMean + {1.0 - decay!r} * InhNow;
        InhVar = {decay!r} * InhVar + {1.0 - decay!r} * (InhNow - InhMean) * (InhNow - InhMean);
        """)


def add_inhibition_tracking(model_copy, tau, warmup, dt, reversal):
    """Neuron state for local synaptic scaling of plastic inhibition: InhAvg, a running average (time constant tau)
    of the magnitude of the inhibitory current received on the plastic-inhibition channel, and InhTarget, that
    average captured once at time `warmup`. Without an inhibitory reversal the plastic inhibitory synapses get their
    own input channel ISynPI, added to the membrane like Isyn; with it they share ISynInh."""
    channel = "ISynInh" if reversal else "ISynPI"
    if not reversal:
        model_copy.add_additional_input_var("ISynPI", "scalar", 0.0)
        sim = model_copy.model.get("sim_code", "")
        source = "V = Alpha * V + Isyn"
        if sim.count(source) != 1:
            raise RuntimeError("inhibition tracking: the ALIF membrane update was not found exactly once")
        model_copy.replace_sim_code(source, "V = Alpha * V + Isyn + ISynPI")
    model_copy.add_var("InhAvg", "scalar", 0.0)
    model_copy.add_var("InhTarget", "scalar", 0.0)
    decay = float(np.exp(-dt / tau))
    model_copy.append_sim_code(f"""
        InhAvg = {decay!r} * InhAvg + {1.0 - decay!r} * fabs({channel});
        if (InhTarget == 0.0 && t >= {float(warmup)!r}) {{
            InhTarget = fmax(InhAvg, 1e-6);
        }}
        """)


def add_explore_noise(model_copy, sigma):
    """Uncredited exploration noise (rule.explore_noise): sigma * N(0, 1) from its own draw enters the membrane every
    step; it is not Noise1 and never reaches the noise trace, so no score credits it."""
    sim = model_copy.model.get("sim_code", "")
    source = "V = Alpha * V + Isyn"
    if sim.count(source) != 1:
        raise RuntimeError("explore noise: the ALIF membrane update was not found exactly once")
    model_copy.add_param("ExploreSigma", "scalar", float(sigma))
    model_copy.replace_sim_code(source, "V = Alpha * V + Isyn + ExploreSigma * gennrand_normal()")


def add_activity_deviation(model_copy, decay=0.999):
    """The neuron's activity deviation, for the back links (rule backprop_source "links"): ZDev = its spike trace
    (+1 per spike, x Alpha per step, as HebbZ) minus that trace's running mean (decay), read by the links that relay
    it to the neurons in its cone of influence."""
    for v in ("ZDevT", "ZDevM", "ZDev"):
        model_copy.add_var(v, "scalar", 0.0)
    model_copy.append_sim_code(f"""
        ZDevT *= Alpha;
        ZDevM = {float(decay)!r} * ZDevM + {float(1 - decay)!r} * ZDevT;
        ZDev = ZDevT - ZDevM;
        """)
    model_copy.append_reset_code("ZDevT += 1.0;")


def enable_node_noise(model_copy):
    """Turn on membrane ("node") noise in an ALIF hidden neuron: PertEps = Sigma * N(0, 1) is added to
    the membrane and filtered into PertEpsTrace by the neuron model itself."""
    sim = model_copy.model.get("sim_code", "")
    for source, target in _NODE_NOISE_SWITCHES:
        if source not in sim:
            raise RuntimeError(f"node noise: '{source}' not found in the ALIF sim code; the neuron "
                               "model changed, update _NODE_NOISE_SWITCHES")
        model_copy.replace_sim_code(source, target)


def apply_black_box(model_copy, coefficients):
    """Turn a (modified) ALIF hidden neuron into a black-box neuron (ml_genn.neurons.BlackBoxALIF): per-neuron
    nonlinear leak, saturating input, threshold, partial reset, adaptation and refractory integration. Applied after
    every other modification, on the final integration line "V = Alpha * V + <input>;". With the coefficients of
    heterogeneity 0 the generated arithmetic equals the standard neuron's exactly."""
    import re
    for name, value in coefficients.items():
        if name == "Beta":
            model_copy.var_vals["Beta"] = value
        else:
            model_copy.add_var(name, "scalar", value)
    code = model_copy.model["sim_code"]
    m = re.search(r"V = Alpha \* V \+ (.*?);", code)
    if m is None:
        raise RuntimeError("black-box neuron: integration line not found")
    inp = m.group(1)
    new = (f"if (RefracTime <= 0.0 || IntRefr > 0.5) {{\n"
           f"    V = LeakA * V + LeakB * tanh(LeakC * V) + InG * ((InS > 1e5) ? ({inp}) : InS * tanh(({inp}) / InS));\n"
           f"}}")
    code = code[:m.start()] + new + code[m.end():]
    if "A *= Rho;" not in code:
        raise RuntimeError("black-box neuron: adaptation line not found")
    code = code.replace("A *= Rho;", "A *= RhoJ;")
    model_copy.model["sim_code"] = code
    thr = model_copy.model["threshold_condition_code"]
    if "Vthresh + (Beta * A)" not in thr:
        raise RuntimeError("black-box neuron: threshold not found")
    model_copy.model["threshold_condition_code"] = thr.replace("Vthresh + (Beta * A)", "Thr + (Beta * A)")
    reset = model_copy.model["reset_code"]
    if "V -= (Vthresh - Vreset);" not in reset:
        raise RuntimeError("black-box neuron: needs the relative reset")
    model_copy.model["reset_code"] = reset.replace("V -= (Vthresh - Vreset);", "V -= ResetF * (Thr - Vreset);")


def apply_resonator(model_copy, cos_t, sin_t, gain):
    """Turn a (modified) ALIF hidden neuron into a resonate-and-fire neuron (ml_genn.neurons.ResonatorALIF): V and a
    second variable W rotate by the angle with cosine cos_t / sine sin_t while decaying by Alpha; the input enters V
    scaled by gain. Applied on the final integration line "V = Alpha * V + <input>;" after every other modification.
    With cos_t = 1, sin_t = 0 and gain = 1 the arithmetic equals the standard neuron's (W stays 0)."""
    import re
    model_copy.add_var("W", "scalar", 0.0)
    model_copy.add_param("RCos", "scalar", cos_t)
    model_copy.add_param("RSin", "scalar", sin_t)
    model_copy.add_param("RGain", "scalar", gain)
    code = model_copy.model["sim_code"]
    m = re.search(r"V = Alpha \* V \+ (.*?);", code)
    if m is None:
        raise RuntimeError("resonator neuron: integration line not found")
    inp = m.group(1)
    new = (f"{{\n    const scalar vOld = V;\n"
           f"    V = Alpha * ((RCos * vOld) - (RSin * W)) + RGain * ({inp});\n"
           f"    W = Alpha * ((RSin * vOld) + (RCos * W));\n}}")
    model_copy.model["sim_code"] = code[:m.start()] + new + code[m.end():]


def apply_plateau(model_copy, g, theta_p, s, tau_p, gain, slope=False):
    """Add the bistable persistent current of ml_genn.neurons.PlateauALIF to a (modified) ALIF hidden neuron, on the
    final integration line "V = Alpha * V + <input>;" after every other modification. P is updated from the voltage
    before this step's integration. With g = 0 and gain = 1 the voltage arithmetic equals the standard neuron's."""
    import re
    model_copy.add_var("P", "scalar", 0.0)
    for name, value in (("PlatG", g), ("PlatTheta", theta_p), ("PlatS", s), ("PlatTau", tau_p), ("PlatGain", gain)):
        model_copy.add_param(name, "scalar", value)
    code = model_copy.model["sim_code"]
    m = re.search(r"V = Alpha \* V \+ (.*?);", code)
    if m is None:
        raise RuntimeError("plateau neuron: integration line not found")
    inp = m.group(1)
    if slope:   # PSlope = dP/dV of this step's update (jacobian_latch_learn: the latch's switch eligibility)
        model_copy.add_var("PSlope", "scalar", 0.0)
        new = (f"{{\n    const scalar pOld = P;\n"
               f"    const scalar pSg = 1.0 / (1.0 + exp(-(V - PlatTheta) / PlatS));\n"
               f"    PSlope = pSg * (1.0 - pSg) / (PlatS * PlatTau);\n"
               f"    P = P + (pSg - P) / PlatTau;\n"
               f"    V = Alpha * V + PlatG * pOld + PlatGain * ({inp});\n}}")
    else:
        new = (f"{{\n    const scalar pOld = P;\n"
               f"    P = P + ((1.0 / (1.0 + exp(-(V - PlatTheta) / PlatS))) - P) / PlatTau;\n"
               f"    V = Alpha * V + PlatG * pOld + PlatGain * ({inp});\n}}")
    model_copy.model["sim_code"] = code[:m.start()] + new + code[m.end():]


def retarget_dual_threshold(model_copy):
    """ml_genn.neurons.DualWeightLIF: its threshold is Vthresh - M (M the threshold integrator), where the compiler's
    edits (intrinsic plasticity, ...) wrote the ALIF threshold Vthresh + Beta A. Rewrites every such expression; the
    neuron has no A or Beta, so any reference left is an error."""
    import re
    for key in ("sim_code", "reset_code", "threshold_condition_code"):
        code = model_copy.model.get(key)
        if not code:
            continue
        code = code.replace("(Beta * A)", "(-M)").replace("Beta * A", "(-M)")
        if re.search(r"\b(A|Beta)\b", code):
            raise RuntimeError(f"dual-weight LIF: an ALIF adaptation reference is left in its {key}")
        model_copy.model[key] = code



def retarget_latch_threshold(model_copy):
    """ml_genn.neurons.LatchLIF: its threshold is Vthresh - Kappa PThr (PThr the latch before this step's update),
    where the compiler's edits wrote the ALIF threshold Vthresh + Beta A."""
    import re
    for key in ("sim_code", "reset_code", "threshold_condition_code"):
        code = model_copy.model.get(key)
        if not code:
            continue
        code = code.replace("(Beta * A)", "(-Kappa * PThr)").replace("Beta * A", "(-Kappa * PThr)")
        if re.search(r"\b(A|Beta)\b", code):
            raise RuntimeError(f"latch LIF: an ALIF adaptation reference is left in its {key}")
        model_copy.model[key] = code



def add_latch_kappa_learning(model_copy, learn):
    """Per-neuron learning of a LatchLIF's Kappa, mirroring the synapse rule's terms with the threshold's
    sensitivity to Kappa (dz/dKappa = psi (PThr + Kappa dP/dKappa)) in place of the presynaptic trace:
      e-prop: KEl = psi (PThr + Kappa DPK), DPK <- (Rho + (1-Rho) Kappa Phi) DPK + (1-Rho) Phi PThr;
              KTrE <- lam KTrE + KEl * PG;  dK += eprop * delta * KTrE
      noise (ours): the threshold uses Kappa + KSig * KXi, a perturbation KSig KXi PThr of the drive;
              drift score (psi - psibar) PThr KXi / KSig, G score -psibar PThr KXi / KSig, each lam-traced;
              dK += drift * delta * KTrP + gradient * delta * KTrG
    Kappa -= eta * dK (the weights' convention w -= lr * DeltaG), clipped to [k_min, k_max]. delta = TdE + PRew."""
    lam = float(learn.get("lam", 0.985))
    for name in ("DPK", "KTrE", "KTrP", "KTrG", "KPsiBar"):
        model_copy.add_var(name, "scalar", 0.0)
    params = {"KEta": float(learn.get("eta", 1e-4)), "KCe": float(learn.get("eprop", 0.0)),
              "KCd": float(learn.get("drift", 0.0)), "KCg": float(learn.get("gradient", 0.0)),
              "KLam": lam, "KMin": float(learn.get("k_min", -1.5)), "KMax": float(learn.get("k_max", 1.5))}
    for k, v in params.items():
        model_copy.add_param(k, "scalar", v)
    model_copy.append_sim_code("""
        {
        const scalar kPsi = (RefracTime > 0.0) ? 0.0 :
            (1.0 / Vthresh) * 0.3 * fmax(0.0, 1.0 - fabs((V - (Vthresh - Kappa * PThr)) / Vthresh));
        KPsiBar = 0.99 * KPsiBar + 0.01 * kPsi;
        const scalar kEl = kPsi * (PThr + Kappa * DPK);
        DPK = (Rho + (1.0 - Rho) * Kappa * Phi) * DPK + (1.0 - Rho) * Phi * PThr;
        KTrE = KLam * KTrE + kEl * PG;
        KTrP = KLam * KTrP + (kPsi - KPsiBar) * PThr * KXi / KSig;
        KTrG = KLam * KTrG - KPsiBar * PThr * KXi / KSig;
        const scalar kDelta = TdE + PRew;
        const scalar dK = KCe * kDelta * KTrE + KCd * kDelta * KTrP + KCg * kDelta * KTrG;
        Kappa = fmin(KMax, fmax(KMin, Kappa - KEta * dK));
        }
        """)
