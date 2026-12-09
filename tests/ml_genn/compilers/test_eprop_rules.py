"""Tests of the modular e-prop compiler (ml_genn.compilers.eprop).

* every hidden-rule preset compiles and trains a small RL network without errors or NaNs;
* the generated hidden model contains only the terms a configuration uses;
* the "original" preset reproduces the monolithic compiler (ml_genn.compilers.eprop_compiler)
  step by step on the same network, seed and input sequence.

Backend: GeNN's single-threaded CPU backend by default (set MLGENN_TEST_BACKEND to override).
"""
import os
import sys
from dataclasses import replace

import re

import numpy as np
import pytest

from ml_genn import Connection, Network, Population
from ml_genn.connectivity import Dense, FixedProbability
from ml_genn.initializers import Normal
from ml_genn.neurons import AdaptiveLeakyIntegrateFire, LeakyIntegrate, PoissonInput
from ml_genn.optimisers import AdaBelief, SGD
from ml_genn.utils.callback_list import CallbackList

from ml_genn.compilers.eprop import (EPropCompiler, PRESETS, PolicyType, HiddenRuleConfig,
                                     NoisePlacement, FactorNorm, hidden_rule_from_dict, build_td_hidden_model, default_params)

BACKEND = os.environ.get("MLGENN_TEST_BACKEND", "single_threaded_cpu")
K = 10                       # simulation steps per action
N_IN, N_HID = 8, 12


def _network(seed=0):
    rng = np.random.default_rng(seed)
    w = lambda shape, mean, sd: (mean + sd * rng.standard_normal(shape)).astype(np.float32)
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        hid = Population(AdaptiveLeakyIntegrateFire(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0,
                                                    tau_adapt=300.0), N_HID)
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        Connection(inp, hid, Dense(w((N_IN, N_HID), 0.15, 0.05)))
        Connection(hid, hid, Dense(w((N_HID, N_HID), 0.0, 0.05)))
        Connection(hid, pol, Dense(w((N_HID, 4), 0.0, 0.5)))
        Connection(hid, val, Dense(w((N_HID, 1), 0.0, 0.5)))
        Connection(hid, pol, Dense(w((N_HID, 4), 0.0, 0.5)), feedback_name="policy_feedback")
        Connection(hid, val, Dense(w((N_HID, 1), 0.0, 0.5)), feedback_name="value_feedback")
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        Connection(hid, val, Dense(weight=1.0), feedback_name="tde_transport")
    return net, inp, hid, pol, val


def _compile(compiler_cls, name, policy_type, net_tuple=None, **kw):
    net, inp, hid, pol, val = net_tuple if net_tuple is not None else _network()
    if "population_optimisers" in kw and callable(kw["population_optimisers"]):
        kw["population_optimisers"] = kw["population_optimisers"](hid)   # needs the hidden population itself
    if "population_ip" in kw and callable(kw["population_ip"]):
        kw["population_ip"] = kw["population_ip"](hid)
    gamma, lam = 0.5 ** (1 / K), 0.8 ** (1 / K)
    optimiser = kw.pop("optimiser", None) or AdaBelief(1e-3, beta1=0.99, beta2=0.99999)
    compiler = compiler_cls(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=optimiser, c_reg=1e-4, batch_size=1,
        feedback_type="random", reward_decay=0.1 ** (1 / K), gamma=gamma, td_lambda=lam,
        train_output_bias=False, reset_time_between_batches=False,
        entropy_coeff=0.0, entropy_coeff_decay=1.0, entropy_coeff_min=0.0,
        policy_heads={pol: policy_type}, value_head=val, rng_seed=1234, backend=BACKEND, **kw)
    return compiler.compile(net, name), inp, hid, pol, val


def _run(compiled, inp, pol, val, steps=200, inspect=None, probe=None):
    """Scripted episode: fixed input rates, a fixed policy-gradient pattern after every action and an
    alternating reward. Returns the hidden-layer weights after every K steps."""
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled,
                      num_batches=1, num_epochs=1)
    rates = np.linspace(0.2, 0.8, N_IN).astype(np.float32)
    pg = np.array([0.3, -0.7, 0.2, 0.2], np.float32)
    history = []
    with compiled:
        if probe is not None:
            probe(compiled, "start")
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: rates})
        upd = 0
        for t in range(steps):
            if t % K == K - 1:
                p = compiled.neuron_populations[pol]
                p.vars["pre_PG"].view[:] = pg; p.push_var_to_device("pre_PG")
                compiled.losses[val].set_var(compiled.neuron_populations[val], "reward",
                                             1.0 if (t // K) % 2 == 0 else -1.0)
            compiled.step_time(cb)
            compiled.genn_model.custom_update("GradientLearn")
            if any("DeltaGG" in pop.vars for pop in compiled.connection_populations.values()):
                compiled.genn_model.custom_update("GradientLearnG")      # split_optimiser
            for o, cus in compiled.optimisers:
                for c in cus:
                    upd += 1; o.set_step(c, upd)
            if t % K == K - 1:
                ws = []
                for conn, pop in compiled.connection_populations.items():
                    if conn.target().name == compiled_hidden_name(compiled) and not conn.is_feedback:
                        pop.vars["g"].pull_from_device(); ws.append(pop.vars["g"].values.copy())
                history.append(np.concatenate([w.ravel() for w in ws]))
            if inspect is not None:
                _accumulate_activity(compiled, inspect)
        if probe is not None:
            probe(compiled, "end")
    return np.array(history)


def _accumulate_activity(compiled, acc):
    """Sum of |value| over time of every hidden-synapse trace and the hidden neurons' PertEpsTrace."""
    hid = compiled_hidden_name(compiled)
    for conn, pop in compiled.connection_populations.items():
        if conn.target().name != hid or conn.is_feedback:
            continue
        for name in ("NoiseTrace", "FreshEps", "RLNoiseTrace", "RLNoisePtrace", "RLNoiseGtrace", "RLTrace"):
            if name in pop.vars:
                pop.vars[name].pull_from_device()
                acc[name] = acc.get(name, 0.0) + float(np.abs(pop.vars[name].values).sum())
    for p, npop in compiled.neuron_populations.items():
        if p.name == hid:
            npop.vars["PertEpsTrace"].pull_from_device()
            acc["PertEpsTrace"] = acc.get("PertEpsTrace", 0.0) + float(np.abs(npop.vars["PertEpsTrace"].view).sum())


def compiled_hidden_name(compiled):
    return [p.name for p in compiled.neuron_populations if isinstance(p.neuron, AdaptiveLeakyIntegrateFire)][0]


# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_presets_compile_and_train(preset, request):
    if preset.startswith("symmetric_hybrid"):
        pytest.skip("needs a core/field network: test_symmetric_hybrid_splits_the_network")
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name.replace("[", "_").replace("]", ""),
                                            PolicyType.GENERIC, hidden_rule=preset,
                                            f_target=120.0 if preset == "baseline" else 10.0)
    acc = {}
    h = _run(compiled, inp, pol, val, steps=100, inspect=acc)
    assert np.all(np.isfinite(h))
    if preset == "reservoir":                     # no hidden learning by design
        assert np.all(h[-1] == h[0]), "reservoir hidden weights changed"
        return
    assert np.any(h[-1] != h[0]), "hidden weights did not change"
    rule = PRESETS[preset]
    # noise is injected exactly where the configuration says
    if rule.noise is NoisePlacement.NODE:
        assert acc["PertEpsTrace"] > 0 and "NoiseTrace" not in acc
    else:
        assert acc["PertEpsTrace"] == 0, "membrane noise must be off unless noise=NODE"
    if rule.noise in (NoisePlacement.WEIGHT_SHARED, NoisePlacement.WEIGHT_INDEPENDENT):
        assert acc.get("NoiseTrace", 0) > 0 or acc.get("FreshEps", -1) >= 0
    if rule.noise is NoisePlacement.NONE:
        assert "NoiseTrace" not in acc and "FreshEps" not in acc
    # every declared learning trace carries signal
    for name in ("RLNoiseTrace", "RLNoisePtrace", "RLNoiseGtrace", "RLTrace"):
        if name in acc:
            assert acc[name] > 0, f"{name} stayed zero"


def test_generated_models_are_compact():
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61,
              td_lambda=0.99)
    code = lambda name: build_td_hidden_model(PRESETS[name], **kw)["model"]
    syn = lambda name: code(name)["synapse_dynamics_code"]
    names = lambda name: {v[0] for v in code(name)["vars"]} | {v[0] for v in code(name)["post_vars"]}
    assert "PsiBar" not in names("original")                      # gate psi only
    assert "RLNoiseTrace" in names("proposed") and "RLNoisePtrace" not in names("proposed")
    assert {"RLNoisePtrace", "RLNoiseGtrace", "AbsTd"} <= names("proposed_homeostat")
    assert "NoiseTrace" not in names("unbiased") and "FreshEps" in names("unbiased")
    assert "NoiseTrace" not in names("eprop") and "RLTrace" in names("eprop")
    assert "0.0 *" not in syn("gradient_only") and "0.0 *" not in syn("proposed")
    assert "RLNoise" not in syn("baseline") and "CReg * (FAvg - FTarget) * eFiltered" in syn("baseline")
    with pytest.raises(ValueError):
        HiddenRuleConfig(noise=NoisePlacement.NONE, drift=1.0, gradient=1.0)


def test_original_preset_matches_monolithic_compiler(request):
    """The repository's monolithic compiler implements the original rule without the (1 - alpha^2)
    normalisation; the refactor reproduces it with kappa=False."""
    from ml_genn.compilers.eprop_compiler import EPropCompiler as MonolithicCompiler, PolicyTypes
    base = request.node.name
    mono, inp_m, _, pol_m, val_m = _compile(MonolithicCompiler, base + "_mono", PolicyTypes.GENERIC)
    h_mono = _run(mono, inp_m, pol_m, val_m)
    rule = replace(PRESETS["original"], kappa=False)
    new, inp_n, _, pol_n, val_n = _compile(EPropCompiler, base + "_new", PolicyType.GENERIC, hidden_rule=rule)
    h_new = _run(new, inp_n, pol_n, val_n)
    assert h_mono.shape == h_new.shape
    assert np.any(h_mono[-1] != h_mono[0])
    np.testing.assert_allclose(h_new, h_mono, rtol=1e-5, atol=1e-7)


def test_center_eligibility_subtracts_each_synapse_running_mean_increment():
    """center_eligibility: the drift trace integrates the increment minus the synapse's running mean of it (the part
    shared by all states); the mean follows the raw increment with the given decay."""
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    cfg = replace(PRESETS["drift_only"], center_drift=True, center_eligibility=0.9999)
    model = build_td_hidden_model(cfg, **kw)["model"]
    syn = model["synapse_dynamics_code"]
    assert "EligMean" in {v[0] for v in model["vars"]}
    assert "RLNoisePtrace = Lambda * RLNoisePtrace + (pInc - EligMean);" in syn
    assert re.search(r"EligMean = 0\.9999 \* EligMean \+ (0\.0001|1e-04|0\.00010*\d*) \* pInc;", syn)
    # the mean is updated after the trace uses it
    assert syn.index("(pInc - EligMean)") < syn.index("EligMean = ")
    plain = build_td_hidden_model(replace(cfg, center_eligibility=None), **kw)["model"]
    assert "EligMean" not in {v[0] for v in plain["vars"]}


def test_hebb_adds_a_td_gated_covariance_term():
    """hebb: DeltaG -= c_B * (delta - mean) * trace[(zpost - mean zpost) * ZFilter] (w -= lr * DeltaG, so a positive TD
    error strengthens the active inputs of neurons that fired above their running average); no noise needed."""
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    cfg = replace(PRESETS["drift_only"], center_drift=True, hebb=0.5)
    model = build_td_hidden_model(cfg, **kw)["model"]
    syn, post = model["synapse_dynamics_code"], model["post_dynamics_code"]
    assert "RLHebbTrace" in {v[0] for v in model["vars"]}
    assert {"HebbZ", "HebbMean"} <= {v[0] for v in model["post_vars"]}
    assert "- 0.5 * (reward - TdMean) * RLHebbTrace" in syn[syn.index("DeltaG +="):].split(";")[0]
    assert "RLHebbTrace = Lambda * RLHebbTrace + (HebbZ - HebbMean) * ZFilter;" in syn
    assert syn.index("* RLHebbTrace") < syn.index("RLHebbTrace = ")          # the term uses the trace before its update
    assert "HebbZ += 1.0;" in model["post_spike_code"]
    assert post.index("HebbMean = ") < post.index("HebbZ *= Alpha;")
    alone = build_td_hidden_model(replace(PRESETS["drift_only"], drift=0.0, hebb=1.0, center_drift=True), **kw)["model"]
    dg = alone["synapse_dynamics_code"]
    assert "RLNoisePtrace" not in dg and "RLHebbTrace" in dg
    plain = build_td_hidden_model(PRESETS["drift_only"], **kw)["model"]
    assert "RLHebbTrace" not in {v[0] for v in plain["vars"]} and "HebbZ" not in plain["post_spike_code"]


def test_contrast_is_part_of_the_shared_local_reward_and_follows_its_route():
    """local.contrast: r_i = (delta - mean) * trace[(zpost - mean zpost)^2] is added to the neuron's local reward
    (LocR, one baseline), credited by the local route like the other local rewards; in DeltaGG under split_optimiser."""
    from ml_genn.compilers.eprop.variants import LocalObjectives, LocalRoute
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    for route, score in ((LocalRoute.GRADIENT_INSTANT, "(-PsiBar * ZFilter * normXi)"),
                         (LocalRoute.GRADIENT_TRACE, "RLNoiseGtrace")):
        loc = LocalObjectives(route=route, dv=0.0, vreg=0.0, rate=0.0, decorr=1.0, contrast=2.0)
        cfg = replace(PRESETS["drift_only"], drift=0.0, center_drift=True, local=loc)
        model = build_td_hidden_model(cfg, **kw)["model"]
        syn, post = model["synapse_dynamics_code"], model["post_dynamics_code"]
        assert {"HebbZ", "HebbMean", "ContrD", "ContrR", "LocR"} <= {v[0] for v in model["post_vars"]}
        assert "ContrMean" not in {v[0] for v in model["post_vars"]}
        locr = post[post.index("LocR = "):].split(";")[0]
        assert "+ 2.0 * ContrR" in locr and "ZDec" in locr                     # one reward with decorr
        assert f"(LocR - LocMean) * {score}" in syn[syn.index("DeltaG +="):].split(";")[0]
        assert "ContrR = (TdE_post + PRew_post - TdMean) * ContrD;" in post
        assert "ContrD = Lambda * ContrD + (HebbZ - HebbMean) * (HebbZ - HebbMean);" in post
        # the reward uses the deviation trace before this step, the trace the spike trace before its decay, and LocR
        # the reward of this step
        assert post.index("ContrR = ") < post.index("ContrD = ") < post.index("HebbZ *= Alpha;")
        assert post.index("ContrR = ") < post.index("LocR = ")
    split = build_td_hidden_model(replace(PRESETS["proposed"], split_optimiser=True, local=LocalObjectives(
        dv=0.0, vreg=0.0, rate=0.0, contrast=1.0)), **kw)["model"]["synapse_dynamics_code"]
    assert "LocR" in split[split.index("DeltaGG +="):].split(";")[0]
    plain = build_td_hidden_model(PRESETS["drift_only"], **kw)["model"]
    assert "ContrD" not in {v[0] for v in plain["post_vars"]}


def test_contrast_route_credits_it_on_its_own():
    """contrast_route different from route: its own baseline and score (GRADIENT_TRACE: the runs of 2026-11-11)."""
    from ml_genn.compilers.eprop.variants import LocalObjectives, LocalRoute
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    loc = LocalObjectives(route=LocalRoute.GRADIENT_INSTANT, dv=0.0, vreg=0.0, rate=0.0, decorr=1.0, contrast=2.0,
                          contrast_route=LocalRoute.GRADIENT_TRACE)
    model = build_td_hidden_model(replace(PRESETS["drift_only"], drift=0.0, center_drift=True, local=loc), **kw)["model"]
    syn, post = model["synapse_dynamics_code"], model["post_dynamics_code"]
    assert "ContrMean" in {v[0] for v in model["post_vars"]} and "ContrR" not in post[post.index("LocR = "):].split(";")[0]
    dg = syn[syn.index("DeltaG +="):].split(";")[0]
    assert "2.0 * (ContrR - ContrMean) * RLNoiseGtrace" in dg and "(LocR - LocMean) * (-PsiBar" in dg
    r = hidden_rule_from_dict({"preset": "proposed", "local": {"contrast": 1.0, "contrast_route": "GRADIENT_TRACE"}})
    assert r.local.contrast_route is LocalRoute.GRADIENT_TRACE
    with pytest.raises(ValueError):
        hidden_rule_from_dict({"preset": "proposed", "local": {"contrast": 1.0, "contrast_route": "WHOLE_TRACE"}})


def test_gated_contrast_baselines():
    """contrast_baseline: delta * (ContrD - mean ContrD) or delta * (ContrD - per-synapse critic of ContrD)."""
    from ml_genn.compilers.eprop.variants import LocalObjectives, LocalRoute
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    loc = LocalObjectives(route=LocalRoute.GRADIENT_INSTANT, dv=0.0, vreg=0.0, rate=0.0, decorr=1.0, contrast=2.0,
                          contrast_route=LocalRoute.GRADIENT_TRACE, contrast_baseline="gated_mean")
    m = build_td_hidden_model(replace(PRESETS["drift_only"], drift=0.0, center_drift=True, local=loc), **kw)["model"]
    syn, post, pv = m["synapse_dynamics_code"], m["post_dynamics_code"], {v[0] for v in m["post_vars"]}
    assert {"ContrQ", "ContrMod", "ContrQMean"} <= pv
    # the mean is updated with the previous ContrQ before ContrQ takes this step's ContrD (it excludes the sample)
    assert post.index("ContrQMean = ") < post.index("ContrQ = ContrD;") < post.index("ContrD = Lambda")
    assert "ContrMod = (TdE_post + PRew_post - TdMean);" in post
    dg = syn[syn.index("DeltaG +="):].split(";")[0]
    assert "2.0 * ContrMod * (ContrQ - ContrQMean) * RLNoiseGtrace" in dg and "ContrR - ContrMean" not in dg

    m = build_td_hidden_model(replace(PRESETS["drift_only"], drift=0.0, center_drift=True,
                                      local=replace(loc, contrast_baseline="gated_synapse", contrast_critic_eta=0.01)),
                              **kw)["model"]
    syn, pv = m["synapse_dynamics_code"], {v[0] for v in m["post_vars"]}
    assert {"CCritA", "CCritU"} <= {v[0] for v in m["vars"]} and "ContrQMean" not in pv
    assert syn.index("cCritQ = CCritA + CCritU * ZFilter") < syn.index("DeltaG +=") < syn.index("CCritA += 0.01")
    assert "2.0 * ContrMod * (ContrQ - cCritQ) * RLNoiseGtrace" in syn
    assert "CCritU += 0.01 * cCritErr * ZFilter / (1.0 + ZFilter * ZFilter);" in syn

    # the default is unchanged, and the gated modes need the contrast reward on its own route
    m = build_td_hidden_model(replace(PRESETS["drift_only"], drift=0.0, center_drift=True,
                                      local=replace(loc, contrast_baseline="mean")), **kw)["model"]
    assert "(ContrR - ContrMean) * RLNoiseGtrace" in m["synapse_dynamics_code"]
    assert "ContrQ" not in {v[0] for v in m["post_vars"]}
    with pytest.raises(ValueError):
        replace(PRESETS["drift_only"], local=replace(loc, contrast_route=None))
    with pytest.raises(ValueError):
        replace(PRESETS["drift_only"], local=replace(loc, contrast_baseline="gated"))


def test_gated_synapse_contrast_critics_train(request):
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "drift_only", "drift": 0.0, "center_drift": True,
                                                         "local": {"route": "GRADIENT_INSTANT", "dv": 0.0, "vreg": 0.0,
                                                                   "rate": 0.0, "contrast": 1.0,
                                                                   "contrast_route": "GRADIENT_TRACE",
                                                                   "contrast_baseline": "gated_synapse",
                                                                   "contrast_critic_eta": 1e-2}})
    crit = {}

    def probe(c, stage):
        if stage == "end":
            for conn, p in c.connection_populations.items():
                if conn.target() is hid and not conn.is_feedback:
                    for v in ("CCritA", "CCritU"):
                        p.vars[v].pull_from_device(); crit.setdefault(v, []).append(np.array(p.vars[v].values))

    h = _run(compiled, inp, pol, val, steps=100, probe=probe)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])
    a, u = np.concatenate(crit["CCritA"]), np.concatenate(crit["CCritU"])
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(u)) and np.any(a != 0.0) and np.any(u != 0.0)
    assert np.all(a >= 0.0) or np.mean(a) > 0     # they learn to predict ContrD, which is never negative


def test_soma_noise_site_keeps_the_synaptic_bookkeeping():
    """noise_site "soma": synapses deliver g only but still add SynSig * Noise1 to their noise trace; SynSig is the
    somatic amplitude exp(log_syn_sigma - 5) * soma_noise_gain."""
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    syn = build_td_hidden_model(PRESETS["proposed"], **kw)
    soma = build_td_hidden_model(replace(PRESETS["proposed"], noise_site="soma", soma_noise_gain=4.0), **kw)
    assert "addToPost(g + eps);" in syn["model"]["pre_spike_syn_code"]
    code = soma["model"]["pre_spike_syn_code"]
    assert "addToPost(g);" in code and "addToPost(g + eps)" not in code and "NoiseTrace += eps;" in code
    # the step's noise over its own variance (with a constant amplitude NoiseAmp = SynSig: SynSig * Noise1)
    assert "const scalar eps = SynSig * SynSig * Noise1 / (NoiseAmp_post + 1e-12);" in code
    assert "NoiseAmp_post" in [r[0] for r in soma["model"]["post_neuron_var_refs"]]
    # per-synapse LogSynSig is a deviation (0) from the base LogSigBase, which carries the soma gain
    assert soma["var_vals"]["LogSynSig"] == syn["var_vals"]["LogSynSig"] == 0.0
    assert soma["param_vals"]["LogSigBase"] == pytest.approx(syn["param_vals"]["LogSigBase"] + np.log(4.0))
    # the scores are unchanged (same per-synapse trace, same normalisation)
    assert soma["model"]["synapse_dynamics_code"] == syn["model"]["synapse_dynamics_code"]
    for bad in (dict(noise_site="dendrite"), dict(noise_site="soma", soma_noise_gain=0.0),
                dict(noise_site="soma", noise_proxy=True), dict(noise_site="soma", soma_noise_scaling="rate"),
                dict(noise_site="soma", soma_noise_tau=0.0)):
        with pytest.raises(ValueError):
            replace(PRESETS["proposed"], **bad)


class _ModelCopy:
    """The parts of a neuron model copy that add_soma_noise uses."""

    def __init__(self):
        self.model = {"sim_code": "V = Alpha * V + Isyn + 0.0 * PertEps;\nA *= Rho;"}
        self.vars = {}

    def replace_sim_code(self, a, b):
        self.model["sim_code"] = self.model["sim_code"].replace(a, b)

    def append_sim_code(self, code):
        self.model["sim_code"] += code

    def add_var(self, name, typ, value):
        self.vars[name] = value


def test_soma_noise_adds_the_sample_to_the_membrane():
    from ml_genn.compilers.eprop import neuron_logic
    m = _ModelCopy()
    neuron_logic.add_soma_noise(m, 0.02)
    assert m.model["sim_code"].startswith("V = Alpha * V + Isyn + NoiseAmp * Noise1 + 0.0 * PertEps;")
    assert m.vars == {"NoiseAmp": 0.02} and "NoiseAct" not in m.model["sim_code"]


def test_soma_noise_scaled_by_input_activity():
    """soma_noise_scaling "input": the amplitude follows a slow, noise-free average of the input magnitude."""
    from ml_genn.compilers.eprop import neuron_logic
    m = _ModelCopy()
    neuron_logic.add_soma_noise(m, 0.04, scaling="input", sigma_unit=0.01, gain=4.0, tau=1000.0, dt=1.0,
                                inhibitory_channel=True)
    sim = m.model["sim_code"]
    assert m.vars["NoiseAmp"] == 0.01 and m.vars["NoiseAct"] == pytest.approx(0.25)   # one synapse's worth at start
    assert sim.index("NoiseAmp * Noise1") < sim.index("NoiseAct = ") < sim.index("NoiseAmp = fmax(")
    assert "(fabs(Isyn) + fabs(ISynInh))" in sim and "0.04 * NoiseAct" in sim
    d = float(np.exp(-1 / 1000.0))
    assert f"{d!r} * NoiseAct" in sim
    m2 = _ModelCopy()
    neuron_logic.add_soma_noise(m2, 0.04, scaling="input", sigma_unit=0.01, gain=4.0)
    assert "ISynInh" not in m2.model["sim_code"]


@pytest.mark.parametrize("scaling", ["constant", "input"])
def test_soma_noise_trains(scaling, request):
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name + scaling, PolicyType.GENERIC,
                                            hidden_rule={"preset": "proposed", "noise_site": "soma",
                                                         "soma_noise_gain": 2.0, "soma_noise_scaling": scaling})
    amp = {}

    def probe(c, stage):
        p = c.neuron_populations[hid]
        p.vars["NoiseAmp"].pull_from_device(); amp[stage] = np.array(p.vars["NoiseAmp"].view, copy=True)

    h = _run(compiled, inp, pol, val, steps=100, probe=probe)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])
    assert np.all(np.isfinite(amp["end"])) and np.all(amp["end"] > 0)
    if scaling == "constant":
        assert np.allclose(amp["end"], amp["start"])
    else:
        assert not np.allclose(amp["end"], amp["start"])      # it follows the input


def test_shadow_centres_the_drift_and_weights_the_gradient():
    from ml_genn.compilers.eprop.variants import LocalObjectives, LocalRoute
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    base = build_td_hidden_model(PRESETS["proposed"], **kw)["model"]
    assert "PsiS" not in {v[0] for v in base["post_vars"]} and "PsiS" not in base["synapse_dynamics_code"]
    # combined trace (drift and gradient share one trace): drift * (Psi - PsiS) - gradient * PsiBar
    m = build_td_hidden_model(replace(PRESETS["proposed"], drift_centre="shadow"), **kw)["model"]
    assert "PsiS" in {v[0] for v in m["post_vars"]}
    assert "ShadowV_post" in [r[0] for r in m["post_neuron_var_refs"]]
    assert "PsiS = (1.0 / Vthresh_post) * 0.3 * fmax(0.0, 1.0 - fabs((ShadowV_post - (Vthresh_post + (Beta_post * " \
           "ShadowA_post))) / Vthresh_post));" in m["post_dynamics_code"]
    assert "(1.0 * Psi - 1.0 * PsiS - 1.0 * PsiBar) * ZFilter * normXi" in m["synapse_dynamics_code"].replace("  ", " ")\
        or "- 1.0 * PsiS - 1.0 * PsiBar" in m["synapse_dynamics_code"]
    # split traces: the drift score and the gradient score separately
    loc = LocalObjectives(route=LocalRoute.GRADIENT_INSTANT, dv=0.0, vreg=0.0, rate=0.0, decorr=1.0)
    m = build_td_hidden_model(replace(PRESETS["proposed"], drift_centre="shadow", gradient_gate="shadow",
                                      center_drift=True, local=loc), **kw)["model"]
    syn = m["synapse_dynamics_code"]
    assert "(Psi - PsiS) * ZFilter * normXi" in syn and "-PsiS * ZFilter * normXi" in syn
    assert "(Psi - PsiBar) * ZFilter" not in syn
    for bad in (dict(drift_centre="psi"), dict(gradient_gate="shadow", noise_proxy=True),
                dict(gradient_gate="shadow_cv")):
        with pytest.raises(ValueError):
            replace(PRESETS["proposed"], **bad)


def test_shadow_control_variate_keeps_the_drift_gate_and_subtracts_its_noise_free_twin():
    from ml_genn.compilers.eprop.variants import LocalObjectives, LocalRoute
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    loc = LocalObjectives(route=LocalRoute.GRADIENT_INSTANT, dv=0.0, vreg=0.0, rate=0.0, decorr=1.0)
    m = build_td_hidden_model(replace(PRESETS["proposed"], drift_centre="shadow_cv", center_drift=True, local=loc),
                              **kw)["model"]
    syn, post = m["synapse_dynamics_code"], m["post_dynamics_code"]
    assert {"PsiS", "PsiBarS"} <= {v[0] for v in m["post_vars"]}
    assert "(Psi - PsiBar - PsiS + PsiBarS) * ZFilter * normXi" in syn      # split traces: the drift score
    assert "-PsiBar * ZFilter * normXi" in syn                              # the gradient score is unchanged
    # psibarS is updated exactly like psibar, after psiS
    assert "PsiBarS = 0.99 * PsiBarS + 0.01 * PsiS;" in post
    assert post.index("PsiS = ") < post.index("PsiBar = ") < post.index("PsiBarS = ")
    # combined trace: drift * gate - gradient * psibar
    m = build_td_hidden_model(replace(PRESETS["proposed"], drift_centre="shadow_cv"), **kw)["model"]
    assert "(Psi - PsiBar - PsiS + PsiBarS)" in m["synapse_dynamics_code"]
    assert "- 1.0 * PsiBar" in m["synapse_dynamics_code"]


def test_shadow_neuron_code():
    from ml_genn.compilers.eprop import neuron_logic

    class _C(_ModelCopy):
        def prepend_sim_code(self, code):
            self.model["sim_code"] = code + self.model["sim_code"]

        def add_additional_input_var(self, name, typ, value):
            self.vars["input:" + name] = value

    m = _C()
    neuron_logic.add_shadow(m, relay_sigma=0.0067, inhibitory_channel=True, intrinsic_plasticity=True)
    sim = m.model["sim_code"]
    assert sim.index("ShadowV = Alpha * ShadowV + shIn;") < sim.index("V = Alpha * V + Isyn")     # before the real step
    assert "const scalar shIn = Isyn + ISynInh + IPBias - 0.0067 * Noise1 * ISynCount;" in sim
    assert "ShadowV >= (Vthresh + (Beta * ShadowA)) && ShadowRef <= 0.0" in sim
    assert "ShadowV -= (Vthresh - Vreset);" in sim and "ShadowRef = TauRefrac;" in sim
    assert {"ShadowV", "ShadowA", "ShadowRef", "input:ISynCount"} <= set(m.vars)
    m2 = _C()
    neuron_logic.add_shadow(m2, relay_sigma=None, integrate_during_refrac=False, relative_reset=False)
    sim2 = m2.model["sim_code"]
    assert "ISynCount" not in sim2 and "const scalar shIn = Isyn;" in sim2
    assert "ShadowV = Alpha * ShadowV;" in sim2 and "ShadowV = Vreset;" in sim2
    assert "ShadowABar" not in sim2 and "ShadowABar" not in m2.vars
    # slow alignment of the shadow's adaptation to the real neuron's slow average, before the shadow's update
    m3 = _C()
    neuron_logic.add_shadow(m3, relay_sigma=0.0067, align_rate=0.01, align_tau=1000.0, dt=1.0)
    sim3 = m3.model["sim_code"]
    d = float(np.exp(-1.0 / 1000.0))
    assert f"ShadowABar = {d!r} * ShadowABar + {1.0 - d!r} * A;" in sim3
    assert "ShadowA += 0.01 * (ShadowABar - ShadowA);" in sim3 and "ShadowABar" in m3.vars
    assert sim3.index("ShadowABar = ") < sim3.index("ShadowA += 0.01") < sim3.index("const scalar shIn")
    with pytest.raises(ValueError):
        replace(PRESETS["proposed"], drift_centre="shadow", shadow_align_rate=2.0)


@pytest.mark.parametrize("site", ["synapse", "soma"])
def test_shadow_trains_and_tracks_the_noise_free_membrane(site, request):
    """With negligible noise the shadow is the real membrane; with noise it differs but stays finite."""
    rules = {"tiny": {"preset": "proposed", "drift_centre": "shadow", "gradient_gate": "shadow",
                      "noise_site": site, "log_syn_sigma": -30.0},
             "noisy": {"preset": "proposed", "drift_centre": "shadow", "gradient_gate": "shadow", "noise_site": site,
                       "log_syn_sigma": 3.0, "shadow_align_rate": 0.01}}
    for tag, rule in rules.items():
        compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name + tag, PolicyType.GENERIC,
                                                hidden_rule=rule)
        relays = [c for c in compiled.connection_populations if getattr(c, "is_relay", False)]
        assert (len(relays) > 0) == (site == "synapse")
        st = {}

        def probe(c, stage):
            p = c.neuron_populations[hid]
            for v in ("V", "ShadowV", "A", "ShadowA"):
                p.vars[v].pull_from_device(); st[(stage, v)] = np.array(p.vars[v].view, copy=True)

        h = _run(compiled, inp, pol, val, steps=100, probe=probe)
        assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])
        if tag == "tiny":
            assert np.allclose(st[("end", "ShadowV")], st[("end", "V")], atol=1e-5)
            assert np.allclose(st[("end", "ShadowA")], st[("end", "A")], atol=1e-5)
        else:
            assert np.all(np.isfinite(st[("end", "ShadowV")]))
            assert not np.allclose(st[("end", "ShadowV")], st[("end", "V")], atol=1e-5)


def test_credit_rule_code_and_validation():
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    m = build_td_hidden_model(replace(PRESETS["proposed"], credit=2.0), **kw)
    assert "- 2.0 * CreditL_post * ZFilter" in m["model"]["synapse_dynamics_code"]
    assert m["post_neuron_var_refs"]["CreditL_post"] == "CreditL"
    assert "CreditL" not in build_td_hidden_model(PRESETS["proposed"], **kw)["model"]["synapse_dynamics_code"]
    # credit_trace "eprop": the learned signal times e-prop's eligibility with the adaptation term (eFiltered)
    code = build_td_hidden_model(replace(PRESETS["proposed"], credit=1.0, credit_trace="eprop"),
                                 **kw)["model"]["synapse_dynamics_code"]
    assert "- 1.0 * CreditL_post * eFiltered" in code
    assert "Psi * Beta_post * epsA" in code and "eFiltered = (eFiltered * Kappa) + e;" in code
    # credit_td: the signal is a policy-gradient-like factor, the TD error multiplies its trace (e-prop form)
    td_rule = replace(PRESETS["proposed"], drift=0.0, gradient=0.0, center_gradient=False, local=None, credit=1.0,
                      credit_td=True, credit_trace="eprop")
    assert "- 1.0 * reward * RLCreditTrace" in build_td_hidden_model(td_rule, **kw)["model"]["synapse_dynamics_code"]
    m = build_td_hidden_model(replace(td_rule, center_drift=True), **kw)        # centred TD error
    code = m["model"]["synapse_dynamics_code"]
    assert "- 1.0 * (reward - TdMean) * RLCreditTrace" in code
    assert "RLCreditTrace = Lambda * RLCreditTrace + CreditL_post * eFiltered;" in code
    assert "CreditL_post * eFiltered;" in code and "- 1.0 * CreditL_post * eFiltered" not in code
    assert ("RLCreditTrace", "scalar") in m["model"]["vars"]
    from ml_genn.compilers.eprop.variants import NoisePlacement
    for bad in (dict(credit=-1.0), dict(credit=1.0, credit_eta=-1.0), dict(credit=1.0, noise=NoisePlacement.NODE),
                dict(credit=1.0, credit_trace="nope")):
        with pytest.raises(ValueError):
            replace(PRESETS["proposed"], **bad)


def test_credit_neuron_code():
    from ml_genn.compilers.eprop import neuron_logic

    class _C(_ModelCopy):
        def prepend_sim_code(self, code):
            self.model["sim_code"] = code + self.model["sim_code"]

        def add_additional_input_var(self, name, typ, value):
            self.vars["input:" + name] = value

    m = _C()
    neuron_logic.add_credit(m, 0.977)
    sim = m.model["sim_code"]
    assert "CreditH = 0.977 * CreditH + Noise1;" in sim and "CreditY = TdE * CreditH;" in sim
    assert "CreditL = Alpha * CreditL + ISynCredit;" in sim
    assert sim.index("CreditH = ") < sim.index("V = Alpha * V + Isyn")      # before Noise1 is redrawn
    assert {"CreditH", "CreditY", "CreditL", "input:ISynCredit"} <= set(m.vars)


def test_credit_connections_learn_to_predict_and_feed_the_update(request):
    """A hidden -> hidden credit connection (weights 0) learns (LMS towards Y = TdE * H) and the hidden weights train."""
    from ml_genn.connectivity import Explicit
    net, inp, hid, pol, val = _network()
    n = N_HID
    pre = np.concatenate([np.roll(np.arange(n), s) for s in (1, 2, 3)])
    post = np.tile(np.arange(n), 3)
    with net:
        c = Connection(hid, hid, Explicit(pre, post, 0.0), name="credit_self")
        c.is_credit = True
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            net_tuple=(net, inp, hid, pol, val),
                                            hidden_rule={"preset": "proposed", "credit": 1.0, "credit_eta": 1e-2})
    got = {}

    def probe(cn, stage):
        for conn, p in cn.connection_populations.items():
            if getattr(conn, "is_credit", False):
                p.vars["g"].pull_from_device(); got[stage] = np.array(p.vars["g"].values, copy=True)
        q = cn.neuron_populations[hid]
        for v in ("CreditH", "CreditY", "CreditL"):
            q.vars[v].pull_from_device(); got[(stage, v)] = np.array(q.vars[v].view, copy=True)

    h = _run(compiled, inp, pol, val, steps=200, probe=probe)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])
    assert np.all(got["start"] == 0.0) and np.all(np.isfinite(got["end"])) and np.any(got["end"] != 0.0)
    assert np.any(got[("end", "CreditH")] != 0.0) and np.all(np.isfinite(got[("end", "CreditL")]))


def test_credit_connections_need_the_rule(request):
    from ml_genn.connectivity import Explicit
    net, inp, hid, pol, val = _network()
    with net:
        c = Connection(hid, hid, Explicit(np.arange(N_HID), np.roll(np.arange(N_HID), 1), 0.0), name="credit_self")
        c.is_credit = True
    with pytest.raises(ValueError):
        _compile(EPropCompiler, request.node.name, PolicyType.GENERIC, net_tuple=(net, inp, hid, pol, val),
                 hidden_rule={"preset": "proposed"})


def test_learned_reward_term_and_validation():
    from ml_genn.compilers.eprop.variants import LocalObjectives, LocalRoute
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    loc = LocalObjectives(route=LocalRoute.GRADIENT_INSTANT, dv=0.0, vreg=0.0, rate=0.0, decorr=1.0, learned_reward=0.5)
    m = build_td_hidden_model(replace(PRESETS["proposed"], local=loc), **kw)
    post = m["model"]["post_dynamics_code"]
    loc_line = post[post.index("LocR = "):].split(";")[0]
    assert "+ 0.5 * RewIn_post" in loc_line and m["post_neuron_var_refs"]["RewIn_post"] == "RewIn"
    plain = build_td_hidden_model(replace(PRESETS["proposed"], local=replace(loc, learned_reward=0.0)), **kw)
    assert "RewIn" not in plain["model"]["post_dynamics_code"]
    with pytest.raises(ValueError):
        replace(PRESETS["proposed"], local=replace(loc, route=LocalRoute.WHOLE_TRACE))


def test_reward_neurons_drive_the_local_reward_and_learn(request):
    """A reward population (ordinary hidden ALIF, plastic input) sends fixed reward synapses into the hidden neurons'
    reward input; everything trains and the received reward is non-zero."""
    from ml_genn.connectivity import Explicit
    net, inp, hid, pol, val = _network()
    rng = np.random.default_rng(3)
    with net:
        pool = Population(AdaptiveLeakyIntegrateFire(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0), 6)
        Connection(inp, pool, Dense((0.2 + 0.05 * rng.standard_normal((N_IN, 6))).astype(np.float32)))
        pre = np.tile(np.arange(6), N_HID); post = np.repeat(np.arange(N_HID), 6)
        c = Connection(pool, hid, Explicit(pre, post, rng.normal(0, 0.5, len(pre))), name="reward_to_hid")
        c.is_reward = True
    rule = {"preset": "proposed", "local": {"route": "GRADIENT_INSTANT", "dv": 0.0, "vreg": 0.0, "rate": 0.0,
                                            "learned_reward": 1.0}}
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            net_tuple=(net, inp, hid, pol, val), hidden_rule=rule)
    got = {}

    def probe(cn, stage):
        q = cn.neuron_populations[hid]
        q.vars["RewIn"].pull_from_device(); got[stage] = np.array(q.vars["RewIn"].view, copy=True)
        for conn, p in cn.connection_populations.items():
            if conn.target() is pool:
                p.vars["g"].pull_from_device(); got[(stage, "pool_in")] = np.array(p.vars["g"].values, copy=True)
            if getattr(conn, "is_reward", False):
                p.vars["g"].pull_from_device(); got[(stage, "reward")] = np.array(p.vars["g"].values, copy=True)

    h = _run(compiled, inp, pol, val, steps=200, probe=probe)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])
    assert np.any(got["end"] != 0.0) and np.all(np.isfinite(got["end"]))           # reward received
    assert np.any(got[("end", "pool_in")] != got[("start", "pool_in")])           # the reward neurons learn
    assert np.array_equal(got[("end", "reward")], got[("start", "reward")])        # their reward synapses are fixed


def test_learning_signal_neurons_feed_the_credit_term(request):
    """Signal neurons (ordinary hidden ALIF, plastic input) send fixed synapses into the hidden neurons' learning-signal
    input (ISynCredit -> CreditL), used by the credit term; everything trains."""
    from ml_genn.connectivity import Explicit
    net, inp, hid, pol, val = _network()
    rng = np.random.default_rng(4)
    with net:
        pool = Population(AdaptiveLeakyIntegrateFire(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0), 6)
        Connection(inp, pool, Dense((0.2 + 0.05 * rng.standard_normal((N_IN, 6))).astype(np.float32)))
        pre = np.tile(np.arange(6), N_HID); post = np.repeat(np.arange(N_HID), 6)
        c = Connection(pool, hid, Explicit(pre, post, rng.normal(0, 0.5, len(pre))), name="signal_to_hid")
        c.is_signal = True
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            net_tuple=(net, inp, hid, pol, val),
                                            hidden_rule={"preset": "proposed", "credit": 1.0})
    got = {}

    def probe(cn, stage):
        q = cn.neuron_populations[hid]
        q.vars["CreditL"].pull_from_device(); got[stage] = np.array(q.vars["CreditL"].view, copy=True)

    h = _run(compiled, inp, pol, val, steps=200, probe=probe)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0]) and np.any(got["end"] != 0.0)
    net2, inp2, hid2, pol2, val2 = _network()
    with net2:
        pool2 = Population(AdaptiveLeakyIntegrateFire(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0), 2)
        c2 = Connection(pool2, hid2, Explicit(np.zeros(N_HID, int), np.arange(N_HID), 0.1), name="signal_to_hid")
        c2.is_signal = True
    with pytest.raises(ValueError):
        _compile(EPropCompiler, request.node.name + "x", PolicyType.GENERIC, net_tuple=(net2, inp2, hid2, pol2, val2),
                 hidden_rule={"preset": "proposed"})


@pytest.mark.parametrize("channel", ["reward", "signal"])
def test_trained_links_grow_from_zero(channel, request):
    """Reward / learning-signal links between hidden neurons, starting at 0, trained by the alignment rule
    (link_eta): they become non-zero and stay finite; the network trains."""
    from ml_genn.connectivity import Explicit
    net, inp, hid, pol, val = _network()
    pre = np.concatenate([np.roll(np.arange(N_HID), s) for s in (1, 2)]); post = np.tile(np.arange(N_HID), 2)
    with net:
        c = Connection(hid, hid, Explicit(pre, post, 0.0), name=f"{channel}link")
        setattr(c, "is_reward" if channel == "reward" else "is_signal", True)
    rule = {"preset": "proposed", "link_eta": 1e-2, "link_decay": 1e-3}
    if channel == "reward":
        rule["local"] = {"route": "GRADIENT_INSTANT", "dv": 0.0, "vreg": 0.0, "rate": 0.0, "learned_reward": 1.0}
    else:
        rule["credit"] = 1.0
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            net_tuple=(net, inp, hid, pol, val), hidden_rule=rule)
    got = {}

    def probe(cn, stage):
        for conn, p in cn.connection_populations.items():
            if getattr(conn, "is_reward", False) or getattr(conn, "is_signal", False):
                p.vars["g"].pull_from_device(); got[stage] = np.array(p.vars["g"].values, copy=True)

    h = _run(compiled, inp, pol, val, steps=200, probe=probe)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])
    assert np.all(got["start"] == 0.0) and np.any(got["end"] != 0.0) and np.all(np.isfinite(got["end"]))
    with pytest.raises(ValueError):
        replace(PRESETS["proposed"], link_eta=-1.0)


def test_backprop_activity_sends_the_spike_deviation_and_raises_drive_after_positive_td():
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    cfg = replace(PRESETS["proposed_backprop"], backprop_signal="activity", center_drift=True)
    model = build_td_hidden_model(cfg, send_back=True, **kw)["model"]
    syn = model["synapse_dynamics_code"]
    assert "addToPre(g * (HebbZ - HebbMean));" in syn and "addToPre(g * (-PsiBar" not in syn
    assert {"HebbZ", "HebbMean"} <= {v[0] for v in model["post_vars"]}
    assert "- 1.0 * (reward - TdMean) * RLBackTrace" in syn[syn.index("DeltaG +="):].split(";")[0]
    noise = build_td_hidden_model(PRESETS["proposed_backprop"], send_back=True, **kw)["model"]["synapse_dynamics_code"]
    assert "addToPre(g * (-PsiBar * normXi));" in noise and "(reward * RLBackTrace)" in noise


def test_backprop_activity_wiring_and_signal(request):
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "proposed_backprop", "backprop_signal": "activity"})
    h = _run(compiled, inp, pol, val, steps=100)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])


def test_sensitivity_reward_is_minus_td_times_the_centred_psi_trace():
    from ml_genn.compilers.eprop.variants import LocalObjectives, LocalRoute
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    loc = LocalObjectives(dv=0.0, vreg=0.0, rate=0.0, sensitivity=2.0, sensitivity_route=LocalRoute.GRADIENT_TRACE)
    model = build_td_hidden_model(replace(PRESETS["drift_only"], drift=0.0, center_drift=True, local=loc), **kw)["model"]
    post, syn = model["post_dynamics_code"], model["synapse_dynamics_code"]
    assert {"SensD", "SensR", "SensMean"} <= {v[0] for v in model["post_vars"]}
    assert "SensR = -(TdE_post + PRew_post - TdMean) * SensD;" in post
    assert "SensD = Lambda * SensD + (Psi - PsiBar);" in post
    assert post.index("SensR = ") < post.index("SensD = ") and post.index("PsiBar = ") < post.index("SensD = ")
    assert "2.0 * (SensR - SensMean) * RLNoiseGtrace" in syn[syn.index("DeltaG +="):].split(";")[0]
    shared = build_td_hidden_model(replace(PRESETS["drift_only"], drift=0.0, center_drift=True,
                                           local=replace(loc, sensitivity_route=None)), **kw)["model"]
    assert "+ 2.0 * SensR" in shared["post_dynamics_code"][shared["post_dynamics_code"].index("LocR = "):].split(";")[0]
    r = hidden_rule_from_dict({"preset": "proposed", "local": {"sensitivity": 1.0, "sensitivity_route": "GRADIENT_TRACE"}})
    assert r.local.sensitivity_route is LocalRoute.GRADIENT_TRACE


def test_contrast_with_factor_norm():
    """In LocR it is normalised like the other local objectives; on its own route also by the TD factor."""
    from ml_genn.compilers.eprop.variants import FactorNorm, LocalObjectives, LocalRoute
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    loc = LocalObjectives(dv=0.0, vreg=0.0, rate=0.0, contrast=1.0)
    syn = build_td_hidden_model(replace(PRESETS["proposed"], center_drift=True, local=loc, factor_norm=FactorNorm()),
                                **kw)["model"]["synapse_dynamics_code"]
    assert "FnPost * FnPre * FnXi * ((LocR - LocMean)" in syn[syn.index("DeltaG +="):].split(";")[0]
    own = replace(loc, contrast_route=LocalRoute.GRADIENT_TRACE)
    syn = build_td_hidden_model(replace(PRESETS["proposed"], center_drift=True, local=own, factor_norm=FactorNorm()),
                                **kw)["model"]["synapse_dynamics_code"]
    assert "FnPost * FnPre * FnXi * (FnTd * 1.0 * (ContrR - ContrMean) * RLNoiseGtrace)" in syn


def test_contrast_alone_changes_the_hidden_weights(request):
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "drift_only", "drift": 0.0, "center_drift": True,
                                                         "local": {"dv": 0.0, "vreg": 0.0, "rate": 0.0,
                                                                   "contrast": 1.0}})
    h = _run(compiled, inp, pol, val, steps=100)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])


def test_contrast_drift_is_a_drift_with_the_centred_squared_deviation_as_gate():
    """contrast_drift: DeltaG -= c_K * (delta - mean) * RLContrTrace, the trace of ((z - mean z)^2 - mean dev^2) * pre
    * normXi (as the drift's (psi - psibar) * pre * normXi); stays in DeltaG under split_optimiser."""
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    cfg = replace(PRESETS["drift_only"], center_drift=True, contrast_drift=0.5, contrast_drift_centre=1.0)
    model = build_td_hidden_model(cfg, **kw)["model"]
    syn, post = model["synapse_dynamics_code"], model["post_dynamics_code"]
    assert "RLContrTrace" in {v[0] for v in model["vars"]}
    assert {"HebbZ", "HebbMean", "DevMean"} <= {v[0] for v in model["post_vars"]}
    dg = syn[syn.index("DeltaG +="):].split(";")[0]
    assert "- 0.5 * (reward - TdMean) * RLContrTrace" in dg and "RLNoisePtrace" in dg
    assert ("RLContrTrace = Lambda * RLContrTrace + ((HebbZ - HebbMean) * (HebbZ - HebbMean) - DevMean)"
            " * ZFilter * normXi;") in syn
    assert syn.index("* RLContrTrace") < syn.index("RLContrTrace = ")      # the term uses the trace before its update
    assert post.index("DevMean = ") < post.index("HebbMean = ") < post.index("HebbZ *= Alpha;")
    alone = build_td_hidden_model(replace(PRESETS["drift_only"], drift=0.0, center_drift=True, contrast_drift=1.0),
                                  **kw)["model"]["synapse_dynamics_code"]
    assert "RLContrTrace" in alone and "RLNoisePtrace" not in alone[alone.index("DeltaG +="):].split(";")[0]
    split = build_td_hidden_model(replace(PRESETS["proposed"], contrast_drift=1.0, split_optimiser=True),
                                  **kw)["model"]["synapse_dynamics_code"]
    assert "RLContrTrace" in split[split.index("DeltaG +="):].split(";")[0]
    assert "RLContrTrace" not in split[split.index("DeltaGG +="):].split(";")[0]
    plain = build_td_hidden_model(PRESETS["drift_only"], **kw)["model"]
    assert "RLContrTrace" not in {v[0] for v in plain["vars"]}


def test_contrast_drift_centre_keeps_part_of_the_reinforce_term():
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    base = replace(PRESETS["drift_only"], center_drift=True, contrast_drift=1.0)
    assert base.contrast_drift_centre == 0.0                     # uncentred by default
    m0 = build_td_hidden_model(base, **kw)["model"]
    assert "((HebbZ - HebbMean) * (HebbZ - HebbMean)) * ZFilter * normXi;" in m0["synapse_dynamics_code"]
    assert "DevMean" not in {v[0] for v in m0["post_vars"]} and "DevMean" not in m0["post_dynamics_code"]
    half = build_td_hidden_model(replace(base, contrast_drift_centre=0.5), **kw)["model"]["synapse_dynamics_code"]
    assert "(HebbZ - HebbMean) - 0.5 * DevMean)" in half
    with pytest.raises(ValueError):
        replace(base, contrast_drift_centre=1.5)


def test_contrast_drift_rate_neutral_gate_subtracts_the_rate_share():
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    cfg = replace(PRESETS["drift_only"], center_drift=True, contrast_drift=1.0, contrast_drift_gate="rate_neutral")
    m = build_td_hidden_model(cfg, **kw)["model"]
    assert ("((HebbZ - HebbMean) * (HebbZ - HebbMean) - DevMean / fmax(HebbMean, 1e-4) * HebbZ) * ZFilter * normXi;"
            in m["synapse_dynamics_code"])
    assert "DevMean" in {v[0] for v in m["post_vars"]} and "DevMean = " in m["post_dynamics_code"]
    with pytest.raises(ValueError):
        replace(cfg, contrast_drift_gate="fano")


def test_contrast_drift_alone_changes_the_hidden_weights(request):
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "drift_only", "drift": 0.0, "center_drift": True,
                                                         "contrast_drift": 1.0})
    h = _run(compiled, inp, pol, val, steps=100)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])


def test_intrinsic_plasticity_moves_the_bias_towards_the_psi_target(request):
    """The bias moves (here: neurons below a high psi target are pushed up), stays inside +-max_bias, and the
    membrane update includes it."""
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "drift_only", "drift": 0.0},
                                            intrinsic_plasticity={"eta": 1e-2, "psi_target": 0.4, "decay": 0.9,
                                                                  "max_bias": 0.5})
    seen = {}

    def probe(c, when):
        p = c.neuron_populations[hid]
        for v in ("IPBias", "IPPsiBar", "IPVBar"):
            p.vars[v].pull_from_device()
            seen[(when, v)] = p.vars[v].values.copy()
    h = _run(compiled, inp, pol, val, steps=100, probe=probe)
    assert np.all(np.isfinite(h))
    b0, b1 = seen[("start", "IPBias")], seen[("end", "IPBias")]
    assert np.all(b0 == 0.0) and np.all(np.abs(b1) <= 0.5 + 1e-6) and np.any(b1 != 0.0)
    # silent neurons (no input): psi ~ 0 below threshold, so the bias rises by eta * psi_target per step until it
    # reaches max_bias (with a little drive they start to approach threshold)
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    with compiled:
        p = compiled.neuron_populations[hid]
        for v in ("IPBias", "V", "A"):
            p.vars[v].view[:] = 0.0; p.vars[v].push_to_device()
        p.vars["IPVBar"].view[:] = -0.5; p.vars["IPVBar"].push_to_device()
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.zeros(N_IN, np.float32)})
        for _ in range(20):
            compiled.step_time(cb)
        p.vars["IPBias"].pull_from_device(); p.vars["V"].pull_from_device()
        bias = p.vars["IPBias"].values.copy()
    assert np.all(bias > 0.0) and np.all(bias <= 0.5 + 1e-6)
    assert np.allclose(bias, bias[0], rtol=0.2)               # the same push for every silent neuron


def test_population_ip_switches_ip_per_population(request):
    """population_ip replaces intrinsic_plasticity for the populations it names: None switches IP off there, a
    dict switches it on (with its own settings) even when the run has none; unknown keys are an error."""
    on = {"eta": 1e-2, "psi_target": 0.4, "decay": 0.9, "max_bias": 0.5}

    def has_ip(tag, **kw):
        compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name + tag, PolicyType.GENERIC,
                                                hidden_rule={"preset": "drift_only", "drift": 0.0}, **kw)
        with compiled:
            return "IPBias" in compiled.neuron_populations[hid].vars
    assert has_ip("a", intrinsic_plasticity=on)
    assert not has_ip("b", intrinsic_plasticity=on, population_ip=lambda hid: {hid: None})
    assert has_ip("c", population_ip=lambda hid: {hid: on})
    assert not has_ip("d")
    with pytest.raises(ValueError):
        _compile(EPropCompiler, request.node.name + "e", PolicyType.GENERIC,
                 hidden_rule={"preset": "drift_only", "drift": 0.0},
                 population_ip=lambda hid: {hid: {"eta": 1.0, "bogus": 1}})


def test_td_as_a_local_reward_term_and_ip_floor_mode():
    from ml_genn.compilers.eprop.variants import LocalObjectives, LocalRoute
    from ml_genn.compilers.eprop import neuron_logic
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    loc = LocalObjectives(route=LocalRoute.GRADIENT_TRACE, dv=0.0, vreg=0.0, rate=0.0, td=1.0, contrast=1.0,
                          sensitivity=5.0)
    m = build_td_hidden_model(replace(PRESETS["drift_only"], drift=0.0, center_drift=True, local=loc), **kw)["model"]
    locr = m["post_dynamics_code"][m["post_dynamics_code"].index("LocR = "):].split(";")[0]
    assert "+ 1.0 * ContrR" in locr and "+ 5.0 * SensR" in locr and "+ 1.0 * (TdE_post + PRew_post)" in locr
    assert "(LocR - LocMean) * RLNoiseGtrace" in m["synapse_dynamics_code"]
    class Fake:
        def __init__(self): self.vars, self.model = [], {"sim_code": "V = Alpha * V + Isyn;"}
        def add_var(self, n, t, v): self.vars.append(n)
        def has_var(self, n): return False
        def replace_sim_code(self, a, b): self.model["sim_code"] = self.model["sim_code"].replace(a, b)
        def append_sim_code(self, c): self.model["sim_code"] += c
    f = Fake(); neuron_logic.add_intrinsic_plasticity(f, mode="floor")
    assert "fmax(0.0, 0.07 - IPPsiBar)" in f.model["sim_code"]
    with pytest.raises(ValueError):
        neuron_logic.add_intrinsic_plasticity(Fake(), mode="soft")


def test_td_route_makes_a_second_reward_channel():
    from ml_genn.compilers.eprop.variants import LocalObjectives, LocalRoute
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    loc = LocalObjectives(route=LocalRoute.GRADIENT_INSTANT, dv=0.0, vreg=0.0, rate=0.0, decorr=1.0, td=1.0,
                          contrast=1.0, sensitivity=5.0, td_route=LocalRoute.GRADIENT_TRACE)
    m = build_td_hidden_model(replace(PRESETS["drift_only"], drift=0.0, center_drift=True, local=loc), **kw)["model"]
    post, syn = m["post_dynamics_code"], m["synapse_dynamics_code"]
    locr = post[post.index("LocR = "):].split(";")[0]; locr2 = post[post.index("LocR2 = "):].split(";")[0]
    assert "ZDec" in locr and "ContrR" not in locr and "SensR" not in locr and "TdE_post" not in locr
    assert "ContrR" in locr2 and "SensR" in locr2 and "(TdE_post + PRew_post)" in locr2 and "ZDec" not in locr2
    dg = syn[syn.index("DeltaG +="):].split(";")[0]
    assert "(LocR - LocMean) * (-PsiBar * ZFilter * normXi)" in dg and "(LocR2 - Loc2Mean) * RLNoiseGtrace" in dg
    with pytest.raises(ValueError):
        replace(PRESETS["drift_only"], local=replace(loc, contrast_route=LocalRoute.GRADIENT_TRACE))


def test_local_critics_replace_the_td_channel_baseline():
    from ml_genn.compilers.eprop.variants import LocalObjectives, LocalRoute
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    loc = LocalObjectives(route=LocalRoute.GRADIENT_INSTANT, dv=0.0, vreg=0.0, rate=0.0, td=1.0, contrast=1.0,
                          td_route=LocalRoute.GRADIENT_TRACE, critic_eta=1e-3)
    m = build_td_hidden_model(replace(PRESETS["drift_only"], drift=0.0, center_drift=True, local=loc), **kw)["model"]
    syn = m["synapse_dynamics_code"]
    assert {"CritA", "CritU", "CritC", "CritV"} <= {v[0] for v in m["vars"]}
    assert "const scalar critD = LocR2 + 0.977 * critVNow - CritV;" in syn
    assert syn.index("critD = ") < syn.index("DeltaG")
    assert "critD * RLNoiseGtrace" in syn and "(LocR2 - Loc2Mean) * RLNoiseGtrace" not in syn
    with pytest.raises(ValueError):
        replace(PRESETS["drift_only"], local=replace(loc, td_route=None))


def test_neuron_level_critic():
    from ml_genn.compilers.eprop.variants import LocalObjectives, LocalRoute
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    loc = LocalObjectives(route=LocalRoute.GRADIENT_INSTANT, dv=0.0, vreg=0.0, rate=0.0, decorr=1.0, td=1.0,
                          contrast=1.0, td_route=LocalRoute.GRADIENT_TRACE, critic_eta=1e-3, critic_level="neuron")
    m = build_td_hidden_model(replace(PRESETS["drift_only"], drift=0.0, center_drift=True, local=loc), **kw)["model"]
    post, syn = m["post_dynamics_code"], m["synapse_dynamics_code"]
    pv = {v[0] for v in m["post_vars"]}
    assert {"NCritFV", "NCritFA", "NCritV", "NCritD", "NCritW0", "NCritE4"} <= pv and "CritA" not in {v[0] for v in m["vars"]}
    assert "NCritD = LocR2 + 0.977 * ncV - NCritV;" in post and "InhMean_post" in post[post.index("ncV ="):]
    assert post.index("LocR2 = ") < post.index("NCritD = ")
    assert "NCritD * RLNoiseGtrace" in syn and "(LocR2 - Loc2Mean) * RLNoiseGtrace" not in syn


def test_local_critics_train(request):
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "drift_only", "drift": 0.0, "center_drift": True,
                                                         "local": {"route": "GRADIENT_INSTANT", "dv": 0.0, "vreg": 0.0,
                                                                   "rate": 0.0, "td": 1.0, "contrast": 1.0,
                                                                   "td_route": "GRADIENT_TRACE", "critic_eta": 1e-2}})
    h = _run(compiled, inp, pol, val, steps=100)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])
    hid_conns = [p for c, p in compiled.connection_populations.items() if c.target() is hid and not c.is_feedback]
    with compiled:
        pass
    assert all("CritA" in p.vars for p in hid_conns)


def test_neuron_critic_trains(request):
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "drift_only", "drift": 0.0, "center_drift": True,
                                                         "local": {"route": "GRADIENT_INSTANT", "dv": 0.0, "vreg": 0.0,
                                                                   "rate": 0.0, "decorr": 1.0, "td": 1.0, "contrast": 1.0,
                                                                   "td_route": "GRADIENT_TRACE", "critic_eta": 1e-2,
                                                                   "critic_level": "neuron"}})
    h = _run(compiled, inp, pol, val, steps=100)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])


def test_intrinsic_plasticity_rejects_unknown_keys():
    with pytest.raises(ValueError):
        _compile(EPropCompiler, "ip_bad", PolicyType.GENERIC, hidden_rule="proposed",
                 intrinsic_plasticity={"rate": 1.0})


def test_hebb_psi_gate_multiplies_the_trace_by_psi():
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    cfg = replace(PRESETS["drift_only"], center_drift=True, hebb=1.0, hebb_gate="psi")
    syn = build_td_hidden_model(cfg, **kw)["model"]["synapse_dynamics_code"]
    assert "RLHebbTrace = Lambda * RLHebbTrace + (HebbZ - HebbMean) * Psi * ZFilter;" in syn
    assert syn.index("Psi = ") < syn.index("RLHebbTrace = ") if "Psi = " in syn else True
    with pytest.raises(ValueError):
        replace(cfg, hebb_gate="sigmoid")


def test_hebb_alone_changes_the_hidden_weights(request):
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "drift_only", "drift": 0.0, "hebb": 1.0})
    h = _run(compiled, inp, pol, val, steps=100)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])


def test_split_optimiser_puts_the_gradient_score_terms_in_their_own_accumulator():
    """split_optimiser: the drift-trace terms stay in DeltaG, the gradient part and the local objectives (credited
    through the gradient score) go to DeltaGG."""
    from ml_genn.compilers.eprop.variants import LocalObjectives, LocalRoute
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    cfg = replace(PRESETS["proposed"], split_optimiser=True,
                  local=LocalObjectives(route=LocalRoute.GRADIENT_INSTANT, dv=0.0, vreg=1.0, rate=0.0))
    model = build_td_hidden_model(cfg, **kw)["model"]
    syn = model["synapse_dynamics_code"]
    assert "DeltaGG" in {v[0] for v in model["vars"]}
    dgg = syn[syn.index("DeltaGG +="):].split(";")[0]
    dg = syn[syn.index("DeltaG +="):].split(";")[0]
    assert "RLNoiseGtrace" in dgg and "LocR - LocMean" in dgg and "RLNoisePtrace" not in dgg
    assert "RLNoisePtrace" in dg and "RLNoiseGtrace" not in dg and "LocR" not in dg
    plain = build_td_hidden_model(replace(cfg, split_optimiser=False), **kw)["model"]
    assert "DeltaGG" not in {v[0] for v in plain["vars"]}


def test_split_optimiser_trains_through_a_second_optimiser(request):
    """The DeltaGG terms get their own optimiser copy (own moments, own update group) on the same weights."""
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "proposed", "split_optimiser": True})
    hidden = [p for c, p in compiled.connection_populations.items() if c.target() is hid and not c.is_feedback]
    assert hidden and all("DeltaGG" in p.vars for p in hidden)
    opts = [o for o, _ in compiled.optimisers]
    assert len(opts) == len({id(o) for o in opts}) >= 2      # the copy is a distinct optimiser object
    h = _run(compiled, inp, pol, val, steps=100)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])


def test_rule_dict_round_trip():
    from ml_genn.compilers.eprop import hidden_rule_from_dict, hidden_rule_to_dict, LocalRoute
    for name, rule in PRESETS.items():
        assert hidden_rule_from_dict(hidden_rule_to_dict(rule)) == rule, name
    r = hidden_rule_from_dict({"preset": "proposed_full", "homeostat": 2.0, "noise": "NODE",
                               "local": {"route": "GRADIENT_TRACE", "dv": 0.05}})
    assert r.homeostat == 2.0 and r.noise is NoisePlacement.NODE and r.drift == 1.0
    assert r.local.route is LocalRoute.GRADIENT_TRACE and r.local.dv == 0.05
    assert hidden_rule_from_dict({"preset": "proposed_full", "local": None}).local is None
    with pytest.raises(ValueError):
        hidden_rule_from_dict({"preset": "proposed", "homeostatt": 1.0})


def _feedback_weights(compiled, name):
    for conn, pop in compiled.connection_populations.items():
        if conn.is_feedback and conn.name.endswith(name):
            pop.vars["g"].pull_from_device()
            return pop.vars["g"].values.copy()
    raise KeyError(name)


def test_adaptive_feedback_learns_only_when_requested(request):
    for flag in (False, True):
        compiled, inp, hid, pol, val = _compile(EPropCompiler, f"{request.node.name}_{flag}", PolicyType.GENERIC,
                                                hidden_rule="eprop", optimise_feedback=flag)
        seen = {}
        _run(compiled, inp, pol, val, steps=60,
             probe=lambda c, when: seen.__setitem__(when, _feedback_weights(c, "policy_feedback")))
        assert np.any(seen["end"] != seen["start"]) == flag


def test_value_feedback_carries_bv_not_td_error(request):
    """e-prop's critic signal is -c_V B^V (Bellec et al. 2020): VE must equal the feedback weight."""
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC, hidden_rule="eprop")
    seen = {}

    def probe(c, when):
        if when == "end":
            h = [p for p in c.neuron_populations if isinstance(p.neuron, AdaptiveLeakyIntegrateFire)][0]
            c.neuron_populations[h].vars["VE"].pull_from_device()
            seen["ve"] = c.neuron_populations[h].vars["VE"].view.ravel().copy()
            seen["bv"] = _feedback_weights(c, "value_feedback").ravel()
    _run(compiled, inp, pol, val, steps=30, probe=probe)
    np.testing.assert_allclose(seen["ve"], seen["bv"], rtol=1e-5)


def test_backprop_wiring_and_signal(request):
    """Hidden -> hidden synapses send the backward gradient signal to ISynBack; input -> hidden synapses send
    nothing; the hidden neurons' Back is non-zero with backprop and absent without it."""
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    rule = PRESETS["proposed_backprop"]
    sender = build_td_hidden_model(rule, send_back=True, **kw)["model"]["synapse_dynamics_code"]
    receiver = build_td_hidden_model(rule, send_back=False, **kw)["model"]["synapse_dynamics_code"]
    assert "addToPre(g * (-PsiBar * normXi))" in sender and "addToPre" not in receiver
    assert "RLBackTrace" in sender and "RLBackTrace" in receiver           # both learn from the signal
    assert "addToPre" not in build_td_hidden_model(PRESETS["proposed"], send_back=True, **kw)["model"]["synapse_dynamics_code"]

    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule="proposed_backprop")
    targets = {(c.source().name, c.target().name): p.pre_target_var
               for c, p in compiled.connection_populations.items() if not c.is_feedback}
    assert targets[(hid.name, hid.name)] == "ISynBack"
    assert targets[(inp.name, hid.name)] != "ISynBack"
    seen = {}

    def probe(c, when):
        if when == "end":
            c.neuron_populations[hid].vars["Back"].pull_from_device()
            seen["back"] = np.asarray(c.neuron_populations[hid].vars["Back"].view).copy()
    h = _run(compiled, inp, pol, val, steps=60, probe=probe)
    assert np.all(np.isfinite(h)) and np.any(seen["back"] != 0)

    plain, *_ = _compile(EPropCompiler, request.node.name + "_off", PolicyType.GENERIC, hidden_rule="proposed")
    hid_pop = [p for p in plain.neuron_populations if isinstance(p.neuron, AdaptiveLeakyIntegrateFire)][0]
    with plain:
        assert "Back" not in plain.neuron_populations[hid_pop].vars


def _hybrid_network(seed=0):
    """Snake-like: input -> recurrent core -> policy / value fields -> heads; no explicit feedback connections."""
    rng = np.random.default_rng(seed)
    w = lambda shape, mean, sd: (mean + sd * rng.standard_normal(shape)).astype(np.float32)
    alif = lambda: AdaptiveLeakyIntegrateFire(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0)
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        core = Population(alif(), N_HID)
        pf, vf = Population(alif(), 6), Population(alif(), 6)
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        Connection(inp, core, Dense(w((N_IN, N_HID), 0.15, 0.05)))
        Connection(core, core, Dense(w((N_HID, N_HID), 0.0, 0.05)))
        Connection(core, pf, Dense(w((N_HID, 6), 0.2, 0.05)))
        Connection(core, vf, Dense(w((N_HID, 6), 0.2, 0.05)))
        Connection(pf, pol, Dense(w((6, 4), 0.0, 0.5)))
        Connection(vf, val, Dense(w((6, 1), 0.0, 0.5)))
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        for p in (core, pf, vf):
            Connection(p, val, Dense(weight=1.0), feedback_name="tde_transport")
    return net, inp, core, pf, vf, pol, val


def test_symmetric_hybrid_splits_the_network(request):
    from ml_genn.compilers.eprop import receives_eprop_signal, rule_for_population, EpropScope
    net, inp, core, pf, vf, pol, val = _hybrid_network()
    rule = PRESETS["symmetric_hybrid"]
    assert rule.eprop_scope is EpropScope.SIGNAL_RECIPIENTS
    assert not receives_eprop_signal(core, {pol: None}, val)
    assert receives_eprop_signal(pf, {pol: None}, val) and receives_eprop_signal(vf, {pol: None}, val)
    core_rule = rule_for_population(rule, core, {pol: None}, val)
    field_rule = rule_for_population(rule, pf, {pol: None}, val)
    assert core_rule.eprop == 0 and core_rule.drift == 1 and core_rule.homeostat == 1 and core_rule.center_drift
    assert field_rule.eprop == 1 and field_rule.drift == 0 and field_rule.gradient == 0
    assert field_rule.noise is NoisePlacement.NONE

    gamma, lam = 0.5 ** (1 / K), 0.8 ** (1 / K)
    compiled = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=AdaBelief(1e-3, beta1=0.99, beta2=0.99999), c_reg=1e-4, batch_size=1,
        feedback_type="symmetric", reward_decay=0.1 ** (1 / K), gamma=gamma, td_lambda=lam,
        train_output_bias=False, reset_time_between_batches=False, entropy_coeff=0.0,
        entropy_coeff_decay=1.0, entropy_coeff_min=0.0, policy_heads={pol: PolicyType.GENERIC},
        value_head=val, rng_seed=1234, backend=BACKEND, hidden_rule="symmetric_hybrid").compile(net, request.node.name)
    pops = compiled.connection_populations
    by_pair = {(c.source(), c.target()): pops[c] for c in pops if not c.is_feedback}
    core_in = by_pair[(inp, core)]
    field_in = by_pair[(core, pf)]
    assert "NoiseTrace" in core_in.vars and "RLTrace" not in core_in.vars          # perturbation rule only
    assert "RLTrace" in field_in.vars and "NoiseTrace" not in field_in.vars        # e-prop only, no noise
    seen = {}

    def probe(c, when):
        snap = {}
        for key, pop in (("core", by_pair[(inp, core)]), ("pf", by_pair[(core, pf)]), ("vf", by_pair[(core, vf)])):
            pop.vars["g"].pull_from_device(); snap[key] = pop.vars["g"].values.copy()
        if when == "end":
            for name, p in (("PG", pf), ("VE", vf)):
                c.neuron_populations[p].vars[name].pull_from_device()
                snap[name] = np.asarray(c.neuron_populations[p].vars[name].view).copy()
        seen[when] = snap
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    rates = np.linspace(0.2, 0.8, N_IN).astype(np.float32)
    with compiled:
        probe(compiled, "start")
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: rates})
        upd = 0
        for t in range(100):
            if t % K == K - 1:
                p = compiled.neuron_populations[pol]
                p.vars["pre_PG"].view[:] = np.array([0.3, -0.7, 0.2, 0.2], np.float32); p.push_var_to_device("pre_PG")
                compiled.losses[val].set_var(compiled.neuron_populations[val], "reward", 1.0 if (t // K) % 2 else -1.0)
            compiled.step_time(cb)
            compiled.genn_model.custom_update("GradientLearn")
            for o, cus in compiled.optimisers:
                for cu in cus:
                    upd += 1; o.set_step(cu, upd)
            if t == 98:
                probe(compiled, "end")
    for key in ("core", "pf", "vf"):
        assert np.all(np.isfinite(seen["end"][key])) and np.any(seen["end"][key] != seen["start"][key]), key
    assert np.any(seen["end"]["VE"] != 0)                     # the value field receives B^V through the readout


def test_symmetric_hybrid_homeostat_keeps_fields_alive_with_eprop_signal():
    from ml_genn.compilers.eprop import rule_for_population
    net, inp, core, pf, vf, pol, val = _hybrid_network()
    rule = PRESETS["symmetric_hybrid_homeostat"]
    field = rule_for_population(rule, pf, {pol: None}, val)
    assert field.eprop == 1 and field.drift == 0 and field.gradient == 0 and field.homeostat == 1
    assert field.noise is NoisePlacement.WEIGHT_SHARED                      # the homeostat needs the noise trace
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    code = build_td_hidden_model(field, **kw)["model"]["synapse_dynamics_code"]
    assert "RLTrace" in code and "AbsTd * (PsiBar" in code and "RLNoiseGtrace" not in code
    core_rule = rule_for_population(rule, core, {pol: None}, val)
    assert core_rule.eprop == 0 and core_rule.drift == 1 and core_rule.homeostat == 1


def test_population_rules_override_the_global_rule(request):
    net, inp, core, pf, vf, pol, val = _hybrid_network()
    gamma, lam = 0.5 ** (1 / K), 0.8 ** (1 / K)
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=AdaBelief(1e-3, beta1=0.99, beta2=0.99999), c_reg=1e-4, batch_size=1,
        feedback_type="symmetric", reward_decay=0.1 ** (1 / K), gamma=gamma, td_lambda=lam,
        train_output_bias=False, reset_time_between_batches=False, entropy_coeff=0.0,
        entropy_coeff_decay=1.0, entropy_coeff_min=0.0, policy_heads={pol: PolicyType.GENERIC},
        value_head=val, rng_seed=1234, backend=BACKEND, hidden_rule="eprop",
        population_rules={core: {"preset": "proposed_homeostat", "homeostat": 1.0, "center_drift": True}})
    assert compiler.rule_for(core).homeostat == 1.0 and compiler.rule_for(pf).eprop == 1.0
    compiled = compiler.compile(net, request.node.name)
    pops = {(c.source(), c.target()): p for c, p in compiled.connection_populations.items() if not c.is_feedback}
    core_in, field_in = pops[(inp, core)], pops[(core, pf)]
    assert "RLNoisePtrace" in core_in.vars and "RLTrace" not in core_in.vars      # perturbation rule + homeostat
    assert "RLTrace" in field_in.vars and "NoiseTrace" not in field_in.vars       # e-prop (global rule)


@pytest.mark.parametrize("MODE", ["rate", "covariance", "psi", "psi_fast"])
def test_plastic_inhibition_updates_i_to_e_locally_and_stays_inhibitory(request, MODE):
    rng = np.random.default_rng(0)
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        alif = dict(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0)
        e = Population(AdaptiveLeakyIntegrateFire(**alif), N_HID)
        i = Population(AdaptiveLeakyIntegrateFire(**alif), 6)
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        Connection(inp, e, Dense((0.3 + 0.05 * rng.standard_normal((N_IN, N_HID))).astype(np.float32)))
        Connection(inp, i, Dense((0.3 + 0.05 * rng.standard_normal((N_IN, 6))).astype(np.float32)))
        i_to_e = Connection(i, e, Dense(np.full((6, N_HID), -0.05, np.float32)), exc_inh_sign=-1)
        for src in (e,):
            Connection(src, pol, Dense((0.5 * rng.standard_normal((N_HID, 4))).astype(np.float32)))
            Connection(src, val, Dense((0.5 * rng.standard_normal((N_HID, 1))).astype(np.float32)))
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        for src in (e, i):
            Connection(src, val, Dense(weight=1.0), feedback_name="tde_transport")
    gamma, lam = 0.5 ** (1 / K), 0.8 ** (1 / K)
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=AdaBelief(1e-3, beta1=0.99, beta2=0.99999), c_reg=1e-4, batch_size=1,
        feedback_type="random", reward_decay=0.1 ** (1 / K), gamma=gamma, td_lambda=lam,
        train_output_bias=False, reset_time_between_batches=False, entropy_coeff=0.0,
        entropy_coeff_decay=1.0, entropy_coeff_min=0.0, policy_heads={pol: PolicyType.GENERIC},
        value_head=val, rng_seed=1234, backend=BACKEND, hidden_rule="proposed_homeostat",
        plastic_inhibition={i_to_e: {"eta": 1e-3, "rate": 1.0, "mode": MODE, "w_max": 0.2}})
    compiled = compiler.compile(net, request.node.name)
    pop = compiled.connection_populations[i_to_e]
    assert "DeltaG" not in pop.vars and "XTrace" in pop.pre_vars and "YTrace" in pop.post_vars
    optimised = {id(v) for _, cus in compiled.optimisers for v in cus}
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    with compiled:
        pop.vars["g"].pull_from_device(); g0 = pop.vars["g"].values.copy()
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.full(N_IN, 0.8, np.float32)})
        for _ in range(300):
            compiled.step_time(cb)
        pop.vars["g"].pull_from_device(); g1 = pop.vars["g"].values.copy()
    assert np.all(g1 <= 0.0) and np.all(g1 >= -0.2 - 1e-6)
    if MODE == "rate":
        assert np.mean(g1) < np.mean(g0) - 1e-3      # E fires above the 1 Hz target: inhibition strengthens
    elif MODE in ("psi", "psi_fast"):
        assert "PsiBar" in pop.post_vars and np.abs(g1 - g0).max() > 1e-4
    else:
        assert np.abs(g1 - g0).max() > 1e-4 and "YMean" in pop.post_vars
    assert len(optimised) > 0


@pytest.mark.parametrize("E_INH", [None, -1.2])
def test_inhibitory_reversal_bounds_hyperpolarisation(request, E_INH):
    """Strong inhibition drives V far below rest with current-based synapses, never below E_inh with the reversal."""
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        alif = dict(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0)
        e = Population(AdaptiveLeakyIntegrateFire(**alif), N_HID)
        i = Population(AdaptiveLeakyIntegrateFire(**alif), 6)
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        Connection(inp, i, Dense(np.full((N_IN, 6), 0.5, np.float32)))
        Connection(i, e, FixedProbability(1.0, -2.0), exc_inh_sign=-1)       # sparse: sign-constrained (Dale)
        Connection(e, pol, Dense(np.zeros((N_HID, 4), np.float32)))
        Connection(e, val, Dense(np.zeros((N_HID, 1), np.float32)))
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        for src in (e, i):
            Connection(src, val, Dense(weight=1.0), feedback_name="tde_transport")
    gamma, lam = 0.5 ** (1 / K), 0.8 ** (1 / K)
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=AdaBelief(0.0, beta1=0.99, beta2=0.99999), c_reg=0.0, batch_size=1,
        feedback_type="random", reward_decay=0.1 ** (1 / K), gamma=gamma, td_lambda=lam,
        train_output_bias=False, reset_time_between_batches=False, entropy_coeff=0.0,
        entropy_coeff_decay=1.0, entropy_coeff_min=0.0, policy_heads={pol: PolicyType.GENERIC},
        value_head=val, rng_seed=1234, backend=BACKEND, hidden_rule="reservoir", inhibitory_reversal=E_INH)
    compiled = compiler.compile(net, request.node.name)
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    vmin = 0.0
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.full(N_IN, 0.9, np.float32)})
        for _ in range(200):
            compiled.step_time(cb)
            npop = compiled.neuron_populations[e]
            npop.vars["V"].pull_from_device()
            vmin = min(vmin, float(np.min(npop.vars["V"].view)))
    if E_INH is None:
        assert vmin < -3.0                       # current-based: far below any reversal potential
    else:
        assert vmin >= E_INH - 1e-4 and vmin < -0.3


@pytest.mark.parametrize("MODE", ["psi", "psi_fast"])
def test_psi_mode_releases_inhibition_onto_hyperpolarised_neurons(request, MODE):
    """E held far below threshold by strong inhibition has psibar ~ 0 < psi_target, so the psi mode weakens the
    inhibition onto it."""
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        alif = dict(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0)
        e = Population(AdaptiveLeakyIntegrateFire(**alif), N_HID)
        i = Population(AdaptiveLeakyIntegrateFire(**alif), 6)
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        Connection(inp, i, Dense(np.full((N_IN, 6), 0.5, np.float32)))
        i_to_e = Connection(i, e, FixedProbability(1.0, -1.0), exc_inh_sign=-1)
        Connection(e, pol, Dense(np.zeros((N_HID, 4), np.float32)))
        Connection(e, val, Dense(np.zeros((N_HID, 1), np.float32)))
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        for src in (e, i):
            Connection(src, val, Dense(weight=1.0), feedback_name="tde_transport")
    gamma, lam = 0.5 ** (1 / K), 0.8 ** (1 / K)
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=AdaBelief(0.0, beta1=0.99, beta2=0.99999), c_reg=0.0, batch_size=1,
        feedback_type="random", reward_decay=0.1 ** (1 / K), gamma=gamma, td_lambda=lam,
        train_output_bias=False, reset_time_between_batches=False, entropy_coeff=0.0,
        entropy_coeff_decay=1.0, entropy_coeff_min=0.0, policy_heads={pol: PolicyType.GENERIC},
        value_head=val, rng_seed=1234, backend=BACKEND, hidden_rule="reservoir",
        plastic_inhibition={i_to_e: {"eta": 1e-3, "mode": MODE}})
    compiled = compiler.compile(net, request.node.name)
    pop = compiled.connection_populations[i_to_e]
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    with compiled:
        pop.vars["g"].pull_from_device(); g0 = pop.vars["g"].values.copy()
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.full(N_IN, 0.9, np.float32)})
        for _ in range(300):
            compiled.step_time(cb)
        pop.vars["g"].pull_from_device(); g1 = pop.vars["g"].values.copy()
    assert np.all(g1 <= 0.0) and np.mean(g1) > np.mean(g0) + 1e-3     # |w| shrinks: inhibition released


def _dale_net(seed=0):
    from ml_genn.connectivity import ToroidalGaussian2D
    np.random.seed(seed)
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        alif = dict(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0)
        a = Population(AdaptiveLeakyIntegrateFire(**alif), (16, 16, 1))
        b = Population(AdaptiveLeakyIntegrateFire(**alif), (16, 16, 1))
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        Connection(inp, a, Dense(weight=0.2))
        # excitatory by sign, but every weight starts negative: all of them violate Dale's law
        conn = Connection(a, b, ToroidalGaussian2D(sigma=0.06, fan_in=12, weight=Normal(mean=-0.05, sd=0.001),
                                                   exact=True), exc_inh_sign=+1)
        Connection(b, pol, Dense(weight=0.0))
        Connection(b, val, Dense(weight=0.0))
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        for src in (a, b):
            Connection(src, val, Dense(weight=1.0), feedback_name="tde_transport")
    return net, conn, pol, val


def _toroidal_dist(pre, post, n=16):
    dy = np.abs(pre // n - post // n); dy = np.minimum(dy, n - dy)
    dx = np.abs(pre % n - post % n); dx = np.minimum(dx, n - dx)
    return np.sqrt(dx ** 2 + dy ** 2)


@pytest.mark.parametrize("LOCAL", [True, False])
def test_dale_rewiring_restores_signs_and_local_mode_keeps_new_synapses_local(request, LOCAL):
    net, conn, pol, val = _dale_net()
    original = _toroidal_dist(conn.connectivity.pre_ind, conn.connectivity.post_ind)
    gamma, lam = 0.5 ** (1 / K), 0.8 ** (1 / K)
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=AdaBelief(0.0, beta1=0.99, beta2=0.99999), c_reg=0.0, batch_size=1,
        feedback_type="random", reward_decay=0.1 ** (1 / K), gamma=gamma, td_lambda=lam,
        train_output_bias=False, reset_time_between_batches=False, entropy_coeff=0.0,
        entropy_coeff_decay=1.0, entropy_coeff_min=0.0, policy_heads={pol: PolicyType.GENERIC},
        value_head=val, rng_seed=1234, backend=BACKEND, hidden_rule="proposed", dale_local_rewiring=LOCAL)
    compiled = compiler.compile(net, request.node.name)
    sg = compiled.connection_populations[conn]
    with compiled:
        compiled.genn_model.custom_update("DaleInit")
        for _ in range(30):                       # resistance 0.9: ~10% of the violating synapses rewire per call
            compiled.genn_model.custom_update("DalePrune")
            compiled.genn_model.custom_update("DaleRewire")
        sg.pull_connectivity_from_device()
        sg.vars["g"].pull_from_device()
        pre, post = np.asarray(sg.get_sparse_pre_inds()), np.asarray(sg.get_sparse_post_inds())
        g = np.asarray(sg.vars["g"].values)
    assert len(pre) == len(original) and np.all(g >= 0.0)        # same synapse count, all excitatory again
    # most violating synapses are reset to a tiny weight of the right sign (resistance 0.9); look at the rewired ones
    old = set(zip(conn.connectivity.pre_ind.tolist(), conn.connectivity.post_ind.tolist()))
    new = np.array([(i, j) for i, j in zip(pre.tolist(), post.tolist()) if (i, j) not in old])
    assert len(new) > 20
    far = np.mean(_toroidal_dist(new[:, 0], new[:, 1]) > original.max() + 2)
    if LOCAL:
        assert far < 0.05                         # rewired synapses stay in the original neighbourhood
    else:
        assert far > 0.3                          # uniform rewiring scatters them across the layer


def test_dale_connections_restricts_rewiring_to_the_chosen_connections(request):
    """dale_connections: only the listed connections keep their sign (here the inhibitory one); the excitatory
    connection, every weight of which violates Dale's law, is left as it is."""
    np.random.seed(0)
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        alif = dict(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0)
        e = Population(AdaptiveLeakyIntegrateFire(**alif), N_HID)
        i = Population(AdaptiveLeakyIntegrateFire(**alif), 6)
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        Connection(inp, e, Dense(weight=0.3))
        Connection(inp, i, Dense(weight=0.3))
        # every weight violates its sign: excitatory weights negative, inhibitory weights positive
        e_to_e = Connection(e, e, FixedProbability(0.5, Normal(mean=-0.05, sd=0.001)), exc_inh_sign=+1)
        i_to_e = Connection(i, e, FixedProbability(0.8, Normal(mean=0.05, sd=0.001)), exc_inh_sign=-1)
        Connection(e, pol, Dense(weight=0.0))
        Connection(e, val, Dense(weight=0.0))
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        for src in (e, i):
            Connection(src, val, Dense(weight=1.0), feedback_name="tde_transport")
    gamma, lam = 0.5 ** (1 / K), 0.8 ** (1 / K)
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=AdaBelief(0.0, beta1=0.99, beta2=0.99999), c_reg=0.0, batch_size=1,
        feedback_type="random", reward_decay=0.1 ** (1 / K), gamma=gamma, td_lambda=lam,
        train_output_bias=False, reset_time_between_batches=False, entropy_coeff=0.0,
        entropy_coeff_decay=1.0, entropy_coeff_min=0.0, policy_heads={pol: PolicyType.GENERIC},
        value_head=val, rng_seed=1234, backend=BACKEND, hidden_rule="proposed", dale_connections=[i_to_e])
    compiled = compiler.compile(net, request.node.name)
    with compiled:
        compiled.genn_model.custom_update("DaleInit")
        for _ in range(30):
            compiled.genn_model.custom_update("DalePrune")
            compiled.genn_model.custom_update("DaleRewire")
        g = {}
        for name, c in (("ee", e_to_e), ("ie", i_to_e)):
            sg = compiled.connection_populations[c]
            sg.vars["g"].pull_from_device()
            g[name] = np.asarray(sg.vars["g"].values)
    assert np.all(g["ie"] <= 0.0)                     # the chosen inhibitory connection is inhibitory again
    assert np.all(g["ee"] < 0.0)                      # the excitatory one was not touched: still all negative


@pytest.mark.parametrize("SCALING", [0.0, 0.02])
def test_local_scaling_holds_received_inhibition_near_its_warmup_level(request, SCALING):
    """Covariance plasticity moves the total inhibition (here it shrinks it); local synaptic scaling (synapse weight x
    the neuron's own InhAvg / InhTarget) pulls the received inhibition back towards the level captured after the
    warm-up, in either direction."""
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        alif = dict(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0)
        e = Population(AdaptiveLeakyIntegrateFire(**alif), N_HID)
        i = Population(AdaptiveLeakyIntegrateFire(**alif), 6)
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        Connection(inp, e, Dense(weight=0.3))
        Connection(inp, i, Dense(weight=0.3))
        i_to_e = Connection(i, e, FixedProbability(1.0, -0.05), exc_inh_sign=-1)
        Connection(e, pol, Dense(weight=0.0))
        Connection(e, val, Dense(weight=0.0))
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        for src in (e, i):
            Connection(src, val, Dense(weight=1.0), feedback_name="tde_transport")
    gamma, lam = 0.5 ** (1 / K), 0.8 ** (1 / K)
    cfg = {"eta": 5e-3, "mode": "covariance", "tau_mean": 50.0, "scaling": SCALING, "scaling_tau": 20.0,
           "scaling_warmup": 60.0}
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=AdaBelief(0.0, beta1=0.99, beta2=0.99999), c_reg=0.0, batch_size=1,
        feedback_type="random", reward_decay=0.1 ** (1 / K), gamma=gamma, td_lambda=lam,
        train_output_bias=False, reset_time_between_batches=False, entropy_coeff=0.0,
        entropy_coeff_decay=1.0, entropy_coeff_min=0.0, policy_heads={pol: PolicyType.GENERIC},
        value_head=val, rng_seed=1234, backend=BACKEND, hidden_rule="reservoir",
        plastic_inhibition={i_to_e: cfg})
    compiled = compiler.compile(net, request.node.name)
    sg, npop = compiled.connection_populations[i_to_e], compiled.neuron_populations[e]
    if SCALING > 0:
        assert "InhAvg" in npop.vars and sg.post_target_var == "ISynPI"
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.full(N_IN, 0.9, np.float32)})
        for _ in range(60):
            compiled.step_time(cb)
        sg.vars["g"].pull_from_device(); g_warm = float(np.abs(sg.vars["g"].values).mean())
        for _ in range(600):
            compiled.step_time(cb)
        sg.vars["g"].pull_from_device(); g_end = float(np.abs(sg.vars["g"].values).mean())
        if SCALING > 0:
            npop.vars["InhTarget"].pull_from_device()
            assert np.all(npop.vars["InhTarget"].view > 0)            # captured after the warm-up
    growth = g_end / g_warm
    _SCALING_GROWTH[SCALING] = growth
    print(f"scaling {SCALING}: mean |g| warm-up -> end x{growth:.2f}")
    if len(_SCALING_GROWTH) == 2:                # with scaling the total ends much closer to its warm-up level
        assert abs(np.log(_SCALING_GROWTH[0.02])) < 0.5 * abs(np.log(_SCALING_GROWTH[0.0]))


_SCALING_GROWTH = {}


def test_per_neuron_homeostat_target_is_captured_after_the_warmup(request):
    rule = {"preset": "proposed_homeostat", "homeostat": 1.0, "psi_target_warmup": 30.0}
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC, hidden_rule=rule)
    pops = [p for c, p in compiled.connection_populations.items()
            if not c.is_feedback and c.target() is hid and "PsiTargetN" in p.post_vars]
    assert pops
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
        for t in range(60):
            compiled.step_time(cb)
            if t == 20:
                pops[0].post_vars["PsiTargetN"].pull_from_device()
                assert np.all(pops[0].post_vars["PsiTargetN"].view == 0)      # not captured before the warm-up
        targets = []
        for p in pops:
            p.post_vars["PsiTargetN"].pull_from_device(); targets.append(p.post_vars["PsiTargetN"].view.copy())
    assert np.all(targets[0] > 0)                                              # captured, one value per neuron
    for t in targets[1:]:
        assert np.allclose(t, targets[0])                                      # the same in every synapse group


@pytest.mark.parametrize("DECORR,NORM", [(0.0, "covariance"), (0.5, "covariance"), (0.5, "correlation")])
def test_decorrelation_reward_routes_inhibition_and_changes_learning(request, DECORR, NORM):
    """The decorrelation local reward: inhibitory synapses go to the ISynInh channel, the neuron tracks InhNow /
    InhMean, and the reward (same seed, same everything else) changes how the excitatory weights learn."""
    rule = {"preset": "proposed", "local": {"route": "GRADIENT_INSTANT", "dv": 0.0, "vreg": 0.0, "rate": 0.0,
                                            "decorr": DECORR, "decorr_norm": NORM}}
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        alif = dict(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0)
        e = Population(AdaptiveLeakyIntegrateFire(**alif), N_HID)
        i = Population(AdaptiveLeakyIntegrateFire(**alif), 6)
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        # moderate drive (a saturated, always-refractory neuron has psi = 0 and cannot learn); a matrix: learnable
        inp_e = Connection(inp, e, Dense(np.full((N_IN, N_HID), 0.06, np.float32)))
        Connection(inp, i, Dense(weight=0.08))
        i_to_e = Connection(i, e, FixedProbability(1.0, -0.05), exc_inh_sign=-1)
        Connection(e, pol, Dense(weight=0.0))
        Connection(e, val, Dense(weight=0.0))
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        for src in (e, i):
            Connection(src, val, Dense(weight=1.0), feedback_name="tde_transport")
    gamma, lam = 0.5 ** (1 / K), 0.8 ** (1 / K)
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=AdaBelief(1e-3, beta1=0.99, beta2=0.99999), c_reg=0.0, batch_size=1,
        feedback_type="random", reward_decay=0.1 ** (1 / K), gamma=gamma, td_lambda=lam,
        train_output_bias=False, reset_time_between_batches=False, entropy_coeff=0.0,
        entropy_coeff_decay=1.0, entropy_coeff_min=0.0, policy_heads={pol: PolicyType.GENERIC},
        value_head=val, rng_seed=1234, backend=BACKEND, hidden_rule=rule)
    compiled = compiler.compile(net, request.node.name)
    sg, npop = compiled.connection_populations[i_to_e], compiled.neuron_populations[e]
    if DECORR != 0:
        assert sg.post_target_var == "ISynInh" and "InhMean" in npop.vars
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    upd = 0
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.full(N_IN, 0.9, np.float32)})
        for _ in range(300):
            compiled.step_time(cb)
            compiled.genn_model.custom_update("GradientLearn")
            for o, cus in compiled.optimisers:
                for c in cus:
                    upd += 1; o.set_step(c, upd)
        if DECORR != 0:
            npop.vars["InhMean"].pull_from_device()
            assert np.all(npop.vars["InhMean"].view > 0)               # the neuron senses its inhibition
        w = compiled.connection_populations[inp_e]
        w.vars["g"].pull_from_device()
        _DECORR_W[(DECORR, NORM)] = np.asarray(w.vars["g"].values).copy()
    base = _DECORR_W.get((0.0, "covariance"))
    if DECORR != 0 and base is not None:                               # the reward changes what is learned
        assert np.abs(_DECORR_W[(DECORR, NORM)] - base).max() > 1e-6
        assert np.all(np.isfinite(_DECORR_W[(DECORR, NORM)]))


_DECORR_W = {}


@pytest.mark.parametrize("CANCEL", [0.0, 0.5])
def test_cancellation_reward_tracks_excitatory_drive_and_changes_learning(request, CANCEL):
    """The cancellation local reward -|dV| / (|dI_exc| + eps mean): inhibition goes to its own channel, the neuron
    tracks the change of its excitatory drive (DExc / DExcMean), and the reward changes how the weights learn."""
    rule = {"preset": "proposed", "local": {"route": "GRADIENT_INSTANT", "dv": 0.0, "vreg": 0.0, "rate": 0.0,
                                            "cancel": CANCEL}}
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        alif = dict(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0)
        e = Population(AdaptiveLeakyIntegrateFire(**alif), N_HID)
        i = Population(AdaptiveLeakyIntegrateFire(**alif), 6)
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        inp_e = Connection(inp, e, Dense(np.full((N_IN, N_HID), 0.06, np.float32)))
        Connection(inp, i, Dense(weight=0.08))
        i_to_e = Connection(i, e, FixedProbability(1.0, -0.05), exc_inh_sign=-1)
        Connection(e, pol, Dense(weight=0.0))
        Connection(e, val, Dense(weight=0.0))
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        for src in (e, i):
            Connection(src, val, Dense(weight=1.0), feedback_name="tde_transport")
    gamma, lam = 0.5 ** (1 / K), 0.8 ** (1 / K)
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=AdaBelief(1e-3, beta1=0.99, beta2=0.99999), c_reg=0.0, batch_size=1,
        feedback_type="random", reward_decay=0.1 ** (1 / K), gamma=gamma, td_lambda=lam,
        train_output_bias=False, reset_time_between_batches=False, entropy_coeff=0.0,
        entropy_coeff_decay=1.0, entropy_coeff_min=0.0, policy_heads={pol: PolicyType.GENERIC},
        value_head=val, rng_seed=1234, backend=BACKEND, hidden_rule=rule)
    compiled = compiler.compile(net, request.node.name)
    sg, npop = compiled.connection_populations[i_to_e], compiled.neuron_populations[e]
    if CANCEL != 0:
        assert sg.post_target_var == "ISynInh" and "DExcMean" in npop.vars
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    upd = 0
    rng = np.random.default_rng(0)
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        for step in range(300):
            if step % 30 == 0:                            # the input changes: something to cancel
                compiled.set_input({inp: rng.uniform(0.2, 0.9, N_IN).astype(np.float32)})
            compiled.step_time(cb)
            compiled.genn_model.custom_update("GradientLearn")
            for o, cus in compiled.optimisers:
                for c in cus:
                    upd += 1; o.set_step(c, upd)
        if CANCEL != 0:
            npop.vars["DExcMean"].pull_from_device()
            assert np.all(npop.vars["DExcMean"].view > 0)              # the neuron senses its drive changing
        w = compiled.connection_populations[inp_e]
        w.vars["g"].pull_from_device()
        _CANCEL_W[CANCEL] = np.asarray(w.vars["g"].values).copy()
    if CANCEL != 0 and 0.0 in _CANCEL_W:                               # the reward changes what is learned
        assert np.abs(_CANCEL_W[CANCEL] - _CANCEL_W[0.0]).max() > 1e-6
        assert np.all(np.isfinite(_CANCEL_W[CANCEL]))


_CANCEL_W = {}


def test_homeostat_floor_is_one_sided():
    from ml_genn.compilers.eprop import hidden_rule_from_dict
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    syn = lambda cfg: build_td_hidden_model(cfg, **kw)["model"]["synapse_dynamics_code"]
    two = syn(HiddenRuleConfig(homeostat=1.0, psi_target=0.02))
    one = syn(HiddenRuleConfig(homeostat=1.0, psi_target=0.02, homeostat_floor=True))
    assert "fmin((PsiBar - 0.02), 0.0)" in one and "fmin(" not in two
    assert hidden_rule_from_dict({"preset": "proposed", "homeostat": 1.0, "homeostat_floor": True}).homeostat_floor


def test_surprise_drift_modulator():
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    model = lambda cfg: build_td_hidden_model(cfg, **kw)["model"]
    syn = lambda cfg: model(cfg)["synapse_dynamics_code"]
    base = syn(HiddenRuleConfig(drift=1.0, gradient=1.0))
    mixed = model(HiddenRuleConfig(drift=1.0, gradient=1.0, surprise_drift=0.5))
    only = syn(HiddenRuleConfig(drift=1.0, gradient=1.0, drift_td=0.0, surprise_drift=1.0))
    assert "AbsTd" not in base
    assert "(reward + 0.5 * (fabs(reward) - AbsTd)) * RLNoisePtrace" in mixed["synapse_dynamics_code"]
    assert "AbsTd = " in mixed["post_dynamics_code"]                        # running mean |delta| is tracked
    assert "(1.0 * (fabs(reward) - AbsTd)) * RLNoisePtrace" in only        # outcome sign removed from the drift
    assert "reward * RLNoiseGtrace" in only                                 # the gradient part keeps delta


def test_value_afterglow_weight_learns_the_remaining_reward(request):
    """The learned afterglow weight starts at 0, grows while rewards leave a decaying trace the head does not
    predict, and stays within [0, max]; without the option the head has no such variable."""
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name + "_ag", PolicyType.GENERIC,
                                            hidden_rule="reservoir", value_afterglow={"lr": 0.05, "max": 50.0})
    seen = {}
    def probe(c, when):
        v = c.neuron_populations[val].vars["AgW"]; v.pull_from_device()
        seen[when] = float(np.asarray(v.view).ravel()[0])
    _run(compiled, inp, pol, val, steps=40 * K, probe=probe)
    assert seen["start"] == 0.0 and 0.0 < seen["end"] <= 50.0
    plain, _, _, _, pval = _compile(EPropCompiler, request.node.name + "_plain", PolicyType.GENERIC,
                                    hidden_rule="reservoir")
    assert "AgW" not in plain.neuron_populations[pval].vars


def test_value_transform_is_invertible_and_matches_the_generated_code():
    import math
    from ml_genn.compilers.eprop.neuron_logic import (value_transform_h, value_transform_h_inv, _h_code,
                                                      _h_inv_code, VALUE_TRANSFORM_EPS as eps)
    x = np.array([-500.0, -20.0, -1.0, -0.01, 0.0, 0.3, 2.0, 50.0, 1e4])
    assert np.allclose(value_transform_h_inv(value_transform_h(x)), x, rtol=1e-6, atol=1e-8)
    assert abs(value_transform_h(100.0)) < 10.0                       # large values are compressed
    env = {"copysign": math.copysign, "fabs": abs, "sqrt": math.sqrt}
    for v in x:
        assert eval(_h_code(repr(float(v)), eps), env) == pytest.approx(value_transform_h(v), rel=1e-9, abs=1e-12)
        assert eval(_h_inv_code(repr(float(v)), eps), env) == pytest.approx(value_transform_h_inv(v), rel=1e-9,
                                                                             abs=1e-12)


def test_value_transform_runs_in_the_value_head(request):
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule="proposed", value_transform="sqrt")
    seen = {}
    def probe(c, when):
        e = c.neuron_populations[val].vars["E"]; e.pull_from_device()
        seen[when] = float(np.asarray(e.view).ravel()[0])
    hist = _run(compiled, inp, pol, val, steps=20 * K, probe=probe)
    assert np.isfinite(seen["end"]) and np.all(np.isfinite(hist))
    with pytest.raises(ValueError):
        _compile(EPropCompiler, request.node.name + "_bad", PolicyType.GENERIC, hidden_rule="proposed",
                 value_transform="sqrt", value_afterglow={"lr": 0.1})


def test_value_transform_head_only_broadcasts_the_original_units(request):
    """sqrt_head: the hidden neurons receive r + gamma h^-1(V_h) - h^-1(V_h previous), not the transformed error."""
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule="proposed", value_transform="sqrt_head")
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    bc, err, tde = [], [], []
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
        vpop, hpop = compiled.neuron_populations[val], compiled.neuron_populations[hid]
        for t in range(20 * K):
            if t % K == K - 1:
                compiled.losses[val].set_var(vpop, "reward", 3.0 if (t // K) % 2 == 0 else -3.0)
            compiled.step_time(cb)
            compiled.genn_model.custom_update("GradientLearn")
            for name, out in (("TdBroadcast", bc), ("E", err)):
                v = vpop.vars[name]; v.pull_from_device(); out.append(float(np.asarray(v.view).ravel()[0]))
            hpop.vars["TdE"].pull_from_device(); tde.append(float(np.asarray(hpop.vars["TdE"].view).ravel()[0]))
    bc, err, tde = map(np.array, (bc, err, tde))
    lag = lambda a, k: (a[k:], tde[:len(tde) - k]) if k == 0 else (a[:-k], tde[k:])
    best = min(np.max(np.abs(x - y)) for x, y in (lag(bc, 0), lag(bc, 1)))
    worst_e = min(np.max(np.abs(x - y)) for x, y in (lag(err, 0), lag(err, 1)))
    assert best < 1e-4 * max(1.0, np.abs(bc).max())                 # the hidden TD error is the broadcast
    assert worst_e > 1e-3                                           # ... and not the transformed error


def test_populations_with_different_time_constants_get_their_own_eligibility_decays(request):
    """Every connection's eligibility decays with its TARGET population's constants (alpha from tau_mem, rho from
    tau_adapt); before, the compiler refused networks with more than one tau."""
    rng = np.random.default_rng(0)
    w = lambda shape, mean, sd: (mean + sd * rng.standard_normal(shape)).astype(np.float32)
    alif = lambda tm, ta: AdaptiveLeakyIntegrateFire(v_thresh=0.61, tau_mem=tm, tau_refrac=3.0, tau_adapt=ta)
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        fast, slow = Population(alif(10.0, 300.0), N_HID), Population(alif(40.0, 1000.0), N_HID)
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        c_in = Connection(inp, fast, Dense(w((N_IN, N_HID), 0.15, 0.05)))
        c_fs = Connection(fast, slow, Dense(w((N_HID, N_HID), 0.1, 0.05)))
        c_ss = Connection(slow, slow, Dense(w((N_HID, N_HID), 0.0, 0.05)))
        c_out = Connection(slow, pol, Dense(w((N_HID, 4), 0.0, 0.5)))
        Connection(slow, val, Dense(w((N_HID, 1), 0.0, 0.5)))
        Connection(slow, pol, Dense(w((N_HID, 4), 0.0, 0.5)), feedback_name="policy_feedback")
        Connection(slow, val, Dense(w((N_HID, 1), 0.0, 0.5)), feedback_name="value_feedback")
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        for h in (fast, slow):
            Connection(h, val, Dense(weight=1.0), feedback_name="tde_transport")
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=AdaBelief(1e-3, beta1=0.99, beta2=0.99999), c_reg=1e-4, batch_size=1,
        feedback_type="random", reward_decay=0.1 ** (1 / K), gamma=0.5 ** (1 / K), td_lambda=0.8 ** (1 / K),
        train_output_bias=False, reset_time_between_batches=False,
        entropy_coeff=0.0, entropy_coeff_decay=1.0, entropy_coeff_min=0.0,
        policy_heads={pol: PolicyType.GENERIC}, value_head=val, rng_seed=1234, backend=BACKEND, hidden_rule="eprop")
    seen = {}                                   # the parameters the compiler gives every connection's update model
    build = compiler.build_weight_update_model
    def spy(conn, *args, **kw):
        wum = build(conn, *args, **kw)
        seen[conn] = dict(wum.param_vals)
        return wum
    compiler.build_weight_update_model = spy
    compiled = compiler.compile(net, request.node.name)
    params = lambda c: seen[c]
    a = lambda tau: np.exp(-1.0 / tau)
    assert params(c_in)["Alpha"] == pytest.approx(a(10.0)) and params(c_in)["Rho"] == pytest.approx(a(300.0))
    assert params(c_fs)["Alpha"] == pytest.approx(a(40.0)) and params(c_fs)["Rho"] == pytest.approx(a(1000.0))
    assert params(c_ss)["Alpha"] == pytest.approx(a(40.0))
    assert params(c_out)["Alpha"] == pytest.approx(a(10.0))            # the readout's own membrane decay
    # the filtered eligibility (e-prop's F_kappa) uses the READOUT's decay, whatever the target's tau_mem
    assert params(c_fs)["Kappa"] == pytest.approx(a(10.0)) and params(c_in)["Kappa"] == pytest.approx(a(10.0))
    _run(compiled, inp, pol, val, steps=4 * K)                           # and it runs


def test_eprop_center_value_splits_the_critic_part_and_centres_its_delta():
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    model = lambda cfg: build_td_hidden_model(cfg, **kw)["model"]
    plain = model(PRESETS["eprop"])
    cent = model(replace(PRESETS["eprop"], eprop_center_value=True))
    assert "RLValueTrace" not in plain["synapse_dynamics_code"] and "TdMean" not in plain["post_dynamics_code"]
    syn = cent["synapse_dynamics_code"]
    assert "RLTrace = Lambda * RLTrace + eFiltered * PG_post;" in syn
    assert "RLValueTrace = Lambda * RLValueTrace + eFiltered * VE_post;" in syn
    assert "(reward * RLTrace - 0.1 * (reward - TdMean) * RLValueTrace)" in syn
    assert "TdMean = " in cent["post_dynamics_code"]


def test_eprop_center_value_runs(request):
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "eprop", "eprop_center_value": True})
    hist = _run(compiled, inp, pol, val, steps=20 * K)
    assert np.all(np.isfinite(hist)) and np.abs(hist[-1] - hist[0]).sum() > 0      # finite, and it learns


def test_eprop_center_td_centres_the_whole_update():
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    m = build_td_hidden_model(replace(PRESETS["eprop"], eprop_center_td=True), **kw)["model"]
    syn = m["synapse_dynamics_code"]
    assert "(reward - TdMean) * RLTrace" in syn and "RLValueTrace" not in syn
    assert "RLTrace = Lambda * RLTrace + eFiltered * (PG_post - 0.1 * VE_post);" in syn     # the combined trace
    assert "TdMean = " in m["post_dynamics_code"]


def test_value_centring_tracks_the_average_reward(request):
    """Reward centring: RhoBar follows the reward (mode reward) or absorbs the TD error (mode td), and the TD error
    uses r - RhoBar; without the option the value head has no RhoBar."""
    for mode in ("reward", "td"):
        compiled, inp, hid, pol, val = _compile(EPropCompiler, f"{request.node.name}_{mode}", PolicyType.GENERIC,
                                                hidden_rule="proposed", value_centring={"mode": mode, "rate": 0.01})
        cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
        rho = []
        with compiled:
            cb.on_epoch_begin(0); cb.on_batch_begin(0)
            compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
            vpop = compiled.neuron_populations[val]
            for t in range(30 * K):
                if t % K == K - 1:                               # a constant positive reward every decision
                    vpop.vars["reward"].pull_from_device()
                    compiled.losses[val].set_var(vpop, "reward", float(np.asarray(vpop.vars["reward"].view).ravel()[0]) + 1.0)
                compiled.step_time(cb)
                compiled.genn_model.custom_update("GradientLearn")
            vpop.vars["RhoBar"].pull_from_device(); rho = float(np.asarray(vpop.vars["RhoBar"].view).ravel()[0])
        assert rho > 0.01, mode                                  # the average reward was picked up
    plain, _, _, _, pval = _compile(EPropCompiler, request.node.name + "_plain", PolicyType.GENERIC, hidden_rule="proposed")
    assert "RhoBar" not in plain.neuron_populations[pval].vars


def test_vreg_gradient_matches_the_hinge_derivative_on_a_smooth_alif():
    """The formula: on an ALIF with a smooth spike, no reset and no recurrence, ZFilter and epsA are the exact
    dV/dW and dA/dW, so p (zbar - b eps) - n (zbar + b eps) must equal the finite difference of the hinge loss."""
    alpha, rho, beta, vth, steps = 0.9, 0.97, 0.5, 0.61, 400
    x = np.random.default_rng(0).standard_normal((steps, 3)) * np.r_[1.0, 0.6, 0.3]
    x[200:, 0] = -2.0                                  # adapt first, then far below the band
    soft = lambda u: 1 / (1 + np.exp(-u / 0.1))

    def run(w):
        v = a = loss = 0.0; zbar, eps, grad = np.zeros(3), np.zeros(3), np.zeros(3)
        for t in range(steps):
            th = vth + beta * a
            p, n = max(0.0, v - th), max(0.0, -v - th)
            loss += 0.5 * (p * p + n * n)
            grad += (p - n) * zbar - (p + n) * beta * eps
            psi = soft(v - th) * (1 - soft(v - th)) / 0.1
            eps = psi * zbar + (rho - psi * beta) * eps
            a = rho * a + soft(v - th)
            v = alpha * v + w @ x[t]
            zbar = alpha * zbar + x[t]
        return loss, grad

    w, h = np.array([0.4, 0.3, 0.2]), 1e-6
    fd = np.array([(run(w + h * e)[0] - run(w - h * e)[0]) / (2 * h) for e in np.eye(3)])
    assert np.allclose(run(w)[1], fd, rtol=1e-6)


def test_vreg_gradient_accumulates_the_formula_from_the_simulated_state(request):
    """The code: DeltaG(c) - DeltaG(0), with the weights held fixed, equals c * sum_t [(p - n) ZFilter - (p + n) Beta
    epsA] from the simulated V, A, ZFilter and epsA; saturated neurons get DeltaG > 0 (descent lowers their weights),
    hyperpolarised ones DeltaG < 0. Half the neurons are driven above the band, half far below, and neuron 1 adapts
    near threshold before it is driven below (so the Beta epsA term is tested on both sides)."""
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    assert "thV" not in build_td_hidden_model(PRESETS["eprop"], **kw)["model"]["synapse_dynamics_code"]
    c, steps = 1.0, 300

    def run(cv, name):
        compiled, inp, hid, pol, val = _compile(EPropCompiler, name, PolicyType.GENERIC,
                                                hidden_rule={"preset": "eprop", "vreg_gradient": cv})
        cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled,
                          num_batches=1, num_epochs=1)
        rec = {"V": [], "A": [], "zf": {}, "eps": {}, "dg": {}}
        with compiled:
            cb.on_epoch_begin(0); cb.on_batch_begin(0)
            compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
            hpop = compiled.neuron_populations[hid]
            sgs = {("input" if k.source() is inp else "recurrent"): sg
                   for k, sg in compiled.connection_populations.items() if k.target() is hid and not k.is_feedback}

            def set_inputs(col1):
                sg = sgs["input"]; sg.vars["g"].pull_from_device()
                g = sg.vars["g"].values.reshape(N_IN, N_HID)
                g[:, ::2], g[:, 1::2], g[:, 1] = 0.6, -0.6, col1
                sg.vars["g"].values = g.ravel(); sg.vars["g"].push_to_device()
            set_inputs(0.12)
            for t in range(steps):
                if t == steps // 2:
                    set_inputs(-0.6)
                for v in ("V", "A", "Beta"):
                    hpop.vars[v].pull_from_device()
                rec["V"].append(hpop.vars["V"].view.ravel().copy()); rec["A"].append(hpop.vars["A"].view.ravel().copy())
                for key, sg in sgs.items():   # the operands of this step's synapse update
                    sg.pre_vars["ZFilter"].pull_from_device(); sg.vars["epsilonA"].pull_from_device()
                    rec["zf"].setdefault(key, []).append(sg.pre_vars["ZFilter"].view.ravel().copy())
                    rec["eps"].setdefault(key, []).append(sg.vars["epsilonA"].values.reshape(-1, N_HID).copy())
                compiled.step_time(cb)       # no GradientLearn: DeltaG accumulates, the weights stay fixed
                for key, sg in sgs.items():
                    sg.vars["DeltaG"].pull_from_device()
                    rec["dg"].setdefault(key, []).append(sg.vars["DeltaG"].values.reshape(-1, N_HID).copy())
            rec["beta"] = hpop.vars["Beta"].view.ravel().copy()
        return {k: (np.array(v) if isinstance(v, list) else v if not isinstance(v, dict)
                    else {kk: np.array(vv) for kk, vv in v.items()}) for k, v in rec.items()}

    on, off = run(c, request.node.name + "_on"), run(0.0, request.node.name + "_off")
    assert np.array_equal(on["V"], off["V"])
    th = 0.61 + on["beta"] * on["A"]
    p, n = np.maximum(0.0, on["V"] - th), np.maximum(0.0, -on["V"] - th)
    assert (p > 0).sum() > 0 and (n > 0).sum() > 0
    assert np.abs(on["eps"]["input"][n[:, 1] > 0][:, :, 1]).max() > 1e-2
    for key in ("input", "recurrent"):
        diff = on["dg"][key] - off["dg"][key]
        expected = np.cumsum(c * ((p - n)[:, None] * on["zf"][key][:, :, None]
                                  - (p + n)[:, None] * on["beta"] * on["eps"][key]), 0)
        assert np.allclose(diff, expected, rtol=1e-4, atol=1e-5 * np.abs(diff).max())
    final = (on["dg"]["input"] - off["dg"]["input"])[-1]
    assert np.all(final[:, 2::2] > 0) and np.all(final[:, 3::2] < 0)


def test_sgd_first_step_is_learning_rate_times_gradient(request):
    """SGD with momentum: bias-corrected running mean, so the first step is exactly -lr * gradient."""
    lr = 1e-3
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "proposed"}, optimiser=SGD(lr, beta1=0.9))
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
        sgs = [sg for c, sg in compiled.connection_populations.items() if c.target() is hid and not c.is_feedback]
        for t in range(40):
            if t % K == K - 1:
                compiled.losses[val].set_var(compiled.neuron_populations[val], "reward", 1.0)
            compiled.step_time(cb)
        before = []
        for sg in sgs:
            for v in ("g", "DeltaG"):
                sg.vars[v].pull_from_device()
            before.append((sg.vars["g"].values.copy(), sg.vars["DeltaG"].values.copy()))
        compiled.genn_model.custom_update("GradientLearn")
        for sg, (g0, dg) in zip(sgs, before):
            sg.vars["g"].pull_from_device()
            assert np.abs(dg).max() > 0
            assert np.allclose(sg.vars["g"].values, g0 - lr * dg, rtol=1e-4, atol=1e-7)


def test_readout_optimiser_updates_the_readout_and_the_main_optimiser_the_hidden_layer(request):
    """readout_optimiser: the readout weights use their own optimiser (and learning rate), the hidden weights the main one."""
    lr, lr_out = 1e-3, 5e-2
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "proposed"}, optimiser=SGD(lr, beta1=0.9),
                                            readout_optimiser=SGD(lr_out, beta1=0.9))
    assert len(compiled.optimisers) == 2
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
        groups = {(lr if c.target() is hid else lr_out): sg for c, sg in compiled.connection_populations.items()
                  if not c.is_feedback and c.target() in (hid, val)}
        for t in range(40):
            if t % K == K - 1:
                compiled.losses[val].set_var(compiled.neuron_populations[val], "reward", 1.0)
            compiled.step_time(cb)
        before = {}
        for rate, sg in groups.items():
            for v in ("g", "DeltaG"):
                sg.vars[v].pull_from_device()
            before[rate] = (sg.vars["g"].values.copy(), sg.vars["DeltaG"].values.copy())
        compiled.genn_model.custom_update("GradientLearn")
        for rate, sg in groups.items():
            g0, dg = before[rate]
            sg.vars["g"].pull_from_device()
            assert np.abs(dg).max() > 0
            assert np.allclose(sg.vars["g"].values, g0 - rate * dg, rtol=1e-4, atol=1e-7)



@pytest.mark.parametrize("with_readout", [True, False])
def test_population_optimisers_give_the_synapses_onto_a_population_their_own_optimiser(request, with_readout):
    """population_optimisers: synapses onto a listed hidden population use its optimiser; the readout keeps the
    readout optimiser (or the main one without it)."""
    lr_main, lr_pop, lr_out = 1e-3, 2e-2, 5e-2
    kw = dict(hidden_rule={"preset": "proposed"}, optimiser=SGD(lr_main, beta1=0.9),
              population_optimisers=lambda h: {h: SGD(lr_pop, beta1=0.9)})
    if with_readout:
        kw["readout_optimiser"] = SGD(lr_out, beta1=0.9)
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC, **kw)
    assert len(compiled.optimisers) == 2          # the population's group and the readout's (main or its own)
    expected_out = lr_out if with_readout else lr_main
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
        groups = [((lr_pop if c.target() is hid else expected_out), sg)
                  for c, sg in compiled.connection_populations.items()
                  if not c.is_feedback and c.target() in (hid, val)]
        for t in range(40):
            if t % K == K - 1:
                compiled.losses[val].set_var(compiled.neuron_populations[val], "reward", 1.0)
            compiled.step_time(cb)
        before = []
        for rate, sg in groups:
            for v in ("g", "DeltaG"):
                sg.vars[v].pull_from_device()
            before.append((sg.vars["g"].values.copy(), sg.vars["DeltaG"].values.copy()))
        compiled.genn_model.custom_update("GradientLearn")
        for (rate, sg), (g0, dg) in zip(groups, before):
            sg.vars["g"].pull_from_device()
            assert np.abs(dg).max() > 0
            assert np.allclose(sg.vars["g"].values, g0 - rate * dg, rtol=1e-4, atol=1e-7)


def test_drift_only_keeps_the_local_rewards_on_their_own_gradient_score():
    """drift_only with local rewards (GRADIENT_INSTANT): the task trace carries the drift gate (Psi - PsiBar) alone,
    and the local term keeps its instantaneous gradient-part score; proposed differs only in the task gate."""
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    local = {"route": "GRADIENT_INSTANT", "dv": 0.0, "decorr": 1.0}
    code = {name: build_td_hidden_model(hidden_rule_from_dict({"preset": name, "local": local}), **kw)
            ["model"]["synapse_dynamics_code"] for name in ("drift_only", "proposed")}
    assert "((Psi) - 1.0 * PsiBar) * ZFilter * normXi;" in code["drift_only"]
    assert "((Psi) - 2.0 * PsiBar) * ZFilter * normXi;" in code["proposed"]
    for c in code.values():
        assert "(LocR - LocMean) * (-PsiBar * ZFilter * normXi)" in c


def test_episodic_trace_reset_zeros_the_lambda_traces_only(request):
    """episodic: "TraceReset" zeros every synapse's lambda-traces (hidden rule and readout) and leaves
    the weights, the presynaptic filters and the neuron state alone."""
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "proposed"}, episodic=True,
                                            fuse_weight_updates=False)
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
        for t in range(60):
            if t % K == K - 1:
                compiled.losses[val].set_var(compiled.neuron_populations[val], "reward", 1.0)
            compiled.step_time(cb)
        traced = {}
        for c, sg in compiled.connection_populations.items():
            names = [n for n in EPropCompiler.TRACE_RESET_VARS if n in sg.vars]
            if names:
                checked = [n for n in names + ["g", "ZFilter"] if n in sg.vars]
                for n in checked:
                    sg.vars[n].pull_from_device()
                traced[c] = (sg, names, {n: sg.vars[n].values.copy() for n in checked})
        assert any(c.target() is hid for c in traced) and any(c.target() is val for c in traced)
        assert any(np.abs(v[n]).max() > 0 for _, names, v in traced.values() for n in names)
        hpop = compiled.neuron_populations[hid]
        hpop.vars["V"].pull_from_device()
        v_before = hpop.vars["V"].view.copy()
        compiled.genn_model.custom_update("TraceReset")
        for c, (sg, names, before) in traced.items():
            for n in before:
                sg.vars[n].pull_from_device()
                after = sg.vars[n].values
                if n in names:
                    assert np.all(after == 0.0), (c, n)
                else:
                    assert np.array_equal(after, before[n]), (c, n)
        hpop.vars["V"].pull_from_device()
        assert np.array_equal(hpop.vars["V"].view, v_before)


def test_episodic_value_head_terminal_and_start_modes(request):
    """episodic: EpMode 1 (terminal) gives E = reward - PrevVal and records a terminal value of 0; EpMode 2 (episode
    start) gives no TD error and records the current value; EpMode 0 is the usual TD error."""
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "proposed"}, episodic=True)
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    vpop = compiled.neuron_populations[val]

    def mode(m):
        vpop.vars["EpMode"].view[:] = m
        vpop.vars["EpMode"].push_to_device()

    def read(*names):
        for n in names:
            vpop.vars[n].pull_from_device()
        return [float(np.asarray(vpop.vars[n].view).ravel()[0]) for n in names]

    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
        for _ in range(30):
            compiled.step_time(cb)
        prev, = read("PrevVal")
        compiled.losses[val].set_var(vpop, "reward", 0.5)
        mode(1)
        compiled.step_time(cb)
        e, prev_after = read("E", "PrevVal")
        assert abs(e - (0.5 - prev)) < 1e-5 and prev_after == 0.0
        mode(2)
        compiled.step_time(cb)
        e, prev_after = read("E", "PrevVal")
        assert e == 0.0 and prev_after != 0.0
        mode(0)
        compiled.step_time(cb)
        e, = read("E")
        assert e != 0.0


@pytest.mark.parametrize("rule", [{"preset": "proposed"}, {"preset": "proposed_homeostat"}, {"preset": "eprop"}])
def test_trace_norm_turns_every_lambda_trace_into_a_running_average(rule):
    """trace_norm: each lambda-trace update keeps its increment, scaled by (1 - Lambda); nothing else changes."""
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    plain = build_td_hidden_model(hidden_rule_from_dict(rule), **kw)["model"]["synapse_dynamics_code"].splitlines()
    normed = build_td_hidden_model(hidden_rule_from_dict({**rule, "trace_norm": True}),
                                   **kw)["model"]["synapse_dynamics_code"].splitlines()
    assert len(plain) == len(normed)
    changed = 0
    for a, b in zip(plain, normed):
        m = re.match(r"^(\w+) = Lambda \* \1 ([+-]) (.*);$", a)
        if m and m.group(1) != "FAvgTrace":
            assert b == f"{m.group(1)} = Lambda * {m.group(1)} {m.group(2)} (1.0 - Lambda) * ({m.group(3)});"
            changed += 1
        else:
            assert a == b
    assert changed >= 1


def test_readout_lambda_sets_the_policy_readout_trace_only(request):
    """readout_lambda: the policy readout's trace decay is readout_lambda while the hidden synapses keep td_lambda
    (both appear as constants in the generated code; without the option only td_lambda does)."""
    import glob
    lam_readout, lam_hidden = 0.3 ** (1 / K), 0.8 ** (1 / K)   # _compile: td_lambda 0.8, gamma 0.5 (per K steps)

    def constants(name, **kw):
        compiled = _compile(EPropCompiler, name, PolicyType.GENERIC, hidden_rule={"preset": "proposed"}, **kw)[0]
        with compiled:                    # the code is generated and built on loading
            pass
        return "".join(open(f).read() for f in glob.glob(f"{name}EPropCompiler_CODE/*.cc"))
    code = constants(request.node.name, readout_lambda=lam_readout)
    assert f"{lam_readout:.9e}f" in code and f"{lam_hidden:.9e}f" in code
    assert f"{lam_readout:.9e}f" not in constants(request.node.name + "_default")


def test_score_adaptation_off_uses_zfilter_alone_in_the_noise_scores():
    from ml_genn.compilers.eprop import hidden_rule_to_dict
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    rule = hidden_rule_from_dict({"preset": "proposed", "score_adaptation": False, "vreg_gradient": 1.0})
    assert not rule.score_adaptation and hidden_rule_to_dict(rule)["score_adaptation"] is False
    off = build_td_hidden_model(rule, **kw)["model"]["synapse_dynamics_code"]
    on = build_td_hidden_model(replace(rule, score_adaptation=True), **kw)["model"]["synapse_dynamics_code"]
    assert "(ZFilter - Beta_post * epsA) * normXi" in on
    assert "(ZFilter - Beta_post * epsA) * normXi" not in off and "ZFilter * normXi" in off
    # the regularisers keep the adaptation term
    assert "epsilonA = Psi * ZFilter" in off and "Beta_post * epsA);" in off
    grad = build_td_hidden_model(replace(rule, score_adaptation="gradient"), **kw)["model"]["synapse_dynamics_code"]
    assert ("RLNoiseTrace = Lambda * RLNoiseTrace + (((Psi - PsiBar) * ZFilter) - 1.0 * PsiBar * "
            "(ZFilter - Beta_post * epsA)) * normXi;") in grad
    drift = build_td_hidden_model(replace(rule, score_adaptation="drift"), **kw)["model"]["synapse_dynamics_code"]
    assert ("(((Psi - PsiBar) * (ZFilter - Beta_post * epsA)) - 1.0 * PsiBar * ZFilter) * normXi;") in drift
    with pytest.raises(ValueError):
        replace(rule, score_adaptation="both")


def test_noise_proxy_reads_the_voltage_not_the_noise():
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    m = build_td_hidden_model(hidden_rule_from_dict({"preset": "proposed", "noise_proxy": True}), **kw)["model"]
    assert "NoiseTrace += eps" not in m["pre_spike_syn_code"] and "addToPost(g + eps)" in m["pre_spike_syn_code"]
    assert "NoiseTrace += ProxyFlag1 * SynSig * (ProxyDev - g) * ProxyInv;" in m["synapse_dynamics_code"]
    assert "Noise1" not in m["synapse_dynamics_code"]
    with pytest.raises(ValueError):
        hidden_rule_from_dict({"preset": "node_proposed", "noise_proxy": True})
    quiet = build_td_hidden_model(hidden_rule_from_dict({"preset": "proposed", "noise_proxy": True,
                                                         "inject_noise": False}), **kw)["model"]
    assert "addToPost(g);" in quiet["pre_spike_syn_code"] and "ProxyFlag1 = 1.0;" in quiet["pre_spike_syn_code"]
    with pytest.raises(ValueError):
        hidden_rule_from_dict({"preset": "proposed", "inject_noise": False})


def test_eprop_broadcast_uses_the_td_error_without_feedback():
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    code = build_td_hidden_model(hidden_rule_from_dict({"preset": "eprop", "eprop_broadcast": True}),
                                 **kw)["model"]["synapse_dynamics_code"]
    assert "RLTrace = Lambda * RLTrace + eFiltered;" in code and "reward * RLTrace" in code and "PG_post" not in code
    with pytest.raises(ValueError):
        hidden_rule_from_dict({"preset": "proposed", "eprop_broadcast": True})


def test_revive_pushes_inputs_of_neurons_below_the_psi_range_on_negative_td_error():
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    m = build_td_hidden_model(hidden_rule_from_dict({"preset": "proposed", "revive": 0.5}), **kw)["model"]
    syn, post = m["synapse_dynamics_code"], m["post_dynamics_code"]
    assert "- 0.5 * fmax(0.0, -reward) * ReviveTrace" in syn
    assert "ReviveTrace = Lambda * ReviveTrace + DeadDist * ZFilter;" in syn
    # the update term reads the trace before it is updated this step
    assert syn.index("fmax(0.0, -reward) * ReviveTrace") < syn.index("ReviveTrace = Lambda")
    assert "fmax(0.0, Beta_post * A_post - V_post) / Vthresh_post" in post
    assert "fmax(0.0, V_post - (2.0 * Vthresh_post + Beta_post * A_post)) / Vthresh_post" in post
    assert "ReviveTrace" not in build_td_hidden_model(PRESETS["proposed"], **kw)["model"]["synapse_dynamics_code"]


def test_activity_rewiring_relocates_presynaptic_partners_and_preserves_fan_in(request):
    """Low co-activity synapses get a new presynaptic neuron for the same postsynaptic neuron: fan-in and the
    total synapse count are unchanged, the planned pairs exist and start tiny, the removed pairs are gone."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "examples", "eprop"))
    from rl.agent.activity_rewiring import ActivityRewirer
    rng = np.random.default_rng(0)
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        hid = Population(AdaptiveLeakyIntegrateFire(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0,
                                                    tau_adapt=300.0), N_HID)
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        Connection(inp, hid, FixedProbability(0.5, Normal(mean=0.15, sd=0.05)))
        Connection(hid, hid, FixedProbability(0.3, Normal(mean=0.0, sd=0.05)))
        Connection(hid, pol, Dense(Normal(mean=0.0, sd=0.5)))
        Connection(hid, val, Dense(Normal(mean=0.0, sd=0.5)))
        Connection(hid, pol, Dense(Normal(mean=0.0, sd=0.5)), feedback_name="policy_feedback")
        Connection(hid, val, Dense(Normal(mean=0.0, sd=0.5)), feedback_name="value_feedback")
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        Connection(hid, val, Dense(weight=1.0), feedback_name="tde_transport")
    gamma, lam = 0.5 ** (1 / K), 0.8 ** (1 / K)
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=AdaBelief(1e-3, beta1=0.99, beta2=0.99999), c_reg=1e-4, batch_size=1,
        feedback_type="random", reward_decay=0.1 ** (1 / K), gamma=gamma, td_lambda=lam,
        train_output_bias=False, reset_time_between_batches=False,
        entropy_coeff=0.0, entropy_coeff_decay=1.0, entropy_coeff_min=0.0,
        policy_heads={pol: PolicyType.GENERIC}, value_head=val, rng_seed=1234, backend=BACKEND,
        hidden_rule={"preset": "proposed", "coactivity_decay": 0.9},
        activity_rewiring={"max_add": 6, "headroom": 2.0})
    compiled = compiler.compile(net, request.node.name)
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
        for t in range(60):
            compiled.step_time(cb)
        sgs = {c.source(): sg for c, sg in compiled.connection_populations.items()
               if c.target() is hid and not c.is_feedback}

        def pairs(sg):
            sg.pull_connectivity_from_device()
            return list(zip(np.asarray(sg.get_sparse_pre_inds()).tolist(), np.asarray(sg.get_sparse_post_inds()).tolist()))
        before = {k: pairs(sg) for k, sg in sgs.items()}
        rew = ActivityRewirer(compiled, min_age=10, rel_threshold=100.0, max_frac=0.2)
        assert len(rew.groups) == 2
        rows = rew()
        assert sum(r[4] for r in rows) > 0
        for k, sg in sgs.items():
            after = pairs(sg)
            assert len(after) == len(before[k])
            fan_in = lambda ps: np.bincount([p for _, p in ps], minlength=N_HID)
            assert np.array_equal(fan_in(after), fan_in(before[k]))
            new, gone = set(after) - set(before[k]), set(before[k]) - set(after)
            assert len(new) == len(gone) > 0
            if k is hid:
                assert all(i != j for i, j in new)          # no self-connections
            sg.vars["g"].pull_from_device()
            g = dict(zip(after, np.asarray(sg.vars["g"].values).tolist()))
            assert all(abs(g[p]) < 1e-4 for p in new) and not np.isnan(list(g.values())).any()


def test_activity_rewiring_new_synapses_start_from_the_row_mean_of_the_noise_statistic(request):
    """Under factor normalisation a new synapse's XiSq starts from the mean over its presynaptic row (0 would
    divide its noise factor by the floor alone)."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "examples", "eprop"))
    from rl.agent.activity_rewiring import ActivityRewirer
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        hid = Population(AdaptiveLeakyIntegrateFire(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0,
                                                    tau_adapt=300.0), N_HID)
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        Connection(inp, hid, FixedProbability(0.5, Normal(mean=0.15, sd=0.05)))
        Connection(hid, hid, FixedProbability(0.3, Normal(mean=0.0, sd=0.05)))
        Connection(hid, pol, Dense(Normal(mean=0.0, sd=0.5)))
        Connection(hid, val, Dense(Normal(mean=0.0, sd=0.5)))
        Connection(hid, pol, Dense(Normal(mean=0.0, sd=0.5)), feedback_name="policy_feedback")
        Connection(hid, val, Dense(Normal(mean=0.0, sd=0.5)), feedback_name="value_feedback")
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        Connection(hid, val, Dense(weight=1.0), feedback_name="tde_transport")
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=SGD(1e-4, beta1=0.9), readout_optimiser=SGD(1e-4, beta1=0.9), c_reg=1e-4, batch_size=1,
        feedback_type="random", reward_decay=0.1 ** (1 / K), gamma=0.5 ** (1 / K), td_lambda=0.8 ** (1 / K),
        train_output_bias=False, reset_time_between_batches=False,
        entropy_coeff=0.0, entropy_coeff_decay=1.0, entropy_coeff_min=0.0,
        policy_heads={pol: PolicyType.GENERIC}, value_head=val, rng_seed=1234, backend=BACKEND,
        hidden_rule={"preset": "proposed", "coactivity_decay": 0.9, "factor_norm": True},
        activity_rewiring={"max_add": 6, "headroom": 2.0})
    compiled = compiler.compile(net, request.node.name)
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
        for t in range(80):
            compiled.step_time(cb)
        sg = next(s for c, s in compiled.connection_populations.items() if c.source() is inp and c.target() is hid)
        sg.pull_connectivity_from_device(); sg.vars["XiSq"].pull_from_device()
        before = set(zip(np.asarray(sg.get_sparse_pre_inds()).tolist(), np.asarray(sg.get_sparse_post_inds()).tolist()))
        pre0 = np.asarray(sg.get_sparse_pre_inds()); xs0 = np.asarray(sg.vars["XiSq"].values)
        ActivityRewirer(compiled, min_age=10, rel_threshold=100.0, max_frac=0.2)()
        sg.pull_connectivity_from_device(); sg.vars["XiSq"].pull_from_device()
        pre, post = np.asarray(sg.get_sparse_pre_inds()), np.asarray(sg.get_sparse_post_inds())
        xs = np.asarray(sg.vars["XiSq"].values)
        new = [k for k, p in enumerate(zip(pre.tolist(), post.tolist())) if p not in before]
        assert len(new) > 0
        for k in new:
            row = [x for kk, x in enumerate(xs) if pre[kk] == pre[k] and kk not in new]
            assert xs[k] > 0 and np.isclose(xs[k], np.mean(row), rtol=1e-4)


def _black_box_network(neuron):
    rng = np.random.default_rng(0)
    w = lambda shape, mean, sd: (mean + sd * rng.standard_normal(shape)).astype(np.float32)
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        hid = Population(neuron, N_HID)
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        Connection(inp, hid, Dense(w((N_IN, N_HID), 0.15, 0.05)))
        Connection(hid, hid, Dense(w((N_HID, N_HID), 0.0, 0.05)))
        Connection(hid, pol, Dense(w((N_HID, 4), 0.0, 0.5)))
        Connection(hid, val, Dense(w((N_HID, 1), 0.0, 0.5)))
        Connection(hid, pol, Dense(w((N_HID, 4), 0.0, 0.5)), feedback_name="policy_feedback")
        Connection(hid, val, Dense(w((N_HID, 1), 0.0, 0.5)), feedback_name="value_feedback")
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        Connection(hid, val, Dense(weight=1.0), feedback_name="tde_transport")
    return net, inp, hid, pol, val


def _black_box_run(name, neuron, rule, steps=150):
    from ml_genn.neurons import BlackBoxALIF  # noqa: F401
    net, inp, hid, pol, val = _black_box_network(neuron)
    gamma, lam = 0.5 ** (1 / K), 0.8 ** (1 / K)
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=AdaBelief(1e-3, beta1=0.99, beta2=0.99999), c_reg=1e-4, batch_size=1,
        feedback_type="random", reward_decay=0.1 ** (1 / K), gamma=gamma, td_lambda=lam,
        train_output_bias=False, reset_time_between_batches=False,
        entropy_coeff=0.0, entropy_coeff_decay=1.0, entropy_coeff_min=0.0,
        policy_heads={pol: PolicyType.GENERIC}, value_head=val, rng_seed=1234, backend=BACKEND,
        hidden_rule=rule)
    compiled = compiler.compile(net, name)
    ws, vs = [], []
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    pg = np.array([0.3, -0.7, 0.2, 0.2], np.float32)
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
        hpop = compiled.neuron_populations[hid]
        upd = 0
        for t in range(steps):
            if t % K == K - 1:
                p = compiled.neuron_populations[pol]
                p.vars["pre_PG"].view[:] = pg; p.vars["pre_PG"].push_to_device()
                compiled.losses[val].set_var(compiled.neuron_populations[val], "reward",
                                             1.0 if (t // K) % 2 == 0 else -1.0)
            compiled.step_time(cb)
            compiled.genn_model.custom_update("GradientLearn")
            for o, cus in compiled.optimisers:
                for c in cus:
                    upd += 1; o.set_step(c, upd)
            hpop.vars["V"].pull_from_device(); vs.append(np.array(hpop.vars["V"].view).copy())
        for conn, sg in compiled.connection_populations.items():
            if conn.target() is hid and not conn.is_feedback:
                sg.vars["g"].pull_from_device(); ws.append(np.array(sg.vars["g"].values).copy())
        thr = np.array(hpop.vars["Thr"].view).copy() if "Thr" in hpop.vars else None
    return np.array(vs), np.concatenate([w.ravel() for w in ws]), thr


@pytest.mark.parametrize("rule", [{"preset": "proposed"}, {"preset": "eprop"}])
def test_black_box_neuron_at_heterogeneity_zero_is_the_standard_neuron(request, rule):
    """Heterogeneity 0: the black-box neuron and the rule's per-neuron parameters reproduce the standard ALIF
    network exactly (voltages and learned weights, for our rule and for e-prop)."""
    from ml_genn.neurons import BlackBoxALIF
    kw = dict(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0)
    v0, w0, _ = _black_box_run(request.node.name + "_std", AdaptiveLeakyIntegrateFire(**kw), rule)
    v1, w1, thr = _black_box_run(request.node.name + "_bb", BlackBoxALIF(heterogeneity=0.0, **kw), rule)
    assert np.allclose(thr, 0.61)
    assert np.abs(v0).max() > 0.1 and not np.array_equal(w0, w0 * 0)
    assert np.array_equal(v0, v1), np.abs(v0 - v1).max()
    assert np.array_equal(w0, w1), np.abs(w0 - w1).max()


def test_black_box_neuron_at_heterogeneity_one_differs_per_neuron_and_learns(request):
    from ml_genn.neurons import BlackBoxALIF
    kw = dict(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0)
    v0, w0, _ = _black_box_run(request.node.name + "_std", AdaptiveLeakyIntegrateFire(**kw), {"preset": "proposed"})
    v1, w1, thr = _black_box_run(request.node.name + "_bb", BlackBoxALIF(heterogeneity=1.0, black_box_seed=3, **kw),
                                 {"preset": "proposed"})
    assert thr.std() > 0.02 and np.isfinite(v1).all() and np.isfinite(w1).all()
    assert not np.allclose(v0, v1) and not np.allclose(w0, w1)


def test_non_integrating_refractory_neuron_decays_without_input_and_the_trace_skips_that_input(request):
    """integrate_during_refrac=False: while refractory the membrane decays by Alpha and discards its input, adaptation
    decays once per step; the rule's per-synapse presynaptic trace takes no input delivered while the postsynaptic
    neuron is refractory and otherwise follows ZFilter's recursion."""
    kw = dict(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0, integrate_during_refrac=False)
    net, inp, hid, pol, val = _black_box_network(AdaptiveLeakyIntegrateFire(**kw))
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=AdaBelief(1e-3, beta1=0.99, beta2=0.99999), c_reg=1e-4, batch_size=1,
        feedback_type="random", reward_decay=0.1 ** (1 / K), gamma=0.5 ** (1 / K), td_lambda=0.8 ** (1 / K),
        train_output_bias=False, reset_time_between_batches=False,
        entropy_coeff=0.0, entropy_coeff_decay=1.0, entropy_coeff_min=0.0,
        policy_heads={pol: PolicyType.GENERIC}, value_head=val, rng_seed=1234, backend=BACKEND,
        hidden_rule={"preset": "proposed"})
    compiled = compiler.compile(net, request.node.name)
    alpha, rho = np.exp(-1 / 10.0), np.exp(-1 / 300.0)
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.full(N_IN, 0.9, np.float32)})
        hpop = compiled.neuron_populations[hid]
        sg = next(s_ for c, s_ in compiled.connection_populations.items() if c.source() is inp and c.target() is hid)
        zsg = next(o for o in compiled.connection_populations.values()
                   if o.src is sg.src and "ZFilter" in o.pre_vars and getattr(o.pre_vars["ZFilter"], "_array", None) is not None)
        assert "ZFilterS" in sg.vars
        def state():
            for v in ("V", "A", "RefracTime"):
                hpop.vars[v].pull_from_device()
            zsg.pre_vars["ZFilter"].pull_from_device(); sg.vars["ZFilterS"].pull_from_device()
            return ({v: np.array(hpop.vars[v].view).ravel().copy() for v in ("V", "A", "RefracTime")},
                    np.array(zsg.pre_vars["ZFilter"].view).ravel().copy(),
                    np.array(sg.vars["ZFilterS"].view).reshape(N_IN, N_HID).copy())
        prev, zf_prev, _ = state()
        ref_trace = np.zeros((N_IN, N_HID))
        n_refr = 0
        for t in range(300):
            compiled.step_time(cb)
            cur, zf, trace = state()
            refr = prev["RefracTime"] > 0                      # tested by this step's neuron update
            spiked = cur["RefracTime"] == 3.0                    # spiked in this update (reset to TauRefrac)
            q = refr & ~spiked
            n_refr += q.sum()
            assert np.allclose(cur["V"][q], alpha * prev["V"][q], rtol=1e-6, atol=1e-7)
            quiet = ~spiked
            assert np.allclose(cur["A"][quiet], rho * prev["A"][quiet], rtol=1e-6, atol=1e-9)
            # reference trace: decays by Alpha; the presynaptic spike of update t-1 enters unless the postsynaptic
            # neuron is refractory for update t
            z_last = np.round(zf_prev - alpha * zf_prev_prev, 3) if t > 0 else np.zeros(N_IN)
            # (step t's synapse dynamics see the RefracTime left by update t-1, i.e. prev)
            ref_trace = alpha * ref_trace + z_last[:, None] * (prev["RefracTime"][None, :] <= 0)
            zf_prev_prev, zf_prev, prev = zf_prev, zf, cur
            if t > 2:
                assert np.allclose(trace, ref_trace, rtol=1e-5, atol=1e-5), np.abs(trace - ref_trace).max()
        assert n_refr > 50


@pytest.mark.parametrize("rule", [{"preset": "proposed"}, {"preset": "eprop"}])
def test_resonator_neuron_without_rotation_is_the_standard_neuron(request, rule):
    from ml_genn.neurons import ResonatorALIF
    kw = dict(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0)
    v0, w0, _ = _black_box_run(request.node.name + "_std", AdaptiveLeakyIntegrateFire(**kw), rule)
    v1, w1, _ = _black_box_run(request.node.name + "_res", ResonatorALIF(period=None, **kw), rule)
    assert np.array_equal(v0, v1), np.abs(v0 - v1).max()
    assert np.array_equal(w0, w1), np.abs(w0 - w1).max()


def test_resonator_neuron_oscillates(request):
    from ml_genn.neurons import ResonatorALIF
    kw = dict(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0)
    v0, w0, _ = _black_box_run(request.node.name + "_std", AdaptiveLeakyIntegrateFire(**kw), {"preset": "proposed"})
    v1, w1, _ = _black_box_run(request.node.name + "_res", ResonatorALIF(period=25.0, gain=2.0, **kw),
                               {"preset": "proposed"})
    assert np.isfinite(v1).all() and np.isfinite(w1).all() and not np.allclose(v0, v1)


@pytest.mark.parametrize("rule", [{"preset": "proposed"}, {"preset": "eprop"}])
def test_plateau_neuron_without_feedback_is_the_standard_neuron(request, rule):
    from ml_genn.neurons import PlateauALIF
    kw = dict(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0)
    v0, w0, _ = _black_box_run(request.node.name + "_std", AdaptiveLeakyIntegrateFire(**kw), rule)
    v1, w1, _ = _black_box_run(request.node.name + "_pl", PlateauALIF(g=0.0, gain=1.0, **kw), rule)
    assert np.array_equal(v0, v1), np.abs(v0 - v1).max()
    assert np.array_equal(w0, w1), np.abs(w0 - w1).max()


def test_plateau_neuron_switches_and_sustains(request):
    from ml_genn.neurons import PlateauALIF
    kw = dict(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0, tau_adapt=300.0)
    v0, w0, _ = _black_box_run(request.node.name + "_std", AdaptiveLeakyIntegrateFire(**kw), {"preset": "proposed"})
    v1, w1, _ = _black_box_run(request.node.name + "_pl", PlateauALIF(g=0.08, gain=0.6, **kw), {"preset": "proposed"})
    assert np.isfinite(v1).all() and not np.allclose(v0, v1)


def test_factor_norm_from_dict_and_validation():
    assert hidden_rule_from_dict({"preset": "proposed", "factor_norm": True}).factor_norm == FactorNorm()
    r = hidden_rule_from_dict({"preset": "proposed", "factor_norm": {"pre": False, "floor": 0.01}})
    assert r.factor_norm == FactorNorm(pre=False, floor=0.01)
    with pytest.raises(ValueError):
        hidden_rule_from_dict({"preset": "eprop_plus_proposed", "factor_norm": True})
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    m = build_td_hidden_model(replace(PRESETS["proposed"], factor_norm=FactorNorm(td=False)), **kw)
    code = m["model"]["synapse_dynamics_code"]
    assert "const scalar FnTd = 1.0;" in code and "XiSq" in code and "PsiSq" in code and "ZSq" in code
    assert ("ZSq", "scalar") in m["model"]["pre_vars"] and "TdSq" not in m["post_var_vals"]
    assert "ZSq" not in build_td_hidden_model(PRESETS["proposed"], **kw)["model"]["pre_dynamics_code"]


def test_factor_norm_divides_the_update_by_each_factors_running_rms(request):
    """With the weights held fixed, the normalised rule's DeltaG grows by the plain rule's increment times
    FnTd * FnPost * FnPre * FnXi, each computed from the running mean squares the network keeps (TD term only)."""
    fn = FactorNorm(decay=0.999, floor=1e-3)
    steps, skip = 3000, 1500                  # bias corrections at consecutive steps agree to <1e-3 after ~1500

    def run(norm, name):
        rule = {"preset": "proposed", "fire_rate_gradient": False}
        if norm:
            rule["factor_norm"] = {"decay": fn.decay, "floor": fn.floor}
        compiled, inp, hid, pol, val = _compile(EPropCompiler, name, PolicyType.GENERIC, hidden_rule=rule)
        cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1,
                          num_epochs=1)
        rec = {"dg": [], "td": [], "psi": [], "z": [], "xi": []}
        with compiled:
            cb.on_epoch_begin(0); cb.on_batch_begin(0)
            compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
            sg = next(sg for c, sg in compiled.connection_populations.items()
                      if c.target() is hid and c.source() is inp and not c.is_feedback)
            for t in range(steps):
                if t % K == K - 1:
                    p = compiled.neuron_populations[pol]
                    p.vars["pre_PG"].view[:] = np.array([0.3, -0.7, 0.2, 0.2], np.float32)
                    p.push_var_to_device("pre_PG")
                    compiled.losses[val].set_var(compiled.neuron_populations[val], "reward",
                                                 1.0 if (t // K) % 2 == 0 else -1.0)
                if norm:                          # the running statistics this step's synapse update reads
                    for v, key in (("TdSq", "td"), ("PsiSq", "psi")):
                        sg.post_vars[v].pull_from_device(); rec[key].append(sg.post_vars[v].view.ravel().copy())
                    sg.pre_vars["ZSq"].pull_from_device(); rec["z"].append(sg.pre_vars["ZSq"].view.ravel().copy())
                compiled.step_time(cb)
                sg.vars["DeltaG"].pull_from_device()
                rec["dg"].append(sg.vars["DeltaG"].values.reshape(N_IN, N_HID).copy())
                if norm:                          # updated inside the synapse update, before use
                    sg.vars["XiSq"].pull_from_device()
                    rec["xi"].append(sg.vars["XiSq"].values.reshape(N_IN, N_HID).copy())
        return {k: np.array(v) for k, v in rec.items()}

    on, off = run(True, request.node.name + "_on"), run(False, request.node.name + "_off")
    inc_on, inc_off = np.diff(on["dg"], axis=0), np.diff(off["dg"], axis=0)       # increment of step t (t >= 1)
    tt = np.arange(1, steps)[:, None, None]
    bias = 1.0 - fn.decay ** (tt + 1.0)
    rms = lambda x: 1.0 / np.sqrt(x / bias + fn.floor ** 2)
    norm = (rms(on["td"][1:, None, :]) * rms(on["psi"][1:, None, :]) * rms(on["z"][1:, :, None])
            * rms(on["xi"][1:]))
    sel = slice(skip, None)
    assert np.abs(inc_off[sel]).max() > 0
    # relative to the largest increment: increments are differences of a float32 running sum
    err = np.abs(inc_on[sel] - norm[sel] * inc_off[sel]).max() / np.abs(inc_on[sel]).max()
    assert err < 2e-4
    # and the normalisation does something: the per-synapse gains differ by more than the tolerance
    assert norm[sel].max() / norm[sel].min() > 2.0


def test_boolean_units_between_hidden_layer_and_heads(request):
    """Fixed logic units (BooleanUnit) between the hidden layer and the heads: they fire, the connections into them
    stay fixed, the readout learns from their spikes, and the hidden layer still learns (from the broadcast TD error)."""
    from ml_genn.connectivity import Explicit
    from ml_genn.neurons import BooleanUnit
    rng = np.random.default_rng(0)
    w = lambda shape, mean, sd: (mean + sd * rng.standard_normal(shape)).astype(np.float32)
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        hid = Population(AdaptiveLeakyIntegrateFire(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0,
                                                    tau_adapt=300.0), N_HID)
        bools = Population(BooleanUnit(k=2, window=5, period=3, seed=0), N_HID)
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        Connection(inp, hid, Dense(w((N_IN, N_HID), 0.15, 0.05)))
        Connection(hid, hid, Dense(w((N_HID, N_HID), 0.0, 0.05)))
        pre = np.concatenate([rng.choice(N_HID, 2, replace=False) for _ in range(N_HID)])
        to_bool = Connection(hid, bools, Explicit(pre_ind=pre, post_ind=np.repeat(np.arange(N_HID), 2),
                                                  weight=np.tile([1.0, 2.0], N_HID)))
        Connection(bools, pol, Dense(w((N_HID, 4), 0.0, 0.5)))
        Connection(bools, val, Dense(w((N_HID, 1), 0.0, 0.5)))
        Connection(hid, pol, Dense(w((N_HID, 4), 0.0, 0.5)), feedback_name="policy_feedback")
        Connection(hid, val, Dense(w((N_HID, 1), 0.0, 0.5)), feedback_name="value_feedback")
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        Connection(hid, val, Dense(weight=1.0), feedback_name="tde_transport")
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=SGD(1e-2, beta1=0.9), c_reg=1e-4, batch_size=1, feedback_type="random",
        reward_decay=0.1 ** (1 / K), gamma=0.5 ** (1 / K), td_lambda=0.8 ** (1 / K), train_output_bias=False,
        reset_time_between_batches=False, entropy_coeff=0.0, entropy_coeff_decay=1.0, entropy_coeff_min=0.0,
        policy_heads={pol: PolicyType.GENERIC}, value_head=val, rng_seed=1234, backend=BACKEND,
        hidden_rule={"preset": "proposed"})
    compiled = compiler.compile(net, request.node.name)
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
        groups = {c: sg for c, sg in compiled.connection_populations.items() if not c.is_feedback}
        g0 = {}
        for c, sg in groups.items():
            sg.vars["g"].pull_from_device()
            g0[c] = sg.vars["g"].values.copy()
        bpop = compiled.neuron_populations[bools]
        fired = 0.0
        ppop = compiled.neuron_populations[pol]
        pg = np.array([0.3, -0.7, 0.2, 0.2], np.float32)               # as _run: a fixed policy-gradient pattern
        for t in range(200):
            if t % K == K - 1:
                compiled.losses[val].set_var(compiled.neuron_populations[val], "reward", 1.0)
                ppop.vars["pre_PG"].view[:] = pg; ppop.push_var_to_device("pre_PG")
            compiled.step_time(cb)
            bpop.vars["Cnt"].pull_from_device()
            fired += float(np.sum(bpop.vars["Cnt"].view == 3))      # a unit that just fired
        compiled.genn_model.custom_update("GradientLearn")         # one optimiser step on the accumulated updates
        assert fired > 0
        moved = {}
        for c, sg in groups.items():
            sg.vars["g"].pull_from_device()
            moved[c] = float(np.abs(sg.vars["g"].values - g0[c]).max())
        assert moved[to_bool] == 0.0                                  # static logic inputs
        readout = [c for c in groups if c.source() is bools]
        hidden = [c for c in groups if c.target() is hid]
        assert all(moved[c] > 0 for c in readout) and any(moved[c] > 0 for c in hidden), moved


def test_external_td_and_spike_counts(request):
    """external_td: the value head's E is the training loop's ExtTd and reaches the hidden neurons' TdE; count_spikes:
    hidden neurons count their spikes in SpkCount."""
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "proposed"}, external_td=True, count_spikes=True)
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    vpop, hpop = compiled.neuron_populations[val], compiled.neuron_populations[hid]
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
        spikes = 0.0
        for t in range(60):
            compiled.step_time(cb)
            hpop.vars["RefracTime"].pull_from_device()
            spikes += float(np.sum(hpop.vars["RefracTime"].view > 2.0))   # set to tau_refrac (3) on a spike
        hpop.vars["SpkCount"].pull_from_device()
        assert hpop.vars["SpkCount"].view.sum() == spikes > 0
        vpop.vars["ExtTd"].view[:] = 0.37; vpop.vars["ExtTd"].push_to_device()
        compiled.step_time(cb)
        vpop.vars["E"].pull_from_device()
        assert float(np.asarray(vpop.vars["E"].view).ravel()[0]) == pytest.approx(0.37)
        compiled.step_time(cb)
        hpop.vars["TdE"].pull_from_device()
        assert np.allclose(hpop.vars["TdE"].view, 0.37, atol=1e-6)


def test_train_readout_value_only(request):
    """train_readout "value": the value head's readout learns, the policy readout keeps its initial weights (an
    external actor), and the hidden layer still learns from the value head's TD error."""
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "proposed"}, train_readout="value")
    g0 = {}
    probe_moved = {}

    def probe(c, when):
        for conn, sg in c.connection_populations.items():
            if conn.is_feedback:
                continue
            sg.vars["g"].pull_from_device()
            if when == "start":
                g0[conn] = sg.vars["g"].values.copy()
            else:
                probe_moved[conn.target()] = max(probe_moved.get(conn.target(), 0.0),
                                                 float(np.abs(sg.vars["g"].values - g0[conn]).max()))

    _run(compiled, inp, pol, val, probe=probe)
    assert probe_moved[pol] == 0.0
    assert probe_moved[val] > 0 and probe_moved[hid] > 0, probe_moved


@pytest.mark.parametrize("trace_norm", [False, True])
def test_diagnose_parts_splits_the_combined_trace_into_drift_and_gradient(request, trace_norm):
    """diagnose_parts: the drift-part and gradient-part traces add up to the learning trace exactly, and AccP / AccGp
    accumulate delta times each of them."""
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "proposed", "diagnose_parts": True,
                                                         "trace_norm": trace_norm})
    got = {}

    def probe(c, when):
        if when != "end":
            return
        for conn, sg in c.connection_populations.items():
            if conn.target() is hid and not conn.is_feedback:
                for v in ("RLNoiseTrace", "PartPtrace", "PartGtrace", "AccP", "AccGp"):
                    sg.vars[v].pull_from_device()
                    got.setdefault(v, []).append(sg.vars[v].values.copy())

    _run(compiled, inp, pol, val, probe=probe)
    cat = {k: np.concatenate([x.ravel() for x in v]) for k, v in got.items()}
    assert np.abs(cat["RLNoiseTrace"]).max() > 0
    assert np.allclose(cat["PartPtrace"] + cat["PartGtrace"], cat["RLNoiseTrace"], rtol=1e-4, atol=1e-6)
    assert np.abs(cat["AccP"]).max() > 0 and np.abs(cat["AccGp"]).max() > 0


def test_route_term_in_the_synapse_rule():
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    model = build_td_hidden_model(replace(PRESETS["proposed"], route=0.5), **kw)["model"]
    syn = model["synapse_dynamics_code"]
    assert "0.5 * RtW_post * reward * RLRouteTrace" in syn[syn.index("DeltaG +="):]
    assert "RLRouteTrace = Lambda * RLRouteTrace + Psi * RtRoute_post * ZFilter;" in syn
    assert "RLRouteTrace" in {v[0] for v in model["vars"]}
    off = build_td_hidden_model(PRESETS["proposed"], **kw)["model"]["synapse_dynamics_code"]
    assert "RLRouteTrace" not in off and "RtW_post" not in off
    for bad in (dict(route=-1.0), dict(route_stats_rate=0.0), dict(route_in_decay=1.0)):
        with pytest.raises(ValueError):
            replace(PRESETS["proposed"], **bad)


def test_route_links_learn_sensitivities_and_route_credit(request):
    """Route links between hidden neurons (is_route, start at 0): they learn reward-free (non-zero, finite), the
    neurons receive a routed signal and build trust in it, and the network trains."""
    from ml_genn.connectivity import Explicit
    net, inp, hid, pol, val = _network()
    pre = np.concatenate([np.roll(np.arange(N_HID), s) for s in (1, 2)]); post = np.tile(np.arange(N_HID), 2)
    with net:
        c = Connection(hid, hid, Explicit(pre, post, 0.0), name="routelink")
        c.is_route = True
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            net_tuple=(net, inp, hid, pol, val),
                                            hidden_rule={"preset": "proposed", "route": 1.0, "route_eta": 1e-2,
                                                         "route_prior": 50.0, "route_stats_rate": 1e-2})
    got = {}

    def probe(cn, stage):
        for conn, p in cn.connection_populations.items():
            if getattr(conn, "is_route", False):
                p.vars["g"].pull_from_device(); got[stage] = np.array(p.vars["g"].values, copy=True)
        q = cn.neuron_populations[hid]
        for v in ("RtW", "RtRoute", "RtScSq"):
            q.vars[v].pull_from_device(); got[(stage, v)] = np.array(q.vars[v].view, copy=True)

    h = _run(compiled, inp, pol, val, steps=300, probe=probe)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])
    assert np.all(got["start"] == 0.0) and np.any(got["end"] != 0.0) and np.all(np.isfinite(got["end"]))
    assert np.any(got[("end", "RtScSq")] > 0) and np.all(np.isfinite(got[("end", "RtW")]))
    assert np.any(got[("end", "RtRoute")] != 0.0) and np.any(got[("end", "RtW")] > 0.0)
    net2, inp2, hid2, pol2, val2 = _network()
    with net2:
        c2 = Connection(hid2, hid2, Explicit(pre, post, 0.0), name="routelink")
        c2.is_route = True
    with pytest.raises(ValueError):                      # route links need hidden_rule.route != 0
        _compile(EPropCompiler, request.node.name + "x", PolicyType.GENERIC, net_tuple=(net2, inp2, hid2, pol2, val2),
                 hidden_rule={"preset": "proposed"})


def test_pool_noise_trace_records_the_pool_noise():
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    model = build_td_hidden_model(replace(PRESETS["proposed"], pool_noise=True), **kw)["model"]
    code = model["pre_spike_syn_code"]
    assert "const scalar epsT = SynSig * PoolNoise_post;" in code and "NoiseTrace += epsT;" in code
    assert "addToPost(g + eps);" in code                      # the injected noise stays the neuron's own
    off = build_td_hidden_model(PRESETS["proposed"], **kw)["model"]["pre_spike_syn_code"]
    assert "PoolNoise" not in off and "NoiseTrace += eps;" in off
    with pytest.raises(ValueError):
        replace(PRESETS["proposed"], pool_noise=True, noise_proxy=True)


def test_pool_relay_delivers_the_pool_mean_noise_and_pool_bias_shifts_input(request):
    from ml_genn.connectivity import Explicit
    net, inp, hid, pol, val = _network()
    pools = np.arange(N_HID) % 3
    size = np.bincount(pools).astype(float)
    pre = np.concatenate([np.repeat(np.nonzero(pools == k)[0], size[k].astype(int)) for k in range(3)])
    post = np.concatenate([np.tile(np.nonzero(pools == k)[0], size[k].astype(int)) for k in range(3)])
    with net:
        c = Connection(hid, hid, Explicit(pre, post, 1.0 / size[pools[post]]), name="pool_relay")
        c.is_pool = True
    hid.pool_bias = True
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            net_tuple=(net, inp, hid, pol, val),
                                            hidden_rule={"preset": "proposed", "pool_noise": True})
    got = {}

    def probe(cn, stage):
        q = cn.neuron_populations[hid]
        if stage == "start":
            q.vars["PoolBias"].view[:] = 0.05; q.vars["PoolBias"].push_to_device()
        for v in ("PoolNoise", "Noise1", "PoolBias"):
            q.vars[v].pull_from_device(); got[(stage, v)] = np.array(q.vars[v].view, copy=True).ravel()

    h = _run(compiled, inp, pol, val, steps=200, probe=probe)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])
    pn = got[("end", "PoolNoise")]
    assert np.any(pn != 0.0)
    for k in range(3):                                        # one value per pool (the members' mean noise sample)
        assert np.allclose(pn[pools == k], pn[pools == k][0], atol=1e-5)
    assert np.allclose(got[("end", "PoolBias")], 0.05)
    net2, inp2, hid2, pol2, val2 = _network()
    with net2:
        c2 = Connection(hid2, hid2, Explicit(pre, post, 1.0 / size[pools[post]]), name="pool_relay")
        c2.is_pool = True
    with pytest.raises(ValueError):                           # pool relays need hidden_rule.pool_noise
        _compile(EPropCompiler, request.node.name + "x", PolicyType.GENERIC, net_tuple=(net2, inp2, hid2, pol2, val2),
                 hidden_rule={"preset": "proposed"})


def test_route_activity_gate_in_the_synapse_rule():
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    model = build_td_hidden_model(replace(PRESETS["proposed"], route=1.0, route_gate="activity"), **kw)["model"]
    syn = model["synapse_dynamics_code"]
    assert "RLRouteTrace = Lambda * RLRouteTrace + RtGate_post * RtRoute_post * ZFilter;" in syn
    for bad in (dict(route_gate="spike"), dict(route_gate_decay=1.0), dict(route_trust="fixed"),
                dict(route_msg_own=False, route_recursive=False)):
        with pytest.raises(ValueError):
            replace(PRESETS["proposed"], **bad)


def test_route_headless_generalised_eprop(request):
    """Pooled motor credit routed back: a 'motor' population with pool relays (pool_noise) sends its pool's noise along
    route links into the hidden population, which relays only (route_msg_own False) with the activity gate and the
    scale trust. The hidden neurons receive a routed signal, gate it by their recent spikes, and the network trains."""
    from ml_genn.connectivity import Explicit
    net, inp, hid, pol, val = _network()
    with net:
        mot = Population(hid.neuron, N_HID)
        Connection(hid, mot, Dense(weight=0.1), name="hid_mot")
        Connection(mot, pol, Dense(weight=0.1), name="mot_pol")
        pools = np.arange(N_HID) % 3; size = np.bincount(pools).astype(float)
        pre = np.concatenate([np.repeat(np.nonzero(pools == k)[0], size[k].astype(int)) for k in range(3)])
        post = np.concatenate([np.tile(np.nonzero(pools == k)[0], size[k].astype(int)) for k in range(3)])
        pr = Connection(mot, mot, Explicit(pre, post, 1.0 / size[pools[post]]), name="pool_relay")
        pr.is_pool = True
        rl = Connection(mot, hid, Explicit(np.repeat(np.arange(N_HID), N_HID), np.tile(np.arange(N_HID), N_HID), 0.0),
                        name="routelink")
        rl.is_route = True
    rule = {"preset": "proposed", "route": 1.0, "route_eta": 1e-2, "route_stats_rate": 1e-2,
            "route_link_signal": "spike", "route_msg_own": False, "route_gate": "activity", "route_trust": "scale"}
    motor_rule = dict(rule, pool_noise=True)
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            net_tuple=(net, inp, hid, pol, val), hidden_rule=rule,
                                            population_rules={mot: motor_rule})
    got = {}

    def probe(cn, stage):
        for p_, name in ((hid, "hid"), (mot, "mot")):
            q = cn.neuron_populations[p_]
            for v in ("RtRoute", "RtGate", "RtMsg", "RtW", "PoolNoise") if name == "mot" else ("RtRoute", "RtGate", "RtMsg", "RtW"):
                if v in q.vars:
                    q.vars[v].pull_from_device(); got[(stage, name, v)] = np.array(q.vars[v].view, copy=True).ravel()
        for conn, p in cn.connection_populations.items():
            if getattr(conn, "is_route", False):
                p.vars["g"].pull_from_device(); got[(stage, "g")] = np.array(p.vars["g"].values, copy=True)

    h = _run(compiled, inp, pol, val, steps=300, probe=probe)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])
    assert np.any(got[("end", "g")] != 0.0) and np.all(np.isfinite(got[("end", "g")]))
    gate = got[("end", "hid", "RtGate")]
    assert np.all((gate >= 0.0) & (gate <= 1.0))
    assert np.any(got[("end", "hid", "RtRoute")] != 0.0)
    w = got[("end", "hid", "RtW")]
    assert np.all(np.isfinite(w)) and np.all(w >= 0.0)
    m = got[("end", "mot", "RtMsg")]                         # the motor neurons send their pool's noise (shared per pool)
    for k in range(3):
        assert np.allclose(m[pools == k], m[pools == k][0], atol=1e-5)


@pytest.mark.parametrize("extra", ["intrinsic_plasticity", "shadow", "soma_noise"])
def test_pool_bias_with_other_membrane_edits(request, extra):
    """The pool bias joins the input of the membrane integration line whatever other features edited it (intrinsic
    plasticity rewrote the line and broke the earlier exact-text match); the shadow integrates it too."""
    from ml_genn.connectivity import Explicit
    net, inp, hid, pol, val = _network()
    pools = np.arange(N_HID) % 3
    size = np.bincount(pools).astype(float)
    pre = np.concatenate([np.repeat(np.nonzero(pools == k)[0], size[k].astype(int)) for k in range(3)])
    post = np.concatenate([np.tile(np.nonzero(pools == k)[0], size[k].astype(int)) for k in range(3)])
    with net:
        c = Connection(hid, hid, Explicit(pre, post, 1.0 / size[pools[post]]), name="pool_relay")
        c.is_pool = True
    hid.pool_bias = True
    rule = {"preset": "proposed", "pool_noise": True}
    kw = {}
    if extra == "intrinsic_plasticity":
        kw["intrinsic_plasticity"] = {"eta": 1e-2, "psi_target": 0.4, "decay": 0.9, "max_bias": 0.5}
    elif extra == "shadow":
        rule["gradient_gate"] = "shadow"
    else:
        rule.update(noise_site="soma")
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            net_tuple=(net, inp, hid, pol, val), hidden_rule=rule, **kw)
    got = {}

    def probe(cn, stage):
        q = cn.neuron_populations[hid]
        if stage == "start":
            q.vars["PoolBias"].view[:] = 0.2; q.vars["PoolBias"].push_to_device()
        q.vars["V"].pull_from_device(); got[stage] = np.array(q.vars["V"].view, copy=True)

    h = _run(compiled, inp, pol, val, steps=50, probe=probe)
    assert np.all(np.isfinite(h)) and np.all(np.isfinite(got["end"]))


def test_center_gradient_uses_the_centred_td_error_with_the_trace(request):
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    model = build_td_hidden_model(replace(PRESETS["proposed"], center_gradient=True), **kw)["model"]
    syn = model["synapse_dynamics_code"]
    assert "(reward - TdMean) * RLNoiseGtrace" in syn
    code = " ".join(v for v in model.values() if isinstance(v, str))
    assert "TdMean = " in code                              # the running mean is updated (postsynaptic dynamics)
    off = build_td_hidden_model(PRESETS["proposed"], **kw)["model"]["synapse_dynamics_code"]
    assert "RLNoiseGtrace" not in off                         # plain proposed: one combined trace, no separate G and "(reward - TdMean) * RLNoiseGtrace" not in off
    from ml_genn.compilers.eprop.variants import Estimator
    for bad in (dict(gradient=0.0), dict(estimator=Estimator.EXACT, drift=0.0)):
        with pytest.raises(ValueError):
            replace(PRESETS["proposed"], center_gradient=True, **bad)
    compiled, inp, hid, pol, val = _compile(EPropCompiler, request.node.name, PolicyType.GENERIC,
                                            hidden_rule={"preset": "proposed", "center_gradient": True})
    h = _run(compiled, inp, pol, val, steps=100)
    assert np.all(np.isfinite(h)) and np.any(h[-1] != h[0])


def test_random_walk_control_code():
    """random_walk: a reward-free update with the noise-credited terms' structure (ZFilter * normXi), alone."""
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    rule = replace(PRESETS["proposed"], drift=0.0, gradient=0.0, center_drift=False, center_gradient=False,
                   local=None, random_walk=1.0)
    code = build_td_hidden_model(rule, **kw)["model"]["synapse_dynamics_code"]
    assert "+ 1.0 * ZFilter * normXi" in code and "const scalar normXi" in code
    assert "reward" not in code.split("DeltaG += ")[1].split(";")[0]


def test_log_syn_sigma_is_the_log_of_the_weight_noise():
    """SynSig = exp(log_syn_sigma) (no offset); default -5. Per synapse, LogSynSig is a deviation from the base
    LogSigBase that starts at 0, so synapses added later (rewiring sets new synapses' variables to 0) get the base."""
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    assert PRESETS["proposed"].log_syn_sigma == -5.0
    per = build_td_hidden_model(replace(PRESETS["proposed"], log_syn_sigma=-3.0), **kw)
    assert "SynSig = exp(LogSigBase + LogSynSig);" in per["model"]["pre_spike_syn_code"]
    assert per["param_vals"]["LogSigBase"] == -3.0 and per["var_vals"]["LogSynSig"] == 0.0
    const = build_td_hidden_model(replace(PRESETS["proposed"], log_syn_sigma=-3.0, const_syn_sigma=True), **kw)
    assert "const scalar SynSig = exp(LogSynSig);" in const["model"]["pre_spike_syn_code"]
    assert const["param_vals"]["LogSynSig"] == -3.0
    for m in (per, const):
        assert "- 5" not in m["model"]["pre_spike_syn_code"]


def test_backprop_from_links_code():
    """backprop_source "links": the backward signal comes from the back links (ISynBack), the synapse sends nothing
    back through its weight, no noise is needed, and the term has the activity form (centred TD error)."""
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    rule = replace(PRESETS["eprop"], backprop=1.0, backprop_source="links", center_drift=True)
    m = build_td_hidden_model(rule, send_back=True, **kw)
    code = m["model"]["synapse_dynamics_code"]
    assert "RLBackTrace = Lambda * RLBackTrace + eFiltered * Back_post;" in code
    assert "- 1.0 * (reward - TdMean) * RLBackTrace" in code
    assert "addToPre" not in code
    with pytest.raises(ValueError):
        replace(PRESETS["eprop"], backprop=1.0, backprop_source="nope")


def test_spike_cost_is_a_constant_per_spike_penalty_in_the_local_reward():
    """local.spike_cost: r_i -= w * (z - zbar) in LocR, no rate target; works without decorr (own ZDec state)."""
    from ml_genn.compilers.eprop.variants import LocalObjectives, LocalRoute
    kw = dict(c_reg=1e-4, alpha=0.9, rho=0.99, f_target=0.01, alpha_fav=0.998, v_thresh=0.61, td_lambda=0.99)
    loc = LocalObjectives(route=LocalRoute.GRADIENT_INSTANT, dv=0.0, vreg=0.0, rate=0.0, spike_cost=0.5)
    model = build_td_hidden_model(replace(PRESETS["drift_only"], local=loc), **kw)["model"]
    post = model["post_dynamics_code"]
    assert {"ZDec", "ZDecMean", "LocR"} <= {v[0] for v in model["post_vars"]}
    assert "ZDec = 1.0;" in model["post_spike_code"]
    locr = post[post.index("LocR = "):].split(";")[0]
    assert "- 0.5 * (ZDec - ZDecMean)" in locr and "FTarget" not in locr
    assert post.index("LocR = ") < post.index("ZDecMean = ") < post.index("ZDec = 0.0;")
    with pytest.raises(ValueError):
        build_td_hidden_model(replace(PRESETS["drift_only"], local=LocalObjectives(
            route=LocalRoute.WHOLE_TRACE, dv=0.0, vreg=0.0, rate=0.0, spike_cost=0.5)), **kw)


@pytest.mark.parametrize("random", [False, True])
def test_relevance_rewire_moves_one_outgoing_synapse_per_row(request, random):
    """rule.relevance_rewire with P 1: every presynaptic row of the hidden recurrent (sparse) connection drops one
    target and gains one it did not reach: row lengths are unchanged, no duplicates, the new weights are finite."""
    net = Network(default_params)
    with net:
        inp = Population(PoissonInput(), N_IN)
        hid = Population(AdaptiveLeakyIntegrateFire(v_thresh=0.61, tau_mem=10.0, tau_refrac=3.0,
                                                    tau_adapt=300.0), N_HID)
        pol = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 4)
        val = Population(LeakyIntegrate(tau_mem=10.0, bias=0.0, readout="var"), 1)
        Connection(inp, hid, FixedProbability(0.5, Normal(mean=0.15, sd=0.05)))
        Connection(hid, hid, FixedProbability(0.3, Normal(mean=0.0, sd=0.05)))
        Connection(hid, pol, Dense(Normal(mean=0.0, sd=0.5)))
        Connection(hid, val, Dense(Normal(mean=0.0, sd=0.5)))
        Connection(hid, pol, Dense(Normal(mean=0.0, sd=0.5)), feedback_name="policy_feedback")
        Connection(hid, val, Dense(Normal(mean=0.0, sd=0.5)), feedback_name="value_feedback")
        Connection(pol, val, Dense(weight=1.0), feedback_name="tde_transport")
        Connection(hid, val, Dense(weight=1.0), feedback_name="tde_transport")
    gamma, lam = 0.5 ** (1 / K), 0.8 ** (1 / K)
    compiler = EPropCompiler(
        example_timesteps=1, losses={pol: "mean_square_error", val: "mean_square_error"},
        optimiser=AdaBelief(1e-3, beta1=0.99, beta2=0.99999), c_reg=1e-4, batch_size=1,
        feedback_type="random", reward_decay=0.1 ** (1 / K), gamma=gamma, td_lambda=lam,
        train_output_bias=False, reset_time_between_batches=False,
        entropy_coeff=0.0, entropy_coeff_decay=1.0, entropy_coeff_min=0.0,
        policy_heads={pol: PolicyType.GENERIC}, value_head=val, rng_seed=1234, backend=BACKEND,
        hidden_rule={"preset": "proposed", "relevance_pivot": True, "relevance_rewire": True,
                     "relevance_rewire_p": 1.0, "relevance_rewire_random": random})
    compiled = compiler.compile(net, request.node.name)
    cb = CallbackList([*set(compiled.base_train_callbacks)], compiled_network=compiled, num_batches=1, num_epochs=1)
    with compiled:
        cb.on_epoch_begin(0); cb.on_batch_begin(0)
        compiled.set_input({inp: np.linspace(0.2, 0.8, N_IN).astype(np.float32)})
        for t in range(30):
            compiled.step_time(cb)
        sg = [s for c, s in compiled.connection_populations.items()
              if c.source() is hid and c.target() is hid and not c.is_feedback][0]

        def pairs():
            sg.pull_connectivity_from_device()
            return list(zip(np.asarray(sg.get_sparse_pre_inds()).tolist(), np.asarray(sg.get_sparse_post_inds()).tolist()))
        before = pairs()
        compiled.genn_model.custom_update("RelRewire")
        after = pairs()
        assert len(after) == len(before) and len(set(after)) == len(after)
        row = lambda ps: np.bincount([i for i, _ in ps], minlength=N_HID)
        assert np.array_equal(row(after), row(before))
        new, gone = set(after) - set(before), set(before) - set(after)
        rows_full = sum(1 for n in row(before) if 0 < n < N_HID - 1)
        assert len(new) == len(gone) >= rows_full // 2
        sg.vars["g"].pull_from_device()
        assert np.isfinite(np.asarray(sg.vars["g"].values)).all()
