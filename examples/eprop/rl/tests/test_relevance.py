"""Learned credit relevance gate (hidden_rule.relevance): RelGate_post multiplies where the chosen TD-credited terms
enter their traces; with the gate at 1 every trace entry equals the ungated rule's; local objectives are never gated.
Toy evidence (scratchpad gate_variance.py / gate_needs.py, 2026-12-05): x0.16-0.24 trials for G, gradient statistic +
placebo on Noise1 with per-neuron second moments is enough."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rl.agent import network as SN  # noqa: E402
from ml_genn.compilers.eprop_compiler import default_params  # noqa: E402


def _rule(d):
    from ml_genn.compilers.eprop.variants import hidden_rule_from_dict
    return hidden_rule_from_dict(d)


def _code(cfg):
    from ml_genn.compilers.eprop.hidden_rule import build_td_hidden_model
    kw = build_td_hidden_model(cfg, c_reg=0.0, alpha=0.9, rho=0.97, f_target=0.01, alpha_fav=0.999, v_thresh=1.0,
                               td_lambda=0.99)
    return kw, "\n".join(v for v in kw["model"].values() if isinstance(v, str))


# the user's current delayed-cue rule (drift 1, gradient 0, contrast through the G trace, slow noise residual)
CUE = {"preset": "proposed", "drift": 1.0, "gradient": 0.0, "center_drift": False, "log_syn_sigma": -5,
       "noise_adapt_tau": 300, "local": {"route": "GRADIENT_INSTANT", "dv": 0.0, "vreg": 0.1, "rate": 0.0,
                                         "decorr": 0.0, "spike_cost": 0.1, "contrast": 1.0,
                                         "contrast_route": "GRADIENT_TRACE"}}


def _entry(code, trace):
    """The right-hand side of `trace = Lambda * trace + <entry>;`."""
    m = re.search(rf"{trace} = Lambda \* {trace} \+ (.*?);", code)
    assert m, f"{trace} entry not found"
    return m.group(1)


def _eval(expr, gate):
    env = {"Psi": 0.37, "PsiBar": 0.21, "PsiS": 0.3, "PsiBarS": 0.2, "ZFilter": 1.7, "normXi": -2.3, "latchN": 0.4,
           "normXiR": 0.9, "Beta_post": 0.1, "epsA": 0.5, "RelGate_post": gate}
    return eval(expr, {}, env)


def test_off_by_default():
    _, code = _code(_rule({"preset": "proposed", "gradient": 0.1}))
    assert "RelGate" not in code
    assert not _rule({"preset": "proposed"}).relevance


def test_combined_gradient_gated_and_equal_at_one():
    base = _code(_rule({"preset": "proposed", "drift": 0.5, "gradient": 0.1}))[1]
    kw, gated = _code(_rule({"preset": "proposed", "drift": 0.5, "gradient": 0.1, "relevance": True}))
    e0, e1 = _entry(base, "RLNoiseTrace"), _entry(gated, "RLNoiseTrace")
    assert "RelGate_post" in e1 and kw["post_neuron_var_refs"]["RelGate_post"] == "RelGate"
    assert np.isclose(_eval(e1, 1.0), _eval(e0, 1.0))
    # gate 0: only the drift part is left
    drift_only = _code(_rule({"preset": "proposed", "drift": 0.5, "gradient": 0.0}))[1]
    assert np.isclose(_eval(e1, 0.0), _eval(_entry(drift_only, "RLNoiseTrace"), 1.0))


def test_combined_drift_gated():
    base = _code(_rule({"preset": "proposed", "drift": 0.5, "gradient": 0.1}))[1]
    _, gated = _code(_rule({"preset": "proposed", "drift": 0.5, "gradient": 0.1, "relevance": True,
                            "relevance_terms": ["drift", "gradient"]}))
    e0, e1 = _entry(base, "RLNoiseTrace"), _entry(gated, "RLNoiseTrace")
    assert np.isclose(_eval(e1, 1.0), _eval(e0, 1.0))
    assert np.isclose(_eval(e1, 0.3), 0.3 * _eval(e0, 1.0))


def test_split_drift_gated_contrast_not():
    """The delayed-cue rule: the drift's P trace (and its slow residual) gated, the contrast's G trace never."""
    cfg = _rule({**CUE, "relevance": True, "relevance_terms": ["drift"]})
    _, gated = _code(cfg)
    _, base = _code(_rule(CUE))
    for t in ("RLNoisePtrace", "RLNoisePRtrace"):
        assert "RelGate_post" in _entry(gated, t)
        assert _entry(gated, t) == _entry(base, t) + " * RelGate_post"
    assert "RelGate_post" not in _entry(gated, "RLNoiseGtrace")


def test_gradient_gate_is_a_no_op_without_gradient():
    """relevance_terms gradient with gradient 0 (the delayed-cue rule): nothing is gated, no gate reference."""
    kw, code = _code(_rule({**CUE, "relevance": True}))
    assert "RelGate" not in code and "RelGate_post" not in kw["post_neuron_var_refs"]


def test_guards():
    with pytest.raises(ValueError, match="relevance_terms"):
        _rule({"preset": "proposed", "relevance": True, "relevance_terms": ["contrast"]})
    with pytest.raises(ValueError, match="WEIGHT_SHARED"):
        _rule({"preset": "eprop", "relevance": True})
    with pytest.raises(NotImplementedError, match="GRADIENT_TRACE"):   # G trace shared with a local objective
        _code(_rule({**CUE, "gradient": 0.1, "relevance": True}))


HP = dict(hid_e=6, hid_i=4, fan_in=50, ei_layers=1, explicit_feedback=True, node_sigma=1e-2, toroidal="exact")


def _build(**over):
    return SN.build_network(SN.spec_from_hparams({**HP, **over}, (20, 20, 3), 4), default_params)


def test_network_builds_twin_placebo_connections():
    b = _build(network={"relevance": {"sources": ["L1_E"], "k": 8, "targets": ["policy_field"]}})
    rel = [c for c in b.network.connections if getattr(c, "is_relevance", False)]
    plc = [c for c in b.network.connections if getattr(c, "is_relevance_placebo", False)]
    assert len(rel) == len(plc) >= 1
    for c, p in zip(rel, plc):
        assert c.source() is p.source() and c.target() is p.target()
        assert np.array_equal(c.connectivity.pre_ind, p.connectivity.pre_ind)
        assert np.array_equal(c.connectivity.post_ind, p.connectivity.post_ind)
        assert b.labels[c.target()] == "policy_field" and b.labels[c.source()] == "L1_E"
    with pytest.raises(KeyError):
        _build(network={"relevance": {"bogus": 1}})
    everyone = _build(network={"relevance": {}})     # default: every hidden population into every hidden ALIF one
    targets = {c.target() for c in everyone.network.connections if getattr(c, "is_relevance", False)}
    assert len(targets) > 1


def test_relevance_signal_option():
    assert _rule({"preset": "proposed", "drift": 0.5, "gradient": 0.1, "relevance": True,
                  "relevance_signal": "spike"}).relevance_signal == "spike"
    with pytest.raises(ValueError):
        _rule({"preset": "proposed", "drift": 0.5, "gradient": 0.1, "relevance": True, "relevance_signal": "rate"})
