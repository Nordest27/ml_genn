"""Learned mean Jacobian (hidden_rule.jacobian; 2026-12-10, user): K channels (one per motor pool) propagated through
weightless dense shadows of the forward connections (Delta_kj Jac_c(k) back every step), the motor pools as the source
(unit vector of their pool), hidden credit PG = sum_c ISynJ_c ISynAct_c (the pools' action scores, weight 1).
Toy evidence: toys/deep_jacobian_toy.py, toys/learn_jacobian_toy.py (online vec arm)."""
import sys
from math import erfc, sqrt
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _rule(d):
    from ml_genn.compilers.eprop.variants import hidden_rule_from_dict
    return hidden_rule_from_dict(d)


BASE = {"preset": "proposed", "drift": 0.0, "gradient": 0.0, "local": None, "eprop": 1.0, "noise_site": "soma",
        "jacobian": 4}


class _M:
    def __init__(self, vars_=("BernNz", "PG", "RefracTime")):
        self.code, self.reset, self.pre, self.vars, self.inputs = "", "", "", {v: 0.0 for v in vars_}, []

    def has_var(self, n): return n in self.vars
    def add_var(self, n, t, v): self.vars[n] = v
    def add_additional_input_var(self, n, t, v): self.inputs.append(n)
    def append_sim_code(self, c): self.code += c
    def prepend_sim_code(self, c): self.pre += c
    def append_reset_code(self, c): self.reset += c


def test_validation():
    _rule(BASE)
    _rule({**BASE, "jacobian_source": True, "eprop": 0.0})
    for bad in ({**BASE, "noise_site": "synapse"}, {**BASE, "eprop": 0.0}, {**BASE, "jacobian": -1},
                {**BASE, "jacobian": 0, "jacobian_source": True}, {**BASE, "jacobian_decay": 1.0}):
        with pytest.raises(ValueError):
            _rule(bad)


def test_hidden_neuron_code():
    from ml_genn.compilers.eprop.neuron_logic import add_jacobian
    m = _M()
    add_jacobian(m, 4, 0.999, source=False)
    assert all(f"Jac{c}" in m.vars for c in range(4)) and {"JacM", "JacSig", "JacZ"} <= set(m.vars)
    assert all(f"ISynJ{c}" in m.inputs and f"ISynAct{c}" in m.inputs for c in range(4))
    assert "PG = ISynJ0 * ISynAct0 + ISynJ1 * ISynAct1 + ISynJ2 * ISynAct2 + ISynJ3 * ISynAct3;" in m.code
    assert "Jac2 = 0.999 * Jac2 + " in m.code and "-1e9" in m.code        # refractory: no flip possible
    assert "JacZ = 0.0;" in m.pre and "JacZ = 1.0;" in m.reset


def test_source_neuron_code():
    from ml_genn.compilers.eprop.neuron_logic import add_jacobian
    m = _M()
    add_jacobian(m, 4, 0.999, source=True)
    assert "JacPool" in m.vars and not m.inputs and "PG =" not in m.code
    assert "Jac3 = (fabs(JacPool - 3.0) < 0.5) ? 1.0 : 0.0;" in m.code


def test_needs_bernoulli_margin():
    from ml_genn.compilers.eprop.neuron_logic import add_jacobian
    with pytest.raises(RuntimeError):
        add_jacobian(_M(vars_=("PG",)), 2, 0.999, source=False)


def _phi(x):
    return 0.5 * erfc(-x / sqrt(2.0))


@pytest.mark.parametrize("margin,g,z", [(-0.3, 0.5, 0.0), (-0.3, 0.5, 1.0), (0.2, -0.4, 1.0), (-2.0, 0.1, 0.0)])
def test_shadow_flip_effect(margin, g, z):
    """the shadow's Delta (as generated) equals P(fire | z_j = 1) - P(fire | z_j = 0) with the margin minus j's part"""
    sig = 0.7
    jr = 0.70710678 / sig
    jd = 0.5 * erfc(-(margin + g * (1.0 - z)) * jr) - 0.5 * erfc(-(margin - g * z) * jr)
    base = margin - g * z                      # the margin without j's input
    assert abs(jd - (_phi((base + g) / sig) - _phi(base / sig))) < 1e-6
