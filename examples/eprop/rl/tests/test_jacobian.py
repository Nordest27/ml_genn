"""Learned sparse feedback = the mean Jacobian (hidden_rule.jacobian; 2026-12-10, user): r random links per hidden
neuron from the outputs (jacobian_source), weights B learned by NLMS on the one scalar propagated over every forward
synapse (Back_j = sum_k Delta_kj C_k, C = B L), hidden credit PG = Back (or C).
Toy evidence: toys/learn_jacobian_toy.py (fbl), toys/learn_sketch_toy.py (fbl{r})."""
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
    _rule({**BASE, "jacobian": 0, "jacobian_source": True, "eprop": 0.0})
    _rule({**BASE, "jacobian_credit": "c"})
    for bad in ({**BASE, "noise_site": "synapse"}, {**BASE, "eprop": 0.0}, {**BASE, "jacobian": -1},
                {**BASE, "jacobian_source": True}, {**BASE, "jacobian_eta": -1.0}, {**BASE, "jacobian_credit": "x"},
                {**BASE, "jacobian": 0, "jacobian_source": True, "noise_site": "synapse"},
                {**BASE, "jacobian_source_signal": "x"}, {**BASE, "jacobian_source_decay": 1.0}):
        with pytest.raises(ValueError):
            _rule(bad)


def test_hidden_neuron_code():
    from ml_genn.compilers.eprop.neuron_logic import add_jacobian
    m = _M()
    add_jacobian(m, source=False)
    assert {"JacM", "JacSig", "JacZ", "JacC", "JacCPrev", "JacBack", "JacNL", "JacNLPrev"} <= set(m.vars)
    assert m.inputs == ["ISynJ", "ISynC", "ISynNL"]
    code = m.code.split("\n")
    # the previous C / NL are saved before the new ones arrive (the NLMS compares Back with the C of the same L)
    assert code.index("JacCPrev = JacC;") < code.index("JacC = ISynC;")
    assert code.index("JacNLPrev = JacNL;") < code.index("JacNL = ISynNL;")
    assert code[-1] == "PG = JacBack;" and "-1e9" in m.code        # refractory: no flip possible
    assert "JacZ = 0.0;" in m.pre and "JacZ = 1.0;" in m.reset
    m = _M()
    add_jacobian(m, source=False, credit="c")
    assert m.code.split("\n")[-1] == "PG = JacC;"


def test_source_neuron_code():
    from ml_genn.compilers.eprop.neuron_logic import add_jacobian
    m = _M()
    add_jacobian(m, source=True)
    assert not m.inputs and "PG =" not in m.code
    code = m.code.split("\n")
    # JacL = PG (read by the links), JacC = the previous step's JacL, JacCPrev two steps late
    assert (code.index("JacCPrev = JacC;") < code.index("JacC = JacLOld;") < code.index("JacL = PG;")
            < code.index("JacLOld = JacL;"))
    assert m.pre == "JacZ = 0.0;"


@pytest.mark.parametrize("signal,expr", [("bern", "TdE * (jz - JacBP)"), ("contrast", "TdE * (jz - JacZBar)"),
                                         ("hebb", "JacL = (jz - JacZBar)")])
def test_source_signals(signal, expr):
    """non-PG source signals: built at the start of the step from the previous step's spike (before JacZ is zeroed)"""
    from ml_genn.compilers.eprop.neuron_logic import add_jacobian
    m = _M()
    add_jacobian(m, source=True, signal=signal, decay=0.9)
    assert expr in m.pre and m.pre.index("const scalar jz = JacZ;") < m.pre.index("JacZ = 0.0;")
    assert "JacL = PG;" not in m.code and "JacLOld = JacL;" in m.code
    assert ("JacBP = BernP;" in m.code) == (signal == "bern")
    assert ("JacZBar = 0.9 * JacZBar" in m.pre) == (signal != "bern")


def test_needs_bernoulli_margin_and_pg():
    from ml_genn.compilers.eprop.neuron_logic import add_jacobian
    with pytest.raises(RuntimeError):
        add_jacobian(_M(vars_=("PG",)), source=False)
    with pytest.raises(RuntimeError):
        add_jacobian(_M(vars_=("BernNz",)), source=False)


def test_nlms_learns_the_mean_jacobian():
    """the links' rule (g += eta (Back - C) L / sum L^2 over the neuron's links) with Back = J L + noise converges to
    B = J on the linked outputs (r = 3 of 8; the unlinked outputs' share stays in the noise)"""
    import numpy as np
    rng = np.random.default_rng(0)
    M, links = 8, np.array([1, 4, 6])
    J = rng.normal(size=M)
    B = np.zeros(len(links))
    for _ in range(20000):
        L = rng.normal(size=M)
        back = J @ L + 0.3 * rng.normal()
        c = B @ L[links]
        B += 0.01 * (back - c) * L[links] / (L[links] @ L[links] + 1e-6)
    assert np.allclose(B, J[links], atol=0.15)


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
