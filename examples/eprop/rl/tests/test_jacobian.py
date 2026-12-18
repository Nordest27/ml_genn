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


@pytest.mark.parametrize("signal,expr", [("bern", "JacL = (jz - JacBP) / (JacBP"),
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


@pytest.mark.parametrize("lam", [0.0, 0.9])
def test_forward_synapse_backward_code(lam):
    """the real forward synapse sends Delta C (lam 0) or its held flip effect T C, T <- lam T + Delta (tag decay)"""
    from types import SimpleNamespace
    from ml_genn.compilers.eprop.compiler import EPropCompiler
    from ml_genn.utils.model import WeightUpdateModel
    wum = WeightUpdateModel(model={"vars": [("g", "scalar")], "synapse_dynamics_code": "g += 0.0;"},
                            var_vals={"g": 0.1})
    tgt = object()
    conn = SimpleNamespace(name="c", exc_inh_sign=1, target=lambda: tgt)
    stub = SimpleNamespace(inhibitory_reversal=None,
                           rule_for=lambda p: SimpleNamespace(jacobian_tag_decay=lam, jacobian_flip_aligned=False))
    cs = SimpleNamespace(jac_back_connections=[])
    EPropCompiler._add_jac_back(stub, conn, wum, cs)
    code = wum.model["synapse_dynamics_code"]
    assert cs.jac_back_connections == [conn] and code.startswith("g += 0.0;")
    assert wum.pre_neuron_var_refs == {"JacZ_pre": "JacZ"}
    assert set(wum.post_neuron_var_refs) == {"JacM_post", "JacSig_post", "JacC_post"}
    if lam:
        assert "JacT *= 0.9;" in code and "JacT += 0.09999999999999998 * jd;" in code and "addToPre(JacT * JacC_post);" in code
        assert ("JacT", "scalar", 0) in [tuple(v) for v in wum.model["vars"]] or "JacT" in wum.var_vals
    else:
        assert "addToPre(jd * JacC_post);" in code and "JacT" not in code


def test_flip_aligned_is_the_default():
    assert _rule(BASE).jacobian_flip_aligned is True


def test_tag_decay_validation():
    _rule({**BASE, "jacobian_tag_decay": 0.95})
    with pytest.raises(ValueError):
        _rule({**BASE, "jacobian_tag_decay": 1.0})


def test_latch_learn_synapse_and_neuron():
    """jacobian_latch_learn: the synapse's e-prop trace uses the held plateau switch eligibility; the plateau neuron
    exposes PSlope = dP/dV and keeps its arithmetic."""
    from ml_genn.compilers.eprop.connection_logic import retarget_plateau_learn
    from ml_genn.compilers.eprop import neuron_logic
    _rule({**BASE, "jacobian_latch_learn": True, "jacobian_tag_decay": 0.99})
    with pytest.raises(ValueError):
        _rule({**BASE, "jacobian": 0, "eprop": 0.0, "jacobian_latch_learn": True})
    kw = {"model": {"vars": [("g", "scalar")], "post_neuron_var_refs": [("PG_post", "scalar")],
                    "synapse_dynamics_code": "x;\nRLTrace = Lambda * RLTrace + eFiltered * PG_post;\ny;"},
          "var_vals": {"g": 0.0}, "post_neuron_var_refs": {"PG_post": "PG"}}
    retarget_plateau_learn(kw, 0.9)
    code = kw["model"]["synapse_dynamics_code"]
    assert "eFiltered * PG_post" not in code
    assert "JacE = 0.9 * JacE + 0.09999999999999998 * PSlope_post * ZFilter;" in code
    assert "RLTrace = Lambda * RLTrace + JacE * PG_post;" in code
    assert kw["post_neuron_var_refs"]["PSlope_post"] == "PSlope" and kw["var_vals"]["JacE"] == 0.0
    kw2 = {"model": {"vars": [], "synapse_dynamics_code": "RLTrace = Lambda * RLTrace + eFiltered * PG_post;"},
           "var_vals": {}}
    retarget_plateau_learn(kw2, 0.0)
    assert "JacE = PSlope_post * ZFilter;" in kw2["model"]["synapse_dynamics_code"]

    class _N:
        def __init__(self): self.model, self.vars, self.params = {"sim_code": "a;\nV = Alpha * V + Isyn;\nb;"}, {}, {}
        def add_var(self, n, t, v): self.vars[n] = v
        def add_param(self, n, t, v): self.params[n] = v
    n0, n1 = _N(), _N()
    neuron_logic.apply_plateau(n0, 0.1, 0.3, 0.05, 30.0, 1.0)
    neuron_logic.apply_plateau(n1, 0.1, 0.3, 0.05, 30.0, 1.0, slope=True)
    assert "PSlope" not in n0.vars and "PSlope" in n1.vars
    assert "PSlope = pSg * (1.0 - pSg) / (PlatS * PlatTau);" in n1.model["sim_code"]
    assert "V = Alpha * V + PlatG * pOld + PlatGain * (Isyn);" in n1.model["sim_code"]


def test_relay_sign_validation():
    _rule({**BASE, "jacobian_relay": True, "jacobian_relay_sign": True})
    _rule({**BASE, "jacobian_relay_sign": True})   # no effect without relays (a motor rule inherits it)
    for bad in ({**BASE, "jacobian_relay": True, "jacobian_relay_sign": True, "jacobian_relay_gate": "exp"},
                {**BASE, "jacobian_relay": True, "jacobian_relay_sign": True, "jacobian_relay_pick": True}):
        with pytest.raises(ValueError):
            _rule(bad)
    _rule({**BASE, "jacobian_relay": True, "jacobian_relay_sign": True, "jacobian_relay_sign_from": 4})
    _rule({**BASE, "jacobian_relay": True, "jacobian_relay_mix": 0.5})
    for bad in ({**BASE, "jacobian_relay": True, "jacobian_relay_mix": -1.0},
                {**BASE, "jacobian_relay": True, "jacobian_relay_mix": 0.5, "jacobian_relay_pick": True}):
        with pytest.raises(ValueError):
            _rule(bad)
    for bad in ({**BASE, "jacobian_relay": True, "jacobian_relay_sign_from": 4},
                {**BASE, "jacobian_relay": True, "jacobian_relay_sign": True, "jacobian_relay_sign_from": -1}):
        with pytest.raises(ValueError):
            _rule(bad)


@pytest.mark.parametrize("hop,aligned", [("", True), ("learn", False)])
def test_hop_weight_synapse_code(hop, aligned):
    """jacobian_flip_aligned / jacobian_hop_weight "learn" (2026-12-17): the flip pairs the target's margin with the
    source's previous spike (JacZPrev); "learn" puts the NLMS stand-in What in place of g"""
    from types import SimpleNamespace
    from ml_genn.compilers.eprop.compiler import EPropCompiler
    from ml_genn.utils.model import WeightUpdateModel
    wum = WeightUpdateModel(model={"vars": [("g", "scalar")], "synapse_dynamics_code": "g += 0.0;"},
                            var_vals={"g": 0.1})
    tgt = object()
    conn = SimpleNamespace(name="c", exc_inh_sign=1, target=lambda: tgt)
    stub = SimpleNamespace(inhibitory_reversal=None, rule_for=lambda p: SimpleNamespace(
        jacobian_tag_decay=0.0, jacobian_flip_aligned=aligned, jacobian_hop_weight=hop, jacobian_hop_eta=0.002))
    EPropCompiler._add_jac_back(stub, conn, wum, SimpleNamespace(jac_back_connections=[]))
    code = wum.model["synapse_dynamics_code"]
    assert "JacZPrev_pre" in code and "JacZ_pre" not in code.replace("JacZPrev_pre", "")
    if hop == "learn":
        assert "What * (1.0 - JacZPrev_pre)" in code and "What +=" in code
        assert {"JacS_pre", "JacZPrev_pre"} <= set(wum.pre_neuron_var_refs)
        assert {"JacIn_post", "JacInM_post"} <= set(wum.post_neuron_var_refs) and "(JacIn_post - JacInM_post)" in code
    else:
        assert "g * (1.0 - JacZPrev_pre)" in code and "What" not in code


def test_hop_ext_neuron_code():
    from ml_genn.compilers.eprop.neuron_logic import add_jacobian
    m = _M()
    add_jacobian(m, source=False, hop_ext=True)
    assert {"JacZPrev", "JacS"} <= set(m.vars)
    # prepended after "JacZ = 0.0;" (the stub appends prepends; the real model puts the later one first), so it
    # reads last step's JacZ / BernP before they are reset
    assert m.pre.index("JacZ = 0.0;") < m.pre.index("JacZPrev = JacZ; JacS = JacZ - BernP;")


def test_hop_validation():
    _rule({**BASE, "jacobian_hop_weight": "learn"})
    with pytest.raises(ValueError):
        _rule({**BASE, "jacobian_hop_weight": "sign"})
    for route in ("mirror", "separate"):
        _rule({**BASE, "jacobian_hop_weight": "learn", "jacobian_hop_route": route})
        with pytest.raises(ValueError):      # a separate connection cannot read the forward weight
            _rule({**BASE, "jacobian_hop_route": route})
    with pytest.raises(ValueError):
        _rule({**BASE, "jacobian_hop_weight": "learn", "jacobian_hop_route": "random"})


def test_backward_link_model_mirrors_the_forward_flip():
    """jacobian_hop_route: the backward connection k -> j holds the same NLMS and flip as the forward synapse, with
    the roles of pre and post swapped, and sends into the post (j)"""
    from types import SimpleNamespace
    from ml_genn.compilers.eprop.compiler import EPropCompiler
    rule = _rule({**BASE, "jacobian_hop_weight": "learn", "jacobian_hop_route": "separate"})
    comp = SimpleNamespace(rule_for=lambda p: rule)
    cs = SimpleNamespace(jac_bk_connections=[])
    conn = SimpleNamespace(source=lambda: "k", target=lambda: "j")
    wum = EPropCompiler._jac_bk_model(comp, conn, cs)
    code = wum.model["synapse_dynamics_code"]
    assert "addToPost(jd * JacC_pre)" in code and "addToPre" not in code
    assert "(JacIn_pre - JacInM_pre) - What * JacS_post" in code
    assert "JacM_pre + What * (1.0 - JacZPrev_post)" in code
    assert cs.jac_bk_connections == [conn]


@pytest.mark.parametrize("g,rate,eta", [(0.3, 0.3, 0.002), (-0.4, 0.3, 0.002), (1.5, 0.3, 0.002), (0.05, 0.03, 2e-5)])
def test_learned_hop_weight_converges_under_genn_order(g, rate, eta):
    """emulates GeNN's step (synapse update, then neuron update) with the generated arithmetic: k's synaptic input of
    update s holds g z_j(s-1) plus 100 other sources' input; the synapse's What (NLMS of the input minus its mean on
    z_j - p_j, the source's residual of the step before) converges to g, also at a low source rate with a weight
    small next to the other input (the device's regime)"""
    import numpy as np
    rng = np.random.default_rng(1)
    zj = bp_j = js = 0.0                       # source state after the last neuron update
    inp, im = 0.0, 0.0                         # target: synaptic input of its last update and its mean
    what, wx2 = 0.0, 1e-3
    others_w = rng.normal(0.0, 0.3, 100)
    tail = []
    for step in range(600000):
        # synapse update (reads the state of the last neuron update): learn What, deliver j's last spike
        wx2 = 0.999 * wx2 + 0.001 * js * js
        what += eta * ((inp - im) - what * js) * js / (wx2 + 1e-6)
        inflight = zj
        # neuron update: source (prepended: residual of its last step), then target (its input of this update)
        js = zj - bp_j
        pj = rng.uniform(0.5, 1.5) * rate
        bp_j, zj = pj, float(rng.random() < pj)
        inp = g * inflight + others_w @ (rng.random(100) < 0.05)
        im = 0.999 * im + 0.001 * inp
        if step > 300000 and step % 1000 == 0:
            tail.append(what)
    assert abs(np.mean(tail) - g) < max(0.1 * abs(g), 0.01)
