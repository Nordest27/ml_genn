"""value_reward_feature: reward traces with TD-learned weights in the value (VEff = output + sum W_k R_k)."""
import re

import pytest

from ml_genn.compilers.eprop.neuron_logic import add_value_head_code


class _Model:
    output_var_name = "V"

    def __init__(self):
        self.vars, self.code = {}, []

    def add_var(self, name, typ, init):
        self.vars[name] = init

    def append_sim_code(self, code):
        self.code.append(code)


def _python(code):
    """The head's C sim code as Python statements (simple assignments only)."""
    lines = []
    for ln in "\n".join(code).splitlines():
        ln = re.sub(r"//.*", "", ln).strip().rstrip(";").replace("const scalar ", "")
        if ln and ln not in ("{", "}"):
            lines.append(ln)
    return "\n".join(lines)


def _run(feature, steps=40000, period=20):
    m = _Model()
    add_value_head_code(m, 1.0, 0.0, centring={"mode": "td", "rate": 1e-3}, reward_feature=feature)
    prog = compile(_python(m.code), "head", "exec")
    st = dict(m.vars, V=0.0, tdError=0.0)       # the network's output: a learned constant (it knows nothing of the eats)
    eat_e = []
    for t in range(steps):
        st["reward"] = 1.0 if t % period == 0 else 0.0
        exec(prog, {}, st)
        st["V"] += 1e-2 * st["E"]                   # semi-gradient TD on the constant
        if t % period == 0 and t > steps // 2:
            eat_e.append(abs(st["E"]))
    return st, sum(eat_e) / len(eat_e)


def test_feature_learns_the_drop_at_eats():
    st, eat_err = _run({"decays": [0.9], "lr": 1e-2})
    _, eat_err0 = _run({"decays": [0.9], "lr": 0.0})
    assert st["Wf0"] < -0.2                     # the value drops after an eat
    assert eat_err < 0.5 * eat_err0             # the eat is (mostly) no longer a surprise


def test_no_feature_is_the_original_code():
    a, b = _Model(), _Model()
    add_value_head_code(a, 0.9, 0.5)
    add_value_head_code(b, 0.9, 0.5, reward_feature=None)
    assert a.code == b.code and "VEff" not in a.vars


def test_bad_decays_rejected():
    with pytest.raises(ValueError):
        add_value_head_code(_Model(), 1.0, 0.5, centring={"mode": "td"}, reward_feature={"decays": [1.0]})


@pytest.mark.parametrize("gamma, centring", [(0.9, {"mode": "td"}), (1.0, None)])
def test_only_with_differential_td(gamma, centring):
    with pytest.raises(ValueError, match="differential TD"):
        add_value_head_code(_Model(), gamma, 0.5, centring=centring, reward_feature={"decays": [0.9]})
