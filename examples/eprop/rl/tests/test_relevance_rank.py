"""Local ranking relevance (hidden_rule.relevance_rank, network.rank; 2026-12-09, user): the sender's synapses send
|g| x the target's RkPR back at the sender's spikes; R~ = 2 ps / (ps + partner mean) from K random weightless partners.
Toy evidence: toys/relprop_rec_toy.py (bounded at any K, ranks as well as the conserved split with loops)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _rule(d):
    from ml_genn.compilers.eprop.variants import hidden_rule_from_dict
    return hidden_rule_from_dict(d)


def _code(cfg, send_back=False):
    from ml_genn.compilers.eprop.hidden_rule import build_td_hidden_model
    kw = build_td_hidden_model(cfg, c_reg=0.0, alpha=0.9, rho=0.97, f_target=0.01, alpha_fav=0.999, v_thresh=1.0,
                               td_lambda=0.99, send_back=send_back)
    return kw, "\n".join(v for v in kw["model"].values() if isinstance(v, str))


BASE = {"preset": "proposed", "drift": 0.0, "gradient": 0.0, "local": None, "spike_write": 1.0,
        "spike_write_lambda": 0.999, "spike_event": True, "spike_cost_det": 0.03,
        "spike_cost_det_tau": None}


def test_rank_send_and_gate():
    kw, code = _code(_rule({**BASE, "relevance_rank": True, "relevance_rank_learn": True}), send_back=True)
    assert "addToPre(fabs(g) * RkPR_post);" in kw["model"]["pre_spike_syn_code"]
    assert "SWAlpha * RkR_post *" in code
    assert kw["post_neuron_var_refs"]["RkPR_post"] == "RkPR"
    _, code0 = _code(_rule(BASE), send_back=True)       # off: nothing sent, step size unchanged
    assert "RkPR" not in code0 and "RkR_post" not in code0


def test_rank_source_sends_without_gate():
    kw, code = _code(_rule({**BASE, "relevance_rank_source": True}), send_back=True)
    assert "addToPre(fabs(g) * RkPR_post);" in kw["model"]["pre_spike_syn_code"]
    assert "RkR_post" not in code


@pytest.mark.parametrize("bad", [{"relevance_rank": True, "spike_back": True},
                                 {"relevance_rank_source": True, "spike_back": True},
                                 {"relevance_rank": True, "relevance_rank_source": True},
                                 {"relevance_rank": True, "back_centre": 0.99},
                                 {"relevance_rank_learn": True}])
def test_rank_validation(bad):
    with pytest.raises(ValueError):
        _rule({**BASE, **bad})


def test_rank_partners_exactly_k():
    from ml_genn import Network, Population
    from ml_genn.neurons import AdaptiveLeakyIntegrateFire
    from rl.agent import network as SN

    class Built:
        pass
    b = Built()
    b.network = Network()
    with b.network:
        pa = Population(AdaptiveLeakyIntegrateFire(), 30)
        pb = Population(AdaptiveLeakyIntegrateFire(), 20)
    b.labels = {pa: "A", pb: "B"}
    SN.add_rank_connections(b, {"pops": ["A", "B"], "k": 5, "seed": 1})
    conns = [c for c in b.network.connections if getattr(c, "is_rank", False)]
    indeg = {"A": np.zeros(30, int), "B": np.zeros(20, int)}
    for c in conns:
        src, tgt = b.labels[c.source()], b.labels[c.target()]
        pre, post = np.asarray(c.connectivity.pre_ind), np.asarray(c.connectivity.post_ind)
        np.add.at(indeg[tgt], post, 1)
        if src == tgt:
            assert not np.any(pre == post), "a neuron is its own partner"
    assert all((v == 5).all() for v in indeg.values())
    assert {b.labels[c.source()] for c in conns} == {"A", "B"}      # partners from the whole ranked set


def test_pivot_send_and_gate():
    kw, code = _code(_rule({**BASE, "relevance_pivot": True, "relevance_pivot_learn": True}), send_back=True)
    pre = kw["model"]["pre_spike_syn_code"]
    assert "(Vthresh_post + Beta_post * A_post - V_post) < fabs(g)" in pre and "RefracTime_post <= 0.0" in pre
    assert "? RpR_post : 0.0" in pre
    assert "SWAlpha * RpLG_post *" in code
    kw, code = _code(_rule({**BASE, "relevance_pivot_source": True}), send_back=True)
    assert "RpR_post" in kw["model"]["pre_spike_syn_code"] and "RpLG_post" not in code


def test_pivot_pot_sends_every_step():
    kw, code = _code(_rule({**BASE, "relevance_pivot": True, "relevance_pivot_mode": "pot"}), send_back=True)
    m = kw["model"]
    assert "RpR_post" not in m["pre_spike_syn_code"]
    dyn = m["synapse_dynamics_code"]
    assert "pvM >= 0.0 && pvM < fabs(g)" in dyn and "? RpR_post : 0.0" in dyn
    with pytest.raises(ValueError):
        _rule({**BASE, "relevance_pivot": True, "relevance_pivot_mode": "bogus"})


def test_pivot_pot_neuron_has_no_rate_division():
    from ml_genn.compilers.eprop.neuron_logic import add_relevance_pivot

    class M:
        def __init__(self): self.code = ""; self.vars = {}
        def add_var(self, n, t, v): self.vars[n] = v
        def append_sim_code(self, c): self.code += c
        def append_reset_code(self, c): pass
    m = M(); add_relevance_pivot(m, 0.999, source=False, pot=True)
    assert "RpR = 1.0 - exp(-RpT);" in m.code
    m = M(); add_relevance_pivot(m, 0.999, source=False)
    assert "exp(-RpT / fmax(RpRate, 1e-3))" in m.code


@pytest.mark.parametrize("bad", [{"relevance_pivot": True, "spike_back": True},
                                 {"relevance_pivot": True, "relevance_rank": True},
                                 {"relevance_pivot": True, "relevance_pivot_source": True},
                                 {"relevance_pivot_learn": True}])
def test_pivot_validation(bad):
    with pytest.raises(ValueError):
        _rule({**BASE, **bad})


def test_hop_gate_with_shadow_channel():
    base = {**BASE, "spike_back": True, "event_credit": 1.0, "relevance_pivot": True,
            "relevance_pivot_channel": "shadow"}
    kw, code = _code(_rule({**base, "relevance_hop_gate": True}), send_back=True)
    m = kw["model"]
    assert "RpR_post" not in m["pre_spike_syn_code"]            # the pivot check runs on the shadow, not here
    assert "addToPre(g * RpR_post" in m["post_spike_syn_code"]  # the hop send x the sender's relevance
    kw, code = _code(_rule(base), send_back=True)
    assert "RpR_post" not in kw["model"]["post_spike_syn_code"]
    with pytest.raises(ValueError):    # the backward channel stays exclusive without the shadow
        _rule({**BASE, "spike_back": True, "event_credit": 1.0, "relevance_pivot": True})
    with pytest.raises(ValueError):
        _rule({**BASE, "spike_back": True, "event_credit": 1.0, "relevance_pivot": True, "relevance_hop_gate": True})


def test_shadow_neuron_reads_its_own_input():
    from ml_genn.compilers.eprop.neuron_logic import add_relevance_pivot

    class M:
        def __init__(self): self.code = ""; self.vars = {}; self.inputs = []
        def add_var(self, n, t, v): self.vars[n] = v
        def add_additional_input_var(self, n, t, v): self.inputs.append(n)
        def append_sim_code(self, c): self.code += c
        def append_reset_code(self, c): pass
    m = M(); add_relevance_pivot(m, 0.999, source=False, shadow=True)
    assert "ISynRp" in m.inputs and "* ISynRp;" in m.code and "* Back;" not in m.code


def test_score_hop_sends_z_minus_p():
    base = {**BASE, "spike_back": True, "event_credit": 1.0, "noise_site": "soma", "spike_back_signal": "score"}
    kw, code = _code(_rule(base), send_back=True)
    m = kw["model"]
    assert "addToPre(g" in m["post_spike_syn_code"]                       # +g at the sender's spike
    assert "addToPre(-g * BernP_post" in m["synapse_dynamics_code"]       # -g p every step
    assert "BernP_post" in kw["post_neuron_var_refs"]
    with pytest.raises(ValueError):    # p needs the soma noise
        _rule({**base, "noise_site": "synapse"})
