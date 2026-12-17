"""GeNN step order (2026-12-17): the facts every rule's timing rests on, checked on tiny CPU-backend models (no
ml_genn), plus the trace alignment that follows from them.

1. stepTime runs the synapse update, then the neuron update: a synapse reads the neuron state of the LAST neuron
   update. A target's membrane then holds the source spikes up to the step before the one just emitted.
2. Within the synapse update: synapse dynamics, then the presynaptic spike code (delivery), then post-spike learning.
3. The presynaptic weight-update trace (pre_spike_code / pre_dynamics_code, run in the neuron update) already holds
   the spike of the last neuron update when the synapse dynamics read it.
So a per-step term pairing postsynaptic state of step s with a presynaptic trace must use zbar(s-1) (ZFilterPrev)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _model(name, tmp_path):
    from pygenn import GeNNModel
    m = GeNNModel("double", name, backend="single_threaded_cpu")
    m.dt = 1.0
    m._test_path = str(tmp_path)
    return m


def _pre_post(m, period, post_fires=False):
    from pygenn import create_neuron_model
    pre = create_neuron_model("pre", vars=[("Z", "scalar"), ("ZPrev", "scalar")], sim_code="ZPrev = Z; Z = 0.0;",
                              threshold_condition_code=f"(((unsigned int)rint(t / dt)) % {period}u) == 1u",
                              reset_code="Z = 1.0;")
    post = create_neuron_model("post", vars=[("V", "scalar")], sim_code="V = Isyn;",
                               threshold_condition_code=(f"(((unsigned int)rint(t / dt)) % {period}u) == 1u"
                                                         if post_fires else "false"))
    a = m.add_neuron_population("a", 1, pre, {}, {"Z": 0.0, "ZPrev": 0.0})
    b = m.add_neuron_population("b", 1, post, {}, {"V": 0.0})
    return a, b


def test_synapse_reads_the_last_neuron_update(tmp_path):
    """the margin a synapse reads holds the source spike of the step before (ZPrev), never the one emitted last"""
    from pygenn import create_weight_update_model, init_postsynaptic, init_weight_update, create_var_ref
    m = _model("t_order1", tmp_path)
    a, b = _pre_post(m, 3)
    wu = create_weight_update_model(
        "wu", vars=[("g", "scalar"), ("RM", "scalar"), ("RZ", "scalar"), ("RZP", "scalar")],
        pre_neuron_var_refs=[("Z_pre", "scalar"), ("ZPrev_pre", "scalar")],
        post_neuron_var_refs=[("V_post", "scalar")], pre_spike_syn_code="addToPost(g);",
        synapse_dynamics_code="RM = V_post; RZ = Z_pre; RZP = ZPrev_pre;")
    s = m.add_synapse_population("s", "DENSE", a, b, init_weight_update(
        wu, {}, {"g": 1.0, "RM": 0.0, "RZ": 0.0, "RZP": 0.0}, {}, {},
        {"Z_pre": create_var_ref(a, "Z"), "ZPrev_pre": create_var_ref(a, "ZPrev")}, {"V_post": create_var_ref(b, "V")}),
        init_postsynaptic("DeltaCurr"))
    m.build(path_to_model=m._test_path)
    m.load()
    spikes_now = 0
    for _ in range(30):
        m.step_time()
        for k in ("RM", "RZ", "RZP"):
            s.vars[k].pull_from_device()
        mrg, z, zp = (float(s.vars[k].values[0]) for k in ("RM", "RZ", "RZP"))
        assert mrg == zp
        spikes_now += z
    assert spikes_now >= 9     # the current spike was there (and is not in the margin)


def test_synapse_update_order(tmp_path):
    """within a step: synapse dynamics (3), presynaptic spike delivery (1), post-spike learning (2)"""
    from pygenn import create_weight_update_model, init_postsynaptic, init_weight_update
    m = _model("t_order3", tmp_path)
    a, b = _pre_post(m, 3, post_fires=True)
    wu = create_weight_update_model(
        "wu", vars=[("g", "scalar"), ("Log", "scalar")],
        pre_spike_syn_code="Log = Log * 10.0 + 1.0; addToPost(g);",
        post_spike_syn_code="Log = Log * 10.0 + 2.0;",
        synapse_dynamics_code="Log = Log * 10.0 + 3.0;")
    s = m.add_synapse_population("s", "DENSE", a, b, init_weight_update(wu, {}, {"g": 1.0, "Log": 0.0}),
                                 init_postsynaptic("DeltaCurr"))
    m.build(path_to_model=m._test_path)
    m.load()
    logs = []
    for _ in range(5):
        m.step_time()
        s.vars["Log"].pull_from_device()
        logs.append(int(s.vars["Log"].values[0]))
    # the step that delivers the spikes of the last update appends 3, then 1, then 2
    assert any(str(x).endswith("312") for x in logs), logs


def test_presynaptic_trace_already_holds_the_last_spike(tmp_path):
    """ZFilter (pre_spike_code += 1, pre_dynamics_code *= alpha) read by the synapse dynamics includes the spike of
    the last neuron update, which the target's membrane receives only one step later"""
    from pygenn import create_weight_update_model, init_postsynaptic, init_weight_update, create_var_ref
    m = _model("t_order2", tmp_path)
    a, b = _pre_post(m, 4)
    wu = create_weight_update_model(
        "wu", vars=[("g", "scalar"), ("RF", "scalar"), ("RFP", "scalar"), ("RV", "scalar")],
        pre_vars=[("ZFilter", "scalar"), ("ZFilterPrev", "scalar")], post_neuron_var_refs=[("V_post", "scalar")],
        pre_spike_code="ZFilter += 1.0;", pre_dynamics_code="ZFilterPrev = ZFilter;\nZFilter *= 0.5;",
        pre_spike_syn_code="addToPost(g);", synapse_dynamics_code="RF = ZFilter; RFP = ZFilterPrev; RV = V_post;")
    s = m.add_synapse_population("s", "DENSE", a, b, init_weight_update(
        wu, {}, {"g": 1.0, "RF": 0.0, "RFP": 0.0, "RV": 0.0}, {"ZFilter": 0.0, "ZFilterPrev": 0.0}, {}, {},
        {"V_post": create_var_ref(b, "V")}), init_postsynaptic("DeltaCurr"))
    m.build(path_to_model=m._test_path)
    m.load()
    vs, f, fp = [], [], []
    for _ in range(12):
        m.step_time()
        for k in ("RF", "RFP", "RV"):
            s.vars[k].pull_from_device()
        f.append(float(s.vars["RF"].values[0]))
        fp.append(float(s.vars["RFP"].values[0]))
        vs.append(float(s.vars["RV"].values[0]))
    # a step where ZFilter jumps (spike in the last update) while the membrane read has not received it yet
    jumps = [i for i in range(1, 12) if f[i] > f[i - 1]]
    assert jumps and all(vs[i] == 0.0 for i in jumps)
    # ZFilterPrev is the trace of the step before: the membrane gets the spike exactly when ZFilterPrev jumps
    assert all(vs[i] == 1.0 for i in range(1, 12) if fp[i] > fp[i - 1])


def test_post_spike_learning_sees_the_trace_one_spike_ahead(tmp_path):
    """spike_event learns in the post-spike synapse code, run in the synapse update AFTER the neuron update that
    emitted the post spike: ZFilter then already holds the presynaptic spike of that same update, which the membrane
    that fired never received. ZFilterPrev is the trace the spike was caused by."""
    from pygenn import (create_neuron_model, create_weight_update_model, init_postsynaptic, init_weight_update)
    m = _model("t_order4", tmp_path)
    pre = create_neuron_model("pre2", threshold_condition_code="(((unsigned int)rint(t / dt)) % 6u) == 1u || "
                                                                 "(((unsigned int)rint(t / dt)) % 6u) == 2u")
    post = create_neuron_model("post2", vars=[("V", "scalar")], sim_code="V = Isyn;",
                               threshold_condition_code="V > 0.5")
    a = m.add_neuron_population("a", 1, pre, {}, {})
    b = m.add_neuron_population("b", 1, post, {}, {"V": 0.0})
    wu = create_weight_update_model(
        "wu", vars=[("g", "scalar"), ("RF", "scalar"), ("RFP", "scalar"), ("N", "scalar")],
        pre_vars=[("ZFilter", "scalar"), ("ZFilterPrev", "scalar")],
        pre_spike_code="ZFilter += 1.0;", pre_dynamics_code="ZFilterPrev = ZFilter;\nZFilter *= 0.5;",
        pre_spike_syn_code="addToPost(g);",
        post_spike_syn_code="if (N == 0.0) { RF = ZFilter; RFP = ZFilterPrev; } N += 1.0;")
    s = m.add_synapse_population("s", "DENSE", a, b, init_weight_update(
        wu, {}, {"g": 1.0, "RF": 0.0, "RFP": 0.0, "N": 0.0}, {"ZFilter": 0.0, "ZFilterPrev": 0.0}),
        init_postsynaptic("DeltaCurr"))
    m.build(path_to_model=m._test_path)
    m.load()
    for _ in range(6):
        m.step_time()
    for k in ("RF", "RFP", "N"):
        s.vars[k].pull_from_device()
    rf, rfp, n = (float(s.vars[k].values[0]) for k in ("RF", "RFP", "N"))
    assert n >= 1
    # first post spike: caused by the pre spike of update 1 (trace 1.0); the pre spike of update 2 (same update as
    # the post spike) is already in ZFilter (0.5 + 1)
    assert rfp == 1.0 and rf == 1.5


def test_align_presyn_trace_spike_event():
    from types import SimpleNamespace
    from ml_genn.compilers.eprop.hidden_rule import align_presyn_trace
    cfg_ev = SimpleNamespace(trace_aligned=True, spike_event=True)
    kw = {"model": {"pre_vars": [("ZFilter", "scalar")], "pre_dynamics_code": "ZFilter *= Alpha;",
                    "pre_spike_syn_code": "addToPost(g); x = ZFilter;",
                    "post_spike_syn_code": "const scalar e = SwPsi * ZFilter;"}, "pre_var_vals": {"ZFilter": 0.0}}
    align_presyn_trace(kw, cfg_ev)
    m = kw["model"]
    assert m["post_spike_syn_code"] == "const scalar e = SwPsi * ZFilterPrev;"
    assert m["pre_spike_syn_code"] == "addToPost(g); x = ZFilter;"     # delivery is not a pairing
    assert m["pre_dynamics_code"].startswith("ZFilterPrev = ZFilter;") and ("ZFilterPrev", "scalar") in m["pre_vars"]
    before = {k: v for k, v in m.items()}
    align_presyn_trace(kw, cfg_ev)     # idempotent
    assert kw["model"] == before


def test_align_wum_trace_rewrites_only_the_synapse_code():
    from types import SimpleNamespace
    from ml_genn.compilers.eprop.compiler import _align_wum_trace
    wum = SimpleNamespace(model={"pre_vars": [("ZFilter", "scalar")], "pre_spike_code": "ZFilter += 1.0;",
                                 "pre_dynamics_code": "ZFilter *= Alpha;",
                                 "synapse_dynamics_code": "RLTrace = L * RLTrace - ZFilter; x = ZFilterX;"},
                          pre_var_vals={"ZFilter": 0.0})
    _align_wum_trace(wum)
    m = wum.model
    assert m["synapse_dynamics_code"] == "RLTrace = L * RLTrace - ZFilterPrev; x = ZFilterX;"
    assert m["pre_dynamics_code"].startswith("ZFilterPrev = ZFilter;") and m["pre_spike_code"] == "ZFilter += 1.0;"
    assert ("ZFilterPrev", "scalar") in m["pre_vars"] and wum.pre_var_vals["ZFilterPrev"] == 0.0
    before = dict(m)
    _align_wum_trace(wum)        # idempotent
    assert wum.model == before


def test_align_presyn_trace_hidden_rule():
    from ml_genn.compilers.eprop.hidden_rule import align_presyn_trace
    from ml_genn.compilers.eprop.variants import hidden_rule_from_dict
    cfg = hidden_rule_from_dict({"preset": "proposed", "drift": 0.0, "gradient": 0.0, "local": None, "eprop": 1.0})
    assert cfg.trace_aligned is True
    kw = {"model": {"pre_vars": [("ZFilter", "scalar")], "pre_dynamics_code": "ZFilter *= Alpha;",
                    "synapse_dynamics_code": "const scalar e = Psi * ZFilter;"}, "pre_var_vals": {"ZFilter": 0.0}}
    align_presyn_trace(kw, cfg)
    assert kw["model"]["synapse_dynamics_code"] == "const scalar e = Psi * ZFilterPrev;"
    # per-synapse trace: its update moves after the terms
    kw = {"model": {"pre_vars": [], "synapse_dynamics_code": "ZFilterS = Alpha * ZFilterS + ZSpk;\ne = Psi * ZFilterS;"},
          "pre_var_vals": {}}
    align_presyn_trace(kw, cfg)
    assert kw["model"]["synapse_dynamics_code"] == "e = Psi * ZFilterS;\nZFilterS = Alpha * ZFilterS + ZSpk;"
    kw = {"model": {"pre_vars": [("ZFilter", "scalar")], "synapse_dynamics_code": "x = ZFilterPrev;"},
          "pre_var_vals": {}}
    align_presyn_trace(kw, cfg)     # already aligned: unchanged
    assert kw["model"]["synapse_dynamics_code"] == "x = ZFilterPrev;" and "pre_dynamics_code" not in kw["model"]
