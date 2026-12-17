# GeNN step order check (2026-12-17): a synapse reads the target state of the LAST neuron update, which holds the
# source spike of the step before (JacZPrev), never the one delivered now (JacZ). Result: 30/30 vs 11/30 (no-spike steps).
# pre fires on a fixed schedule; post V = Isyn of this step (no memory). The synapse records what it sees each step:
# M = V_post (last neuron update), Z = pre's JacZ (spike of the last neuron update), ZP = JacZPrev (the one before).
import numpy as np
from pygenn import GeNNModel, create_neuron_model, create_weight_update_model, init_postsynaptic, init_weight_update, create_var_ref
pre_m = create_neuron_model("pre", vars=[("JacZ", "scalar"), ("JacZPrev", "scalar")],
    sim_code="JacZPrev = JacZ; JacZ = 0.0;", threshold_condition_code="(id == 0) && ((((unsigned int)rint(t / dt)) % 3u) == 1u)",
    reset_code="JacZ = 1.0;")
post_m = create_neuron_model("post", vars=[("V", "scalar")], sim_code="V = Isyn;", threshold_condition_code="false")
wu = create_weight_update_model("wu", vars=[("g", "scalar"), ("RM", "scalar"), ("RZ", "scalar"), ("RZP", "scalar")],
    pre_neuron_var_refs=[("JacZ_pre", "scalar"), ("JacZPrev_pre", "scalar")], post_neuron_var_refs=[("V_post", "scalar")],
    pre_spike_syn_code="addToPost(g);",
    synapse_dynamics_code="RM = V_post; RZ = JacZ_pre; RZP = JacZPrev_pre;")
m = GeNNModel("float", "ordertest"); m.dt = 1.0
a = m.add_neuron_population("a", 1, pre_m, {}, {"JacZ": 0.0, "JacZPrev": 0.0})
b = m.add_neuron_population("b", 1, post_m, {}, {"V": 0.0})
s = m.add_synapse_population("s", "DENSE", a, b, init_weight_update(wu, {}, {"g": 1.0, "RM": 0.0, "RZ": 0.0, "RZP": 0.0},
        {}, {}, {"JacZ_pre": create_var_ref(a, "JacZ"), "JacZPrev_pre": create_var_ref(a, "JacZPrev")}, {"V_post": create_var_ref(b, "V")}), init_postsynaptic("DeltaCurr"))
s.pre_neuron_var_refs if False else None
m.build(); m.load()
ok_prev = ok_now = 0
for step in range(30):
    m.step_time()
    s.vars["RM"].pull_from_device(); s.vars["RZ"].pull_from_device(); s.vars["RZP"].pull_from_device()
    M, Z, ZP = float(s.vars["RM"].values[0]), float(s.vars["RZ"].values[0]), float(s.vars["RZP"].values[0])
    ok_prev += M == ZP; ok_now += M == Z
    if step < 9: print(step, "margin", M, "JacZ", Z, "JacZPrev", ZP)
print(f"margin == JacZPrev: {ok_prev}/30   margin == JacZ: {ok_now}/30")
