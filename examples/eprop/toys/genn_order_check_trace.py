# 2026-12-17: the e-prop presynaptic trace ZFilter (pre_spike_code / pre_dynamics_code) already holds the spike of the
# last neuron update when the synapse reads it, while the target membrane gets that spike one step later.
# where is the presynaptic trace (pre_spike_code / pre_dynamics_code, as in the e-prop models) when the synapse reads it?
from pygenn import GeNNModel, create_neuron_model, create_weight_update_model, init_postsynaptic, init_weight_update, create_var_ref
pre_m = create_neuron_model("pre", vars=[("Z", "scalar")], sim_code="Z = 0.0;",
    threshold_condition_code="(((unsigned int)rint(t / dt)) % 4u) == 1u", reset_code="Z = 1.0;")
post_m = create_neuron_model("post", vars=[("V", "scalar")], sim_code="V = Isyn;", threshold_condition_code="false")
wu = create_weight_update_model("wu", vars=[("g", "scalar"), ("RF", "scalar"), ("RV", "scalar"), ("RZ", "scalar")],
    pre_vars=[("ZFilter", "scalar")], pre_neuron_var_refs=[("Z_pre", "scalar")], post_neuron_var_refs=[("V_post", "scalar")],
    pre_spike_code="ZFilter += 1.0;", pre_dynamics_code="ZFilter *= 0.5;", pre_spike_syn_code="addToPost(g);",
    synapse_dynamics_code="RF = ZFilter; RV = V_post; RZ = Z_pre;")
m = GeNNModel("float", "ordertest2", backend="single_threaded_cpu"); m.dt = 1.0
a = m.add_neuron_population("a", 1, pre_m, {}, {"Z": 0.0})
b = m.add_neuron_population("b", 1, post_m, {}, {"V": 0.0})
s = m.add_synapse_population("s", "DENSE", a, b, init_weight_update(wu, {}, {"g": 1.0, "RF": 0.0, "RV": 0.0, "RZ": 0.0},
        {"ZFilter": 0.0}, {}, {"Z_pre": create_var_ref(a, "Z")}, {"V_post": create_var_ref(b, "V")}), init_postsynaptic("DeltaCurr"))
m.build(); m.load()
for step in range(10):
    m.step_time()
    for k in ("RF", "RV", "RZ"): s.vars[k].pull_from_device()
    print(step, "synapse reads: ZFilter", float(s.vars["RF"].values[0]), " V_post", float(s.vars["RV"].values[0]),
          " pre spike of last neuron update", float(s.vars["RZ"].values[0]))
