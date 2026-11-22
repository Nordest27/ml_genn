"""Fuse a per-synapse optimiser into a hidden connection's synapse dynamics (one pass over the synapses per step
instead of two: the trace update and the optimiser's custom update), without changing the learning rule.

Timing. Every timestep GeNN runs the synapse dynamics, then the presynaptic (spike propagation) update, then the
neurons; the training loop then runs the "GradientLearn" custom update, which applies the optimiser to the DeltaG
accumulated by that step's synapse dynamics and zeroes it. The fused synapse dynamics of step n + 1 therefore first
applies the optimiser to the DeltaG accumulated in step n (guarded at t = 0, before any accumulation), and then
accumulates step n + 1's DeltaG: the weights seen by every spike propagation, and the optimiser's arithmetic, are
exactly those of the unfused model. The only difference is that the optimiser step after the very last timestep of
a run is not applied (it would only affect weights nobody reads).

Requirements (checked by the compiler): the optimiser runs exactly once per timestep (the step count comes from the
model time: AdaBelief / Adam with step_from_time); batch size 1; nothing else changes the weight or DeltaG between
steps (no Deep-R / Dale / activity rewiring on the connection, no split optimiser).
"""
import re

from pygenn import VarAccess


def fusable_optimiser(optimiser) -> bool:
    return bool(getattr(optimiser, "step_from_time", False))


def fuse_optimiser(wum, optimiser, prefix: str = "Opt"):
    """Prepends `optimiser`'s per-synapse update (with Gradient -> DeltaG, Variable -> g, its own variables and
    parameters renamed `prefix` + name) to `wum`'s synapse dynamics, and adds its variables and parameters to the
    weight update model. Returns the modified model."""
    cu = optimiser.get_model(None, None, True, None)
    model = cu.model
    if any(v[0] == "InitDone" for v in model.get("vars", [])):
        # the L2-to-initial-value term snapshots the weight at the optimiser's first step: in the fused synapse
        # dynamics that is always the step at t = dt, so the per-synapse InitDone flag becomes a time test
        model = dict(model, vars=[v for v in model["vars"] if v[0] != "InitDone"])
        code = model["update_code"]
        assert "if (InitDone < 0.5) {" in code and "InitDone = 1.0;" in code
        model["update_code"] = (code.replace("if (InitDone < 0.5) {", "if (t < (1.5 * dt)) {")
                                .replace("InitDone = 1.0;", ""))
    names = [v[0] for v in model.get("vars", [])] + [p[0] for p in model.get("params", [])]
    code = model["update_code"]
    for n in names:
        code = re.sub(rf"\b{n}\b", prefix + n, code)
    code = re.sub(r"\bGradient\b", "DeltaG", code)
    code = re.sub(r"\bVariable\b", "g", code)
    clash = [prefix + n for n in names if wum.has_var(prefix + n) or wum.has_param(prefix + n)]
    if clash:
        raise ValueError(f"fused optimiser: names already in the weight update model: {clash}")
    for v in model.get("vars", []):
        wum.add_var(prefix + v[0], v[1], cu.var_vals[v[0]])
    for p in model.get("params", []):
        wum.add_param(prefix + p[0], p[1], cu.param_vals[p[0]])
        if p[0] in cu.dynamic_param_names:
            wum.set_param_dynamic(prefix + p[0])
    # the weight becomes writable by the synapse dynamics
    wum.model["vars"] = [(v[0], v[1], VarAccess.READ_WRITE) if v[0] == "g" else v for v in wum.model["vars"]]
    wum.model["synapse_dynamics_code"] = (
        "// optimiser step for the DeltaG of the previous timestep (formerly the GradientLearn custom update)\n"
        "if (t > (0.5 * dt)) {\n" + code + "\n}\n" + wum.model["synapse_dynamics_code"])
    return wum
