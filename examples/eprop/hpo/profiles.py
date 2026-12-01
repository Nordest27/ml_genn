"""Depth profiles for evolve.py studies: genes that describe how a setting changes from the first hidden layer
(bottom, next to the input) to the last (top, next to the motor pools), turned into per-layer settings by
`derive_depth_profile` (a study's "derive" hook).

Genes (all start with "~", so apply_genome leaves them to the hook):
  ~depth                         number of hidden layers
  ~<q>.bottom, ~<q>.top          the value of quantity q in the first and in the last hidden layer
  ~<group>.shape                 "linear" or "sigmoid": the transition every quantity of the group follows
  ~<group>.mid, ~<group>.steep   sigmoid only: the depth fraction of the switch (0 = first layer, 1 = last) and its
                                 steepness (large: a sharp switch between two layers; small: gradual)
  ~ip.from, ~center_drift.from   depth fraction from which IP / drift centring is on (layers below: off)
  ~profile.mid, ~profile.steep    if present: ONE sigmoid transition shared by every quantity of every group (the
                                 per-group shape genes are then ignored): the bottom and top values are two complete
                                 settings and every quantity switches between them at the same depth; a small steep
                                 is practically linear
Depth fraction of layer k (0-based) of n: x = k / (n - 1).

Groups and their quantities (QUANTITIES): "rule" (drift, gradient, contrast, hebb: the task-directed hidden terms),
"reg" (vreg, rate, decorr, spike_cost: the local regularisers), "opt" (log_syn_sigma: the rule's noise scale, lr:
the layer's own optimiser learning rate, interpolated in log space) and "conn" (p_max, sigma: the recurrent connections; ff_sigma,
ff_mean: the forward ones; width: the E sheet side, rounded to an integer, I side 3/4 of it)."""
import copy
import math

QUANTITIES = {"rule": ("drift", "gradient", "contrast", "hebb"),
              "reg": ("vreg", "rate", "decorr", "spike_cost"),
              "opt": ("log_syn_sigma", "lr"),
              "conn": ("p_max", "sigma", "ff_sigma", "ff_mean", "width")}


def profile(x, bottom, top, shape="linear", mid=0.5, steep=10.0):
    """The value at depth fraction x in [0, 1]: linear from bottom to top, or a logistic switch centred on mid,
    rescaled so that it starts exactly at bottom and ends exactly at top."""
    if shape == "linear":
        return bottom + (top - bottom) * x
    if shape != "sigmoid":
        raise ValueError(f"profile shape must be 'linear' or 'sigmoid', not {shape!r}")
    s = lambda u: 1.0 / (1.0 + math.exp(-steep * (u - mid)))
    lo, hi = s(0.0), s(1.0)
    f = (s(x) - lo) / (hi - lo) if hi > lo else (1.0 if x >= mid else 0.0)
    return bottom + (top - bottom) * f


def layer_values(genome, n):
    """{quantity: [value per layer]} for every profiled quantity the genome has."""
    out = {}
    shared = "~profile.mid" in genome   # one transition for every quantity (two rule sets, one breakpoint)
    for group, qs in QUANTITIES.items():
        if shared:
            shape, mid, steep = "sigmoid", genome["~profile.mid"], genome.get("~profile.steep", 10.0)
        else:
            shape = genome.get(f"~{group}.shape", "linear")
            mid, steep = genome.get(f"~{group}.mid", 0.5), genome.get(f"~{group}.steep", 10.0)
        for q in qs:
            if f"~{q}.bottom" not in genome:
                continue
            b, t = genome[f"~{q}.bottom"], genome[f"~{q}.top"]
            if q == "lr":   # geometric: interpolate the log
                out[q] = [math.exp(profile(k / (n - 1) if n > 1 else 1.0, math.log(b), math.log(t), shape, mid, steep))
                          for k in range(n)]
            else:
                out[q] = [profile(k / (n - 1) if n > 1 else 1.0, b, t, shape, mid, steep) for k in range(n)]
    return out


def derive_depth_profile(cfg, genome):
    """Per-layer network.layers from the profile genes. Every layer gets its own rule (the base hidden_rule with the
    profiled task and regulariser weights), its own IP switch and its own recurrent and forward connectivity; the
    sheet sizes follow the width profile. cfg["hidden_rule"] stays the template (and the rule of populations with
    no layer rule); cfg["intrinsic_plasticity"] is the IP the switched-on layers use."""
    cfg = copy.deepcopy(cfg)
    n = int(genome.get("~depth", cfg.get("ei_layers", 2)))
    vals = layer_values(genome, n)
    loc = cfg.get("local") or {}
    ratio = loc.get("inhibition_sigma_ratio") or 1.0
    ip_from, cd_from = genome.get("~ip.from", 0.0), genome.get("~center_drift.from", 0.0)
    template = cfg.get("hidden_rule") or {"preset": "proposed"}
    template = {"preset": template} if isinstance(template, str) else dict(template)
    if cfg.get("exact_speedups", True):
        # what run.py's exact_speedups gives the global hidden rule (one constant noise scale per rule, no unused
        # traces) - per-layer rules would otherwise keep per-synapse SynSig: same arithmetic, but slower and built
        # into different merged groups (other random streams) than the same network with one global rule
        template = {"const_syn_sigma": True, "prune_unused_traces": True, **template}
    layers = []
    for k in range(n):
        x = k / (n - 1) if n > 1 else 1.0
        rule = copy.deepcopy(template)
        rule["local"] = dict(rule.get("local") or {})
        for q in ("drift", "gradient", "hebb"):
            if q in vals:
                rule[q] = max(0.0, vals[q][k])
        for q in ("contrast", "vreg", "rate", "decorr", "spike_cost"):
            if q in vals:
                rule["local"][q] = max(0.0, vals[q][k])
        rule["center_drift"] = bool(x >= cd_from) and (rule.get("drift", 0) != 0 or rule.get("hebb", 0) != 0
                                                       or rule["local"].get("contrast", 0) != 0)
        if "log_syn_sigma" in vals:
            rule["log_syn_sigma"] = vals["log_syn_sigma"][k]
        L = {"rule": rule}
        if "lr" in vals:
            L["optimiser"] = {"lr": vals["lr"][k]}
        if x < ip_from:
            L["ip"] = False
        if "width" in vals:
            w = max(4, int(round(vals["width"][k])))
            L["e"], L["i"] = w, max(3, int(round(0.75 * w)))
        internal = {}
        if "p_max" in vals:
            internal["p_max"] = min(1.0, max(0.02, vals["p_max"][k]))
        if "sigma" in vals:
            internal["sigma_cells"] = max(0.2, vals["sigma"][k])
        if internal:
            L["internal"] = dict(internal)
            L["internal_i"] = {**internal, **({"sigma_cells": internal["sigma_cells"] * ratio}
                                              if "sigma_cells" in internal else {})}
        ff = {}
        if "ff_sigma" in vals:
            ff["sigma_cells"] = max(0.2, vals["ff_sigma"][k])
        if "ff_mean" in vals:
            ff["mean_scale"] = max(0.05, vals["ff_mean"][k])
        if ff and k < n - 1:
            L["to_next"] = {"p_global": 0.0, "sd_scale": 0.2 * ff.get("mean_scale", 1.0), **ff}
            L["to_next_i"] = {"sigma_cells": ff.get("sigma_cells", 0.6), "p_global": 0.0, "mean_scale": 0.25,
                              "sd_scale": 0.05}
        layers.append(L)
    cfg["ei_layers"] = n
    cfg.setdefault("network", {})["layers"] = layers
    return cfg
