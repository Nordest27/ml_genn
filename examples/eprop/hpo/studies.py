"""Search studies for Snake (5x5, the paper's architecture). Edit freely; `python sweep.py plan` shows the cost.

A study:
  base     config keys (snake_hparams.DEFAULTS) fixed for the study; give "hidden_rule" as a dict
  inherit  start from another study's best.json (its rule fields are kept, the study's preset wins)
  space    {key: ("log", lo, hi) | ("lin", lo, hi) | ("choice", [values])}; "hidden_rule.<field>" sets
           a HiddenRuleConfig field. Config 0 is always the base point (the hand-tuned / inherited one).
  n, rungs, seeds, keep, window   successive-halving schedule (DEFAULT_SCHEDULE unless overridden)
  gates    optional early kills: {"max_hz": 300, "min_hz": 1, "hz_after": 0.2, "timeout_s": 6 * 3600}

Principles: architecture and task constants stay at their hand-tuned values; each main-comparison rule gets
the same budget over the learning rate and its own noise scale; ablations inherit the proposed rule's tuned
values and only re-tune the learning rate, so they change one thing at a time.
"""

DEFAULT_SCHEDULE = {
    "n": 16,                       # configurations at the first rung (base point + 15 Sobol points)
    "rungs": [1e6, 3e6, 9e6],      # simulation timesteps per run at each rung (30 per environment step)
    "seeds": [1, 2, 2],            # seeds per configuration at each rung (common across configurations)
    "keep": 1 / 3,                 # fraction promoted to the next rung
    "window": 1 / 3,               # score = reward per env step over the last third of the run
    "gates": {},
    "sobol_seed": 0,
}

LR = ("log", 2e-6, 5e-5)                     # hand-tuned: 1e-5
WEIGHT_NOISE = ("lin", -1.5, 1.5)            # LogSynSig: sigma = exp(x) (before 2026-11-24: exp(x - 5); these ranges are on the old scale)
NODE_NOISE = ("log", 2e-3, 5e-2)             # membrane noise s.d. (default 1e-2)
ONE_D = {"n": 6, "rungs": [1e6, 3e6], "seeds": [1, 2], "keep": 1 / 3}   # learning-rate-only studies

STUDIES = {
    # ---- main comparison -------------------------------------------------------------------------
    "proposed": {
        "base": {"hidden_rule": {"preset": "proposed"}},
        "space": {"lr": LR, "hidden_rule.log_syn_sigma": WEIGHT_NOISE},
    },
    "node_proposed": {
        "base": {"hidden_rule": {"preset": "node_proposed"}},
        "space": {"lr": LR, "node_sigma": NODE_NOISE},
    },
    "ind_noise_proposed": {
        "base": {"hidden_rule": {"preset": "ind_noise_proposed"}},
        "space": {"lr": LR, "hidden_rule.log_syn_sigma": WEIGHT_NOISE},
    },
    "adaptive_eprop": {
        # learned feedback weights; AdaBelief like the other rules (set "optimiser": "adam", "lr": 7e-6 for the
        # earlier hand-tuned Adam setting)
        "base": {"hidden_rule": {"preset": "eprop"}, "feedback_type": "adaptive", "optimise_feedback": True},
        "space": {"lr": LR, "c_reg": ("log", 1e-5, 1e-3)},
    },
    "baseline_120hz": {
        "base": {"hidden_rule": {"preset": "baseline"}, "f_target": 120.0},
        "space": {"lr": LR}, **ONE_D,
    },
    # ---- additions to the proposed rule (start from its tuned values) ----------------------------
    "proposed_homeostat": {
        "inherit": "proposed",
        # strength 5 hurt fixed-task Snake and strength 1 handled task switches better (2026-10-08)
        "base": {"hidden_rule": {"preset": "proposed_homeostat", "homeostat": 1.0}},
        "space": {"hidden_rule.homeostat": ("log", 0.1, 3.0), "hidden_rule.psi_target": ("lin", 0.03, 0.25)},
        "n": 12,
    },
    "proposed_full": {
        "inherit": "proposed_homeostat",
        "base": {"hidden_rule": {"preset": "proposed_full"}},
        "space": {"hidden_rule.local.dv": ("log", 1e-3, 1e-1)}, **ONE_D,
    },
    # ---- dissection: no drift -> drift (inherit proposed / proposed_homeostat, re-tune lr only) ---
    "gradient_only": {"inherit": "proposed", "base": {"hidden_rule": {"preset": "gradient_only"}},
                      "space": {"lr": LR}, **ONE_D},
    "gradient_only_homeostat": {"inherit": "proposed_homeostat",
                                "base": {"hidden_rule": {"preset": "gradient_only_homeostat"}},
                                "space": {"lr": LR}, **ONE_D},
    "drift_only": {"inherit": "proposed", "base": {"hidden_rule": {"preset": "drift_only"}},
                   "space": {"lr": LR}, **ONE_D},
    "unbiased": {"inherit": "proposed", "base": {"hidden_rule": {"preset": "unbiased"}},
                 "space": {"lr": LR}, **ONE_D},
}


# ---- combined rules: e-prop's feedback learning signal plus perturbation terms ----------------------------
# Inherit the noise level (and homeostat) from the perturbation study and the learning rate, c_reg, optimiser and
# feedback learning from adaptive e-prop; search the learning rate and the weight of the e-prop term relative to
# the perturbation terms (hidden_rule.eprop; the perturbation coefficients stay 1).
MIX = ("log", 0.1, 10.0)
for _combo, _parents in (("eprop_plus_proposed", ["proposed", "adaptive_eprop"]),
                         ("eprop_plus_gradient", ["proposed", "adaptive_eprop"]),
                         ("eprop_plus_drift", ["proposed", "adaptive_eprop"]),
                         ("eprop_plus_proposed_homeostat", ["proposed_homeostat", "adaptive_eprop"]),
                         ("eprop_plus_homeostat", ["proposed_homeostat", "adaptive_eprop"])):
    STUDIES[_combo] = {"inherit": _parents, "base": {"hidden_rule": {"preset": _combo}},
                       "space": {"lr": LR, "hidden_rule.eprop": MIX}, "n": 12}

# ---- harder Snake: longer horizon (gamma) and a larger board ------------------------------------------------
# Each tuned rule run on a grid, every value with 2 seeds for 9M timesteps (screen; rerun winners at full length).
# gamma is per environment step (0.5 = a horizon of about 2 moves). The PPO baseline (ppo_snake_baseline) uses 0.99:
# run it at the same gamma values for the ceiling of each objective.
HARDER = {"grid": True, "rungs": [9e6], "seeds": [2], "keep": 1.0}
for _name in ("proposed", "adaptive_eprop", "eprop_plus_proposed"):
    STUDIES[f"gamma_{_name}"] = {"inherit": _name, "space": {"gamma_env": ("choice", [0.5, 0.8, 0.9, 0.95])},
                                 **HARDER}
    STUDIES[f"board7_{_name}"] = {"inherit": _name, "base": {"board_size": 7},
                                  "space": {"gamma_env": ("choice", [0.5, 0.9])}, **HARDER}

# ---- snake_switch: rules compared on performance-triggered task switches (score = switches reached) --------
# Each study inherits a tuned rule and runs it 5 times at full length (no search). Set the criterion from your
# reward-rate curves: reachable by the good rules in a few million timesteps, not trivially.
SWITCH = {"criterion": 0.08, "window": 20000, "mangles": ["channels", "actions"]}   # sequence seed = run seed
SWITCH_RUN = {"n": 1, "rungs": [30e6], "seeds": [5], "keep": 1.0}
# random-feedback e-prop: adaptive e-prop's tuned settings with fixed random feedback weights
STUDIES["switch_random_eprop"] = {"inherit": "adaptive_eprop",
                                  "base": {"feedback_type": "random", "optimise_feedback": False,
                                           "switch": SWITCH, "monitor": True},
                                  "space": {}, **SWITCH_RUN}
for _name in ("proposed", "proposed_homeostat", "gradient_only", "gradient_only_homeostat", "adaptive_eprop",
              "eprop_plus_proposed", "eprop_plus_gradient", "eprop_plus_drift", "eprop_plus_proposed_homeostat",
              "eprop_plus_homeostat"):
    STUDIES[f"switch_{_name}"] = {"inherit": _name, "base": {"switch": SWITCH, "monitor": True},
                                  "space": {}, **SWITCH_RUN}


# ---- CPU test bed: small Snake network on GeNN's CPU backend (~1000 timesteps/s per run) --------------------
# Same code and rules as the GPU runs, smaller hidden layers; several runs in parallel on a multicore machine.
CPU_SMALL = {"hid_e": 6, "hid_i": 4, "fan_in": 50, "backend": "single_threaded_cpu"}
CPU_VARIANTS = [
    {"_meta": {"variant": "proposed"}, "hidden_rule": {"preset": "proposed"}},
    {"_meta": {"variant": "proposed_homeostat_centred"},
     "hidden_rule": {"preset": "proposed_homeostat", "homeostat": 1.0, "center_drift": True}},
    {"_meta": {"variant": "adaptive_eprop"}, "hidden_rule": {"preset": "eprop"}, "feedback_type": "adaptive",
     "optimise_feedback": True},
    {"_meta": {"variant": "random_eprop"}, "hidden_rule": {"preset": "eprop"}},
]
STUDIES["cpu_compare"] = {"base": CPU_SMALL, "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                          "space": {"*": ("choice", CPU_VARIANTS)}}

# CPU snake_switch: the same rules under performance-triggered switches on the small network. The criterion is
# set for the small network (chance ~-0.14 per move, proposed reaches -0.08 at ~1.3M timesteps).
_ADAPTIVE = {"feedback_type": "adaptive", "optimise_feedback": True}
CPU_SWITCH_VARIANTS = [
    {"_meta": {"variant": "proposed"}, "hidden_rule": {"preset": "proposed"}},
    {"_meta": {"variant": "proposed_centred"}, "hidden_rule": {"preset": "proposed", "center_drift": True}},
    {"_meta": {"variant": "proposed_homeo_centred"},
     "hidden_rule": {"preset": "proposed_homeostat", "homeostat": 1.0, "center_drift": True}},
    {"_meta": {"variant": "adaptive_eprop"}, "hidden_rule": {"preset": "eprop"}, **_ADAPTIVE},
    {"_meta": {"variant": "adaptive+homeo"}, "hidden_rule": {"preset": "eprop_plus_homeostat", "homeostat": 1.0},
     **_ADAPTIVE},
    {"_meta": {"variant": "adaptive+prop_homeo_c"},
     "hidden_rule": {"preset": "eprop_plus_proposed_homeostat", "homeostat": 1.0, "center_drift": True},
     **_ADAPTIVE},
    # constant entropy bonus on the policy readout (helps the output adapt after a switch?)
    {"_meta": {"variant": "prop_homeo_c+entropy"},
     "hidden_rule": {"preset": "proposed_homeostat", "homeostat": 1.0, "center_drift": True}, "entropy_bonus": 0.03},
    {"_meta": {"variant": "adaptive+entropy"}, "hidden_rule": {"preset": "eprop"}, **_ADAPTIVE,
     "entropy_bonus": 0.03},
]
STUDIES["cpu_switch"] = {
    "base": {**CPU_SMALL, "switch": {"criterion": -0.08, "window": 5000, "mangles": ["channels", "actions"]},
             "monitor": True, "monitor_every": 5000},
    "grid": True, "rungs": [10e6], "seeds": [2], "keep": 1.0,
    "space": {"*": ("choice", CPU_SWITCH_VARIANTS)}}

# CPU: backward propagation of the perturbation gradient, with and without (fixed task, small network)
CPU_BACKPROP_VARIANTS = [
    {"_meta": {"variant": "proposed"}, "hidden_rule": {"preset": "proposed"}},
    {"_meta": {"variant": "proposed+backprop"}, "hidden_rule": {"preset": "proposed_backprop"}},
    {"_meta": {"variant": "prop_homeo_c"},
     "hidden_rule": {"preset": "proposed_homeostat", "homeostat": 1.0, "center_drift": True}},
    {"_meta": {"variant": "prop_homeo_c+backprop"}, "hidden_rule": {"preset": "proposed_homeostat_backprop"}},
]
STUDIES["cpu_backprop"] = {"base": CPU_SMALL, "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                           "space": {"*": ("choice", CPU_BACKPROP_VARIANTS)}}

# CPU: symmetric e-prop where the readout gradient reaches (the fields) + the perturbation rule elsewhere (the core),
# against symmetric e-prop alone (the core then gets no learning signal)
_SYMMETRIC = {"feedback_type": "symmetric", "explicit_feedback": False}
CPU_HYBRID_VARIANTS = [
    {"_meta": {"variant": "symmetric_eprop"}, "hidden_rule": {"preset": "eprop", "eprop_value": 1.0}, **_SYMMETRIC},
    {"_meta": {"variant": "symmetric_hybrid"}, "hidden_rule": {"preset": "symmetric_hybrid"}, **_SYMMETRIC},
]
STUDIES["cpu_hybrid"] = {"base": CPU_SMALL, "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                         "space": {"*": ("choice", CPU_HYBRID_VARIANTS)}}

# CPU: backprop with node noise (each neuron sends its full membrane-noise score, not one synapse's share)
CPU_NODE_BACKPROP_VARIANTS = [
    {"_meta": {"variant": "node_proposed"}, "hidden_rule": {"preset": "node_proposed"}},
    {"_meta": {"variant": "node+backprop1"}, "hidden_rule": {"preset": "node_proposed", "backprop": 1.0}},
    {"_meta": {"variant": "node+backprop0.3"}, "hidden_rule": {"preset": "node_proposed", "backprop": 0.3}},
]
STUDIES["cpu_node_backprop"] = {"base": CPU_SMALL, "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                                "space": {"*": ("choice", CPU_NODE_BACKPROP_VARIANTS)}}

# CPU switch: e-prop provides the gradient, the perturbation parts act as regulators. Which addition helps?
_RAND = {}                                               # random feedback (snake default), fixed
CPU_COMBO_SWITCH_VARIANTS = [
    {"_meta": {"variant": "adaptive"}, "hidden_rule": {"preset": "eprop"}, **_ADAPTIVE},
    {"_meta": {"variant": "adaptive+homeo1"},
     "hidden_rule": {"preset": "eprop_plus_homeostat", "homeostat": 1.0}, **_ADAPTIVE},
    {"_meta": {"variant": "adaptive+all0.1"},            # the GPU run: drift, gradient and homeostat at 0.1, centred
     "hidden_rule": {"preset": "eprop_plus_proposed_homeostat", "drift": 0.1, "gradient": 0.1, "homeostat": 0.1,
                     "center_drift": True}, **_ADAPTIVE},
    {"_meta": {"variant": "adaptive+dg0.1+homeo1"},
     "hidden_rule": {"preset": "eprop_plus_proposed_homeostat", "drift": 0.1, "gradient": 0.1, "homeostat": 1.0,
                     "center_drift": True}, **_ADAPTIVE},
    {"_meta": {"variant": "random"}, "hidden_rule": {"preset": "eprop"}, **_RAND},
    {"_meta": {"variant": "random+dg0.1+homeo1"},
     "hidden_rule": {"preset": "eprop_plus_proposed_homeostat", "drift": 0.1, "gradient": 0.1, "homeostat": 1.0,
                     "center_drift": True}, **_RAND},
]
STUDIES["cpu_combo_switch"] = {
    "base": {**CPU_SMALL, "switch": {"criterion": -0.08, "window": 5000, "mangles": ["channels", "actions"]},
             "monitor": True, "monitor_every": 5000},
    "grid": True, "rungs": [6e6], "seeds": [2], "keep": 1.0,
    "space": {"*": ("choice", CPU_COMBO_SWITCH_VARIANTS)}}

# CPU memory: disappearing apple (visible for 2 moves after it spawns). Compare with cpu_compare (fully visible).
CPU_MEMORY_RULES = [
    {"_meta": {"variant": "random_eprop"}, "hidden_rule": {"preset": "eprop"}},
    {"_meta": {"variant": "adaptive_eprop"}, "hidden_rule": {"preset": "eprop"}, **_ADAPTIVE},
    {"_meta": {"variant": "proposed"}, "hidden_rule": {"preset": "proposed"}},
    {"_meta": {"variant": "prop_homeo_c"},
     "hidden_rule": {"preset": "proposed_homeostat", "homeostat": 1.0, "center_drift": True}},
]
STUDIES["cpu_memory"] = {"base": {**CPU_SMALL, "memory": {"visible_moves": 2}}, "grid": True, "rungs": [3e6],
                         "seeds": [2], "keep": 1.0, "space": {"*": ("choice", CPU_MEMORY_RULES)}}
# CPU depth: 1-3 stacked EI layers, fully visible task
STUDIES["cpu_depth"] = {"base": CPU_SMALL, "grid": True, "rungs": [3e6], "seeds": [2], "keep": 1.0,
                        "space": {"*": ("choice", CPU_MEMORY_RULES), "ei_layers": ("choice", [2, 3])}}

# CPU features: does the hidden-layer rule create features? Frozen reservoir vs learning rules, linear probes on the
# hidden state at the start and the end of the run (probe_analyse.py)
CPU_FEATURE_RULES = [
    {"_meta": {"variant": "reservoir"}, "hidden_rule": {"preset": "reservoir"}},
    {"_meta": {"variant": "proposed"}, "hidden_rule": {"preset": "proposed"}},
    {"_meta": {"variant": "prop_homeo_c"},
     "hidden_rule": {"preset": "proposed_homeostat", "homeostat": 1.0, "center_drift": True}},
    {"_meta": {"variant": "random_eprop"}, "hidden_rule": {"preset": "eprop"}},
]
STUDIES["cpu_features"] = {"base": {**CPU_SMALL, "probe": {"moves": 5000}}, "grid": True, "rungs": [2e6],
                           "seeds": [2], "keep": 1.0, "space": {"*": ("choice", CPU_FEATURE_RULES)}}

# CPU: why is the perturbation rule fast at depth, and how to strengthen it (3 EI layers, monitor + probes)
_HC = {"preset": "proposed_homeostat", "homeostat": 1.0, "center_drift": True}
CPU_DEPTH_WHY_VARIANTS = [
    {"_meta": {"variant": "prop_homeo_c"}, "hidden_rule": _HC},
    {"_meta": {"variant": "drift_homeo_c"}, "hidden_rule": {**_HC, "gradient": 0.0}},
    {"_meta": {"variant": "grad_homeo"}, "hidden_rule": {"preset": "gradient_only_homeostat", "homeostat": 1.0}},
    {"_meta": {"variant": "prop_homeo_c_frozen_ro"}, "hidden_rule": _HC, "train_readout": False},
    {"_meta": {"variant": "random_frozen_ro"}, "hidden_rule": {"preset": "eprop"}, "train_readout": False},
    {"_meta": {"variant": "random"}, "hidden_rule": {"preset": "eprop"}},
    {"_meta": {"variant": "random+drift+homeo"},
     "hidden_rule": {"preset": "eprop_plus_proposed_homeostat", "drift": 0.1, "gradient": 0.0, "homeostat": 1.0,
                     "center_drift": True}},
    {"_meta": {"variant": "node+backprop0.3"}, "hidden_rule": {"preset": "node_proposed", "backprop": 0.3}},
    # what the dropped depth screen still had pending at 3 layers
    {"_meta": {"variant": "proposed"}, "hidden_rule": {"preset": "proposed"}},
    {"_meta": {"variant": "adaptive"}, "hidden_rule": {"preset": "eprop"}, **_ADAPTIVE},
]
STUDIES["cpu_depth_why"] = {"base": {**CPU_SMALL, "ei_layers": 3, "monitor": True, "monitor_every": 5000,
                                     "probe": {"moves": 5000}},
                            "grid": True, "rungs": [3e6], "seeds": [2], "keep": 1.0,
                            "space": {"*": ("choice", CPU_DEPTH_WHY_VARIANTS)}}

# CPU: e-prop at 3 layers with a high firing-rate target, to keep the deep layers active
CPU_DEPTH_EPROP_REG_VARIANTS = [
    {"_meta": {"variant": "random_f100"}, "hidden_rule": {"preset": "eprop"}, "f_target": 100.0, "c_reg": 1e-3},
    {"_meta": {"variant": "adaptive_f100"}, "hidden_rule": {"preset": "eprop"}, **_ADAPTIVE, "f_target": 100.0,
     "c_reg": 1e-3},
]
STUDIES["cpu_depth_eprop_reg"] = {"base": {**CPU_SMALL, "ei_layers": 3, "monitor": True, "monitor_every": 5000,
                                           "probe": {"moves": 5000}},
                                  "grid": True, "rungs": [3e6], "seeds": [2], "keep": 1.0,
                                  "space": {"*": ("choice", CPU_DEPTH_EPROP_REG_VARIANTS)}}

# CPU: the depth-mechanism study with activity-matched networks (the 10 Hz target starved the deep layers of the small
# network): perturbation variants at 40 Hz, e-prop-based variants at 100 Hz (both with c_reg 1e-3)
_F40 = {"f_target": 40.0, "c_reg": 1e-3}
_F100 = {"f_target": 100.0, "c_reg": 1e-3}
CPU_DEPTH_WHY_ACTIVE_VARIANTS = [
    {"_meta": {"variant": "prop_homeo_c_f40"}, "hidden_rule": _HC, **_F40},
    {"_meta": {"variant": "drift_homeo_c_f40"}, "hidden_rule": {**_HC, "gradient": 0.0}, **_F40},
    {"_meta": {"variant": "grad_homeo_f40"}, "hidden_rule": {"preset": "gradient_only_homeostat", "homeostat": 1.0},
     **_F40},
    {"_meta": {"variant": "prop_homeo_c_frozen_ro_f40"}, "hidden_rule": _HC, "train_readout": False, **_F40},
    {"_meta": {"variant": "proposed_f40"}, "hidden_rule": {"preset": "proposed"}, **_F40},
    {"_meta": {"variant": "node+backprop0.3_f40"}, "hidden_rule": {"preset": "node_proposed", "backprop": 0.3}, **_F40},
    {"_meta": {"variant": "random_frozen_ro_f100"}, "hidden_rule": {"preset": "eprop"}, "train_readout": False, **_F100},
    {"_meta": {"variant": "random+drift+homeo_f100"},
     "hidden_rule": {"preset": "eprop_plus_proposed_homeostat", "drift": 0.1, "gradient": 0.0, "homeostat": 1.0,
                     "center_drift": True}, **_F100},
]
STUDIES["cpu_depth_why_active"] = {"base": {**CPU_SMALL, "ei_layers": 3, "monitor": True, "monitor_every": 5000,
                                            "probe": {"moves": 5000}},
                                   "grid": True, "rungs": [3e6], "seeds": [2], "keep": 1.0,
                                   "space": {"*": ("choice", CPU_DEPTH_WHY_ACTIVE_VARIANTS)}}

# CPU depth on an active network: exact toroidal sampling (now the default), excitation-dominated feedforward between
# layers and into the fields (all layers fire from the start, no dead neurons); every rule at its default settings
_ACTIVE_FIELDS = {"conn": {"mean_scale": 0.5}, "conn_i": {"mean_scale": 0.033}}
_ACTIVE_LAYER = {"to_next": {"mean_scale": 0.5}, "to_next_i": {"mean_scale": 0.033}}
_NET3 = {"layers": [_ACTIVE_LAYER, _ACTIVE_LAYER, {}], "fields": _ACTIVE_FIELDS}
_NET1 = {"layers": [{}], "fields": _ACTIVE_FIELDS}
_DEPTH_RULES = [
    {"_meta": {"variant": "prop_homeo_c"}, "hidden_rule": _HC},
    {"_meta": {"variant": "drift_homeo_c"}, "hidden_rule": {**_HC, "gradient": 0.0}},
    {"_meta": {"variant": "grad_homeo"}, "hidden_rule": {"preset": "gradient_only_homeostat", "homeostat": 1.0}},
    {"_meta": {"variant": "prop_homeo_c_frozen_ro"}, "hidden_rule": _HC, "train_readout": False},
    {"_meta": {"variant": "proposed"}, "hidden_rule": {"preset": "proposed"}},
    {"_meta": {"variant": "node+backprop0.3"}, "hidden_rule": {"preset": "node_proposed", "backprop": 0.3}},
    {"_meta": {"variant": "random"}, "hidden_rule": {"preset": "eprop"}},
    {"_meta": {"variant": "random_frozen_ro"}, "hidden_rule": {"preset": "eprop"}, "train_readout": False},
    {"_meta": {"variant": "adaptive"}, "hidden_rule": {"preset": "eprop"}, **_ADAPTIVE},
    {"_meta": {"variant": "random+drift+homeo"},
     "hidden_rule": {"preset": "eprop_plus_proposed_homeostat", "drift": 0.1, "gradient": 0.0, "homeostat": 1.0,
                     "center_drift": True}},
]
_DEPTH_BASE = {**CPU_SMALL, "monitor": True, "monitor_every": 5000, "probe": {"moves": 5000}}
STUDIES["cpu_depth3"] = {"base": {**_DEPTH_BASE, "ei_layers": 3, "network": _NET3}, "grid": True, "rungs": [2e6],
                         "seeds": [2], "keep": 1.0, "space": {"*": ("choice", _DEPTH_RULES)}}
STUDIES["cpu_depth1_ref"] = {"base": {**_DEPTH_BASE, "ei_layers": 1, "network": _NET1}, "grid": True, "rungs": [2e6],
                             "seeds": [2], "keep": 1.0,
                             "space": {"*": ("choice", [_DEPTH_RULES[i] for i in (0, 4, 6, 8)])}}

# CPU: does the proposed rule still compress the representation with local / small-world connectivity?
# (compare with cpu_features: same small network and length, legacy connectivity). Local mode defaults: excitatory-only
# feedforward, field_gain 0.25. On the 6x6 grid sigma 1.75 cells already covers ~45% of a layer, so the medium
# network (12/9, ~13%) is where local vs global differs.
_CONN = {"local": {"toroidal": "local"},
         "global": {"toroidal": "local", "local": {"p_global": 0.1}},
         "global_med": {"toroidal": "local", "local": {"p_global": 0.03}},
         "legacy": {"toroidal": "legacy"}}


def _rule_x_conn(rules, conns):
    return [{**r, **_CONN[c], "_meta": {"variant": f"{r['_meta']['variant']}|{c.split('_')[0]}"}}
            for c in conns for r in rules]


STUDIES["cpu_features_local"] = {"base": {**CPU_SMALL, "probe": {"moves": 5000}, "monitor": True,
                                          "monitor_every": 20000},
                                 "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                                 "space": {"*": ("choice", _rule_x_conn(CPU_FEATURE_RULES, ["local", "global"]))}}
STUDIES["cpu_features_local_med"] = {"base": {**CPU_SMALL, "hid_e": 12, "hid_i": 9, "probe": {"moves": 5000},
                                              "monitor": True, "monitor_every": 20000},
                                     "grid": True, "rungs": [2e6], "seeds": [1], "keep": 1.0,
                                     "space": {"*": ("choice", _rule_x_conn([CPU_FEATURE_RULES[i] for i in (2, 3)],
                                                                            ["legacy", "local", "global_med"]))}}

# The two studies above are superseded (too slow, and on the small network the local rule pooled ~2/3 of the input into
# every first-layer neuron). Small network with locality scaled to the grid: sigma 1 cell (~17% of a 6x6 layer), the
# input sampled (sigma in input cells, fan-in ~118), p_global 0.1 = ~10 long-range inputs on top of ~18 local ones.
_SMALL_LOCAL = {"sigma_cells": 1.0, "input_sigma_ref": "source"}
_CONN["local_s"] = {"toroidal": "local", "local": _SMALL_LOCAL}
_CONN["global_s"] = {"toroidal": "local", "local": {**_SMALL_LOCAL, "p_global": 0.1}}
STUDIES["cpu_features_small"] = {"base": {**CPU_SMALL, "probe": {"moves": 5000}, "monitor": True,
                                          "monitor_every": 20000},
                                 "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                                 "space": {"*": ("choice", _rule_x_conn(CPU_FEATURE_RULES, ["local_s", "global_s"]))}}

# CPU: making the representation the perturbation rule freezes less redundant (small network, current local defaults
# incl. the sheet-referenced sigma; probe + redundancy metrics in probe_analyse.py). Rate target 20 Hz ~ the E rate
# of this network, so that the plastic inhibition decorrelates rather than lowers the rate.
_RED_BASE = {**CPU_SMALL, "toroidal": "local", "local": {"sigma_cells": 1.0, "input_sigma_ref": "source"},
             "probe": {"moves": 5000}, "monitor": True, "monitor_every": 20000}
CPU_REDUNDANCY_VARIANTS = [
    {"_meta": {"variant": "prop_homeo_c"}, "hidden_rule": _HC},
    {"_meta": {"variant": "plastic_inh_1e-6"}, "hidden_rule": _HC, "plastic_inhibition": {"eta": 1e-6, "rate": 20.0}},
    {"_meta": {"variant": "plastic_inh_1e-5"}, "hidden_rule": _HC, "plastic_inhibition": {"eta": 1e-5, "rate": 20.0}},
    {"_meta": {"variant": "inhibition_x2"}, "hidden_rule": _HC,
     "local": {"sigma_cells": 1.0, "input_sigma_ref": "source", "inhibition_scale": 6.0}},
    {"_meta": {"variant": "psi_spread_0.7"}, "hidden_rule": {**_HC, "psi_target_spread": 0.7}},
    {"_meta": {"variant": "plastic_inh_1e-5+psi_spread"}, "hidden_rule": {**_HC, "psi_target_spread": 0.7},
     "plastic_inhibition": {"eta": 1e-5, "rate": 20.0}},
    {"_meta": {"variant": "random_eprop"}, "hidden_rule": {"preset": "eprop"}},
]
STUDIES["cpu_redundancy"] = {"base": _RED_BASE, "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                             "space": {"*": ("choice", CPU_REDUNDANCY_VARIANTS)}}

# CPU: the controls of configs/plastic_inh_gpu on the small network (target 10 Hz as in the strong GPU run)
_PI10 = {"eta": 1e-5, "rate": 10.0}
CPU_PI_VARIANTS = [
    {"_meta": {"variant": "prop_homeo_c_pi10"}, "hidden_rule": _HC, "plastic_inhibition": _PI10},
    {"_meta": {"variant": "prop_homeo_c_pi10_eta1e-6"}, "hidden_rule": _HC,
     "plastic_inhibition": {"eta": 1e-6, "rate": 10.0}},
    {"_meta": {"variant": "prop_homeo_c_pi_cov"}, "hidden_rule": _HC,
     "plastic_inhibition": {"eta": 1e-5, "mode": "covariance"}},
    {"_meta": {"variant": "reservoir_pi10"}, "hidden_rule": {"preset": "reservoir"}, "plastic_inhibition": _PI10},
    {"_meta": {"variant": "random_eprop_pi10"}, "hidden_rule": {"preset": "eprop"}, "plastic_inhibition": _PI10},
    {"_meta": {"variant": "prop_homeo_c_creg1e-2"}, "hidden_rule": _HC, "c_reg": 1e-2},
]
STUDIES["cpu_plastic_inh"] = {"base": _RED_BASE, "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                              "space": {"*": ("choice", CPU_PI_VARIANTS)}}

# CPU: plastic inhibition works on the GPU only with legacy / matched connectivity. Same small network: legacy,
# matched, and local at the legacy weight scale (weight_fan_in = the requested fan-in 50), with plastic inhibition.
_PI_CONN_BASE = {**CPU_SMALL, "probe": {"moves": 5000}, "monitor": True, "monitor_every": 20000}
_LOCAL_S = {"sigma_cells": 1.0, "input_sigma_ref": "source"}
CPU_PI_CONN_VARIANTS = [
    {"_meta": {"variant": "legacy"}, "toroidal": "legacy", "hidden_rule": _HC},
    {"_meta": {"variant": "legacy_pi10"}, "toroidal": "legacy", "hidden_rule": _HC, "plastic_inhibition": _PI10},
    {"_meta": {"variant": "matched_pi10"}, "toroidal": "matched", "hidden_rule": _HC, "plastic_inhibition": _PI10},
    {"_meta": {"variant": "local_w50_pi10"}, "toroidal": "local", "local": {**_LOCAL_S, "weight_fan_in": 50},
     "hidden_rule": _HC, "plastic_inhibition": _PI10},
    {"_meta": {"variant": "local_w50"}, "toroidal": "local", "local": {**_LOCAL_S, "weight_fan_in": 50},
     "hidden_rule": _HC},
]
STUDIES["cpu_pi_connectivity"] = {"base": _PI_CONN_BASE, "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                                  "space": {"*": ("choice", CPU_PI_CONN_VARIANTS)}}

# CPU: Dale's law with locally aware rewiring (small network, legacy connectivity, plain proposed rule)
_DALE_BASE = {**CPU_SMALL, "toroidal": "legacy", "probe": {"moves": 5000}, "monitor": True, "monitor_every": 10000}
_P = {"preset": "proposed"}
_DL = {"every_episodes": 1, "local": True}
CPU_DALE_VARIANTS = [
    {"_meta": {"variant": "proposed"}, "hidden_rule": _P},
    {"_meta": {"variant": "proposed_dale_local"}, "hidden_rule": _P, "dale": _DL},
    {"_meta": {"variant": "proposed_dale_uniform"}, "hidden_rule": _P, "dale": {**_DL, "local": False}},
    {"_meta": {"variant": "proposed_pi"}, "hidden_rule": _P, "plastic_inhibition": _PI10},
    {"_meta": {"variant": "proposed_pi_dale_local"}, "hidden_rule": _P, "plastic_inhibition": _PI10, "dale": _DL},
]
STUDIES["cpu_dale"] = {"base": _DALE_BASE, "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                       "space": {"*": ("choice", CPU_DALE_VARIANTS)}}

# CPU: decorrelation without lowering activity -- covariance plastic inhibition whose total per neuron is held fixed
# (heterosynaptic normalisation), so it only redistributes inhibition; Dale with local rewiring throughout
_DEC_BASE = {**_DALE_BASE, "dale": _DL}
_COV = {"eta": 1e-5, "mode": "covariance"}
_CREG30 = {"c_reg": 1e-3, "f_target": 30.0}
CPU_DECORR_VARIANTS = [
    {"_meta": {"variant": "base"}, "hidden_rule": _P},
    {"_meta": {"variant": "cov"}, "hidden_rule": _P, "plastic_inhibition": _COV},
    {"_meta": {"variant": "cov_norm"}, "hidden_rule": _P, "plastic_inhibition": {**_COV, "normalise": True}},
    {"_meta": {"variant": "cov_norm_eta1e-4"}, "hidden_rule": _P,
     "plastic_inhibition": {**_COV, "eta": 1e-4, "normalise": True}},
    {"_meta": {"variant": "cov_norm_creg30"}, "hidden_rule": _P, "plastic_inhibition": {**_COV, "normalise": True},
     **_CREG30},
    {"_meta": {"variant": "creg30"}, "hidden_rule": _P, **_CREG30},
]
STUDIES["cpu_decorr"] = {"base": _DEC_BASE, "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                         "space": {"*": ("choice", CPU_DECORR_VARIANTS)}}

# CPU: the local version of the normalisation -- synaptic scaling from the neuron's own received inhibition
# (compare with cpu_decorr's base and cov_norm_eta1e-4: identical base config and seeds, runs are deterministic)
CPU_DECORR_LOCAL_VARIANTS = [
    {"_meta": {"variant": "cov_scale_eta1e-4"}, "hidden_rule": _P,
     "plastic_inhibition": {**_COV, "eta": 1e-4, "scaling": 1e-3}},
    {"_meta": {"variant": "cov_scale_eta1e-4_s1e-2"}, "hidden_rule": _P,
     "plastic_inhibition": {**_COV, "eta": 1e-4, "scaling": 1e-2}},
    {"_meta": {"variant": "cov_scale_eta1e-3"}, "hidden_rule": _P,
     "plastic_inhibition": {**_COV, "eta": 1e-3, "scaling": 1e-3}},
]
STUDIES["cpu_decorr_local"] = {"base": _DEC_BASE, "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                               "space": {"*": ("choice", CPU_DECORR_LOCAL_VARIANTS)}}

# CPU: local scaling with its strength matched to the redistribution rate
CPU_DECORR_MATCHED_VARIANTS = [
    {"_meta": {"variant": "cov_scale_eta1e-3_s1e-2"}, "hidden_rule": _P,
     "plastic_inhibition": {**_COV, "eta": 1e-3, "scaling": 1e-2}},
    {"_meta": {"variant": "cov_scale_eta3e-4_s3e-3"}, "hidden_rule": _P,
     "plastic_inhibition": {**_COV, "eta": 3e-4, "scaling": 3e-3}},
]
STUDIES["cpu_decorr_matched"] = {"base": _DEC_BASE, "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                                 "space": {"*": ("choice", CPU_DECORR_MATCHED_VARIANTS)}}

# CPU: decorrelation as room for exploration -- targeted, bounded inhibition (covariance + local scaling) plus a weak
# homeostat whose target is each neuron's own psibar after the warm-up (redundant neurons are suppressed by the
# inhibition and pushed by the homeostat to find unexplained input). All local.
_SCALE = {**_COV, "eta": 1e-4, "scaling": 1e-3}
_HOMEO_W = {"preset": "proposed_homeostat", "psi_target_warmup": 3000.0}
CPU_EXPLORE_VARIANTS = [
    {"_meta": {"variant": "scale_homeo0.3"}, "hidden_rule": {**_HOMEO_W, "homeostat": 0.3},
     "plastic_inhibition": _SCALE},
    {"_meta": {"variant": "scale_homeo1"}, "hidden_rule": {**_HOMEO_W, "homeostat": 1.0},
     "plastic_inhibition": _SCALE},
    {"_meta": {"variant": "homeo0.3_only"}, "hidden_rule": {**_HOMEO_W, "homeostat": 0.3}},
    {"_meta": {"variant": "scale_slow"}, "hidden_rule": _P, "plastic_inhibition": {**_SCALE, "tau_mean": 10000.0}},
]
STUDIES["cpu_explore"] = {"base": _DEC_BASE, "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                          "space": {"*": ("choice", CPU_EXPLORE_VARIANTS)}}

# CPU: a local decorrelation reward (LocalObjectives.decorr: penalises spiking in step with the received inhibition),
# driving every synapse of the rule through the local policy-gradient route, alone and with matched scaling
_DEC_LOCAL = lambda c: {"preset": "proposed", "local": {"route": "GRADIENT_INSTANT", "dv": 0.0, "vreg": 0.0,
                                                        "rate": 0.0, "decorr": c}}
_SCALE_M = {**_COV, "eta": 1e-3, "scaling": 1e-2}
CPU_DECORR_REWARD_VARIANTS = [
    {"_meta": {"variant": "decorr0.1"}, "hidden_rule": _DEC_LOCAL(0.1)},
    {"_meta": {"variant": "decorr1"}, "hidden_rule": _DEC_LOCAL(1.0)},
    {"_meta": {"variant": "scale+decorr0.1"}, "hidden_rule": _DEC_LOCAL(0.1), "plastic_inhibition": _SCALE_M},
    {"_meta": {"variant": "scale+decorr1"}, "hidden_rule": _DEC_LOCAL(1.0), "plastic_inhibition": _SCALE_M},
]
STUDIES["cpu_decorr_reward"] = {"base": _DEC_BASE, "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                                "space": {"*": ("choice", CPU_DECORR_REWARD_VARIANTS)}}

# CPU: 5-layer training from the architecture search's winner (narrow feed-forward 0.45 cells, 6x6 fields with a
# narrow projection, layer-wise rate calibration folded into the weight scales) vs legacy and the local default
import json as _json
from pathlib import Path as _Path
_WIN = _Path("/home/user/repos/personal/analysis/reservoir_sweep2/ff0.45_field6_narrow-cal/result.json")
_WIN_CFG = _json.loads(_WIN.read_text())["snake_config"] if _WIN.exists() else {}
_D5_BASE = {**CPU_SMALL, "ei_layers": 5, "probe": {"moves": 5000}, "monitor": True, "monitor_every": 10000}
_ARCH = {
    "legacy": {"toroidal": "legacy"},
    "local": {"toroidal": "local", "local": {"sigma_cells": 1.0, "input_sigma_ref": "source"}},
    "winner": {k: v for k, v in _WIN_CFG.items() if k not in ("ei_layers", "hid_e", "hid_i", "fan_in")},
}
_RULES5 = {"prop_homeo_c": _HC, "proposed": _P}
CPU_DEPTH5_ARCH_VARIANTS = [{"_meta": {"variant": f"{r}|{a}"}, "hidden_rule": rule, **arch}
                            for a, arch in _ARCH.items() for r, rule in _RULES5.items()]
STUDIES["cpu_depth5_arch"] = {"base": _D5_BASE, "grid": True, "rungs": [2e6], "seeds": [2], "keep": 1.0,
                              "space": {"*": ("choice", CPU_DEPTH5_ARCH_VARIANTS)}}


# ---- arm (per-step two-link arm, CPU): our rule vs e-prop, same head --------------------------------------------
# Both candidates share the head: surrogate-trained motor pools (e-prop's exact per-joint Gaussian score through the
# pool membership, centred TD), so only the hidden layers' credit differs. Network: the v057 volume (the search's most
# stable small volume), arm drive calibrated (input x3, field gain 2.0: motor spikes in ~95% of windows).
# Same budget and 4 dimensions each: learning rate and the head's sigma shared; two rule-specific ones each.
import json as _json
from pathlib import Path as _Path
ARM_BASE = _json.loads((_Path(__file__).resolve().parent.parent / "configs" / "arm_2026-11-16" /
                        "arm_v057_base.json").read_text())
_ARM_HEAD = {"surrogate_sigma": 0.1}
_ARM_SCHEDULE = {"n": 12, "rungs": [5e5, 1.5e6, 3e6], "seeds": [1, 2, 2], "keep": 1 / 3,
                 "gates": {"max_hz": 300}}
ARM_LR = ("log", 3e-7, 3e-5)
ARM_SIGMA = ("log", 0.05, 0.5)
STUDIES["arm_ours"] = {
    **_ARM_SCHEDULE,
    "base": {**ARM_BASE,
             "headless": {**ARM_BASE["headless"], **_ARM_HEAD,
                          "motor_rule": {"eprop": 1.0, "drift": 0.0, "gradient": 0.0, "local": None,
                                         "eprop_center_td": True}},
             "hidden_rule": {"preset": "proposed", "gradient": 0.0, "drift": 1.0, "center_drift": False,
                             "local": {"route": "GRADIENT_INSTANT", "dv": 0.0, "vreg": 0.0, "rate": 0.0,
                                       "decorr": 0.001, "contrast": 1.0, "contrast_route": "GRADIENT_TRACE"}}},
    "space": {"lr": ARM_LR, "headless.surrogate_sigma": ARM_SIGMA,
              "hidden_rule.log_syn_sigma": WEIGHT_NOISE, "hidden_rule.local.contrast": ("log", 0.3, 3.0)},
}
STUDIES["arm_eprop"] = {
    **_ARM_SCHEDULE,
    "base": {**ARM_BASE, "c_reg": 1e-4,
             "headless": {**ARM_BASE["headless"], **_ARM_HEAD},
             "hidden_rule": {"preset": "eprop", "eprop_center_td": True}},
    "space": {"lr": ARM_LR, "headless.surrogate_sigma": ARM_SIGMA,
              "c_reg": ("log", 1e-5, 1e-2), "hidden_rule.eprop_value": ("log", 0.03, 1.0)},
}

# ---- arm (2026-11-17): two-link arm, hand-centred view, motor pools with the exact Beta surrogate ---------------
# Both rules: the same body (8 x 4 pools trained only by the surrogate's exact gradient, centred TD), task and
# curriculum; 9 / 8 searched genes. Intrinsic plasticity is a gene for both (on / off, target, rate): on/off is the
# last key, so "off" overrides the sampled IP values. Score: mean progress toward the target per move-log window
# (displacement x cosine) over the last third: at 0.5M steps it predicts the final curriculum level (rank correlation
# 0.73) and the final progress (0.90) in 13 earlier arm runs. It replaced the cosine alone (2026-11-17), which ranked
# slow arms that only point at the target (e-prop, level ~0.03) with ones that reach (ours, level 0.21). The base point (config 0) is the hand-tuned recipe.
ARM2_BASE = _json.loads((_Path(__file__).resolve().parent.parent / "configs" / "arm_2026-11-17" /
                         "arm_hand_beta_base.json").read_text())
_IP = {"eta": 1e-5, "psi_target": 0.07}
_IP_GENES = {"intrinsic_plasticity.psi_target": ("lin", 0.02, 0.2),
             "intrinsic_plasticity.eta": ("log", 1e-6, 1e-4),
             "*": ("choice", [{}, {"intrinsic_plasticity": None}])}
# First rung: 57 configurations (~8 h at 2 jobs, about the second rung's wall time; ~60 samples give a 95% chance of
# one in the top 5%), promoting a fixed 8 then 3. The first 24 Sobol points are those of the earlier n = 24 schedule.
_ARM2_SCHEDULE = {"n": 57, "rungs": [5e5, 1.5e6, 3e6], "seeds": [1, 2, 2], "keep": [8, 3], "score": "arm_progress",
                  "gates": {"max_hz": 300}}
STUDIES["arm2_ours"] = {
    **_ARM2_SCHEDULE,
    "base": {**ARM2_BASE, "lr": 1e-5, "c_reg": 0.0, "intrinsic_plasticity": _IP,
             # the motor pools' rule derives from the hidden rule: their e-prop-only rule has no drift / G to centre
             "headless": {**ARM2_BASE["headless"],
                          "motor_rule": {**ARM2_BASE["headless"]["motor_rule"], "center_drift": False,
                                         "center_gradient": False}},
             "hidden_rule": {"preset": "proposed", "drift": 1.0, "gradient": 1.0, "center_drift": True,
                             "center_gradient": True,
                             "local": {"route": "GRADIENT_INSTANT", "dv": 0.0, "vreg": 0.1, "rate": 0.1,
                                       "decorr": 0.1, "contrast": 1.0, "contrast_route": "GRADIENT_TRACE"}}},
    "space": {"lr": ("log", 2e-6, 5e-5), "hidden_rule.log_syn_sigma": WEIGHT_NOISE,
              "hidden_rule.local.vreg": ("log", 1e-3, 1.0), "hidden_rule.local.rate": ("log", 1e-3, 1.0),
              "hidden_rule.local.decorr": ("log", 1e-4, 1.0), "hidden_rule.local.contrast": ("log", 0.1, 3.0),
              **_IP_GENES},
}
STUDIES["arm2_eprop"] = {
    **_ARM2_SCHEDULE,
    "base": {**ARM2_BASE, "lr": 1e-5, "c_reg": 1e-2, "f_target": 10.0, "intrinsic_plasticity": _IP,
             "headless": {**ARM2_BASE["headless"], "motor_rule": None},
             "hidden_rule": {"preset": "eprop", "eprop_center_td": True, "vreg_gradient": 1e-2}},
    "space": {"lr": ("log", 2e-6, 5e-5), "c_reg": ("log", 1e-4, 1e-1),
              "hidden_rule.vreg_gradient": ("log", 1e-4, 1e-1), "f_target": ("lin", 10.0, 60.0),
              "hidden_rule.eprop_value": ("log", 0.03, 1.0), **_IP_GENES},
}

# ---- deep Snake on the GPU, started from the arm winners (2026-11-17) --------------------------------------------
# sampler "mutate": config 0 is the parent (the arm study's winner, its genes applied to the Snake base config), the
# others mutants. Genes expected to depend on depth / fan-in / task mutate often and far, those expected to transfer
# (properties of the rule) rarely. Fill SNAKE_GPU_BASE with the 5L / 7L headless config, then e.g.
#   STUDIES["snake_ours"] = {"sampler": "mutate", "parent_from": "<arm root>/ours/arm2_ours/best.json",
#                            "mutate": MUTATE_OURS, "space": STUDIES["arm2_ours"]["space"], "base": {...}, ...}
_HIGH, _MED, _LOW = (0.7, 0.7), (0.35, 0.5), (0.1, 0.3)     # (probability, step: log-normal s.d. / range fraction)
MUTATE_OURS = {"lr": _HIGH, "hidden_rule.log_syn_sigma": (0.7, 0.15),
               "hidden_rule.local.vreg": _MED, "hidden_rule.local.rate": _MED, "hidden_rule.local.decorr": _MED,
               "intrinsic_plasticity.psi_target": (0.35, 0.15), "intrinsic_plasticity.eta": _MED,
               "hidden_rule.local.contrast": _LOW, "*": (0.1, 0)}
MUTATE_EPROP = {"lr": _HIGH, "c_reg": _HIGH, "hidden_rule.vreg_gradient": _HIGH, "f_target": (0.7, 0.15),
                "intrinsic_plasticity.psi_target": (0.35, 0.15), "intrinsic_plasticity.eta": _MED,
                "hidden_rule.eprop_value": _LOW, "*": (0.1, 0)}

# ---- arm on the GPU (2026-11-23): ours with the Beta surrogate, full-length runs only ----------------------------
# The arm2 studies screened at 0.5M-3M steps (a 30M run's first 2-10%), which favoured whatever learned fastest early
# (high learning rates). The device arm (rl/envs/arm_gpu.py) runs a 30M-step run in ~25 min, so every run here is
# full length: 24 configurations x 30M x 1 seed, then the best 4 with 2 more seeds (the first seed is reused).
# Score (sweep.arm_device_score), over the last third: curriculum level first, then reaches, and low firing rates.
# Base point (config 0): configs/arm_reach_2026-11-23/arm_ours_beta_device.json (hidden rule ours, motor pools the
# e-prop motor rule x the Beta score; level 1 at segment ~4,100, 7.0 reaches per segment at the end).
ARM_DEV_BASE = _json.loads((_Path(__file__).resolve().parent.parent / "configs" / "arm_reach_2026-11-23" /
                            "arm_ours_beta_device.json").read_text())
ARM_DEV_BASE.pop("_meta", None)
ARM_DEV_BASE["visualize"] = False
ARM_DEV_BASE["arm"] = {**ARM_DEV_BASE["arm"], "record_every": 1000, "record_dir": "outputs/arm_episodes"}
ARM_DEV_BASE["headless"] = {**ARM_DEV_BASE["headless"], "motor_optimiser": {"lr": ARM_DEV_BASE["lr"]}}
STUDIES["arm_dev_ours"] = {
    "base": ARM_DEV_BASE,
    "n": 24, "rungs": [3e7, 3e7], "seeds": [1, 3], "keep": [4], "window": 1 / 3, "score": "arm_device",
    "gates": {"max_hz": 300},
    "space": {"lr": ("log", 2e-6, 5e-5),
              "headless.motor_optimiser.lr": ("log", 3e-6, 1e-4),
              "hidden_rule.log_syn_sigma": ("lin", -7.0, -2.0),
              "headless.beta_scale": ("log", 20.0, 100.0),
              "hidden_rule.local.vreg": ("log", 1e-3, 1.0), "hidden_rule.local.rate": ("log", 1e-3, 1.0),
              "hidden_rule.local.decorr": ("log", 1e-4, 1.0), "hidden_rule.local.contrast": ("log", 0.1, 3.0),
              "intrinsic_plasticity.psi_target": ("lin", 0.02, 0.12),
              "intrinsic_plasticity.eta": ("log", 1e-6, 3e-5),
              "*": ("choice", [{}, {"intrinsic_plasticity": None}])},
}


# the same search for e-prop (Beta surrogate on the device): same lr / motor lr / beta ranges and schedule as
# arm_dev_ours; e-prop's own regularisers (rate c_reg + f_target, vreg_gradient, eprop_value) in place of the local
# objectives, IP and the perturbation scale
ARM_DEV_EPROP_BASE = _json.loads((_Path(__file__).resolve().parent.parent / "configs" / "arm_reach_2026-11-23" /
                                  "arm_eprop_beta_device.json").read_text())
ARM_DEV_EPROP_BASE.pop("_meta", None)
ARM_DEV_EPROP_BASE["visualize"] = False
ARM_DEV_EPROP_BASE["arm"] = {**ARM_DEV_EPROP_BASE["arm"], "record_every": 1000, "record_dir": "outputs/arm_episodes"}
ARM_DEV_EPROP_BASE["headless"] = {**ARM_DEV_EPROP_BASE["headless"],
                                  "motor_optimiser": {"lr": ARM_DEV_EPROP_BASE["lr"]}}
STUDIES["arm_dev_eprop"] = {
    "base": ARM_DEV_EPROP_BASE,
    "n": 24, "rungs": [3e7, 3e7], "seeds": [1, 3], "keep": [4], "window": 1 / 3, "score": "arm_device",
    "gates": {"max_hz": 300},
    "space": {"lr": ("log", 2e-6, 5e-5),
              "headless.motor_optimiser.lr": ("log", 3e-6, 1e-4),
              "headless.beta_scale": ("log", 20.0, 100.0),
              "c_reg": ("log", 1e-3, 1e-1), "f_target": ("lin", 5.0, 30.0),
              "hidden_rule.vreg_gradient": ("log", 1e-3, 1.0),
              "hidden_rule.eprop_value": ("lin", 0.3, 1.0)},
}


# ------------------------------------------------------------------------------------------------------------------
# genetic searches (hpo/evolve.py): steady state, elites re-seeded, until convergence
# ------------------------------------------------------------------------------------------------------------------
EVOLVE = {}

_L2 = _json.loads((_Path(__file__).resolve().parent.parent / "configs" / "arch_2026-11-24" /
                   "arm_local2L_pooled_hebbpsi.json").read_text())
_L2.pop("_meta", None)
_L2.update(visualize=False, monitor=False, probe=None, optimiser="adabelief")   # explicit (the default anyway)
_L2["arm"] = {**_L2["arm"], "record_every": 0}
_L2["headless"] = {**_L2["headless"], "motor_optimiser": {"lr": _L2["lr"]}}
_L2["intrinsic_plasticity"] = {"eta": 2e-6, "psi_target": 0.07, "decay": 0.999, "max_bias": 1.0}   # gated by "*ip"
EVOLVE["ours_2L"] = {
    # the 2-layer local arm (no global connections, short relays: the readout alone cannot learn it), no surrogate:
    # ours in the hidden layers, the Hebbian term on the motor pools. Score: arm_device over the last half of 10M steps
    # (10 level + reaches / 12 - rate penalty above 15 Hz), mean over 3 paired seeds for the elites.
    "base": _L2, "budget": 1e7, "screen_budget": 5e6, "screen_top": 10, "window": 0.5, "score": "arm_device", "seeds": 3, "elite": 5, "random": 16,
    "p_random": 0.3, "p_cross": 0.2, "patience": 40, "tol": 0.01, "rng_seed": 0,
    "gates": {"max_hz": 120, "hz_after": 0.2, "timeout_s": 3 * 3600},
    "space": {
        "lr": ("log", 5e-6, 2e-4),
        "hidden_rule.log_syn_sigma": ("lin", -7.0, -3.0),
        "hidden_rule.gradient": ("lin", 0.05, 1.5),
        "hidden_rule.center_drift": ("choice", [False, True]),
        "hidden_rule.center_gradient": ("choice", [False, True]),
        "hidden_rule.local.vreg": ("log", 1e-3, 1.0),
        "hidden_rule.local.rate": ("log", 1e-3, 1.0),
        "hidden_rule.local.decorr": ("log", 1e-3, 1.0),
        "hidden_rule.local.contrast": ("log", 0.1, 3.0),
        "intrinsic_plasticity.eta": ("log", 3e-7, 3e-5),
        "intrinsic_plasticity.psi_target": ("lin", 0.02, 0.12),
        "*ip": ("choice", [{}, {"intrinsic_plasticity": None}]),
        "headless.motor_optimiser.lr": ("log", 5e-6, 2e-4),
        "headless.motor_optimiser.epsilon": ("log", 1e-8, 0.05),
        "headless.motor_rule.log_syn_sigma": ("lin", -7.0, -3.0),
        "headless.motor_rule.trace_lambda": ("lin", 0.85, 0.995),
        "headless.motor_rule.hebb_gate": ("choice", ["none", "psi"]),
        "headless.motor_rule.hebb_decay": ("choice", [0.99, 0.999, 0.9999]),
        "*pool": ("choice", [{}, {"headless": {"pool_credit": False, "motor_rule": {"pool_noise_inject": False}}}]),
        "headless.gain": ("lin", 0.7, 3.0),
        "headless.joints_decay": ("lin", 0.9, 0.99),
        # motor rule
        "headless.motor_rule.drift": ("lin", 0.0, 1.0),
        "headless.motor_rule.center_drift": ("choice", [True, False]),
        "headless.motor_rule.explore_noise": ("lin", 0.0, 0.1),
        "*motor_local": ("choice", [{}, {"headless": {"motor_rule": {"local": {
            "route": "GRADIENT_INSTANT", "dv": 0.0, "vreg": 0.01, "rate": 0.01, "decorr": 0.0, "contrast": 0.0}}}}]),
        "headless.joints_balance": ("log", 1e-6, 1e-3),
        # motor optimiser
        "headless.motor_optimiser.type": ("choice", ["adabelief", "adam"]),
        "headless.motor_optimiser.betas": ("choice", [[0.9, 0.999], [0.95, 0.9999], [0.99, 0.99999]]),
        # critic
        "gamma_env": ("lin", 0.6, 0.95),
        "td_lambda_env": ("lin", 0.8, 0.98),
        # hidden rule
        "hidden_rule.drift": ("lin", 0.3, 1.5),
        "hidden_rule.hebb": ("lin", 0.0, 0.5),
        "hidden_rule.hebb_gate": ("choice", ["none", "psi"]),
        "hidden_rule.trace_lambda": ("lin", 0.95, 0.999),
        "c_reg": ("log", 1e-4, 0.1),
        "f_target": ("lin", 5.0, 25.0),
        "optimiser_betas": ("choice", [[0.9, 0.999], [0.95, 0.9999], [0.99, 0.99999]]),
        "optimiser": ("choice", ["adabelief", "adam"]),          # the main optimiser (hidden layers, heads)
    },
    "seed_genome": {   # the psi-gated run (0.41 final, steady): its own values
        "lr": 5e-5, "hidden_rule.log_syn_sigma": -4.5, "hidden_rule.gradient": 1.0,
        "hidden_rule.center_drift": False, "hidden_rule.center_gradient": False,
        "hidden_rule.local.vreg": 1e-3, "hidden_rule.local.rate": 1e-3, "hidden_rule.local.decorr": 0.1,
        "hidden_rule.local.contrast": 1.5, "intrinsic_plasticity.eta": 2e-6, "intrinsic_plasticity.psi_target": 0.07,
        "*ip": {"intrinsic_plasticity": None}, "headless.motor_optimiser.lr": 5e-5,
        "headless.motor_optimiser.epsilon": 1e-8, "headless.motor_rule.log_syn_sigma": -5.0,
        "headless.motor_rule.trace_lambda": 0.97, "headless.motor_rule.hebb_gate": "psi",
        "headless.motor_rule.hebb_decay": 0.999, "*pool": {}, "headless.gain": 1.0, "headless.joints_decay": 0.97,
        "headless.motor_rule.drift": 0.0, "headless.motor_rule.center_drift": True,
        "headless.motor_rule.explore_noise": 0.0, "*motor_local": {}, "headless.joints_balance": 1e-4,
        "headless.motor_optimiser.type": "adabelief", "headless.motor_optimiser.betas": [0.99, 0.99999],
        "gamma_env": 0.8, "td_lambda_env": 0.95, "hidden_rule.drift": 1.0, "hidden_rule.hebb": 0.0, "hidden_rule.hebb_gate": "none",
        "hidden_rule.trace_lambda": 0.998291684, "c_reg": 1e-4, "f_target": 10.0, "optimiser_betas": [0.99, 0.99999], "optimiser": "adabelief"},
}
_S1 = EVOLVE["ours_2L"]["seed_genome"]
EVOLVE["ours_2L"]["seed_genomes"] = [
    _S1,
    # the user's fast psi-gated interactive run (level 0.25 by segment 533): hidden noise -5, vreg / rate 0.01,
    # contrast 1 (lr and centring as in the user's earlier configs: 5e-5, uncentred)
    {**_S1, "hidden_rule.log_syn_sigma": -5.0, "hidden_rule.local.vreg": 0.01, "hidden_rule.local.rate": 0.01,
     "hidden_rule.local.contrast": 1.0},
    # the plain-hebb pooled run (level 0.1 by segment 412, max 0.48): the psi gate off
    {**_S1, "headless.motor_rule.hebb_gate": "none"},
]


# the same search on the EXTENDED curriculum (knee 0.75: the old level 1.0 is 0.75; level 1.0 = radius 0.01, slack 1.0,
# no extra steps: essentially oracle-only), seeded with the top 10 of ours_2L (hpo/evolve/ours_2L_top10.json)
_L2K = _json.loads(_json.dumps(EVOLVE["ours_2L"]["base"]))
_L2K["arm"] = {**_L2K["arm"], "curriculum": {**(_L2K["arm"].get("curriculum") or {}),
                                             "knee": 0.75, "radius1": 0.01, "slack1": 1.0, "min_steps1": 0}}
_TOP10 = _json.loads((_Path(__file__).resolve().parent / "evolve" / "ours_2L_top10.json").read_text())["genomes"] \
    if (_Path(__file__).resolve().parent / "evolve" / "ours_2L_top10.json").exists() else []
EVOLVE["ours_2L_v2"] = {**EVOLVE["ours_2L"], "base": _L2K, "seed_genomes": _TOP10, "seed_genome": None,
                        "random": 10, "rng_seed": 1, "batch": 20, "min_generations": 10}
# 2026-11-25: widened where the top 15 sat on a bound (psi_target 0.022 / 0.02, decorr 0.0011 / 0.001 - 1e-6 is
# effectively off, motor trace_lambda 0.855 / 0.85, joints_decay 0.914 / 0.9, f_target 23.8 / 25)
EVOLVE["ours_2L_v2"]["space"] = {**EVOLVE["ours_2L"]["space"],
                                 "intrinsic_plasticity.psi_target": ("lin", 0.005, 0.12),
                                 "hidden_rule.local.decorr": ("log", 1e-6, 1.0),
                                 "headless.motor_rule.trace_lambda": ("lin", 0.7, 0.995),
                                 "headless.joints_decay": ("lin", 0.8, 0.99),
                                 "f_target": ("lin", 5.0, 40.0),
                                 "*decorr_off": ("choice", [{}, {"hidden_rule": {"local": {"decorr": 0.0}}}])}


# ------------------------------------------------------------------------------------------------ architecture gap
# 2026-11-26: with the search's motor settings the motor pools alone (hidden layers frozen) reach level ~0.77 on the
# 2L local arch (ours: 0.89), so the arch is not hard enough to show what hidden learning adds. arch_gap searches the
# ARCHITECTURE (rule fixed: ours_2L_v2's g0155) for the largest gap between ours and the same network with its hidden
# layers frozen (a "pair" study: every evaluation runs both on the same seed, score = ours - control, minus the
# shortfall below a floor so a gap cannot come from both failing). Genes: depth, widths, motor-pool size, and the
# locality / strength of the forward, recurrent, input and readout connections.
_GAP_BASE_P = _Path(__file__).resolve().parent / "evolve" / "gap_base_g0155.json"
if _GAP_BASE_P.exists():
    _GB = _json.loads(_GAP_BASE_P.read_text())
    _L1 = _GB["network"]["layers"][0]
    _depth = lambda n: {} if n == 2 else {"ei_layers": n, "network": {"layers": [dict(_L1) for _ in range(n - 1)] + [{}]}}
    EVOLVE["arch_gap"] = {
        "base": _GB, "budget": 1e7, "screen_budget": 5e6, "screen_top": 6, "window": 0.5, "score": "arm_device",
        "seeds": 2, "elite": 4, "random": 10, "p_random": 0.3, "p_cross": 0.2, "batch": 10, "min_generations": 3,
        "patience": 20, "tol": 0.02, "rng_seed": 0,
        "gates": {"max_hz": 120, "hz_after": 0.2, "timeout_s": 4 * 3600},
        "pair": {"freeze_hidden": True, "floor": 5.0, "floor_weight": 1.0, "ctrl_fail_score": 0.0},
        "space": {
            "*depth": ("choice", [_depth(2), _depth(3), _depth(4)]),
            "hid_e": ("choice", [12, 16, 20, 28]),
            "hid_i": ("choice", [9, 12, 15, 21]),
            "network.fields.shape": ("choice", [8, 11, 15, 20]),
            "network.fields.conn.sigma_cells": ("lin", 0.3, 1.5),
            "network.fields.conn.mean_scale": ("log", 0.4, 4.0),
            "network.layers.*.to_next.sigma_cells": ("lin", 0.3, 1.5),
            "network.layers.*.to_next.mean_scale": ("log", 0.5, 5.0),
            "local.sigma_cells": ("lin", 0.4, 1.5),
            "local.p_max": ("lin", 0.15, 1.0),
            "local.inhibition_scale": ("log", 2.0, 15.0),
            "local.input_sigma_cells": ("lin", 0.5, 2.5),
            "network.input.mean_scale": ("log", 0.15, 1.5),
        },
        # the current arch first (its gap is the number to beat: ~9.5 - 8.1 at 10M)
        "seed_genome": {"*depth": {}, "hid_e": 20, "hid_i": 15, "network.fields.shape": 15,
                        "network.fields.conn.sigma_cells": 0.6, "network.fields.conn.mean_scale": 1.3,
                        "network.layers.*.to_next.sigma_cells": 0.6,
                        "network.layers.*.to_next.mean_scale": _L1["to_next"]["mean_scale"],
                        "local.sigma_cells": _GB["local"]["sigma_cells"], "local.p_max": _GB["local"]["p_max"],
                        "local.inhibition_scale": _GB["local"]["inhibition_scale"],
                        "local.input_sigma_cells": _GB["local"]["input_sigma_cells"],
                        "network.input.mean_scale": _GB["network"]["input"]["mean_scale"]},
    }


# ------------------------------------------------------------------------------------------------ drift alone
# 2026-11-26: in the hidden_only setting (motor pools frozen: only the hidden layers learn) drift as the only
# task-directed hidden term reached level ~0.1 and faded (gradient alone ~0.6, contrast alone ~0.5, none ~0.01).
# Drift is activity selection (a deterministic reward-gated update: it consolidates the activity that preceded good
# states and randomises the rest) with no update direction of its own. drift_hidden searches for a network and
# settings it can train on its own: drift's own genes plus the architecture genes of arch_gap. Gradient, contrast
# and hebb stay at 0; the motor pools stay frozen (motor optimiser lr 0); the value field learns.
_DRIFT_BASE_P = _Path(__file__).resolve().parent.parent / "configs" / "ablate_hidden_2026-11-26" / "drift_only_s0.json"
if _DRIFT_BASE_P.exists():
    _DB = _json.loads(_DRIFT_BASE_P.read_text())
    for _k in ("seed", "csv_prefix", "max_timesteps", "min_episodes", "repetition"):
        _DB.pop(_k, None)
    _DL1 = _DB["network"]["layers"][0]
    _ddepth = lambda n: {} if n == 2 else {"ei_layers": n, "network": {"layers": [dict(_DL1) for _ in range(n - 1)] + [{}]}}
    EVOLVE["drift_hidden"] = {
        "base": _DB, "budget": 1e7, "screen_budget": 5e6, "screen_top": 6, "window": 0.5, "score": "arm_device",
        "seeds": 2, "elite": 4, "random": 16, "p_random": 0.3, "p_cross": 0.2, "batch": 12, "min_generations": 3,
        "patience": 30, "tol": 0.02, "rng_seed": 0,
        "gates": {"max_hz": 120, "hz_after": 0.2, "timeout_s": 4 * 3600},
        "space": {
            # drift's own
            "hidden_rule.drift": ("log", 0.05, 5.0),
            "hidden_rule.center_drift": ("choice", [True, False]),
            "hidden_rule.trace_lambda": ("lin", 0.9, 0.999),
            "hidden_rule.log_syn_sigma": ("lin", -7.0, -2.0),
            "lr": ("log", 2e-6, 2e-4),
            "optimiser": ("choice", ["adabelief", "adam"]),
            "optimiser_betas": ("choice", [[0.9, 0.999], [0.95, 0.9999], [0.99, 0.99999]]),
            "intrinsic_plasticity.eta": ("log", 3e-7, 3e-5),
            "intrinsic_plasticity.psi_target": ("lin", 0.005, 0.12),
            "*ip": ("choice", [{}, {"intrinsic_plasticity": None}]),
            "hidden_rule.local.vreg": ("log", 1e-4, 1.0),
            "hidden_rule.local.rate": ("log", 1e-4, 1.0),
            "hidden_rule.local.decorr": ("log", 1e-6, 1.0),
            "*decorr_off": ("choice", [{}, {"hidden_rule": {"local": {"decorr": 0.0}}}]),
            "c_reg": ("log", 1e-4, 1e-1),
            "f_target": ("lin", 5.0, 40.0),
            "gamma_env": ("lin", 0.6, 0.95),
            "td_lambda_env": ("lin", 0.8, 0.98),
            # the network
            # 2026-11-26: every top candidate was at the old ceiling (4 layers): deeper options added
            "*depth": ("choice", [_ddepth(2), _ddepth(3), _ddepth(4), _ddepth(5), _ddepth(6), _ddepth(8)]),
            "hid_e": ("choice", [12, 16, 20, 28]),
            "hid_i": ("choice", [9, 12, 15, 21]),
            "network.fields.shape": ("choice", [8, 11, 15, 20]),
            "network.fields.conn.sigma_cells": ("lin", 0.3, 1.5),
            "network.fields.conn.mean_scale": ("log", 0.4, 4.0),
            "network.layers.*.to_next.sigma_cells": ("lin", 0.3, 1.5),
            "network.layers.*.to_next.mean_scale": ("log", 0.5, 5.0),
            "local.sigma_cells": ("lin", 0.4, 1.5),
            "local.p_max": ("lin", 0.15, 1.0),
            "local.inhibition_scale": ("log", 2.0, 15.0),
            "local.input_sigma_cells": ("lin", 0.5, 2.5),
            "network.input.mean_scale": ("log", 0.15, 1.5),
        },
        "seed_genome": {
            "hidden_rule.drift": _DB["hidden_rule"]["drift"], "hidden_rule.center_drift": _DB["hidden_rule"]["center_drift"],
            "hidden_rule.trace_lambda": _DB["hidden_rule"]["trace_lambda"],
            "hidden_rule.log_syn_sigma": _DB["hidden_rule"]["log_syn_sigma"], "lr": _DB["lr"],
            "optimiser": _DB["optimiser"], "optimiser_betas": _DB["optimiser_betas"],
            "intrinsic_plasticity.eta": _DB["intrinsic_plasticity"]["eta"],
            "intrinsic_plasticity.psi_target": _DB["intrinsic_plasticity"]["psi_target"], "*ip": {},
            "hidden_rule.local.vreg": _DB["hidden_rule"]["local"]["vreg"],
            "hidden_rule.local.rate": _DB["hidden_rule"]["local"]["rate"],
            "hidden_rule.local.decorr": _DB["hidden_rule"]["local"]["decorr"], "*decorr_off": {},
            "c_reg": _DB["c_reg"], "f_target": _DB["f_target"], "gamma_env": _DB["gamma_env"],
            "td_lambda_env": _DB["td_lambda_env"],
            "*depth": {}, "hid_e": 20, "hid_i": 15, "network.fields.shape": 15,
            "network.fields.conn.sigma_cells": 0.6, "network.fields.conn.mean_scale": 1.3,
            "network.layers.*.to_next.sigma_cells": 0.6,
            "network.layers.*.to_next.mean_scale": _DL1["to_next"]["mean_scale"],
            "local.sigma_cells": _DB["local"]["sigma_cells"], "local.p_max": _DB["local"]["p_max"],
            "local.inhibition_scale": _DB["local"]["inhibition_scale"],
            "local.input_sigma_cells": _DB["local"]["input_sigma_cells"],
            "network.input.mean_scale": _DB["network"]["input"]["mean_scale"]},
    }


# ------------------------------------------------------------------------------------------------ depth profiles
# 2026-11-26: the drift architecture (g0021: deep, sparse, IP off) and the direction rules (contrast / G, which need
# IP and a denser regime) want different regimes, so depth_profile lets the regime change with depth: every rule
# weight, regulariser and connection setting goes from a bottom value (first hidden layer) to a top value (last),
# linearly or through a sigmoid switch (midpoint, steepness), one transition per group (hpo/profiles.py); IP and
# drift centring switch on from a depth fraction. Setting: hidden_only (motor pools frozen). The seed genome is the
# fused network (g0021's 4 drift layers below g0165's 2 layers).
import profiles as _profiles
# 2026-11-26 11:40: base = g0165's 2L layer design stacked to 8 identical layers (g0165x8: learned to level ~0.35
# through 8 layers at 66% of 10M, its all-frozen copy 0.00) - replaces the fused (drift-search) architecture the user
# does not trust
_FUSED_P = _Path(__file__).resolve().parent.parent / "configs" / "followup_2026-11-26" / "g0165x8_weak_s0.json"
if _FUSED_P.exists():
    _FB = _json.loads(_FUSED_P.read_text())
    for _k in ("seed", "csv_prefix", "max_timesteps", "min_episodes", "repetition"):
        _FB.pop(_k, None)
    _FB["ei_layers"] = 8                       # depth fixed at 8 for now (no depth gene)
    # reaction-time room: every target's time limit gets 1 move per hidden layer (8 moves), at every curriculum level,
    # so the depth's latency does not count against it (arm "latency_per_layer", run.py)
    _FB["arm"] = {**_FB["arm"], "latency_per_layer": 1.0}
    _GR = _FB["hidden_rule"]
    _FL = _FB["network"]["layers"][0]["to_next"]
    _FIXED_ARCH = {"~p_max.bottom": _FB["local"]["p_max"], "~p_max.top": _FB["local"]["p_max"],
                   "~sigma.bottom": _FB["local"]["sigma_cells"], "~sigma.top": _FB["local"]["sigma_cells"],
                   "~ff_sigma.bottom": _FL["sigma_cells"], "~ff_sigma.top": _FL["sigma_cells"],
                   "~ff_mean.bottom": _FL["mean_scale"], "~ff_mean.top": _FL["mean_scale"],
                   "~width.bottom": float(_FB["hid_e"]), "~width.top": float(_FB["hid_e"]), "~conn.shape": "linear"}
    _sw = lambda g: {f"~{g}.shape": ("choice", ["linear", "sigmoid"]), f"~{g}.mid": ("lin", 0.0, 1.0),
                     f"~{g}.steep": ("log", 2.0, 60.0)}
    _bt = lambda q, kind, lo, hi: {f"~{q}.bottom": (kind, lo, hi), f"~{q}.top": (kind, lo, hi)}
    EVOLVE["depth_profile"] = {
        # the architecture is FIXED (2026-11-26, user: otherwise the search can win with a structure that hands the
        # top layers enough information without deep learning): g0165x8, 8 identical 20x20 layers with g0165's
        # connectivity, input projection and pool readout (base). Only the rule / regulariser / IP / optimiser genes.
        "base": _FB, "derive": lambda cfg, g: _profiles.derive_depth_profile(cfg, {**_FIXED_ARCH, **g}),
        "budget": 1e7, "screen_budget": 5e6, "screen_top": 10, "window": 0.5, "score": "arm_device",
        # top 10 screens -> ONE full run each for now (user, 2026-11-26: time)
        "seeds": 1, "elite": 4, "random": 16, "p_random": 0.3, "p_cross": 0.2, "batch": 12, "min_generations": 3,
        # every numeric gene perturbed each mutation (Gaussian), categoricals switched with p 0.1 (user, 2026-11-26)
        "mutation": "gaussian_all", "mutation_sd": {"log": 0.15, "lin": 0.05, "p_cat": 0.1},
        "patience": 30, "tol": 0.02, "rng_seed": 0, "min_good_screens": 20,   # no promotion before 20 valid screens
        "gates": {"max_hz": 50, "hz_after": 0.0, "timeout_s": 5 * 3600},   # 50 Hz ceiling at any time (user, 2026-11-26)
        "space": {
            **_bt("drift", "lin", 0.0, 1.0), **_bt("gradient", "lin", 0.0, 2.0), **_bt("contrast", "lin", 0.0, 3.0),
            **_bt("hebb", "lin", 0.0, 0.5), **_sw("rule"),
            **_bt("vreg", "lin", 0.0, 0.8), **_bt("rate", "lin", 0.0, 0.8), **_bt("decorr", "log", 1e-5, 0.05),
            **_sw("reg"),
            "~ip.from": ("lin", 0.0, 1.01), "~center_drift.from": ("lin", 0.0, 1.01),
            "lr": ("log", 3e-6, 1e-4),
            "hidden_rule.log_syn_sigma": ("lin", -6.0, -2.0),
            "hidden_rule.trace_lambda": ("lin", 0.9, 0.999),
            "intrinsic_plasticity.eta": ("log", 3e-7, 3e-5),
            "intrinsic_plasticity.psi_target": ("lin", 0.005, 0.12),
            "c_reg": ("log", 1e-4, 1e-1), "f_target": ("lin", 5.0, 40.0),
            "gamma_env": ("lin", 0.6, 0.95), "td_lambda_env": ("lin", 0.8, 0.98),
        },
        "seed_genome": {
            # g0165's rule at every depth (flat profiles): the network that learned through 8 layers
            "~drift.bottom": _GR["drift"], "~drift.top": _GR["drift"],
            "~gradient.bottom": _GR["gradient"], "~gradient.top": _GR["gradient"],
            "~contrast.bottom": _GR["local"]["contrast"], "~contrast.top": _GR["local"]["contrast"],
            "~hebb.bottom": _GR["hebb"], "~hebb.top": _GR["hebb"],
            "~rule.shape": "linear", "~rule.mid": 0.5, "~rule.steep": 10.0,
            "~vreg.bottom": _GR["local"]["vreg"], "~vreg.top": _GR["local"]["vreg"],
            "~rate.bottom": _GR["local"]["rate"], "~rate.top": _GR["local"]["rate"],
            "~decorr.bottom": _GR["local"]["decorr"], "~decorr.top": _GR["local"]["decorr"],
            "~reg.shape": "linear", "~reg.mid": 0.5, "~reg.steep": 10.0,
            "~ip.from": 0.0, "~center_drift.from": 0.0 if _GR.get("center_drift") else 1.01,
            "lr": _FB["lr"], "hidden_rule.log_syn_sigma": _FB["hidden_rule"]["log_syn_sigma"],
            "hidden_rule.trace_lambda": _FB["hidden_rule"]["trace_lambda"],
            "intrinsic_plasticity.eta": _FB["intrinsic_plasticity"]["eta"],
            "intrinsic_plasticity.psi_target": _FB["intrinsic_plasticity"]["psi_target"],
            "c_reg": _FB["c_reg"], "f_target": _FB["f_target"], "gamma_env": _FB["gamma_env"],
            "td_lambda_env": _FB["td_lambda_env"]},
    }
    EVOLVE["depth_profile_noseed"] = {
            # the architecture is FIXED (2026-11-26, user: otherwise the search can win with a structure that hands the
            # top layers enough information without deep learning): g0165x8, 8 identical 20x20 layers with g0165's
            # connectivity, input projection and pool readout (base). Only the rule / regulariser / IP / optimiser genes.
            "base": _FB, "derive": lambda cfg, g: _profiles.derive_depth_profile(cfg, {**_FIXED_ARCH, **g}),
            "budget": 1e7, "screen_budget": 5e6, "screen_top": 20, "window": 0.5, "score": "arm_device",
            # top 10 screens -> ONE full run each for now (user, 2026-11-26: time)
            "seeds": 1, "elite": 4, "random": 40, "p_random": 0.3, "p_cross": 0.2, "batch": 20, "min_generations": 300,
            # every numeric gene perturbed each mutation (Gaussian), categoricals switched with p 0.1 (user, 2026-11-26)
            "mutation": "gaussian_all", "mutation_sd": {"log": 0.15, "lin": 0.05, "p_cat": 0.1},
            "patience": 300, "tol": 0.02, "rng_seed": 1, "min_good_screens": 20,   # no promotion before 20 valid screens
            "gates": {"max_hz": 50, "hz_after": 0.0, "timeout_s": 5 * 3600},   # 50 Hz ceiling at any time (user, 2026-11-26)
            "space": {
                **_bt("drift", "lin", 0.0, 1.0), **_bt("gradient", "lin", 0.0, 2.0), **_bt("contrast", "lin", 0.0, 3.0),
                **_bt("hebb", "lin", 0.0, 0.5), **_sw("rule"),
                **_bt("vreg", "lin", 0.0, 0.8), **_bt("rate", "lin", 0.0, 0.8), **_bt("decorr", "log", 1e-5, 0.05),
                **_sw("reg"),
                "~ip.from": ("lin", 0.0, 1.01), "~center_drift.from": ("lin", 0.0, 1.01),
                "lr": ("log", 3e-6, 1e-4),
                "hidden_rule.log_syn_sigma": ("lin", -6.0, -2.0),
                "hidden_rule.trace_lambda": ("lin", 0.9, 0.999),
                "intrinsic_plasticity.eta": ("log", 3e-7, 3e-5),
                "intrinsic_plasticity.psi_target": ("lin", 0.005, 0.12),
                "c_reg": ("log", 1e-4, 1e-1), "f_target": ("lin", 5.0, 40.0),
                "gamma_env": ("lin", 0.6, 0.95), "td_lambda_env": ("lin", 0.8, 0.98),
            },
        }
    

# 2026-11-28: depth_profile_noseed's winners collapsed (drift silenced layer 1 through the plastic input synapses;
# the architecture's inhibition made activity fade x0.74 per layer, 8.4 -> 1.1 Hz untrained). depth_profile_v2 = the
# same random-start search on the repaired architecture: input projection frozen (freeze_input) and inhibition x0.6
# (untrained profile x0.86 per layer, 11 -> 4 Hz; with learning g0062 reached ~0.5 and kept L1 V stable). l2_init 0
# (run.py default since 2026-11-28). Fresh results directory; NOT started automatically.
if "depth_profile_noseed" in EVOLVE:
    _V2B = _json.loads(_json.dumps(EVOLVE["depth_profile_noseed"]["base"]))
    _V2B["freeze_input"] = True
    _V2B["local"] = {**_V2B["local"], "inhibition_scale": _V2B["local"]["inhibition_scale"] * 0.6}
    EVOLVE["depth_profile_v2"] = {**EVOLVE["depth_profile_noseed"], "base": _V2B, "rng_seed": 2}


# 2026-11-28: depth_profile_v3. v2's runs (and g0062 on its architecture) collapsed late through a slow excitatory
# runaway that neither freg (c_reg, swamped under AdaBelief) nor the local rate term (credit through slow FAvg) could
# stop. v3: no deterministic regularisers at all (user: c_reg always 0, vreg / rate off, no tuning of them); the brake is
# the local spike cost -(z - zbar) (every spike equally expensive, only its weight tuned) with a depth profile; the noise
# scale (log_syn_sigma) and the learning rate get depth profiles too (group "opt", linear in depth, lr geometric).
# Same repaired architecture as v2 (freeze_input, inhibition x0.6), random start.
if "depth_profile_v2" in EVOLVE:
    _V3B = _json.loads(_json.dumps(EVOLVE["depth_profile_v2"]["base"]))
    _V3B["c_reg"] = 0.0
    _V3B["hidden_rule"] = {**_V3B["hidden_rule"],
                           "local": {**_V3B["hidden_rule"]["local"], "vreg": 0.0, "rate": 0.0}}
    _V3S = {k: v for k, v in EVOLVE["depth_profile_v2"]["space"].items()
            if not k.startswith(("~vreg.", "~rate.")) and k not in ("c_reg", "f_target", "lr",
                                                                    "hidden_rule.log_syn_sigma")}
    _V3S.update({**_bt("spike_cost", "log", 0.01, 3.0), **_bt("log_syn_sigma", "lin", -6.0, -2.0),
                 **_bt("lr", "log", 3e-6, 1e-4)})
    # one transition for everything (user, 2026-11-28): bottom and top are two complete rule sets, interpolated with
    # the same split (mid) and slope (steep) for every quantity; small steep ~ linear, so no shape gene
    for _k in [k for k in _V3S if k.startswith(("~rule.", "~reg."))]:
        del _V3S[_k]
    _V3S.update({"~profile.mid": ("lin", 0.0, 1.0), "~profile.steep": ("log", 0.5, 60.0)})
    EVOLVE["depth_profile_v3"] = {**EVOLVE["depth_profile_v2"], "base": _V3B, "space": _V3S, "rng_seed": 3}


# 2026-11-29: selection_cpu. The selection task (commit / skip, good iff features 0 and 1) on the small CPU network of
# strictly-online-rsnn/analysis/selection (hid_e 6, hid_i 4, single_threaded_cpu, 1M steps), ported in
# outputs/selection_cpu_2026-11-29 (probe off). Base = ours_sur: the motor synapses learn with the surrogate
# (surrogate_tau, motor_rule e-prop term only; user: for our rules the surrogate means that, not feedback), our rule in
# the hidden layers. Genes: every hidden term (drift, gradient, hebb + its gate, contrast), the spike cost as the only
# rate brake (no deterministic regularisers: c_reg 0), noise, trace lambda, learning rates, surrogate temperature,
# critic gamma / lambda. Score: reward per env step over the last 30%. Results in hpo/evolve_cpu (own lock: the GPU
# search holds hpo/evolve). Hand-run reference (last fifth, per episode): e-prop + surrogate +0.85-0.89, ours_sur
# +0.69-0.73, G only +0.64, G + hebb psi +0.20 / -0.26.
_SEL = _json.loads((_Path(__file__).resolve().parent.parent / "configs" / "selection_cpu_2026-11-29" /
                    "ours_sur_s0.json").read_text())
for _k in ("_meta", "csv_prefix", "repetition"):
    _SEL.pop(_k, None)
_SEL.update(visualize=False, monitor=False, probe=None, c_reg=0.0)
_SEL["hidden_rule"] = {"preset": "proposed", "center_drift": False, "local": {"route": "GRADIENT_INSTANT"}}
_SEL["headless"] = {**_SEL["headless"], "motor_optimiser": {"lr": 1e-5}}
EVOLVE["selection_cpu"] = {
    "base": _SEL,
    "space": {
        "hidden_rule.drift": ("log", 1e-3, 3.0),
        "hidden_rule.gradient": ("log", 1e-3, 3.0),
        "hidden_rule.hebb": ("log", 1e-3, 3.0),
        "hidden_rule.hebb_gate": ("choice", ["psi", "none"]),
        "hidden_rule.local.contrast": ("log", 1e-3, 3.0),
        "hidden_rule.local.spike_cost": ("log", 1e-3, 3.0),
        "hidden_rule.center_drift": ("choice", [False, True]),
        "hidden_rule.log_syn_sigma": ("lin", -7.0, -2.0),
        "hidden_rule.trace_lambda": ("lin", 0.95, 0.9995),   # per step (default = the critic's 0.8 ** (1 / 30))
        "lr": ("log", 1e-6, 1e-3),
        "headless.motor_optimiser.lr": ("log", 1e-6, 1e-3),
        "headless.surrogate_tau": ("log", 0.01, 0.5),
        "gamma_env": ("lin", 0.3, 0.95),
        "td_lambda_env": ("lin", 0.5, 0.95),
    },
    # ours_sur as hand-run (drift 1, G 1, preset noise -5 / lambda, lr 1e-5); the other terms at their floor (~off)
    "seed_genome": {"hidden_rule.drift": 1.0, "hidden_rule.gradient": 1.0, "hidden_rule.hebb": 1e-3,
                    "hidden_rule.hebb_gate": "psi", "hidden_rule.local.contrast": 1e-3,
                    "hidden_rule.local.spike_cost": 1e-3, "hidden_rule.center_drift": False,
                    "hidden_rule.log_syn_sigma": -5.0, "hidden_rule.trace_lambda": 0.9926, "lr": 1e-5,
                    "headless.motor_optimiser.lr": 1e-5, "headless.surrogate_tau": 0.05,
                    "gamma_env": 0.5, "td_lambda_env": 0.8},
    "budget": 1e6, "window": 0.3, "score": "reward",
    "seeds": 2, "elite": 6, "random": 24, "p_random": 0.2, "p_cross": 0.2,
    "patience": 150, "tol": 0.02, "rng_seed": 0,
    "gates": {"max_hz": 400, "hz_after": 0.2, "timeout_s": 5400},
}


# ------------------------------------------------------------------------------------------------
# memory_curriculum (2026-12-01): delayed cue with a memory module (M = LatchLIF layer 0, the stream = layer 1, the
# softmax head reads the stream), curriculum grow_delay 4 -> 16 (200-trial window >= 0.75). Score
# "delay_curriculum": delay reached + 4 x (accuracy over the last 1000 trials - 0.75). Rule: ours (drift + G) in
# both layers, M always with the switch trace in its "wipe" form (undecayed long trace overwritten at switches,
# credit normXi + long; until 19:15 2026-12-01 the search used the decaying band-gated form - kept in
# hpo/evolve/memory_curriculum_switchdecay). Genes: both layers' rules, per-layer lr (the head keeps the main
# lr), lambda / gamma, the action-bias homeostat, the switch trace's band / hold, kappa and its spread, the bound.
# "~" genes go through _derive_memory (path genes cannot index the layer list).
_MEM = _json.loads((_Path(__file__).resolve().parent.parent / "configs" / "memory_evolve_2026-12-01" /
                    "base.json").read_text())


def _derive_memory(cfg, g):
    m, st = cfg["network"]["layers"][0], cfg["network"]["layers"][1]
    m["rule"] = {"preset": "proposed", "drift": g["~m_drift"], "gradient": g["~m_gradient"],
                 "log_syn_sigma": g["~m_sigma"], "latch_trace": "wipe",
                 "latch_band": g["~m_band"],
                 "center_drift": cfg["hidden_rule"].get("center_drift", False)}
    m["latch"] = {"kappa": g["~kappa"], "kappa_sd": g["~kappa_sd"]}
    m["optimiser"] = {"lr": g["~m_lr"]}
    st["optimiser"] = {"lr": g["~stream_lr"]}
    return cfg


EVOLVE["memory_curriculum"] = {
    "base": _MEM, "derive": _derive_memory,
    "space": {
        "lr": ("log", 2e-6, 5e-5),                          # main optimiser: the softmax head (and defaults)
        "td_lambda_env": ("lin", 0.1, 0.4),                 # short: lambda cannot carry the write's credit
        "gamma_env": ("lin", 0.3, 0.9),
        "logit_centre.tau": ("log", 20.0, 2000.0),
        "input_bound.l2": ("lin", 1.5, 6.0),
        "hidden_rule.drift": ("log", 0.05, 3.0),            # the stream layer's rule
        "hidden_rule.gradient": ("log", 1e-3, 3.0),
        "hidden_rule.center_drift": ("choice", [False, True]),
        "hidden_rule.log_syn_sigma": ("lin", -6.5, -3.5),
        "hidden_rule.noise_adapt_tau": ("choice", [None, 300.0]),
        "~stream_lr": ("log", 1e-6, 5e-5),
        "~m_lr": ("log", 1e-6, 5e-5),
        "~m_drift": ("log", 0.05, 3.0),
        "~m_gradient": ("log", 1e-3, 3.0),
        "~m_sigma": ("lin", -6.5, -3.5),
        "~m_band": ("log", 0.005, 0.1),
        "~kappa": ("lin", 0.5, 1.2),
        "~kappa_sd": ("lin", 0.0, 0.4),
    },
    # seed: the hand-run switch + lambda 0.3 + homeostat (seed 1 reached delay 16 at trial 4500)
    "seed_genome": {"lr": 1e-5, "td_lambda_env": 0.3, "gamma_env": 0.5, "logit_centre.tau": 200.0, "input_bound.l2": 3.0,
                    "hidden_rule.drift": 1.0, "hidden_rule.gradient": 1.0, "hidden_rule.center_drift": False,
                    "hidden_rule.log_syn_sigma": -5.0, "hidden_rule.noise_adapt_tau": None,
                    "~stream_lr": 1e-5, "~m_lr": 1e-5, "~m_drift": 1.0, "~m_gradient": 1.0, "~m_sigma": -5.0,
 "~m_band": 0.02, "~kappa": 0.8, "~kappa_sd": 0.0},
    "budget": 6e6, "screen_budget": 3e6, "screen_top": 4, "batch": 12, "min_generations": 3,
    "window": 0.2, "score": "delay_curriculum",
    "seeds": 2, "elite": 6, "random": 12, "p_random": 0.2, "p_cross": 0.2,
    "patience": 60, "tol": 0.01, "rng_seed": 0,
    "gates": {"max_hz": 300, "hz_after": 0.2, "timeout_s": 7200},
}
# Switch-trace regime only (user, 2026-12-01): M always uses the switch trace and lambda stays short (<= 0.4 per
# move), so the known solutions (default latch credit, long lambda) cannot come back; the search is for what makes the
# switch trace fast (one hand run reached delay 16 by trial 4500) and what makes it collapse. One seed genome: that run.


# ------------------------------------------------------------------------------------------------
# memory_l1m_frozen (2026-12-02): the memory_curriculum winner (g0054) with the input frozen (static input synapses)
# and L1 (the stream) feeding back into M (to_prev); adds the surprise-modulated feedback-free e-prop and the absolute
# deterministic spike cost (z x e, no mean) in both layers, and the L1 -> M connection's density and strength.
_MEM2 = _json.loads((_Path(__file__).resolve().parent / "evolve" / "memory_curriculum" / "best.json").read_text())
for _k in ("_meta", "csv_prefix", "repetition", "seed", "max_timesteps"):
    _MEM2.pop(_k, None)
_MEM2.update(freeze_input=True, probe=None, dump_weights=False)
_MEM2["hidden_rule"] = {"preset": "proposed", "center_drift": False, "eprop": 0.1, "eprop_broadcast": True,
                        "eprop_mod": "surprise", "spike_cost_det": 0.01, "spike_cost_det_tau": None}


def _derive_memory_l1m(cfg, g):
    cfg = _derive_memory(cfg, {**g, "~m_hold_tau": 1920.0})
    m, st = cfg["network"]["layers"][0], cfg["network"]["layers"][1]
    m["rule"].update(eprop=g["~m_eprop"], eprop_broadcast=True, eprop_mod="surprise",
                     spike_cost_det=g["~m_spike_cost"], spike_cost_det_tau=None)
    st["to_prev"] = {"type": "fixed", "p": g["~l1m_p"], "mean_scale": g["~l1m_scale"], "sd_scale": 0.05}
    return cfg


_SPACE2 = {k: v for k, v in EVOLVE["memory_curriculum"]["space"].items()}
_SPACE2.update({
    "hidden_rule.eprop": ("log", 1e-3, 1.0),                 # the stream's surprise e-prop
    "hidden_rule.spike_cost_det": ("log", 1e-4, 0.3),        # the stream's absolute deterministic spike cost
    "~m_eprop": ("log", 1e-3, 1.0),
    "~m_spike_cost": ("log", 1e-4, 0.3),
    "~l1m_p": ("lin", 0.02, 0.3),
    "~l1m_scale": ("log", 0.02, 0.5),
})
_G54 = {}
for _l in open(_Path(__file__).resolve().parent / "evolve" / "memory_curriculum" / "results.jsonl"):
    _r = _json.loads(_l)
    if _r.get("type") == "candidate" and _r["id"] == "g0054":
        _G54 = _r["genome"]
EVOLVE["memory_l1m_frozen"] = {
    **EVOLVE["memory_curriculum"], "base": _MEM2, "derive": _derive_memory_l1m, "space": _SPACE2,
    "seed_genome": {**{k: v for k, v in _G54.items() if k in _SPACE2},
                    "hidden_rule.eprop": 0.1, "hidden_rule.spike_cost_det": 0.01, "~m_eprop": 0.3,
                    "~m_spike_cost": 0.01, "~l1m_p": 0.1, "~l1m_scale": 0.1},
}
EVOLVE["memory_l1m_frozen"].pop("seed_genomes", None)



# ------------------------------------------------------------------------------------------------
# fair_* (2026-12-16, user: "run some hyperparameter searches so that the comparison is fair, if not the failures
# could be due to that"; "not too many hyperparameters, so a sobol search"; "we need to run the none frozen too, the
# motor pools learning case"). Snake 4L, e-prop with random feedback vs synthetic e-prop, configs identical except
# the rule switches. Two settings: "4top" = motor pools and the top hidden layer frozen (the paper's key
# comparison); "none" = nothing frozen, the motor pools learn too (their own optimiser; its lr is a gene). The same
# genes for both rules (only what they share), the same Sobol points (same sobol_seed), rungs, seeds and gates.
# Score: reward per step over the last 30% of each run. Point 0 is the hand-tuned setting the paper used.
def _fair_base(fname, motor_lr=None):
    c = _json.loads((_Path(__file__).resolve().parent.parent / "configs" / "fair_hpo_2026-12-16" / fname).read_text())
    for _k in ("_meta", "csv_prefix", "repetition", "seed", "max_timesteps"):
        c.pop(_k, None)
    c.update(visualize=False, monitor=False)
    if motor_lr is not None:
        c["headless"] = {**c["headless"], "motor_optimiser": {**c["headless"]["motor_optimiser"], "lr": motor_lr}}
    return c


_FAIR_SPACE = {
    "lr": ("log", 1e-6, 3e-4),
    "optimiser_epsilon": ("log", 1e-30, 1e-6),
    "hidden_rule.trace_lambda": ("lin", 0.8, 0.999),
    "hidden_rule.log_syn_sigma": ("lin", -7.0, -2.0),
    "hidden_rule.spike_cost_det": ("log", 1e-4, 0.1),
    "c_reg": ("log", 1e-6, 0.1),
}
_FAIR = {"n": 20, "rungs": [2e6, 6e6, 15e6], "seeds": [1, 2, 2], "keep": 1 / 3, "window": 0.3, "score": "reward",
         "sobol_seed": 0, "gates": {"max_hz": 300}}
STUDIES["fair_eprop_4top"] = {**_FAIR, "base": _fair_base("eprop_4top.json"), "space": _FAIR_SPACE}
STUDIES["fair_ours_4top"] = {**_FAIR, "base": _fair_base("ours_4top.json"), "space": _FAIR_SPACE}
_FAIR_SPACE_NONE = {**_FAIR_SPACE, "headless.motor_optimiser.lr": ("log", 1e-6, 3e-4)}
STUDIES["fair_eprop_none"] = {**_FAIR, "base": _fair_base("eprop_none.json", 1e-5), "space": _FAIR_SPACE_NONE}
STUDIES["fair_ours_none"] = {**_FAIR, "base": _fair_base("ours_none.json", 1e-5), "space": _FAIR_SPACE_NONE}
# top hidden layer frozen, motor pools learning (user 2026-12-16: "freezing hidden layers + motor pools learning, so
# eprop has a chance at show what is capable of"): the 4top bases with the pools' lr as a gene, as in the none studies
# (headless.seed, the pools' build seed, is not set by the sweep; the two 4top bases differ there, 1 vs 0, so pin it)
for _r in ("eprop", "ours"):
    _b = _fair_base(f"{_r}_4top.json", 1e-5)
    _b["headless"] = {**_b["headless"], "seed": 0}
    STUDIES[f"fair_{_r}_4topm"] = {**_FAIR, "base": _b, "space": _FAIR_SPACE_NONE}


# ------------------------------------------------------------------------------------------------ scale search
# 2026-12-28 (user: "let the genetic search optimise both the rule and the architecture ... maybe it can find some
# architecture that can truly scale"; "one search per rule, so two searches evaluated on 4 and 8 L on both snake and
# arm"; "the mean is better"). Plan and log: hpo/scale_search_plan.md. A "multi" study (evolve.MultiJob): every
# evaluation = 4 runs {Snake, arm reach} x {4L, 8L} from the narrow Snake bases (the genome on both depths; arm =
# scale_base.to_arm), calibrated layer by layer to the genome's ~calib_hz, motor pools frozen (with learning pools
# the arm is solved by the pools: level 0.87 vs 0.57 hidden frozen; frozen: 0.84 vs 0.00). Fitness = the mean of the
# four normalised scores (raw - floor) / (ref - floor), refs: Snake mean game score 10 (the user's target), arm
# level 1; floors: the hidden-frozen runs. The same architecture + shared rule genes, budgets, seeds and number of
# candidates (max_candidates: equal compute) for both rules; e-prop also searches its feedback type, ours its relay
# channel count.
def _scale_base(fname):
    c = _json.loads((_Path(__file__).resolve().parent.parent / "configs" / "narrow_2026-12-23" / fname).read_text())
    for _k in ("_meta", "csv_prefix", "repetition", "seed", "max_timesteps", "min_episodes"):
        c.pop(_k, None)
    c.update(visualize=False, monitor=False, probe=None)
    return c


# floors measured 2026-12-28/29 (calibrated seed arch, hidden frozen, motor pools LEARNING, 1 seed; per stage: the
# screen and full points, mean over the last 30% as the fitness window): Snake 4L 1.04 / ~1.9, 8L 0.13 / ~0.3 (game
# score; a death = -1); arm = the wrist arm with joint momentum 0.9 (scale_base WRIST, user 2026-12-29: a task
# that needs hidden learning; the plain two-link arm's floor reached ~0.8 of 1), 8L 0.62 / ~0.70, 4L see below.
# Budgets from the measured speeds (8L ~16k steps/min with ~7 GPU runs): a screen ~2 h, a full run ~8 h.
_A4 = (0.40, 0.68)   # wr_a4_floor_m90 (2026-12-29): 0.40 @1.5M, 0.68 @4M
_SCALE_RUNS = [
    {"name": "s4", "task": "snake", "depth": 4, "screen_budget": 2e6, "budget": 8e6,
     "floor": {"screen": 1.04, "full": 1.9}, "ref": 10.0},
    {"name": "s8", "task": "snake", "depth": 8, "screen_budget": 2e6, "budget": 8e6,
     "floor": {"screen": 0.13, "full": 0.3}, "ref": 10.0},
    {"name": "a4", "task": "arm", "depth": 4, "screen_budget": 1.5e6, "budget": 4e6,
     "floor": {"screen": _A4[0], "full": _A4[1]}, "ref": 1.0},
    {"name": "a8", "task": "arm", "depth": 8, "screen_budget": 1.5e6, "budget": 4e6,
     "floor": {"screen": 0.62, "full": 0.70}, "ref": 1.0},
]
_SCALE_ARCH = {
    "~calib_hz": ("lin", 10.0, 30.0),
    "hid_e": ("choice", [16, 20, 28]),
    "hid_i": ("choice", [12, 15, 21]),
    "local.sigma_cells": ("lin", 0.6, 2.5),
    "local.p_max": ("lin", 0.3, 1.0),
    "local.p_global": ("lin", 0.0, 0.05),
    "local.inhibition_scale": ("log", 1.5, 8.0),
    "local.input_sigma_cells": ("lin", 1.0, 3.0),
    "network.layers.*.to_next.sigma_cells": ("lin", 0.3, 1.5),
    "network.layers.*.to_next.p_global": ("lin", 0.0, 0.05),
    "network.fields.conn.sigma_cells": ("lin", 0.3, 1.5),
}
_SCALE_RULE = {
    "lr": ("log", 1e-7, 1e-4),         # the 8L arm: 1e-5 damages the network, 1e-6 learns (2026-12-29)
    "optimiser_epsilon": ("log", 1e-30, 1e-6),
    "hidden_rule.trace_lambda": ("lin", 0.8, 0.999),
    "hidden_rule.log_syn_sigma": ("lin", -7.0, -2.0),
    "hidden_rule.spike_cost_det": ("log", 1e-4, 0.3),   # late losses come with rate runaway: allow a strong cost
    "c_reg": ("log", 1e-6, 0.1),
    "headless.motor_optimiser.lr": ("log", 1e-6, 3e-4),
}
# the narrow bases' own values: seed 1 = the 4L reference (transport sigma 0.45, no global links), seed 2 = the
# user's 8L base (wider transport 0.745, local p_global 0.01); the genes are shared by both depths
_SCALE_SEED = {"~calib_hz": 20.0, "hid_e": 20, "hid_i": 15, "local.sigma_cells": 1.75, "local.p_max": 1.0,
               "local.p_global": 0.0, "local.inhibition_scale": 3.0, "local.input_sigma_cells": 2.5,
               "network.layers.*.to_next.sigma_cells": 0.45, "network.layers.*.to_next.p_global": 0.0,
               "network.fields.conn.sigma_cells": 0.45, "lr": 1e-5, "optimiser_epsilon": 1e-8,
               "hidden_rule.trace_lambda": 0.9647197946949139, "hidden_rule.log_syn_sigma": -4.0,
               "hidden_rule.spike_cost_det": 0.01, "c_reg": 1e-6, "headless.motor_optimiser.lr": 1e-5}
_SCALE = {"screen_budget": True, "screen_top": 3, "seeds": 2, "elite": 3, "random": 6, "p_random": 0.25,
          "p_cross": 0.25, "batch": 6, "min_generations": 2, "max_candidates": 24, "patience": 12, "tol": 0.02,
          "window": 0.3, "rng_seed": 0, "gates": {"max_hz": 200, "hz_after": 0.2, "timeout_s": 20 * 3600}}
_SCALE_TASK_GENES = ("lr", "headless.motor_optimiser.lr", "hidden_rule.spike_cost_det", "hidden_rule.trace_lambda")
for _r in ("ours", "eprop"):
    # task-specific rule genes (2026-12-29: the tasks pull lr in opposite directions, the arm wants ~1e-6 and Snake 8L
    # ~1e-5): "snake:path" / "arm:path" apply only to that task's runs (evolve.task_genome); the architecture stays
    # shared. Candidates screened before the split keep their scores; as parents their shared value seeds both.
    _space = {**_SCALE_ARCH, **{k: v for k, v in _SCALE_RULE.items() if k not in _SCALE_TASK_GENES},
              **{f"{t}:{k}": _SCALE_RULE[k] for t in ("snake", "arm") for k in _SCALE_TASK_GENES}}
    # seeds: the 4L reference (lr 1e-5, as nar4_ours_pools on Snake), the same at lr 1e-6 (the arm), the user's 8L
    # base (wider transport, p_global 0.01)
    _seeds = [dict(_SCALE_SEED), {**_SCALE_SEED, "lr": 1e-6},
              {**_SCALE_SEED, "local.p_global": 0.01, "network.layers.*.to_next.sigma_cells": 0.745}]
    if _r == "ours":
        _space["hidden_rule.jacobian_relay_channels"] = ("choice", [2, 4, 8])
        _seeds = [{**g, "hidden_rule.jacobian_relay_channels": 4} for g in _seeds]
    else:
        _space["feedback_type"] = ("choice", ["symmetric", "random"])
        _seeds = [{**g, "feedback_type": "symmetric"} for g in _seeds]
    EVOLVE[f"scale_{_r}"] = {
        **_SCALE, "space": _space, "seed_genomes": _seeds,
        "multi": {"bases": {"4": _scale_base("nar4_ours_pools.json"), "8": _scale_base("nar8_ours_pools.json")},
                  "runs": _SCALE_RUNS, "eprop": _r == "eprop", "pools_frozen": False, "wrist": True, "momentum": 0.9, "calibrate_hz": 20.0,
                  "rate_cost": 0.05, "rate_ref_hz": 30.0, "fail_score": -1.0, "n_min": -1.0},
    }
# end-to-end smoke of the multi job: the seed genome only, four short runs, one seed
for _r in ("ours", "eprop"):
    _m = EVOLVE[f"scale_{_r}"]
    EVOLVE[f"scale_{_r}_smoke"] = {
        **_m, "screen_budget": None, "seeds": 1, "max_candidates": 1, "seed_genomes": _m["seed_genomes"][:1],
        "multi": {**_m["multi"], "runs": [{**r, "budget": 2e5 if r["task"] == "snake" else 1.5e5}
                                          for r in _m["multi"]["runs"]]}}
# band round (2026-12-30, user: many more random genomes with better lr bands, restart until the bands are
# meaningful): screens only (no promotion, no mutants), 3 seed genomes + 45 Sobol points (paired across the rules), ranges narrowed from the first
# 18 screens (hpo/scale_search_plan.md 2026-12-30): every random genome with global links >~0.02 or wide transport
# (~1.0) failed both arm depths; the 8L arm holds only at lr <= 1e-6 (ours 0.72-0.77 at 1e-6 / 3e-7); Snake 8L
# learns at 1e-6..1e-5; most first-round eps draws were < 1e-18.
_BAND = {"snake:lr": ("log", 1e-6, 3e-5), "arm:lr": ("log", 1e-7, 3e-6),
         "snake:headless.motor_optimiser.lr": ("log", 3e-6, 1e-4), "arm:headless.motor_optimiser.lr": ("log", 3e-6, 1e-4),
         "snake:hidden_rule.spike_cost_det": ("log", 1e-3, 0.1), "arm:hidden_rule.spike_cost_det": ("log", 1e-3, 0.1),
         "snake:hidden_rule.trace_lambda": ("lin", 0.85, 0.995), "arm:hidden_rule.trace_lambda": ("lin", 0.85, 0.995),
         "optimiser_epsilon": ("log", 1e-16, 1e-6), "c_reg": ("log", 1e-6, 1e-2),
         "local.p_global": ("lin", 0.0, 0.02), "network.layers.*.to_next.p_global": ("lin", 0.0, 0.02),
         "network.layers.*.to_next.sigma_cells": ("lin", 0.3, 1.0), "network.fields.conn.sigma_cells": ("lin", 0.3, 1.0)}
for _r in ("ours", "eprop"):
    _m = EVOLVE[f"scale_{_r}"]
    _sp = {**_m["space"], **_BAND}
    _base_seed = {k: v for k, v in _m["seed_genomes"][0].items() if k not in _SCALE_TASK_GENES}
    _tg = {f"{t}:{k}": _SCALE_SEED[k] for t in ("snake", "arm") for k in _SCALE_TASK_GENES}
    # seeds: the untested task split (Snake 1e-5, arm 1e-6 / 3e-7) on the 4L reference, and on the 8L wide base
    _seeds = [{**_base_seed, **_tg, "arm:lr": 1e-6}, {**_base_seed, **_tg, "arm:lr": 3e-7},
              {**_base_seed, **_tg, "arm:lr": 1e-6, "local.p_global": 0.01,
               "network.layers.*.to_next.sigma_cells": 0.745}]
    EVOLVE[f"scale_band_{_r}"] = {**_m, "space": _sp, "seed_genomes": _seeds, "random": 45, "sampler": "sobol",
                                  "batch": None, "promote_after": 10 ** 6, "max_candidates": 48, "rng_seed": 1}
