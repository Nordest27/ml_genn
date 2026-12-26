"""The RL runner: builds the environment and the network from the config (rl/config.py) and trains online.

    python rl/run.py              # with the live viewers
    python rl/run_headless.py     # without (sweeps, queues)
"""
import os as _os
import sys as _sys
if __package__ in (None, ""):          # run as a script: make the rl package importable
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from pygenn import SynapseMatrixConnectivity
import multiprocessing as mp
from multiprocessing import Manager, Queue
import numpy as np
import cv2
import time
import matplotlib.pyplot as plt
from ml_genn.metrics.metric import Metric
from ml_genn.metrics import default_metrics
from ml_genn.callbacks.custom_update import CustomUpdateOnBatchEnd
from ml_genn.utils.module import get_object_mapping
from ml_genn.utils.data import preprocess_spikes
from ml_genn.utils.callback_list import CallbackList
import random
from line_profiler import profile

from ml_genn import InputLayer, Layer, Network, Population, Connection
from ml_genn.callbacks import Checkpoint
from ml_genn.compilers import EPropCompiler, InferenceCompiler, PolicyTypes
from ml_genn.connectivity import Dense, FixedProbability, Conv2D, ToroidalGaussian2D
from ml_genn.initializers import Normal
from ml_genn.neurons import LeakyIntegrate, LeakyIntegrateFire, AdaptiveLeakyIntegrateFire, PoissonInput
from ml_genn.serialisers import Numpy
from ml_genn.optimisers import Adam, AsyncLocalAdam, CAdam, AdaBelief, SGD
from scipy.ndimage import gaussian_filter

from ml_genn.compilers.eprop_compiler import default_params
from collections import defaultdict

from rl.utils.async_trace_logger import AsyncTraceLogger
from rl import config
from rl import monitors
from rl import envs
from rl.agent import motor
from rl.agent import network as netspec
from rl.agent import cnn_head
from rl.envs.snake import SnakeEnv

from dataclasses import dataclass, field
from typing import Optional, Tuple, Union
import os 
import csv

HP = config.load()
if HP.get("seed") is not None:
    # the network builder, the weight initialisers and the action sampling use numpy's global generator: seed it
    # from the run's seed so a run (on the CPU backend) is reproducible (2026-12-02: identical configs diverged)
    np.random.seed(int(HP["seed"]) + 11)

import json
print(json.dumps(HP, indent=2))

def compute_returns(rewards, gamma):
    """
    Backward discounted return G_t = r_t + gamma * G_{t+1}, computed
    per-timestep over a full episode (or trajectory) of rewards.

    rewards: sequence of raw per-timestep rewards actually seen by the
             network, in time order.
    gamma:   per-timestep discount factor.

    Returns a list the same length as `rewards`, where result[t] is the
    true return-to-go from timestep t onward.
    """
    G = list(rewards)
    for i in range(len(G) - 2, -1, -1):
        G[i] += gamma * G[i + 1]
    return G

def extract_actual_sparse_connections(compiled_net):
    """
    Extract the actual number of instantiated connections per connection group.
    Returns a dict: {connection_name: n_connections}
    """

    connection_counts = {}

    for c, genn_pop in compiled_net.connection_populations.items():

        # Only meaningful for sparse connectivity
        if genn_pop.matrix_type & SynapseMatrixConnectivity.SPARSE:

            # Make sure connectivity is on host
            genn_pop.pull_connectivity_from_device()

            pre_inds = genn_pop.get_sparse_pre_inds()

            n_conn = len(pre_inds)

            connection_counts[c] = n_conn

    return connection_counts

def extract_fanin_statistics(compiled_net):
    stats = {}

    for c, genn_pop in compiled_net.connection_populations.items():

        if genn_pop.matrix_type & SynapseMatrixConnectivity.SPARSE:

            genn_pop.pull_connectivity_from_device()

            post_inds = genn_pop.get_sparse_post_inds()
            fanin = np.bincount(post_inds)

            stats[c] = {
                "total": len(post_inds),
                "mean_fanin": np.mean(fanin),
                "std_fanin": np.std(fanin),
                "min_fanin": np.min(fanin),
                "max_fanin": np.max(fanin)
            }

    return stats

################### DEFINE MODEL ####################
#####################################################
def expected_toroidal_connections(
    src_size,
    dst_size,
    sigma,
    desired_fan_in=None,
    p_max=None
):
    """
    Computes expected total number of toroidal connections.

    Either desired_fan_in OR p_max must be provided.
    """

    if desired_fan_in is None and p_max is None:
        raise ValueError("Provide either desired_fan_in or p_max")

    if desired_fan_in is None:
        # derive fan-in from p_max
        desired_fan_in = src_size * 2.0 * np.pi * sigma**2 * p_max

    # total connections = fan_in per neuron × number of postsyn neurons
    return dst_size * desired_fan_in


CONNECTIVITY_TYPE = "toroidal"
WINDOW_EPISODES = 100
BOARD_SIZE = HP["board_size"]

VISIBLE_RANGE = HP["visible_range"] 
SCALE = 4

# Camera mode:
#   True  -> the camera viewport is clamped to the board (never samples
#            outside the board). The snake head can therefore move away
#            from the exact image center when it approaches an edge.
#   False -> the camera stays centered on the snake head, preserving the
#            previous behavior (the viewport may extend beyond the board).
BOUNDED_CAMERA = False

WAIT_INC = int(HP["move_steps"])
DEVICE_STATS_SLOTS = 4 * int(HP["move_steps"]) + 64   # > the most steps between two reads of the step record   # integration steps per move (decision window); discounts are per move

# Same PoissonInput rate scaling as the Pong reference script. With the
# default 1 ms timestep, an input value of 1.0 becomes a Poisson rate of
# 0.5 per timestep, i.e. a spike probability of 1-exp(-0.5) ~= 0.39.
INPUT_RATE_SCALE = 0.7

INPUT_C = 4 if HP["cued_foraging"] else 3       # cued foraging: apples A and B in channels 2 and 3

INPUT_SHAPE = (VISIBLE_RANGE*SCALE, VISIBLE_RANGE*SCALE, INPUT_C)
GAME = None
if HP["game"]:      # the other games (rl/envs/games.py): built first, their observation and actions size the network
    from rl.envs.games import make_game
    GAME = make_game(HP["game"], WAIT_INC)
    INPUT_SHAPE = tuple(int(n) for n in np.shape(GAME.reset()))
    if len(INPUT_SHAPE) != 3:
        raise ValueError(f"game {HP['game']['type']}: the observation must be an image (H, W, C), not {INPUT_SHAPE}")
    INPUT_C = INPUT_SHAPE[2]
DOWNSAMPLE_SHAPE = (30, 30, INPUT_C)
UNIFIED_SHAPE = (30, 30, INPUT_C)
HIDDEN_E_SHAPE = (HP["hid_e"], HP["hid_e"], INPUT_C)
HIDDEN_I_SHAPE = (HP["hid_i"], HP["hid_i"], INPUT_C)
INPUT_SIZE = np.prod(INPUT_SHAPE)
NUM_HIDDEN_E = np.prod(HIDDEN_E_SHAPE)
NUM_HIDDEN_I = np.prod(HIDDEN_I_SHAPE)
GAUSSIAN_TRACE_POLICY = False

SIGMA_IN = 0.1
SIGMA_H = 0.05

DESIRED_FAN_IN_IN = HP["fan_in"]
DESIRED_FAN_IN_H1 = DESIRED_FAN_IN_IN
DESIRED_FAN_IN_H2 = DESIRED_FAN_IN_IN

# FAN_IN_SCALE_IN = 0.25

def compute_p_max(desired_fan_in, sigma, src_shape, dst_shape=None, wrap=True):
    src_h, src_w, src_c = src_shape

    src_cols = np.arange(src_w) / max(src_w - 1, 1)
    src_rows = np.arange(src_h) / max(src_h - 1, 1)

    if dst_shape is not None:
        dst_h, dst_w, _ = dst_shape
        sample_xs = np.arange(dst_w) / max(dst_w - 1, 1)
        sample_ys = np.arange(dst_h) / max(dst_h - 1, 1)
    else:
        sample_xs = np.array([0.5])
        sample_ys = np.array([0.5])

    # sample_ys: (S_y,), sample_xs: (S_x,), src_rows: (src_h,), src_cols: (src_w,)
    dx = np.abs(sample_xs[:, np.newaxis] - src_cols[np.newaxis, :])   # (S_x, src_w)
    dy = np.abs(sample_ys[:, np.newaxis] - src_rows[np.newaxis, :])   # (S_y, src_h)
    if wrap:
        dx = np.minimum(dx, 1.0 - dx)
        dy = np.minimum(dy, 1.0 - dy)

    # d2[sy, sx, src_h, src_w]
    d2 = (dy[:, np.newaxis, :, np.newaxis] ** 2 +   # (S_y, 1,   src_h, 1)
          dx[np.newaxis, :, np.newaxis, :] ** 2)     # (1,   S_x, 1,    src_w)

    gaussian_sums = np.sum(np.exp(-d2 / (2.0 * sigma**2)), axis=(-2, -1))  # (S_y, S_x)
    avg_gaussian_sum = gaussian_sums.mean()

    p_max = desired_fan_in / (avg_gaussian_sum * src_c)

    # Debug
    print(f"  src={src_shape}, dst={dst_shape}, sigma={sigma}")
    print(f"  avg_gaussian_sum={avg_gaussian_sum:.3f}, src_c={src_c}, p_max={p_max:.6f}")
    print(f"  predicted fan_in = p_max * avg_gaussian_sum * src_c = {p_max * avg_gaussian_sum * src_c:.1f}")

    return p_max

# p_max_in = compute_p_max(DESIRED_FAN_IN_IN, SIGMA_IN, INPUT_SHAPE, HIDDEN_E_SHAPE)
# p_max_h1 = compute_p_max(DESIRED_FAN_IN_H1, SIGMA_H, HIDDEN_E_SHAPE)
# p_max_h2 = compute_p_max(DESIRED_FAN_IN_H2, SIGMA_H, HIDDEN_I_SHAPE)


HEADLESS_VECTOR = bool(HP["headless"]) and HP["headless"].get("decoder", "argmax") == "vector"
HEADLESS_COUNTS = bool(HP["headless"]) and HP["headless"].get("decoder", "argmax") in ("max", "topk", "lse", "popvec",
                                                                                      "joints")
HEADLESS_POPVEC = bool(HP["headless"]) and HP["headless"].get("decoder", "argmax") == "popvec"
HEADLESS_JOINTS = bool(HP["headless"]) and HP["headless"].get("decoder", "argmax") == "joints"
if HP["arm"] and HP["arm"].get("latency_per_layer") is not None:
    # reaction-time room in every target's time limit, proportional to the number of hidden layers a signal crosses
    _arm = dict(HP["arm"])
    _depth = len((HP.get("network") or {}).get("layers") or []) or int(HP["ei_layers"])
    _arm["latency_steps"] = float(_arm.pop("latency_per_layer")) * _depth
    HP["arm"] = _arm
    print(f"[arm] latency_steps {_arm['latency_steps']:g} ({_depth} hidden layers)")
ARM_DEVICE = bool(HP["arm"]) and bool(HP["arm"].get("device"))   # the arm simulated on the GPU (rl/envs/arm_gpu.py)
DEVICE_ARM = None
ARM_STEP = bool(HP["arm"]) or bool(GAME is not None and GAME.per_step)   # controlled every step (the arm, Pong,
# Atari: decode + policy error each step, logs per move)
NUM_OUTPUT = envs.num_actions(HP, vector_decoder=HEADLESS_VECTOR)   # the policy outputs / motor pools
if HEADLESS_JOINTS and not HP["arm"]:
    raise ValueError("headless decoder 'joints' needs arm")
if HP["arm"] and HP["headless"] is None and HP["arm_readout"] is None:
    raise ValueError("arm without headless needs arm_readout (a learned Gaussian readout)")
if HP["arm_readout"] is not None and (not HP["arm"] or HP["headless"] is not None
                                      or set(HP["arm_readout"]) - {"sigma", "gain", "rho", "dist", "max_conc"}
                                      or float(HP["arm_readout"].get("sigma", 0.1)) <= 0
                                      or HP["arm_readout"].get("dist", "gaussian") not in ("gaussian", "beta")):
    raise ValueError("arm_readout: {sigma > 0, gain, rho, dist 'gaussian' | 'beta', max_conc}, with arm and "
                     "without headless")
if GAME is not None:
    NUM_OUTPUT = int(GAME.num_actions)
NUM_OUTPUT_CHART = NUM_OUTPUT
if GAUSSIAN_TRACE_POLICY:
    NUM_OUTPUT = 1
    NUM_OUTPUT_CHART = 3

CONN_P = {
    "I-H": 0.001,
    "D-O": 0.001,
    "H-H": 0.005,
    #"H-H": np.log(NUM_HIDDEN_1+NUM_HIDDEN_2)/(NUM_HIDDEN_1 + NUM_HIDDEN_2),
    "H-P": 0.1,
    "H-V": 0.1,
    "F": 1.0
}


print("Expected random connections:")
expected_conns = 0
print("- I-H:", aux_conns := INPUT_SIZE * (NUM_HIDDEN_E + NUM_HIDDEN_I) * CONN_P["I-H"])
expected_conns += aux_conns * int(CONNECTIVITY_TYPE=="fixed")
print("- H-H:", aux_conns := ((NUM_HIDDEN_E + NUM_HIDDEN_I)**2) * CONN_P["H-H"])
expected_conns += aux_conns * int(CONNECTIVITY_TYPE=="fixed")
print("- H-P:", aux_conns := (NUM_HIDDEN_E + NUM_HIDDEN_I) * NUM_OUTPUT * CONN_P["H-P"])
expected_conns += aux_conns
print("- H-V:", aux_conns := (NUM_HIDDEN_E + NUM_HIDDEN_I) * CONN_P["H-V"])
expected_conns += aux_conns

print("Expected toroidal connections:")
print("- I-H:",
      aux_conns := expected_toroidal_connections(
          INPUT_SIZE,
          NUM_HIDDEN_E + NUM_HIDDEN_I,
          SIGMA_IN,
          desired_fan_in=DESIRED_FAN_IN_IN
      ))
expected_conns += aux_conns * int(CONNECTIVITY_TYPE=="toroidal")

print("- H-H:",
      aux_conns := expected_toroidal_connections(
          NUM_HIDDEN_E + NUM_HIDDEN_I,
          NUM_HIDDEN_E + NUM_HIDDEN_I,
          SIGMA_H,
          desired_fan_in=DESIRED_FAN_IN_H1
      ))
expected_conns += aux_conns * int(CONNECTIVITY_TYPE=="toroidal")

TRAIN = True

CHECKPOINT_BOARD_SIZE = None # "7"
if CHECKPOINT_BOARD_SIZE is not None:
    CONNECTIVITY_TYPE = "fixed"
# the live viewers run only when snake.py is the main script and "visualize" is on (run_headless.py imports snake:
# no viewers, so no frame rendering either)
VISUALIZE = bool(HP["visualize"]) and __name__ == "__main__"
KERNEL_PROFILING = HP["memory_report"] == "profile"   # GeNN kernel timers (they synchronise every step)


reward_decay = HP["reward_decay_env"] ** (1/WAIT_INC)
reward_scale = ((1.0 - reward_decay) / (1.0 - 0.1 ** (1/WAIT_INC))) if HP["reward_decay_normalise"] else 1.0
gamma = HP["gamma_env"] ** (1/WAIT_INC)
td_lambda = HP["td_lambda_env"] ** (1/WAIT_INC)
td_error_trace_discount = 0.001**(1/WAIT_INC)

entropy_coeff = HP["entropy_coeff"]
entropy_decay = HP["entropy_decay_env"] ** (1/WAIT_INC)
entropy_coeff_min = 0.0 * 1e-7

dale_l1_reg = 0.0

serialiser = Numpy("rl_checkpoints")
network = Network(default_params)
hidden_layers = {}

# The network is built by rl/agent/network.py from the "network" config (see rl/config.py).


def plastic_inhibition_connections(built):
    """{Connection: settings} of the plastic inhibitory synapses: every layer's I -> E ("plastic_inhibition") and
    I -> I ("plastic_inhibition_i"), restricted to "plastic_inhibition_layers" (1-based; None = every layer)."""
    layers = HP["plastic_inhibition_layers"]
    if layers is not None and any(not 1 <= k <= len(built.inhibitory_to_e) for k in layers):
        raise ValueError(f"plastic_inhibition_layers {layers}: the network has {len(built.inhibitory_to_e)} layers")
    out = {}
    for key, conns in (("plastic_inhibition", built.inhibitory_to_e), ("plastic_inhibition_i", built.inhibitory_to_i)):
        if HP[key] is not None:
            out.update({c: HP[key] for k, c in enumerate(conns, 1) if layers is None or k in layers})
    return out


def model_name(hp):
    """The GeNN model name (its build folder is <name>EPropCompiler_CODE): one per run, so runs never share a build."""
    import re
    return re.sub(r"\W", "_", f"rl_{hp['csv_prefix']}_{hp['repetition']}")


def genn_backend_preferences(prefs, backend):
    """The GeNN preferences the chosen backend knows (e.g. the CUDA-only constant_cache_overhead is dropped for the
    CPU backend, so one config serves both)."""
    if not prefs:
        return {}
    import importlib
    mod = importlib.import_module(f"pygenn.{(backend or 'cuda')}_backend")
    known = {a for a in dir(mod.Preferences()) if not a.startswith("_")}
    dropped = sorted(set(prefs) - known)
    if dropped:
        print(f"genn_preferences: {dropped} not used by the {backend or 'cuda'} backend")
    return {k: v for k, v in prefs.items() if k in known}


def layer_ip(spec, built, global_ip):
    """{Population: IP settings or None} for the layers whose spec sets "ip" (None there: inherit the run's
    intrinsic_plasticity). False switches IP off in that layer; a dict overrides keys of the run's setting (or is
    the whole setting when the run has none). A layer's E, I and slow populations share it."""
    out = {}
    for k, ls in enumerate(spec.layers):
        if ls.ip is None or k >= len(built.layers):
            continue
        if ls.ip is False:
            cfg = None
        elif isinstance(ls.ip, dict):
            cfg = {**(global_ip or {}), **ls.ip}
            if "eta" not in cfg:
                raise ValueError(f"network.layers[{k}].ip: give eta (the run has no intrinsic_plasticity to inherit)")
        else:
            raise ValueError(f"network.layers[{k}].ip must be false or a dict, not {ls.ip!r}")
        pops = list(built.layers[k])
        if k < len(built.slow) and built.slow[k] is not None:
            pops.append(built.slow[k])
        out.update({p: cfg for p in pops})
    return out


def jacobian_debug(compiled_net, ep, every=10):
    """RL_JAC_DEBUG (every `every` episodes): per jacobian population, rms C and rms Back since the last print and their
    cosine (summed over neurons and steps, both on the same L: how well the learned links predict the propagated first
    hop), plus mean |B| of its feedback links. The device sums are zeroed after reading."""
    if not os.environ.get("RL_JAC_DEBUG") or ep % every:
        return
    for gp in compiled_net.neuron_populations.values():
        if "JacSCB" in gp.vars:
            v = {}
            for k in ("JacSCC", "JacSBB", "JacSCB"):
                gp.vars[k].pull_from_device()
                v[k] = float(np.sum(gp.vars[k].values))
                gp.vars[k].values = np.zeros_like(gp.vars[k].values)
                gp.vars[k].push_to_device()
            n = max(1, int(np.size(gp.vars["JacSCC"].values)))
            extra = ""
            if "JacSLL" in gp.vars:   # relay carriers: sum of L^2 per neuron since the last print
                gp.vars["JacSLL"].pull_from_device()
                extra = f"  sum carrier^2 {float(np.mean(gp.vars['JacSLL'].values)):.3g}"
                gp.vars["JacSLL"].values = np.zeros_like(gp.vars["JacSLL"].values)
                gp.vars["JacSLL"].push_to_device()
            if "PdSEE" in gp.vars:   # prediction dendrites: 1 - sum e^2 / sum var(target) since the last print
                pv = {}
                for k in ("PdSEE", "PdSYY", "PdSBB"):
                    gp.vars[k].pull_from_device()
                    pv[k] = float(np.sum(gp.vars[k].values))
                    gp.vars[k].values = np.zeros_like(gp.vars[k].values)
                    gp.vars[k].push_to_device()
                gp.vars["PdP"].pull_from_device()
                extra += (f"  pred R2 {1.0 - pv['PdSEE'] / (pv['PdSYY'] + 1e-30):.3f}"
                          f" (mean p {float(np.mean(gp.vars['PdP'].values)):.3f})  sum PdBack^2 {pv['PdSBB'] / n:.3g}")
            print(f"[jac] ep {ep} {gp.name}: sum C^2 {v['JacSCC'] / n:.3g}  sum Back^2 {v['JacSBB'] / n:.3g} "
                  f"(per neuron)  cos(C, Back) {v['JacSCB'] / (np.sqrt(v['JacSCC'] * v['JacSBB']) + 1e-30):.3f}{extra}",
                  flush=True)
    for c, sg in compiled_net.connection_populations.items():
        if (getattr(c, "is_jac_fb", False) and not c.jac_norm and not getattr(c, "jac_car", False)
                and not getattr(c, "jac_bk", False)):
            sg.vars["g"].pull_from_device()
            _gv = np.asarray(sg.vars['g'].values)
            print(f"[jac] ep {ep} {c.name}: |B| {np.abs(_gv).mean():.3g} max {np.abs(_gv).max():.3g} n {_gv.size} "
                  f"nan {int(np.isnan(_gv).sum())}", flush=True)


def what_debug(compiled_net, ep, every=1000):
    """jacobian_hop_weight "learn": every `every` episodes, per forward connection with a learned hop weight, the
    correlation of What with the live weight g over the existing synapses and mean |What| / mean |g| (2026-12-17)"""
    if ep % every:
        return
    cps = compiled_net.connection_populations
    for c, sg in cps.items():
        if getattr(c, "jac_bk", False):   # jacobian_hop_route: the backward link k -> j against the forward j -> k
            f = c.jac_bk_of
            sgf = cps[f]
            sg.vars["What"].pull_from_device()
            sgf.vars["g"].pull_from_device()
            sg.pull_connectivity_from_device()
            sgf.pull_connectivity_from_device()
            w = np.asarray(sg.vars["What"].values, float).ravel()
            gf = np.asarray(sgf.vars["g"].values, float).ravel()
            nk = int(np.prod(f.target().shape))
            key_f = np.asarray(sgf.get_sparse_pre_inds(), np.int64) * nk + np.asarray(sgf.get_sparse_post_inds())
            key_b = np.asarray(sg.get_sparse_post_inds(), np.int64) * nk + np.asarray(sg.get_sparse_pre_inds())
            pos = {k_: i_ for i_, k_ in enumerate(key_f)}
            idx = np.array([pos.get(k_, -1) for k_ in key_b])
            m = idx >= 0
            msg = f"[what] ep {ep} {c.name}: {int(m.sum())}/{m.size} links on a forward synapse"
            if m.sum() > 2:
                msg += (f", corr(What, g) {np.corrcoef(w[m], gf[idx[m]])[0, 1]:+.3f}"
                        f" |What|/|g| {np.abs(w[m]).mean() / (np.abs(gf[idx[m]]).mean() + 1e-30):.3f}")
            if (~m).sum():
                msg += f"; off-synapse |What|/|g| {np.abs(w[~m]).mean() / (np.abs(gf).mean() + 1e-30):.3f}"
            print(msg, flush=True)
            continue
        if not getattr(c, "jac_back", False) or "What" not in sg.vars:
            continue
        sg.vars["What"].pull_from_device()
        sg.vars["g"].pull_from_device()
        w = np.asarray(sg.vars["What"].values, float).ravel()
        g = np.asarray(sg.vars["g"].values, float).ravel()
        m = g != 0
        if m.sum() > 2:
            print(f"[what] ep {ep} {c.name}: corr(What, g) {np.corrcoef(w[m], g[m])[0, 1]:+.3f}  "
                  f"|What|/|g| {np.abs(w[m]).mean() / (np.abs(g[m]).mean() + 1e-30):.3f}  n {int(m.sum())}", flush=True)


def prop_debug(compiled_net, ep, every=50):
    """RL_PROP_DEBUG (every `every` episodes): prop_back's held learning signal PropL (a snapshot, per incoming
    connection: rms over its target neurons, and max |PropL|) - does the propagated signal reach each layer, and does
    it explode?"""
    if not os.environ.get("RL_PROP_DEBUG") or ep % every:
        return
    for gp in compiled_net.neuron_populations.values():
        for k in ():
            if k in gp.vars:
                gp.vars[k].pull_from_device()
                v = np.asarray(gp.vars[k].values)
                print(f"[prop] ep {ep} {gp.name}.{k}: rms {np.sqrt(np.mean(v * v)):.3g} max {np.abs(v).max():.3g}",
                      flush=True)
    for c, sg in compiled_net.connection_populations.items():
        try:
            pv = sg.post_vars["PropSS"]
        except (KeyError, AttributeError):
            continue
        if getattr(pv, "_array", None) is None:   # fused with another group's post vars (GeNN WU fusion)
            continue
        pv.pull_from_device()
        v = np.asarray(pv.values).copy()
        pv.values = np.zeros_like(pv.values)
        pv.push_to_device()
        print(f"[prop] ep {ep} {c.name} -> {c.target().name}: sum PropL^2 per neuron {v.mean():.3g} "
              f"max {v.max():.3g} nan {int(np.isnan(v).sum())}", flush=True)


def build_compiled_network(connectivity_type="fixed"):
    global dale_l1_reg
    spec = netspec.spec_from_hparams(HP, INPUT_SHAPE, NUM_OUTPUT, channels=INPUT_C)
    built = netspec.build_network(spec, default_params)
    network, input_pop, policy, value = built.network, built.input, built.policy, built.value
    global DEVICE_ARM
    if ARM_DEVICE:
        from rl.envs.arm_gpu import DeviceArm, DeviceInput
        if not HP["device_stats"]:
            raise ValueError("arm device needs device_stats (the TD statistics come from the value head's step record)")
        input_pop.neuron = DeviceInput(trail_decay=float(HP["arm"].get("trail_decay", 0.0)))
        mpop = built.fields[0] if built.fields is not None else built.layers[-1][0]
        pools = netspec.motor_pools(int(np.prod(mpop.shape)), NUM_OUTPUT, int(HP["headless"]["seed"]),
                                    HP["headless"].get("pools", "random"), tuple(mpop.shape))
        DEVICE_ARM = DeviceArm(HP["arm"], HP["headless"], WAIT_INC, INPUT_SHAPE, INPUT_RATE_SCALE, reward_scale,
                               pools=pools, motor_pop=mpop, input_pop=input_pop, value_pop=value, seed=HP["seed"],
                               policy_pop=policy)
    extensions, pg_input = [], False
    if ARM_DEVICE:
        extensions.append(DEVICE_ARM.install)
        pg_input = HP["headless"].get("joints_dist") in ("beta", "network", "beta_net")     # the device surrogate's score
    ps = (HP["headless"] or {}).get("pool_score")
    if ps:      # e-prop's policy error from the motor pools' shared noise (rl/agent/pool_score.py)
        from rl.agent.pool_score import PoolScore
        hl = HP["headless"]
        if (not HEADLESS_JOINTS or hl.get("joints_dist") is not None or hl.get("surrogate_sigma") is not None
                or not hl.get("pool_credit") or not (hl.get("motor_rule") or {}).get("pool_noise_inject")):
            raise ValueError("headless pool_score: decoder 'joints' without a surrogate (no joints_dist / "
                             "surrogate_sigma), pool_credit and motor_rule pool_noise_inject")
        mpop = built.fields[0] if built.fields is not None else built.layers[-1][0]
        pools = netspec.motor_pools(int(np.prod(mpop.shape)), NUM_OUTPUT, int(hl["seed"]), hl.get("pools", "random"),
                                    tuple(mpop.shape))
        from ml_genn.compilers.eprop.variants import get_hidden_rule
        mrule = built.rules.get(mpop)
        if mrule is None:
            raise ValueError("headless pool_score: the motor pools need their own rule (pool_credit, motor_rule)")
        mrule = get_hidden_rule(mrule)
        if not mrule.pool_noise_inject or mrule.noise_site != "synapse":
            raise ValueError("headless pool_score: the motor rule must inject the pool noise (pool_noise_inject)")
        extensions.append(PoolScore(mpop, pools, policy, float(ps), float(np.exp(mrule.log_syn_sigma))).install)
        pg_input = True

    def model_extension(genn_model, neuron_populations, connection_populations):
        for ext in extensions:
            ext(genn_model, neuron_populations, connection_populations)

    # ================= COMPILER =================
    dale_l1_reg = 0.0001/np.sqrt(DESIRED_FAN_IN_IN)
    if CONNECTIVITY_TYPE == "fixed":
        dale_l1_reg = 0.01/np.sqrt(max(INPUT_SIZE, NUM_HIDDEN_E))
    dale_l1_reg = 0
    print("L1 reg strength:", dale_l1_reg)
    if HP["hidden_rule"] is None:
        if HP["value_afterglow"] is not None or HP["value_transform"] is not None or HP["reward_centring"] is not None \
                or HP["value_trace_decay_env"] is not None or HP["value_reward_feature"] is not None:
            raise ValueError("value_afterglow / value_transform / reward_centring / value_trace_decay_env / "
                             "value_reward_feature need the modular compiler (set hidden_rule)")
        compiler_cls, rule_kwargs = EPropCompiler, {}
    else:
        from ml_genn.compilers.eprop import EPropCompiler as ModularEPropCompiler
        hidden_rule = HP["hidden_rule"]
        if HP["activity_rewiring"] is not None:   # the rewiring needs the rule's co-activity trace
            if not isinstance(hidden_rule, dict):
                raise ValueError("activity_rewiring needs hidden_rule as a dict")
            hidden_rule = {**hidden_rule,
                           "coactivity_decay": float(HP["activity_rewiring"].get("coactivity_decay", 0.99999))}
            rule_kwargs_rewiring = {"activity_rewiring": {k: HP["activity_rewiring"][k] for k in ("max_add", "headroom")
                                                          if k in HP["activity_rewiring"]}}
        else:
            rule_kwargs_rewiring = {}
        if HP["exact_speedups"] and not HP["drift_check"]:  # (drift_check reads the per-synapse SynSig / epsilonA)
            hidden_rule = hidden_rule if isinstance(hidden_rule, dict) else {"preset": hidden_rule}
            extra = {"const_syn_sigma": True}
            if not HP["monitor_score_factors"]:            # (the score-factor monitor reads epsilonA)
                extra["prune_unused_traces"] = True
            hidden_rule = {**extra, **hidden_rule}          # explicit settings in the config win
        compiler_cls, rule_kwargs = ModularEPropCompiler, {"hidden_rule": hidden_rule, **rule_kwargs_rewiring,
                                                           "optimise_feedback": HP["optimise_feedback"],
                                                           "train_readout": HP["train_readout"],
                                                           # the score-factor monitor reads each group's ZFilter
                                                           "fuse_weight_updates": not (HP["monitor_score_factors"]
                                                                                       or HP["drift_check"]),
                                                           "population_rules": built.population_rules,
                                                           # the optimiser inside the hidden synapse dynamics (same
                                                           # rule; needs one model step + one optimiser step per
                                                           # timestep, which this loop does; Dale prunes the weights
                                                           # between steps, drift_check inspects DeltaG)
                                                           # 16-bit sparse indices (every population < 65536)
                                                           "narrow_sparse_ind": bool(HP["exact_speedups"]),
                                                           "step_record": DEVICE_STATS_SLOTS if HP["device_stats"]
                                                           else 0,
                                                           # spike delivery: 8 threads per spiking row
                                                           "spike_threads": 8 if HP["exact_speedups"] else 0,
                                                           "fuse_optimiser": bool(HP["exact_speedups"]
                                                                                  and not HP["drift_check"])}
        if HP["value_afterglow"] is not None:
            rule_kwargs["value_afterglow"] = HP["value_afterglow"]
        if HP["value_transform"] is not None:
            rule_kwargs["value_transform"] = HP["value_transform"]
        if HP["reward_centring"] is not None:
            rule_kwargs["value_centring"] = HP["reward_centring"]
        if HP["oracle_critic"] is not None or HP["move_oracle"] is not None:   # the TD error comes from the host's
            rule_kwargs["external_td"] = True                                    # oracle (ExtTd)
        if HP["value_reward_feature"] is not None:
            vrf = dict(HP["value_reward_feature"])
            vrf["decays"] = [float(d) ** (1/WAIT_INC) for d in vrf.pop("decays_env")]
            rule_kwargs["value_reward_feature"] = vrf
        if HP["value_trace_decay_env"] is not None:
            rule_kwargs["value_trace_decay"] = HP["value_trace_decay_env"] ** (1/WAIT_INC)
        if HP["dale"] is None and HP["exact_speedups"]:
            # no Dale rewiring is ever run (the loop calls DalePrune / DaleRewire only with "dale"): build none, so
            # every hidden connection can fuse its optimiser (and fewer groups use the constant cache)
            rule_kwargs["dale_connections"] = []
        if HP["dale"] is not None:
            rule_kwargs["dale_local_rewiring"] = bool(HP["dale"].get("local", True))
            which = HP["dale"].get("connections", "all")         # which connections keep their sign
            if which == "i_to_e":                                 # I onto excitatory (E and slow sub-populations)
                rule_kwargs["dale_connections"] = list(built.inhibitory_to_e) + list(built.inhibitory_to_slow)
            elif which == "inhibitory":
                rule_kwargs["dale_connections"] = (list(built.inhibitory_to_e) + list(built.inhibitory_to_slow)
                                                   + list(built.inhibitory_to_i))
            elif which == "input":                                # the input projection only (excitatory)
                rule_kwargs["dale_connections"] = list(built.input_connections)
            elif which != "all":
                raise ValueError(f"dale.connections must be 'all', 'i_to_e', 'inhibitory' or 'input', not {which!r}")
        if HP["inhibitory_reversal"] is not None:
            rule_kwargs["inhibitory_reversal"] = HP["inhibitory_reversal"]
        if HP.get("intrinsic_plasticity") is not None:
            # {"eta": 1e-5, "psi_target": 0.07, "decay": 0.999, "max_bias": 1.0}: a slow per-neuron bias in every
            # hidden ALIF population, homeostatic on the neuron's own psi (no synapse changes); see the compiler
            rule_kwargs["intrinsic_plasticity"] = HP["intrinsic_plasticity"]
        if HP.get("freeze_input"):          # the input projection keeps its initial weights (a fixed encoding)
            frozen = list(built.input_connections)
            if HP["freeze_input"] == "first":   # only input -> the first layer (from_input layers keep learning)
                first = {id(p) for p in built.layers[0]}
                frozen = [c for c in frozen if id(c.target()) in first]
            elif HP["freeze_input"] is not True:
                raise ValueError("freeze_input: True (every input projection) or 'first' (input -> first layer only)")
            rule_kwargs["frozen_connections"] = frozen
        pop_ip = layer_ip(spec, built, HP.get("intrinsic_plasticity"))
        if pop_ip:                      # per-layer IP (network.layers[k].ip): off, or own settings, in some layers
            rule_kwargs["population_ip"] = pop_ip
        if HP["plastic_inhibition"] is not None:
            layers = HP["plastic_inhibition_layers"]            # 1-based layer numbers; None = every layer
            if layers is not None and any(not 1 <= k <= len(built.inhibitory_to_e) for k in layers):
                raise ValueError(f"plastic_inhibition_layers {layers}: the network has {len(built.inhibitory_to_e)} layers")
            rule_kwargs["plastic_inhibition"] = {c: HP["plastic_inhibition"] for k, c in enumerate(built.inhibitory_to_e, 1)
                                                 if layers is None or k in layers}
        if HP["plastic_inhibition_i"] is not None:
            layers = HP["plastic_inhibition_layers"]
            rule_kwargs.setdefault("plastic_inhibition", {}).update(
                {c: HP["plastic_inhibition_i"] for k, c in enumerate(built.inhibitory_to_i, 1)
                 if layers is None or k in layers})
    l2 = HP["l2_init"] or None                       # 0 -> off

    def make_optimiser(kind, lr, betas, epsilon=None):
        if kind == "adam":
            b1, b2 = betas if betas is not None else (0.9, 0.999)
            return Adam(lr, beta1=b1, beta2=b2, l2_init_strength=l2)
        if kind == "sgd":                            # SGD with momentum (for factor-normalised rules)
            return SGD(lr, beta1=betas[0] if betas is not None else 0.99, l2_init_strength=l2)
        b1, b2 = betas if betas is not None else (0.99, 0.99999)
        return AdaBelief(lr, beta1=b1, beta2=b2, l2_init_strength=l2,   # l2_init off by default (2026-11-28)
                         **({} if epsilon is None else {"epsilon": float(epsilon)}),   # e.g. motor_optimiser "epsilon"
                         # exact: the training loop runs the optimiser once per timestep from the start
                         step_from_time=bool(HP["exact_speedups"]), diagnostics=not HP["exact_speedups"])

    optimiser = make_optimiser(HP["optimiser"], HP["lr"], HP["optimiser_betas"], HP["optimiser_epsilon"])
    if HP["readout_optimiser"] is not None:
        if HP["hidden_rule"] is None:
            raise ValueError("readout_optimiser needs the modular compiler (set hidden_rule)")
        ro = HP["readout_optimiser"]
        rule_kwargs["readout_optimiser"] = make_optimiser(ro["type"], ro.get("lr", HP["lr"]), ro.get("betas"))
    if HP["policy_head"] is not None:
        if HP["policy_head"].get("type") != "noise_argmax":
            raise ValueError(f"policy_head type must be 'noise_argmax', not {HP['policy_head'].get('type')!r}")
        if HP["entropy_bonus"] > 0:
            raise ValueError("policy_head noise_argmax defines no distribution: set entropy_bonus to 0")
    if HP["headless"] is not None:
        if HP["hidden_rule"] is None:
            raise ValueError("headless needs the modular compiler (set hidden_rule)")
        if HP["headless"].get("decoder", "argmax") not in ("argmax", "vector", "max", "topk", "lse", "popvec", "joints"):
            raise ValueError(f"headless decoder must be 'argmax', 'vector', 'max', 'topk', 'lse', 'popvec' or 'joints', "
                             f"not {HP['headless']['decoder']!r}")
        if bool(HP["reach"]) != HEADLESS_POPVEC:
            raise ValueError("reach needs headless decoder 'popvec' (and 'popvec' needs reach)")
        if HP["arm"] and HP["reach"]:
            raise ValueError("arm and reach are two different tasks: set one")
        if HP["arm"] and not HEADLESS_JOINTS:
            raise ValueError("arm with headless needs decoder 'joints'")
        sg = HP["headless"].get("surrogate_sigma")
        if sg is not None and (not HEADLESS_JOINTS or not (isinstance(sg, (int, float)) and sg > 0)):
            raise ValueError("headless surrogate_sigma: a number > 0, with decoder 'joints' (the arm) only")
        sl = HP["headless"].get("surrogate_learn")
        if sl is not None and (not isinstance(sl, dict) or sg is None or float(sl.get("rate", 0.05)) <= 0
                               or sl.get("signal", "command") not in ("command", "movement")
                               or set(sl) - {"rate", "signal"}):
            raise ValueError("headless surrogate_learn: {rate > 0, signal 'command' | 'movement'}, with surrogate_sigma")
        jd = HP["headless"].get("joints_dist")
        if jd is not None and (jd not in ("beta", "network", "beta_net") or not HEADLESS_JOINTS or sg is not None or sl is not None
                               or float(HP["headless"].get("beta_scale", 50.0)) <= 0):
            raise ValueError("headless joints_dist: 'beta' or 'network' (decoder 'joints'), instead of "
                             "surrogate_sigma / surrogate_learn, beta_scale > 0")
        if jd in ("network", "beta_net") and not (HP["arm"] and HP["arm"].get("device")):
            raise ValueError("headless joints_dist 'network' (the network's own decoded action scored against its "
                             "smoothed expectation) is implemented on the device arm only (arm device: true)")
        jb = HP["headless"].get("joints_balance", 0.0)
        if not (isinstance(jb, (int, float)) and jb >= 0) or (jb > 0 and not HEADLESS_JOINTS):
            raise ValueError("headless joints_balance: a rate >= 0, with decoder 'joints' only")
        js = HP["headless"].get("joints_soft", 0.0)
        if not (isinstance(js, (int, float)) and js >= 0) or (js > 0 and (not HEADLESS_JOINTS or jd is not None)):
            raise ValueError("headless joints_soft: the decoder's soft normaliser (>= 0, statistic units), decoder "
                             "'joints' without joints_dist only")
        rho = HP["headless"].get("surrogate_rho", 0.0)
        if not (isinstance(rho, (int, float)) and 0.0 <= rho < 1.0) or (rho > 0 and sg is None):
            raise ValueError("headless surrogate_rho: in [0, 1), with surrogate_sigma")
        if HEADLESS_VECTOR and (HP["selection"] or HP["headless"].get("surrogate_tau") is not None):
            raise ValueError("headless decoder 'vector' steers the snake: no selection task, no surrogate_tau")
        if (HP["policy_head"] is not None or HP["cnn_head"] is not None
                or (HP["boolean_head"] is not None and HP["boolean_head"].get("position") != "before_fields")):
            raise ValueError("headless has no policy head: no policy_head / cnn_head / boolean_head (a boolean_head "
                             "only before the fields)")
        if HP["entropy_bonus"] > 0 and HP["headless"].get("surrogate_tau") is None and sg is None \
                and HP["headless"].get("joints_dist") is None:
            raise ValueError("headless defines no policy distribution: set entropy_bonus to 0 (or a surrogate_tau)")
        tau = HP["headless"].get("surrogate_tau")
        if tau is not None and tau != "auto" and not (isinstance(tau, (int, float)) and not isinstance(tau, bool)
                                                       and tau > 0):
            raise ValueError(f"headless surrogate_tau must be None, 'auto' or a number > 0, not {tau!r}")
        if HP["headless"].get("surrogate_sample") and tau is None:
            raise ValueError("headless surrogate_sample needs a surrogate_tau (the softmax it samples from)")
        rule_kwargs.update(train_readout="value")
    if HP["cnn_head"] is not None:
        if HP["hidden_rule"] is None:
            raise ValueError("cnn_head needs the modular compiler (set hidden_rule)")
        if HP["policy_head"] is not None or HP["boolean_head"] is not None:
            raise ValueError("cnn_head replaces the readout: no policy_head / boolean_head")
        rule_kwargs.update(count_spikes=True, train_readout="value")
    if HEADLESS_COUNTS:
        if HP["headless"].get("surrogate_tau") is not None:
            raise ValueError("headless count decoders: no surrogate_tau")
        rule_kwargs.update(count_spikes=True)
    if HP["move_log"] is not None and HP["move_log"].get("activity"):
        rule_kwargs.update(count_spikes=True)
    if HP.get("arm_probe"):
        # the arm probe reads the hidden SpkCount counters as differences (never zeroes them)
        if HP["hidden_rule"] is None:
            raise ValueError("arm_probe needs the modular compiler (set hidden_rule)")
        rule_kwargs.update(count_spikes=True)
    if HP["probe"] and HP["probe"].get("counts"):
        # the probe zeroes every hidden counter at each sample: no other reader of SpkCount may run alongside
        if HEADLESS_COUNTS or (HP["move_log"] is not None and HP["move_log"].get("activity")):
            raise ValueError("probe counts: not together with headless count decoders or move_log activity "
                             "(they read and zero the same SpkCount counters)")
        if HP["hidden_rule"] is None:
            raise ValueError("probe counts need the modular compiler (set hidden_rule)")
        rule_kwargs.update(count_spikes=True)
    if HP["readout_lambda_env"] is not None:
        if HP["hidden_rule"] is None:
            raise ValueError("readout_lambda_env needs the modular compiler (set hidden_rule)")
        rule_kwargs["readout_lambda"] = HP["readout_lambda_env"] ** (1 / WAIT_INC)
    if HP["episodic_traces"]:
        if HP["hidden_rule"] is None:
            raise ValueError("episodic_traces needs the modular compiler (set hidden_rule)")
        rule_kwargs["episodic"] = True
    if built.population_optimisers:
        # per-layer optimisers from the "network" layers / fields entries ("optimiser": {"type", "lr", "betas"});
        # unset keys take the main optimiser's settings. One optimiser per layer, shared by its populations
        if HP["hidden_rule"] is None:
            raise ValueError("per-layer optimisers need the modular compiler (set hidden_rule)")
        made = {}
        for pop, (owner, cfg) in built.population_optimisers.items():
            if owner not in made:
                kind = cfg.get("type", HP["optimiser"])
                made[owner] = make_optimiser(kind, cfg.get("lr", HP["lr"]),
                                             cfg.get("betas", HP["optimiser_betas"] if kind == HP["optimiser"] else None),
                                             cfg.get("epsilon", HP["optimiser_epsilon"]))
            rule_kwargs.setdefault("population_optimisers", {})[pop] = made[owner]
    compiler = compiler_cls(
        **rule_kwargs,
        **({"value_reward_input": True} if ARM_DEVICE else {}),
        **({"model_extension": model_extension} if extensions else {}),
        **({"policy_pg_input": True} if pg_input else {}),
        # teacher "fix_value": true - the value field also gets TdE = 1 (the first teacher runs' behaviour, 2026-12-21)
        **({"tde_fixed": 1.0, "tde_fixed_exclude": ([] if dict(HP["teacher"] or {}).get("fix_value") else
                                                    [p.name for p in (built.fields or ())[1:] if p is not None])}
           if (HP["table_teacher"] is not None or HP["teacher"]) else {}),
        # value_tde_fixed x (no teacher): only the value field's hidden rule sees TdE = x (2026-12-21: with its own TD
        # error the value field's contrast/drift rule made the critic noisy in the teacher runs)
        **({"tde_fixed": float(HP["value_tde_fixed"]),
            "tde_fixed_only": [p.name for p in (built.fields or ())[1:] if p is not None]}
           if (HP["value_tde_fixed"] is not None and not HP["teacher"] and HP["table_teacher"] is None) else {}),
        **({"tch_signal": dict(HP["teacher"]).get("signal", "pg"), "tch_lambda": float(dict(HP["teacher"]).get("lam", 0.9)),
            "tch_direct": bool(dict(HP["teacher"]).get("direct", False)),
            "tch_direct_sign": float(dict(HP["teacher"]).get("direct_sign", 1.0))}
           if HP["teacher"] else {}),
        # a float32 clock stops advancing at 2^24 steps (16.8M; max_timesteps counts GeNN steps, drains included):
        # longer runs keep time in double precision (the model stays float32)
        **({"time_precision": "double"} if float(HP["max_timesteps"]) > 16e6 else {}),
        f_target=HP["f_target"],
        rng_seed=0 if HP["seed"] is None else HP["seed"] + 1,   # GeNN: 0 = random seed
        # the CPU backend compiles without optimisation unless asked
        **({"backend": HP["backend"], "optimize_code": True} if HP["backend"] == "single_threaded_cpu"
           else {"backend": HP["backend"]} if HP["backend"] else {}),
        example_timesteps=1,
        losses={
            policy: "mean_square_error" # "sparse_categorical_crossentropy" 
                if not GAUSSIAN_TRACE_POLICY else 
                "mean_square_error",
            value: "mean_square_error"
        },
        optimiser=optimiser,
        # optimiser=Adam(7e-6, beta1=0.9, beta2=0.999, l2_init_strength=0.0*1e-5), #, soft_grad_clip=10), 
        c_reg=HP["c_reg"],
        # c_reg=1.0,
        # f_target=120,
        batch_size=int(HP["bench_batch"] or 1),
        independent_batch=bool(HP["bench_batch"]),
        kernel_profiling=KERNEL_PROFILING,
        **genn_backend_preferences(HP["genn_preferences"], HP["backend"]),
        feedback_type=HP["feedback_type"],
        reward_decay=reward_decay,
        gamma=gamma,
        td_lambda=td_lambda,
        train_output_bias=False,
        reset_time_between_batches=False,
        entropy_coeff=entropy_coeff,
        entropy_coeff_decay=entropy_decay,
        entropy_coeff_min=entropy_coeff_min,
        dale_rewiring_l1_strength=dale_l1_reg,
        policy_heads={
            policy: PolicyTypes.GENERIC 
            if not GAUSSIAN_TRACE_POLICY 
            else PolicyTypes.GAUSSIAN_TRACE, 
        },
        value_head=value
    )
    compiler.collapse = bool(HP.get("collapse", False))   # merge identical groups (ml_genn collapse_compile.py)

    if CHECKPOINT_BOARD_SIZE is not None:
        network.load((CHECKPOINT_BOARD_SIZE,), serialiser)

    # each run builds into its own code folder (<name>_CODE): concurrent runs (e.g. a CPU test while a queue runs
    # on the GPU) no longer overwrite each other's generated code
    import re as _re
    compiled_net = compiler.compile(network, name=model_name(HP))
    # eprop_window (per-move TD(0)): the "MoveLatch" custom update latches each move's summed eligibility at a decision
    compiled_net.move_latch = any("RLHeld" in g.vars for g in compiled_net.connection_populations.values())
    from rl.tools.jac_timing_check import install as _jac_timing   # RL_JAC_TIMING: device check of the flip timing
    _jac_timing(compiled_net)
    from rl.tools.rule_reference_check import install as _ref_check   # RL_REF_CHECK: NumPy reference of the rules
    _ref_check(compiled_net, compiler)
    compiled_net.pivot_shadow_pairs = list(getattr(compiler, "pivot_shadow_pairs", []))   # relevance_pivot_channel shadow
    if HP["memory_report"]:
        from rl.utils import genn_memory
        genn_memory.report(compiled_net.genn_model)
        if HP["memory_report"] == "debug":
            gm = compiled_net.genn_model
            print("[memdbg] model attrs", [a for a in dir(gm) if not a.startswith("__")])
            name, sg = max(gm.synapse_populations.items(), key=lambda kv: kv[1].max_connections)
            print("[memdbg] sg", name, type(sg), [a for a in dir(sg) if not a.startswith("__")])
            print("[memdbg] vars", list(getattr(sg, "vars", {}).keys()), "pre", list(getattr(sg, "pre_vars", {}).keys()),
                  "post", list(getattr(sg, "post_vars", {}).keys()))
            raise SystemExit(0)
        if HP["memory_report"] == "exit":
            raise SystemExit(0)

    # return compiled_net, network, input_pop, hidden_layers, policy, value
    return (compiled_net, network, input_pop, {i: l for i, l in enumerate(built.layers[0] if built.layers else ())},
            policy, value, built)

compiled_net, network, input_pop, hidden_layers, policy, value, built = \
    build_compiled_network(connectivity_type=CONNECTIVITY_TYPE)
# split_optimiser: the gradient-score terms have their own optimiser updates (group GradientLearnG)
SPLIT_LEARN = any("DeltaGG" in sg.vars for sg in compiled_net.connection_populations.values())


_HAS_GRADIENT_LEARN = any(cu.update_group_name == "GradientLearn"
                          for cu in compiled_net.genn_model.custom_updates.values())
# Dale pruning exists only for plastic connections (frozen ones, freeze_zero_lr, have none)
_HAS_DALE = any(cu.update_group_name == "DalePrune" for cu in compiled_net.genn_model.custom_updates.values())


_EVC = {"n": 0, "at": [int(x) for x in (os.environ.get("EVENT_CHECK_AT") or (
    "3200,20000,60000,150000" if isinstance(HP["hidden_rule"], dict) and HP["hidden_rule"].get("event_check")
    else "")).split(",") if x]}


def gradient_learn():
    _EVC["n"] += 1
    if _EVC["at"] and _EVC["n"] in _EVC["at"]:   # hidden_rule event_check: the event rule vs its per-step shadow
        # (compare at window-aligned steps, multiples of event_driven: in between, stored traces lag by design)
        worst, ev, ref = {}, [], []
        for _name, _sg in compiled_net.genn_model.synapse_populations.items():
            if "RefP" in _sg.vars:
                pairs = (("RLNoisePtrace", "RefP", "P"), ("RLNoiseGtrace", "RefG", "G"))
            elif "RefEps" in _sg.vars:
                pairs = (("epsilonA", "RefEps", "eps"), ("eFiltered", "RefEF", "eF"), ("RLTrace", "RefR", "R"))
            else:
                continue
            v = {}
            for k in [x for pr in pairs for x in pr[:2]] + ["DeltaG", "EvDGTot", "RefDG", "EvDW", "RefDW"]:
                _sg.vars[k].pull_from_device(); v[k] = np.array(_sg.vars[k].values, dtype=np.float64)
            for a_, b_, lab in pairs:
                worst[lab] = max(worst.get(lab, 0), np.abs(v[a_] - v[b_]).max() / (np.abs(v[b_]).max() + 1e-30))
            tot = v["EvDGTot"] + v["DeltaG"]
            worst["DG"] = max(worst.get("DG", 0), np.abs(tot - v["RefDG"]).max() / (np.abs(v["RefDG"]).max() + 1e-30))
            ev.append(v["EvDW"]); ref.append(v["RefDW"])
        ev, ref = np.concatenate(ev), np.concatenate(ref)
        big = np.abs(ref) > np.percentile(np.abs(ref), 50)
        print(f"[evcheck] after {_EVC['n']} steps: traces max rel err " +
              " ".join(f"{k}={x:.2e}" for k, x in worst.items()) +
              f" | dW ratio {np.sum(np.abs(ev[big])) / np.sum(np.abs(ref[big])):.3f}, corr {np.corrcoef(ev, ref)[0, 1]:.4f},"
              f" same sign {np.mean(np.sign(ev[big]) == np.sign(ref[big])):.3f}", flush=True)
        if _EVC["n"] == max(_EVC["at"]):
            raise SystemExit(0)
    if _HAS_GRADIENT_LEARN:          # (with fuse_optimiser, the hidden weights are updated in the synapse dynamics)
        compiled_net.genn_model.custom_update("GradientLearn")
    if SPLIT_LEARN:
        compiled_net.genn_model.custom_update("GradientLearnG")


if HP["bench_batch"]:
    _B = int(HP["bench_batch"])
    _rng = np.random.default_rng(0)
    with compiled_net:
        _n = int(HP["max_timesteps"])
        _sp = next(iter(compiled_net.genn_model.synapse_populations.values()))
        for _k in range(_n):
            if _k % WAIT_INC == 0:       # a new random frame per copy every move (~10% of pixels on)
                _frames = (_rng.random((_B,) + tuple(INPUT_SHAPE)) < 0.1).astype(np.float32)
                compiled_net.set_input({input_pop: _frames * INPUT_RATE_SCALE})
            if _k == WAIT_INC:            # (the first move is left out of the timing)
                _sp.vars["g"].pull_from_device()
                _t0 = time.perf_counter()
            compiled_net.step_time()
            gradient_learn()
        _sp.vars["g"].pull_from_device()           # synchronise before stopping the clock
        _dt = time.perf_counter() - _t0
        print(f"[bench] batch {_B}: {(_n - WAIT_INC) / _dt:.0f} steps/s per copy, "
              f"{_B * (_n - WAIT_INC) / _dt:.0f} copy-steps/s in total", flush=True)
    raise SystemExit(0)

RELAY_POP = built.reward_relay


def rho_bar_now():
    """The value head's average-reward estimate under reward centring (0 without it)."""
    vpop = compiled_net.neuron_populations[value]
    if "RhoBar" not in vpop.vars:
        return 0.0
    vpop.vars["RhoBar"].pull_from_device()
    return float(np.asarray(vpop.vars["RhoBar"].view).ravel()[0])


CUE_POP = built.cue
CODE_POP = built.code


class SparseExpansion:
    """code: fixed random projection of [frame, cue one-hot] onto n units, top-k binary (k-winners-take-all)."""

    def __init__(self, n, active=0.05, seed=0, n_in=None):
        rng = np.random.default_rng(seed)
        self.k = max(1, int(round(active * n)))
        self.W = (rng.standard_normal((n, n_in)) / np.sqrt(n_in)).astype(np.float32)

    def __call__(self, x):
        h = self.W @ x
        rates = np.zeros(len(h), dtype=np.float32)
        rates[np.argpartition(-h, self.k)[:self.k]] = INPUT_RATE_SCALE
        return rates


code_transform = None
if CODE_POP is not None:
    if HP["code"].get("type", "sparse_expansion") != "sparse_expansion":
        raise ValueError(f"code type must be 'sparse_expansion', not {HP['code'].get('type')!r}")
    code_transform = SparseExpansion(int(HP["code"]["n"]), float(HP["code"].get("active", 0.05)),
                                     int(HP["code"].get("seed", 0)),
                                     n_in=INPUT_SIZE + (CUE_POP.shape[0] if CUE_POP is not None else 0))


def feed_code(obs, env):
    """code: the heads' input is the code of the current frame (and cue), recomputed whenever the frame is set."""
    if code_transform is None:
        return
    x = np.clip(np.asarray(obs, dtype=np.float32).ravel(), 0.0, 1.0)
    if CUE_POP is not None:
        n = CUE_POP.shape[0] // 2
        cue = np.zeros(2 * n, dtype=np.float32)
        cue[n * env.cue:n * (env.cue + 1)] = 1.0
        x = np.concatenate([x, cue])
    compiled_net.set_input({CODE_POP: code_transform(x)})


def stage_table_teacher(env):
    """table_teacher (user 2026-12-21, exploratory, known table): every step the policy head's PG is the known table's
    expected gradient for the candidate shown, -scale p_a (Q(type, a) - sum_b p_b Q(type, b)), p the last decision's
    surrogate policy, with every TdE fixed at 1 (compiler tde_fixed): the learning signal depends on the situation and
    the policy only, not on when a reward arrives (the mini_table_toy carrier q p (1 - p))."""
    tt = HP["table_teacher"]
    commit, skip = env.table
    t = env.ctype
    q = np.array([(1.0 if t in commit else 0.0) if a == 0 else (1.0 if t in skip else 0.0)
                  for a in range(NUM_OUTPUT)]) * env.table_reward
    p = HEADLESS_LAST.get("probs")
    p = np.full(NUM_OUTPUT, 1.0 / NUM_OUTPUT) if p is None else np.asarray(p, dtype=np.float64)
    pg = -float(tt.get("scale", 1.0)) * p * (q - float(p @ q))
    pop = compiled_net.neuron_populations[policy]
    pop.vars["pre_PG"].view[:] = pg.astype(np.float32)
    pop.push_var_to_device("pre_PG")


SIT_POP = getattr(built, "situation", None)
_SIT_PERM = None


def situation_label(env):
    """situation_code kind "apple_heading" (snake): heading (4) x direction of the nearest apple relative to the
    heading (ahead / right / behind / left, by the larger offset) -> 16 situations. Kind "ctype" (selection): the
    shown candidate's type."""
    if HP["situation_code"].get("kind") == "ctype":
        return int(env.ctype)
    dirs = ("up", "right", "down", "left")
    h = dirs.index(env.direction)
    hy, hx = env.snake[0]
    apples = list(getattr(env, "apples", []) or [])
    if not apples:
        return h * 4
    ay, ax = min(apples, key=lambda a: abs(a[0] - hy) + abs(a[1] - hx))
    dy, dx = ay - hy, ax - hx
    world = (0 if abs(dy) >= abs(dx) and dy < 0 else 1 if abs(dx) > abs(dy) and dx > 0 else
             2 if abs(dy) >= abs(dx) else 3)          # up / right / down / left
    return h * 4 + (world - h) % 4


def feed_situation(env, new_episode=False):
    """The situation population: the current situation's group fires at the input rate (credit only)."""
    global _SIT_PERM
    if SIT_POP is None:
        return
    ss = HP["situation_code"]
    states, n = int(ss.get("states", 16)), int(ss.get("n", 8))
    if _SIT_PERM is None or (new_episode and ss.get("shuffle")):
        _SIT_PERM = np.random.permutation(states) if ss.get("shuffle") else np.arange(states)
    lab = _SIT_PERM[situation_label(env) % states]
    rates = np.zeros(states * n, dtype=np.float32)
    rates[n * lab:n * (lab + 1)] = INPUT_RATE_SCALE
    compiled_net.set_input({SIT_POP: rates})


def feed_cue(env):
    """Cued foraging: the active context's group of the cue population fires at the input rate, the other is silent."""
    if CUE_POP is None:
        return
    n = CUE_POP.shape[0] // 2
    rates = np.zeros(2 * n, dtype=np.float32)
    rates[n * env.cue:n * (env.cue + 1)] = INPUT_RATE_SCALE
    compiled_net.set_input({CUE_POP: rates})


def value_now():
    """The value head's value: VEff (output + the reward feature) with value_reward_feature, else the readout."""
    vpop = compiled_net.neuron_populations[value]
    if "VEff" in vpop.vars:
        vpop.vars["VEff"].pull_from_device()
        return float(np.mean(vpop.vars["VEff"].view))
    return float(compiled_net.get_readout(value)[0].mean())


def value_rho_bar():
    """reward_centring: the value head's running average reward per step (RhoBar), 0 without centring. The value
    head learns the return of the centred reward r - RhoBar, so the plotted target subtracts it too."""
    vpop = compiled_net.neuron_populations[value]
    if "RhoBar" not in vpop.vars:
        return 0.0
    vpop.vars["RhoBar"].pull_from_device()
    return float(np.mean(vpop.vars["RhoBar"].view))


def set_episode_mode(mode):
    """episodic_traces: the value head's EpMode (0 within an episode, 1 terminal, 2 the first step of an episode).
    With a CNN head the TD error comes from the CNN, which handles episode ends itself."""
    vpop = compiled_net.neuron_populations[value]
    if "EpMode" not in vpop.vars:
        return
    vpop.vars["EpMode"].view[:] = mode
    vpop.vars["EpMode"].push_to_device()


CNN = None
cnn_state = {"prev": None, "adv": 0.0, "disc": 1.0, "probs": np.full(NUM_OUTPUT, 1.0 / NUM_OUTPUT)}
if HP["cnn_head"] is not None:
    if not built.fields:
        raise ValueError("cnn_head reads the field layers (network.fields must be set)")
    _fshape = tuple(built.fields[0].shape)
    CNN = cnn_head.CNNHead(_fshape[:2] + (2 * _fshape[2],), NUM_OUTPUT,
                           channels=tuple(HP["cnn_head"].get("channels", (16, 16))),
                           lr=float(HP["cnn_head"].get("lr", 1e-4)), entropy=float(HP["cnn_head"].get("entropy", 0.01)),
                           seed=int(HP["cnn_head"].get("seed", 0)))


# oracle_critic {"lr", "channels", "seed", "view": "full" | "ego", "gamma" (per move; default gamma_env), "average"
# (rate: average-reward TD, delta = R - rho + V' - V, rho += rate delta)} (2026-12-23, user: "the best possible TD error at any time", online, the
# network's eligibility traces unchanged): a NumPy CNN critic on the FULL Snake state (body, head, neck, apples, walls,
# hunger), trained online by TD(0) per move. Its per-move TD error R + gamma_env Phi(s') - Phi(s) is written to the
# value head's ExtTd on the first step of the next move (0 on the others): with eprop_window the move's sum is what
# meets the decision's eligibility. A diagnostic ceiling for the critic, not part of the method.
ORACLE = None
oracle_state = {"prev": None}
if HP["oracle_critic"] is not None:
    ORACLE = "pending"          # built at the first state (the board size comes from the env)


def oracle_image(env):
    n = env.size + 2
    img = np.zeros((n, n, 6))
    img[0, :, 4] = img[-1, :, 4] = img[:, 0, 4] = img[:, -1, 4] = 1.0
    for (y, x) in env.snake:
        img[y + 1, x + 1, 0] = 1.0
    hy, hx = env.snake[0]
    img[hy + 1, hx + 1, 1] = 1.0
    if len(env.snake) > 1:
        ny, nx = env.snake[1]
        img[ny + 1, nx + 1, 2] = 1.0
    for (y, x) in env.apples:
        img[y + 1, x + 1, 3] = 1.0
    img[..., 5] = env.steps_since_last_apple / float(env.size ** 2)
    return img


def oracle_input(env, obs):
    """view "full": the full board image (oracle_image); "ego": the network's own egocentric observation."""
    if HP["oracle_critic"].get("view", "full") == "ego":
        x = np.asarray(obs, dtype=np.float64)
        return x if x.ndim == 3 else x.reshape(tuple(env.inp_shape[:2]) + (-1,))
    return oracle_image(env)


def oracle_move(env, obs, move_reward, done):
    """At a move boundary (the new state is in env): learn the finished move and return its TD error."""
    global ORACLE
    if ORACLE == "pending":
        oc = HP["oracle_critic"]
        ORACLE = cnn_head.CNNHead(oracle_input(env, obs).shape, NUM_OUTPUT,
                                  channels=tuple(oc.get("channels", (16, 16))), lr=float(oc.get("lr", 3e-4)),
                                  entropy=0.0, seed=int(oc.get("seed", 0)))
    nxt = None
    v_next = 0.0
    if not done:
        _, v_next, cache = ORACLE.forward(oracle_input(env, obs))
        nxt = (cache, v_next)
    delta = 0.0
    prev = oracle_state["prev"]
    if prev is not None:
        avg = HP["oracle_critic"].get("average")      # average-reward (differential) TD: rate of the reward-per-move
        if avg:                                         # estimate rho (no discount: delta = R - rho + V' - V)
            # continuing view: a death leads to a fresh random start, so its successor value is the running mean of
            # the start states' values (no terminal cut)
            boot = oracle_state.get("v0", 0.0) if done else v_next
            delta = move_reward - oracle_state.get("rho", 0.0) + boot - prev[1]
            oracle_state["rho"] = oracle_state.get("rho", 0.0) + float(avg) * delta
        else:
            delta = move_reward + float(HP["oracle_critic"].get("gamma", HP["gamma_env"])) * v_next - prev[1]
        ORACLE.adam(ORACLE.backward(prev[0], np.zeros(NUM_OUTPUT), -delta))   # critic only: 0.5 delta^2
    if nxt is not None and prev is None and HP["oracle_critic"].get("average"):   # an episode's first state
        oracle_state["v0"] = 0.99 * oracle_state.get("v0", v_next) + 0.01 * v_next
    oracle_state["prev"] = nxt
    return delta


# move_oracle {"rollouts" (16), "horizon" (30 moves), "gamma" (0.95 per move), "eps" (0.1), "safe" ("both"), "signal"
# ("best": +1 a best move / -1 otherwise; "adv": Q(taken) - mean Q; "adv_max"), "gain" (1), "seed" (0)} (2026-12-24, user:
# "a reward that always tells the policy if it did the best move"): before every move the Monte Carlo planner (mc_oracle,
# full state, fills the 5x5 board 40/40 with safe "both") scores the legal moves; when the move resolves, the signal of
# the move taken replaces the TD error in ExtTd on that step only (the oracle_critic's timing). No critic: a policy-side
# ceiling, not part of the method.
MOVE_ORACLE = None
if HP["move_oracle"] is not None:
    from rl import mc_oracle as _mco
    _mo = dict(HP["move_oracle"])
    MOVE_ORACLE = "pending"
    move_oracle_q = {"q": None}


def move_oracle_before(env):
    """Before env.step: if this step resolves a move, score the moves from the current state."""
    global MOVE_ORACLE
    if MOVE_ORACLE == "pending":
        MOVE_ORACLE = _mco.MCOracle(env.size, int(_mo.get("rollouts", 16)), int(_mo.get("horizon", 30)),
                                    float(_mo.get("gamma", 0.95)), float(_mo.get("eps", 0.1)),
                                    seed=int(_mo.get("seed", 0)), safe=_mo.get("safe", "both"),
                                    apple_gamma=_mo.get("apple_gamma"),
                                    apple_gain=float(_mo.get("apple_gain", 1.0)),
                                    death_gain=float(_mo.get("death_gain", 1.0)))
    move_oracle_q["q"] = (MOVE_ORACLE.q_values(env.snake, env.apples, env.direction, env.steps_since_last_apple)
                          if env.wait_count == 0 and not env.done else None)
    if move_oracle_q["q"] is not None and _mo.get("signal") in ("adv_pi", "adv_best"):
        if _mo.get("signal") == "adv_pi":
            move_oracle_q["p"] = move_oracle_policy(env)
        move_oracle_q["qg"] = move_oracle_qvec(move_oracle_q["q"])


def move_oracle_policy(env):
    """The policy's current action probabilities over absolute moves (pool readout softmax in units of the running
    decision margin, as the surrogate); the reverse pool counts as straight."""
    x = np.asarray(compiled_net.get_readout(policy).flatten(), dtype=np.float64)
    sc = HEADLESS_LAST.get("scale") or 0.0
    sc = sc * move_oracle_q.get("tm", 1.0)          # calibrated temperature (see move_oracle_signal)
    p = np.exp((x - x.max()) / sc) if sc > 1e-9 else np.ones(NUM_OUTPUT)
    p = p / p.sum()
    cur = _mco.DIRS.index(env.direction)
    pm = np.zeros(4)
    for a in range(NUM_OUTPUT):
        pm[cur if a == (cur + 2) % 4 else a] += p[a]
    return x, p, pm


def move_oracle_qvec(q):
    """The planner's Q per absolute move (a move missing from q, i.e. the reverse, gets 0 weight via the policy map).
    A move the escape check marks unsafe (a trap) scores as a death (-death_gain) when some move is safe; call right after
    q_values (last_safe belongs to that call)."""
    safe = MOVE_ORACLE.last_safe
    any_safe = any(safe.get(d, True) for d in q)
    dead = -MOVE_ORACLE.death_gain
    return np.array([(min(q[a], dead) if any_safe and not safe.get(a, True) else q[a]) if a in q else 0.0
                     for a in range(4)])


def move_oracle_signal(env):
    q, move_oracle_q["q"] = move_oracle_q["q"], None
    if q is None:
        return 0.0
    if _mo.get("signal") == "adv_best":     # user 2026-12-26: baseline the best move (V*), Q(taken) - max Q with
        q_g = move_oracle_q["qg"]           # traps scored as a death: a wrong move is corrected even when the policy
        d = _mco.DIRS.index(env.direction)  # always takes it (a V^pi baseline is zero for a deterministic policy)
        if d not in q:
            return 0.0
        return float(_mo.get("gain", 1.0)) * float(q_g[d] - max(q_g[k] for k in q))
    if _mo.get("signal") == "adv_pi":       # user 2026-12-25: the baseline is the current policy's value under the
        _, _, pm = move_oracle_q.pop("p")   # planner's Q (V^pi = sum_a pi(a) Q(a)), as TD's V adapts to the policy
        d = _mco.DIRS.index(env.direction)
        qg = move_oracle_q["qg"]
        if d not in q:
            return 0.0
        adv = float(qg[d] - pm @ qg)
        eta = float(_mo.get("calibrate", 0.0))     # the readout softmax is a display proxy, not the policy: one
        if eta > 0:                                # temperature factor adapts so the advantage averages zero over
            r = 0.99 * move_oracle_q.get("absA", abs(adv)) + 0.01 * abs(adv)   # the moves taken (an unbiased
            move_oracle_q["absA"] = r                                          # pi.Q baseline for the real policy)
            tm = move_oracle_q.get("tm", 1.0) * np.exp(-eta * adv / max(r, 1e-9))
            move_oracle_q["tm"] = float(np.clip(tm, 1e-3, 1e3))
            move_oracle_q["n"] = move_oracle_q.get("n", 0) + 1
            if move_oracle_q["n"] % 5000 == 0:
                print(f"move_oracle calibrate: temperature x{move_oracle_q['tm']:.3f}", flush=True)
        return float(_mo.get("gain", 1.0)) * adv
    return float(_mo.get("gain", 1.0)) * MOVE_ORACLE.signal(q, env.direction, _mo.get("signal", "best"))


def stage_move_oracle_dense(env):
    """move_oracle "dense" (user 2026-12-24: the best move is known before the decision, so score what the policy is
    about to do at every step, not only the move taken): every step the planner's best set for the upcoming move
    (cached per state: the state is fixed during a move) meets the policy's current pool readout p (softmax in units of
    the running decision margin, as the surrogate). dense "intent": ExtTd = +-gain (is the current argmax a best move),
    PG = p - onehot(argmax); dense "expected": ExtTd = gain, PG = -p (q - p.q), q = 1 on the best moves (the expected
    gradient over every action, taken or not; the table_teacher's form). The reverse pool counts as straight."""
    global MOVE_ORACLE
    if MOVE_ORACLE == "pending":
        move_oracle_before(env)
    pop = compiled_net.neuron_populations[policy]
    if env.done:
        set_ext_td(0.0)
        return
    key = (tuple(env.snake), tuple(env.apples), env.direction)
    if move_oracle_q.get("key") != key:
        q = MOVE_ORACLE.q_values(env.snake, env.apples, env.direction, env.steps_since_last_apple)
        move_oracle_q["key"], move_oracle_q["best"], move_oracle_q["qg"] = key, MOVE_ORACLE.best(q), move_oracle_qvec(q)
    best = move_oracle_q["best"]
    x = np.asarray(compiled_net.get_readout(policy).flatten(), dtype=np.float64)
    sc = HEADLESS_LAST.get("scale") or 0.0
    p = np.exp((x - x.max()) / sc) if sc > 1e-9 else np.ones(NUM_OUTPUT)
    p = p / p.sum()
    cur = _mco.DIRS.index(env.direction)
    as_move = lambda a: cur if a == (cur + 2) % 4 else a
    qv = np.array([1.0 if as_move(a) in best else 0.0 for a in range(NUM_OUTPUT)])
    gain = float(_mo.get("gain", 1.0))
    if _mo["dense"] == "intent":
        top = np.flatnonzero(x >= x.max() - 1e-9)
        a = int(np.random.choice(top))
        pg = p.copy()
        pg[a] -= 1.0
        set_ext_td(gain if qv[a] > 0 else -gain)
    elif _mo["dense"] == "expected":
        pg = -p * (qv - p @ qv)
        set_ext_td(gain)
    elif _mo["dense"] in ("intent_adv", "expected_adv"):   # graded: the planner's Q, baseline the policy's own value
        qg = move_oracle_q["qg"]                           # V^pi = p.Q (user 2026-12-25)
        qa = np.array([qg[as_move(a)] for a in range(NUM_OUTPUT)])
        if _mo["dense"] == "intent_adv":
            top = np.flatnonzero(x >= x.max() - 1e-9)
            a = int(np.random.choice(top))
            pg = p.copy()
            pg[a] -= 1.0
            set_ext_td(gain * float(qa[a] - p @ qa))
        else:
            pg = -p * (qa - p @ qa)
            set_ext_td(gain)
    else:
        raise ValueError("move_oracle dense: 'intent', 'expected', 'intent_adv' or 'expected_adv'")
    pop.vars["pre_PG"].view[:] = pg.astype(np.float32)
    pop.push_var_to_device("pre_PG")


def set_ext_td(x):
    vpop = compiled_net.neuron_populations[value]
    vpop.vars["ExtTd"].view[:] = x
    vpop.vars["ExtTd"].push_to_device()


BOOLEAN_CSV = None


def dump_parts():
    """diagnose_parts_every: save and zero every hidden connection's AccP / AccGp (keyed source->target)."""
    out_dir = f"outputs/{CSV_PREFIX}({REPETITION})_parts"
    os.makedirs(out_dir, exist_ok=True)
    arrays = {}
    for conn, sg in compiled_net.connection_populations.items():
        if conn.is_feedback or "AccP" not in sg.vars:
            continue
        key = f"{built.labels.get(conn.source(), conn.source().name)}->{built.labels.get(conn.target(), conn.target().name)}"
        for v, tag in (("AccP", "P"), ("AccGp", "G")):
            sg.vars[v].pull_from_device()
            arrays[f"{key}|{tag}"] = np.asarray(sg.vars[v].values, dtype=np.float32).copy()
            sg.vars[v].values = np.zeros_like(sg.vars[v].values)
            sg.vars[v].push_to_device()
    np.savez_compressed(f"{out_dir}/{compiled_net.genn_model.timestep}.npz", **arrays)


class MoveLog:
    """move_log: per-decision rows (with the TD errors that follow each decision) and probe dumps of the drift
    eligibility per move."""

    def __init__(self, cfg, env):
        self.every, self.n = int(cfg.get("probe_every", 250000)), int(cfg.get("probe_moves", 200))
        self.info_keys = list(env.move_info()) if hasattr(env, "move_info") else []
        self.aggregate = bool(cfg.get("aggregate", False))
        self.path = f"outputs/{CSV_PREFIX}({REPETITION})_moves.csv"
        self.dir = f"outputs/{CSV_PREFIX}({REPETITION})_moves"
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(["timestep", "episode", "switches", "ctype", "good", "action"]
                                   + [f"pool{i}" for i in range(NUM_OUTPUT)] + self.info_keys + ["td_after", "value",
                                                                                                  "value_mean"])
        self.pending, self.next_probe, self.probe = None, 0, None
        self.v_sum, self.v_n = 0.0, 0
        self.n_act = int(cfg.get("activity") or 0)
        self.act_pops = [(built.labels.get(p, p.name), gp) for p, gp in compiled_net.neuron_populations.items()
                         if "SpkCount" in gp.vars] if self.n_act else []
        self.act = {"ctype": [], "timestep": [], **{k: [] for k, _ in self.act_pops}}
        self.act_at = sorted(int(x) for x in (cfg.get("activity_at") or [0])) if self.n_act else []
        # recording: a window is active (counters clean); the window starting at 0 starts clean at the first decision
        self.act_rec = bool(self.act_at) and self.act_at[0] == 0
        self.act_start = self.act_at.pop(0) if self.act_rec else None
        self.conns = [(f"{built.labels.get(c.source(), c.source().name)}->"
                       f"{built.labels.get(c.target(), c.target().name)}", sg)
                      for c, sg in compiled_net.connection_populations.items()
                      if not c.is_feedback and "AccPx" in sg.vars]
        if cfg.get("include"):
            self.conns = [(k, sg) for k, sg in self.conns if any(x in k for x in cfg["include"])]

    def _take(self):
        out = {}
        for key, sg in self.conns:
            sg.vars["AccPx"].pull_from_device()
            out[key] = np.asarray(sg.vars["AccPx"].values, dtype=np.float32).copy()
            sg.vars["AccPx"].values = np.zeros_like(sg.vars["AccPx"].values)
            sg.vars["AccPx"].push_to_device()
        return out

    def _flush(self):
        if self.pending is not None and self.info_keys:
            # filled after the environment step of this decision (the cosine, speed and distance of the action taken;
            # 'good' = the action pointed within 45 degrees of the target)
            info = self.env.move_info()
            k0 = 6 + NUM_OUTPUT
            self.pending[k0:k0 + len(self.info_keys)] = [float(info[k]) for k in self.info_keys]
            self.pending[4] = int(self.env.good)
        if self.pending is not None:
            with open(self.path, "a", newline="") as f:
                csv.writer(f).writerow(self.pending)
            self.pending = None

    def decide(self, env, ep, action, pools):
        """At a decision, before env.step: the candidate shown during the move that just ended."""
        self._flush()
        t = compiled_net.genn_model.timestep
        vgp = compiled_net.neuron_populations[value]
        vgp.vars["PrevVal"].pull_from_device()
        v_now = float(np.asarray(vgp.vars["PrevVal"].view).ravel()[0])     # the critic's V at the decision step
        self.pending = [t, ep, env.switches, env.ctype, int(env.good), int(action) if np.ndim(action) == 0 else -1] + \
                       [float(x) for x in np.ravel(pools)] + [float("nan")] * len(self.info_keys) + [0.0, v_now,
                       (self.v_sum / self.v_n) if self.v_n else float("nan")]
        self.v_sum, self.v_n = 0.0, 0
        self.env = env
        if self.act_pops and not self.act_rec and self.act_at and t >= self.act_at[0]:
            self.act_start = self.act_at.pop(0)      # a new window: clear the counters, record from the next move
            self.act = {"ctype": [], "timestep": [], **{k: [] for k, _ in self.act_pops}}
            for k, gp in self.act_pops:
                if gp is MOTOR.get("gp"):           # (MOTOR also holds the readout's noise state: test the population)
                    continue
                gp.vars["SpkCount"].view[:] = 0.0
                gp.vars["SpkCount"].push_to_device()
            self.act_rec = True
        elif self.act_pops and self.act_rec and len(self.act["ctype"]) < self.n_act:
            for k, gp in self.act_pops:
                if gp is MOTOR.get("gp"):            # count decoders read (and zero) the motor counters first
                    self.act[k].append(np.asarray(MOTOR.get("win", MOTOR["last"])).astype(np.float32))
                    continue
                gp.vars["SpkCount"].pull_from_device()
                self.act[k].append(np.asarray(gp.vars["SpkCount"].view, dtype=np.float32).ravel().copy())
                gp.vars["SpkCount"].view[:] = 0.0
                gp.vars["SpkCount"].push_to_device()
            self.act["ctype"].append(env.ctype)
            self.act["timestep"].append(t)
            if len(self.act["ctype"]) == self.n_act:
                suffix = "" if self.act_start == 0 else f"_{self.act_start}"
                np.savez_compressed(f"outputs/{CSV_PREFIX}({REPETITION})_activity{suffix}.npz",
                                    **{k: np.array(v) for k, v in self.act.items()})
                self.act_rec = False
        if MOTOR:
            MOTOR["win"] = 0.0          # the motor counts of the next move start here (recorded or not)
        if not self.conns:
            return
        if self.probe is None and t >= self.next_probe:
            self._take()                   # starts clean at a move boundary: the next decision records a full move
            self.probe = {"t": [], "x": {k: [] for k, _ in self.conns}, "started": False}
            if self.aggregate:
                self.probe["agg"] = {k: (np.zeros((16, 2, sg.vars["AccPx"].values.size), np.float32), np.zeros((16, 2)),
                                         np.zeros(16)) for k, sg in self.conns}
            self.next_probe += self.every
            return
        if self.probe is not None:
            if self.probe["started"]:
                x = self._take()
                self.probe["t"].append(t)
                if self.aggregate:      # the move that just ended showed the candidate decided on now
                    ct = env.ctype
                    for k in x:
                        S, C, SQ = self.probe["agg"][k]
                        h = int(C[ct].sum()) % 2
                        S[ct, h] += x[k]
                        C[ct, h] += 1
                        SQ[ct] += float(x[k].astype(np.float64) @ x[k])
                else:
                    for k in x:
                        self.probe["x"][k].append(x[k])
            else:
                self._take()
            self.probe["started"] = True
            if len(self.probe["t"]) >= self.n:
                os.makedirs(self.dir, exist_ok=True)
                if self.aggregate:
                    out = {}
                    for k, (S, C, SQ) in self.probe["agg"].items():
                        out[f"{k}|S"], out[f"{k}|C"], out[f"{k}|SQ"] = S.astype(np.float32), C, SQ
                    for k, sg in self.conns:   # synapse -> (pre, post) neuron, in the order of the variables
                        try:
                            sg.pull_connectivity_from_device()
                            out[f"{k}|pre"] = np.asarray(sg.get_sparse_pre_inds()).copy()
                            out[f"{k}|post"] = np.asarray(sg.get_sparse_post_inds()).copy()
                        except Exception:  # not sparse connectivity: no indices
                            pass
                    np.savez_compressed(f"{self.dir}/agg_{self.probe['t'][0]}.npz", **out)
                    print(f"move_log: aggregate probe saved ({len(self.probe['t'])} moves)", flush=True)
                else:
                    np.savez_compressed(f"{self.dir}/{self.probe['t'][0]}.npz", timestep=np.array(self.probe["t"]),
                                        **{k: np.stack(v).astype(np.float16) for k, v in self.probe["x"].items()})
                self.probe = None

    def td(self, e, prev_val=None):
        """Every step: adds the step's TD error to the pending decision's td_after, and the critic's value to the
        running mean V over the move that is being shown (value_mean of the next decision)."""
        if self.pending is not None:
            self.pending[-3] += float(e)
        if prev_val is None:
            vgp = compiled_net.neuron_populations[value]
            vgp.vars["PrevVal"].pull_from_device()
            prev_val = float(np.asarray(vgp.vars["PrevVal"].view).ravel()[0])
        self.v_sum += float(prev_val); self.v_n += 1

    def end_episode(self):
        """After the drain: the last row is complete; the drain's increments are not a move of their own."""
        self._flush()
        self.v_sum, self.v_n = 0.0, 0          # the drain's values belong to no move
        if self.act_pops and self.act_rec and len(self.act["ctype"]) < self.n_act:
            for _, gp in self.act_pops:     # the drain is not a move: the next episode's first move starts clean
                gp.vars["SpkCount"].view[:] = 0.0
                gp.vars["SpkCount"].push_to_device()
        if self.probe is not None:
            self._take()
            self.probe["started"] = True   # the next episode's first decision closes a full move


MOVE_LOG = None


def log_boolean(ep):
    """boolean_head: per population, the mean on-fraction of the units' input bits (p) and outputs since the last call,
    and the mean over units of prod_{other inputs} (1 - 2 p): an input's linear (first-order) effect through a parity
    table, assuming independent inputs with the unit's mean on-fraction (0 when balanced; 1 is OR-like)."""
    global BOOLEAN_CSV
    k = int(HP["boolean_head"].get("k", 2))
    if BOOLEAN_CSV is None:
        BOOLEAN_CSV = f"outputs/{CSV_PREFIX}({REPETITION})_boolean.csv"
        with open(BOOLEAN_CSV, "w", newline="") as f:
            csv.writer(f).writerow(["episode", "population", "bit_on", "out_on", "parity_linear"])
    rows = []
    for idx, bpop in enumerate(built.boolean):
        npop = compiled_net.neuron_populations[bpop]
        vals = {}
        for v in ("BitSum", "OutSum", "Samples"):
            npop.vars[v].pull_from_device()
            vals[v] = np.asarray(npop.vars[v].view, dtype=np.float64).ravel().copy()
            npop.vars[v].view[:] = 0.0
            npop.vars[v].push_to_device()
        n = np.maximum(vals["Samples"], 1.0)
        p = vals["BitSum"] / (k * n)
        rows.append([ep, idx, float(p.mean()), float((vals["OutSum"] / n).mean()),
                     float((np.abs(1.0 - 2.0 * p) ** (k - 1)).mean())])
    with open(BOOLEAN_CSV, "a", newline="") as f:
        csv.writer(f).writerows(rows)


def noise_argmax_policy(logits, sigma, samples=256):
    """noise_argmax head: the policy it actually follows, P(argmax(logits + sigma xi) = a), estimated from fresh noise
    samples (for the logged policy and its plots; the action and the PG use the single sample drawn at the decision)."""
    wins = np.argmax(logits[None, :] + sigma * np.random.standard_normal((samples, NUM_OUTPUT)), axis=1)
    return np.bincount(wins, minlength=NUM_OUTPUT) / samples


HEADLESS_LAST = {"probs": None, "margin": None, "scale": None}
LOGIT_MEAN = {"m": None}     # logit_centre: running mean of the policy logits over decisions
LAYER_STATS = {}             # per hidden layer E population: running V, voltage loss against its own threshold, rate,
                             # and for LatchLIF the fraction latched (P > 0.5); updated once per move


def _layer_stats_update():
    """Per layer: mean V, the voltage-regulariser loss against that population's own threshold (ALIF v_thresh + Beta A;
    LatchLIF v_thresh - Kappa PThr: a latched neuron's threshold drops, possibly below 0, and its V sits far below
    because every spike subtracts the full v_thresh), and for latch layers the fraction latched."""
    for k, layer in enumerate(built.layers or ()):
        pop = layer[0]
        gp = compiled_net.neuron_populations.get(pop)
        if gp is None or "V" not in gp.vars:
            continue
        gp.vars["V"].pull_from_device(); v = np.asarray(gp.vars["V"].view, dtype=float)
        vt = float(getattr(pop.neuron, "v_thresh", 1.0)); latched = None
        if "PThr" in gp.vars:
            gp.vars["PThr"].pull_from_device(); gp.vars["Kappa"].pull_from_device(); gp.vars["P"].pull_from_device()
            thr = vt - np.asarray(gp.vars["Kappa"].view, float) * np.asarray(gp.vars["PThr"].view, float)
            latched = float(np.mean(np.asarray(gp.vars["P"].view) > 0.5))
        elif "A" in gp.vars:
            gp.vars["A"].pull_from_device(); gp.vars["Beta"].pull_from_device()
            thr = vt + np.asarray(gp.vars["Beta"].view, float) * np.asarray(gp.vars["A"].view, float)
        else:
            thr = vt
        nan_v = int(np.sum(~np.isfinite(v)))      # dead neurons (V NaN) are counted, not averaged
        ok = np.isfinite(v) & np.isfinite(np.broadcast_to(thr, v.shape))
        v_ok = v[ok] if ok.any() else np.zeros(1)
        thr_ok = np.broadcast_to(thr, v.shape)[ok] if ok.any() else np.zeros(1)
        loss = float(np.mean(np.maximum(v_ok - thr_ok, 0.0) + np.maximum(-v_ok - thr_ok, 0.0)))
        st = LAYER_STATS.setdefault(built.labels.get(pop, f"L{k + 1}_E"), {"v": float(np.mean(v_ok)), "loss": loss,
                                                                          "latched": latched})
        st["nan_v"] = nan_v
        st["v"] = 0.999 * st["v"] + 0.001 * float(np.mean(v_ok))
        st["loss"] = 0.999 * st["loss"] + 0.001 * loss
        if latched is not None:
            st["latched"] = latched if st["latched"] is None else 0.999 * st["latched"] + 0.001 * latched
        if "RelF" in gp.vars:   # learned credit relevance gate: mean gate and the fraction of neurons open (> 0.5)
            gp.vars["RelGate"].pull_from_device(); g = np.asarray(gp.vars["RelGate"].view, dtype=float)
            st["nan_gate"] = int(np.sum(~np.isfinite(g)))
            g = g[np.isfinite(g)] if np.isfinite(g).any() else np.zeros(1)
            gm, go = float(np.mean(g)), float(np.mean(g > 0.5))
            st["gate"] = (gm, go) if st.get("gate") is None else (0.999 * st["gate"][0] + 0.001 * gm,
                                                                0.999 * st["gate"][1] + 0.001 * go)


RELEVANCE_SNAPS = {}          # per population with the relevance gate: lists of per-neuron snapshots
RELPROP_SNAPS = {}            # per population with propagated relevance (RelR, RelMS)
RANK_SNAPS = {}               # per population with local ranking relevance
PIVOT_SNAPS = {}              # per population with pivotal-spike relevance


def _relevance_snapshot(ep):
    """Per-neuron state of the learned credit relevance gate, every population that has it: the gate, z = F^2 / V,
    the placebo level K-free (RelZp), F, V of the relevance target, and whether the membrane V is finite. Saved to
    outputs/<csv_prefix>(<repetition>)_relevance.npz (overwritten each time; arrays [snapshot, neuron])."""
    for pop, gp in compiled_net.neuron_populations.items():
        if "RpT" in gp.vars:          # pivotal-spike relevance (rule.relevance_pivot): R, trace, rate
            names = ("RpR", "RpT", "RpRate")
            d = PIVOT_SNAPS.setdefault(built.labels.get(pop, pop.name), {"ep": [], **{n: [] for n in names}})
            d["ep"].append(ep)
            for n in names:
                gp.vars[n].pull_from_device()
                d[n].append(np.array(gp.vars[n].view, dtype=np.float32).ravel())
            np.savez_compressed(f"outputs/{CSV_PREFIX}({REPETITION})_pivot.npz",
                                **{f"{k}__{n}": np.array(v) for k, dd in PIVOT_SNAPS.items() for n, v in dd.items()})
        if "RkTr" in gp.vars:         # local ranking relevance (rule.relevance_rank): R~, trace, partner mean, rate, psibar
            names = ("RkR", "RkTr", "RkNb", "RkRate", "RkPsi")
            d = RANK_SNAPS.setdefault(built.labels.get(pop, pop.name), {"ep": [], **{n: [] for n in names}})
            d["ep"].append(ep)
            for n in names:
                gp.vars[n].pull_from_device()
                d[n].append(np.array(gp.vars[n].view, dtype=np.float32).ravel())
            np.savez_compressed(f"outputs/{CSV_PREFIX}({REPETITION})_rank.npz",
                                **{f"{k}__{n}": np.array(v) for k, dd in RANK_SNAPS.items() for n, v in dd.items()})
        if "RelR" in gp.vars:         # propagated relevance (rule.relevance_prop): RelR history, [snapshot, neuron]
            gp.vars["RelR"].pull_from_device(); gp.vars["RelMS"].pull_from_device()
            d = RELPROP_SNAPS.setdefault(built.labels.get(pop, pop.name), {"ep": [], "r": [], "ms": []})
            d["ep"].append(ep); d["r"].append(np.array(gp.vars["RelR"].view, dtype=np.float32).ravel())
            d["ms"].append(np.array(gp.vars["RelMS"].view, dtype=np.float32).ravel())
            np.savez_compressed(f"outputs/{CSV_PREFIX}({REPETITION})_relprop.npz",
                                **{f"{k}__{n}": np.array(v) for k, dd in RELPROP_SNAPS.items() for n, v in dd.items()})
        if "RelF" not in gp.vars:     # no relevance connections (the gate is fixed at 1) or no gate
            continue
        vals = {}
        for name in ("RelGate", "RelF", "RelV", "RelZp", "V", "RelFP", "RelVP", "RelDm", "RelDa", "TdE"):
            gp.vars[name].pull_from_device(); vals[name] = np.array(gp.vars[name].view, dtype=np.float32).ravel()
        z = vals["RelF"] ** 2 / np.maximum(vals["RelV"], 1e-12)
        d = RELEVANCE_SNAPS.setdefault(built.labels.get(pop, pop.name), {k: [] for k in
                                                                      ("ep", "gate", "z", "zp", "v_finite",
                                                                       "f", "v", "fp", "vp", "dm", "da", "tde")})
        d["ep"].append(ep); d["gate"].append(vals["RelGate"]); d["z"].append(z); d["zp"].append(vals["RelZp"])
        d["v_finite"].append(np.isfinite(vals["V"]))
        for k, name in (("f", "RelF"), ("v", "RelV"), ("fp", "RelFP"), ("vp", "RelVP"), ("dm", "RelDm"),
                        ("da", "RelDa"), ("tde", "TdE")):
            d[k].append(vals[name])
    if RELEVANCE_SNAPS:
        out = {f"{lab}__{k}": np.asarray(v) for lab, d in RELEVANCE_SNAPS.items() for k, v in d.items()}
        np.savez_compressed(f"outputs/{CSV_PREFIX}({REPETITION})_relevance.npz", **out)


def _layer_stats_str():
    parts = []
    for name, st in LAYER_STATS.items():
        extra = f", latched {st['latched']:.2f}" if st.get("latched") is not None else ""
        if st.get("gate") is not None:
            extra += f", gate {st['gate'][0]:.2f} open {st['gate'][1]:.2f}"
            if st.get("nan_gate"):
                extra += f", NaN gates {st['nan_gate']}"
        if st.get("nan_v"):
            extra += f", NaN V {st['nan_v']}"
        parts.append(f"{name} V {st['v']:.2f} (vloss {st['loss']:.2f}{extra})")
    return " | ".join(parts)


def headless_contrast(stats):
    """headless display proxy for the discrete decoders: softmax of the pool statistics in units of the running mean
    decision margin (EMA 0.99), so a typical margin shows the winner at ~0.73 and a decisive one near 1, whatever
    the statistic's scale (uniform when all are equal). Display only: no policy is defined."""
    x = np.asarray(stats, dtype=np.float64)
    m = HEADLESS_LAST["margin"] or 0.0
    sc = HEADLESS_LAST["scale"]
    sc = m if sc is None else 0.99 * sc + 0.01 * m
    HEADLESS_LAST["scale"] = sc
    if not sc or sc <= 1e-9:
        return np.full(NUM_OUTPUT, 1.0 / NUM_OUTPUT)
    z = np.exp((x - x.max()) / sc)
    return z / z.sum()


def headless_share(pool_activity):
    """headless display proxy: each motor pool's share of the pools' total activity (uniform when all are silent)."""
    a = np.maximum(np.asarray(pool_activity, dtype=np.float64), 0.0)
    return a / a.sum() if a.sum() > 0 else np.full(NUM_OUTPUT, 1.0 / NUM_OUTPUT)


def headless_steer(pool_activity, dir_idx):
    """headless decoder 'vector': the left / right pools' population vector x = (right - left) / (right + left)
    steers relative to the heading (x < -threshold: turn left, x > threshold: turn right, else forward; silent
    pools: forward). Returns the absolute direction, the policy error (0) and the logged pool shares."""
    a = np.maximum(np.asarray(pool_activity, dtype=np.float64), 0.0)
    x = (a[1] - a[0]) / (a[0] + a[1]) if a.sum() > 0 else 0.0
    th = float(HP["headless"].get("threshold", 0.1))
    turn = -1 if x < -th else (1 if x > th else 0)
    return (dir_idx + turn) % 4, np.zeros(NUM_OUTPUT), headless_share(a)


MOTOR = {}


def headless_counts():
    """Count decoders: each motor pool's statistic of its neurons' spike counts since the last call (the counters of
    the motor population are zeroed; the counts are kept in MOTOR["last"] for the move log)."""
    motor_info()
    gp = MOTOR["gp"]
    gp.vars["SpkCount"].pull_from_device()
    c = np.asarray(gp.vars["SpkCount"].view, dtype=np.float64).ravel().copy()
    gp.vars["SpkCount"].view[:] = 0.0
    gp.vars["SpkCount"].push_to_device()
    MOTOR["last"] = c
    MOTOR["win"] = MOTOR.get("win", 0.0) + c       # summed since the move log last read it (the arm reads every step)
    dec = HP["headless"]["decoder"]
    if dec == "popvec":
        if "u" not in MOTOR:
            ang = np.random.default_rng(int(HP["headless"]["seed"]) + 7).uniform(0, 2 * np.pi, c.size)
            MOTOR["u"] = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        return float(HP["headless"].get("gain", 4.0)) * (c @ MOTOR["u"]) / max(c.sum(), 1.0)
    out = np.zeros(NUM_OUTPUT)
    for a in range(NUM_OUTPUT):
        x = c[MOTOR["pools"] == a]
        if dec == "joints":
            out[a] = x.mean()
        elif dec == "max":
            out[a] = x.max()
        elif dec == "topk":
            out[a] = np.sort(x)[-int(HP["headless"].get("k", 5)):].mean()
        else:
            b = float(HP["headless"].get("beta", 1.0))
            out[a] = (np.log(np.mean(np.exp(b * (x - x.max())))) + b * x.max()) / b
    return out


def motor_info():
    """The motor population and its pools (same layout as the network's: headless "pools", random or contiguous)."""
    if "pools" not in MOTOR:
        pop = built.fields[0] if built.fields is not None else built.layers[-1][0]
        n = int(np.prod(pop.shape))
        MOTOR.update(gp=compiled_net.neuron_populations[pop], label=built.labels.get(pop, pop.name),
                     pools=netspec.motor_pools(n, NUM_OUTPUT, int(HP["headless"]["seed"]),
                                                     HP["headless"].get("pools", "random"), tuple(pop.shape)))
    return MOTOR


def headless_pool_homeo(action):
    """headless pool_homeo: every motor pool's bias current moves toward its fair share of the decisions,
    b_k += rate (1 / K - [k won]) (the pool knows whether it won: an efference copy), written to PoolBias."""
    rate = float(HP["headless"].get("pool_homeo", 0.0))
    if rate <= 0:
        return
    info = motor_info()
    hb = MOTOR.setdefault("hb", np.zeros(NUM_OUTPUT))
    hb += rate * (1.0 / NUM_OUTPUT - (np.arange(NUM_OUTPUT) == action))
    var = info["gp"].vars["PoolBias"]
    var.view[:] = np.reshape(hb[info["pools"]], var.view.shape)
    var.push_to_device()


def headless_counts_reset():
    """After the drain: the drain's spikes are not part of the next episode's first move."""
    if "gp" in MOTOR:
        MOTOR["gp"].vars["SpkCount"].view[:] = 0.0
        MOTOR["gp"].vars["SpkCount"].push_to_device()
        MOTOR["win"] = 0.0


def headless_joints(stats):
    """headless decoder "joints" (the arm, every step): the two joint velocities from a trace of the four pools'
    statistics (flexor and extensor per joint; trace decay joints_decay, default 0.9 per step). Without surrogate_sigma the action is the decoded velocities and no policy error is sent; with
    it, e-prop's Gaussian surrogate draws the action around them and sends the score back through the pool membership.
    The logged policy is a display proxy (each pool's share of the statistics)."""
    d = float(HP["headless"].get("joints_decay", 0.9))     # per-step counts are mostly 0 / 1: a short trace of them
    tr = MOTOR.get("jtrace")
    tr = np.asarray(stats, dtype=np.float64) * (1 - d) if tr is None else d * tr + (1 - d) * np.asarray(stats)
    MOTOR["jtrace"] = tr
    omega = motor.joint_velocities(tr, HP["headless"].get("gain", 3.0), HP["headless"].get("joints_soft", 0.0))
    rate = float(HP["headless"].get("joints_balance", 0.0))
    if rate > 0:                    # antagonist balance: each axis' mean command is held near zero by the pools' bias
        info = motor_info()
        hb = MOTOR.setdefault("hb", np.zeros(NUM_OUTPUT))
        hb[0::2] -= rate * omega; hb[1::2] += rate * omega
        var = info["gp"].vars["PoolBias"]
        var.view[:] = np.reshape(hb[info["pools"]], var.view.shape)
        var.push_to_device()
    sg = HP["headless"].get("surrogate_sigma")
    if HP["headless"].get("joints_dist") == "beta":     # the Beta surrogate: exact score per pool, bounded actions
        action, pg, _ = motor.joint_beta(tr, float(HP["headless"].get("beta_scale", 50.0)), np.random,
                                                float(HP["headless"].get("beta_max", 50.0)))
    elif sg is None:
        action, pg = omega, np.zeros(NUM_OUTPUT)
    else:
        sl = HP["headless"].get("surrogate_learn")
        gains = None
        if sl:                      # the learned surrogate: the decoder's local Jacobian from the pools' own changes
            if "sgain" not in MOTOR:
                MOTOR["sgain"] = motor.SurrogateGain(len(omega), float(sl.get("rate", 0.05)))
            if sl.get("signal", "command") == "command":
                gains = MOTOR["sgain"].update(tr, omega)       # efference copy of the decoded command
            else:
                gains = MOTOR["sgain"].gains()                 # proprioception: updated below from the movement
        action, pg, MOTOR["ou"] = motor.joint_surrogate(omega, sg, np.random,
                                                               HP["headless"].get("surrogate_rho", 0.0), MOTOR.get("ou"),
                                                               gains)
        if sl and sl.get("signal", "command") == "movement":
            MOTOR["sgain"].update(tr, action)
        if sl:
            MOTOR["sgn"] = MOTOR.get("sgn", 0) + 1
            if MOTOR["sgn"] % 50000 == 0:
                print(f"surrogate_learn step {MOTOR['sgn']}: gains {np.round(MOTOR['sgain'].gains(), 3).tolist()}",
                      flush=True)
    probs = headless_share(np.asarray(stats, dtype=np.float64))
    HEADLESS_LAST["probs"] = probs
    return action, pg, probs


def arm_readout_policy(readout):
    """arm_readout (no headless): the learned readout is a Gaussian policy over the joint velocities: readout units
    (2j, 2j + 1) give joint j's mean, gain * (r_2j - r_2j+1), the action is drawn around it with s.d. sigma (white,
    or an OU process with per-step correlation rho; the score is the innovation's) and the exact score goes back to
    the two readout units with opposite signs (PG = -d log pi / d readout up to the 1 / sigma scale, the surrogate's
    convention). The environment clips what it executes; the score is the unclipped sample's.
    "dist": "beta": a bounded Beta policy instead (motor.beta_policy: alpha from unit 2j, beta from 2j + 1,
    action 2 x - 1; no clipping, the concentration alpha + beta set by the pair's drive; "gain" scales the readout,
    "max_conc" caps alpha and beta)."""
    cfg = HP["arm_readout"]
    if cfg.get("dist", "gaussian") == "beta":                 # bounded: a Beta per axis from the antagonist pair
        action, pg, mean = motor.beta_policy(readout, np.random, float(cfg.get("gain", 1.0)),
                                                    float(cfg.get("max_conc", 50.0)))
        probs = np.clip(np.stack([mean, -mean], 1).ravel(), 0, None)
        probs = probs / probs.sum() if probs.sum() > 0 else np.full(len(probs), 1.0 / len(probs))
        return action, pg, probs
    r = np.asarray(readout, dtype=np.float64).reshape(-1, 2)
    gain = float(cfg.get("gain", 1.0))
    mean = gain * (r[:, 0] - r[:, 1])
    action, pg, MOTOR["ou"] = motor.joint_surrogate(mean, float(cfg.get("sigma", 0.1)), np.random,
                                                           float(cfg.get("rho", 0.0)), MOTOR.get("ou"))
    probs = np.clip(np.stack([mean, -mean], 1).ravel(), 0, None)
    probs = probs / probs.sum() if probs.sum() > 0 else np.full(len(probs), 1.0 / len(probs))
    return action, gain * pg, probs                   # probs: a display proxy only


def headless_decide(pool_activity):
    """headless: act on the most active motor pool (ties at random). Returns the action, the policy error sent back
    (0, or the softmax surrogate with surrogate_tau) and the logged policy (headless_contrast of the pool statistics,
    a display proxy since no policy is defined, or the surrogate); the decision margin goes to HEADLESS_LAST.
    surrogate_tau "auto": the temperature is the running mean decision margin (the display proxy's scale), so the
    surrogate follows the network's own decisiveness instead of a fixed scale. surrogate_sample: the action is drawn
    from the surrogate softmax (then the logged policy is the policy that acted and e-prop's score is exact; the
    exploration is the temperature's, not the network's own variability)."""
    best = np.flatnonzero(pool_activity >= pool_activity.max() - 1e-9)
    action = int(np.random.choice(best))
    top = np.sort(np.asarray(pool_activity, dtype=np.float64))
    HEADLESS_LAST["margin"] = float(top[-1] - top[-2]) if top.size > 1 else 0.0
    tau = HP["headless"].get("surrogate_tau")
    if tau is None:
        headless_pool_homeo(action)
        HEADLESS_LAST["probs"] = headless_contrast(pool_activity)
        return action, np.zeros(NUM_OUTPUT), HEADLESS_LAST["probs"]
    if tau == "auto":
        surrogate = headless_contrast(pool_activity)      # softmax(activity / running mean margin)
    else:
        z = np.exp((pool_activity - pool_activity.max()) / float(tau))
        surrogate = z / z.sum()
    if HP["headless"].get("surrogate_sample"):
        action = int(np.random.choice(NUM_OUTPUT, p=surrogate))
    headless_pool_homeo(action)
    onehot = np.zeros(NUM_OUTPUT)
    onehot[action] = 1.0
    HEADLESS_LAST["probs"] = surrogate
    return action, surrogate - onehot, surrogate


def cnn_fields():
    """The fields' spike counts since the last decision, as a (sheet, 2 x channels) image; the counters are zeroed."""
    imgs = []
    for fld in built.fields:
        npop = compiled_net.neuron_populations[fld]
        npop.vars["SpkCount"].pull_from_device()
        imgs.append(np.asarray(npop.vars["SpkCount"].view, dtype=np.float64).reshape(fld.shape) / WAIT_INC)
        npop.vars["SpkCount"].view[:] = 0.0
        npop.vars["SpkCount"].push_to_device()
    return np.concatenate(imgs, axis=-1)


def cnn_accumulate():
    """After every timestep: add the value head's TD error (discounted from the move's decision) to the advantage of
    the CNN's current move. Summed over a move the per-step TD errors telescope to r + gamma^n V(t + n) - V(t)."""
    if cnn_state["prev"] is None:
        return
    vpop = compiled_net.neuron_populations[value]
    vpop.vars["E"].pull_from_device()
    cnn_state["adv"] += cnn_state["disc"] * float(np.asarray(vpop.vars["E"].view).ravel()[0])
    cnn_state["disc"] *= gamma


def cnn_learn_move():
    """The CNN actor learns its last move (state, action) from the move's advantage."""
    prev = cnn_state["prev"]
    if prev is not None and prev[2] is not None:
        CNN.learn(prev[0], prev[1], prev[2], cnn_state["adv"], train_value=False)
    cnn_state.update(adv=0.0, disc=1.0)


def cnn_decide():
    """CNN actor at a decision: learn the move that just ended, then return this state's logits and policy."""
    cnn_learn_move()
    logits, _, cache = CNN.forward(cnn_fields())
    cnn_state.update(prev=[cache, logits, None], probs=CNN.policy(logits))
    return logits, cnn_state["probs"]


def cnn_terminal():
    """CNN actor at the end of an episode (after the drain): learn the final move; the next episode starts afresh."""
    cnn_learn_move()
    cnn_state["prev"] = None


class EpisodicDebug:
    """episodic_debug: per-step log of the value head and two lambda-traces for the first n episodes."""

    def __init__(self, n, path):
        import csv
        self.n, self.f = n, open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["timestep", "episode", "phase", "ep_mode", "E", "prev_val", "reward", "value",
                         "hidden_trace", "readout_trace"])
        groups = compiled_net.connection_populations
        self.hidden = next((sg for c, sg in groups.items() if "RLNoiseTrace" in sg.vars or "RLNoisePtrace" in sg.vars),
                           None)
        self.htrace = None if self.hidden is None else ("RLNoiseTrace" if "RLNoiseTrace" in self.hidden.vars
                                                       else "RLNoisePtrace")
        self.readout = next((sg for c, sg in groups.items() if c.target() is value and not c.is_feedback
                             and "RLTrace" in sg.vars), None)

    def log(self, episode, phase):
        if episode >= self.n:
            return
        vpop = compiled_net.neuron_populations[value]
        names = ["E", "PrevVal", "reward"] + (["EpMode"] if "EpMode" in vpop.vars else [])
        for v in names:
            vpop.vars[v].pull_from_device()
        get = lambda v: float(np.asarray(vpop.vars[v].view).ravel()[0])

        def tsum(sg, var):
            if sg is None:
                return float("nan")
            sg.vars[var].pull_from_device()
            return float(np.abs(sg.vars[var].values).sum())
        self.w.writerow([compiled_net.genn_model.timestep, episode, phase,
                         get("EpMode") if "EpMode" in vpop.vars else float("nan"), get("E"), get("PrevVal"),
                         get("reward"), float(compiled_net.get_readout(value)[0].mean()),
                         tsum(self.hidden, self.htrace), tsum(self.readout, "RLTrace")])
        self.f.flush()


def relay_reward_context():
    """Reward relay (network.reward_relay): the value head's decaying reward variable, read every step, sets the relay
    population's rates (ON: tanh(max(r, 0) / s), OFF: tanh(max(-r, 0) / s) times the input rate scale, s the size of
    one delivered reward)."""
    if RELAY_POP is None:
        return
    vpop = compiled_net.neuron_populations[value]
    vpop.vars["reward"].pull_from_device()
    r = float(np.asarray(vpop.vars["reward"].view).ravel()[0]) / reward_scale
    n = RELAY_POP.shape[0] // 2
    rates = np.empty(2 * n, dtype=np.float32)
    rates[:n] = INPUT_RATE_SCALE * np.tanh(max(r, 0.0))
    rates[n:] = INPUT_RATE_SCALE * np.tanh(max(-r, 0.0))
    compiled_net.set_input({RELAY_POP: rates})

train_callback_list = CallbackList(
    [*set(compiled_net.base_train_callbacks)] + [Checkpoint(serialiser)],
    compiled_network=compiled_net,
    num_batches=1, 
    num_epochs=1
)

all_metrics = {}

####################### TRAIN #######################
#####################################################

def obs_to_poisson_rate(obs):
    """Convert Snake's [0, 1] RGB observation to Poisson rates.

    This matches the Pong script: PoissonInput performs the stochastic spike
    generation on-device every simulated timestep, so the CPU only supplies
    the current rate image when the environment observation changes.
    """
    return (np.clip(obs, 0.0, 1.0) * INPUT_RATE_SCALE).astype(np.float32)


# Legacy host-side spike encoders retained for reference; not used with PoissonInput.
def make_repeated_spikes(
    indices,
    base_timestep,
    input_size,
    K,
    period=1,
    spike_prob=0.5
):
    """
    Probabilistic spike encoding.
    Each active input neuron fires with probability spike_prob at each timestep.
    """
    if len(indices) == 0 or K <= 0:
        return preprocess_spikes(
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            input_size
        )
    indices = np.asarray(indices, dtype=np.int64)

    times = []
    idxs = []

    for k in range(K):
        t = base_timestep + k * period

        # Bernoulli sampling
        mask = np.random.rand(len(indices)) < spike_prob
        if not np.any(mask):
            continue

        fired = indices[mask]
        times.append(np.full(len(fired), t, dtype=np.int64))
        idxs.append(fired)

    if len(times) == 0:
        return preprocess_spikes(
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            input_size
        )

    times = np.concatenate(times)
    idxs = np.concatenate(idxs)

    return preprocess_spikes(times, idxs, input_size)

def make_poisson_spikes(
    values,    
    base_timestep,
    input_size,
    K,
    bg_noise=0.0   
):
    values = np.clip(values + bg_noise, 0.0, 1.0) * 0.5
    # print(values)
    # for i in range(INPUT_SHAPE[0]):
    #     print()
    #     for _ in range(3):
    #         for j in range(INPUT_SHAPE[1]):
    #                 symbol = ""
    #                 if values[i*INPUT_SHAPE[1]*INPUT_SHAPE[2] + j* INPUT_SHAPE[2] + 0] > 0.1:
    #                     symbol += "r"
    #                 else:
    #                     symbol += "-"
    #                 if values[i*INPUT_SHAPE[1]*INPUT_SHAPE[2] + j* INPUT_SHAPE[2] + 1] > 0.1:
    #                     symbol += "g"
    #                 else:
    #                     symbol += "-"
    #                 if values[i*INPUT_SHAPE[1]*INPUT_SHAPE[2] + j* INPUT_SHAPE[2] + 2] > 0.1:
    #                     symbol += "b"
    #                 else:
    #                     symbol += "-"
    #                 print(symbol, end="  ")
    #         print()
    # print()

    times = []
    idxs = []

    for i, v in enumerate(values):
        if v <= 0:
            continue

        # Sample K Bernoulli trials with probability = intensity
        spikes = np.random.rand(K) < v

        if not np.any(spikes):
            continue

        spike_times = base_timestep + np.nonzero(spikes)[0]

        times.append(spike_times.astype(np.int64))
        idxs.append(np.full(len(spike_times), i, dtype=np.int64))

    if not times:
        return preprocess_spikes(
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            input_size
        )

    return preprocess_spikes(
        np.concatenate(times),
        np.concatenate(idxs),
        input_size
    )

# --- Helper: optionally compress frames before sending to reduce IPC size ---
def encode_frame(frame, compress=True, ext='.png', quality=80):
    if not compress:
        return frame
    ret, buf = cv2.imencode(ext, frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ret:
        return frame
    return buf.tobytes()

def decode_frame(blob_or_array):
    if isinstance(blob_or_array, bytes):
        arr = np.frombuffer(blob_or_array, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    return blob_or_array

# --- Visualization process: matplotlib live charts ---
def viz_plots_loop(metrics_q: Queue, stop_event: mp.Event):
    plt.ion()
    fig, (ax1, ax1b, ax2, ax3) = plt.subplots(4, 1, figsize=(10, 12))

    plt.subplots_adjust(hspace=0.5)
    # initial empty lines
    snake_len_line, = ax1.plot([], [], label='Snake length', color=(0, 0.8, 0.1, 0.5), zorder=1)
    line_reward,    = ax1.plot([], [], label='Total Reward', color=(0, 0.1, 0.8, 0.5), zorder=2)
    avg_line,       = ax1.plot([], [], label='Running Avg',  color=(0.8, 0.05, 0.05, 1.0), zorder=3)

    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('Training Progress')
    ax1.legend()

    line_reward_recent, = ax1b.plot([], [], label=f'Reward (last {WINDOW_EPISODES})')
    avg_line_recent,    = ax1b.plot([], [], label=f'Avg (last {WINDOW_EPISODES})')
    ax1b.set_title(f'Recent Training (last {WINDOW_EPISODES} episodes)')
    ax1b.legend()


    value_line, = ax2.plot([], [], label='Value' + (' (network part: V - W.R)' if HP['value_reward_feature'] else ''))
    reward_trace_line, = ax2.plot([], [], label='Ideal value (realised return' + (' of r - avg' if HP['reward_centring'] else '') + (' - W.R' if HP['value_reward_feature'] else '') + (', mean-aligned)' if HP['gamma_env'] == 1.0 else ')'))
    # value_function_line, = ax2.plot([], [], label='Value Function')

    ax2.set_title('Value vs ideal value (best run)')
    ax2.set_xlabel('Frame')
    ax2.set_ylabel('Value')
    ax2.legend()

    prob_img = ax3.imshow(np.zeros((NUM_OUTPUT_CHART,1)), aspect='auto', origin='lower', vmin=0, vmax=1)
    ax3.set_xlabel('Timestep'); ax3.set_ylabel('Action'); ax3.set_title('Action probs (best run)')
    fig.colorbar(prob_img, ax=ax3, fraction=0.02, pad=0.04)

    # local buffers
    ep_list = []
    rewards = []
    avgs = []
    lens = []
    best_values = []
    best_reward_traces = []
    best_value_function_values = []
    vp_starts, ep_lines = [], []
    best_probs = None
    last_switch = 0                    # snake_switch: dashed line at every task switch

    last_plot_time = 0.0
    plot_interval = 0.2  # seconds

    while not stop_event.is_set():
        while not metrics_q.empty():
            metrics = metrics_q.get_nowait()
            # expected fields: {'ep': int, 'reward': float, 'running_avg': float, 'snake_len': int,
            #                   'best_values': [..] (optional), 'best_probs': 2D array (optional)}
            ep = metrics.get('ep')
            if ep is not None:
                ep_list.append(ep)
                rewards.append(metrics.get('reward', 0.0))
                avgs.append(metrics.get('running_avg', 0.0))
                lens.append(metrics.get('snake_len', 0))
                if metrics.get('switch', 0) > last_switch:
                    last_switch = metrics['switch']
                    ax1.axvline(ep, color='k', ls='--', lw=0.8, alpha=0.6)
                    ax1.set_title(f'Training Progress (task {last_switch})')
            if 'best_values' in metrics:
                best_values = metrics['best_values']
                vp_starts = metrics.get('vp_starts', [])
                best_reward_traces = metrics['best_reward_traces']
                best_value_function_values = metrics['best_value_function_values']
            if 'best_probs' in metrics:
                best_probs = metrics['best_probs']

        if len(ep_list) > 0:
            axis = ep_list
            line_reward.set_data(axis, rewards)
            avg_line.set_data(axis, avgs)
            snake_len_line.set_data(axis, lens)
            ax1.relim(); ax1.autoscale_view()

        if len(rewards) > 0:
            recent_rewards = rewards[-WINDOW_EPISODES:]
            recent_avgs = avgs[-WINDOW_EPISODES:]

            axis_recent = np.arange(len(recent_rewards))
            line_reward_recent.set_data(axis_recent, recent_rewards)
            avg_line_recent.set_data(axis_recent, recent_avgs)

            ax1b.relim()
            ax1b.autoscale_view()

        if best_values:
            value_line.set_data(range(len(best_values)), best_values)
            reward_trace_line.set_data(range(len(best_reward_traces)), best_reward_traces)
            for ln in ep_lines:
                ln.remove()
            ep_lines = [ax2.axvline(i, color='k', ls=':', lw=0.6, alpha=0.5) for i in vp_starts]
            # value_function_line.set_data(range(len(best_value_function_values)), best_value_function_values)
            ax2.relim(); ax2.autoscale_view()

        if best_probs is not None:
            data = np.array(best_probs).T                     # shape: (n_actions, time_steps)
            n_actions, time_steps = data.shape

            prob_img.set_data(data)

            # IMPORTANT: force full stretching just like original code
            prob_img.set_extent([0, time_steps, 0, n_actions])

            ax3.set_xlim(0, time_steps)
            ax3.set_ylim(0, n_actions)
            ax3.set_aspect('auto')

        plt.pause(0.1)
        time.sleep(0.1)  # give CPU a break

    plt.close(fig)

# --- Visualization process: show best + random runs using OpenCV ---
_window_shapes = {}


def _fit_window(window, frame):
    """Keep the window 600 px high with the frame's aspect ratio (snake_switch frames are wider)."""
    shape = frame.shape[:2]
    if _window_shapes.get(window) != shape:
        _window_shapes[window] = shape
        cv2.resizeWindow(window, int(600 * shape[1] / shape[0]), 600)


def viz_runs_loop(
        best_run_q: Queue, 
        random_run_q: Queue, 
        stop_event: mp.Event, 
        decompress=True):
    # best run stored as encoded frames (bytes) or arrays; we'll decode on display
    best_run = []
    random_run = []
    window_best = "Best Run"
    window_random = "Random Run"

    cv2.namedWindow(window_best)
    cv2.namedWindow(window_random)
    cv2.resizeWindow(window_best, 600, 600)
    cv2.resizeWindow(window_random, 600, 600)

    t = 0
    while not stop_event.is_set():
        try:
            while True:
                # latest best run (replace)
                br = best_run_q.get_nowait()
                if br is None:
                    stop_event.set()
                    break
                # br is expected to be list of frames (encoded or arrays)
                best_run = br
        except Exception:
            pass

        try:
            while True:
                rr = random_run_q.get_nowait()
                if rr is None:
                    stop_event.set()
                    break
                random_run = rr
        except Exception:
            pass

        # Play best run in one window, cycling
        if best_run:
            if stop_event.is_set():
                break
            f_blob = best_run[t%len(best_run)]
            frame = decode_frame(f_blob) if decompress else f_blob
            if frame is None:
                continue
            _fit_window(window_best, frame)
            cv2.imshow(window_best, frame)
            key = cv2.waitKey(1)  # adjust speed here
            if key == 27:  # Esc to exit
                stop_event.set()
                break

        # Play random run (if provided) once (or cycle)
        if random_run and t%(len(random_run)+10) < len(random_run):
            f_blob = random_run[t%(len(random_run)+10)]
            if stop_event.is_set():
                break
            frame = decode_frame(f_blob) if decompress else f_blob
            if frame is None:
                continue
            _fit_window(window_random, frame)
            cv2.imshow(window_random, frame)
            key = cv2.waitKey(1)
            if key == 27:
                stop_event.set()
                break

        time.sleep(0.1)
        t += 1

    cv2.destroyWindow(window_best)
    cv2.destroyWindow(window_random)


def viz_sigma_loop(sigma_q: Queue, stop_event: mp.Event, shape_e, shape_i):
    plt.ion()
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
    plt.subplots_adjust(hspace=0.4, wspace=0.3)

    # 1 — Mean log sigma over time
    sigma_mean_e_line, = ax1.plot([], [], label='E layer', color='orange')
    sigma_mean_i_line, = ax1.plot([], [], label='I layer', color='blue')
    ax1.set_title('mean log sigma over training\nlog(-1)→σ=0.37  log(-2)→σ=0.14  log(-7)→σ=0.001')
    ax1.set_ylabel('log sigma')
    ax1.legend(fontsize=8)

    # 2 — Current sigma distribution histogram
    ax2.set_title('sigma distribution — current')
    ax2.set_xlabel('sigma')

    # 3 — Log sigma heatmap over neurons and time (E layer)
    sigma_hist_img_e = ax3.imshow(np.zeros((shape_e[0]*shape_e[1], 1)), 
                                   aspect='auto', cmap='RdBu_r', vmin=-8, vmax=1)
    ax3.set_title('log sigma per neuron over time — E')
    ax3.set_xlabel('episode sample')
    ax3.set_ylabel('neuron index')
    fig.colorbar(sigma_hist_img_e, ax=ax3, fraction=0.02, pad=0.04)

    # 4 — 2D spatial heatmap of current sigma (E layer only, I layer smaller)
    heatmap_img = ax4.imshow(np.zeros(shape_e[:2]), aspect='auto',
                          cmap='RdBu_r', vmin=-8, vmax=0)
    
    ax4.set_title('log sigma spatial map — E (current)')
    fig.colorbar(heatmap_img, ax=ax4, fraction=0.02, pad=0.04)

    # local buffers
    sigma_mean_e_history = []
    sigma_mean_i_history = []
    sigma_dist_e_history = []

    while not stop_event.is_set():
        try:
            while True:
                data = sigma_q.get_nowait()
                log_sigma_e = data['E']
                log_sigma_i = data['I']

                # update buffers
                sigma_mean_e_history.append(log_sigma_e.mean())
                sigma_mean_i_history.append(log_sigma_i.mean())
                sigma_dist_e_history.append(log_sigma_e.copy())

                # 1 — mean over time
                sigma_mean_e_line.set_data(range(len(sigma_mean_e_history)), sigma_mean_e_history)
                sigma_mean_i_line.set_data(range(len(sigma_mean_i_history)), sigma_mean_i_history)
                ax1.relim(); ax1.autoscale_view()

                # 2 — current distribution
                ax2.cla()
                ax2.hist(np.exp(log_sigma_e), bins=40, alpha=0.6, 
                         color='orange', label=f'E mean={np.exp(log_sigma_e).mean():.3f}')
                ax2.hist(np.exp(log_sigma_i), bins=40, alpha=0.6,
                         color='blue', label=f'I mean={np.exp(log_sigma_i).mean():.3f}')
                ax2.set_title('sigma distribution — current')
                ax2.set_xlabel('sigma')
                ax2.legend(fontsize=8)

                # 3 — heatmap over neurons and time
                e_arr = np.array(sigma_dist_e_history).T  # (N_e, T)
                sigma_hist_img_e.set_data(e_arr)
                sigma_hist_img_e.set_extent([0, e_arr.shape[1], 0, e_arr.shape[0]])
                ax3.set_xlim(0, e_arr.shape[1])
                ax3.set_ylim(0, e_arr.shape[0])

                # 4 — spatial map
                heatmap_img.set_data(log_sigma_e.reshape(shape_e).mean(axis=2))
                # After set_data:
                vmin = log_sigma_e.min()
                vmax = log_sigma_e.max()
                heatmap_img.set_clim(vmin, vmax)
                sigma_hist_img_e.set_clim(vmin, vmax)
                ax4.set_title(f'log sigma spatial map — E  mean={log_sigma_e.mean():.3f}  std={log_sigma_e.std():.3f}')
                ax4.set_title(f'log sigma spatial map — E  std={log_sigma_e.std():.3f}')

        except Exception:
            pass

        plt.pause(0.03)
        time.sleep(0.03)

    plt.close(fig)


# --- Wiring: start processes and pass queues to trainer ---
def start_visualizers():
    manager = Manager()
    metrics_q = manager.Queue(maxsize=1000)
    best_run_q = manager.Queue(maxsize=2)
    random_run_q = manager.Queue(maxsize=2)
    sigma_q = manager.Queue(maxsize=2)
    stop_event = manager.Event()

    p_plots = mp.Process(target=viz_plots_loop, args=(metrics_q, stop_event), daemon=True)
    p_runs = mp.Process(target=viz_runs_loop, args=(best_run_q, random_run_q, stop_event), daemon=True)
    p_sigma = mp.Process(target=viz_sigma_loop, args=(sigma_q, stop_event, HIDDEN_E_SHAPE, HIDDEN_I_SHAPE), daemon=True)
    # p_sigma = None


    p_plots.start()
    p_runs.start()
    p_sigma.start()
    return manager, metrics_q, best_run_q, random_run_q, sigma_q, stop_event, p_plots, p_runs, p_sigma

CSV_PREFIX = HP["csv_prefix"]
REPETITION = HP["repetition"]
CSV_OUTPUT = f"outputs/{CSV_PREFIX}({REPETITION}).csv"
os.makedirs(os.path.dirname(CSV_OUTPUT), exist_ok=True)

# ALWAYS reset file for a new run
if os.path.exists(CSV_OUTPUT):
    os.remove(CSV_OUTPUT)

with open(CSV_OUTPUT, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "episode",
        "score",
        "ep_steps",
        "avg_abs_td_error",
        "reward_rate",
        "voltage",
        "voltage_loss",
        "frequency",
        "avg_td_error",          # signed mean TD error of the game (a biased critic shows here)
        "rho_bar"                # reward centring: the running average-reward estimate (0 without centring)
    ])

# per-timestep value trace (hundreds of MB per run): only with trace_log on, which is off by default
TRACE_LOG_PATH = f"outputs/complete_value_traces/{CSV_PREFIX}({REPETITION}).csv"
if HP["trace_log"]:
    os.makedirs(os.path.dirname(TRACE_LOG_PATH), exist_ok=True)
    if os.path.exists(TRACE_LOG_PATH):
        os.remove(TRACE_LOG_PATH)

trace_logger = AsyncTraceLogger(TRACE_LOG_PATH) if HP["trace_log"] else config.NullLogger()

# --- Modify your train_snake_agent to send updates instead of internal plotting ---
# Replace plt.ion() + figure creation in train_snake_agent with nothing and send updates to queues.
# I will show a skeleton wrapper around your train loop:
class _NoWeightNoise(Exception):
    """The rule has no weight noise (e-prop): the sigma viewer has nothing to show."""


def env_progress(env):
    """The logged length (Snake: apples eaten; the arm and selection count reached targets / good commits the same
    way); 0 for an environment without one."""
    return len(env.snake) - 1 if hasattr(env, "snake") else 0


def train_device_arm(metrics_q=None, best_run_q=None, compress_frames=True, compress_quality=80, **_):
    """The arm on the GPU (HP["arm"]["device"], rl/envs/arm_gpu.py): every step only the network step and its
    learning updates; once per move the monitors, the joints_balance bias and the TD record; once per segment
    (segment_steps) the log row and the recordings. Same CSV columns as the host loop (an episode = a segment; no
    drain steps between segments). No policy CSV (there is no decision distribution)."""
    arm = DEVICE_ARM
    seg = int(arm.env.segment_steps)
    opt_updt = 0
    with compiled_net:
        monitor = None
        if HP["monitor"]:
            alif = built.hidden
            monitor = monitors.NeuronMonitor(compiled_net, alif, [built.labels[p] for p in alif],
                                             f"outputs/{CSV_PREFIX}({REPETITION})_neurons.csv",
                                             report_every=HP["monitor_every"], score_factors=HP["monitor_score_factors"],
                                             ip_max_bias=((HP.get("intrinsic_plasticity") or {}).get("max_bias", 1.0)
                                                          if HP.get("intrinsic_plasticity") else None))
        normaliser = None
        normalised = {c: cfg for c, cfg in plastic_inhibition_connections(built).items() if cfg.get("normalise")}
        if normalised:
            from rl.agent.inhibition_normaliser import InhibitionNormaliser
            normaliser = InhibitionNormaliser(compiled_net, list(normalised),
                                              int(next(iter(normalised.values())).get("normalise_every", 10)))
        if HP.get("dump_weights"):
            dump_weights(compiled_net, f"outputs/{CSV_PREFIX}({REPETITION})_weights_start.npz")
        arm_probe = None
        if HP.get("arm_probe"):
            alif = [p for p in built.hidden if isinstance(p.neuron, AdaptiveLeakyIntegrateFire)]
            arm_probe = monitors.ArmProbe(compiled_net, alif, [built.labels[p] for p in alif],
                                          HP["arm_probe"].get("windows", [[0.0, 10], [0.5, 10], [0.99, 10]]),
                                          max(1, int(HP["max_timesteps"] // seg)))
            probe_path = f"outputs/{CSV_PREFIX}({REPETITION})_armprobe.npz"
            probe_meta = {"l1": float(arm.env.l1), "l2": float(arm.env.l2), "move_steps": WAIT_INC}
        freq_sources = {}
        for c, genn_pop in compiled_net.connection_populations.items():
            tgt = c.target()
            if any(tgt is p for p in built.hidden) and tgt not in freq_sources and "FAvg" in genn_pop.post_vars:
                try:
                    genn_pop.post_vars["FAvg"].pull_from_device()
                except AttributeError:
                    continue
                freq_sources[tgt] = genn_pop
        layer_e = [l[0] for l in built.layers]               # per-layer log: each layer's E population
        layer_csv = f"outputs/{CSV_PREFIX}({REPETITION})_layers.csv"
        with open(layer_csv, "w", newline="") as f:
            csv.writer(f).writerow(["episode"] + [f"{built.labels[p]}_{q}" for p in layer_e for q in ("V", "vloss", "Hz")])

        def layer_stats():
            """Per layer (E population, a snapshot now): mean V, mean voltage-regulariser loss, rate (Hz, FAvg)."""
            out = []
            for p in layer_e:
                gp = compiled_net.neuron_populations[p]
                for n in ("V", "A", "Beta"):
                    gp.vars[n].pull_from_device()
                v, A, beta = gp.vars["V"].view, gp.vars["A"].view, gp.vars["Beta"].view
                vl = np.mean(np.maximum(v - (0.61 + beta * A), 0.0) + np.maximum(-v - (0.61 + beta * A), 0.0))
                hz = float("nan")
                if p in freq_sources:
                    fp = freq_sources[p].post_vars["FAvg"]
                    fp.pull_from_device()
                    hz = 1000.0 * float(np.mean(np.abs(fp.view)))
                out.append((float(np.mean(v)), float(vl), hz))
            return out
        rec = compiled_net.neuron_populations[value].extra_global_params["StepRec"]
        balance = float(HP["headless"].get("joints_balance", 0.0))
        motor_genn = compiled_net.neuron_populations[arm.motor_pop]
        first_hidden = list(hidden_layers.values())[0] if hidden_layers else None
        v_avg = v_reg_loss_avg = freq_avg = 0.0
        avg, best_reward, rewirer, ep = 0.0, -np.inf, None, 0
        s_read = compiled_net.genn_model.timestep
        frame_every = max(1, int(HP["arm"].get("frame_every", 20)))
        loop_t0, loop_ts0 = time.perf_counter(), compiled_net.genn_model.timestep
        if compiled_net.pivot_shadow_pairs:     # the shadows start with the real weights (else empty until episode 1)
            from ml_genn.compilers.eprop.compiler import sync_pivot_shadows
            sync_pivot_shadows(compiled_net, compiled_net.pivot_shadow_pairs)
        while ep < HP["min_episodes"] or compiled_net.genn_model.timestep < HP["max_timesteps"]:   # both, as the host loop
            ep += 1
            if (ep + 1) % 1000 == 0:
                compiled_net.save_connectivity((f"{BOARD_SIZE}_mid_completion",), serialiser)
                compiled_net.save((f"{BOARD_SIZE}_mid_completion",), serialiser)
            arm.start_segment(ep - 1)
            if arm_probe is not None:
                was_active = arm_probe.active
                arm_probe.start_segment(ep - 1)
                if was_active and not arm_probe.active:      # a window just ended: save what is recorded so far
                    arm_probe.dump(probe_path, **probe_meta)
            td_abs = td_sum = 0.0
            frames = []
            # the viewers' frames: rendering + encoding every move costs more than the network itself, so only one
            # segment in frame_every is recorded (the best-run viewer shows the best of those)
            record = best_run_q is not None and (ep - 1) % frame_every == 0
            for k in range(seg):
                compiled_net.step_time(train_callback_list)
                gradient_learn()
                for o, custom_updates in compiled_net.optimisers:
                    for c in custom_updates:
                        o.set_step(c, opt_updt := opt_updt + 1)
                if (k + 1) % WAIT_INC and k != seg - 1:
                    continue
                # ---- once per move
                s_now = compiled_net.genn_model.timestep
                rec.pull_from_device()
                r = np.asarray(rec.view).reshape(DEVICE_STATS_SLOTS, -1, 3)
                e = r[np.arange(s_read, s_now) % DEVICE_STATS_SLOTS, 0, 0].astype(np.float64)
                td_abs += float(np.abs(e).sum()); td_sum += float(e.sum())
                s_read = s_now
                if balance > 0:
                    arm.balance_pools(balance, motor_genn)
                if arm_probe is not None:
                    arm_probe.move(arm)
                if monitor is not None:
                    monitor.sample(s_now, 0)
                if normaliser is not None:
                    normaliser.move()
                rates, counts = [], []
                for genn_pop in freq_sources.values():
                    genn_pop.post_vars["FAvg"].pull_from_device()
                    f = genn_pop.post_vars["FAvg"].view
                    rates.append(np.mean(np.abs(f))); counts.append(np.size(f))
                freq_avg = freq_avg * 0.999 + 0.001 * (np.average(rates, weights=counts) if rates else 0.0)
                if first_hidden is not None:
                    gp = compiled_net.neuron_populations[first_hidden]
                    for n in ("V", "A", "Beta"):
                        gp.vars[n].pull_from_device()
                    v, A, beta = gp.vars["V"].view, gp.vars["A"].view, gp.vars["Beta"].view
                    v_avg = v_avg * 0.999 + 0.001 * np.mean(v)
                    v_reg_loss_avg = v_reg_loss_avg * 0.999 + 0.001 * np.mean(abs(
                        np.maximum(v - (0.61 + beta * A), 0.0) + np.maximum(-v - (0.61 + beta * A), 0.0)))
                    if np.isnan(v_avg):
                        raise ValueError("Nan errors found in voltages")
                if record:
                    img = arm.frame(scale=25)
                    frames.append(encode_frame(img, compress=True, quality=compress_quality) if compress_frames else img)
            # ---- once per segment
            st = arm.end_segment()
            total_reward = st["SegReward"]
            if HP["activity_rewiring"] is not None and ep % int(HP["activity_rewiring"].get("every_episodes", 10)) == 0:
                if rewirer is None:
                    from rl.agent.activity_rewiring import ActivityRewirer
                    ar = HP["activity_rewiring"]
                    rewirer = ActivityRewirer(compiled_net, min_age=int(ar.get("min_age", 100_000)),
                                              rel_threshold=float(ar.get("rel_threshold", 0.05)),
                                              max_frac=float(ar.get("max_frac", 0.005)),
                                              log_path=f"outputs/{CSV_PREFIX}({REPETITION})_rewiring.csv")
                rewirer()
            if HP["relevance_rewire_every"] and ep % int(HP["relevance_rewire_every"]) == 0:
                compiled_net.genn_model.custom_update("RelRewire")   # rule.relevance_rewire (device-only)
            if compiled_net.pivot_shadow_pairs and (ep == 1 or ep % int(HP["pivot_shadow_sync_every"]) == 0):
                from ml_genn.compilers.eprop.compiler import sync_pivot_shadows   # weights -> dense pivot shadows
                sync_pivot_shadows(compiled_net, compiled_net.pivot_shadow_pairs)
            jacobian_debug(compiled_net, ep, every=1)
            prop_debug(compiled_net, ep)
            if HP["dale"] is not None and _HAS_DALE and ep % int(HP["dale"].get("every_episodes", 1)) == 0:
                compiled_net.genn_model.custom_update("DalePrune")
                compiled_net.genn_model.custom_update("DaleRewire")
            avg = total_reward if ep == 1 else 0.95 * avg + 0.05 * total_reward
            with open(CSV_OUTPUT, "a", newline="") as f:
                csv.writer(f).writerow([ep, total_reward, seg, td_abs / seg, WAIT_INC * total_reward / seg, v_avg,
                                        v_reg_loss_avg, freq_avg, td_sum / seg, rho_bar_now()])
            arm_csv = f"outputs/{CSV_PREFIX}({REPETITION})_arm.csv"     # the arm's own per-segment log
            with open(arm_csv, "w" if ep == 1 else "a", newline="") as f:
                if ep == 1:
                    csv.writer(f).writerow(["episode", "level", "reaches", "timeouts", "speed", "pool_rate"])
                csv.writer(f).writerow([ep, st["Lvl"], int(st["SegReaches"]), int(st["SegTimeouts"]), st["speed"], st["pool_rate"]])
            if metrics_q is not None:
                try:
                    if metrics_q.full():
                        metrics_q.get_nowait()
                    metrics_q.put({"ep": ep, "reward": total_reward, "running_avg": avg,
                                   "snake_len": int(st["SegReaches"]), "switch": 0})
                except Exception as exc:
                    print("Metrics enqueue error:", exc)
            if best_run_q is not None and frames and total_reward >= best_reward:
                best_reward = total_reward
                try:
                    if best_run_q.full():
                        best_run_q.get_nowait()
                    best_run_q.put_nowait(frames)
                except Exception as exc:
                    print("Best-run enqueue error:", exc)
            ls = layer_stats()
            with open(layer_csv, "a", newline="") as f:
                csv.writer(f).writerow([ep] + [f"{x:.5g}" for t in ls for x in t])
            if ep % 10 == 0:
                _relevance_snapshot(ep)
                rate = (compiled_net.genn_model.timestep - loop_ts0) / max(time.perf_counter() - loop_t0, 1e-9)
                print(f"Segment {ep} - reward {total_reward:.2f} - reaches {int(st['SegReaches'])} - timeouts "
                      f"{int(st['SegTimeouts'])} - level {st['Lvl']:.3f} - |TD| {td_abs / seg:.4f} - frequency "
                      f"{1000 * freq_avg:.2f} - voltage {v_avg:.4f} - vloss {v_reg_loss_avg:.4f} - speed "
                      f"{st['speed']:.3f} - {rate:.0f} steps/s", flush=True)
                # two lines per log: each layer's E population (end-of-segment snapshot; L1 = the voltage above)
                print("    V/vloss " + "  ".join(f"L{k + 1} {v:+.3f}/{vl:.3f}" for k, (v, vl, _) in enumerate(ls)),
                      flush=True)
                print("    Hz      " + "  ".join(f"L{k + 1} {hz:5.1f}" for k, (_, _, hz) in enumerate(ls)), flush=True)
        if arm_probe is not None:
            arm_probe.dump(probe_path, **probe_meta)
        if HP.get("dump_weights"):
            dump_weights(compiled_net, f"outputs/{CSV_PREFIX}({REPETITION})_weights_end.npz")
        if HP["memory_report"]:
            _dt = time.perf_counter() - loop_t0; _n = compiled_net.genn_model.timestep - loop_ts0
            print(f"[memory] training loop: {_n} timesteps in {_dt:.1f} s = {_n / max(_dt, 1e-9):.0f} steps/s")
        for q in (best_run_q,):
            if q is not None:
                try:
                    q.put_nowait(None)
                except Exception:
                    pass


def train_agent(episodes=10000,
                               metrics_q: Queue=None,
                               best_run_q: Queue=None,
                               random_run_q: Queue=None,
                               sigma_q: Queue=None,
                               compress_frames=True,
                               compress_quality=80):
    """
    This function is essentially your train_snake_agent() with the plotting removed.
    Instead it sends metrics and best_run frames via the provided queues.
    """
    if ARM_DEVICE:
        return train_device_arm(metrics_q=metrics_q, best_run_q=best_run_q, compress_frames=compress_frames,
                                compress_quality=compress_quality)
    global BOARD_SIZE, MOVE_LOG
    opt_updt = 0
    with compiled_net:
        def _move_log(base):
            global MOVE_LOG
            if HP["move_log"] and (HP["selection"] or HP["reach"] or HP["arm"]):
                MOVE_LOG = MoveLog(HP["move_log"], base)
        env = envs.make_env(HP, WAIT_INC, INPUT_SHAPE,
                            dict(size=BOARD_SIZE, visible_range=VISIBLE_RANGE, wait_inc=WAIT_INC, scale=SCALE,
                                 inp_shape=INPUT_SHAPE, bounded_camera=BOUNDED_CAMERA),
                            switch_log_path=f"outputs/{CSV_PREFIX}({REPETITION})_switches.csv", on_base=_move_log,
                            game=GAME)
        monitor = None
        rewirer = None                   # activity_rewiring: created at its first call (needs the loaded model)
        if HP["monitor"]:
            alif = built.hidden
            labels = [built.labels[p] for p in alif]
            monitor = monitors.NeuronMonitor(compiled_net, alif, labels,
                                                 f"outputs/{CSV_PREFIX}({REPETITION})_neurons.csv",
                                                 report_every=HP["monitor_every"],
                                                 score_factors=HP["monitor_score_factors"],
                                                 ip_max_bias=((HP.get("intrinsic_plasticity") or {}).get("max_bias", 1.0)
                                                              if HP.get("intrinsic_plasticity") else None))
        normaliser = None
        normalised = {c: cfg for c, cfg in plastic_inhibition_connections(built).items() if cfg.get("normalise")}
        if normalised:
            from rl.agent.inhibition_normaliser import InhibitionNormaliser
            every = {int(cfg.get("normalise_every", 10)) for cfg in normalised.values()}
            if len(every) != 1:
                raise ValueError("plastic inhibition: use one normalise_every for all normalised connections")
            normaliser = InhibitionNormaliser(compiled_net, list(normalised), every.pop())
        input_bound = None
        if HP.get("input_bound"):            # {"layers": "first" | "all", "every": 50, "l2": 1.5, "sum": True}
            from rl.agent.input_bound import InputBound
            ib = dict(HP["input_bound"])
            which = ib.pop("layers", "first")
            conns = list(built.input_connections)
            if which == "first":
                first = {id(p) for p in built.layers[0]}
                conns = [c for c in conns if id(c.target()) in first]
            elif which != "all":
                raise ValueError("input_bound.layers: 'first' or 'all'")
            input_bound = InputBound(compiled_net, conns, **ib)
        # the "frequency" column: one connection per hidden population that keeps the postsynaptic running rate FAvg
        freq_sources = {}
        for c, genn_pop in compiled_net.connection_populations.items():
            tgt = c.target()
            if any(tgt is p for p in built.hidden) and tgt not in freq_sources and "FAvg" in genn_pop.post_vars:
                try:                          # groups GeNN fused into another have no array of their own
                    genn_pop.post_vars["FAvg"].pull_from_device()
                except AttributeError:
                    continue
                freq_sources[tgt] = genn_pop
        episodic_debug = (EpisodicDebug(int(HP["episodic_debug"]),
                                        f"outputs/{CSV_PREFIX}({REPETITION})_episodic_debug.csv")
                          if HP["episodic_debug"] else None)
        probe = None
        if HP.get("dump_weights"):
            dump_weights(compiled_net, f"outputs/{CSV_PREFIX}({REPETITION})_weights_start.npz")
        if HP["probe"] and GAME is not None:
            print(f"[probe] off: the probe records Snake's board state, not {HP['game']['type']}'s")
        elif HP["probe"]:
            probe = monitors.ProbeRecorder(compiled_net, built.hidden, [built.labels[p] for p in built.hidden],
                                               num_actions=NUM_OUTPUT, **HP["probe"])
            if HP["probe"].get("every"):   # windowed probes are also saved as each window completes (interim analysis)
                probe.dump_path = f"outputs/{CSV_PREFIX}({REPETITION})_probe.npz"
        best_reward = -np.inf
        shown_task = 0                     # snake_switch: task whose best run the viewers show
        best_run = []
        running_avg = []
        snake_len_history = []
        smoothing = 0.95
        avg = 0

        # keep last best values and probs for plot process
        last_best_values = []
        last_best_reward_traces = []
        last_best_rho = 0.0
        # value plot: the best run's steps only (lined up with the policy plot), sent value_plot_lag_moves moves after
        # it ends so its ideal return also sees the future past its end
        vp_lag = int(HP["value_plot_lag_moves"] * WAIT_INC)
        vp_vals, vp_rews, vp_starts = [], [], []      # vp_starts: index of each episode's first step in the window
        # value_reward_feature: the reward traces R_k tracked on the host too (same recursion as the value head), so
        # the plot can take the feature W.R out of both curves and show the part the network itself has to predict
        vrf_d = (np.array([float(d) ** (1/WAIT_INC) for d in HP["value_reward_feature"]["decays_env"]])
                 if HP["value_reward_feature"] else None)
        vrf_state = np.zeros(len(vrf_d)) if vrf_d is not None else None
        vp_rf = []
        vp_new_best, vp_pending_end, vp_pending_start = False, None, 0      # a new best episode waits for vp_lag more steps, then is sent
        last_best_value_function_values = []
        last_best_probs = None

        train_callback_list.on_epoch_begin(0)
        train_callback_list.on_batch_begin(0)

        action = np.zeros(NUM_OUTPUT)
        
        # for hidden_layer in hidden_layers.values():
        #     compiled_net.neuron_populations[hidden_layer].vars["Beta"].pull_from_device()
        #     betas = compiled_net.neuron_populations[hidden_layer].vars["Beta"].view
        #     compiled_net.neuron_populations[hidden_layer].vars["Beta"].view[:] = betas * (0.2 > np.random.uniform(0.0, 1.0, betas.shape))
        #     compiled_net.neuron_populations[hidden_layer].vars["Beta"].push_to_device()
        
        entropy_bonus = HP["entropy_bonus"]
        # running mean of |TD error| (bias-corrected), for "entropy_scale": "abs_td"
        abs_td_decay = HP["entropy_td_decay_env"] ** (1 / WAIT_INC)
        abs_td_sum, abs_td_weight = 0.0, 0.0
        # device_stats: per-step values recorded on the GPU (value head ring buffer), read once per move. The
        # per-step bookkeeping is queued and replayed in the original order and with the original numeric types
        _dev, _dev_q, _dev_v0 = None, [], None
        if HP["device_stats"] and "StepRec" in compiled_net.neuron_populations[value].extra_global_params:
            _dev = compiled_net.neuron_populations[value].extra_global_params["StepRec"]
            _dev_v0 = (compiled_net.genn_model.timestep, value_now())

        def dev_flush():
            nonlocal td_error_sum_abs, td_error_sum, abs_td_sum, abs_td_weight
            if not _dev_q:
                return
            _dev.pull_from_device()
            rec = np.asarray(_dev.view).reshape(DEVICE_STATS_SLOTS, -1, 3)
            for entry in _dev_q:
                kind, s_, extra = entry
                if kind == "top":                 # V before step s_ = V recorded after step s_ - 1
                    v = _dev_v0[1] if s_ - 1 < _dev_v0[0] else rec[(s_ - 1) % DEVICE_STATS_SLOTS, :, 1].mean()
                    current_values.append(v)
                    trace_logger.log(s_, v, extra)
                    continue
                e = rec[s_ % DEVICE_STATS_SLOTS, 0, 0]
                pv = float(rec[s_ % DEVICE_STATS_SLOTS, 0, 2])
                if extra:                         # a step of the episode (not of the drain)
                    td_error_sum_abs += abs(e)
                    td_error_sum += float(e)
                if MOVE_LOG is not None:
                    MOVE_LOG.td(e, pv)
                if extra:
                    abs_td_sum = abs_td_decay * abs_td_sum + abs(e)
                    abs_td_weight = abs_td_decay * abs_td_weight + 1.0
            _dev_q.clear()
        policy_monitor = monitors.PolicyMonitor(f"outputs/{CSV_PREFIX}({REPETITION})_policy.csv")
        ent_r = 0.0                        # entropy reward of the current decision (maximum-entropy RL)
        v_avg = 0
        v_reg_loss_avg = 0
        freq_avg = 0
        gamma_disc_reward = 0
        ep = 0
        if compiled_net.pivot_shadow_pairs:     # the shadows start with the real weights (else empty until episode 1)
            from ml_genn.compilers.eprop.compiler import sync_pivot_shadows
            sync_pivot_shadows(compiled_net, compiled_net.pivot_shadow_pairs)
        _loop_t0, _loop_ts0 = time.perf_counter(), compiled_net.genn_model.timestep
        # while compiled_net.genn_model.timestep < 30e6: 
        while ((ep < HP["min_episodes"] or compiled_net.genn_model.timestep < HP["max_timesteps"])
               and not getattr(env, "exhausted", False)):
            ep += 1
            # if env.won:
            #     compiled_net.save_connectivity((BOARD_SIZE,), serialiser)
            #     compiled_net.save((BOARD_SIZE,), serialiser)
            #     best_reward = -np.inf
            #     BOARD_SIZE += 1
            #     print(f"WON! Increasing board size to {BOARD_SIZE}")
            #     env = SnakeEnv(size=BOARD_SIZE, visible_range=VISIBLE_RANGE, wait_inc=WAIT_INC, scale=SCALE, inp_shape=INPUT_SHAPE, bounded_camera=BOUNDED_CAMERA)
            if (ep) % 1000 == 0:
                print("/////////////////////////////")
                connections_sum = 0
                print("Actual instantiated connections:")
                for k, v in extract_actual_sparse_connections(compiled_net).items():
                    connections_sum += v
                    print(f"- {k}: {v}")
                print("Total    connections:", connections_sum)
                print("Expected connections:", int(expected_conns))
                print("Difference          :", int(connections_sum-expected_conns))
                print("")
                print("Fanin statistics:")
                for k, v in extract_fanin_statistics(compiled_net).items():
                    print(f"- {k}: {v}")
                print("/////////////////////////////")
            if (ep+1) % 1000 == 0:
                best_reward = -np.inf
                compiled_net.save_connectivity((f"{BOARD_SIZE}_mid_completion",), serialiser)
                compiled_net.save((f"{BOARD_SIZE}_mid_completion",), serialiser)
                # print("Sleeping...")
                # for _ in range(1000):
                #     spikes = make_rate_coded_spikes(
                #         np.zeros(INPUT_SIZE),
                #         compiled_net.genn_model.timestep,
                #         INPUT_SIZE,
                #         K=WAIT_INC,
                #         bg_noise=0.01                  
                #     )
                #     compiled_net.set_input({input_pop: [spikes]})
                #     for _ in range(WAIT_INC):
                #         compiled_net.step_time(train_callback_list)
                #     compiled_net.genn_model.custom_update("GradientLearn")
                #     for o, custom_updates in compiled_net.optimisers:
                #         for c in custom_updates:
                #             o.set_step(c, opt_updt := opt_updt+1)

            for m in all_metrics.values():
                m.reset()
            obs = env.reset()
            if HP["episodic_traces"]:
                # the learning part starts afresh: no credit or reward carried over from the last episode, and no
                # TD error across the boundary on the episode's first step
                compiled_net.genn_model.custom_update("TraceReset")
                compiled_net.losses[value].set_var(compiled_net.neuron_populations[value], "reward", 0.0)
                set_episode_mode(2)
                episode_start = True
            done = False
            total_reward = 0
            current_run = []
            current_values = []
            current_reward_traces = []
            current_rf = []
            current_value_function_values = []
            current_probs = []
            # total_td = 0
            ep_frames = 0
            # value_target = 0

            """
            indices = obs.nonzero()[0]
            spikes = make_repeated_spikes(
                indices,
                compiled_net.genn_model.timestep,
                INPUT_SIZE,
                K=WAIT_INC,
                period=1
            )
            """
            compiled_net.set_input({input_pop: obs_to_poisson_rate(obs)})
            feed_cue(env)
            feed_situation(env, new_episode=True)
            feed_code(obs, env)
            # compiled_net.step_time(train_callback_list)
            # previous_value_estimate = compiled_net.get_readout(value)[0][0]
            env.wait_count = WAIT_INC
            reward_trace = 0
            td_error_sum_abs = 0
            td_error_sum = 0.0

            while not done:
                gamma_disc_reward *= gamma
                action_label = 0
                if _dev is not None:
                    _dev_q.append(("top", compiled_net.genn_model.timestep, reward_trace))
                else:
                    current_values.append(value_now())
                    trace_logger.log(
                        compiled_net.genn_model.timestep,
                        current_values[-1],
                        reward_trace,
                    )
                current_reward_traces.append(reward_scale * reward_trace)   # as the value head receives it
                if vrf_d is not None:
                    vrf_state[:] = vrf_d * vrf_state + reward_scale * reward_trace
                    current_rf.append(vrf_state.copy())

                boundary = env.wait_count == 0          # a decision (Snake, selection) / the per-move bookkeeping (arm)
                if _dev is not None and (boundary or ARM_STEP):
                    dev_flush()                         # the decision reads the |TD| average and the move log
                if boundary or ARM_STEP:
                    # compiled_net.neuron_populations[hidden_layers["E"]].vars["ISynSigmaEps"].pull_from_device()
                    # print(sum(compiled_net.neuron_populations[hidden_layers["E"]].vars["ISynSigmaEps"].view), sum(np.exp(compiled_net.neuron_populations[hidden_layers["E"]].vars["ISynSigmaEps"].view)) )
                    # print("----------------")
                    if GAUSSIAN_TRACE_POLICY:
                        # action = compiled_net.get_readout(policy).flatten()
                        compiled_net.neuron_populations[policy].vars["TanhOut"].pull_from_device()
                        action_scalar = compiled_net.neuron_populations[policy].vars["TanhOut"].view[0]

                        x = np.clip(action_scalar, -1.0, 1.0)
                        p_left  = max(0.0, -x)
                        p_right = max(0.0,  x)
                        p_fwd   = 1.0 - abs(x)

                        probs = np.array([p_left, p_fwd, p_right])
                        probs = probs / probs.sum()

                        # map to your action space
                        # assuming: 0=left, 1=forward, 2=right
                        action_label = np.random.choice(3, p=probs)

                        # relative action → absolute direction
                        # 0 = left turn, 1 = forward, 2 = right turn
                        dir_idx = env.dir_idx
                        if action_label == 0:   # left
                            dir_idx = (dir_idx - 1) % 4
                        elif action_label == 2: # right
                            dir_idx = (dir_idx + 1) % 4
                        
                        # forward = no change
                        action_label = dir_idx
                    else:
                        logits = compiled_net.get_readout(policy).flatten()
                        if HP["logit_centre"] is not None and CNN is None and HP["headless"] is None:
                            # action-bias homeostat: centre each logit on its running mean over decisions
                            if LOGIT_MEAN["m"] is None:
                                LOGIT_MEAN["m"] = logits.astype(np.float64).copy()
                            raw_logits = logits
                            logits = logits - LOGIT_MEAN["m"]
                            LOGIT_MEAN["m"] += (raw_logits - LOGIT_MEAN["m"]) / float(HP["logit_centre"]["tau"])
                        shifted_logits = logits - logits.max()
                        exp_logs = np.exp(shifted_logits)
                        probs = exp_logs / (exp_logs.sum() + 1e-8)
                        if CNN is not None:
                            logits, probs = cnn_decide()
                        noise_head = HP["policy_head"] is not None and HP["policy_head"]["type"] == "noise_argmax"
                        if noise_head:
                            head_xi = np.random.standard_normal(NUM_OUTPUT)
                            head_sigma = float(HP["policy_head"].get("sigma", 1.0))
                        
                        # if abs(sum(probs) - 1.0) > 0.0001:
                        #     raise ValueError(f"BAD PROBS {probs}")
                        if noise_head:
                            action_label = int(np.argmax(logits + head_sigma * head_xi))
                            PG = -head_xi / head_sigma
                            probs = noise_argmax_policy(logits, head_sigma)   # logged policy only (not the PG)
                        elif HEADLESS_VECTOR:
                            action_label, PG, probs = headless_steer(logits, env.dir_idx)
                        elif HP["headless"] is not None:
                            if HEADLESS_COUNTS:
                                logits = headless_counts()
                            if HEADLESS_POPVEC:     # continuous action: the population vector itself
                                action_label, PG = logits.copy(), np.zeros(NUM_OUTPUT)
                                probs = headless_share(np.abs(logits))     # display proxy only
                            elif HEADLESS_JOINTS:   # the arm: two joint velocities from four flexor / extensor pools
                                action_label, PG, probs = headless_joints(logits)
                            else:
                                action_label, PG, probs = headless_decide(logits)
                        elif HP["arm_readout"] is not None:     # e-prop's own readout: a Gaussian policy
                            action_label, PG, probs = arm_readout_policy(logits)
                        else:
                            action_label = np.random.choice(NUM_OUTPUT, p=probs)

                            y_true = np.zeros(NUM_OUTPUT)
                            y_true[action_label] = 1.0
                            PG = (probs - y_true)
                        if CNN is not None:
                            cnn_state["prev"][2] = action_label
                        if getattr(compiled_net, "move_latch", False) and boundary:      # the move that made this decision: its eligibility is held
                            compiled_net.genn_model.custom_update("MoveLatch")
                        if MOVE_LOG is not None and boundary:
                            MOVE_LOG.decide(env, ep, action_label, logits)
                        if probe is not None and boundary:
                            probe.decision(logits, action_label, ep)
                        
                        # log_p = np.log(probs + 1e-8)
                        # entropy = -np.sum(probs * log_p)

                        # entropy_grad_logits = -probs * (log_p + entropy)

                        # E = entropy_coeff * entropy_grad_logits

                        # Write into staging vars — sim code will move to PG/E next timestep
                        compiled_net.neuron_populations[policy].vars["pre_PG"].view[:] = PG.astype(np.float32)
                        compiled_net.neuron_populations[policy].push_var_to_device("pre_PG")
                        abs_td_now = abs_td_sum / max(abs_td_weight, 1e-12)
                        coeff_now, e_now = 0.0, None
                        if HP["entropy_bonus"] > 0 and boundary:
                            coeff_now = entropy_bonus * (abs_td_now if HP["entropy_scale"] == "abs_td" else 1.0)
                            e_now = motor.entropy_error(probs, coeff_now)
                            compiled_net.neuron_populations[policy].vars["pre_E"].view[:] = e_now
                            compiled_net.neuron_populations[policy].push_var_to_device("pre_E")
                            entropy_bonus *= HP["entropy_bonus_decay_env"]
                        if boundary:
                            policy_monitor.decision(probs, PG, coeff_now, e_now, abs_td_now,
                                                    margin=HEADLESS_LAST["margin"] if HP["headless"] is not None else None)
                        if HP["entropy_reward"] > 0 and boundary:
                            ent_r = HP["entropy_reward"] * float(
                                -(probs * np.log(np.clip(probs, 1e-8, 1.0))).sum())

                        # compiled_net.neuron_populations[policy].vars["pre_PRew"].view[:] = -E.astype(np.float32)
                        # compiled_net.neuron_populations[policy].push_var_to_device("pre_PRew")

                        # compiled_net.neuron_populations[policy].vars["pre_E"].view[:] = E.astype(np.float32)
                        # compiled_net.neuron_populations[policy].push_var_to_device("pre_E")

                        # GPU SOFTMAX VERSION
                        # compiled_net.losses[policy].set_target(
                        #     compiled_net.neuron_populations[policy],
                        #     [action_label], policy.shape, 
                        #     compiled_net.genn_model.batch_size,
                        #     compiled_net.example_timesteps
                        # )
                        # compiled_net.losses[policy].set_var(
                        #     compiled_net.neuron_populations[policy], "actionTaken", 1.0
                        # )
                        
                    if boundary:
                        current_probs.append(env.env_probs(probs) if isinstance(env, envs.SwitchingEnv)
                                             else probs)

                if MOVE_ORACLE is not None and not _mo.get("dense"):
                    move_oracle_before(env)
                obs, reward, done = env.step(action_label)
                if MOVE_ORACLE is not None and not _mo.get("dense"):
                    if move_oracle_q["q"] is not None:              # a move resolved: its signal, on this step only
                        set_ext_td(move_oracle_signal(env))
                        oracle_state["set"] = True
                    elif oracle_state.get("set"):
                        set_ext_td(0.0)
                        oracle_state["set"] = False
                if ORACLE is not None:
                    if env.wait_count == env.wait_inc or done:     # a move resolved: its TD error, on this step only
                        set_ext_td(oracle_move(env, obs, reward, done))
                        oracle_state["set"] = True
                    elif oracle_state.get("set"):
                        set_ext_td(0.0)
                        oracle_state["set"] = False
                if done and HP["episodic_traces"]:
                    set_episode_mode(1)            # this step's TD error and the drain: the terminal value is 0
                total_reward += reward
                gamma_disc_reward += reward
                reward_trace = reward_trace * reward_decay + reward * 1.0
                if reward != 0 or ent_r != 0:
                    # add to the value head's decaying reward (as reward_trace above): rewards in quick succession
                    # used to overwrite each other's remaining trace
                    _vpop = compiled_net.neuron_populations[value]
                    _vpop.vars["reward"].pull_from_device()
                    compiled_net.losses[value].set_var(
                        _vpop, "reward", float(np.asarray(_vpop.vars["reward"].view).ravel()[0])
                        + reward_scale * (reward * 1.0 + ent_r))
                ent_r = 0.0
                
                # frame_img = (obs*255).astype(int)
                # if compress_frames:
                #     encoded = encode_frame(frame_img, compress=True, quality=compress_quality)
                #     current_run.append(encoded)
                # else:
                #     current_run.append(frame_img.copy())
                if env.wait_count == env.wait_inc:
                    if VISUALIZE:                       # frames only feed the best-run viewer
                        frame_img = (env.img(scale=25) if hasattr(env, "img")
                                     else np.zeros((64, 64, 3), np.uint8))
                        # frame_img = (obs*255).astype(int)
                        if compress_frames:
                            encoded = encode_frame(frame_img, compress=True, quality=compress_quality)
                            current_run.append(encoded)
                        else:
                            current_run.append(frame_img.copy())
                    compiled_net.set_input({input_pop: obs_to_poisson_rate(obs)})
                    feed_cue(env)
                    feed_situation(env)
                    feed_code(obs, env)
                elif ARM_STEP:                          # the arm moves every step: so does the view
                    compiled_net.set_input({input_pop: obs_to_poisson_rate(obs)})
                # spikes = make_rate_coded_spikes(
                #     obs.reshape(-1),
                #     compiled_net.genn_model.timestep,
                #     INPUT_SIZE,
                #     K=1
                # )
                # compiled_net.set_input({input_pop: [spikes]})

                if HP["table_teacher"] is not None:
                    stage_table_teacher(env)
                if MOVE_ORACLE is not None and _mo.get("dense"):
                    stage_move_oracle_dense(env)
                relay_reward_context()
                compiled_net.step_time(train_callback_list)
                if CNN is not None:
                    cnn_accumulate()
                if HP["diagnose_parts_every"] and compiled_net.genn_model.timestep % int(HP["diagnose_parts_every"]) == 0:
                    dump_parts()
                if episodic_debug is not None:
                    episodic_debug.log(ep, "episode")
                if HP["episodic_traces"] and episode_start and not done:
                    set_episode_mode(0)            # past the episode's first step: normal TD
                    episode_start = False

                if monitor is not None and env.wait_count == env.wait_inc:
                    monitor.sample(compiled_net.genn_model.timestep, getattr(env, "switches", 0))
                if HP["drift_check"] is not None and compiled_net.genn_model.timestep >= HP["drift_check"].get(
                        "_next", HP["drift_check"]["at_timestep"]):
                    from rl.utils import drift_check
                    dc_k = HP["drift_check"].get("_done", 0)
                    dc_rep = int(HP["drift_check"].get("repeat", 1))     # record mode: repeat every `every` steps
                    dc_t0 = compiled_net.genn_model.timestep              # before recording (which advances it)
                    rates = obs_to_poisson_rate(obs)
                    drift_check.run(compiled_net, built, HP["hidden_rule"], train_callback_list,
                                    lambda: compiled_net.set_input({input_pop: rates}),
                                    {"trace_lambda": td_lambda,
                                     "beta1": (HP["optimiser_betas"] or [0.99 if HP["optimiser"] != "adam" else 0.9])[0],
                                     **HP["drift_check"]},
                                    f"outputs/{CSV_PREFIX}({REPETITION})_drift_"
                                    f"{'record' if HP['drift_check'].get('mode') == 'record' else 'check'}"
                                    + (f"_{dc_k}" if dc_rep > 1 else "") + ".npz")
                    if dc_rep > 1 and HP["drift_check"].get("mode") == "record" and dc_k + 1 < dc_rep:
                        with open(f"outputs/{CSV_PREFIX}({REPETITION})_drift_record_times.txt", "a") as f_:
                            f_.write(f"{dc_k} {dc_t0}\n")
                        HP["drift_check"]["_done"] = dc_k + 1
                        HP["drift_check"]["_next"] = (compiled_net.genn_model.timestep
                                                      + int(HP["drift_check"].get("every", 5000)))
                    else:
                        if dc_rep > 1:
                            with open(f"outputs/{CSV_PREFIX}({REPETITION})_drift_record_times.txt", "a") as f_:
                                f_.write(f"{dc_k} {dc_t0}\n")
                        raise SystemExit(0)
                if normaliser is not None and env.wait_count == env.wait_inc:
                    normaliser.move()
                if input_bound is not None and env.wait_count == env.wait_inc:
                    input_bound.move()
                if probe is not None and env.wait_count == env.wait_inc and not done:
                    probe.sample(env, obs, ep)
                    if probe.window_started and HP["dump_weights"]:   # weights at the start of every probe window
                        dump_weights(compiled_net, f"outputs/{CSV_PREFIX}({REPETITION})_weights_w"
                                                   f"{len(probe.windows) - 1}.npz")

                if env.wait_count == env.wait_inc:
                    # network-wide hidden rate: every hidden population's running rate, weighted by its size
                    rates, counts = [], []
                    for genn_pop in freq_sources.values():
                        genn_pop.post_vars["FAvg"].pull_from_device()
                        f = genn_pop.post_vars["FAvg"].view
                        rates.append(np.mean(np.abs(f)))
                        counts.append(np.size(f))
                    freq_avg = freq_avg*0.999 + 0.001*(np.average(rates, weights=counts) if rates else 0.0)

                if env.wait_count == env.wait_inc and hidden_layers:   # no hidden layers: no voltage to log
                    _np0 = compiled_net.neuron_populations[list(hidden_layers.values())[0]]
                    _np0.vars["V"].pull_from_device()
                    v = _np0.vars["V"].view
                    # the threshold shift of the first hidden population (ALIF Beta A; LatchLIF -Kappa PThr; DualWeightLIF -M)
                    if "A" in _np0.vars:
                        _np0.vars["A"].pull_from_device(); _np0.vars["Beta"].pull_from_device()
                        A, beta = _np0.vars["A"].view, _np0.vars["Beta"].view
                    elif "PThr" in _np0.vars:
                        _np0.vars["PThr"].pull_from_device(); _np0.vars["Kappa"].pull_from_device()
                        A, beta = _np0.vars["PThr"].view, -np.asarray(_np0.vars["Kappa"].view)
                    elif "M" in _np0.vars:
                        _np0.vars["M"].pull_from_device()
                        A, beta = _np0.vars["M"].view, -1.0
                    else:
                        A, beta = 0.0, 0.0

                    # print("Betas mean:", np.mean(beta))

                    v_avg = v_avg*0.999 + 0.001*np.mean(v)
                    _vt0 = float(getattr(getattr(list(hidden_layers.values())[0], "neuron", None), "v_thresh", 0.61))
                    v_reg_loss_avg = v_reg_loss_avg*0.999 + 0.001*np.mean(abs(
                        np.maximum( v - (_vt0 + beta * A), 0.0) +
                        np.maximum(-v - (_vt0 + beta * A), 0.0)
                    ))
                    _layer_stats_update()
                    if np.isnan(v_avg):
                        raise ValueError("Nan errors found in voltages") 

                    # compiled_net.genn_model.custom_update("GradientLearn")
                    # for o, custom_updates in compiled_net.optimisers:
                    #     for c in custom_updates:
                    #         o.set_step(c, opt_updt := opt_updt+1)
                
                gradient_learn()
                for o, custom_updates in compiled_net.optimisers:
                    for c in custom_updates:
                        o.set_step(c, opt_updt := opt_updt+1)
                
                """
                value_estimate = compiled_net.get_readout(value)[0][0]
                value_target = reward_trace + gamma * value_estimate

                td_error = value_target - previous_value_estimate
                
                previous_value_estimate = value_estimate
                
                compiled_net.losses[policy].set_var(
                    compiled_net.neuron_populations[policy], "tdError", td_error
                )
                compiled_net.losses[value].set_var(
                    compiled_net.neuron_populations[value], "tdError", td_error
                )
                for hidden_layer in list(hidden_layers.values()):
                    compiled_net.neuron_populations[hidden_layer].vars["TdE"].view[:] = td_error
                    compiled_net.neuron_populations[hidden_layer].vars["TdE"].push_to_device()
            
                compiled_net.neuron_populations[value].vars["tdError"].pull_from_device()
                compiled_net.neuron_populations[value].vars["E"].pull_from_device() 
                if abs(td_error - compiled_net.neuron_populations[value].vars["tdError"].view[0]) > 0.001:
                    print("Host", td_error)
                    print("Dev", compiled_net.neuron_populations[value].vars["tdError"].view[0])
                    raise
                if abs(td_error - compiled_net.neuron_populations[value].vars["E"].view[0]) > 0.001:
                    print("Host", td_error)
                    print("Dev", compiled_net.neuron_populations[value].vars["E"].view[0])
                    raise
                
                compiled_net.neuron_populations[policy].vars["tdError"].pull_from_device()
                compiled_net.neuron_populations[policy].vars["TdE"].pull_from_device() 
                if abs(td_error - compiled_net.neuron_populations[policy].vars["tdError"].view[0]) > 0.001:
                    print("Host", td_error)
                    print("Dev", compiled_net.neuron_populations[policy].vars["tdError"].view[0])
                    raise "tdError"
                if abs(td_error - compiled_net.neuron_populations[policy].vars["TdE"].view[0]) > 0.001:
                    print("Host", td_error)
                    print("Dev", compiled_net.neuron_populations[policy].vars["TdE"].view[0])
                    print("-----------------TdE----------------")
                # td_error_trace = 0

                if hidden_layers:
                    compiled_net.neuron_populations[list(hidden_layers.values())[0]].vars["TdE"].pull_from_device()
                if hidden_layers and abs(td_error - compiled_net.neuron_populations[list(hidden_layers.values())[0]].vars["TdE"].view[0]) > 0.001:
                    print("Host", td_error)
                    print("Dev", compiled_net.neuron_populations[list(hidden_layers.values())[0]].vars["TdE"].view[0])
                    print("--------------Hid E TdE----------------")
                """
                 
                if _dev is not None:
                    _dev_q.append(("after", compiled_net.genn_model.timestep - 1, True))
                else:
                    compiled_net.neuron_populations[value].vars["E"].pull_from_device() 
                    td_error_sum_abs += abs(compiled_net.neuron_populations[value].vars["E"].view[0])
                    td_error_sum += float(compiled_net.neuron_populations[value].vars["E"].view[0])
                    if MOVE_LOG is not None:
                        MOVE_LOG.td(compiled_net.neuron_populations[value].vars["E"].view[0])
                    abs_td_sum = abs_td_decay * abs_td_sum + abs(compiled_net.neuron_populations[value].vars["E"].view[0])
                    abs_td_weight = abs_td_decay * abs_td_weight + 1.0
                ep_frames += 1

            if _dev is not None:
                dev_flush()
            compiled_net.set_input({input_pop: obs_to_poisson_rate(obs)})

            feed_cue(env)
            feed_situation(env)

            feed_code(obs, env)
            for i in range(WAIT_INC):
                gamma_disc_reward *= gamma
                if i % WAIT_INC == 0:
                    if GAUSSIAN_TRACE_POLICY:
                        # action = compiled_net.get_readout(policy).flatten()
                        compiled_net.neuron_populations[policy].vars["TanhOut"].pull_from_device()
                        action_scalar = compiled_net.neuron_populations[policy].vars["TanhOut"].view[0]

                        x = np.clip(action_scalar, -1.0, 1.0)

                        p_left  = max(0.0, -x)
                        p_right = max(0.0,  x)
                        p_fwd   = 1.0 - abs(x)

                        probs = np.array([p_left, p_fwd, p_right])
                        probs = probs / probs.sum()
                    elif CNN is not None:
                        probs = cnn_state["probs"]          # the device policy readout is frozen and unused
                    elif HP["headless"] is not None:
                        probs = (HEADLESS_LAST["probs"] if HEADLESS_LAST["probs"] is not None
                                 else headless_share(compiled_net.get_readout(policy).flatten()))   # last decision's
                    else:
                        logits = compiled_net.get_readout(policy).flatten()
                        probs = np.exp((logits-logits.max())) / (np.exp((logits-logits.max())).sum() + 1e-8)
                    current_probs.append(env.env_probs(probs) if isinstance(env, envs.SwitchingEnv)
                                         else probs)
                if _dev is not None:
                    _dev_q.append(("top", compiled_net.genn_model.timestep, reward_trace))
                else:
                    current_values.append(value_now())
                    trace_logger.log(
                        compiled_net.genn_model.timestep,
                        current_values[-1],
                        reward_trace,
                    )
                current_reward_traces.append(reward_scale * reward_trace)   # as the value head receives it
                if vrf_d is not None:
                    vrf_state[:] = vrf_d * vrf_state + reward_scale * reward_trace
                    current_rf.append(vrf_state.copy())

                reward_trace = reward_trace * reward_decay
                if (ORACLE is not None or MOVE_ORACLE is not None) and oracle_state.get("set"):   # the terminal TD error on one step only
                    set_ext_td(0.0)
                    oracle_state["set"] = False
                relay_reward_context()
                compiled_net.step_time(train_callback_list)
                if CNN is not None:
                    cnn_accumulate()
                if episodic_debug is not None:
                    episodic_debug.log(ep, "drain")
                if _dev is not None:
                    _dev_q.append(("after", compiled_net.genn_model.timestep - 1, False))
                elif MOVE_LOG is not None:
                    compiled_net.neuron_populations[value].vars["E"].pull_from_device()
                    MOVE_LOG.td(compiled_net.neuron_populations[value].vars["E"].view[0])
                
                gradient_learn()
                for o, custom_updates in compiled_net.optimisers:
                    for c in custom_updates:
                        o.set_step(c, opt_updt := opt_updt+1)
            if _dev is not None:
                dev_flush()
            if CNN is not None:
                cnn_terminal()                     # the final move's advantage includes the drain (terminal value 0)
            if MOVE_LOG is not None:
                MOVE_LOG.end_episode()
            if HEADLESS_COUNTS:
                headless_counts_reset()
            
            # compiled_net.genn_model.custom_update("GradientLearn")
            # for o, custom_updates in compiled_net.optimisers:
            #     for c in custom_updates:
            #         o.set_step(c, opt_updt := opt_updt+1)

            # if dale_l1_reg > 0:
            #     compiled_net.genn_model.custom_update("DaleRL1")

            # compiled_net.genn_model.custom_update("DalePrune")
            # compiled_net.genn_model.custom_update("DaleRewire")
            # Dale's law during continuous training: synapses whose weight crossed to the wrong sign are reset to a
            # tiny weight of the right sign (most) or pruned and rewired (locally aware with "local": true)
            if HP["activity_rewiring"] is not None and ep % int(HP["activity_rewiring"].get("every_episodes", 10)) == 0:
                if rewirer is None:
                    from rl.agent.activity_rewiring import ActivityRewirer
                    ar = HP["activity_rewiring"]
                    rewirer = ActivityRewirer(compiled_net, min_age=int(ar.get("min_age", 100_000)),
                                              rel_threshold=float(ar.get("rel_threshold", 0.05)),
                                              max_frac=float(ar.get("max_frac", 0.005)),
                                              log_path=f"outputs/{CSV_PREFIX}({REPETITION})_rewiring.csv")
                rewirer()
            if HP["relevance_rewire_every"] and ep % int(HP["relevance_rewire_every"]) == 0:
                compiled_net.genn_model.custom_update("RelRewire")   # rule.relevance_rewire (device-only)
            if compiled_net.pivot_shadow_pairs and (ep == 1 or ep % int(HP["pivot_shadow_sync_every"]) == 0):
                from ml_genn.compilers.eprop.compiler import sync_pivot_shadows   # weights -> dense pivot shadows
                sync_pivot_shadows(compiled_net, compiled_net.pivot_shadow_pairs)
            jacobian_debug(compiled_net, ep)
            what_debug(compiled_net, ep)
            prop_debug(compiled_net, ep)
            if HP["dale"] is not None and _HAS_DALE and ep % int(HP["dale"].get("every_episodes", 1)) == 0:
                compiled_net.genn_model.custom_update("DalePrune")
                compiled_net.genn_model.custom_update("DaleRewire")

            # snake_switch: after a task switch the best run (and its value / probability plots) starts over,
            # so the viewers show the new task; the episode that contains the switch is shown first
            if getattr(env, "switches", 0) != shown_task:
                shown_task = env.switches
                best_reward = -np.inf

            # Update if new best run (send best run to viz process)
            if total_reward >= best_reward and len(current_probs) > 0:
                best_reward = total_reward
                vp_new_best = True
                best_run = [img for img in current_run]  # frames already possibly encoded
                last_best_values = list(current_values)
                last_best_reward_traces = list(current_reward_traces)
                # reward_centring: the value's target is the return of r - RhoBar (RhoBar read once per best episode;
                # it moves slowly). With gamma = 1 this is the differential return, truncated at the episode's end
                last_best_rho = value_rho_bar()
                last_best_value_function_values = compute_returns([r - last_best_rho for r in current_reward_traces],
                                                                  gamma)
                last_best_probs = list(current_probs)

                # send best run into queue (non-blocking put — if queue full, replace oldest)
                try:
                    if best_run_q is not None:
                        # make a tiny container with values + probs for plotting + frames
                        # we'll send frames via best_run_q
                        if best_run_q.full():
                            try:
                                _ = best_run_q.get_nowait()  # drop oldest
                            except Exception:
                                pass
                        best_run_q.put_nowait(best_run)
                except Exception as e:
                    print("Best-run enqueue error:", e)

            if sigma_q is not None and (ep % 100 == 0):
                try:
                    compiled_net.neuron_populations[list(hidden_layers.values())[0]].vars["LogSigma"].pull_from_device()
                    compiled_net.neuron_populations[list(hidden_layers.values())[1]].vars["LogSigma"].pull_from_device()
                    # the weight noise: a per-synapse variable, or (const_syn_sigma, the default) one parameter per
                    # connection; a rule without weight noise (e-prop) has neither, and the plot is skipped
                    log_sig = None
                    for conn_pop in list(compiled_net.connection_populations.values()):
                        if "LogSynSig" in conn_pop.vars:
                            conn_pop.vars["LogSynSig"].pull_from_device()
                            log_sig = np.asarray(conn_pop.vars["LogSynSig"].values)   # the deviation from the base
                            if HP["hidden_rule"] is not None:   # + the rule's base, log_syn_sigma
                                from ml_genn.compilers.eprop.variants import get_hidden_rule
                                log_sig = log_sig + float(get_hidden_rule(HP["hidden_rule"]).log_syn_sigma)
                            break
                    if log_sig is None and HP["hidden_rule"] is not None:   # const_syn_sigma: the rule's constant
                        from ml_genn.compilers.eprop.variants import get_hidden_rule, NoisePlacement
                        _rule = get_hidden_rule(HP["hidden_rule"])
                        if _rule.noise is not NoisePlacement.NONE:
                            log_sig = np.full(16, float(_rule.log_syn_sigma))
                    if log_sig is None:
                        raise _NoWeightNoise()
                    sigma_data = {"E": log_sig, "I": log_sig}
                    if sigma_q.full():
                        try: sigma_q.get_nowait()
                        except: pass
                    sigma_q.put_nowait(sigma_data)
                except _NoWeightNoise:
                    pass                                  # nothing to plot (no weight noise)
                except Exception as e:
                    print("Sigma enqueue error:", e)

            snake_len_history.append(env_progress(env))
            if len(snake_len_history) > 100:
                snake_len_history = snake_len_history[-100:]

            if avg == 0:
                avg = total_reward
            else:
                avg = smoothing * avg + (1 - smoothing) * total_reward
            running_avg.append(avg)

            policy_monitor.end_episode(ep, compiled_net.genn_model.timestep, getattr(env, "switches", 0))
            if built.boolean:
                log_boolean(ep)
            with open(CSV_OUTPUT, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    ep,
                    total_reward,
                    ep_frames,
                    td_error_sum_abs / ep_frames,
                    WAIT_INC * total_reward / ep_frames,
                    v_avg,
                    v_reg_loss_avg,
                    freq_avg,
                    td_error_sum / ep_frames,
                    rho_bar_now()
                ])
            
            # Send metrics for plotting
            if metrics_q is not None:
                metrics = {
                    'ep': ep,
                    'reward': total_reward,
                    'running_avg': avg,
                    'snake_len': env_progress(env),
                    'switch': getattr(env, "switches", 0),
                }
                n_vp = min(len(current_values), len(current_reward_traces))
                if n_vp > 0:
                    vp_starts.append(len(vp_vals))
                    vp_vals.extend(current_values[:n_vp])
                    vp_rews.extend(current_reward_traces[:n_vp])
                    if vrf_d is not None:
                        vp_rf.extend(current_rf[:n_vp])
                if vp_new_best:
                    vp_pending_end, vp_new_best = len(vp_vals), False      # end of the best episode
                    vp_pending_start = vp_starts[-1] if vp_starts else 0
                if vp_pending_end is not None and len(vp_vals) - vp_pending_end >= vp_lag:
                    # the best episode vs its ideal (converged) value: the
                    # realised return of r - RhoBar (RhoBar = 0 without reward_centring), computed through the episode
                    # ends and over the vp_lag steps recorded after it; episodic_traces: terminal at episode ends
                    s0 = vp_pending_start                     # the best episode's first step
                    rho = value_rho_bar()
                    centred = [r - rho for r in vp_rews[s0:]]
                    if HP["episodic_traces"]:
                        bounds = [i - s0 for i in vp_starts if i > s0] + [len(centred)]
                        ideal, lo = [0.0] * len(centred), 0
                        for hi in bounds:
                            if hi > lo:
                                ideal[lo:hi] = compute_returns(centred[lo:hi], gamma)
                            lo = hi
                    else:
                        ideal = compute_returns(centred, gamma)
                    shown = vp_pending_end - s0
                    vals_shown = list(vp_vals[s0:vp_pending_end])
                    if vrf_d is not None and len(vp_rf) >= vp_pending_end:
                        # the network's own part: both curves minus the reward feature W.R (W read now)
                        vpop = compiled_net.neuron_populations[value]
                        w = []
                        for k in range(len(vrf_d)):
                            vpop.vars[f"Wf{k}"].pull_from_device()
                            w.append(float(np.mean(vpop.vars[f"Wf{k}"].view)))
                        feat = np.asarray(vp_rf[s0:vp_pending_end]) @ np.asarray(w)
                        vals_shown = [v - f for v, f in zip(vals_shown, feat)]
                        ideal = [x - f for x, f in zip(ideal[:shown], feat)]
                    if gamma == 1.0 and len(ideal) > 0:
                        # differential TD: the value is defined up to a constant (and the plotted sum stops at the
                        # lag's end), so only the shape is comparable: align the ideal's mean with the value's
                        off = float(np.mean(vals_shown)) - float(np.mean(ideal[:shown]))
                        ideal = [x + off for x in ideal]
                    metrics['best_values'] = vals_shown
                    metrics['best_reward_traces'] = ideal[:shown]
                    metrics['best_value_function_values'] = ideal[:shown]
                    metrics['vp_starts'] = []
                    vp_pending_end = None
                # keep only the pending best episode and what follows it
                cut = len(vp_vals) if vp_pending_end is None else vp_pending_start
                if cut > 0:
                    del vp_vals[:cut], vp_rews[:cut]
                    if vrf_d is not None:
                        del vp_rf[:cut]
                    vp_starts = [i - cut for i in vp_starts if i - cut > 0]
                    if vp_pending_end is not None:
                        vp_pending_end -= cut
                        vp_pending_start -= cut
                if last_best_probs is not None:
                    metrics['best_probs'] = last_best_probs
                try:
                    if metrics_q.full():
                        try:
                            metrics_q.get_nowait()
                        except:
                            pass
                    metrics_q.put(metrics)
                except Exception as e:
                    print("Metrics enqueue error:", e)
            
            # logging
            if ep %10 == 0:
                _relevance_snapshot(ep)
                print(
                    f"Episode {ep+1} - "
                    f"Total reward: {' ' if total_reward >= 0 else ''}{total_reward:.2f} "
                    f"- Best reward: {best_reward:.2f} "
                    f"- Progress: {env_progress(env):2d} "
                    f"- Progress avg (last 100): {np.mean(snake_len_history):.2f} "
                    f"- Voltage running avg: {v_avg:.2f} "
                    f"- Voltage reg loss running avg: {v_reg_loss_avg:.2f} "
                    f"- Frequency running avg: {1000 * freq_avg:.2f} "
                    f"- Frame death: {ep_frames} "
                    f"- Alpha: {compiled_net.optimisers[0][0].alpha:.8f}"
                    + (f"\n    layers: {_layer_stats_str()}" if LAYER_STATS else "")
                )

            # optional checkpoint / early stop etc.

        if HP["memory_report"]:
            _dt = time.perf_counter() - _loop_t0
            _n = compiled_net.genn_model.timestep - _loop_ts0
            print(f"[memory] training loop: {_n} timesteps in {_dt:.1f} s = {_n / max(_dt, 1e-9):.0f} steps/s")
            gm = compiled_net.genn_model
            _k = {} if not KERNEL_PROFILING else {"neuron": gm.neuron_update_time, "presynaptic": gm.presynaptic_update_time,
                  "postsynaptic": gm.postsynaptic_update_time, "synapse_dynamics": gm.synapse_dynamics_time}
            for _g in (sorted({cu.update_group_name for cu in gm.custom_updates.values()}) if KERNEL_PROFILING
                       else []):
                try:
                    _k[f"custom:{_g}"] = gm.get_custom_update_time(_g)
                except Exception:
                    pass
            _gpu = sum(_k.values())
            print(f"[memory] GPU kernel time {_gpu:.1f} s of {_dt:.1f} s wall ({100 * _gpu / max(_dt, 1e-9):.0f}%):")
            for _name, _v in sorted(_k.items(), key=lambda kv: -kv[1]):
                if _v > 0.01 * max(_gpu, 1e-9):
                    print(f"[memory]   {_name:28s} {_v:8.2f} s")
        if probe is not None:
            probe.dump(f"outputs/{CSV_PREFIX}({REPETITION})_probe.npz")
        if HP.get("dump_weights"):
            dump_weights(compiled_net, f"outputs/{CSV_PREFIX}({REPETITION})_weights_end.npz")

        # After training finished, send sentinel None to visualizers so they stop cleanly
        if best_run_q is not None:
            try:
                best_run_q.put_nowait(None)
            except:
                pass
        if random_run_q is not None:
            try:
                random_run_q.put_nowait(None)
            except:
                pass


def dump_weights(compiled_net, path, extra=None):
    """Every connection's weights g (sparse: one value per synapse, in GeNN's order) with its source / target labels and
    flags (is_threshold: a DualWeightLIF threshold twin), into one npz; `extra` arrays are stored alongside."""
    labels = {p: l for p, l in built.labels.items()}
    out, meta = {}, []
    for c, gp in compiled_net.connection_populations.items():
        if "g" not in gp.vars:
            continue
        try:
            sg = gp
            if getattr(sg, "matrix_type", None) is not None and "SPARSE" in str(sg.matrix_type):
                sg.pull_connectivity_from_device()       # sparse values read back empty without the connectivity
            gp.vars["g"].pull_from_device()
            g = np.asarray(gp.vars["g"].values, dtype=np.float32).ravel().copy()
        except Exception:
            continue
        out[c.name] = g
        for v in ("OptM", "OptS", "OptV"):               # fused optimiser state (same synapse order as g)
            try:
                if v in gp.vars:
                    gp.vars[v].pull_from_device()
                    out[f"{c.name}__{v}"] = np.asarray(gp.vars[v].values, dtype=np.float32).ravel().copy()
            except Exception:
                pass
        try:                                             # sparse: each synapse's pre / post index
            out[f"{c.name}__pre"] = np.asarray(gp.get_sparse_pre_inds(), np.int32)
            out[f"{c.name}__post"] = np.asarray(gp.get_sparse_post_inds(), np.int32)
        except Exception:
            pass
        meta.append((c.name, labels.get(c.source(), "?"), labels.get(c.target(), "?"),
                     int(bool(getattr(c, "is_threshold", False)))))
    for pop, npop in compiled_net.neuron_populations.items():   # per-neuron learned variables (LatchLIF Kappa)
        if "Kappa" in npop.vars:
            npop.vars["Kappa"].pull_from_device()
            out[f"Kappa_{labels.get(pop, pop.name)}"] = np.asarray(npop.vars["Kappa"].values, dtype=np.float32).ravel().copy()
    # optimiser state per synapse (2026-12-21, "do we already have momentum?"): M (momentum) and S (AdaBelief's
    # belief variance EMA[(g - M)^2]) or V (Adam's EMA[g^2]), keyed by the custom update's name
    for name, cu in getattr(compiled_net.genn_model, "custom_updates", {}).items():
        for v in ("M", "S", "V"):
            try:
                if v in cu.vars:
                    cu.vars[v].pull_from_device()
                    out[f"opt__{name}__{v}"] = np.asarray(cu.vars[v].values, dtype=np.float32).ravel().copy()
            except Exception:
                pass
    out.update(extra or {})
    np.savez_compressed(path, **out, meta=np.array(meta, dtype=object), allow_pickle=True)

if __name__ == "__main__" and not HP["visualize"]:
    try:
        train_agent(episodes=int(20000), metrics_q=None, best_run_q=None, random_run_q=None,
                                   sigma_q=None, compress_frames=True, compress_quality=80)
    finally:
        trace_logger.close()
elif __name__ == "__main__":
    manager, metrics_q, best_run_q, random_run_q, sigma_q, stop_event, p_plots, p_runs, p_sigma = start_visualizers()

    try:
        train_agent(
            episodes=int(20000),
            metrics_q=metrics_q,
            best_run_q=best_run_q,
            random_run_q=random_run_q,
            sigma_q=sigma_q,
            compress_frames=True,
            compress_quality=80
        )
    finally:
        trace_logger.close()
        stop_event.set()
        time.sleep(0.2)
        if p_plots.is_alive(): p_plots.terminate()
        if p_runs.is_alive(): p_runs.terminate()
        if p_sigma.is_alive(): p_sigma.terminate()