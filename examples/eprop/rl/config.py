"""Hyperparameters of the RL runner (rl/run.py): defaults here, a machine's own settings in rl/local_config.py,
a job's settings in the JSON file named by RL_CONFIG (or the legacy SNAKE_CONFIG).

    RL_CONFIG=path/to/config.json python rl/run_headless.py

Precedence: DEFAULTS < rl/local_config.py CONFIG (optional, not in git; copy local_config.example.py) < the JSON
file. A JSON file with "_meta": {"local_config": false} skips rl/local_config.py (rl/run_queue.py writes every job
that way, so queued runs do not depend on this machine's settings). Both overrides replace whole top-level keys (a nested dict is not merged): a config that sets "headless" or
"hidden_rule" gives the complete dict.

"hidden_rule" selects the modular compiler (ml_genn.compilers.eprop) and is either a preset name or a dict, e.g.
{"preset": "proposed_homeostat", "homeostat": 2.0, "log_syn_sigma": 0.5} (see ml_genn.compilers.eprop.hidden_rule_from_dict).

"env": the environment, {"type": "snake" | "selection" | "sequence" | "delayed_cue" | "pattern_memory" | "reach" | "arm" | "coins" | "shooter" | "arena" | "pong" |
"atari" | "tic_tac_toe" | "connect_four" | "door_key_mnist" | "continuous_food", **its parameters, "wrappers": {"memory": {...}, "cued_foraging": {...}, "replay": {...}, "switch": {...}}} (see rl/envs).
It is translated into the legacy top-level keys ("selection", "reach", "arm", ...), which still work on their own.
"""
import importlib.util
import json
import os
import random

import numpy as np

# Options of the runner (rl/local_config.py and the job's config file override these):
# reward_decay_normalise: scale the delivered reward (and entropy reward) by (1 - d) / (1 - d0), d the per-step reward
#     decay and d0 that of reward_decay_env = 0.1, so one reward delivers the same total to the value head whatever the
#     decay (a slower decay otherwise also means a larger reward)
# value_afterglow: {"lr": eta, "max": w_max} or None - learned weight of the remaining reward trace in the value head
#     (modular compiler; see ml_genn.compilers.eprop.neuron_logic.add_value_head_code)
# value_transform: None or "sqrt" - compressive value transform in the value head (modular compiler; the logged
#     values are then in transformed units, h(V))
# reward_centring: None or {"mode": "reward" | "td", "rate": r} - reward centring in the value head (modular compiler)
#     average-reward (differential) TD: gamma_env 1.0 + reward_centring {"mode": "td"} + value_trace_decay_env < 1
# value_plot_lag_moves: the value plot shows the best run vs its ideal value (the realised return along the trajectory,
#     through the episode end); it is sent value_plot_lag_moves moves after the best run ends so the ideal sees past it
# value_reward_feature: None or {"decays_env": [d, ...], "lr": 1e-4, "init": 0.0} - the reward given to the value
#     directly: traces R_k <- d_k R_k + r (d_k per environment step) with TD-learned weights, VEff = output + sum W_k R_k
#     (modular compiler). At an eat the value can drop by the collected reward without the network detecting the eat.
#     Differential TD only: needs gamma_env 1.0 and reward_centring (no episodic_traces)
# value_trace_decay_env: None (gamma, as before) or the value readout's eligibility-trace decay per environment step
#     (modular compiler); needed with gamma_env = 1, where a gamma-decayed trace would never decay
# optimiser_epsilon: None (AdaBelief default 1e-8) or the AdaBelief epsilon of the main optimiser and of every
#     per-layer optimiser without its own "epsilon" (e.g. 1e-30: the update normalised by each weight's own gradient scale)
# optimiser_betas: None (each optimiser's defaults: adam 0.9/0.999, adabelief 0.99/0.99999, sgd momentum 0.99) or
#     [beta1, beta2] ([beta1] for sgd)
# l2_init: None (the defaults: 1e-5 for adabelief, off for adam and sgd) or the strength of the pull towards the
#     initial weights (0 turns it off)
# activity_rewiring: None or {"every_episodes": 10, "min_age": 100000, "rel_threshold": 0.05, "max_frac": 0.005,
#     "coactivity_decay": 0.99999, "max_add": 8, "headroom": 1.5} - synapses whose co-activity (presynaptic trace x
#     psi, slow mean) stays below rel_threshold x the connection's median get a new presynaptic partner drawn locally
#     around the same postsynaptic neuron (fan-in and locality kept, fan-out free); see activity_rewiring.py
# resonator: None or {"period": P, "gain": k} - every hidden ALIF population is a ResonatorALIF (resonate-and-fire
#     membrane, damped oscillation with period P ms, input gain k); the rules keep their standard traces
# plateau: None or {"g": 0.08, "theta_p": 0.3, "s": 0.05, "tau_p": 30, "gain": 0.6} - every hidden ALIF population is a
#     PlateauALIF (bistable persistent current: a single-neuron memory); the rules keep their standard traces
# episodic_traces: True - episodic learning (task knowledge, like the softmax and the reward signal): at each episode
#     start every synapse's lambda-traces (hidden rule and readout) and the value head's decaying reward are zeroed;
#     the value head treats the end of an episode as terminal (value 0, no bootstrap, through the drain) and computes
#     no TD error across the boundary. Neuron states, short filters, baselines and optimiser states are kept
# cnn_head: None or {"lr": 1e-4, "channels": [16, 16], "entropy": 0.01, "seed": 0} - a host-side convolutional
#     actor (cnn_head.CNNHead, NumPy, online, one sample per move) reads the field layers' spike counts of each move
#     (sheet x channels of both fields) and chooses the action; its policy error goes to the policy head (for e-prop's
#     feedback), whose readout weights are frozen and unused. The critic is the network's own value head, trained and
#     defined every timestep as without the CNN; its TD error drives the hidden rule, and the CNN's advantage of a move
#     is the discounted sum of those per-step TD errors over the move (= r + gamma^n V(next decision) - V(decision))
# headless: None or {"seed": 0, "surrogate_tau": None} - no policy distribution: the policy field is split at random
#     into one motor pool per action, the policy head only sums each pool (fixed, frozen weights) and the action is the
#     most active pool at the decision (ties at random). Exploration is the network's own variability. The critic is
#     the usual per-step value head. Without surrogate_tau the policy error is 0 (the perturbation rules need none);
#     with it, softmax(pool activity / tau) - onehot is fed back through the exact pool membership (e-prop's best
#     surrogate, a modelling choice the task does not define); "surrogate_tau": "auto" - the temperature is the
#     running mean decision margin (follows the network's own decisiveness, as the logged display proxy);
#     "surrogate_sample": true - the action is drawn from the surrogate softmax (exact e-prop score, logged policy =
#     the acting policy; exploration from the temperature instead of the network's own variability)
#     "decoder": "argmax" | "vector" - vector: two motor pools (left, right) read as a population vector
#     x = (right - left) / (right + left) in [-1, 1] that steers (x < -threshold turn left, x > threshold turn right,
#     else forward; relative to the snake's heading): a fixed continuous decoder with no distribution;
#     "threshold": 0.1 - the vector decoder's turn threshold (the pools start nearly balanced, |x| ~ 0.1-0.2);
#     "decoder": "max" | "topk" | "lse" - the action is the pool with the largest statistic of its neurons' spike
#     counts over the move (counted in SpkCount, read on the host; ties at random): "max" the most active neuron,
#     "topk" the mean of its "k" (5) most active neurons, "lse" log(mean(exp(beta * count))) / beta with "beta" (1.0),
#     from the pool mean (beta -> 0) to the pool max (beta -> inf); deterministic, no distribution, random pools;
#     "popvec" (continuous actions, reach): every motor neuron has a fixed random preferred direction (seeded by
#     "seed") and the action is the population vector gain * sum_i c_i u_i / sum_i c_i of the spike counts c over
#     the move ("gain", 4.0; clipped to unit length by the environment); "joints" (the arm): four motor pools, the
#     flexor and extensor of each of the two joints; each joint's velocity is gain * (flexor - extensor) /
#     (flexor + extensor) of a trace of the pools' mean spike counts ("joints_decay" 0.9 per step, "gain" 3.0;
#     clipped to [-1, 1]); the arm is controlled every step.
#     "surrogate_sigma": s (joints only) - e-prop's Gaussian surrogate over the joint velocities: the action is drawn
#     around the decoded velocities with s.d. s and the score (velocity - action) / s goes back to each joint's flexor
#     pool (and its negative to the extensor pool) through the exact pool membership; "surrogate_rho": r (0) - the
#     exploration noise is an Ornstein-Uhlenbeck process with per-step correlation r (committed movements over
#     ~1 / (1 - r) steps); the score sent back is then the noise's innovation, still exact; "surrogate_learn":
#     {"rate": 0.05, "signal": "command" | "movement"} (None) - the learned surrogate: instead of +-1 per pool, each
#     pool's credit is scaled by a learned estimate of the decoder's local Jacobian (snake_switch.SurrogateGain: NLMS
#     on the step-to-step changes of the pools' traces and of the efference copy of the command, or of the executed
#     movement; starts at +-1, normalised to the fixed surrogate's scale); "joints_dist": "beta" | "network" (None) - the Beta
#     surrogate instead of the Gaussian one: per joint alpha = 1 + beta_scale x flexor trace, beta = 1 + beta_scale x
#     extensor trace (capped at "beta_max", 50), action = 2 x - 1 with x ~ Beta(alpha, beta), the exact score sent back
#     per pool ("beta_scale" 50: the pools' traces are ~0.07 spikes per neuron per step); "joints_balance": rate (0)
#     - antagonist balance: every step each pool pair's bias current moves against its decoded command
#     (flexor -= rate * command, extensor += rate * command), so each axis' average command stays near zero and a
#     random flexor / extensor imbalance cannot hold the command saturated (the continuous counterpart of pool_homeo)
#     "motor_log_syn_sigma": x - the policy field (motor pools) gets its own rule with weight noise exp(x) (the
#     default is x = 0, i.e. 0.0067): more of the variability that picks the action is noise the rule can credit
#     "feedback_fixed": false - keep the motor pools' membership feedback (the surrogate's policy error back to the
#     motor field) at 1 instead of adapting it with the feedback rule (optimise_feedback). That feedback is built
#     whatever explicit_feedback says, so explicit_feedback false (no random feedback from the hidden layers, which
#     the perturbation rules do not read and which cost GPU memory in deep networks) keeps the motor pools learning;
#     "pools": "random" | "contiguous" - the motor pools: a random partition of the motor sheet, or contiguous regions
#     (quadrants for 4 actions, else stripes); "pool_credit": true - the motor rule's eligibility records its pool's mean
#     noise sample (relay synapses within each pool; every member credits the pool's perturbation, ~pool-size less
#     variance); "pool_homeo": rate (e.g. 1e-4) - every pool's bias current moves toward its fair share of the
#     decisions after each decision (prevents the collapse onto one action)
#     "motor_rule": {...} - overrides of the motor pools' own rule, on top of the fields' rule or the hidden rule
#     (shallow: a "local" dict replaces the whole local block), e.g. {"gradient": 1.0} so the pools learn from their
#     pooled noise while the hidden layers use routed credit; with or without network.fields (without: the motor
#     pools are the last layer's E neurons)
#     "motor_local": false - no local objectives in the motor pools (they push the pools toward quiet, stable
#     activity, i.e. away from the variability the decisions need); "motor_optimiser": {"type", "lr", "betas", "epsilon"} - own
#     optimiser for the synapses onto the motor pools (fast motor pools, slow hidden layers)
# selection: None or {"n_candidates": 8, "features": 4, "required": [0, 1], "p": 0.5, "good_reward": 1.0,
#     "bad_reward": -1.0, "none_reward": 0.0, "noise": 0.05, "seed": None} - instead of Snake, candidate selection
#     (snake_switch.SelectionEnv): one candidate per move, two actions (0 commits to the candidate just shown, 1 skips
#     it); good iff all required features are present. The logged score is the episode's reward
# diagnose_parts_every: None or n - with a hidden rule that has "diagnose_parts": true, every n timesteps the
#     accumulated drift-part and gradient-part updates (AccP, AccGp) of every hidden connection are saved to
#     outputs/<prefix>(<rep>)_parts/<timestep>.npz and zeroed (diagnostic of the rule's two parts)
# reach: None or {"speed": 0.08, "radius": 0.08, "progress": 10.0, "reach_reward": 1.0, "max_moves": 40, "near": 0.3,
#     "noise": 0.0, "blob": 1, "seed": None} - instead of Snake, continuous reaching (snake_switch.ReachEnv): a point
#     agent moves toward a target with a 2D velocity each move; egocentric view; needs headless with decoder "popvec".
#     The logged score is the episode's reward (progress + reach bonus); "Snake len" 1 = reached
# arm: None or {"l1": 0.45, "l2": 0.45, "joint_speed": 0.005, "elbow_limit": 2.6, "radius": 0.1, "progress": 10.0,
#     "reach_reward": 1.0, "max_steps": 1200, "near": 0.3, "min_reach": 0.2, "noise": 0.0, "blob": 2, "width": 1,
#     "hand_blob": 1, "seed": None, "record_every": 0, "record_dir": "outputs/arm_episodes"} (device arm: "frame_every": 20, the viewers record one segment in that many) -
#     instead of Snake, a two-link arm with two joint motors reaching for a target (snake_switch.ArmEnv): top-down view
#     (arm, target, hand channels), the action is the two joint velocities, set every simulation step (no decision
#     window: joint_speed sets the thinking time per unit of movement); the input is updated every step; logs, frames and
#     the move log keep the per-move cadence; needs headless with decoder "joints".
#     The logged score is the episode's reward (progress + reach bonus); "Snake len" 1 = reached
# field_ei: None or {"gain_ee": 1.0, "gain_ei": 1.0, "gain_i": 1.0, "i_side": None} - each field becomes an E/I layer:
#     its own inhibitory population (side i_side, default as much smaller than the field as the last layer's I is than
#     its E) and the last hidden layer's four internal connections inside the field, weights scaled by gain_ee (E -> E;
#     0: none), gain_ei (E -> I) and gain_i (I -> E, I -> I); the field I populations learn under the field's rule
# move_log: None or {"probe_every": 250000, "probe_moves": 200} - selection or reach: one row per decision in
#     outputs/<prefix>(<rep>)_moves.csv (timestep, episode, switches, candidate type, good, action, the readout / motor
#     pool activities, the sum of the per-step TD errors from this decision to the next one or the episode's end,
#     drain included, the critic's value V at the decision step and its mean over the move just shown); with a rule that has "diagnose_parts": true, every probe_every timesteps the next probe_moves
#     moves' drift eligibility (AccPx: the drift part's trace increments without the TD error, summed over the move)
#     of every hidden connection is saved to outputs/<prefix>(<rep>)_moves/<timestep>.npz, one row per move, keyed
#     by the decision timestep (episode drains are left out); "aggregate": true keeps, instead of every move, per
#     connection and per candidate type the eligibility summed over odd and even presentations (S: types x 2 x
#     synapses), the counts (C) and the summed squared norm of single moves (SQ: types), saved once the probe ends
#     (split-half state specificity and single-move noise for large networks); "include": ["->policy_field", ...]
#     probes only the connections whose "source->target" name contains one of the strings (all by default; the
#     aggregate sums take 16 x 2 x synapses floats); "activity": n records, for the first n
#     moves, every hidden ALIF population's spike count per neuron over each move (counted in SpkCount) with the
#     candidate type, saved to outputs/<prefix>(<rep>)_activity.npz (separation of states vs. trial-to-trial noise);
#     "activity_at": [t1, t2, ...] records such a window of n moves starting at each of these timesteps instead (the
#     counters are cleared at the first decision after t, so the next move is the first recorded one), saved to
#     outputs/<prefix>(<rep>)_activity_<t>.npz (a window starting at 0 keeps the name _activity.npz); join with
#     _moves.csv on the timestep for the actions
# boolean_head: None or {"k": 2, "window": 10, "radius": 1, "seed": 0} - fixed random logic units (BooleanUnit, one per
#     field neuron, k local field inputs, refractory-rate output) between the fields and the heads: the heads read
#     only logic outputs, so no gradient path leads from the heads into the network (snake_network.BooleanSpec).
#     "hold": h replaces the window by held bits: an input spike sets its bit for h steps, the table is applied every step;
#     "tables": "random" | "unate" | "parity" - the truth-table family (unate: each input's effect has a fixed sign;
#     parity: XOR / XNOR for k = 2, no linear part for balanced inputs). Per episode, outputs/<prefix>_boolean.csv logs
#     each Boolean population's input-bit and output on-fractions and the parity tables' linear part prod(1 - 2 p);
#     "heads": "both" | "policy" - "policy": only the policy head reads logic units, the value head reads its field
#     "position": "after_fields" | "before_fields" - before_fields: the logic units sit between the last layer's
#     excitatory populations and the fields (last layer -> logic -> fields -> heads; the fields learn and re-code them)
# code: None or {"type": "sparse_expansion", "n": 2000, "active": 0.05, "seed": 0} - ei_layers 0 only: the heads read
#     a binary code of the input frame (and the cue) instead of the input: a fixed random projection onto n units, of
#     which the top active * n fire (k-winners-take-all). Non-differentiable (the winner set changes in jumps); the
#     sparse units respond to conjunctions of input features
# policy_head: None (softmax: sample the softmax of the logits, PG = pi - onehot) or {"type": "noise_argmax", "sigma": s}
#     - no policy distribution: the action is argmax(logits + s * xi), xi ~ N(0, 1) per action and decision, and the
#     readout learns by node perturbation from its own exploration noise, PG = -xi / s (the Stein counterpart of the
#     softmax's -grad log pi). The logged "probs" are the chosen action's one-hot
# readout_lambda_env: None (td_lambda_env) or the policy head's readout trace decay per move: e.g. a short readout
#     trace (0.8) under a long hidden one (td_lambda_env 0.99), so the readout's credit stays precise rather than
#     Monte-Carlo-like (also the feedback weights that mirror it; the value head's trace decays with gamma)
# episodic_debug: n > 0 - log every simulation step of the first n episodes (value head EpMode, TD error E, PrevVal,
#     reward variable, and the summed |lambda-trace| of one hidden and one readout synapse group) to
#     outputs/<prefix>(<rep>)_episodic_debug.csv, to check the episode-boundary mechanics
# cued_foraging: None or {"bad_reward": -1.0, "max_bad_length": 10, "cue": {"n": 10, "p": 0.5, ...}} - two apples
#     (types A and B, own input channels: the input has 4 channels) and a context cue (its own input population,
#     snake_network.CueSpec) saying which type is good; eating the bad one gives bad_reward (snake_switch.CuedForagingEnv)
# replay: None or {"probe": "path/to/run(0)_probe.npz", "window": "last"} - feed the network the frames a probe
#     recording stored (the recorded agent's inputs, whatever this network's actions) and stop when they end; with the
#     "probe" option this records e.g. the untrained reservoir on a trained agent's states (snake_switch.ReplayEnv)
# integrate_during_refrac: False - every hidden ALIF neuron discards its input while refractory (e-prop's trace still
#     counts it; the noise-based drift differentiates through the actual dynamics)
# black_box: None or {"h": heterogeneity, "seed": s} - every hidden ALIF population is a BlackBoxALIF whose per-neuron
#     dynamics (nonlinear leak, saturating input, threshold, partial reset, adaptation, refractory integration) the
#     rules do not know; both rules use each neuron's own parameters (see ml_genn.neurons.BlackBoxALIF)
# drift_check: None or {"at_timestep": t, "group": "L3_E->L3_E", "n_syn": 30, "rollouts": 64, "window": 30, "h": 0.2}
#     - at timestep t, check that the drift is the weight derivative of the eligibility (drift_check.py), then stop
# monitor_score_factors: also log the adaptation part of the noise scores' presynaptic factor (NeuronMonitor)
# readout_optimiser: None (the readout uses the main optimiser) or {"type": "adam" | "adabelief" | "sgd", "lr": lr,
#     "betas": [...]} - own optimiser for the readout weights, output biases and optimised feedback weights (modular
#     compiler), e.g. Adam on the raw readout gradient when the hidden rule is factor-normalised and uses SGD
EXTRA_DEFAULTS = {"reward_decay_normalise": False, "value_afterglow": None, "intrinsic_plasticity": None,
                        "value_transform": None, "reward_centring": None, "value_trace_decay_env": None, "value_reward_feature": None, "value_plot_lag_moves": 100,
                        "optimiser_betas": None, "optimiser_epsilon": None, "l2_init": None,
                        "readout_optimiser": None, "monitor_score_factors": False,
                        "drift_check": None, "activity_rewiring": None,
                        "relevance_rewire_every": None,
                        "pivot_shadow_sync_every": 5,
                        "black_box": None, "integrate_during_refrac": True,
                        "resonator": None, "plateau": None, "replay": None, "cued_foraging": None, "situation_code": None, "state_code": None, "table_teacher": None, "teacher": None, "value_tde_fixed": None,
                        "episodic_traces": False, "episodic_debug": 0, "readout_lambda_env": None,
                        "policy_head": None, "code": None, "boolean_head": None, "cnn_head": None, "oracle_critic": None, "move_oracle": None,
                        "headless": None, "selection": None, "sequence": None, "delayed_cue": None, "pattern_memory": None, "diagnose_parts_every": None,
                        "move_log": None, "field_ei": None, "reach": None, "arm": None,
                        "arm_readout": None,
                        "bench_batch": None,   # B: benchmark only: B independent copies of the network in one GeNN
                        # model (batch, per-copy weights), stepped with random frames; prints steps/s and exits
                        "visualize": True,   # False: no live plot / replay processes and no per-move frame
                        # rendering, like run_headless.py (which never starts the viewers)
                        "device_stats": True,   # the value head records E / V / PrevVal of every step on the GPU
                        # (ring buffer) and the host reads them once per move: no per-step synchronisation for the
                        # logged statistics (same values, same order; needs the modular compiler and batch 1)
                        "move_steps": 30,   # integration steps per move: a spike needs >= 1 step per layer to
                        # cross the stack, so deep stacks without skips need a longer window (e.g. >= 2-3 x layers)
                        "collapse": False,   # (user 2026-12-14) compile the network as few big GeNN groups: populations
                        # with identical built models merge (all hidden layers of one kind), connections between them
                        # too; the network definition is unchanged (ml_genn/compilers/collapse_compile.py)
                        "exact_speedups": True,   # same arithmetic, less memory traffic per synapse and step:
                        # AdaBelief's bias-correction step from the model time (no per-synapse Step) and no
                        # per-synapse Surprise diagnostic; the hidden rule's SynSig as a constant parameter
                        # (const_syn_sigma). False restores the per-synapse variables (e.g. for scripts that read
                        # vars["SynSig"] or the optimiser's Step / Surprise)
                        "genn_preferences": None,   # extra GeNN backend preferences, e.g.
                        # {"constant_cache_overhead": 49152}: GeNN keeps its group structs in the 64 KB constant
                        # cache only up to (64 KB - overhead), the rest in global memory. nvlink sums the constant
                        # data of all generated modules into one 64 KB bank, so deep networks (many groups) fail
                        # with "File uses too much global constant data" unless the overhead is raised
                        "memory_report": None}   # True: print the estimated device memory per group and the
                                                 # loop's steps/s; "profile": also GeNN's kernel timers (which
                                                 # synchronise every step, so steps/s is then lower); after
                                                 # compile; "exit": print it and stop before building

BASE_DEFAULTS = {
    # learning rule
    "hidden_rule": None,         # None: monolithic compiler (the original rule); else preset or dict
    "lr": 1e-5,                  # AdaBelief learning rate (all trained weights)
    "c_reg": 1e-4,               # firing-rate regulariser
    "f_target": 10.0,            # target rate (Hz) of the regulariser
    "node_sigma": 1e-2,          # membrane-noise s.d. (used by noise=NODE rules only)
    "feedback_type": "random",   # "random" | "symmetric" | "adaptive"
    "optimise_feedback": False,
    "train_readout": True,       # False: the readout weights stay at their initial values (modular compiler only)  # learn the feedback weights (adaptive e-prop; modular compiler only)
    "explicit_feedback": True,   # random/adaptive feedback connections from the core and fields to the heads; False
                                 # with feedback_type "symmetric" leaves the forward readout weights as the only
                                 # e-prop signal (the "symmetric_hybrid" rule)
    "plastic_inhibition": None,  # anti-Hebbian plasticity on every layer's I -> E synapses instead of the hidden rule
                                 # (decorrelates the E neurons; modular compiler only): {} for the defaults or e.g.
                                 # {"eta": 1e-5, "rate": 10.0, "tau": 20.0} (ml_genn.compilers.eprop.PlasticInhibitionConfig)
    "plastic_inhibition_i": None,    # the same plasticity on every layer's I -> I synapses, with its own settings
                                 # (e.g. {"eta": 1e-5, "rate": 20.0}): the I population regulates itself; without it
                                 # the drift pushes I's excitatory inputs up unchecked (~100 Hz on the GPU)
    "plastic_inhibition_layers": None,   # which layers get it (1-based, e.g. [1]); None = every layer
    "dale": None,                # enforce Dale's law during training (modular compiler): {"every_episodes": 1,
                                 # "local": true}: sign-violating synapses are reset or pruned and rewired at episode
                                 # ends; "local": new synapses drawn around the source with the connection's own
                                 # spread (false: uniformly over the target population, which loses locality)
    "inhibitory_reversal": None, # conductance-like inhibition: inhibitory synapses scaled by (V - E_inh) / -E_inh, so
                                 # V cannot be pushed below E_inh (e.g. -1.2 = 2 thresholds below rest); None =
                                 # current-based (modular compiler only)
    "optimiser": "adabelief",    # "adabelief" (beta 0.99/0.99999) | "adam" (beta 0.9/0.999, adaptive e-prop)
    # entropy: used only by a categorical (on-device softmax) policy head. Snake's generic head takes its gradient
    # from the script, which does not compute an entropy term, so these have no effect on Snake.
    "entropy_coeff": 1.0,
    "entropy_decay_env": 0.99999,    # per environment step
    "entropy_bonus": 0.0,        # entropy bonus on Snake's (generic) policy readout; 0 = off, as in earlier runs
    "logit_centre": None,        # softmax policy head only: e.g. {"tau": 200} - a homeostat on the action bias: the
                                 # softmax samples logits - m, m a running mean of the logits over decisions (time
                                 # constant tau decisions). Policy gradient has no restoring force on the cue-independent
                                 # part of the logits when the actions are equally good on average, so it random-walks;
                                 # this removes it, using only the readout (PG = softmax(logits - m) - onehot)
    "entropy_bonus_decay_env": 1.0,  # per environment step (1 = constant, which suits task switches)
    "entropy_scale": "none",     # "none": bonus = entropy_bonus; "abs_td": bonus = entropy_bonus * running |TD error|
    "entropy_td_decay_env": 0.999,   # running |TD error| decay per environment step (~1000-step window)
    "entropy_reward": 0.0,       # maximum-entropy RL: c * H(policy) added to the reward at every decision, so the TD
                                 # error (and with it every layer) carries it; 0 = off. Game score / switches unaffected
    # time constants, per environment step (raised to 1/WAIT_INC in the script)
    "gamma_env": 0.5,
    "td_lambda_env": 0.8,
    "reward_decay_env": 0.1,
    # task and architecture
    "board_size": 5,             # larger boards are harder (the view stays visible_range = 5)
    "ei_layers": 1,              # stacked EI layers between the input and the fields (depth)
    "feedforward_targets": "both",   # layer n -> layer n+1: "both" (E and I; disynaptic feedforward inhibition) or
                                 # "e" (E only: the next layer's I cells are driven by their own layer)
    "network": None,             # overrides of the network spec (snake_network.py), e.g.
                                 # {"layers": [{"e": 30}, {"e": 20}, {"e": 10, "rule": {"preset": "eprop"}}],
                                 #  "fields": {"shape": 6}, "input": {"fan_in": 200}}; "fields": null = no fields
    "memory": None,              # disappearing apple, e.g. {"visible_moves": 3} (snake_switch.MemoryEnv)
    "hid_e": 20,
    "hid_i": 15,
    "fan_in": 300,
    "toroidal": "exact",         # "legacy": original sampler (realised fan-in ~45-147 of the requested 300, local
                                 # and sparse, uneven torus); "exact": the requested fan-in on a proper torus (at 300
                                 # it must reach far into the Gaussian tails: dense, near-global, 2-7x more input);
                                 # "matched": exact sampler with the legacy realised fan-in and weight scale (the
                                 # legacy network's density and drive, without its sampling artefacts); "local":
                                 # distance-dependent connectivity, fan-in a consequence of the neighbourhood
    "local": None,               # "local" mode settings, e.g. {"sigma_cells": 1.75, "p_max": 1.0, "input_sigma_cells":
                                 # 2.5, "p_max_decay": 1.0, "sigma_decay": 1.0} (defaults; decays < 1: descending fan-in
                                 # with depth; snake_network.LOCAL_DEFAULTS)
    # snake_switch: performance-triggered task switches and the dead-neuron monitor (snake_switch.py)
    "switch": None,              # e.g. {"criterion": 0.08, "window": 20000, "mangles": ["channels", "actions"], "seed": 0}
    "monitor": False,            # log dead / silent / firing-dead hidden neurons per population
    "monitor_every": 10000,      # environment moves per monitor report
    "freeze_input": False,       # True: the input projections (first layer and from_input layers) are never trained
                                 # (static synapses); "first": only input -> the first layer
    "input_bound": None,         # e.g. {"layers": "first", "every": 50, "l2": 1.5, "sum": True}: every `every` moves,
                                 # cap each neuron's incoming input L2 norm at l2 x its initial value, then shift its
                                 # input weights so their sum is back at the initial value (rl/agent/input_bound.py)
    "arm_probe": None,           # device arm: {"windows": [[start, n], ...]} - per-move hidden spike counts + arm state
                                 # during n segments from start (fraction of the run or segment index), saved to
                                 # outputs/<prefix>(<rep>)_armprobe.npz (rl/tools/arm_selectivity.py)
    "dump_weights": False,       # save every connection's weights at the start and end of training (outputs/*_weights_*.npz)
    "probe": None,               # e.g. {"moves": 5000}: record hidden state + task variables for the first and last
                                 # moves of the run (outputs/<prefix>(<rep>)_probe.npz) for linear probes; "every": N
                                 # also keeps a window of "moves" samples every N moves (w<k>_*; with dump_weights,
                                 # the weights at each window start go to outputs/*_weights_w<k>.npz)
    # run
    "backend": None,             # None: GeNN's default (CUDA if available); "single_threaded_cpu" for CPU runs
    "seed": None,                # None: unseeded (as before)
    "max_timesteps": 30e6,       # stop after this many simulation timesteps ...
    "min_episodes": 20000,       # ... and at least this many episodes (both as before)
    "csv_prefix": "x2",
    "repetition": 5,
    "trace_log": True,           # per-timestep value trace (large; sweeps turn it off)
}

DEFAULTS = {**EXTRA_DEFAULTS, **BASE_DEFAULTS,
            "visible_range": 5,          # Snake: the camera's field of view (cells, odd)
            "vreg_gradient": False,
            "env": None,                 # the environment in the "env" form (see the module docstring)
            "game": None}                # set from "env" for the other games (rl/envs/games.py)

LOCAL_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_config.py")


def local_config(path=None):
    """The machine's own settings: CONFIG of rl/local_config.py (or `path`, or $RL_LOCAL_CONFIG), {} without one."""
    path = path or os.environ.get("RL_LOCAL_CONFIG") or LOCAL_CONFIG
    if not os.path.exists(path):
        return {}
    spec = importlib.util.spec_from_file_location("rl_local_config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.CONFIG)


def defaults_with_local():
    """DEFAULTS with this machine's settings (what a run without a job config uses)."""
    return {**DEFAULTS, **local_config()}


_ARM_FAMILY = ("arm", "coins", "shooter", "arena")
_GAMES = ("pong", "atari", "tic_tac_toe", "connect_four", "door_key_mnist", "continuous_food")


def apply_env(hp):
    """Translate the "env" form into the legacy keys the runner reads (in place)."""
    spec = hp.get("env")
    if not spec:
        return hp
    spec = dict(spec)
    kind = spec.pop("type", "snake")
    wrappers = spec.pop("wrappers", None) or {}
    if kind == "snake":
        for k in ("board_size", "visible_range"):
            if k in spec:
                hp[k] = spec.pop(k)
        if spec:
            raise KeyError(f"env snake: unknown parameters {sorted(spec)}")
    elif kind in ("selection", "reach", "sequence", "delayed_cue", "pattern_memory"):
        hp[kind] = spec
    elif kind in _ARM_FAMILY:
        hp["arm"] = spec if kind == "arm" else {**spec, "task": kind}
    elif kind in _GAMES:
        hp["game"] = {"type": kind, **spec}
    else:
        raise KeyError(f"env: unknown type {kind!r} (one of snake, selection, reach, {', '.join(_ARM_FAMILY)}, "
                       f"{', '.join(_GAMES)}, sequence, delayed_cue, pattern_memory)")
    for name, cfg in wrappers.items():
        if name not in ("memory", "cued_foraging", "replay", "switch"):
            raise KeyError(f"env wrappers: unknown wrapper {name!r}")
        hp[name] = cfg
    return hp


def load(defaults=None, env_var="RL_CONFIG", local=True):
    """The hyperparameters: `defaults` (DEFAULTS), then rl/local_config.py, then the JSON file named by `env_var`
    (or SNAKE_CONFIG for the default env_var). Seeds Python's and NumPy's RNGs when "seed" is set."""
    defaults = DEFAULTS if defaults is None else defaults
    hp = dict(defaults)
    path = os.environ.get(env_var) or (os.environ.get("SNAKE_CONFIG") if env_var == "RL_CONFIG" else None)
    user = {}
    if path:
        with open(path) as f:
            user = json.load(f)
        unknown = set(user) - set(defaults) - {"_meta"}
        if unknown:
            raise KeyError(f"{path}: unknown hyperparameters {sorted(unknown)}")
    # a job file with "_meta": {"local_config": false} (every queue job) depends only on itself and the defaults
    if local and (user.get("_meta") or {}).get("local_config", True):
        loc = local_config()
        unknown = set(loc) - set(defaults)
        if unknown:
            raise KeyError(f"{LOCAL_CONFIG}: unknown hyperparameters {sorted(unknown)}")
        hp.update(loc)
    hp.update(user)
    if env_var in ("RL_CONFIG", "SNAKE_CONFIG") and ("entropy_coeff" in user or "entropy_decay_env" in user):
        raise KeyError(f"{path}: 'entropy_coeff' / 'entropy_decay_env' have no effect on the generic policy head; "
                       "use 'entropy_bonus' (and 'entropy_scale', 'entropy_bonus_decay_env')")
    apply_env(hp)
    if hp["seed"] is not None:
        random.seed(hp["seed"])
        np.random.seed(hp["seed"])
    return hp


class NullLogger:
    """Stand-in for AsyncTraceLogger when trace_log is off."""
    def log(self, *args):
        pass

    def close(self):
        pass
