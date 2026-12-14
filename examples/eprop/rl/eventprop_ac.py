"""Offline actor-critic with EventProp (exact gradients, batched): the ceiling baseline for a Snake run (user
2026-12-14: "offline actor critic is the same as a classification and regression task at the same time with reward
modulating the classification").

Network: the run's own network (RL_CONFIG), ported by rl/eventprop_port.py (ALIF -> LIF, exponential synapses, same
E/I populations, connectivity, fields, motor pools). Frozen as in the run: every population whose optimiser has lr 0
(frozen layers, the policy field = motor pools) keeps its incoming weights, and the pools' fixed readout into the
policy head stays fixed. Everything else learns.

Loop (A2C-style, on-policy):
  collect  G games in parallel (the training model in forward mode, batch G, readouts' Trial 0 = no backward
           drive; whatever rollouts leave in the gradient accumulators is zeroed by EventProp's ZeroGradient at
           the end of each epoch's first batch), K moves per game per round; every move is
           one example of move_steps steps from a reset state, input = the run's Poisson rates of the observation;
           action ~ softmax(policy head sum of V over the move); value = the value head's V at the end of the move.
           Finished games restart at once; apples per game (len(snake) - 1) logged per finished game.
  targets  GAE(gamma_env, td_lambda_env) per game over the round, bootstrapped with the value of the next move.
  train    one EventProp epoch over the round's moves (batch G, shuffled): policy head = advantage-weighted
           crossentropy on the action taken (WeightedSparseCategoricalCrossentropy, advantages normalised per
           round), value head = per-timestep MSE to the return; Adam. (EventProp's last batch of an epoch has no
           backward pass: 1 / (K) of each round's moves is not learned from.)
Not ported: state carried across moves (each move starts from rest), adaptation, soma noise, spike cost / IP,
online learning.

Usage: RL_CONFIG=cfg.json python rl/eventprop_ac.py
Env: EP_GAMES (20000), EP_G (64 parallel games = batch), EP_K (16 moves per game per round), EP_LR (1e-3),
     EP_MAX_SPIKES (30), EP_REG (rate regularisation strength, 0), EP_OUT (outputs/<csv_prefix>_eventprop.csv)
"""
import csv
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml_genn.compilers import EventPropCompiler  # noqa: E402
from ml_genn.connectivity import Explicit, FixedProbability  # noqa: E402
from ml_genn.losses import WeightedSparseCategoricalCrossentropy  # noqa: E402
from ml_genn.metrics import Metric  # noqa: E402
from ml_genn.optimisers import Adam  # noqa: E402

from rl import config  # noqa: E402
from rl.envs.snake import SnakeEnv  # noqa: E402
from rl.eventprop_port import build, convert  # noqa: E402

INPUT_RATE_SCALE = 0.7      # run.py: obs_to_poisson_rate


class NoMetric(Metric):
    def update(self, y_true, y_pred, communicator):
        pass

    def reset(self):
        pass

    @property
    def result(self):
        return None


def host_fixed_probability(net, seed):
    """FixedProbability connectivity is drawn on the device: replace it by the same draw on the host (Explicit), so
    the training and inference copies share the structure."""
    rng = np.random.default_rng(seed)
    for c in net.connections:
        fp = c.connectivity
        if isinstance(fp, FixedProbability):
            n_pre, n_post = int(np.prod(c.source().shape)), int(np.prod(c.target().shape))
            mask = rng.random((n_pre, n_post)) < fp.p
            pre, post = np.nonzero(mask)
            c.connectivity = Explicit(pre_ind=pre, post_ind=post, weight=fp.weight)


def make(hp):
    random.seed(hp["seed"] or 0)
    np.random.seed(hp["seed"] or 0)
    built, _, n_act = build(hp)
    net, inp, pol, val, _ = convert(built)
    host_fixed_probability(net, 1234 + (hp["seed"] or 0))
    frozen_pops = {p for p, (_, s) in built.population_optimisers.items() if float(s.get("lr", 1.0)) == 0.0}
    frozen = [c for c in net.connections if c.target() in frozen_pops or c.target() is pol]
    if os.environ.get("EP_NO_FREEZE") == "1":   # debug: train every connection
        frozen = []
    if os.environ.get("EP_NO_FREEZE") == "readout":   # debug: freeze only the pools' fixed readout
        frozen = [c for c in net.connections if c.target() is pol]
    return built, net, inp, pol, val, frozen, n_act


def forward(cn, inp, pol, val, rates, T):
    """one move for the whole batch: reset, T steps, readouts (policy sum of V, value V at the end)"""
    for p in (pol, val):
        cn.neuron_populations[p].set_dynamic_param_value("Trial", 0)
    cn.genn_model.timestep = 0
    cn.custom_update("Reset")
    cn.set_input({inp: rates})
    for t in range(T):
        if t == T - 1:
            cn.custom_update("ZeroOutPost")
        cn.step_time()
    logits, v = cn.get_readout([pol, val])
    return logits, v[:, 0]


def gae(rew, val, done, last_val, gamma, lam):
    T = len(rew)
    adv = np.zeros(T)
    nxt_v, acc = last_val, 0.0
    for t in range(T - 1, -1, -1):
        nv = 0.0 if done[t] else nxt_v
        delta = rew[t] + gamma * nv - val[t]
        acc = delta + gamma * lam * (0.0 if done[t] else acc)
        adv[t] = acc
        nxt_v = val[t]
    return adv, adv + np.asarray(val)


def main():
    hp = config.load(local=False)
    G = int(os.environ.get("EP_G", 64))
    K = int(os.environ.get("EP_K", 16))
    games_target = int(os.environ.get("EP_GAMES", 20000))
    lr = float(os.environ.get("EP_LR", 1e-3))
    T = int(hp["move_steps"])
    gamma, lam = float(hp["gamma_env"]), float(hp["td_lambda_env"])
    out = os.environ.get("EP_OUT", os.path.join("outputs", f"{hp['csv_prefix']}_eventprop.csv"))

    bt, nt, inp_t, pol_t, val_t, frozen, n_act = make(hp)
    print(f"[ep] {len(nt.connections)} connections, {len(frozen)} frozen, {n_act} actions, G {G}, K {K}, lr {lr}",
          flush=True)
    tc = EventPropCompiler(example_timesteps=T,
                           losses={pol_t: WeightedSparseCategoricalCrossentropy(), val_t: "mean_square_error"},
                           optimiser=Adam(lr), batch_size=G, max_spikes=int(os.environ.get("EP_MAX_SPIKES", 30)),
                           reg_lambda_upper=float(os.environ.get("EP_REG", 0.0)),
                           reg_lambda_lower=float(os.environ.get("EP_REG", 0.0)), reg_nu_upper=1.0,
                           frozen_connections=frozen, rng_seed=hp["seed"] or 0)
    tag = hp["csv_prefix"]
    cnt = tc.compile(nt, name=f"ep_ac_{tag}")
    rng = np.random.default_rng(hp["seed"] or 0)
    vr = hp["visible_range"]
    envs = [SnakeEnv(size=hp["board_size"], visible_range=vr, wait_inc=T, scale=4, inp_shape=(vr * 4, vr * 4, 3),
                     bounded_camera=False) for _ in range(G)]
    obs = [e.reset() for e in envs]
    games, t0 = 0, time.time()
    f = open(out, "w", newline="")
    w = csv.writer(f)
    w.writerow(["episode", "apples", "moves", "round"])
    with cnt:
        rnd = 0
        diag = os.environ.get("EP_DIAG", "0") == "1"
        train_conns = [c for c in nt.connections if c not in frozen]

        def wsnap():
            out = []
            for c in train_conns:
                gv = cnt.connection_populations[c].vars
                if "g" in gv:
                    gv["g"].pull_from_device()
                    out.append(np.asarray(gv["g"].values).copy())
            return out
        moves_in_game = [0] * G
        while games < games_target:
            X, A, R, V, D = [[] for _ in range(G)], [[] for _ in range(G)], [[] for _ in range(G)], \
                [[] for _ in range(G)], [[] for _ in range(G)]
            for k in range(K + 1):
                rates = np.stack([np.clip(o, 0, 1) * INPUT_RATE_SCALE for o in obs]).astype(np.float32)
                logits, vals = forward(cnt, inp_t, pol_t, val_t, rates, T)
                if k == 0 and diag and rnd == 0:
                    for pp_, gp in cnt.neuron_populations.items():
                        if "RingWriteStartOffset" in gp.vars:
                            gp.vars["RingWriteOffset"].pull_from_device()
                            gp.vars["RingWriteStartOffset"].pull_from_device()
                            ms = int(os.environ.get("EP_MAX_SPIKES", 30))
                            nsp = (np.asarray(gp.vars["RingWriteOffset"].values)
                                   - np.asarray(gp.vars["RingWriteStartOffset"].values) - 1) % ms
                            print(f"[diag] spikes per neuron per move {bt.labels.get(pp_, pp_.name)}: "
                                  f"mean {nsp.mean():.3f}  frac silent {(nsp == 0).mean():.2f}", flush=True)
                if k == 0 and diag:
                    zz = logits - logits.max(1, keepdims=True)
                    pp = np.exp(zz) / np.exp(zz).sum(1, keepdims=True)
                    print(f"[diag] round {rnd} P(a=0) {pp[:, 0].mean():.3f} logits mean {logits.mean():.3g} sd over actions "
                          f"{logits.std(1).mean():.3g} entropy {-(pp * np.log(pp + 1e-12)).sum(1).mean():.3f} "
                          f"value mean {vals.mean():.3g} sd {vals.std():.3g}", flush=True)
                if k == K:                          # the bootstrap values of the round's next moves
                    last_v = vals
                    break
                z = logits - logits.max(1, keepdims=True)
                p = np.exp(z)
                p /= p.sum(1, keepdims=True)
                for g, e in enumerate(envs):
                    a = int(rng.choice(n_act, p=p[g]))
                    e.wait_count = 0
                    o2, r, done = e.step(a)
                    X[g].append(rates[g]); A[g].append(a); R[g].append(r); V[g].append(vals[g]); D[g].append(done)
                    moves_in_game[g] += 1
                    if done:
                        games += 1
                        w.writerow([games, len(e.snake) - 1, moves_in_game[g], rnd])
                        moves_in_game[g] = 0
                        o2 = e.reset()
                    obs[g] = o2
            xs, ys_p, ys_v = [], [], []
            advs = []
            for g in range(G):
                adv, ret = gae(R[g], V[g], D[g], last_v[g], gamma, lam)
                advs.append(adv)
                xs += X[g]
                ys_p += A[g]
                ys_v += list(ret)
            adv = np.concatenate(advs)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            n = len(xs)
            yp = np.zeros(n, WeightedSparseCategoricalCrossentropy.DTYPE)
            yp["label"], yp["weight"] = ys_p, adv
            sanity = os.environ.get("EP_SANITY")      # "+1" / "-1": every example labelled action 0 with this weight
            if sanity:
                yp["label"], yp["weight"] = 0, float(sanity)
            yv = np.repeat(np.asarray(ys_v, np.float32)[:, None, None], T, axis=1)
            w0 = wsnap() if diag else None
            cnt.train({inp_t: np.stack(xs)}, {pol_t: yp, val_t: yv}, num_epochs=1, shuffle=True,
                      metrics={pol_t: NoMetric(), val_t: NoMetric()}, callbacks=[])
            if diag:
                w1 = wsnap()
                dw = [np.abs(b - a).mean() / (np.abs(a).mean() + 1e-12) for a, b in zip(w0, w1)]
                print(f"[diag] round {rnd} |adv| {np.abs(adv).mean():.3g} rel |dW| per trainable conn: median "
                      f"{np.median(dw):.2e} max {np.max(dw):.2e} ({len(dw)} conns)  return mean {np.mean(ys_v):.3g}",
                      flush=True)
            rnd += 1
            if rnd % 10 == 0:
                f.flush()
                print(f"[ep] round {rnd} games {games} moves {n} adv-weighted, {time.time() - t0:.0f}s", flush=True)
    f.close()


if __name__ == "__main__":
    main()
