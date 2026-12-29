"""The device arm (rl/envs/arm_gpu.py) against the host ArmEnv: the same actions and targets give the same trajectory,
rewards, reaches, timeouts, curriculum level, time limits and rendered view (CPU backend, float32)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # the rl package

CFG = {"joint_speed": 0.02, "continuous": True, "episode_per_target": False, "curriculum": {}, "target_steps": 300,
       "reward_mode": "reach", "kinematics": "arm", "view": "hand", "seed": 0,
       "target_time": {"slack": 6.0, "slack_hard": 4.0, "min_steps": 40}}
SHAPE, RATE = (20, 20, 3), 0.7


def host_run(cfg, n, seed=1):
    """ArmEnv driven by a noisy controller toward the target pose; returns its per-step record and the targets it drew."""
    from rl.envs.arm import ArmEnv
    env = ArmEnv(30, SHAPE, **cfg)
    env.reset()
    rng = np.random.default_rng(seed)
    acts, rows, targets, obs = [], [], [], []
    last_target = env.target.copy()
    for k in range(n):
        a = np.clip(4.0 * env.pose_error() + 0.6 * rng.standard_normal(env.n_joints), -1, 1)
        if (k // 400) % 3 == 2:             # stretches of standing still: targets also time out
            a = np.zeros(env.n_joints)
        _, r, _ = env.step(a)
        if not np.array_equal(env.target, last_target):
            targets.append(env.target.copy()); last_target = env.target.copy()
        acts.append(a)
        rows.append((env.theta[0], env.theta[1], env.target[0], env.target[1], r, env.level, env._tlimit,
                     env.reaches, env.timeouts, env.theta[2] if env.n_joints == 3 else 0.0))
        obs.append(env._obs.copy())
        env.done = False                    # a segment end only stops the host loop; the arm carries on
    return np.array(acts), np.array(rows), np.array(targets), np.array(obs)


def device_run(cfg, acts, targets, n, trail=0.0):
    from pygenn import GeNNModel, create_neuron_model
    from rl.envs.arm_gpu import DeviceArm
    arm = DeviceArm(cfg, {"decoder": "joints"}, 30, SHAPE, RATE, 1.0, input_pop="inp", debug=True)
    model = GeNNModel("float", "t_arm_device", backend="single_threaded_cpu")
    inp_model = create_neuron_model("dev_input", vars=[("Rate", "scalar")],
                                    sim_code="Rate = Isyn;" if not trail else f"Rate = fmax(Isyn, {trail!r} * Rate);")
    inp = model.add_neuron_population("Input", int(np.prod(SHAPE)), inp_model, {}, {"Rate": 0.0})
    arm.install(model, {"inp": inp})
    arm.set_debug_sequences(np.vstack([acts, np.zeros((1, acts.shape[1]))]), np.vstack([targets, np.zeros((1, 2))]))
    model.build()
    model.load()
    names = ("Th0", "Th1", "Tx", "Ty", "LastReward", "Lvl", "TLimit")
    rows, rates, reaches, timeouts = [], [], 0.0, 0.0
    names_x = ("SegReaches", "SegTimeouts", "Th2")
    for k in range(n + 1):
        model.step_time()
        if k < n:
            v = arm.read(names + names_x)
            rows.append([v[x] for x in names] + [v[x] for x in names_x])
        inp.vars["Rate"].pull_from_device()
        rates.append(np.asarray(inp.vars["Rate"].view).copy())
    return np.array(rows), np.array(rates)


@pytest.mark.parametrize("mode,curriculum,latency", [("reach", {}, 0.0), ("progress", {}, 0.0),
                                                     ("reach", {"knee": 0.75, "radius1": 0.01, "slack1": 1.0,
                                                                "min_steps1": 0, "start": 0.6, "up": 0.02,
                                                                "down": 0.01}, 0.0),
                                                     ("reach", {"knee": 0.75, "radius1": 0.01, "slack1": 1.0,
                                                                "min_steps1": 0, "start": 0.6, "up": 0.02,
                                                                "down": 0.01}, 7.0)])
def test_device_arm_matches_host(mode, curriculum, latency):
    cfg = {**CFG, "reward_mode": mode, "curriculum": curriculum, "latency_steps": latency}
    n = 3000
    acts, host, targets, obs = host_run(cfg, n)
    assert host[-1, 7] > 10 and host[-1, 8] > 0          # the test covers reaches and timeouts
    dev, rates = device_run(cfg, acts, targets, n)
    np.testing.assert_allclose(dev[:, 0], host[:, 0], atol=2e-3)       # theta0 (float32 over 3000 steps)
    np.testing.assert_allclose(dev[:, 1], host[:, 1], atol=2e-3)       # theta1
    np.testing.assert_allclose(dev[:, 2:4], host[:, 2:4], atol=1e-5)   # targets
    np.testing.assert_allclose(dev[:, 4], host[:, 4], atol=1e-5)       # reward per step
    np.testing.assert_allclose(dev[:, 5], host[:, 5], atol=1e-4)       # curriculum level
    assert np.mean(np.abs(dev[:, 6] - host[:, 6]) <= 1) > 0.99          # time limits (ceil of a float32 sum)
    assert dev[-1, 7] == host[-1, 7] and dev[-1, 8] == host[-1, 8]      # reaches, timeouts
    if latency:                                                         # the latency room is in every limit
        _, lim0, _, _ = host_run({**cfg, "latency_steps": 0.0}, 200)
        first = np.argmax(np.any(host[1:200, 2:4] != host[0, 2:4], 1)) or 200      # the first target only
        assert np.all(host[:first, 6] - lim0[:first, 6] >= latency - 1)
    # the view: the device rate at step k + 1 is drawn from the arm at step k (one synaptic step)
    view = rates[1:].reshape(n, *SHAPE) / RATE
    assert np.max(np.abs(view - obs)) < 5e-3


WRIST = {"l1": 0.3, "l2": 0.3, "l3": 0.3}


@pytest.mark.parametrize("extra", [{}, {"view": "hand_image"}, {"latency_steps": 8.0, "dwell_steps": 10},
                                   {"momentum": 0.9}, {"momentum": 0.95, "l3": 0.0, "l1": 0.45, "l2": 0.45}])
def test_device_wrist_arm_matches_host(extra):
    """The three-link arm (l3 > 0: shoulder, elbow, wrist, equal links) on the device against the host: the
    same trajectory (three joints), targets, rewards, reaches, timeouts, level, time limits (three-link inverse
    kinematics grid) and rendered view (the wrist drawn with the elbow)."""
    cur = {"knee": 0.75, "radius1": 0.01, "slack1": 1.0, "min_steps1": 0, "start": 0.5, "up": 0.02, "down": 0.01}
    cfg = {**CFG, **WRIST, "curriculum": cur, **extra}
    n = 2500
    acts, host, targets, obs = host_run(cfg, n)
    assert acts.shape[1] == (3 if cfg["l3"] > 0 else 2) and host[-1, 7] > 5 and host[-1, 8] > 0
    dev, rates = device_run(cfg, acts, targets, n)
    np.testing.assert_allclose(dev[:, 0:2], host[:, 0:2], atol=2e-3)
    np.testing.assert_allclose(dev[:, 9], host[:, 9], atol=2e-3)       # theta2 (the wrist)
    np.testing.assert_allclose(dev[:, 2:4], host[:, 2:4], atol=1e-5)
    np.testing.assert_allclose(dev[:, 4], host[:, 4], atol=1e-5)
    np.testing.assert_allclose(dev[:, 5], host[:, 5], atol=1e-4)
    assert np.mean(np.abs(dev[:, 6] - host[:, 6]) <= 1) > 0.99
    assert dev[-1, 7] == host[-1, 7] and dev[-1, 8] == host[-1, 8]
    view = rates[1:].reshape(n, *SHAPE) / RATE
    assert np.max(np.abs(view - obs)) < 5e-3


def test_device_beta_surrogate():
    """joints_dist "beta" on the device: the score matches motor.joint_beta's formula (scipy digamma) for the drawn
    sample and the pools' traces, reaches the policy head's PGIn one step later, and has zero mean."""
    from scipy.special import digamma
    from pygenn import GeNNModel, create_neuron_model
    from rl.envs.arm_gpu import DeviceArm
    scale, bmax, decay = 50.0, 50.0, 0.9
    hl = {"decoder": "joints", "joints_dist": "beta", "beta_scale": scale, "beta_max": bmax, "joints_decay": decay}
    arm = DeviceArm(CFG, hl, 30, SHAPE, RATE, 1.0, pools=np.arange(4), motor_pop="m", input_pop="inp",
                    policy_pop="pol")
    model = GeNNModel("float", "t_arm_beta", backend="single_threaded_cpu")
    model.seed = 3
    inp_model = create_neuron_model("dev_input2", vars=[("Rate", "scalar")], sim_code="Rate = Isyn;")
    src_model = create_neuron_model("pool_src", params=["p0", "p1", "p2", "p3"],
                                    threshold_condition_code="gennrand_uniform() < ((id == 0) ? p0 : ((id == 1) ? p1 "
                                                             ": ((id == 2) ? p2 : p3)))")
    pol_model = create_neuron_model("pol_sink", vars=[("PG", "scalar")], sim_code="PG = PGIn;",
                                    additional_input_vars=[("PGIn", "scalar", 0.0)])
    inp = model.add_neuron_population("Input", int(np.prod(SHAPE)), inp_model, {}, {"Rate": 0.0})
    src = model.add_neuron_population("Src", 4, src_model, {"p0": 0.05, "p1": 0.02, "p2": 1.0, "p3": 0.01}, {})
    pol = model.add_neuron_population("Pol", 4, pol_model, {}, {"PG": 0.0})
    arm.install(model, {"inp": inp, "m": src, "pol": pol})
    model.build()
    model.load()
    names = ("Tr0", "Tr1", "Tr2", "Tr3", "Bx0", "Bx1", "PG0", "PG1", "PG2", "PG3")
    rows, recv = [], []
    for _ in range(4000):
        model.step_time()
        v = arm.read(names)
        rows.append([v[x] for x in names])
        pol.vars["PG"].pull_from_device()
        recv.append(np.asarray(pol.vars["PG"].view).copy())
    rows, recv = np.array(rows), np.array(recv)
    tr, x, pg = rows[:, :4], rows[:, 4:6], rows[:, 6:]
    raw = 1.0 + scale * np.maximum(tr, 0.0)
    ab = np.minimum(raw, bmax)
    want = np.empty_like(pg)
    for j in range(2):
        a, b = ab[:, 2 * j].astype(np.float64), ab[:, 2 * j + 1].astype(np.float64)
        com = digamma(a + b)
        want[:, 2 * j] = -scale * (np.log(x[:, j]) - digamma(a) + com) * (raw[:, 2 * j] <= bmax)
        want[:, 2 * j + 1] = -scale * (np.log1p(-x[:, j]) - digamma(b) + com) * (raw[:, 2 * j + 1] <= bmax)
    np.testing.assert_allclose(pg, want, rtol=2e-3, atol=2e-3 * scale)
    np.testing.assert_allclose(recv[1:], pg[:-1], rtol=1e-6, atol=1e-6)          # PGIn: the previous step's score
    assert np.all((x > 0) & (x < 1)) and np.std(x[:, 1]) > 0.01
    assert (ab[:, 2] >= bmax).mean() > 0.5        # pool 2 fires every step: its alpha reaches the cap, its score is 0 there
    for k in (0, 1, 3):
        live = pg[raw[:, k] <= bmax, k]
        assert abs(live.mean()) < 5 * live.std() / np.sqrt(len(live) / 50)     # zero-mean score (traces correlate)


def test_device_network_surrogate():
    """joints_dist "network": the action is the deterministic decode of the actual pool traces; the score is
    -(om - mu) / V x dmu/dTrS (mu the decode of the smoothed traces, V the running residual variance), it reaches the
    policy head's PGIn one step later, and it has zero mean (the realised action minus its expectation)."""
    from pygenn import GeNNModel, create_neuron_model
    from rl.envs.arm_gpu import DeviceArm
    gain, decay, ds, dv = 3.0, 0.97, 0.99, 0.999
    hl = {"decoder": "joints", "joints_dist": "network", "gain": gain, "joints_decay": decay,
          "network_decay": ds, "network_var_decay": dv}
    arm = DeviceArm(CFG, hl, 30, SHAPE, RATE, 1.0, pools=np.arange(4), motor_pop="m", input_pop="inp",
                    policy_pop="pol")
    model = GeNNModel("float", "t_arm_net", backend="single_threaded_cpu")
    model.seed = 5
    inp_model = create_neuron_model("dev_input3", vars=[("Rate", "scalar")], sim_code="Rate = Isyn;")
    src_model = create_neuron_model("pool_src2", params=["p0", "p1", "p2", "p3"],
                                    threshold_condition_code="gennrand_uniform() < ((id == 0) ? p0 : ((id == 1) ? p1 "
                                                             ": ((id == 2) ? p2 : p3)))")
    pol_model = create_neuron_model("pol_sink2", vars=[("PG", "scalar")], sim_code="PG = PGIn;",
                                    additional_input_vars=[("PGIn", "scalar", 0.0)])
    inp = model.add_neuron_population("Input", int(np.prod(SHAPE)), inp_model, {}, {"Rate": 0.0})
    src = model.add_neuron_population("Src", 4, src_model, {"p0": 0.3, "p1": 0.2, "p2": 0.25, "p3": 0.25}, {})
    pol = model.add_neuron_population("Pol", 4, pol_model, {}, {"PG": 0.0})
    arm.install(model, {"inp": inp, "m": src, "pol": pol})
    model.build()
    model.load()
    names = ("Tr0", "Tr1", "Tr2", "Tr3", "TrS0", "TrS1", "TrS2", "TrS3", "Vr0", "Vr1", "PG0", "PG1", "PG2", "PG3")
    rows, recv = [], []
    for _ in range(4000):
        model.step_time()
        v = arm.read(names)
        rows.append([v[x] for x in names])
        pol.vars["PG"].pull_from_device()
        recv.append(np.asarray(pol.vars["PG"].view).copy())
    rows, recv = np.array(rows, np.float64), np.array(recv)
    tr, trs, vr, pg = rows[:, :4], rows[:, 4:8], rows[:, 8:10], rows[:, 10:]
    want = np.zeros_like(pg)
    for j, (f, e) in enumerate(((0, 1), (2, 3))):
        q, sq = tr[:, f] + tr[:, e], trs[:, f] + trs[:, e]
        om = np.clip(gain * (tr[:, f] - tr[:, e]) / np.where(q > 0, q, 1), -1, 1) * (q > 0)
        mraw = gain * (trs[:, f] - trs[:, e]) / np.where(sq > 0, sq, 1) * (sq > 0)
        z = (om - np.clip(mraw, -1, 1)) / (vr[:, j] + 1e-6)
        free = (sq > 0) & (np.abs(mraw) < 1)
        want[:, f] = np.where(free, -z * gain * 2 * trs[:, e] / np.where(sq > 0, sq * sq, 1), 0.0)
        want[:, e] = np.where(free, z * gain * 2 * trs[:, f] / np.where(sq > 0, sq * sq, 1), 0.0)
    np.testing.assert_allclose(pg, want, rtol=2e-3, atol=1e-3 * np.abs(want).max())
    np.testing.assert_allclose(recv[1:], pg[:-1], rtol=1e-6, atol=1e-6)        # PGIn: the previous step's score
    late = pg[1000:]
    assert np.all(np.abs(late).std(0) > 0)                                       # the score fluctuates
    for k in range(4):
        assert abs(late[:, k].mean()) < 0.2 * late[:, k].std()                   # ~zero mean (traces correlate)


def test_device_beta_net_surrogate():
    """joints_dist "beta_net": the Beta score of the network's own realised fraction x = Tr_f / (Tr_f + Tr_e) under
    alpha, beta from the smoothed traces (scipy digamma), delivered to PGIn one step later; no sampling (Bx = x)."""
    from scipy.special import digamma
    from pygenn import GeNNModel, create_neuron_model
    from rl.envs.arm_gpu import DeviceArm
    scale, bmax, ds = 30.0, 50.0, 0.99
    hl = {"decoder": "joints", "joints_dist": "beta_net", "beta_scale": scale, "beta_max": bmax, "gain": 2.0,
          "joints_decay": 0.97, "network_decay": ds}
    arm = DeviceArm(CFG, hl, 30, SHAPE, RATE, 1.0, pools=np.arange(4), motor_pop="m", input_pop="inp",
                    policy_pop="pol")
    model = GeNNModel("float", "t_arm_betanet", backend="single_threaded_cpu")
    model.seed = 7
    inp_model = create_neuron_model("dev_input4", vars=[("Rate", "scalar")], sim_code="Rate = Isyn;")
    src_model = create_neuron_model("pool_src3", params=["p0", "p1", "p2", "p3"],
                                    threshold_condition_code="gennrand_uniform() < ((id == 0) ? p0 : ((id == 1) ? p1 "
                                                             ": ((id == 2) ? p2 : p3)))")
    pol_model = create_neuron_model("pol_sink3", vars=[("PG", "scalar")], sim_code="PG = PGIn;",
                                    additional_input_vars=[("PGIn", "scalar", 0.0)])
    inp = model.add_neuron_population("Input", int(np.prod(SHAPE)), inp_model, {}, {"Rate": 0.0})
    src = model.add_neuron_population("Src", 4, src_model, {"p0": 0.3, "p1": 0.2, "p2": 0.25, "p3": 0.25}, {})
    pol = model.add_neuron_population("Pol", 4, pol_model, {}, {"PG": 0.0})
    arm.install(model, {"inp": inp, "m": src, "pol": pol})
    model.build()
    model.load()
    names = ("Tr0", "Tr1", "Tr2", "Tr3", "TrS0", "TrS1", "TrS2", "TrS3", "Bx0", "Bx1", "PG0", "PG1", "PG2", "PG3")
    rows, recv = [], []
    for _ in range(3000):
        model.step_time()
        v = arm.read(names)
        rows.append([v[x] for x in names])
        pol.vars["PG"].pull_from_device()
        recv.append(np.asarray(pol.vars["PG"].view).copy())
    rows, recv = np.array(rows, np.float64), np.array(recv)
    tr, trs, bx, pg = rows[:, :4], rows[:, 4:8], rows[:, 8:10], rows[:, 10:]
    want = np.zeros_like(pg)
    for j, (f, e) in enumerate(((0, 1), (2, 3))):
        q = tr[:, f] + tr[:, e]
        x = np.clip(tr[:, f] / np.where(q > 0, q, 1), 1e-6, 1 - 1e-6)
        np.testing.assert_allclose(bx[q > 0, j], x[q > 0], rtol=1e-4, atol=1e-6)      # x is the network's, not sampled
        ra, rb = 1 + scale * np.maximum(trs[:, f], 0), 1 + scale * np.maximum(trs[:, e], 0)
        a, b = np.minimum(ra, bmax), np.minimum(rb, bmax)
        com = digamma(a + b)
        want[:, f] = -scale * (np.log(x) - digamma(a) + com) * (ra <= bmax)
        want[:, e] = -scale * (np.log1p(-x) - digamma(b) + com) * (rb <= bmax)
    ok = (tr[:, :2].sum(1) > 0) & (tr[:, 2:].sum(1) > 0)
    np.testing.assert_allclose(pg[ok], want[ok], rtol=3e-3, atol=3e-3 * scale)
    np.testing.assert_allclose(recv[1:], pg[:-1], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("extra", [{"view": "hand_image"}, {"dwell_steps": 10},
                                   {"view": "hand_image", "dwell_steps": 10, "trail_decay": 0.99}])
def test_device_image_dwell_trail_match_host(extra):
    """view hand_image, dwell_steps and the input trail on the device: the same trajectory, reaches, time limits
    and rendered input as the host ArmEnv."""
    cur = {"knee": 0.75, "radius1": 0.01, "slack1": 1.0, "min_steps1": 0, "start": 0.3, "up": 0.02, "down": 0.01}
    cfg = {**CFG, "curriculum": cur, **extra}
    n = 3000
    acts, host, targets, obs = host_run(cfg, n)
    assert host[-1, 7] > 5 and host[-1, 8] > 0
    dev, rates = device_run(cfg, acts, targets, n, trail=float(extra.get("trail_decay", 0.0)))
    np.testing.assert_allclose(dev[:, 0:2], host[:, 0:2], atol=2e-3)
    np.testing.assert_allclose(dev[:, 4], host[:, 4], atol=1e-5)
    assert np.mean(np.abs(dev[:, 6] - host[:, 6]) <= 1) > 0.99
    assert dev[-1, 7] == host[-1, 7] and dev[-1, 8] == host[-1, 8]
    view = rates[1:].reshape(n, *SHAPE) / RATE
    if extra.get("trail_decay"):     # the device trail starts one step later (its frames lag by one synaptic step)
        view, obs = view[50:], obs[50:]
    assert np.max(np.abs(view - obs)) < 5e-3


def test_device_soft_normaliser_matches_host_decoder():
    """headless joints_soft: the device decoder is gain * (Tr_f - Tr_e) / (Tr_f + Tr_e + soft), clipped, the same as
    motor.joint_velocities on the same traces; a large soft shrinks the commands of sparse pools."""
    from pygenn import GeNNModel, create_neuron_model
    from rl.agent import motor
    from rl.envs.arm_gpu import DeviceArm
    gain, decay, soft = 2.4, 0.914, 0.05
    hl = {"decoder": "joints", "gain": gain, "joints_decay": decay, "joints_soft": soft}
    arm = DeviceArm(CFG, hl, 30, SHAPE, RATE, 1.0, pools=np.arange(4), motor_pop="m", input_pop="inp")
    model = GeNNModel("float", "t_arm_soft", backend="single_threaded_cpu")
    model.seed = 3
    inp_model = create_neuron_model("dev_input_s", vars=[("Rate", "scalar")], sim_code="Rate = Isyn;")
    src_model = create_neuron_model("pool_src_s", params=["p0", "p1", "p2", "p3"],
                                    threshold_condition_code="gennrand_uniform() < ((id == 0) ? p0 : ((id == 1) ? p1 "
                                                             ": ((id == 2) ? p2 : p3)))")
    inp = model.add_neuron_population("Input", int(np.prod(SHAPE)), inp_model, {}, {"Rate": 0.0})
    src = model.add_neuron_population("Src", 4, src_model, {"p0": 0.05, "p1": 0.02, "p2": 0.03, "p3": 0.03}, {})
    arm.install(model, {"inp": inp, "m": src})
    model.build()
    model.load()
    names = ("Tr0", "Tr1", "Tr2", "Tr3", "OmSum0", "OmSum1")
    rows = []
    for _ in range(3000):
        model.step_time()
        v = arm.read(names)
        rows.append([v[x] for x in names])
    rows = np.array(rows, np.float64)
    om = np.diff(np.vstack([np.zeros(6), rows])[:, 4:], axis=0)
    want = np.stack([motor.joint_velocities(t, gain, soft) for t in rows[:, :4]])
    np.testing.assert_allclose(om, want, rtol=2e-3, atol=2e-4)
    plain = np.stack([motor.joint_velocities(t, gain) for t in rows[:, :4]])
    assert np.abs(om).mean() < 0.85 * np.abs(plain).mean()       # the soft term shrinks the commands
