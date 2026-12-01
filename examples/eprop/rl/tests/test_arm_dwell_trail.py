"""ArmEnv dwell_steps (a reach needs consecutive steps inside the radius) and trail_decay (fading input tail)."""
import numpy as np

from rl.envs.arm import ArmEnv


def _env(**kw):
    return ArmEnv(10, (15, 15, 3), view="hand", continuous=True, reward_mode="reach", joint_speed=0.02,
                  segment_steps=100000, target_steps=100000, seed=0, **kw)


def _toward(env):
    d = env.pose_error()
    m = np.max(np.abs(d))
    return np.zeros(2) if m < 1e-12 else d / max(m, env.joint_speed) * min(1.0, m / env.joint_speed)


def test_dwell_counts_consecutive_steps_inside():
    for dwell in (0, 10):
        env = _env(dwell_steps=dwell)
        env.reset()
        first_inside, reached_at = None, None
        for t in range(2000):
            _, r, _ = env.step(_toward(env))
            if first_inside is None and (env._inside >= 1 or env.reaches):
                first_inside = t
            if env.reaches:
                reached_at = t
                break
        assert reached_at is not None and r == 1.0
        assert reached_at - first_inside == max(1, dwell) - 1


def test_dwell_resets_when_leaving_and_adds_to_the_limit():
    a, b = _env(dwell_steps=0), _env(dwell_steps=7)
    a.reset(); b.reset()
    assert b._tlimit == a._tlimit + 7
    b._inside = 5
    b.target = b.hand() + np.array([0.5, 0.0])            # far away: the next step is outside
    b.step(np.zeros(2))
    assert b._inside == 0 and b.reaches == 0


def test_trail_is_max_of_now_and_decayed_past():
    plain, trail = _env(), _env(trail_decay=0.99)
    plain.reset(); trail.reset()
    act = np.array([0.0, 1.0])                            # the elbow: the scene moves in the hand frame
    for _ in range(200):
        prev = trail._obs.copy()
        o_plain, _, _ = plain.step(act)
        o_trail, _, _ = trail.step(act)
        assert np.allclose(o_trail, np.maximum(o_plain, 0.99 * prev))
    assert o_trail.sum() > o_plain.sum() * 1.1


def test_hand_image_view_mixes_channels_and_moves_with_the_scene():
    import pytest
    e = ArmEnv(10, (20, 20, 3), view="hand_image", continuous=True, reward_mode="reach", joint_speed=0.02, seed=0,
               segment_steps=100000, target_steps=100000)
    o = e.reset()
    assert o.shape == (20, 20, 3) and 0.0 <= o.min() and o.max() <= 1.0
    lit = o.max(axis=2) > 0.2
    assert lit.sum() > 10 and (o[lit] > 0.1).all(axis=1).mean() > 0.5     # objects show in every channel
    o2 = None
    for _ in range(30):
        o2, _, _ = e.step(np.array([0.0, 1.0]))
    assert np.abs(o2 - o).max() > 0.1
    with pytest.raises(ValueError):
        ArmEnv(10, (20, 20, 3), view="hand_image", kinematics="polar")
