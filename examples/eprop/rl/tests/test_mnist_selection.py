"""MNISTSelectionEnv without the download: a stub dataset replaces load_mnist."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the rl package
from rl.envs import mnist_selection  # noqa: E402
from rl.envs.mnist_selection import MNISTSelectionEnv  # noqa: E402


@pytest.fixture(autouse=True)
def stub_mnist(monkeypatch):
    """Digit d's images are 28 x 28 squares of brightness 25 d (and one bright pixel at row d), 5 per digit."""
    labels = np.repeat(np.arange(10), 5)
    images = np.zeros((len(labels), 28, 28), np.uint8)
    for k, d in enumerate(labels):
        images[k, 4:24, 4:24] = 25 * d
        images[k, d, 0] = 255
    monkeypatch.setattr(mnist_selection, "load_mnist", lambda train=True: (images, labels))


def run_to_decision(env):
    """Steps through the wait of one move with action 1 (skip); returns the digit that will be judged."""
    while env.wait_count > 0:
        env.step(1)
    return env.digit


def test_commit_rewards_targets_and_skip_moves_on():
    env = MNISTSelectionEnv(0, (20, 20, 3), n_candidates=50, targets=[3], digits=[3, 7], seed=1)
    env.reset()
    seen = set()
    for _ in range(40):
        d = run_to_decision(env)
        seen.add(d)
        _, r, done = env.step(1)                       # skip
        assert r == 0.0 and not done
    assert seen == {3, 7}
    d = run_to_decision(env)
    _, r, done = env.step(0)                           # commit
    assert done and r == (1.0 if d == 3 else -1.0)
    assert len(env.snake) == (2 if d == 3 else 1)


def test_frame_is_the_resized_digit_in_every_channel():
    env = MNISTSelectionEnv(0, (14, 14, 3), targets=[9], seed=0)
    obs = env.reset()
    assert obs.shape == (14, 14, 3) and obs.min() >= 0 and obs.max() <= 1
    np.testing.assert_allclose(obs[:, :, 0], obs[:, :, 2])
    centre = obs[7, 7, 0]
    np.testing.assert_allclose(centre, 25 * env.digit / 255.0, atol=1e-6)
    one = MNISTSelectionEnv(0, (14, 14, 3), targets=[9], seed=0, channels=1).reset()
    assert one[:, :, 0].max() == 0 and one[:, :, 2].max() == 0 and one[:, :, 1].max() > 0


def test_p_good_sets_the_target_share_and_n_per_class_limits_exemplars():
    env = MNISTSelectionEnv(0, (10, 10, 1), targets=[0, 2], p_good=0.25, n_per_class=2, seed=3)
    env.reset()
    goods = []
    for _ in range(4000):
        env._draw()
        goods.append(env.good)
    assert abs(np.mean(goods) - 0.25) < 0.03
    assert all(len(v) == 2 for v in env.index_by_digit.values())


def test_switch_changes_targets_and_bad_sets_are_refused():
    env = MNISTSelectionEnv(0, (10, 10, 1), n_candidates=1000, targets=[1], targets_after=[[2]], digits=[1, 2, 5],
                            switch_moves=10, seed=0)
    env.reset()
    for _ in range(10):
        run_to_decision(env)
        env.step(1)
    assert env.required == [2] and env.switches == 1
    with pytest.raises(ValueError):
        MNISTSelectionEnv(0, (10, 10, 1), targets=[4], digits=[1, 2])          # target not among the digits
    with pytest.raises(ValueError):
        MNISTSelectionEnv(0, (10, 10, 1), targets=[1, 2], digits=[1, 2])       # no non-target left


def test_make_env_builds_it_from_the_selection_source():
    from rl import envs
    hp = {k: None for k in ("selection", "reach", "arm", "memory", "cued_foraging", "replay", "switch", "seed")}
    hp["selection"] = {"source": "mnist", "targets": [5], "seed": 0}
    env = envs.make_env(hp, 30, (20, 20, 3), {}, game=object())
    assert isinstance(env, MNISTSelectionEnv) and env.required == [5]
