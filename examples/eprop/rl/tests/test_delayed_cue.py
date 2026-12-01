"""DelayedCueEnv (no GeNN): trial structure, judging only the go move, identical go frames, wiring."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the rl package
from rl.envs.delayed_cue import DelayedCueEnv  # noqa: E402


def moves(env, actions):
    """One decision per action (wait_inc 0); returns the (obs, reward) of each."""
    return [env.step(a)[:2] for a in actions]


def test_only_the_go_move_is_judged_after_the_delay():
    env = DelayedCueEnv(0, (4, 4, 3), delay=2, seed=0, segment_trials=1000)
    cue = env.cue
    assert env.obs[:, :, 1 + cue].min() == 1.0 and env.obs[:, :, 0].max() == 0.0     # the cue move
    out = moves(env, [1 - cue, 1 - cue])                    # cue move and first delay move: wrong actions, ignored
    assert [r for _, r in out] == [0.0, 0.0]
    assert env.obs[:, :, 1:].max() == 0.0 and env.obs[:, :, 0].max() == 0.0           # second delay move: blank
    out = moves(env, [1 - cue])                             # last delay move -> go next
    assert out[0][1] == 0.0 and env.go and env.obs[:, :, 0].min() == 1.0
    assert env.obs[:, :, 1:].max() == 0.0                   # the go frame does not show the cue
    _, r = moves(env, [cue])[0]
    assert r == 1.0 and env.corrects == 1 and env.trials == 1


def test_delay_zero_shares_the_cue_and_go_move():
    env = DelayedCueEnv(0, (4, 4, 3), delay=0, seed=1)
    assert env.go and env.obs[:, :, 0].min() == 1.0 and env.obs[:, :, 1 + env.cue].min() == 1.0
    cue = env.cue
    assert moves(env, [1 - cue])[0][1] == -1.0


def test_go_frames_identical_whatever_the_cue_and_random_delays_vary():
    frames = {}
    env = DelayedCueEnv(0, (4, 4, 3), delay=1, seed=3, segment_trials=10 ** 6)
    for _ in range(200):
        cue = env.cue
        while not env.go:
            env.step(0)
        frames.setdefault(cue, env.obs.copy())
        env.step(cue)
    np.testing.assert_array_equal(frames[0], frames[1])
    rd = DelayedCueEnv(0, (4, 4, 3), random_delay=(1, 4), seed=0, segment_trials=10 ** 6)
    seen = set()
    for _ in range(200):
        seen.add(rd.trial_delay)
        while not rd.go:
            rd.step(0)
        rd.step(0)
    assert seen == {1, 2, 3, 4}


def test_segments_and_wiring():
    env = DelayedCueEnv(0, (4, 4, 3), delay=0, segment_trials=2, seed=0)
    dones = [env.step(env.cue)[2] for _ in range(2)]
    assert dones == [False, True] and len(env.snake) == 3
    from rl import envs
    from rl.config import apply_env
    hp = {k: None for k in ("selection", "sequence", "delayed_cue", "reach", "arm", "memory", "cued_foraging",
                            "replay", "switch", "seed")}
    hp2 = apply_env({**hp, "env": {"type": "delayed_cue", "delay": 3}})
    assert envs.num_actions(hp2) == 2
    assert isinstance(envs.make_env(hp2, 30, (20, 20, 3), {}, game=object()), DelayedCueEnv)
    with pytest.raises(ValueError):
        DelayedCueEnv(0, (4, 4, 3), random_delay=(3, 1))


def test_reversal_swaps_the_mapping_every_n_trials():
    from rl.envs.delayed_cue import DelayedCueEnv
    env = DelayedCueEnv(0, (4, 4, 3), k=2, delay=0, reverse_every=3, segment_trials=1000, seed=0)
    env.reset()
    rewards = []
    for t in range(9):                      # always answer the cue itself: right before the 1st reversal, wrong after
        cue = env.cue
        rewards.append(env.step(cue)[1])
    assert rewards[:3] == [1.0] * 3 and rewards[3:6] == [-1.0] * 3 and rewards[6:9] == [1.0] * 3
    assert env.shift == 3


def test_go_level_scales_the_go_frame():
    from rl.envs.delayed_cue import DelayedCueEnv
    env = DelayedCueEnv(0, (4, 4, 3), k=2, delay=1, go_level=0.25, seed=0)
    env.reset()
    env.step(0)                                   # cue move -> delay move
    obs = env.step(0)[0]                          # delay move -> go move
    assert env.go and np.allclose(obs[:, :, 0], 0.25) and obs[:, :, 1:].max() == 0.0


def test_distractor_is_drawn_like_a_cue_and_the_first_cue_is_judged():
    from rl.envs.delayed_cue import DelayedCueEnv
    env = DelayedCueEnv(0, (4, 4, 3), k=2, delay=3, distractor_at=2, segment_trials=1000, seed=3)
    env.reset()
    seen_conflict = False
    for trial in range(40):
        target, frames = env.cue, [env.obs]
        for _ in range(4):
            frames.append(env.step(0)[0])                     # cue -> delay moves 1..3 -> go (actions ignored)
        assert env.go
        dist = env.distractor
        np.testing.assert_array_equal(frames[2][:, :, 1 + dist], 1.0)   # the distractor frame looks like a cue
        assert frames[1].max() == 0.0 and frames[3].max() == 0.0
        seen_conflict |= dist != target
        r = env.step(target)[1]                               # answering the first cue is right
        assert r == 1.0
    assert seen_conflict


def test_go_level_zero_leaves_the_go_frame_blank():
    env = DelayedCueEnv(0, (4, 4, 3), k=2, delay=1, go_level=0.0, seed=0)
    env.step(0)                         # cue -> delay
    env.step(0)                         # delay -> go
    assert env.go and env.obs.max() == 0.0
