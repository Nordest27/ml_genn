"""DelayedCueEnv grow_delay: the delay grows by one after each segment at or above the threshold, up to max."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rl.envs.delayed_cue import DelayedCueEnv


def _run(env, n_trials, oracle):
    done_trials = 0
    while done_trials < n_trials:
        if env.done:
            env.reset()
        a = (env.cue + env.shift) % env.k if (oracle and env.go) else 1 - (env.cue % 2)
        _, r, _ = env.step(a)
        if r != 0:
            done_trials += 1


def test_grows_with_a_perfect_agent_until_max():
    env = DelayedCueEnv(0, (4, 4, 3), delay=2, segment_trials=10, grow_delay={"threshold": 0.75, "max": 5, "window": 10})
    _run(env, 100, oracle=True)
    assert env.delay == 5
    assert [d for _, d in env.delay_log] == [3, 4, 5]
    assert [t for t, _ in env.delay_log] == [10, 20, 30]


def test_no_growth_when_always_wrong():
    env = DelayedCueEnv(0, (4, 4, 3), delay=2, segment_trials=10, grow_delay={"threshold": 0.75, "max": 5, "window": 10})
    _run(env, 50, oracle=False)
    assert env.delay == 2 and env.delay_log == []


def test_new_trials_use_the_grown_delay():
    env = DelayedCueEnv(0, (4, 4, 3), delay=1, segment_trials=5, grow_delay={"threshold": 0.5, "max": 3, "window": 5})
    _run(env, 5, oracle=True)
    assert env.delay == 2 and env.trial_delay == 2 and env.phase == 0


def test_guards():
    with pytest.raises(ValueError):
        DelayedCueEnv(0, (4, 4, 3), delay=2, random_delay=(1, 3), grow_delay={"max": 5})
    with pytest.raises(ValueError):
        DelayedCueEnv(0, (4, 4, 3), delay=8, grow_delay={"max": 5})
    with pytest.raises(ValueError):
        DelayedCueEnv(0, (4, 4, 3), delay=2, grow_delay={"maximum": 5})


def test_window_must_fill_at_each_delay():
    # window 30 with 10-trial segments: a perfect agent grows every 30 trials, not every segment
    env = DelayedCueEnv(0, (4, 4, 3), delay=2, segment_trials=10, grow_delay={"threshold": 0.75, "max": 5, "window": 30})
    _run(env, 100, oracle=True)
    assert [t for t, _ in env.delay_log] == [30, 60, 90]


def test_cue_reward_ignores_the_action():
    env = DelayedCueEnv(0, (4, 4, 3), delay=2, segment_trials=10, cue_reward=[1.0, -1.0], seed=0)
    got = {0: set(), 1: set()}
    for i in range(400):
        if env.done:
            env.reset()
        cue = env.cue
        _, r, _ = env.step(i % 2)                      # actions alternate: irrelevant to the outcome
        if r != 0:
            got[cue].add(r)
    assert got == {0: {1.0}, 1: {-1.0}}


def test_cue_reward_shuffle_is_independent_of_the_cue():
    env = DelayedCueEnv(0, (4, 4, 3), delay=1, segment_trials=10, cue_reward=[1.0, -1.0], cue_reward_shuffle=True, seed=1)
    got = {0: [], 1: []}
    for i in range(3000):
        if env.done:
            env.reset()
        cue = env.cue
        _, r, _ = env.step(0)
        if r != 0:
            got[cue].append(r)
    assert set(got[0]) == {1.0, -1.0} and set(got[1]) == {1.0, -1.0}
    assert abs(np.mean(got[0])) < 0.15 and abs(np.mean(got[1])) < 0.15
