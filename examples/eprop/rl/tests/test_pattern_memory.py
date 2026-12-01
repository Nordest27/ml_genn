"""PatternMemoryEnv: look-alike patterns, the relevant one revealed only by reward, yes / no at the go move."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the rl package
from rl.envs.pattern_memory import PatternMemoryEnv  # noqa: E402


def run_trial(env, answer):
    frames = [env.obs]
    while not env.go:
        frames.append(env.step(0)[0])
    present = env.target_present
    return frames, present, env.step(answer)[1]


def test_items_answer_and_statistics():
    env = PatternMemoryEnv(0, (20, 20, 3), n_patterns=8, density=0.3, items=2, delay=4, seed=0, segment_trials=10 ** 6)
    env.reset()
    assert env.patterns.shape == (8, 20, 20, 2)
    dens = env.patterns.mean((1, 2, 3))
    assert dens.min() > 0.25 and dens.max() < 0.35                      # look-alike statistics
    n_present, right = 0, 0
    for _ in range(400):
        shown = list(env.shown)
        frames, present, r = run_trial(env, 1 if env.target_present else 0)
        assert r == 1.0
        assert (0 in shown) == present
        np.testing.assert_array_equal(frames[0][:, :, 1:3], env.patterns[shown[0]])   # item 1 at move 0
        np.testing.assert_array_equal(frames[2][:, :, 1:3], env.patterns[shown[1]])   # item 2 at move 2
        assert frames[1].max() == 0.0 and frames[3].max() == 0.0 and frames[4].max() == 0.0
        assert np.allclose(frames[5][:, :, 0], env.go_level)                          # go at move delay + 1
        n_present += present
    assert 160 < n_present < 240                                       # p_target 0.5


def test_wrong_answer_and_factory():
    env = PatternMemoryEnv(0, (8, 8, 3), seed=1)
    env.reset()
    _, present, r = run_trial(env, 0 if env.target_present else 1)
    assert r == -1.0
    from rl import envs
    from rl.config import apply_env
    hp = {k: None for k in ("selection", "sequence", "delayed_cue", "pattern_memory", "reach", "arm", "memory",
                            "cued_foraging", "replay", "switch", "seed")}
    hp2 = apply_env({**hp, "env": {"type": "pattern_memory", "n_patterns": 6}})
    assert hp2["pattern_memory"] == {"n_patterns": 6} and envs.num_actions(hp2) == 2
    assert isinstance(envs.make_env(hp2, 30, (20, 20, 3), {}, game=object()), PatternMemoryEnv)
