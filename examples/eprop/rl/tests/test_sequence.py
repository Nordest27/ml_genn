"""SequenceEnv (no GeNN): the fixed infinite sequence, restarts on mistakes, the button colours, logging segments."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the rl package
from rl.envs.sequence import SequenceEnv, COLOURS  # noqa: E402


def decide(env, action):
    """Steps through the move's wait (action ignored there) and returns the decision's (obs, reward, done)."""
    while env.wait_count > 0:
        env.step(action)
    return env.step(action)


def test_correct_presses_advance_and_a_mistake_restarts():
    env = SequenceEnv(2, (12, 12, 3), k=3, sequence=[0, 2, 1, 1], segment_moves=1000)
    env.reset()
    for a in (0, 2, 1):
        _, r, _ = decide(env, a)
        assert r == 1.0
    assert env.pos == 3 and env.target == 1
    _, r, _ = decide(env, 0)                         # wrong: restart
    assert r == -1.0 and env.pos == 0 and env.target == 0
    for a in (0, 2, 1, 1, 0, 2):                     # the list repeats cyclically
        assert decide(env, a)[1] == 1.0
    assert env.best == 6 and len(env.snake) == 7


def test_endless_sequence_is_fixed_by_its_seed_and_no_repeat_holds():
    a = [SequenceEnv(0, (8, 8, 3), k=4, seq_seed=5).item(i) for i in range(50)]
    b = SequenceEnv(0, (8, 8, 3), k=4, seq_seed=5)
    assert a == [b.item(i) for i in range(50)]
    assert a != [SequenceEnv(0, (8, 8, 3), k=4, seq_seed=6).item(i) for i in range(50)]
    nr = SequenceEnv(0, (8, 8, 3), k=3, seq_seed=1, no_repeat=True)
    s = [nr.item(i) for i in range(200)]
    assert all(x != y for x, y in zip(s, s[1:])) and set(s) == {0, 1, 2}


def test_colours_green_for_the_correct_button_red_for_all_on_failure_then_grey():
    env = SequenceEnv(3, (16, 16, 3), k=2, sequence=[1, 0], feedback_steps=2)
    obs = env.reset()
    left, right = env.masks[0] > 0.99, env.masks[1] > 0.99
    np.testing.assert_allclose(obs[left].mean(0), COLOURS["idle"])
    obs, r, _ = decide(env, 1)                       # correct: right button green, left grey
    assert r == 1.0
    np.testing.assert_allclose(obs[right].mean(0), COLOURS["correct"])
    np.testing.assert_allclose(obs[left].mean(0), COLOURS["idle"])
    obs, _, _ = env.step(0); obs, _, _ = env.step(0)  # feedback_steps = 2: grey again
    np.testing.assert_allclose(obs[right].mean(0), COLOURS["idle"])
    obs, r, _ = decide(env, 1)                       # wrong (target 0): every button red
    assert r == -1.0
    np.testing.assert_allclose(obs[left].mean(0), COLOURS["fail"])
    np.testing.assert_allclose(obs[right].mean(0), COLOURS["fail"])


def test_segments_are_logging_boundaries_only():
    env = SequenceEnv(0, (8, 8, 3), k=2, sequence=[0, 1], segment_moves=3)
    env.reset()
    dones = [env.step(a)[2] for a in (0, 1, 0)]
    assert dones == [False, False, True] and env.pos == 3
    env.reset()                                      # carries on: position and streak kept
    assert env.pos == 3 and env.step(1)[1] == 1.0


def test_config_and_factory():
    from rl import envs
    from rl.config import apply_env
    hp = {k: None for k in ("selection", "sequence", "reach", "arm", "memory", "cued_foraging", "replay", "switch",
                            "seed")}
    hp2 = apply_env({**hp, "env": {"type": "sequence", "k": 3, "seq_seed": 2}})
    assert hp2["sequence"] == {"k": 3, "seq_seed": 2}
    assert envs.num_actions(hp2) == 3
    env = envs.make_env(hp2, 30, (20, 20, 3), {}, game=object())
    assert isinstance(env, SequenceEnv) and env.k == 3
    with pytest.raises(ValueError):
        SequenceEnv(0, (8, 8, 1), k=2)               # needs RGB


def test_counter_cue_shows_the_presses_since_the_last_mistake():
    env = SequenceEnv(0, (20, 20, 3), k=3, sequence=[0, 1, 2, 1], counter_cue=3)
    def cell(obs):
        on = np.flatnonzero(obs[0, :, 2] > 0.99)
        return on[0] // 5                                # 4 cells of 5 px
    assert cell(env.reset()) == 0
    for i, a in enumerate((0, 1, 2, 1, 0), start=1):
        obs = env.step(a)[0]
        assert cell(obs) == min(i, 3)                    # capped at N = 3
    obs = env.step(2)[0]                                 # target 1: mistake -> back to 0
    assert cell(obs) == 0


def test_signals_view_shows_only_good_or_bad_never_which_button():
    env = SequenceEnv(0, (6, 6, 3), k=3, sequence=[0, 1, 2], view="signals", feedback_steps=None)
    assert env.reset().max() == 0.0                       # nothing drawn while idle
    good_a = env.step(0)[0]                              # correct press of button 0
    good_b = env.step(1)[0]                              # correct press of button 1
    np.testing.assert_array_equal(good_a, good_b)        # identical: which button is not shown
    assert good_a[:, :, 1].min() == 1.0 and good_a[:, :, [0, 2]].max() == 0.0
    bad = env.step(0)[0]                                 # mistake (target 2)
    assert bad[:, :, 0].min() == 1.0 and bad[:, :, [1, 2]].max() == 0.0
