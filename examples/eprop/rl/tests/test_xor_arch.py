"""Two-depth memory stack [M1, L1, M2] (2026-12-06): LayerSpec.to_skip (layer k -> layer k + 2) and the delayed-cue
XOR variant (xor)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rl.agent import network as SN  # noqa: E402
from rl.envs.delayed_cue import DelayedCueEnv  # noqa: E402
from ml_genn.compilers.eprop_compiler import default_params  # noqa: E402

HP = dict(hid_e=6, hid_i=4, fan_in=50, ei_layers=3, explicit_feedback=True, node_sigma=1e-2, toroidal="exact")


def _build(layers):
    return SN.build_network(SN.spec_from_hparams({**HP, "network": {"layers": layers}}, (20, 20, 3), 2), default_params)


def _edges(b):
    out = set()
    for c in b.network.connections:
        if any(getattr(c, f, False) for f in ("is_feedback", "is_relay", "is_credit", "is_reward", "is_signal")):
            continue
        out.add((b.labels.get(c.source(), "?"), b.labels.get(c.target(), "?")))
    return out


def test_skip_off_by_default():
    e = _edges(_build([{}, {}, {}]))
    assert ("L1_E", "L3_E") not in e and ("L1_E", "L2_E") in e and ("L2_E", "L3_E") in e


def test_skip_m1_to_m2():
    e = _edges(_build([{"to_skip": {"mean_scale": 1.0}}, {}, {}]))
    assert ("L1_E", "L3_E") in e and ("L1_E", "L3_I") in e
    # from I exactly when the forward projection is (feedforward inhibition), with its settings
    assert (("L1_I", "L3_E") in e) == (("L1_I", "L2_E") in e)
    spec = SN.spec_from_hparams({**HP, "network": {"layers": [{"to_skip": {"mean_scale": 1.0},
                                                               "to_next_i": {"mean_scale": 0.25}}, {}, {}]}},
                                (20, 20, 3), 2)
    assert spec.layers[0].to_skip.mean_scale == 1.0 and spec.layers[0].to_next_i.mean_scale == 0.25


def test_skip_needs_a_target():
    with pytest.raises(ValueError, match="to_skip"):
        _build([{}, {}, {"to_skip": {"mean_scale": 1.0}}])


def test_xor_reward_and_display():
    e = DelayedCueEnv(0, (4, 4, 3), delay=3, xor=True, seed=3)
    rng = np.random.default_rng(0)
    seen = 0
    for _ in range(600):
        a, A, B, ph = int(rng.integers(2)), e.cue, e.cue2, e.phase
        if ph == 0:     # both cues together, each on its own channel over the full field; a 0 shows nothing
            assert np.all(e.obs[..., 1] == A) and np.all(e.obs[..., 2] == B)
        else:
            assert e.obs[..., 1:].max() == 0.0
        o, r, d = e.step(a)
        if r != 0:
            assert (r > 0) == (a == (A ^ B))
            seen += 1
        if d:
            e.reset()
    assert seen > 50
    assert e.probe_variables()[6] in (0, 1)


def test_xor_guards():
    with pytest.raises(ValueError):
        DelayedCueEnv(0, (4, 4, 3), k=3, delay=4, xor=True)
    with pytest.raises(ValueError):
        DelayedCueEnv(0, (4, 4, 3), delay=4, xor=True, cue_reward=[1.0, -1.0])
