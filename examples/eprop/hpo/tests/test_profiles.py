"""hpo/profiles.py: depth profiles turned into per-layer settings."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import evolve  # noqa: E402
import profiles  # noqa: E402


def test_profile_ends_exactly_and_sigmoid_switches_at_mid():
    for shape in ("linear", "sigmoid"):
        assert profiles.profile(0.0, 2.0, 5.0, shape, 0.3, 8.0) == pytest.approx(2.0)
        assert profiles.profile(1.0, 2.0, 5.0, shape, 0.3, 8.0) == pytest.approx(5.0)
    assert profiles.profile(0.5, 0.0, 1.0, "linear") == pytest.approx(0.5)
    sharp = [profiles.profile(x, 0.0, 1.0, "sigmoid", 0.7, 60.0) for x in (0.0, 0.6, 0.8, 1.0)]
    assert sharp[1] < 0.01 and sharp[2] > 0.99                     # a sharp switch between x = 0.6 and 0.8
    vals = [profiles.profile(x / 10, 0.0, 1.0, "sigmoid", 0.4, 5.0) for x in range(11)]
    assert all(a <= b for a, b in zip(vals, vals[1:]))             # monotone
    with pytest.raises(ValueError):
        profiles.profile(0.5, 0, 1, "cubic")


FUSED = {"~depth": 6,
         "~drift.bottom": 0.06, "~drift.top": 0.52, "~gradient.bottom": 0.0, "~gradient.top": 1.32,
         "~contrast.bottom": 0.0, "~contrast.top": 2.3, "~hebb.bottom": 0.0, "~hebb.top": 0.3,
         "~rule.shape": "sigmoid", "~rule.mid": 0.7, "~rule.steep": 60.0,
         "~vreg.bottom": 0.4, "~vreg.top": 0.037, "~rate.bottom": 0.6, "~rate.top": 0.057,
         "~decorr.bottom": 0.01, "~decorr.top": 0.0011, "~reg.shape": "sigmoid", "~reg.mid": 0.7, "~reg.steep": 60.0,
         "~p_max.bottom": 0.2, "~p_max.top": 0.79, "~sigma.bottom": 0.52, "~sigma.top": 0.75,
         "~ff_sigma.bottom": 0.8, "~ff_sigma.top": 0.6, "~ff_mean.bottom": 0.6, "~ff_mean.top": 2.07,
         "~width.bottom": 28, "~width.top": 20, "~conn.shape": "sigmoid", "~conn.mid": 0.7, "~conn.steep": 60.0,
         "~ip.from": 0.7, "~center_drift.from": 0.7, "lr": 1.5e-5}


def test_fused_genome_reproduces_the_fused_network():
    base = {"ei_layers": 2, "lr": 1e-5, "local": {"inhibition_sigma_ratio": 2.0},
            "hidden_rule": {"preset": "proposed", "trace_lambda": 0.96, "local": {"route": "GRADIENT_INSTANT"}},
            "intrinsic_plasticity": {"eta": 4e-6, "psi_target": 0.022}, "network": {"layers": [{}, {}]}}
    cfg = evolve.apply_genome(base, FUSED, profiles.derive_depth_profile)
    L = cfg["network"]["layers"]
    assert cfg["ei_layers"] == 6 and len(L) == 6 and cfg["lr"] == 1.5e-5
    assert not any(k.startswith("~") for k in cfg)                 # profile genes never become config keys
    for k in range(4):                                             # the drift layers
        r = L[k]["rule"]
        assert r["drift"] == pytest.approx(0.06, abs=2e-3) and r["gradient"] < 1e-2 and r["local"]["contrast"] < 1e-2
        assert L[k]["ip"] is False and r["center_drift"] is False and L[k]["e"] == 28 and L[k]["i"] == 21
        assert L[k]["internal"]["p_max"] == pytest.approx(0.2, abs=3e-3)
        assert L[k]["internal_i"]["sigma_cells"] == pytest.approx(2 * L[k]["internal"]["sigma_cells"])
    for k in (4, 5):                                               # the direction layers next to the pools
        r = L[k]["rule"]
        assert r["gradient"] == pytest.approx(1.32, abs=1e-2) and r["local"]["contrast"] == pytest.approx(2.3, abs=1e-2)
        assert "ip" not in L[k] and r["center_drift"] is True and L[k]["e"] == 20
        assert r["trace_lambda"] == 0.96                           # the template's other settings carried over
    assert "to_next" in L[3] and L[3]["to_next"]["mean_scale"] == pytest.approx(0.6, abs=1e-2)   # drift link
    assert L[4]["to_next"]["mean_scale"] == pytest.approx(2.07, abs=1e-2) and "to_next" not in L[5]
    assert base["network"]["layers"] == [{}, {}]                   # the base is untouched


def test_drift_free_layers_get_no_centring():
    g = {**FUSED, "~drift.bottom": 0.0, "~hebb.top": 0.0, "~contrast.top": 0.0, "~center_drift.from": 0.0}
    cfg = profiles.derive_depth_profile({"hidden_rule": {"preset": "proposed"}}, g)
    assert cfg["network"]["layers"][0]["rule"]["center_drift"] is False     # validation would reject it


def test_shared_profile_applies_one_sigmoid_to_every_group():
    from profiles import layer_values, profile
    g = {"~profile.mid": 0.3, "~profile.steep": 8.0, "~rule.shape": "linear",
         "~drift.bottom": 0.0, "~drift.top": 1.0, "~decorr.bottom": 0.0, "~decorr.top": 2.0,
         "~lr.bottom": 1e-6, "~lr.top": 1e-4}
    v = layer_values(g, 5)
    for k in range(5):
        f = profile(k / 4, 0.0, 1.0, "sigmoid", 0.3, 8.0)
        assert abs(v["drift"][k] - f) < 1e-12 and abs(v["decorr"][k] - 2 * f) < 1e-12
        assert abs(v["lr"][k] - 1e-6 * 100 ** f) < 1e-15
