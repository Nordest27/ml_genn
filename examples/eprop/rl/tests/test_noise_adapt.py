"""noise_adapt_tau: a slow synaptic noise trace whose residual over normXi (the noise acting through the adaptation)
gets its own lambda-trace, credited with noise_adapt_lr_scale (FD toy: scratchpad alif_ntdecay.py / alif_split.py,
2026-12-01: normXi alone gives 0.36-0.55x the drift's de/dW on ALIF, normXi + residual ~1.0)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _rule(d):
    from ml_genn.compilers.eprop.variants import hidden_rule_from_dict
    return hidden_rule_from_dict(d)


def _code(cfg, latch=None):
    from ml_genn.compilers.eprop.hidden_rule import build_td_hidden_model
    kw = build_td_hidden_model(cfg, c_reg=0.0, alpha=0.9, rho=0.97, f_target=0.01, alpha_fav=0.999, v_thresh=1.0,
                               td_lambda=0.99, latch=latch)
    return kw, "\n".join(v for v in kw["model"].values() if isinstance(v, str))


def test_combined_rule_gets_the_residual_trace():
    kw, code = _code(_rule({"preset": "proposed", "noise_adapt_tau": 300.0, "noise_adapt_lr_scale": 0.5}))
    pre = kw["model"]["pre_spike_syn_code"]
    assert "NoiseTrace += eps;" in pre and "NoiseTraceL += eps;" in pre
    assert "NoiseTraceL *= NoiseDL;" in code
    assert "const scalar normXiR = (1.0 - Alpha * Alpha) * (NoiseTraceL - NoiseTrace)" in code
    assert "RLNoiseRtrace = Lambda * RLNoiseRtrace +" in code and "* ZFilter * normXiR;" in code
    assert "0.5 * reward * RLNoiseRtrace" in code
    names = [v[0] for v in kw["model"]["vars"]]
    assert "NoiseTraceL" in names and "RLNoiseRtrace" in names
    assert abs(kw["param_vals"]["NoiseDL"] - 0.996672) < 1e-5


def test_default_rule_unchanged():
    _, code = _code(_rule({"preset": "proposed"}))
    assert "NoiseTraceL" not in code and "normXiR" not in code


def test_not_on_switch_latch_synapses():
    _, code = _code(_rule({"preset": "proposed", "noise_adapt_tau": 300.0, "latch_trace": "switch"}),
                    latch={"theta_p": 0.45, "s": 0.05, "dt": 1.0})
    assert "normXiR" not in code


def test_guards():
    with pytest.raises(ValueError, match="WEIGHT noise"):
        _rule({"preset": "eprop", "noise_adapt_tau": 300.0})
    with pytest.raises(NotImplementedError):
        _rule({"preset": "proposed", "noise_adapt_tau": 300.0, "center_eligibility": 0.99})


def test_contrast_gets_the_residual_trace():
    _, code = _code(_rule({"preset": "proposed", "contrast_drift": 1.0, "noise_adapt_tau": 300.0}))
    assert "RLContrRtrace = Lambda * RLContrRtrace +" in code and "* ZFilter * normXiR;" in code
    assert "reward * RLContrRtrace" in code
    _, code0 = _code(_rule({"preset": "proposed", "contrast_drift": 1.0}))
    assert "RLContrRtrace" not in code0
