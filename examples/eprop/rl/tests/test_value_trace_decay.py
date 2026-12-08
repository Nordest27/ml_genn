"""value_trace_decay: the value readout's eligibility-trace decay (average-reward TD needs it < 1 with gamma = 1)."""
from types import SimpleNamespace

import pytest

from ml_genn.compilers.eprop import connection_logic
from ml_genn.compilers.eprop.compiler import EPropCompiler


def _value_readout_decay(gamma, value_trace_decay):
    compiler = SimpleNamespace(feedback_type="random", gamma_lambda=gamma * 0.8, gamma=gamma, policy_heads={},
                               value_trace_decay=value_trace_decay)
    wum = connection_logic.build_output_wum(SimpleNamespace(is_feedback=False), SimpleNamespace(weight=0.0),
                                            compiler, SimpleNamespace(), object(), 1.0)
    return wum.param_vals["GammaLambda"]


def test_default_is_gamma():
    assert _value_readout_decay(0.97, None) == 0.97


def test_override_decouples_trace_from_gamma():
    assert _value_readout_decay(1.0, 0.95) == 0.95


def test_out_of_range_rejected():
    with pytest.raises(ValueError):
        EPropCompiler(example_timesteps=1, losses="sparse_categorical_crossentropy", value_trace_decay=1.5)
