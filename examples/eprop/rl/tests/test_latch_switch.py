"""The switch noise trace for synapses onto LatchLIF targets (hidden_rule latch_trace "switch"; e-prop: Stein eligibility).

1. Guard: a rule without noise (e-prop preset) cannot use the switch trace; synapse-delivered noise records its sample.
2. Generated code: e-prop's eligibility is z * (LatchE + LatchL), the drift / G scores use (LatchE + LatchL), the band
   is applied one update late (predictable), and non-latch targets are unchanged.
3. Estimator: a numpy copy of the synapse update (soma noise, band from the state before the noise, LatchE / LatchL
   decays) matches finite differences of E[spikes] in a hold after a write (2026-12-01 toy, smaller)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the rl package

SOMA = {"noise": "WEIGHT_SHARED", "noise_site": "soma", "latch_trace": "switch"}


def _rule(d):
    from ml_genn.compilers.eprop.variants import hidden_rule_from_dict
    return hidden_rule_from_dict(d)


def test_guard_no_noise():
    with pytest.raises(ValueError, match="no noise"):
        _rule({"preset": "eprop", "latch_trace": "switch"})


def test_shared_synapse_site_noise_records_the_delivered_sample():
    # ours' noise: the post sample, delivered as SynSig * Noise1 by every transmitting input
    cfg = _rule({"preset": "proposed", "latch_trace": "switch"})
    kw, code = _build(cfg, LATCH)
    pre = kw["model"]["pre_spike_syn_code"]
    assert "const scalar eps = SynSig * Noise1;" in pre and "addToPost(g + eps);" in pre and "LatchFresh += eps;" in pre
    assert "ZFilter * latchN" in code


def test_independent_presynaptic_noise_uses_its_own_sample():
    cfg = _rule({"preset": "proposed", "noise": "WEIGHT_INDEPENDENT", "latch_trace": "switch"})
    kw, code = _build(cfg, LATCH)
    pre = kw["model"]["pre_spike_syn_code"]
    assert "const scalar eps = SynSig * synNoise;" in pre and "LatchFresh += eps;" in pre
    assert "latchN" in code


def _build(cfg, latch):
    from ml_genn.compilers.eprop.hidden_rule import build_td_hidden_model
    from ml_genn.compilers.eprop.connection_logic import retarget_latch_synapse
    kw = build_td_hidden_model(cfg, c_reg=0.0, alpha=0.9, rho=0.97, f_target=0.01, alpha_fav=0.999, v_thresh=1.0,
                               td_lambda=0.99, latch=latch)
    if latch is not None:
        retarget_latch_synapse(kw)
    code = "\n".join(v for v in kw["model"].values() if isinstance(v, str))
    return kw, code


LATCH = {"theta_p": 0.45, "s": 0.05, "dt": 1.0}


def test_eprop_code_uses_stein_eligibility():
    cfg = _rule({"preset": "eprop", **SOMA})
    kw, code = _build(cfg, LATCH)
    assert "const scalar e = LatchZ * latchN;" in code
    assert "LatchFresh += eps;" in kw["model"]["pre_spike_syn_code"]
    # the band of the previous update gates this sample; the new band is computed after
    syn = kw["model"]["synapse_dynamics_code"]
    assert syn.index("(LatchBand > 0.5)") < syn.index("LatchBand = ")
    names = [r[0] for r in kw["model"]["post_neuron_var_refs"]]
    assert len(names) == len(set(names)) and {"Vd_post", "P_post", "Kappa_post"} <= set(names)


def test_noise_rule_scores_use_switch_trace():
    cfg = _rule({"preset": "proposed", **SOMA})
    _, code = _build(cfg, LATCH)
    assert "latchN" in code
    # latchN replaces the normalised noise trace only: the presynaptic factor stays (pi * pi * dpsi/dV = de/dW)
    assert "ZFilter * latchN" in code and "ZFilter * normXi" not in code


def test_non_latch_targets_unchanged():
    cfg = _rule({"preset": "proposed", **SOMA})
    _, code = _build(cfg, None)
    assert "latchN" not in code and "LatchE" not in code


def _sim(g, N, seed, b=0.004, sb=0.02, eps_band=0.02, tf=200.0, tl=1920.0, moves=(1, 1, 3)):
    """One LatchLIF per trial (theta_p 0.45, S 0.05, kappa 0.8, tau_mem 20, tau_p 30), 30 steps per move:
    pre, write (input x w.p. 0.5, weight g), hold; background input w.p. 0.1. Soma noise only.
    Returns spikes per move and the Stein eligibility z * (LatchE + LatchL) per move."""
    a, rho = np.exp(-1 / 20), np.exp(-1 / 30); th, S, k, vt, M = 0.45, 0.05, 0.8, 1.0, 30
    kinds = ["pre"] * moves[0] + ["write"] * moves[1] + ["hold"] * moves[2]
    r = np.random.default_rng(seed)
    V = np.zeros(N); Vd = np.zeros(N); P = np.zeros(N)
    E = np.zeros(N); L = np.zeros(N); band = np.zeros(N, bool)
    dE, dL = np.exp(-1 / tf), np.exp(-1 / tl)
    z_m = np.zeros(len(kinds)); e_m = np.zeros(len(kinds))
    for t in range(len(kinds) * M):
        m = t // M
        x = r.random(N) < (0.5 if kinds[m] == "write" else 0.1)
        n = sb * r.normal(size=N)
        # synapse: this step's sample, gated by the band of the state before it (code: one update late)
        s = x * n / sb ** 2
        E = dE * E + np.where(band, 0.0, s); L = dL * L + np.where(band, s, 0.0)
        # neuron update
        sg = 1 / (1 + np.exp(-(Vd + k * P - th) / S)); Pt = P; P = rho * P + (1 - rho) * sg
        I = x * g + b + n
        V = a * V + I; Vd = a * Vd + I
        z = V >= vt - k * Pt; V = V - z * vt
        lsg = 1 / (1 + np.exp(-(a * Vd + k * P - th) / S)); band = 4 * lsg * (1 - lsg) > eps_band
        z_m[m] += z.mean(); e_m[m] += (z * (E + L)).mean()
    return z_m, e_m


def test_stein_eligibility_matches_finite_differences():
    g, d = 0.03, 0.003
    fd = np.zeros(5); est = np.zeros(5)
    for ch in range(2):
        zp, _ = _sim(g + d, 20000, 100 + ch); zm, _ = _sim(g - d, 20000, 100 + ch)
        fd += (zp - zm) / (2 * d) / 2
        est += _sim(g, 20000, 100 + ch)[1] / 2
    # the hold moves after the write: the write's credit is carried (ratio ~0.9, the hold decay and the band)
    for m in (3, 4):
        assert fd[m] > 1.0
        assert 0.7 < est[m] / fd[m] < 1.25, (m, est[m], fd[m])


def test_old_name_stein_maps_to_switch():
    assert _rule({"preset": "proposed", "latch_trace": "stein"}).latch_trace == "switch"
