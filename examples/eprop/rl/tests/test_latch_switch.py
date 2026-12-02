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


# ---- latch_trace "wipe": buffer + undecayed long trace, overwritten at switches ------------------------------------

def test_wipe_codegen():
    cfg = _rule({"preset": "proposed", "latch_trace": "wipe"})
    kw, code = _build(cfg, LATCH)
    syn = kw["model"]["synapse_dynamics_code"]
    names = [v[0] for v in kw["model"]["vars"]]
    assert {"LatchF", "LatchL", "LatchSt0", "LatchBandPrev"} <= set(names) and "LatchE" not in names
    assert "LatchDL" not in kw["param_vals"]                                   # the long trace does not decay
    assert "LatchL = LatchF;" in syn and "LatchL += LatchF;" in syn
    assert syn.index("const scalar normXi =") < syn.index("const scalar latchN = normXi +")
    assert "ZFilter * latchN" in code


def _sim_wipe(g, N, seed, K, b=0.004, sb=0.02, forget=0.08, eps=0.02, tf=200.0):
    """Multi-event toy (latch_sym_nt.py): pre; K x [write, hold, forget, rest x 6]; final write; hold x 3 (evaluated).
    The synapse update in the generated code's order: band flags from the previous update, start / end of a band
    period, buffer, credit normXi + LatchL (both unscaled here)."""
    a, rho = np.exp(-1/20), np.exp(-1/30); th, S, k, vt, M = 0.45, 0.05, 0.8, 1.0, 30
    kinds = ["pre"] + (["write", "hold", "forget"] + ["rest"] * 6) * K + ["write", "hold", "hold", "hold"]
    r = np.random.default_rng(seed)
    V = np.zeros(N); Vd = np.zeros(N); P = np.zeros(N); NT = np.zeros(N)
    F = np.zeros(N); L = np.zeros(N); band = np.zeros(N, bool); bandp = np.zeros(N, bool); st0 = np.zeros(N, bool)
    dF = np.exp(-1 / tf); zl = np.zeros(N); el = np.zeros(N)
    for t in range(len(kinds) * M):
        m = t // M; kind = kinds[m]
        x = r.random(N) < (0.5 if kind == "write" else 0.1); n = sb * r.normal(size=N); s = x * n / sb**2
        lon = P > 0.5
        st0 = np.where(band & ~bandp, lon, st0)
        end = ~band & bandp; sw = end & (lon != st0)
        L = np.where(sw, F, np.where(end, L + F, L)); F = np.where(end, 0.0, F)
        F = np.where(band, 1.0, dF) * F + s
        bandp = band.copy()
        NT = a * NT + s
        inh = forget if (kind == "forget" and t % M < 10) else 0.0
        sg = 1/(1+np.exp(-(Vd + k*P - th)/S)); Pt = P; P = rho*P + (1-rho)*sg
        I = x*g + b + n - inh; V = a*V + I; Vd = a*Vd + I
        z = V >= vt - k*Pt; V = V - z*vt
        lsg = 1/(1+np.exp(-(a*Vd + k*P - th)/S)); band = 4*lsg*(1-lsg) > eps
        if m == len(kinds) - 1 or kinds[m] == "hold" and m >= len(kinds) - 3:
            zl += z; el += z * (NT + L)
    return zl.mean(), el.mean()


def test_wipe_matches_finite_differences_after_earlier_events():
    g, d, K = 0.03, 0.003, 2
    fd, est = [], []
    for ch in range(3):
        zp, _ = _sim_wipe(g + d, 20000, 300 + ch, K); zm, _ = _sim_wipe(g - d, 20000, 300 + ch, K)
        fd.append((zp - zm) / (2 * d)); est.append(_sim_wipe(g, 20000, 400 + ch, K)[1])
    ratio = np.mean(est) / np.mean(fd)
    assert np.mean(fd) > 1.0
    assert 0.7 < ratio < 1.15, ratio      # toy (2026-12-01): 0.85-0.88 with normXi + long, flat in K


def test_contrast_uses_the_switch_credit_on_latch_synapses():
    for trace in ("switch", "wipe"):
        cfg = _rule({"preset": "proposed", "latch_trace": trace, "contrast_drift": 1.0, "contrast_drift_centre": 1.0})
        _, code = _build(cfg, LATCH)
        line = [l for l in code.splitlines() if "RLContrTrace = Lambda" in l][0]
        assert line.rstrip().endswith("* latchN;"), line


def test_surprise_gated_contrast_reward():
    cfg = _rule({"preset": "proposed", "latch_trace": "wipe", "drift": 0.0, "gradient": 0.0,
                 "local": {"route": "GRADIENT_INSTANT", "contrast": 1.0, "contrast_mod": "surprise"}})
    kw, code = _build(cfg, LATCH)
    assert "ContrR = (fabs(TdE_post + PRew_post) - AbsTd) * ContrD;" in code
    assert "AbsTd = " in code
    assert "latchN" in code              # credited through G's score = the switch credit on latch synapses
    with pytest.raises(ValueError, match="contrast_mod"):
        _rule({"preset": "proposed", "local": {"contrast": 1.0, "contrast_mod": "abs"}})


def test_surprise_broadcast_eprop_on_wipe_eligibility():
    cfg = _rule({"preset": "proposed", "latch_trace": "wipe", "drift": 1.0, "gradient": 0.0,
                 "eprop": 1.0, "eprop_broadcast": True, "eprop_mod": "surprise"})
    kw, code = _build(cfg, LATCH)
    assert "const scalar e = LatchZ * latchN;" in code            # the Stein (wipe) eligibility
    assert "RLTrace = Lambda * RLTrace + eFiltered;" in code       # broadcast: no feedback
    assert "- 1.0 * (fabs(reward) - AbsTd) * RLTrace" in code
    assert "AbsTd = " in code
    with pytest.raises(ValueError, match="eprop_broadcast"):
        _rule({"preset": "proposed", "eprop": 1.0, "eprop_mod": "surprise"})


def test_surprise_broadcast_eprop_on_alif_is_deterministic():
    cfg = _rule({"preset": "proposed", "drift": 1.0, "gradient": 0.0,
                 "eprop": 0.2, "eprop_broadcast": True, "eprop_mod": "surprise"})
    _, code = _build(cfg, None)                                       # an ALIF target: no latch
    assert "const scalar e = Psi * ZFilter - Psi * Beta_post * epsA;" in code   # e-prop's deterministic eligibility
    assert "latchN" not in code
    assert "- 0.2 * (fabs(reward) - AbsTd) * RLTrace" in code


def test_deterministic_spike_cost():
    from ml_genn.compilers.eprop.hidden_rule import build_td_hidden_model
    cfg = _rule({"preset": "proposed", "drift": 1.0, "gradient": 0.0, "spike_cost_det": 0.1})
    _, code = _build(cfg, None)                                       # ALIF: deterministic eligibility
    assert "DeltaG += 0.1 * (SCZ - SCZMean) * e;" in code
    assert "const scalar e = Psi * ZFilter - Psi * Beta_post * epsA;" in code
    assert "SCZ = 1.0;" in code and "SCZMean = " in code
    _, code_l = _build(_rule({"preset": "proposed", "latch_trace": "wipe", "spike_cost_det": 0.1}), LATCH)
    assert "const scalar e = LatchZ * latchN;" in code_l and "(SCZ - SCZMean) * e" in code_l
    _, code0 = _build(_rule({"preset": "proposed"}), None)
    assert "SCZ" not in code0


def test_spike_cost_det_does_not_leak_latch_code_into_alif_synapses():
    _, code = _build(_rule({"preset": "proposed", "spike_cost_det": 0.1}), None)
    assert "LatchZ" not in code


def test_absolute_spike_cost_without_mean():
    _, code = _build(_rule({"preset": "proposed", "spike_cost_det": 0.1, "spike_cost_det_tau": None}), None)
    assert "DeltaG += 0.1 * SCZ * e;" in code and "SCZMean" not in code
