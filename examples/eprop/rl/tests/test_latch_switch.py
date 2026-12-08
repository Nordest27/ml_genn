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
    # 2026-12-05 form: a decaying trace LatchT of all samples; at a switch (P crosses 0.5) it overwrites LatchL,
    # while the state holds only the in-band samples are added to LatchL (undecayed)
    assert {"LatchT", "LatchL", "LatchPrevOn"} <= set(names) and not {"LatchE", "LatchF", "LatchSt0"} & set(names)
    assert "LatchDL" not in kw["param_vals"]                                   # the long trace does not decay
    assert "LatchL = LatchT;" in syn and "LatchL += latchS;" in syn
    assert syn.index("const scalar normXi =") < syn.index("const scalar latchN = normXi +")
    assert "ZFilter * latchN" in code


def _sim_wipe(g, N, seed, K, b=0.004, sb=0.02, forget=0.08, eps=0.02, tf=200.0):
    """Multi-event toy (latch_sym_nt.py): pre; K x [write, hold, forget, rest x 6]; final write; hold x 3 (evaluated).
    The synapse update in the generated code's order (2026-12-05 form): band flag from the previous update, the
    decaying trace T of all samples, at a switch (P crosses 0.5) L = T, while holding L += in-band samples; credit
    normXi + LatchL (both unscaled here). FD (scratchpad wipe_user_fd.py): 0.89 / 0.86 / 0.84 at K = 0 / 2 / 8."""
    a, rho = np.exp(-1/20), np.exp(-1/30); th, S, k, vt, M = 0.45, 0.05, 0.8, 1.0, 30
    kinds = ["pre"] + (["write", "hold", "forget"] + ["rest"] * 6) * K + ["write", "hold", "hold", "hold"]
    r = np.random.default_rng(seed)
    V = np.zeros(N); Vd = np.zeros(N); P = np.zeros(N); NT = np.zeros(N)
    T = np.zeros(N); L = np.zeros(N); band = np.zeros(N, bool); prev_on = np.zeros(N, bool)
    dF = np.exp(-1 / tf); zl = np.zeros(N); el = np.zeros(N)
    for t in range(len(kinds) * M):
        m = t // M; kind = kinds[m]
        x = r.random(N) < (0.5 if kind == "write" else 0.1); n = sb * r.normal(size=N); s = x * n / sb**2
        lon = P > 0.5
        T = dF * T + s                                       # all samples, decaying (latch_fast_tau)
        L = np.where(lon != prev_on, T, np.where(band, L + s, L))   # switch: overwrite; holding: in-band samples
        prev_on = lon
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


def test_latch_split_short_to_drift_long_to_eprop():
    """latch_split (wipe): the TD-credited terms use the short trace (normXi), e-prop's eligibility the long one."""
    base = {"preset": "proposed", "latch_trace": "wipe", "drift": 1.0, "gradient": 0.0,
            "eprop": 1.0, "eprop_broadcast": True, "eprop_mod": "surprise"}
    _, joint = _build(_rule(base), LATCH)
    _, split = _build(_rule({**base, "latch_split": True}), LATCH)
    assert "latchN = normXi + " in joint and "LatchZ * latchN;" in joint
    assert "const scalar latchN = normXi;" in split and "latchN = normXi + " not in split
    assert "const scalar latchLong = " in split and "LatchL;" in split
    assert "const scalar e = LatchZ * latchLong;" in split
    # the drift trace is the same expression on latchN (now the short trace only)
    drift = [l for l in split.splitlines() if "RLNoiseTrace = Lambda * RLNoiseTrace" in l or "RLNoisePtrace = " in l]
    assert drift and all("latchN" in l and "latchLong" not in l for l in drift)
    with pytest.raises(ValueError, match="latch_split"):
        _rule({"preset": "proposed", "latch_trace": "switch", "latch_split": True})


def test_latch_write_action_credit():
    """latch_write: the held write is the neuron's action - tag = input pattern at the write, held while latched,
    cleared at a forget; w += lr * c * delta * tag (DeltaG is descended)."""
    cfg = _rule({"preset": "proposed", "drift": 0.0, "gradient": 0.0, "latch_write": 2.0})
    kw, code = _build(cfg, LATCH)
    assert "if (wOn && WritePrevOn < 0.5) { WriteTag = ZFilter; }" in code
    assert "else if (!wOn) { WriteTag = 0.0; }" in code
    assert "- 2.0 * reward * WriteTag" in code and "DeltaG += " in code
    assert kw["post_neuron_var_refs"]["P_post"] == "P"
    _, alif = _build(cfg, None)                      # not a latch target: nothing
    assert "WriteTag" not in alif
    # the tag logic, step by step: write at t=2 tags that step's input, held through t=5, cleared by the forget at t=6
    P = [0, 0, 1, 1, 1, 1, 0, 0, 1]
    Z = [0.1, 0.2, 0.7, 0.3, 0.9, 0.4, 0.5, 0.6, 0.8]
    tag, prev, tags = 0.0, 0.0, []
    for p, z in zip(P, Z):
        on = p > 0.5
        if on and prev < 0.5:
            tag = z
        elif not on:
            tag = 0.0
        prev = 1.0 if on else 0.0
        tags.append(tag)
    assert tags == [0.0, 0.0, 0.7, 0.7, 0.7, 0.7, 0.0, 0.0, 0.8]


def test_latch_write_gate_tag():
    """latch_write_tag "gate": the tag is E <- Rho E + (1 - Rho) Phi ZFilter (Rho from tau_p), read at the switch."""
    cfg = _rule({"preset": "proposed", "drift": 0.0, "gradient": 0.0, "latch_write": 2.0, "latch_write_tag": "gate"})
    kw, code = _build(cfg, {**LATCH, "tau_p": 30.0})
    assert "WriteE = WriteRho * WriteE + (1.0 - WriteRho) * Phi_post * ZFilter;" in code
    assert "if (wOn && WritePrevOn < 0.5) { WriteTag = WriteE; }" in code
    assert np.isclose(kw["param_vals"]["WriteRho"], np.exp(-1.0 / 30.0))
    assert kw["post_neuron_var_refs"]["Phi_post"] == "Phi"
    syn = kw["model"]["synapse_dynamics_code"]
    assert syn.index("WriteE = ") < syn.index("WriteTag = WriteE")      # this step's E is the one tagged
    with pytest.raises(ValueError):
        _rule({"preset": "proposed", "latch_write": 1.0, "latch_write_tag": "x"})


def test_spike_write_trace_only_at_spikes():
    """spike_write: SpkTrace <- l SpkTrace + SCZ e (e-prop's ALIF eligibility with epsA, only at spikes); w += lr c delta
    SpkTrace. ALIF targets only; its own lambda optional; the spike flag exists without spike_cost_det."""
    cfg = _rule({"preset": "proposed", "spike_write": 3.0, "spike_write_lambda": 0.999})
    kw, code = _build(cfg, None)
    assert "const scalar e = Psi * ZFilter - Psi * Beta_post * epsA;" in code
    assert "SpkTrace = SWLambda * SpkTrace + SCZ * e;" in code
    assert "DeltaG -= 3.0 * reward * SpkTrace;" in code
    assert kw["param_vals"]["SWLambda"] == 0.999
    assert "SCZ = 1.0;" in kw["model"]["post_spike_code"] and "SCZ = 0.0;" in kw["model"]["post_dynamics_code"]
    assert "SCZMean" not in code                                   # no spike cost: no running mean
    syn = kw["model"]["synapse_dynamics_code"]
    assert syn.index("DeltaG -= 3.0 * reward * SpkTrace") < syn.index("SpkTrace = SWLambda")   # delta credits the past
    assert syn.index("SpkTrace = SWLambda") < syn.index("epsilonA = ")                          # e before epsA update
    _, c2 = _build(_rule({"preset": "proposed", "spike_write": 3.0}), None)
    assert "SpkTrace = Lambda * SpkTrace + SCZ * e;" in c2
    _, latch = _build(_rule({"preset": "proposed", "spike_write": 3.0, **SOMA}), LATCH)
    assert "SpkTrace" not in latch                                  # latch synapses: latch_write instead
    with pytest.raises(ValueError):
        _rule({"preset": "proposed", "spike_write": 1.0, "spike_write_lambda": 1.5})


def test_latch_write_cost_paid_once_at_the_write():
    cfg = _rule({"preset": "proposed", "drift": 0.0, "gradient": 0.0, "latch_write": 2.0, "latch_write_cost": 0.1})
    _, code = _build(cfg, LATCH)
    assert "if (wOn && WritePrevOn < 0.5) { WriteTag = ZFilter; DeltaG += 0.2 * WriteTag; }" in code


def test_latch_write_events_trace():
    """latch_write_trace "events": WriteTag <- l WriteTag + (write - forget) tag, never wiped; cost at writes only."""
    cfg = _rule({"preset": "proposed", "drift": 0.0, "gradient": 0.0, "latch_write": 2.0, "latch_write_tag": "gate",
                 "latch_write_trace": "events", "latch_write_lambda": 0.9999, "latch_write_cost": 0.1})
    kw, code = _build(cfg, {**LATCH, "tau_p": 30.0})
    assert "WriteTag = WLambda * WriteTag + wEv * WriteE;" in code
    assert "if (wEv > 0.0) { DeltaG += 0.2 * WriteE; }" in code
    assert "WriteTag = 0.0" not in code                                  # no wipe at the forget
    assert "- 2.0 * reward * WriteTag" in code
    assert kw["param_vals"]["WLambda"] == 0.9999
    syn = kw["model"]["synapse_dynamics_code"]
    assert syn.index("WriteE = ") < syn.index("WriteTag = WLambda")      # this step's E enters the trace
    _, c2 = _build(_rule({"preset": "proposed", "latch_write": 1.0, "latch_write_trace": "events"}), LATCH)
    assert "WriteTag = Lambda * WriteTag + wEv * ZFilter;" in c2 and "DeltaG += " not in c2.split("wEv")[1][:200]
    # the trace, step by step (lambda 0.5): write at t=2 (+0.7), forget at t=6 (-0.5), write at t=8 (+0.8)
    P = [0, 0, 1, 1, 1, 1, 0, 0, 1]
    Z = [0.1, 0.2, 0.7, 0.3, 0.9, 0.4, 0.5, 0.6, 0.8]
    tr, prev, out = 0.0, 0.0, []
    for p_, z in zip(P, Z):
        on = p_ > 0.5
        ev = 1.0 if (on and prev < 0.5) else (-1.0 if (not on and prev > 0.5) else 0.0)
        tr = 0.5 * tr + ev * z
        prev = 1.0 if on else 0.0
        out.append(tr)
    assert np.allclose(out, [0, 0, 0.7, 0.35, 0.175, 0.0875, 0.04375 - 0.5, (0.04375 - 0.5) / 2,
                             (0.04375 - 0.5) / 4 + 0.8])
    with pytest.raises(ValueError, match="latch_write_trace"):
        _rule({"preset": "proposed", "latch_write": 1.0, "latch_write_trace": "x"})
    with pytest.raises(ValueError, match="latch_write_lambda"):
        _rule({"preset": "proposed", "latch_write": 1.0, "latch_write_lambda": 0.99})


def test_spike_event_only_touches_synapses_at_postsynaptic_spikes():
    """spike_event: no synapse dynamics; per-neuron delta accumulator; at a post spike each synapse collects T * K,
    writes psi * ZFilter, pays the cost and applies a lazy Adam step. Other learning terms are refused."""
    from types import SimpleNamespace
    from ml_genn.compilers.eprop.hidden_rule import build_td_hidden_model
    cfg = _rule({"preset": "proposed", "drift": 0.0, "gradient": 0.0, "spike_write": 2.0, "spike_write_lambda": 0.99,
                 "spike_cost_det": 0.5, "spike_cost_det_tau": None, "spike_event": True, "local": None})
    opt = SimpleNamespace(alpha=1e-4, beta1=0.9, beta2=0.999, epsilon=1e-8)
    kw = build_td_hidden_model(cfg, c_reg=0.0, alpha=0.9, rho=0.97, f_target=0.01, alpha_fav=0.999, v_thresh=1.0,
                               td_lambda=0.95, optimiser=opt)
    m = kw["model"]
    assert "synapse_dynamics_code" not in m
    assert "SwK += SwLam * (TdE_post + PRew_post);\nSwLam *= SWLam;" in m["post_dynamics_code"]
    assert "SwKp = SwK;" in m["post_spike_code"] and "SwPsi = Psi;" in m["post_spike_code"]
    code = m["post_spike_syn_code"]
    assert "const scalar e = SwPsi * ZFilter;" in code and "-SWc * SpT * SwKp + SWCost * e" in code
    assert "SwM = pow(SWB1, dS) * SwM" in code
    names = {v[0] for v in m["vars"]}
    assert {"g", "SpT", "SwTL", "SwM", "SwV"} <= names and "SpkTrace" not in names and "epsilonA" not in names
    assert kw["param_vals"]["SWLam"] == 0.99 and kw["param_vals"]["SWAlpha"] == 1e-4
    with pytest.raises(ValueError):
        _rule({"preset": "proposed", "drift": 1.0, "spike_write": 1.0, "spike_event": True})


def test_spike_cost_abs_td_scales_the_cost_by_mean_abs_delta():
    """spike_cost_abs_td: the deterministic spike cost is multiplied by the neuron's running mean |TD error| (AbsTd),
    per step and in spike_event; AbsTd is tracked even without the homeostat."""
    from types import SimpleNamespace
    from ml_genn.compilers.eprop.hidden_rule import build_td_hidden_model
    base = {"preset": "proposed", "drift": 0.0, "gradient": 0.0, "spike_write": 2.0, "spike_write_lambda": 1.0,
            "spike_cost_det": 0.5, "spike_cost_det_tau": None, "local": None}
    kw, code = _build(_rule({**base, "spike_cost_abs_td": True}), None)
    assert "DeltaG += 0.5 * AbsTd * SCZ * e;" in code
    assert "AbsTd = " in kw["model"]["post_dynamics_code"]
    _, plain = _build(_rule(base), None)
    assert "DeltaG += 0.5 * SCZ * e;" in plain and "AbsTd" not in plain
    opt = SimpleNamespace(alpha=1e-4, beta1=0.9, beta2=0.999, epsilon=1e-8)
    ev = build_td_hidden_model(_rule({**base, "spike_cost_abs_td": True, "spike_event": True}), c_reg=0.0, alpha=0.9,
                               rho=0.97, f_target=0.01, alpha_fav=0.999, v_thresh=1.0, td_lambda=0.95, optimiser=opt)
    assert "SWCost * AbsTd * e" in ev["model"]["post_spike_syn_code"]
    assert "AbsTd = " in ev["model"]["post_dynamics_code"]


def test_spike_cost_floor_only_taxes_the_rate_above_the_floor():
    """spike_cost_floor: the cost is gated by clip((SCRate - f) / f, 0, 1), SCRate the neuron's running spike rate
    (updated before SCZ is cleared), per step and in spike_event."""
    from types import SimpleNamespace
    from ml_genn.compilers.eprop.hidden_rule import build_td_hidden_model
    base = {"preset": "proposed", "drift": 0.0, "gradient": 0.0, "spike_write": 2.0, "spike_write_lambda": 1.0,
            "spike_cost_det": 0.5, "spike_cost_det_tau": None, "local": None, "spike_cost_floor": 0.02}
    kw, code = _build(_rule(base), None)
    gate = "fmin(fmax((SCRate - 0.02) / 0.02, 0.0), 1.0) * "
    assert f"DeltaG += 0.5 * {gate}SCZ * e;" in code
    dyn = kw["model"]["post_dynamics_code"]
    assert dyn.index("SCRate = ") < dyn.index("SCZ = 0.0;")
    _, plain = _build(_rule({**base, "spike_cost_floor": None}), None)
    assert "SCRate" not in plain
    opt = SimpleNamespace(alpha=1e-4, beta1=0.9, beta2=0.999, epsilon=1e-8)
    ev = build_td_hidden_model(_rule({**base, "spike_cost_abs_td": True, "spike_event": True}), c_reg=0.0, alpha=0.9,
                               rho=0.97, f_target=0.01, alpha_fav=0.999, v_thresh=1.0, td_lambda=0.95, optimiser=opt)
    assert f"SWCost * AbsTd * {gate}e" in ev["model"]["post_spike_syn_code"]
    assert "SCRate = " in ev["model"]["post_dynamics_code"]

def test_write_mod_surprise_uses_centred_abs_delta():
    """latch_write_mod / spike_write_mod "surprise": the modulator is |delta| - AbsTd (tracked), per step and in
    spike_event; "td" keeps the signed delta."""
    from types import SimpleNamespace
    from ml_genn.compilers.eprop.hidden_rule import build_td_hidden_model
    kw, code = _build(_rule({"preset": "proposed", "drift": 0.0, "gradient": 0.0, "latch_write": 2.0,
                             "latch_write_mod": "surprise"}), LATCH)
    assert "- 2.0 * (fabs(reward) - AbsTd) * WriteTag" in code
    assert "AbsTd = " in kw["model"]["post_dynamics_code"]
    base = {"preset": "proposed", "drift": 0.0, "gradient": 0.0, "spike_write": 2.0, "spike_write_lambda": 0.99,
            "local": None}
    kw, code = _build(_rule({**base, "spike_write_mod": "surprise"}), None)
    assert "DeltaG -= 2.0 * (fabs(reward) - AbsTd) * SpkTrace;" in code
    _, plain = _build(_rule(base), None)
    assert "DeltaG -= 2.0 * reward * SpkTrace;" in plain and "AbsTd" not in plain
    opt = SimpleNamespace(alpha=1e-4, beta1=0.9, beta2=0.999, epsilon=1e-8)
    ev = build_td_hidden_model(_rule({**base, "spike_write_mod": "surprise", "spike_event": True}), c_reg=0.0,
                               alpha=0.9, rho=0.97, f_target=0.01, alpha_fav=0.999, v_thresh=1.0, td_lambda=0.95,
                               optimiser=opt)
    dyn = ev["model"]["post_dynamics_code"]
    assert "SwK += SwLam * (fabs(TdE_post + PRew_post) - AbsTd);" in dyn and "AbsTd = " in dyn

def test_spike_event_equals_per_step_trace_credit():
    """The per-neuron accumulator reproduces the per-step rule exactly: per step, credit delta_t x the trace before
    this step's write, then T <- lam T + z e. Event form: K += Lam delta; Lam *= lam every step; at a spike the
    synapse collects T K, T <- Lam T + e, K = 0, Lam = 1 (post dynamics run before the spike code)."""
    rng = np.random.default_rng(0)
    lam, n = 0.97, 400
    z = rng.random(n) < 0.05; e = rng.random(n); delta = rng.normal(size=n)
    T = 0.0; ref = 0.0
    for t in range(n):
        ref += delta[t] * T
        T = lam * T + z[t] * e[t]
    T = 0.0; got = 0.0; K = 0.0; Lam = 1.0
    for t in range(n):
        K += Lam * delta[t]; Lam *= lam          # post dynamics
        if z[t]:                                 # post spike code, then the synapses' post-spike code
            got += T * K; T = Lam * T + e[t]
            K, Lam = 0.0, 1.0
    got += T * K                                 # credit still pending at the end (delivered at the next spike)
    assert np.isclose(got, ref)


def test_frustration_noise_scales_the_drawn_sample_after_the_td_refs():
    from ml_genn.compilers.eprop import neuron_logic

    class _M:
        def __init__(self):
            self.vars, self.code = {}, ""

        def add_var(self, name, t, v):
            self.vars[name] = v

        def append_sim_code(self, c):
            self.code += c

    m = _M()
    neuron_logic.add_frustration_noise(m, 20.0, 1000.0, 1.0)
    assert m.vars == {"Frust": 0.0}
    assert "fmax(0.0, -(TdE + PRew))" in m.code
    assert "Noise1 *= 1.0 + 20.0 * Frust;" in m.code
    assert m.code.index("Frust =") < m.code.index("Noise1 *=")


def test_bernoulli_score_uses_the_pre_noise_membrane():
    from ml_genn.compilers.eprop import neuron_logic

    class _M:
        def __init__(self):
            self.vars, self.model = {}, {"sim_code": "V = Alpha * V + Isyn + NoiseAmp * Noise1;\nA *= Rho;"}

        def add_var(self, name, t, v):
            self.vars[name] = v

        def has_var(self, name):
            return name in self.vars

        def replace_sim_code(self, a, b):
            self.model["sim_code"] = self.model["sim_code"].replace(a, b)

        def append_sim_code(self, c):
            self.model["sim_code"] += c

    m = _M()
    neuron_logic.add_bernoulli_score(m)
    code = m.model["sim_code"]
    assert "(BernNz = NoiseAmp * Noise1)" in code
    assert "(V - BernNz - (Vthresh + (Beta * A))) / NoiseAmp" in code
    assert code.index("BernNz = NoiseAmp") < code.index("const scalar bm")
    assert "BernP = (false) ? 0.0 : bp;" in code       # no refractory period


def test_spike_write_score_bern_needs_soma_noise():
    from ml_genn.compilers.eprop.variants import hidden_rule_from_dict
    with pytest.raises(ValueError):
        hidden_rule_from_dict({"preset": "proposed", "spike_write": 1.0, "spike_write_score": "bern"})
