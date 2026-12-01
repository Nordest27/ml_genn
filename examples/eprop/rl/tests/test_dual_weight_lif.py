"""DualWeightLIF (ml_genn.neurons.dual_weight_lif): the exact eligibilities, the rule-code retargeting, the threshold twins.

1. Finite differences on a numpy copy of the neuron: with a smooth spike z_t = f(V_t - Vthresh + M_t) and the reset
   left out of the gradient (as e-prop does), dz_t/dw_j = psi_t * xbar_V,j and dz_t/du_j = psi_t * xbar_M,j exactly,
   where xbar_V is the presynaptic trace filtered with Alpha, xbar_M with AlphaM, psi_t = f'(.).
2. The hidden-rule synapse code for a DualWeightLIF target has no ALIF adaptation left (no A, Beta, epsilonA) and uses
   the threshold Vthresh - M.
3. The network builder gives every connection into a dual layer's E population a threshold twin on the same pairs."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the rl package


def _simulate(w, u, x, alpha, alpha_m, v_th=0.6, m_min=-0.6, m_max=0.55, s=0.1, reset=None):
    """V <- alpha V + w.x_t - reset z;  M <- clip(alpha_m M + u.x_t);  z = sigmoid((V - v_th + M) / s).
    `reset`: the reset (spike) sequence, held fixed (the stop-gradient of e-prop); returns z (T,), and the
    pseudo-derivative psi (T,)."""
    T = x.shape[0]
    V = M = 0.0
    z, psi = np.zeros(T), np.zeros(T)
    for t in range(T):
        V = alpha * V + w @ x[t] - (0.0 if reset is None else v_th * reset[t - 1] if t > 0 else 0.0)
        M = min(m_max, max(m_min, alpha_m * M + u @ x[t]))
        a = (V - v_th + M) / s
        z[t] = 1.0 / (1.0 + np.exp(-a))
        psi[t] = z[t] * (1.0 - z[t]) / s
    return z, psi


def _trace(x, decay):
    out, tr = np.zeros_like(x), np.zeros(x.shape[1])
    for t in range(x.shape[0]):
        tr = decay * tr + x[t]
        out[t] = tr
    return out


@pytest.mark.parametrize("with_reset", [False, True])
def test_eligibilities_match_finite_differences(with_reset):
    rng = np.random.default_rng(0)
    T, n = 120, 6
    x = (rng.random((T, n)) < 0.15).astype(float)
    alpha, alpha_m = np.exp(-1 / 10), np.exp(-1 / 300)
    w, u = rng.normal(0.2, 0.1, n), rng.normal(0.0, 0.02, n)
    z0, psi = _simulate(w, u, x, alpha, alpha_m)
    reset = (z0 > 0.5).astype(float) if with_reset else None     # a fixed spike train for the (stopped) reset
    z0, psi = _simulate(w, u, x, alpha, alpha_m, reset=reset)
    elig_w = psi[:, None] * _trace(x, alpha)
    elig_u = psi[:, None] * _trace(x, alpha_m)
    h = 1e-6
    for j in range(n):
        dw, du = np.zeros(n), np.zeros(n)
        dw[j] = du[j] = h
        fd_w = (_simulate(w + dw, u, x, alpha, alpha_m, reset=reset)[0]
                - _simulate(w - dw, u, x, alpha, alpha_m, reset=reset)[0]) / (2 * h)
        fd_u = (_simulate(w, u + du, x, alpha, alpha_m, reset=reset)[0]
                - _simulate(w, u - du, x, alpha, alpha_m, reset=reset)[0]) / (2 * h)
        np.testing.assert_allclose(fd_w, elig_w[:, j], rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(fd_u, elig_u[:, j], rtol=1e-5, atol=1e-8)


def test_clipped_memory_has_zero_threshold_credit():
    """At the clip bound M is constant in u: the finite difference is 0 there, so psi * xbar_M overstates it; the
    test documents the bound (the rule code keeps the unclipped form, as for any saturating gate)."""
    rng = np.random.default_rng(1)
    T, n = 60, 3
    x = np.ones((T, n))
    alpha, alpha_m = np.exp(-1 / 10), np.exp(-1 / 300)
    w, u = np.full(n, 0.01), np.full(n, 0.5)                    # M pinned at m_max from the first step
    h = 1e-6
    fd = (_simulate(w, u + h, x, alpha, alpha_m)[0] - _simulate(w, u - h, x, alpha, alpha_m)[0]) / (2 * h)
    assert np.abs(fd).max() < 1e-9


def test_rule_code_for_dual_targets_has_no_alif_adaptation():
    from ml_genn.compilers.eprop.hidden_rule import build_td_hidden_model
    from ml_genn.compilers.eprop.connection_logic import retarget_dual_synapse
    from ml_genn.compilers.eprop.variants import get_hidden_rule
    import re
    for preset in ("proposed", "eprop"):
        cfg = get_hidden_rule(preset)
        kw = build_td_hidden_model(cfg, c_reg=0.0, alpha=0.9, rho=0.0, f_target=0.01, alpha_fav=0.999, v_thresh=0.61,
                                   td_lambda=0.99)
        retarget_dual_synapse(kw)
        code = "\n".join(v for v in kw["model"].values() if isinstance(v, str))
        assert not re.search(r"\b(A_post|Beta_post|epsilonA)\b", code), preset
        assert "Vthresh_post + ((-M_post))" in code          # psi around the threshold Vthresh - M
        assert "M_post" in kw["post_neuron_var_refs"] and "A_post" not in kw["post_neuron_var_refs"]
        assert all(v[0] != "epsilonA" for v in kw["model"]["vars"])


def test_network_gives_every_connection_into_a_dual_layer_a_threshold_twin():
    from rl.agent import network as netspec
    from ml_genn.neurons import DualWeightLIF
    hp = {"hid_e": 6, "hid_i": 4, "fan_in": 50, "ei_layers": 2, "toroidal": "local",
          "local": {"sigma_cells": 1.0, "input_sigma_ref": "source"}, "explicit_feedback": False, "node_sigma": 0.0,
          "network": {"layers": [{}, {"dual": {"tau_thr": 300.0}}]}}
    spec = netspec.spec_from_hparams(hp, (20, 20, 3), 2)
    built = netspec.build_network(spec, {})
    e2 = built.layers[1][0]
    assert isinstance(e2.neuron, DualWeightLIF)
    assert not isinstance(built.layers[1][1].neuron, DualWeightLIF)   # the I population stays ALIF
    into = [c for c in built.network.connections if c.target() is e2 and not c.is_feedback]
    volt = [c for c in into if not getattr(c, "is_threshold", False)]
    twins = {c.name: c for c in into if getattr(c, "is_threshold", False)}
    assert volt and len(twins) == len(volt)
    for c in volt:
        t = twins[f"{c.name}_thr"]
        assert t.source() is c.source() and t.exc_inh_sign is None
        np.testing.assert_array_equal(t.connectivity.pre_ind, c.connectivity.pre_ind)
        np.testing.assert_array_equal(t.connectivity.post_ind, c.connectivity.post_ind)


@pytest.mark.parametrize("init", ["neuron", "smooth"])
def test_twin_bias_patterns(init):
    from rl.agent.network import _twin_bias
    rng = np.random.default_rng(0)
    b = _twin_bias({"init": init, "bias_scale": 0.01, "smooth_sigma": 2.0}, (12, 12, 1), rng)
    assert b.shape == (144,) and abs(b.std() - 0.01) < 0.004
    grid = b.reshape(12, 12)
    neighbour = np.corrcoef(grid.ravel(), np.roll(grid, 1, axis=1).ravel())[0, 1]
    if init == "smooth":
        assert neighbour > 0.6                      # regions: neighbours share their tendency
    else:
        assert abs(neighbour) < 0.3                 # independent per neuron
    assert not _twin_bias({"init": "iid"}, (12, 12, 1), rng).any()


def test_twin_source_means():
    from rl.agent import network as netspec
    hp = {"hid_e": 6, "hid_i": 4, "fan_in": 50, "ei_layers": 2, "toroidal": "local",
          "local": {"sigma_cells": 1.0, "input_sigma_ref": "source"}, "explicit_feedback": False, "node_sigma": 0.0,
          "network": {"layers": [{}, {"dual": {"tau_thr": 300.0, "sd_scale": 0.0,
                                               "src_mean": {"rec_e": 0.02, "rec_i": -0.03, "ff": 0.0}}}]}}
    built = netspec.build_network(netspec.spec_from_hparams(hp, (20, 20, 3), 2), {})
    e2, i2 = built.layers[1]
    tw = {c.source(): np.asarray(c.connectivity.weight) for c in built.network.connections
          if getattr(c, "is_threshold", False)}
    np.testing.assert_allclose(tw[e2], 0.02); np.testing.assert_allclose(tw[i2], -0.03)
    np.testing.assert_allclose(tw[built.layers[0][0]], 0.0)


# ---------------------------------------------------------------- LatchLIF (self-latch P in the threshold)
def _latch_sim(w, x, kappa, reset=None, alpha=np.exp(-0.1), rho=np.exp(-1 / 30), vth=0.61, thp=0.45, s=0.05, sz=0.05):
    """The generated code's order: Phi and P from the previous state (PThr = P before the update), then V and Vd
    integrate, threshold Vth - kappa PThr; smooth spike z = sigmoid((V - thr) / sz), reset held fixed."""
    T = x.shape[0]
    V = Vd = P = 0.0
    z, psi, phi, pthr = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    for t in range(T):
        u = (Vd + kappa * P - thp) / s
        sg = 1 / (1 + np.exp(-u))
        phi[t] = sg * (1 - sg) / s
        pthr[t] = P
        P = rho * P + (1 - rho) * sg
        vold = V
        V = alpha * V + w @ x[t] - (0.0 if reset is None or t == 0 else vth * reset[t - 1])
        Vd = alpha * Vd + w @ x[t]
        a = (V - (vth - kappa * pthr[t])) / sz
        z[t] = 1 / (1 + np.exp(-a)); psi[t] = z[t] * (1 - z[t]) / sz
    return z, psi, phi, pthr


@pytest.mark.parametrize("kappa", [-0.4, 0.3, 0.7])
def test_latch_eligibility_matches_finite_differences(kappa):
    rng = np.random.default_rng(3)
    T, n = 200, 5
    x = (rng.random((T, n)) < 0.2).astype(float)
    w = rng.normal(0.12, 0.05, n)
    alpha, rho = np.exp(-0.1), np.exp(-1 / 30)
    z0, psi, phi, _ = _latch_sim(w, x, kappa)
    reset = (z0 > 0.5).astype(float)
    z0, psi, phi, _ = _latch_sim(w, x, kappa, reset)
    # exact: dz_t/dw = psi_t (xbar_t + kappa dP_{t-1}/dw); dP_t/dw = (rho + (1-rho) kappa phi_t) dP_{t-1}/dw
    #        + (1-rho) phi_t xbar_{t-1}   (P_t uses Vd before step t's integration)
    xb = np.zeros(n); xb_prev = np.zeros(n); eps = np.zeros(n); E_exact = np.zeros((T, n))
    for t in range(T):
        xb_prev = xb.copy(); xb = alpha * xb + x[t]
        E_exact[t] = psi[t] * (xb + kappa * eps)
        eps = (rho + (1 - rho) * kappa * phi[t]) * eps + (1 - rho) * phi[t] * xb_prev
    h = 1e-6
    for j in range(n):
        d = np.zeros(n); d[j] = h
        fd = (_latch_sim(w + d, x, kappa, reset)[0] - _latch_sim(w - d, x, kappa, reset)[0]) / (2 * h)
        np.testing.assert_allclose(fd, E_exact[:, j], rtol=1e-4, atol=1e-7)
    # the synapse code's form (epsP driven by the current ZFilter, one step later than exact): close, not equal
    xb = np.zeros(n); eps = np.zeros(n); E_code = np.zeros((T, n))
    for t in range(T):
        xb = alpha * xb + x[t]
        E_code[t] = psi[t] * (xb + kappa * eps)
        eps = (rho + (1 - rho) * kappa * phi[t]) * eps + (1 - rho) * phi[t] * xb
    assert np.corrcoef(E_code.ravel(), E_exact.ravel())[0, 1] > 0.99


@pytest.mark.parametrize("kappa", [-0.4, 0.3, 0.7])
def test_latch_kappa_eligibility_matches_finite_differences(kappa):
    """dz_t/dkappa = psi_t (PThr_t + kappa dPThr_t/dkappa), DPK_t+1 = (rho + (1-rho) kappa phi_t) DPK_t
    + (1-rho) phi_t PThr_t (the recursion add_latch_kappa_learning uses), reset held fixed."""
    rng = np.random.default_rng(5)
    T, n = 200, 5
    x = (rng.random((T, n)) < 0.2).astype(float)
    w = rng.normal(0.12, 0.05, n)
    rho = np.exp(-1 / 30)
    z0, *_ = _latch_sim(w, x, kappa)
    reset = (z0 > 0.5).astype(float)
    z0, psi, phi, pthr = _latch_sim(w, x, kappa, reset)
    dpk, el = 0.0, np.zeros(T)
    for t in range(T):
        el[t] = psi[t] * (pthr[t] + kappa * dpk)
        dpk = (rho + (1 - rho) * kappa * phi[t]) * dpk + (1 - rho) * phi[t] * pthr[t]
    h = 1e-6
    fd = (_latch_sim(w, x, kappa + h, reset)[0] - _latch_sim(w, x, kappa - h, reset)[0]) / (2 * h)
    np.testing.assert_allclose(fd, el, rtol=1e-4, atol=1e-7)
