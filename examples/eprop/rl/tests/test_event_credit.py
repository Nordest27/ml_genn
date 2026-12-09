"""latch_write_back / event_credit: the latch's switches routed one step back to the layer feeding it.

1. Sender (latch rule, latch_write_back): each incoming synapse sends g * (+1 write / -1 forget / 0) to its
   presynaptic neuron, computed before WritePrevOn is updated; nothing without send_back or on non-latch targets.
2. Receiver (upstream rule, event_credit): RLEventBackTrace <- l RLEventBackTrace + eFiltered * Back, credited as
   ascent with delta before this step's update (delta credits the past); own lambda optional.
3. Guards: latch_write_back needs latch_write; neither combines with backprop (shared ISynBack).
4. Chain rule (numpy, smooth spike, no reset): with the switch signal Back_j = sum_i g_ij ev_i, the trace equals
   sum_events ev * d u_i(t_ev) / d W_jk by finite differences, where u_i = sum_j g_ij ZF_j is the latch's drive and
   ZF_j decays with the receiver's Kappa (in the network ZF_j decays with the latch's leak: an approximation there)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the rl package

LATCH = {"theta_p": 0.45, "s": 0.05, "dt": 1.0, "tau_p": 30.0}
SEND = "addToPre(g * ((P_post > 0.5) == (WritePrevOn > 0.5) ? 0.0 : ((P_post > 0.5) ? 1.0 : -1.0)));"


def _rule(d):
    from ml_genn.compilers.eprop.variants import hidden_rule_from_dict
    return hidden_rule_from_dict(d)


def _build(cfg, latch, send_back=False):
    from ml_genn.compilers.eprop.hidden_rule import build_td_hidden_model
    from ml_genn.compilers.eprop.connection_logic import retarget_latch_synapse
    kw = build_td_hidden_model(cfg, c_reg=0.0, alpha=0.9, rho=0.97, f_target=0.01, alpha_fav=0.999, v_thresh=1.0,
                               td_lambda=0.99, latch=latch, send_back=send_back)
    if latch is not None:
        retarget_latch_synapse(kw)
    code = "\n".join(v for v in kw["model"].values() if isinstance(v, str))
    return kw, code


SENDER = {"preset": "proposed", "drift": 0.0, "gradient": 0.0, "latch_write": 1.0, "latch_write_tag": "gate",
          "latch_write_trace": "events", "latch_write_lambda": 0.9995, "latch_write_back": True}


def test_sender_routes_switches_through_the_forward_weight():
    kw, code = _build(_rule(SENDER), LATCH, send_back=True)
    syn = kw["model"]["synapse_dynamics_code"]
    assert SEND in syn
    assert syn.index(SEND) < syn.index("WritePrevOn = wOn")        # this step's switch, against the previous state
    _, quiet = _build(_rule(SENDER), LATCH, send_back=False)       # no event_credit upstream: nothing sent
    assert "addToPre" not in quiet
    _, held = _build(_rule({**SENDER, "latch_write_trace": "held", "latch_write_lambda": None}), LATCH, send_back=True)
    assert SEND in held                                             # the held trace routes the same switches


def test_receiver_trace_and_credit():
    cfg = _rule({"preset": "proposed", "event_credit": 0.5, "event_credit_lambda": 0.9995})
    kw, code = _build(cfg, None)
    syn = kw["model"]["synapse_dynamics_code"]
    assert "RLEventBackTrace = ECLambda * RLEventBackTrace + eFiltered * Back_post;" in syn
    assert "- 0.5 * reward * RLEventBackTrace" in syn
    assert syn.index("- 0.5 * reward * RLEventBackTrace") < syn.index("RLEventBackTrace = ECLambda")
    assert syn.index("eFiltered = (eFiltered * Kappa) + e;") < syn.index("RLEventBackTrace = ECLambda")
    assert kw["param_vals"]["ECLambda"] == 0.9995
    assert kw["post_neuron_var_refs"]["Back_post"] == "Back"
    assert "addToPre" not in syn                                    # a receiver sends nothing
    _, c2 = _build(_rule({"preset": "proposed", "event_credit": 0.5}), None)
    assert "RLEventBackTrace = Lambda * RLEventBackTrace + eFiltered * Back_post;" in c2
    _, off = _build(_rule({"preset": "proposed"}), None)
    assert "RLEventBackTrace" not in off


def test_guards():
    with pytest.raises(ValueError, match="set latch_write"):
        _rule({"preset": "proposed", "latch_write_back": True})
    with pytest.raises(ValueError, match="ISynBack"):
        _rule({"preset": "proposed", "event_credit": 1.0, "backprop": 1.0})
    with pytest.raises(ValueError, match="ISynBack"):
        _rule({"preset": "proposed", "latch_write": 1.0, "latch_write_back": True, "backprop": 1.0})
    with pytest.raises(ValueError, match="event_credit_lambda"):
        _rule({"preset": "proposed", "event_credit_lambda": 0.99})
    with pytest.raises(ValueError, match="event_credit_lambda"):
        _rule({"preset": "proposed", "event_credit": 1.0, "event_credit_lambda": 1.5})


def _upstream(W, x, alpha, kappa):
    """Smooth-spike upstream layer (no reset): V = alpha V + W x, z = sigmoid(V - 1), ZF = kappa ZF + z.
    Returns ZF (T, J) and the e-prop traces eFiltered (T, J, K) as the rule computes them."""
    T, K = x.shape
    J = W.shape[0]
    V = np.zeros(J); ZF = np.zeros(J); zfk = np.zeros(K); eF = np.zeros((J, K))
    ZFs, eFs = [], []
    for t in range(T):
        V = alpha * V + W @ x[t]
        zfk = alpha * zfk + x[t]                            # ZFilter_k (the presynaptic trace, the receiver's leak)
        z = 1.0 / (1.0 + np.exp(-(V - 1.0)))
        psi = z * (1.0 - z)
        eF = kappa * eF + psi[:, None] * zfk[None, :]       # eFiltered = Kappa eFiltered + Psi ZFilter
        ZF = kappa * ZF + z
        ZFs.append(ZF.copy()); eFs.append(eF.copy())
    return np.array(ZFs), np.array(eFs)


def test_trace_is_the_chain_rule_of_the_latch_drive():
    rng = np.random.default_rng(0)
    T, K, J, I = 60, 4, 3, 2
    alpha, kappa, lam = 0.9, 0.8, 0.97
    W = rng.normal(0.5, 0.3, (J, K))
    g = rng.normal(0.0, 1.0, (I, J))                       # forward weights upstream j -> latch i
    x = (rng.random((T, K)) < 0.3).astype(float)
    ev = np.zeros((T, I)); ev[10, 0] = 1; ev[25, 1] = 1; ev[40, 0] = -1; ev[52, 1] = -1   # writes / forgets
    ZF, eF = _upstream(W, x, alpha, kappa)
    # the rule: Back_j(t) = sum_i g_ij ev_i(t); trace <- lam trace + eFiltered * Back
    tr = np.zeros((J, K))
    for t in range(T):
        back = g.T @ ev[t]
        tr = lam * tr + eF[t] * back[:, None]
    # the target: sum_t lam^(T-1-t) sum_i ev_i(t) d u_i(t)/dW_jk, u_i = sum_j g_ij ZF_j, by central differences
    h = 1e-6
    fd = np.zeros((J, K))
    for j in range(J):
        for k in range(K):
            Wp = W.copy(); Wp[j, k] += h
            Wm = W.copy(); Wm[j, k] -= h
            dZF = (_upstream(Wp, x, alpha, kappa)[0] - _upstream(Wm, x, alpha, kappa)[0]) / (2 * h)
            du = dZF @ g.T                                  # (T, I)
            fd[j, k] = sum(lam ** (T - 1 - t) * (ev[t] * du[t]).sum() for t in range(T))
    assert np.allclose(tr, fd, rtol=1e-5, atol=1e-8)


def test_spike_back_sends_the_realised_spike():
    """spike_back (ordinary ALIF targets): each synapse sends g * SCZ (this step's spike, set by the post spike code
    after the post dynamics clear it); not on latch targets (latch_write_back there); guarded against backprop."""
    cfg = _rule({"preset": "proposed", "spike_back": True})
    kw, code = _build(cfg, None, send_back=True)
    syn = kw["model"]["synapse_dynamics_code"]
    assert "addToPre(g * SCZ);" in syn
    assert "SCZ = 1.0;" in kw["model"]["post_spike_code"] and "SCZ = 0.0;" in kw["model"]["post_dynamics_code"]
    _, quiet = _build(cfg, None, send_back=False)                  # no event_credit upstream: nothing sent
    assert "addToPre" not in quiet
    _, latch = _build(_rule({**SENDER, "spike_back": True}), LATCH, send_back=True)
    assert "addToPre(g * SCZ)" not in latch and SEND in latch
    with pytest.raises(ValueError, match="ISynBack"):
        _rule({"preset": "proposed", "spike_back": True, "backprop": 1.0})


def test_prop_back_holds_bounded_incoming_and_sends_once():
    """prop_back: L <- clip(kappa L + Back) (after Psi is computed); PropS = Psi (L - kappa L_prev) + the own event,
    sent once by every incoming synapse as g * PropS; the receiver credits Back or the held L."""
    cfg = _rule({"preset": "proposed", "prop_back": True, "prop_kappa": 0.8, "prop_bound": 3.0})
    kw, code = _build(cfg, None, send_back=True)
    m = kw["model"]
    assert "addToPre(g * PropS);" in m["synapse_dynamics_code"]
    dyn = m["post_dynamics_code"]
    assert "const scalar pPrev = 0.8 * PropL;" in dyn
    assert "PropL = fmax(-3.0, fmin(3.0, pPrev + Back_post));" in dyn
    assert "PropS = Psi * (PropL - pPrev);" in dyn
    assert dyn.index("Psi = (1.0 / Vthresh_post)") < dyn.index("PropS = Psi")     # this step's Psi
    assert "PropS" not in m.get("post_spike_code", "")                            # no injection by default
    assert kw["post_neuron_var_refs"]["Back_post"] == "Back"
    _, quiet = _build(cfg, None, send_back=False)
    assert "PropS" not in quiet and "PropL" not in quiet
    kw2, _ = _build(_rule({"preset": "proposed", "prop_back": True, "prop_inject": "spike"}), None, send_back=True)
    assert "PropS += 1.0;" in kw2["model"]["post_spike_code"]
    assert "PropL = pPrev + Back_post;" in kw2["model"]["post_dynamics_code"]
    kw3, _ = _build(_rule({**SENDER, "latch_write_back": False, "prop_back": True, "prop_inject": "switch"}), LATCH,
                    send_back=True)
    d3 = kw3["model"]["post_dynamics_code"]
    assert "PropS += (pOn == (PropPrevOn > 0.5)) ? 0.0 : (pOn ? 1.0 : -1.0);" in d3
    assert d3.index("PropS = Psi") < d3.index("PropS += (pOn")
    assert "A_post" not in d3                                                     # latch form of Psi
    kw4, _ = _build(_rule({"preset": "proposed", "prop_back": True, "prop_inject": "switch"}), None, send_back=True)
    assert "PropPrevOn" not in kw4["model"]["post_dynamics_code"]               # non-latch target: no switch
    # receiver: the held signal (needs no sending)
    kw5, c5 = _build(_rule({"preset": "proposed", "event_credit": 1.0, "event_credit_signal": "held",
                            "prop_kappa": 0.9}), None, send_back=False)
    assert "RLEventBackTrace = Lambda * RLEventBackTrace + eFiltered * PropL;" in c5
    assert "const scalar pPrev = 0.9 * PropL;" in c5 and "PropS" not in c5
    with pytest.raises(ValueError, match="prop_back"):
        _rule({"preset": "proposed", "prop_back": True, "spike_back": True})
    with pytest.raises(ValueError, match="prop_kappa"):
        _rule({"preset": "proposed", "prop_back": True, "prop_kappa": 1.0})
    with pytest.raises(ValueError, match="event_credit_signal"):
        _rule({"preset": "proposed", "event_credit": 1.0, "event_credit_signal": "x"})


def _prop_step(L, back, psi, kappa, bound):
    prev = kappa * L
    L = np.clip(prev + back, -bound, bound) if bound is not None else prev + back
    return L, psi * (L - prev)


def test_prop_sends_each_signal_once_and_bounds_a_recurrent_loop():
    """numpy copy of the generated update. (1) A one-step pulse reaches the layer below exactly once, scaled by Psi;
    (2) two neurons in a loop with gain g psi = 2 > 1: unbounded L grows geometrically, the bound stops it and the
    loop then passes at most psi (1 + kappa) bound per step (the room the decay frees)."""
    L, s = 0.0, []
    for back in [1.0, 0, 0, 0]:
        L, out = _prop_step(L, back, 0.5, 0.8, None)
        s.append(out)
    assert np.allclose(s, [0.5, 0, 0, 0])                          # sent once, though L keeps decaying
    for bound, grows in [(None, True), (2.0, False)]:
        La = Lb = 0.0; sa = 1.0; sb = 0.0; hist = []
        for t in range(40):
            La, out_a = _prop_step(La, 4.0 * sb, 0.5, 0.5, bound)   # g = 4, psi = 0.5
            Lb, out_b = _prop_step(Lb, 4.0 * sa, 0.5, 0.5, bound)
            sa, sb = out_a, out_b
            hist.append(max(abs(La), abs(Lb)))
        assert (hist[-1] > 1e6) == grows
        if not grows:
            assert hist[-1] <= 2.0 and max(abs(sa), abs(sb)) <= 0.5 * (1 + 0.5) * 2.0   # psi (1 + kappa) bound


def test_prop_chain_recursion_numpy():
    """The generated per-step code, chained over three layers in numpy: with kappa 0 and no lag it is backprop's
    recursion L_j = sum_i g_ij Psi_i L_i; with the per-layer lag the bottom receives it two steps late."""
    rng = np.random.default_rng(0)
    g2, g3 = rng.normal(size=(4, 5)), rng.normal(size=(3, 4))      # layer 1 (5) -> 2 (4) -> 3 (3)
    psi2, psi3 = rng.random(4), rng.random(3)
    top = rng.normal(size=3)                                        # injected at layer 3, constant
    m3 = np.zeros(3); m2 = np.zeros(4); L1s = []
    for t in range(5):
        L2 = g3.T @ m3                                              # Back = sum over the synapses of g * PropM
        L1 = g2.T @ m2
        m3 = 0.0 * m3 + top                                         # kappa 0: this step's signal
        m2 = 0.0 * m2 + psi2 * L2
        L1s.append(L1)
    exact = g2.T @ (psi2 * (g3.T @ top))
    assert np.allclose(L1s[0], 0) and np.allclose(L1s[1], 0) and np.allclose(L1s[2], exact)


def test_prop_psi_decay_smooths_the_sent_psi():
    kw, _ = _build(_rule({"preset": "proposed", "prop_back": True, "prop_psi_decay": 0.8}), None, send_back=True)
    dyn = kw["model"]["post_dynamics_code"]
    assert "PropPsi = 0.8 * PropPsi + 0.19999999999999996 * Psi;" in dyn or "PropPsi = 0.8 * PropPsi + 0.2 * Psi;" in dyn
    assert "PropS = PropPsi * (PropL - pPrev);" in dyn
    assert dyn.index("Psi = (1.0 / Vthresh_post)") < dyn.index("PropPsi = 0.8")
    with pytest.raises(ValueError, match="prop_psi_decay"):
        _rule({"preset": "proposed", "prop_back": True, "prop_psi_decay": 1.0})


def test_prop_inject_is_generic():
    """prop_inject: a list of terms, shortcuts or any expression, each sent once per step on top of the relay;
    prop_relay False sends only the own signal."""
    cfg = _rule({"preset": "proposed", "prop_back": True, "prop_inject": ["spike", "Psi", "V_post - Vthresh_post"]})
    kw, _ = _build(cfg, None, send_back=True)
    dyn = kw["model"]["post_dynamics_code"]
    assert "PropS = Psi * (PropL - pPrev);" in dyn
    assert "PropS += (Psi);" in dyn and "PropS += (V_post - Vthresh_post);" in dyn
    assert dyn.index("PropS = Psi * (PropL") < dyn.index("PropS += (Psi)")
    assert "PropS += 1.0;" in kw["model"]["post_spike_code"]
    kw2, _ = _build(_rule({"preset": "proposed", "prop_back": True, "prop_relay": False, "prop_inject": "spike",
                           "prop_psi_decay": 0.8}), None, send_back=True)
    d2 = kw2["model"]["post_dynamics_code"]
    assert "PropS = 0.0;" in d2 and "Psi * (PropL" not in d2 and "PropPsi" not in d2
    with pytest.raises(ValueError, match="prop_inject"):
        _rule({"preset": "proposed", "prop_back": True, "prop_inject": ["spike", ""]})


def test_prop_gain_and_event_credit_mod():
    kw, _ = _build(_rule({"preset": "proposed", "prop_back": True, "prop_gain": 0.5}), None, send_back=True)
    assert "PropS = 0.5 * Psi * (PropL - pPrev);" in kw["model"]["post_dynamics_code"]
    kw, _ = _build(_rule({"preset": "proposed", "prop_back": True, "prop_gain": 0.5, "prop_psi_decay": 0.8}), None,
                   send_back=True)
    assert "PropS = 0.5 * PropPsi * (PropL - pPrev);" in kw["model"]["post_dynamics_code"]
    for mod, txt in (("td", "- 1.0 * reward * RLEventBackTrace"), ("none", "- 1.0 * RLEventBackTrace"),
                     ("surprise", "- 1.0 * (fabs(reward) - AbsTd) * RLEventBackTrace")):
        _, c = _build(_rule({"preset": "proposed", "event_credit": 1.0, "event_credit_mod": mod}), None)
        assert txt in c
    with pytest.raises(ValueError, match="event_credit_mod"):
        _rule({"preset": "proposed", "event_credit": 1.0, "event_credit_mod": "x"})


EV_BASE = {"preset": "proposed", "drift": 0.0, "gradient": 0.0, "spike_write": 2.0, "spike_write_lambda": 0.99,
           "spike_cost_det": 0.5, "spike_cost_det_tau": None, "spike_event": True, "local": None}


def _build_event(d, send_back=False):
    from types import SimpleNamespace
    from ml_genn.compilers.eprop.hidden_rule import build_td_hidden_model
    opt = SimpleNamespace(alpha=1e-4, beta1=0.9, beta2=0.999, epsilon=1e-8)
    return build_td_hidden_model(_rule(d), c_reg=0.0, alpha=0.9, rho=0.97, f_target=0.01, alpha_fav=0.999,
                                 v_thresh=1.0, td_lambda=0.95, optimiser=opt, send_back=send_back)


def test_spike_event_routed_hop_codegen():
    """spike_event + spike_back / event_credit: the send is in the post-spike code (before the weight update), the
    receiver's per-neuron sums run every step and the synapses only work at the neuron's own spikes."""
    kw = _build_event({**EV_BASE, "event_credit": 0.5, "spike_back": True}, send_back=True)
    m = kw["model"]
    assert "synapse_dynamics_code" not in m
    code = m["post_spike_syn_code"]
    assert code.startswith("addToPre(g);")
    assert "- ECc * (SwR * SwKp + SpT * SwK2p);" in code
    assert code.index("SwR = SwLp * (SwR + SpT * SwBp);") < code.index("SpT = SwLp * SpT + e;")
    dyn = m["post_dynamics_code"]
    assert dyn.index("SwK2 += SwLam * (TdE_post + PRew_post) * SwB;") < dyn.index("SwB += Back_post;") \
        < dyn.index("SwLam *= SWLam;")
    assert "SwK2p = SwK2;" in m["post_spike_code"] and "SwBp = SwB;" in m["post_spike_code"]
    assert "SwR" in {v[0] for v in m["vars"]} and "RLEventBackTrace" not in {v[0] for v in m["vars"]}
    assert kw["param_vals"]["ECc"] == 0.5
    quiet = _build_event({**EV_BASE, "spike_back": True}, send_back=False)["model"]   # nobody upstream listens
    assert "addToPre" not in quiet["post_spike_syn_code"] and "ECc" not in quiet["post_spike_syn_code"]


def test_spike_event_send_gate_and_gain():
    """relevance_terms "send": the sender's relevance gate (and spike_back_gain) scale only what it sends back."""
    gated = _build_event({**EV_BASE, "spike_back": True, "relevance": True, "relevance_terms": ["send"]},
                         send_back=True)
    assert gated["model"]["post_spike_syn_code"].startswith("addToPre(g * RelGate_post);")
    assert gated["post_neuron_var_refs"]["RelGate_post"] == "RelGate"
    scaled = _build_event({**EV_BASE, "spike_back": True, "spike_back_gain": 0.25}, send_back=True)["model"]
    assert scaled["post_spike_syn_code"].startswith("addToPre(g * 0.25);")
    with pytest.raises(ValueError):                                 # nothing to gate
        _rule({**EV_BASE, "relevance": True, "relevance_terms": ["send"]})


def test_relevance_prop_scales_send():
    """relevance_prop: the send is scaled by the sender's own propagated relevance RelR."""
    kw = _build_event({**EV_BASE, "spike_back": True, "relevance_prop": True}, send_back=True)
    assert kw["model"]["post_spike_syn_code"].startswith("addToPre(g * RelR_post);")
    assert kw["post_neuron_var_refs"]["RelR_post"] == "RelR"
    with pytest.raises(ValueError):                                 # nothing to scale
        _rule({**EV_BASE, "relevance_prop": True})
    lg = _build_event({**EV_BASE, "spike_back": True, "relevance_prop": True, "relevance_prop_learn": True},
                      send_back=True)
    code = lg["model"]["post_spike_syn_code"]
    assert "SWAlpha *" in code and code.count("SWAlpha * RelLG_post *") == code.count("SWAlpha *")
    assert lg["post_neuron_var_refs"]["RelLG_post"] == "RelLG"


def test_spike_event_routed_hop_guards():
    with pytest.raises(NotImplementedError):
        _build_event({**EV_BASE, "event_credit": 0.5, "event_credit_signal": "held"})
    with pytest.raises(ValueError):
        _build_event({**EV_BASE, "event_credit": 0.5, "event_credit_lambda": 0.9})
    with pytest.raises(ValueError):
        _build_event({**EV_BASE, "event_credit": 0.5, "event_credit_mod": "none"})
    with pytest.raises(ValueError):                                 # the relay would be dropped silently
        _rule({**EV_BASE, "prop_back": True})


def test_spike_event_routed_hop_equals_per_step_trace():
    """Per step (post dynamics before the spike code): credit delta_t (T + c R) with the traces before this step's
    update, then R <- l (R + Back_t T), T <- l T + z e. The event form (per-neuron K, K2, B; per-synapse T, R touched
    only at spikes) gives the same total credit."""
    rng = np.random.default_rng(1)
    lam, n = 0.97, 600
    z = rng.random(n) < 0.05; e = rng.random(n); delta = rng.normal(size=n)
    back = np.where(rng.random(n) < 0.1, rng.normal(size=n), 0.0)
    T = R = 0.0; ref_t = ref_r = 0.0
    for t in range(n):
        ref_t += delta[t] * T; ref_r += delta[t] * R
        R = lam * (R + back[t] * T)
        T = lam * T + z[t] * e[t]
    T = R = 0.0; got_t = got_r = 0.0; K = K2 = B = 0.0; Lam = 1.0
    for t in range(n):
        K += Lam * delta[t]; K2 += Lam * delta[t] * B; B += back[t]; Lam *= lam    # post dynamics
        if z[t]:                                                                    # spike, then synapse code
            got_t += T * K; got_r += R * K + T * K2
            R = Lam * (R + T * B); T = Lam * T + e[t]
            K = K2 = B = 0.0; Lam = 1.0
    got_t += T * K; got_r += R * K + T * K2      # pending credit (delivered at the next spike)
    assert np.isclose(got_t, ref_t) and np.isclose(got_r, ref_r)


def test_back_centre_option():
    assert _rule({**EV_BASE, "back_centre": 0.999}).back_centre == 0.999
    with pytest.raises(ValueError):
        _rule({**EV_BASE, "back_centre": 1.0})
