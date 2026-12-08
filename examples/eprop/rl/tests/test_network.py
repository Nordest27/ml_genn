"""snake_network: specs from the hyperparameters and from "network" overrides build the intended networks."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the rl package
from rl.agent import network as SN  # noqa: E402
from ml_genn.compilers.eprop_compiler import default_params  # noqa: E402

HP = dict(hid_e=6, hid_i=4, fan_in=50, ei_layers=1, explicit_feedback=True, node_sigma=1e-2, toroidal="exact")


def build(**over):
    hp = {**HP, **over}
    return SN.build_network(SN.spec_from_hparams(hp, (20, 20, 3), 4), default_params)


def shapes(b):
    return [tuple(p.shape) for layer in b.layers for p in layer]


def test_default_and_depth():
    b = build()
    assert shapes(b) == [(6, 6, 3), (4, 4, 3)] and b.fields is not None
    assert [b.labels[p] for p in b.hidden] == ["L1_E", "L1_I", "policy_field", "value_field"]
    b3 = build(ei_layers=3)
    assert len(b3.layers) == 3 and b3.labels[b3.layers[2][0]] == "L3_E"


def test_expanding_and_reduced_layers_with_their_own_rules():
    b = build(network={"layers": [{"e": 8}, {"e": 6, "i": 4}, {"e": 4, "rule": {"preset": "eprop"}}],
                       "fields": {"shape": 3}})
    assert shapes(b) == [(8, 8, 3), (6, 6, 3), (6, 6, 3), (4, 4, 3), (4, 4, 3), (3, 3, 3)]
    assert tuple(b.fields[0].shape) == (3, 3, 3)
    assert set(b.population_rules) == set(b.layers[2]) and b.population_rules[b.layers[2][0]] == {"preset": "eprop"}


def test_no_fields_reads_the_last_layer():
    b = build(network={"fields": None})
    assert b.fields is None
    heads = {b.policy, b.value}
    forward = [c for c in b.network.connections if not c.is_feedback and c.target() in heads]
    assert {c.source() for c in forward} == set(b.layers[-1])


def test_explicit_feedback_switch_and_unknown_keys():
    with_fb = build()
    no_fb = build(explicit_feedback=False)
    count = lambda b: sum(1 for c in b.network.connections if c.is_feedback and "feedback" in c.name
                          and "tde" not in c.name)
    assert count(with_fb) == 6 and count(no_fb) == 0       # (E, I) x (policy, value) + one per field
    with pytest.raises(KeyError):
        build(network={"layers": [{"e": 6, "fan_in": 3}]})   # LayerSpec has fan_in_e / fan_in_i, not fan_in


def test_inhibitory_feedforward_override():
    b = build(ei_layers=2, network={"layers": [{"to_next_i": {"mean_scale": 0.033}}, {}]})
    i1, e2 = b.layers[0][1], b.layers[1][0]
    conn = next(c for c in b.network.connections if c.source() is i1 and c.target() is e2)
    assert conn.connectivity.weight.mean == pytest.approx(-3 * 0.033 / np.sqrt(50))
    assert conn.connectivity.exact is True                     # inherited from the layer's to_next settings


def test_matched_mode_reproduces_legacy_density_and_weights():
    np.random.seed(0)
    legacy = build(toroidal="legacy", hid_e=8, hid_i=6)
    np.random.seed(0)
    matched = build(toroidal="matched", hid_e=8, hid_i=6)
    def fan(b, src_pop, tgt_pop):
        c = next(c for c in b.network.connections if c.source() is src_pop and c.target() is tgt_pop)
        return np.bincount(c.connectivity.post_ind).mean(), c.connectivity.weight.mean, c.connectivity.exact
    for k in (0, 1):                                    # E->E and I->E of the first layer
        lf, lw, lex = fan(legacy, legacy.layers[0][k], legacy.layers[0][0])
        mf, mw, mex = fan(matched, matched.layers[0][k], matched.layers[0][0])
        assert abs(mf - lf) <= 1.0 and mw == pytest.approx(lw) and mex is True and lex is False
    with pytest.raises(ValueError):
        build(toroidal="uneven")


def test_local_mode_descending_fan_in_and_expected_fan_in_weights():
    np.random.seed(0)
    b = build(toroidal="local", hid_e=10, hid_i=8, ei_layers=2, local={"p_max_decay": 0.5})
    def conn(src, tgt):
        return next(c for c in b.network.connections if c.source() is src and c.target() is tgt).connectivity
    l1, l2 = conn(b.layers[0][0], b.layers[0][0]), conn(b.layers[1][0], b.layers[1][0])
    f1, f2 = np.bincount(l1.post_ind).mean(), np.bincount(l2.post_ind).mean()
    assert f2 == pytest.approx(f1 / 2, rel=0.15)                         # p_max halves at depth 1
    assert l1.weight.mean == pytest.approx(0.1 / np.sqrt(l1.expected_fan_in((10, 10, 3), (10, 10, 3))))
    assert conn(b.layers[0][0], b.layers[1][0]).p_max == pytest.approx(0.5)   # feedforward into depth 1
    with pytest.raises(KeyError):
        build(toroidal="local", local={"pmax": 1.0})


def test_local_mode_expanding_and_contracting_stacks_use_every_source():
    for sizes in ((6, 12, 20), (20, 10, 4)):
        np.random.seed(0)
        b = build(toroidal="local", ei_layers=3, network={"layers": [{"e": n} for n in sizes]})
        for k in range(2):
            src = b.layers[k][0]                                 # E: the only feedforward source by default
            for tgt in b.layers[k + 1]:
                c = next(c for c in b.network.connections if c.source() is src and c.target() is tgt).connectivity
                out = np.bincount(c.pre_ind, minlength=int(np.prod(src.shape)))
                assert np.all(out > 0), (sizes, k)
            assert not any(c.source() is b.layers[k][1] and c.target() in b.layers[k + 1] for c in b.network.connections)
    np.random.seed(0)                                            # inhibitory feedforward on request
    b = build(toroidal="local", ei_layers=2, local={"feedforward_inhibition": True})
    assert any(c.source() is b.layers[0][1] and c.target() is b.layers[1][0] for c in b.network.connections)
    b = build(toroidal="local", ei_layers=2, network={"layers": [{"to_next_i": {"mean_scale": 0.03}}, {}]})
    assert any(c.source() is b.layers[0][1] and c.target() is b.layers[1][0] for c in b.network.connections)


def test_sheet_sigma_keeps_e_and_i_of_a_layer_on_the_same_neighbourhood():
    np.random.seed(0)
    b = build(toroidal="local", hid_e=20, hid_i=15)
    e, i = b.layers[0]
    def fan(src, tgt):
        c = next(c for c in b.network.connections if c.source() is src and c.target() is tgt).connectivity
        return np.bincount(c.post_ind).mean()
    assert fan(e, i) == pytest.approx(fan(e, e), rel=0.1)                 # I does not pool its own layer
    assert fan(i, e) == pytest.approx(fan(e, e) * (15 / 20) ** 2, rel=0.15)  # sparser I: fewer inputs, same area
    assert fan(b.input, i) == pytest.approx(fan(b.input, e), rel=0.1)


@pytest.mark.parametrize("mode", ["legacy", "local"])
def test_feedforward_targets_e_removes_the_next_layers_inhibitory_inputs(mode):
    np.random.seed(0)
    both = build(toroidal=mode, ei_layers=3)
    np.random.seed(0)
    e_only = build(toroidal=mode, ei_layers=3, feedforward_targets="e")
    def into(b, k, pop):        # sources from layer k projecting into population pop (0: E, 1: I) of layer k + 1
        return {j for c in b.network.connections if c.target() is b.layers[k + 1][pop]
                for j, p in enumerate(b.layers[k]) if c.source() is p}     # 0: from E_n, 1: from I_n
    for k in range(2):
        assert into(both, k, 1) and not into(e_only, k, 1)          # E_n -> I_n+1 only with "both"
        assert into(e_only, k, 0) == into(both, k, 0)                # projections into E unchanged


def test_to_next_i_none_removes_the_inhibitory_feedforward_in_legacy_mode():
    np.random.seed(0)
    b = build(toroidal="legacy", ei_layers=2, network={"layers": [{"to_next_i": {"type": "none"}}, {}]})
    assert not any(c.source() is b.layers[0][1] and c.target() in b.layers[1] for c in b.network.connections)
    assert any(c.source() is b.layers[0][0] and c.target() is b.layers[1][0] for c in b.network.connections)


def test_inhibitory_connection_lists_per_layer():
    np.random.seed(0)
    b = build(toroidal="legacy", ei_layers=3)
    assert len(b.inhibitory_to_e) == len(b.inhibitory_to_i) == 3
    for (e, i), ie, ii in zip(b.layers, b.inhibitory_to_e, b.inhibitory_to_i):
        assert ie.source() is i and ie.target() is e
        assert ii.source() is i and ii.target() is i


def test_layers_list_must_match_explicit_ei_layers():
    """A dropped trailing {} must not silently build one layer fewer than ei_layers."""
    from rl import config
    hp = {**config.defaults_with_local(), "ei_layers": 5, "toroidal": "local", "network": {"layers": [{}] * 4}}
    with pytest.raises(ValueError, match="4 entries but ei_layers is 5"):
        SN.spec_from_hparams(hp, (20, 20, 3), 4)
    hp["network"] = {"layers": [{}] * 5}
    assert len(SN.spec_from_hparams(hp, (20, 20, 3), 4).layers) == 5
    hp = {**config.defaults_with_local(), "network": {"layers": [{}] * 3}}          # ei_layers default: the list sets depth
    assert len(SN.spec_from_hparams(hp, (20, 20, 3), 4).layers) == 3


def test_backward_connections_make_a_volume():
    """to_prev (or local backward_gain) adds layer k -> layer k-1 projections; the default stays feedforward."""
    def back(b, k):      # (source index in layer k, target index in layer k-1) pairs: 0 = E, 1 = I
        return {(j, t) for c in b.network.connections for j, p in enumerate(b.layers[k])
                for t, q in enumerate(b.layers[k - 1]) if c.source() is p and c.target() is q}
    np.random.seed(0)
    ff = build(toroidal="local", ei_layers=3)
    assert not back(ff, 1) and not back(ff, 2)
    np.random.seed(0)
    vol = build(toroidal="local", ei_layers=3, local={"backward_gain": 0.25})
    assert back(vol, 1) == back(vol, 2) == {(0, 0), (0, 1)}          # E sources only (no feedforward inhibition)
    conn = next(c for c in vol.network.connections if c.source() is vol.layers[1][0] and c.target() is vol.layers[0][0])
    assert conn.connectivity.weight.mean > 0 and conn.exc_inh_sign == +1
    np.random.seed(0)
    one = build(toroidal="local", ei_layers=2, local={"feedforward_inhibition": True},
                network={"layers": [{}, {"to_prev": {"mean_scale": 0.2}}]})
    assert back(one, 1) == {(0, 0), (0, 1), (1, 0), (1, 1)}        # to_prev starts from to_next (I sources included)
    neg = next(c for c in one.network.connections if c.source() is one.layers[1][1] and c.target() is one.layers[0][0])
    assert neg.connectivity.weight.mean < 0 and neg.exc_inh_sign == -1


def test_backward_onto_inhibition_only():
    np.random.seed(0)
    b = build(toroidal="local", ei_layers=2, network={"layers": [{}, {"to_prev": {"mean_scale": 0.2},
                                                                    "to_prev_targets": "i"}]})
    targets = {t for c in b.network.connections for t, q in enumerate(b.layers[0])
               if c.source() in b.layers[1] and c.target() is q}
    assert targets == {1}                                            # only the previous layer's I population


def test_reward_relay_projects_to_the_first_layer_only():
    np.random.seed(0)
    assert build(ei_layers=2).reward_relay is None
    b = build(ei_layers=2, network={"layers": [{}, {}], "reward_relay": {"n": 5, "p": 1.0}})
    relay = b.reward_relay
    assert tuple(relay.shape) == (10,)
    conns = [c for c in b.network.connections if c.source() is relay]
    assert {c.target() for c in conns} == set(b.layers[0])                 # first layer's E and I only
    assert all(c.exc_inh_sign == +1 and c.connectivity.weight.mean > 0 for c in conns)


def test_slow_subpopulation_is_wired_like_e_with_its_own_time_constant():
    np.random.seed(0)
    b = build(toroidal="local", ei_layers=2, network={"layers": [{"slow": {"neuron": {"tau_mem": 40.0},
                                                                            "in_gain": 0.5}}, {}]})
    (e1, i1), (e2, i2) = b.layers
    s1 = b.slow[0]
    assert b.slow[1] is None and b.labels[s1] == "L1_S" and s1 in b.hidden
    assert float(s1.neuron.tau_mem) == 40.0 and float(e1.neuron.tau_mem) != 40.0
    pairs = {(c.source(), c.target()) for c in b.network.connections if not c.is_feedback}
    assert (b.input, s1) in pairs                                     # receives the input like E
    assert {(e1, s1), (s1, e1), (s1, s1), (s1, i1), (i1, s1)} <= pairs    # recurrent within the layer
    assert {(s1, e2), (s1, i2)} <= pairs                              # projects forward like E
    assert len(b.inhibitory_to_slow) == 1 and b.inhibitory_to_slow[0].source() is i1
    w = lambda s, t: next(c for c in b.network.connections if c.source() is s and c.target() is t
                          and not c.is_feedback).connectivity.weight.mean
    assert w(b.input, s1) == pytest.approx(0.5 * w(b.input, e1))     # in_gain on its external input only
    assert w(e1, s1) == pytest.approx(w(e1, e1), rel=0.2)            # internal weights unscaled
    np.random.seed(0)
    plain = build(toroidal="local", ei_layers=2)
    assert plain.slow == [None, None] and len(plain.hidden) == 6


def test_local_permutation_and_shifted_centres():
    from types import SimpleNamespace
    from ml_genn.connectivity import LocalPermutation, ToroidalGaussian2D
    grid = SimpleNamespace(shape=(8, 8, 3))
    d = lambda a, b, n: np.minimum(abs(a - b), n - abs(a - b))
    for r in (0, 1, 2):
        c = LocalPermutation(r, 1.0, seed=r); c.connect(grid, grid)
        assert sorted(c.pre_ind) == sorted(c.post_ind) == list(range(8 * 8 * 3))      # one-to-one
        (py, px), (qy, qx) = np.divmod(c.pre_ind // 3, 8), np.divmod(c.post_ind // 3, 8)
        assert max(d(py, qy, 8).max(), d(px, qx, 8).max()) <= r and np.all(c.pre_ind % 3 == c.post_ind % 3)
    fans, offs = [], []
    for shift in (0, 2):
        np.random.seed(0)
        c = ToroidalGaussian2D(sigma=0.0, fan_in=0, weight=1.0, p_max=1.0, sigma_cells=0.6, sigma_ref="source",
                               centre_shift=shift)
        c.connect(grid, SimpleNamespace(shape=(8, 8, 3)))            # between two layers (no self-exclusion)
        (py, px), (qy, qx) = np.divmod(c.pre_ind // 3, 8), np.divmod(c.post_ind // 3, 8)
        fans.append(len(c.pre_ind) / (8 * 8 * 3)); offs.append(np.mean(d(py, qy, 8) + d(px, qx, 8)))
    assert abs(fans[0] - fans[1]) < 0.5 and offs[1] > offs[0] + 0.5   # same fan-in, displaced centres


def test_centre_shift_displaces_a_layers_e_and_i_together():
    """One displacement field per layer-to-layer step: an I target receives from the same displaced neighbourhood
    as the E targets at its sheet position, so local inhibition still follows local excitation."""
    np.random.seed(0)
    b = build(toroidal="local", ei_layers=2, hid_e=12, hid_i=8, local={"sigma_cells": 0.6},
              network={"layers": [{"to_next": {"centre_shift": 2, "sigma_cells": 0.6}}, {}]})
    (e1, _), (e2, i2) = b.layers
    def centroids(tgt):
        c = next(c for c in b.network.connections if c.source() is e1 and c.target() is tgt)
        pre, post = np.asarray(c.connectivity.pre_ind), np.asarray(c.connectivity.post_ind)
        h, w, ch = tgt.shape
        ang = 2 * np.pi * np.stack(np.divmod(pre // 3, 12), 1) / 12.0            # source position on the E1 sheet
        cy = np.angle(np.bincount(post, np.cos(ang[:, 0]), h * w * ch) + 1j * np.bincount(post, np.sin(ang[:, 0]), h * w * ch))
        cx = np.angle(np.bincount(post, np.cos(ang[:, 1]), h * w * ch) + 1j * np.bincount(post, np.sin(ang[:, 1]), h * w * ch))
        return np.stack([cy, cx], 1) * 12 / (2 * np.pi)                           # in E1 cells
    ce, ci = centroids(e2), centroids(i2)
    iy, ix = np.divmod(np.arange(8 * 8 * 3) // 3, 8)
    ecell = (np.floor((iy + 0.5) / 8 * 12).astype(int) * 12 + np.floor((ix + 0.5) / 8 * 12).astype(int)) * 3
    diff = np.abs(ci - ce[ecell]); diff = np.minimum(diff, 12 - diff)
    assert np.median(diff.sum(1)) < 1.0            # same displaced neighbourhood (independent shuffles: ~2 cells)


def test_credit_connections_only_into_the_targets():
    """network.credit "targets": only the listed populations (e.g. the motor neurons) get credit connections, from the
    listed sources (no self connections with self_k 0); unknown targets are rejected."""
    np.random.seed(0)
    b = build(network={"credit": {"sources": ["L1_E"], "k": 8, "self_k": 0, "targets": ["policy_field"]}})
    lab = {p: l for p, l in b.labels.items()}
    credit = [c for c in b.network.connections if getattr(c, "is_credit", False)]
    assert credit and {lab[c.target()] for c in credit} == {"policy_field"}
    assert {lab[c.source()] for c in credit} == {"L1_E"}
    c = credit[0]
    n_t = int(np.prod(c.target().shape))
    assert len(c.connectivity.pre_ind) == 8 * n_t and np.all(np.asarray(c.connectivity.weight) == 0.0)
    everyone = build(network={"credit": {"sources": ["L1_E"], "k": 8, "self_k": 0}})
    assert len({c.target() for c in everyone.network.connections if getattr(c, "is_credit", False)}) > 1
    with pytest.raises(KeyError):
        build(network={"credit": {"sources": ["L1_E"], "targets": ["nope"]}})


def test_pool_relay_one_source_per_pool():
    """The pool relay: one synapse per member, from the pool's first member, weight 1 / sqrt(pool size), so every
    member receives the same N(0, 1 / n) sample per step (the distribution of the pool's mean sample)."""
    np.random.seed(0)
    b = build(network={"fields": {"shape": 6}}, headless={"seed": 0, "pool_credit": True,
                                                         "motor_rule": {"pool_noise_inject": True}})
    relay = [c for c in b.network.connections if getattr(c, "is_pool", False)]
    assert len(relay) == 1
    con = relay[0].connectivity
    pre, post, w = np.asarray(con.pre_ind), np.asarray(con.post_ind), np.asarray(con.weight)
    n = int(np.prod(relay[0].target().shape))
    assert len(post) == n and sorted(post) == list(range(n))           # every member exactly once
    for src in np.unique(pre):                                         # one source per pool
        members = post[pre == src]
        assert src in members and np.allclose(w[pre == src], 1.0 / np.sqrt(len(members)))


def test_per_layer_plateau_makes_only_that_layers_e_population_bistable():
    from ml_genn.neurons import PlateauALIF
    pl = {"g": 0.2, "theta_p": 0.3, "s": 0.05, "tau_p": 30, "gain": 1.0}
    b = build(network={"layers": [{}, {"plateau": pl}]}, ei_layers=2)
    kinds = [[isinstance(p.neuron, PlateauALIF) for p in layer] for layer in b.layers]
    assert kinds == [[False, False], [True, False]]              # memory layer: E plateau, I standard
    assert b.layers[1][0].neuron.plateau["g"] == 0.2
    b2 = build(plateau=pl, network={"layers": [{"plateau": False}, {}]}, ei_layers=2)
    kinds2 = [[isinstance(p.neuron, PlateauALIF) for p in layer] for layer in b2.layers]
    assert kinds2 == [[False, False], [True, True]]              # the network-wide setting, switched off in layer 1


def test_from_input_connects_the_input_to_a_later_layer():
    from rl.agent import network as netspec
    hp = {"hid_e": 6, "hid_i": 4, "fan_in": 50, "ei_layers": 2, "toroidal": "local",
          "local": {"sigma_cells": 1.0, "input_sigma_ref": "source"}, "explicit_feedback": False, "node_sigma": 0.0}
    for flag in (False, True):
        hp["network"] = {"layers": [{}, {"from_input": flag}]}
        b = netspec.build_network(netspec.spec_from_hparams(hp, (20, 20, 3), 2), {})
        e2, i2 = b.layers[1]
        into2 = [c for c in b.network.connections if c.source() is b.input and c.target() in (e2, i2)]
        assert len(into2) == (2 if flag else 0)
        assert all(c in b.input_connections for c in into2)


def test_value_field_latch_and_own_rule():
    from ml_genn.neurons import LatchLIF
    b = build(network={"fields": {"shape": 3, "value_latch": {"kappa": 0.8, "kappa_sd": 0.1},
                                  "value_rule": {"latch_write": 1.0}}})
    assert isinstance(b.fields[1].neuron, LatchLIF) and not isinstance(b.fields[0].neuron, LatchLIF)
    assert b.population_rules[b.fields[1]] == {"latch_write": 1.0} and b.fields[0] not in b.population_rules
