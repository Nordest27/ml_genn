"""Network collapser (ml_genn.utils.collapse): the collapsed network has the same synapses (block-assembled) and the
same neurons as the layered one."""
import numpy as np
import pytest

from ml_genn import Connection, Network, Population
from ml_genn.connectivity import Explicit, FixedProbability
from ml_genn.initializers import Normal
from ml_genn.neurons import LeakyIntegrateFire, SpikeInput
from ml_genn.utils.collapse import collapse_network, layer_slices


def _layered(n_layers=3, n=12, seed=0):
    rng = np.random.default_rng(seed)
    net = Network()
    with net:
        inp = Population(SpikeInput(max_spikes=10), 8)
        layers = [Population(LeakyIntegrateFire(v_thresh=1.0, tau_mem=20.0), n) for _ in range(n_layers)]
        conns = []

        def explicit(n_pre, n_post, p=0.3):
            pre, post = np.nonzero(rng.random((n_pre, n_post)) < p)
            return Explicit(pre, post, rng.normal(0, 1, len(pre)))
        conns.append(Connection(inp, layers[0], explicit(8, n)))
        for k, L in enumerate(layers):
            conns.append(Connection(L, L, explicit(n, n)))                 # recurrent
            if k + 1 < n_layers:
                conns.append(Connection(L, layers[k + 1], explicit(n, n)))  # forward
        conns[-1].is_tagged = True    # an extra attribute: kept, and keeps its connection apart
    return net, inp, layers, conns


def _dense(conn, n_pre, n_post):
    c = conn.connectivity
    W = np.zeros((n_pre, n_post))
    np.add.at(W, (c.pre_ind, c.post_ind), np.broadcast_to(c.weight, c.pre_ind.shape))
    return W


def test_collapse_same_synapses():
    net, inp, layers, conns = _layered()
    new, pmap, cmap = collapse_network(net, [layers])
    merged = pmap[layers[0]].population
    assert all(pmap[L].population is merged for L in layers)
    assert len(new.populations) == 2                      # input + one hidden population
    n = int(np.prod(merged.shape))
    assert n == 36
    # block-assembled original hidden -> hidden matrix
    W = np.zeros((n, n))
    sl = layer_slices(pmap, layers)
    for c in conns:
        if c.source() in layers:
            W[sl[layers.index(c.source())], sl[layers.index(c.target())]] += _dense(c, 12, 12)
    Wn = sum(_dense(c, n, n) for c in new.connections if c.source() is merged and c.target() is merged)
    assert np.allclose(W, Wn)
    # the tagged connection stays its own group, the others between merged/merged merge into one
    hh = [c for c in new.connections if c.source() is merged and c.target() is merged]
    assert len(hh) == 2 and sum(getattr(c, "is_tagged", False) for c in hh) == 1
    # input -> hidden
    Win = np.zeros((8, n))
    Win[:, sl[0]] = _dense(conns[0], 8, 12)
    Wn_in = [c for c in new.connections if c.target() is merged and c.source() is not merged]
    assert len(Wn_in) == 1 and np.allclose(Win, _dense(Wn_in[0], 8, n))
    # connection slices point at the old synapses
    for c in conns:
        s = cmap[c]
        assert s.stop - s.start == len(c.connectivity.pre_ind)


def test_collapse_rejects_different_neurons():
    net = Network()
    with net:
        a = Population(LeakyIntegrateFire(v_thresh=1.0), 4)
        b = Population(LeakyIntegrateFire(v_thresh=2.0), 4)
    with pytest.raises(ValueError):
        collapse_network(net, [[a, b]])


def test_collapse_materialises_fixed_probability():
    net = Network()
    with net:
        a = Population(LeakyIntegrateFire(), 50)
        b = Population(LeakyIntegrateFire(), 50)
        Connection(a, b, FixedProbability(0.1, Normal(0.5, 0.0)))
    new, pmap, _ = collapse_network(net, [[a, b]], seed=1)
    (c,) = new.connections
    assert np.all(c.connectivity.pre_ind < 50) and np.all(c.connectivity.post_ind >= 50)
    assert 150 < len(c.connectivity.pre_ind) < 350 and np.allclose(c.connectivity.weight, 0.5)
