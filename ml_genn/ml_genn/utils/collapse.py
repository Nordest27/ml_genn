"""Network collapser (user 2026-12-14: "we are dealing with 1 big RSNN"): merge chosen populations into one population
each and every set of connections between the same pair of merged populations into one explicit sparse connection,
so the number of GeNN groups no longer grows with the number of layers (or with feedback links between them).

The transform builds a NEW network. Populations in a merge group must have the same neuron type and parameters; the
merged population is flat (shape (n,)), its neurons in group order. Every connection's synapses are materialised
(indices and weights sampled once in NumPy: the same distributions as the original initialisers, not the same draws)
and re-indexed into the merged populations; connections with the same merged source and target and the same synapse,
sign, delay, feedback / target settings and extra attributes become one Explicit connection.

Returned maps let the caller find an old population's neurons (new population, offset, size) and an old connection's
synapses (new connection, index range in its arrays), e.g. for per-layer logging.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..connection import Connection
from ..connectivity import Explicit
from ..network import Network
from ..population import Population

_STD_CONN_ATTRS = {"_source", "_target", "max_delay_steps", "connectivity", "synapse", "name", "post_target_var",
                   "is_feedback", "exc_inh_sign"}
_STD_POP_ATTRS = {"neuron", "shape", "_incoming_connections", "_outgoing_connections", "record_spikes",
                  "record_spike_events", "name"}


@dataclass
class PopSlice:
    population: Population      # the population in the collapsed network
    offset: int                 # first neuron of the old population in it
    size: int


@dataclass
class ConnSlice:
    connection: Connection      # the connection in the collapsed network
    start: int                  # the old connection's synapses: [start, stop) of the new connection's arrays
    stop: int


def _same_value(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.shape(a) == np.shape(b) and bool(np.all(np.asarray(a) == np.asarray(b)))
    if hasattr(a, "__dict__") and type(a) is type(b) and not isinstance(a, type):
        return _same_object(a, b)
    return a == b


def _same_object(a, b) -> bool:
    if type(a) is not type(b):
        return False
    da, db = vars(a), vars(b)
    return da.keys() == db.keys() and all(_same_value(da[k], db[k]) for k in da)


def _sample(init, n: int, rng: np.random.Generator) -> np.ndarray:
    """n values of an InitValue: a number, an array, or a Normal / Uniform initializer."""
    from ..initializers import Normal, Uniform
    if isinstance(init, Normal):
        return rng.normal(init.mean, init.sd, n)
    if isinstance(init, Uniform):
        return rng.uniform(init.min, init.max, n)
    if np.isscalar(init):
        return np.full(n, float(init))
    arr = np.asarray(init, dtype=float).ravel()
    if arr.size == 1:
        return np.full(n, float(arr[0]))
    if arr.size != n:
        raise ValueError(f"collapse: an array initialiser of {arr.size} values for {n} synapses")
    return arr


def materialise(conn: Connection, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(pre, post, weight) of every synapse of a connection, flat indices into its source and target."""
    from ..connectivity import Dense, FixedProbability, OneToOne
    c, n_pre, n_post = conn.connectivity, int(np.prod(conn.source().shape)), int(np.prod(conn.target().shape))
    if getattr(c, "pre_ind", None) is not None and getattr(c, "post_ind", None) is not None:
        pre, post = np.asarray(c.pre_ind, np.int64), np.asarray(c.post_ind, np.int64)
    elif isinstance(c, FixedProbability):
        mask = rng.random((n_pre, n_post)) < c.p
        if not c.allow_self_connections and conn.source() is conn.target():
            np.fill_diagonal(mask, False)
        pre, post = np.nonzero(mask)
    elif isinstance(c, Dense):
        pre, post = np.repeat(np.arange(n_pre), n_post), np.tile(np.arange(n_post), n_pre)
    elif isinstance(c, OneToOne):
        pre = post = np.arange(n_pre)
    else:
        raise NotImplementedError(f"collapse: cannot materialise {type(c).__name__} ({conn.name})")
    if not (np.isscalar(c.delay) and float(c.delay) == 0.0):
        raise NotImplementedError(f"collapse: connection delays ({conn.name})")
    return pre, post, _sample(c.weight, len(pre), rng)


def collapse_network(network: Network, groups: Sequence[Sequence[Population]], seed: int = 0):
    """Collapse `network`: every list in `groups` becomes one population (all other populations are copied).

    Returns (new_network, pop_map {old population: PopSlice}, conn_map {old connection: ConnSlice})."""
    rng = np.random.default_rng(seed)
    in_group = {}
    for g in groups:
        g = list(g)
        for p in g:
            if p in in_group:
                raise ValueError(f"collapse: {p.name} in two groups")
            in_group[p] = g
        for p in g[1:]:
            if not _same_object(p.neuron, g[0].neuron):
                raise ValueError(f"collapse: {p.name} and {g[0].name} have different neurons")
            if (p.record_spikes, p.record_spike_events) != (g[0].record_spikes, g[0].record_spike_events):
                raise ValueError(f"collapse: {p.name} and {g[0].name} record differently")
    new = Network(network.default_params)
    pop_map: Dict[Population, PopSlice] = {}
    conn_map: Dict[Connection, ConnSlice] = {}
    with new:
        done = set()
        for p in network.populations:
            if p in done:
                continue
            g = in_group.get(p, [p])
            sizes = [int(np.prod(q.shape)) for q in g]
            merged = len(g) > 1
            np_ = Population(p.neuron, (sum(sizes),) if merged else p.shape, record_spikes=p.record_spikes,
                             record_spike_events=p.record_spike_events,
                             name="+".join(q.name for q in g) if merged else p.name)
            for k, v in vars(p).items():          # extra attributes set by the builder (flags, tags)
                if k not in _STD_POP_ATTRS:
                    setattr(np_, k, v)
            off = 0
            for q, n in zip(g, sizes):
                pop_map[q] = PopSlice(np_, off, n)
                off += n
                done.add(q)
        # connections: materialise, re-index, group
        buckets: Dict[tuple, list] = {}
        order = []
        for c in network.connections:
            src, tgt = pop_map[c.source()], pop_map[c.target()]
            extra = {k: v for k, v in vars(c).items() if k not in _STD_CONN_ATTRS}
            key = (id(src.population), id(tgt.population), type(c.synapse).__name__, c.exc_inh_sign, c.is_feedback,
                   getattr(c, "post_target_var", None), c.max_delay_steps)
            for b in buckets.get(key, []):
                if _same_object(b["synapse"], c.synapse) and b["extra"].keys() == extra.keys() and \
                        all(_same_value(b["extra"][k], extra[k]) for k in extra):
                    b["conns"].append(c)
                    break
            else:
                b = {"synapse": c.synapse, "extra": extra, "conns": [c], "src": src.population, "tgt": tgt.population}
                buckets.setdefault(key, []).append(b)
                order.append(b)
        for b in order:
            pres, posts, ws, spans, n0 = [], [], [], [], 0
            for c in b["conns"]:
                pre, post, w = materialise(c, rng)
                pres.append(pre + pop_map[c.source()].offset)
                posts.append(post + pop_map[c.target()].offset)
                ws.append(w)
                spans.append((c, n0, n0 + len(pre)))
                n0 += len(pre)
            c0 = b["conns"][0]
            nc = Connection(b["src"], b["tgt"], Explicit(np.concatenate(pres), np.concatenate(posts),
                                                         np.concatenate(ws)),
                            synapse=c0.synapse, max_delay_steps=c0.max_delay_steps,
                            feedback_name="fb" if c0.is_feedback else None, exc_inh_sign=c0.exc_inh_sign,
                            target_var=getattr(c0, "post_target_var", None))
            nc.name = c0.name if len(b["conns"]) == 1 else "+".join(c.name for c in b["conns"])
            for k, v in b["extra"].items():
                setattr(nc, k, v)
            for c, a, z in spans:
                conn_map[c] = ConnSlice(nc, a, z)
    return new, pop_map, conn_map


def layer_slices(pop_map: Dict[Population, PopSlice], pops: List[Population]) -> List[slice]:
    """The neuron ranges of `pops` in their collapsed populations."""
    return [slice(pop_map[p].offset, pop_map[p].offset + pop_map[p].size) for p in pops]
