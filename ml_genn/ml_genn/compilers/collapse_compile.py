"""Collapsed compilation (user 2026-12-14: "we are dealing with 1 big RSNN"; the network definition is unchanged).

With ``compiler.collapse = True`` the compiler builds every population's and connection's model exactly as usual, then
merges into one GeNN group:
  * populations whose built neuron models are identical (code, dynamic parameters, EGPs, output variable, recording):
    parameters that differ become per-neuron (read-only) variables, variables are concatenated;
  * connections between the same pair of merged groups whose built postsynaptic and weight-update models are identical:
    their synapses are materialised (index arrays; initialisers sampled in NumPy, same distribution) and concatenated,
    per-synapse variables concatenated, pre / post variables laid out over the merged groups.
Readout and input populations are not merged (nor populations with ``no_collapse``).

The compiled network keeps one entry per ORIGINAL population / connection: merged ones get a view onto their slice of
the group (``PopulationSlice`` / ``ConnectionSlice``), so per-layer code keeps working. Custom updates built after the
groups (optimisers, resets, ...) see one representative per merged group: lists in the compile state are de-duplicated.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from pygenn import (create_neuron_model, create_postsynaptic_model, create_weight_update_model, init_postsynaptic,
                    init_weight_update)

from ..connection import Connection
from ..population import Population
from ..utils.model import NeuronModel


_STD_CONN = {"_source", "_target", "max_delay_steps", "connectivity", "synapse", "name", "post_target_var",
             "is_feedback", "exc_inh_sign"}
_STD_POP = {"neuron", "shape", "_incoming_connections", "_outgoing_connections", "record_spikes",
            "record_spike_events", "name"}


def _role(obj, holders, std):
    """What later compile steps can see of an object: its extra attributes and the compiler / compile-state lists
    and dicts it is in (they decide per-object wiring after the groups exist, e.g. a connection's target variable)."""
    extra = tuple(sorted((k, _canon(v)) for k, v in vars(obj).items() if k not in std))
    member = []
    for h in holders:
        skip = set(getattr(h, "_collapse_build_only", ()))   # read only while the models are built (already in them)
        for k, v in vars(h).items():
            if k in skip:
                continue
            if isinstance(v, (list, tuple)) and any(x is obj or (isinstance(x, tuple) and any(y is obj for y in x))
                                                    for x in v):
                member.append(k)
            elif isinstance(v, dict):
                try:
                    if obj in v:
                        member.append((k, _canon(v[obj])))
                except TypeError:
                    pass
    return extra, tuple(member)


def _canon(v, depth=0):
    """A hashable, address-free description of a model value."""
    if depth > 8:
        return type(v).__name__
    if isinstance(v, (Population, Connection)):
        return (type(v).__name__, v.name)
    if isinstance(v, np.ndarray):
        return ("arr", v.shape, v.dtype.str, v.tobytes())
    if isinstance(v, dict):
        return ("dict",) + tuple(sorted((str(k), _canon(x, depth + 1)) for k, x in v.items()))
    if isinstance(v, (list, tuple)):
        return (type(v).__name__,) + tuple(_canon(x, depth + 1) for x in v)
    if isinstance(v, (set, frozenset)):
        return ("set",) + tuple(sorted(repr(x) for x in v))
    if isinstance(v, (int, float, str, bool, type(None), np.number)):
        return v
    if hasattr(v, "__dict__"):
        return (type(v).__name__, _canon(vars(v), depth + 1))
    return repr(v)


def _is_init(v):
    return hasattr(v, "get_snippet") and not isinstance(v, np.ndarray)


def _values(v, n, rng):
    """n values of a parameter / variable value (number, array or initialiser)."""
    from ..initializers import Normal, Uniform
    if isinstance(v, Normal):
        return rng.normal(v.mean, v.sd, n)
    if isinstance(v, Uniform):
        return rng.uniform(v.min, v.max, n)
    if _is_init(v):
        raise NotImplementedError(f"collapse: cannot sample the initialiser {type(v).__name__}")
    a = np.asarray(v, dtype=float).ravel()
    if a.size == 1:
        return np.full(n, float(a[0]))
    if a.size != n:
        raise ValueError(f"collapse: {a.size} values for {n} elements")
    return a


def _merge_vals(dicts, sizes, rng):
    """One value dict for a merged group: equal values stay, others become concatenated per-element arrays."""
    out = {}
    for name in dicts[0]:
        vals = [d[name] for d in dicts]
        if all(_canon(x) == _canon(vals[0]) for x in vals[1:]):
            out[name] = vals[0]
        else:
            out[name] = np.concatenate([_values(x, n, rng) for x, n in zip(vals, sizes)])
    return out


def _layout(dicts, slices, total, rng):
    """Per-neuron value dicts of several connections laid out over a merged group (each fills its own slice; equal
    values stay scalar)."""
    out = {}
    for name in dicts[0]:
        vals = [d[name] for d in dicts]
        if all(_canon(x) == _canon(vals[0]) for x in vals[1:]):
            out[name] = vals[0]
            continue
        arr = _values(vals[0], total, rng) if not isinstance(vals[0], np.ndarray) else np.zeros(total)
        for x, sl in zip(vals, slices):
            arr[sl] = _values(x, sl.stop - sl.start, rng)
        out[name] = arr
    return out


class _VarSlice:
    def __init__(self, var, sl):
        self._var, self._sl = var, sl

    @property
    def view(self):
        return self._var.view[..., self._sl]

    @property
    def values(self):
        return self._var.values[..., self._sl]

    @values.setter
    def values(self, v):
        full = self._var.values
        full[..., self._sl] = v
        self._var.values = full

    @property
    def current_view(self):
        return self._var.current_view[..., self._sl]

    def __getattr__(self, k):
        return getattr(self._var, k)


class PopulationSlice:
    """An original population inside a merged GeNN neuron group (vars sliced; everything else is the group's)."""
    def __init__(self, group, offset, size):
        self.group, self.offset, self.size = group, offset, size
        self._sl = slice(offset, offset + size)
        self.vars = {k: _VarSlice(v, self._sl) for k, v in group.vars.items()}

    @property
    def num_neurons(self):
        return self.size

    @property
    def spike_recording_data(self):
        out = []
        for t, i in self.group.spike_recording_data:
            m = (i >= self.offset) & (i < self.offset + self.size)
            out.append((t[m], i[m] - self.offset))
        return out

    def __getattr__(self, k):
        return getattr(self.group, k)


class _SynVarSubset:
    def __init__(self, var, idx):
        self._var, self._idx = var, idx

    @property
    def values(self):
        return self._var.values[..., self._idx]

    @values.setter
    def values(self, v):
        full = self._var.values
        full[..., self._idx] = v
        self._var.values = full

    def __getattr__(self, k):
        return getattr(self._var, k)


class ConnectionSlice:
    """An original connection inside a merged GeNN synapse group: its synapses are the group's synapses from its
    source slice to its target slice (vars give .values for them, in the group's synapse order)."""
    def __init__(self, group, src_sl, tgt_sl):
        self.group, self._src, self._tgt = group, src_sl, tgt_sl
        self._idx = None

    def _index(self):
        if self._idx is None:
            pre, post = np.asarray(self.group.get_sparse_pre_inds()), np.asarray(self.group.get_sparse_post_inds())
            self._idx = np.nonzero((pre >= self._src.start) & (pre < self._src.stop)
                                   & (post >= self._tgt.start) & (post < self._tgt.stop))[0]
        return self._idx

    @property
    def vars(self):
        return {k: _SynVarSubset(v, self._index()) for k, v in self.group.vars.items()}

    def get_sparse_pre_inds(self):
        return np.asarray(self.group.get_sparse_pre_inds())[self._index()] - self._src.start

    def get_sparse_post_inds(self):
        return np.asarray(self.group.get_sparse_post_inds())[self._index()] - self._tgt.start

    def __getattr__(self, k):
        return getattr(self.group, k)


def compile_collapsed(compiler, network, genn_model, compile_state, set_dynamic_param, set_egp, set_var_egps,
                      create_local_var_refs):
    """Build and add all groups. Returns (neuron_populations, connection_populations) for create_compiled_network
    (one representative per merged group) and (pop_views, conn_views) for every original population / connection."""
    from ..connectivity import Explicit
    from ..neurons.input import Input
    from ..utils.collapse import materialise
    rng = np.random.default_rng(int(getattr(compiler, "collapse_seed", 0)))
    keep_alive = genn_model.__dict__.setdefault("_collapse_keep_alive", [])
    dt, batch = compiler.dt, compiler.batch_size

    # ---- populations
    built = OrderedDict()
    for pop in network.populations:
        if pop.shape is None:
            raise RuntimeError("All populations need to have a shape before compiling network")
        built[pop] = compiler.build_neuron_model(pop, pop.neuron.get_model(pop, dt, batch), compile_state)
    groups = OrderedDict()
    for pop, nm in built.items():
        mergeable = (getattr(pop.neuron, "readout", None) is None and not isinstance(pop.neuron, Input)
                     and not getattr(pop, "no_collapse", False))
        only = __import__("os").environ.get("COLLAPSE_POPS")   # debug: only these populations may merge
        if only and pop.name not in only.split(","):
            mergeable = False
        key = ((type(pop.neuron).__name__, _canon(nm.model), _canon(tuple(sorted(nm.dynamic_param_names))),
                _canon(nm.egp_vals), nm.output_var_name, tuple(sorted(nm.param_vals)), tuple(sorted(nm.var_vals)),
                pop.record_spikes, pop.record_spike_events, _role(pop, (compiler, compile_state), _STD_POP))
               if mergeable else ("single", id(pop)))
        groups.setdefault(key, []).append(pop)
    merged_names = [[p.name for p in g] for g in groups.values() if len(g) > 1]
    print(f"[collapse] {len(built)} populations -> {len(groups)} groups; merged: {merged_names}")
    if __import__("os").environ.get("COLLAPSE_DEBUG"):   # what keeps identical models apart
        by_model = {}
        for k, pops in groups.items():
            if k[0] != "single":
                by_model.setdefault(k[:-1], []).append((pops, k[-1]))
        for v in by_model.values():
            if len(v) > 1:
                roles = [r for _, r in v]
                diff = set()
                for r in roles[1:]:
                    diff |= set(map(repr, r[1])) ^ set(map(repr, roles[0][1]))
                    if r[0] != roles[0][0]:
                        diff.add("extra attributes")
                print("[collapse] same model, split by:", [p[0].name for p, _ in v], sorted(d[:80] for d in diff)[:8])
    neuron_populations, pop_views, rep_of = {}, {}, {}
    for pops in groups.values():
        sizes = [int(np.prod(p.shape)) for p in pops]
        nms = [built[p] for p in pops]
        nm = NeuronModel(nms[0].model, nms[0].output_var_name,
                         _merge_vals([m.param_vals for m in nms], sizes, rng),
                         _merge_vals([m.var_vals for m in nms], sizes, rng), nms[0].egp_vals)
        nm.dynamic_param_names = nms[0].dynamic_param_names
        if len(pops) > 1:
            dif = [k for k in nm.param_vals if isinstance(nm.param_vals[k], np.ndarray)
                   and not isinstance(nms[0].param_vals[k], np.ndarray)]
            difv = [k for k in nm.var_vals if isinstance(nm.var_vals[k], np.ndarray)
                    and not isinstance(nms[0].var_vals[k], np.ndarray)]
            print(f"[collapse] {[p.name for p in pops]}: per-neuron params {dif}, per-neuron vars {difv}")
        model, pvals, dyn, vvals, egps, vegps = nm.process()
        rep = pops[0]
        name = rep.name if len(pops) == 1 else "M_" + "_".join(p.name for p in pops)[:200]
        genn_nm = create_neuron_model("NeuronModel", **model)
        keep_alive.append(genn_nm)
        gp = genn_model.add_neuron_population(name, sum(sizes), genn_nm, pvals, vvals)
        gp.spike_recording_enabled = rep.record_spikes
        gp.spike_event_recording_enabled = rep.record_spike_events
        set_dynamic_param(dyn, gp.set_param_dynamic)
        set_egp(egps, gp.extra_global_params)
        set_var_egps(vegps, gp.vars)
        neuron_populations[rep] = gp
        off = 0
        for p, n in zip(pops, sizes):
            rep_of[p] = rep
            pop_views[p] = gp if len(pops) == 1 else PopulationSlice(gp, off, n)
            off += n
    span = {}
    for pops in groups.values():
        off = 0
        for p in pops:
            n = int(np.prod(p.shape))
            span[p] = slice(off, off + n)
            off += n
    merged_pop = {p: len(g) > 1 for g in groups.values() for p in g}

    # ---- connections
    cbuilt = OrderedDict()
    for conn in network.connections:
        psm = compiler.build_synapse_model(conn, conn.synapse.get_model(conn, dt, batch), compile_state)
        snip = conn.connectivity.get_snippet(conn, compiler.supported_matrix_type)
        wum = compiler.build_weight_update_model(conn, snip, compile_state)
        cbuilt[conn] = (psm, snip, wum)
    cgroups = OrderedDict()
    for conn, (psm, snip, wum) in cbuilt.items():
        touches = merged_pop[conn.source()] or merged_pop[conn.target()]
        if not touches:
            cgroups[("single", id(conn))] = [conn]
            continue
        key = (id(rep_of[conn.source()]), id(rep_of[conn.target()]),
               _canon(psm.model), _canon(psm.param_vals), _canon(psm.egp_vals), _canon(psm.neuron_var_refs),
               _canon(tuple(sorted(psm.dynamic_param_names))), _canon(wum.model), _canon(wum.param_vals),
               _canon(wum.egp_vals), _canon(wum.pre_neuron_var_refs), _canon(wum.post_neuron_var_refs),
               _canon(tuple(sorted(wum.dynamic_param_names))), tuple(sorted(wum.var_vals)), tuple(sorted(wum.pre_var_vals)),
               tuple(sorted(wum.post_var_vals)), tuple(sorted(psm.var_vals)), _canon(snip.delay), conn.max_delay_steps,
               getattr(conn, "post_target_var", None), conn.is_feedback, conn.exc_inh_sign,
               _role(conn, (compiler, compile_state), _STD_CONN))
        if __import__("os").environ.get("COLLAPSE_SPLIT_CONN"):   # debug: re-index but never merge connections
            key = key + (id(conn),)
        cgroups.setdefault(key, []).append(conn)
    print(f"[collapse] {len(cbuilt)} connections -> {len(cgroups)} synapse groups")
    _FIELDS = ("src", "tgt", "psm model", "psm params", "psm egps", "psm refs", "psm dyn", "wum model", "wum params",
               "wum egps", "wum pre refs", "wum post refs", "wum dyn", "wum vars", "wum pre vars", "wum post vars",
               "psm vars", "delay", "max delay", "post_target_var", "is_feedback", "exc_inh_sign", "role")
    split_by = {}
    pair_keys = {}
    for k in cgroups:
        if k[0] != "single":
            pair_keys.setdefault(k[:2], []).append(k)
    for ks in pair_keys.values():
        for k in ks[1:]:
            for i, (a, b) in enumerate(zip(ks[0], k)):
                if a != b:
                    split_by[_FIELDS[i]] = split_by.get(_FIELDS[i], 0) + 1
                    if __import__("os").environ.get("COLLAPSE_DEBUG") and _FIELDS[i] in ("role", "wum model"):
                        if _FIELDS[i] == "role":
                            d = sorted(repr(x)[:60] for x in set(a[0] + a[1]) ^ set(b[0] + b[1]))
                        else:
                            d = sorted(repr(x)[:60] for x in set(map(repr, a)) ^ set(map(repr, b)))[:4]
                        print(f"[collapse] {cgroups[ks[0]][0].name} vs {cgroups[k][0].name}: {_FIELDS[i]} {d[:6]}")
    print(f"[collapse] same (source, target) group pairs split by: {split_by}")
    connection_populations, conn_views, crep_of = {}, {}, {}
    for conns in cgroups.values():
        c0 = conns[0]
        psm0, snip0, wum0 = cbuilt[c0]
        pre_g, post_g = neuron_populations[rep_of[c0.source()]], neuron_populations[rep_of[c0.target()]]
        if len(conns) == 1 and not (merged_pop[c0.source()] or merged_pop[c0.target()]):
            psm, wum, snip = psm0, wum0, snip0
        else:
            pres, posts, n_syn, wdicts = [], [], [], []
            for c in conns:
                psm_c, snip_c, wum_c = cbuilt[c]
                if snip_c.pre_ind is not None and snip_c.post_ind is not None:
                    pre, post = np.asarray(snip_c.pre_ind, np.int64), np.asarray(snip_c.post_ind, np.int64)
                else:
                    pre, post, _ = materialise(c, rng)
                pres.append(pre + span[c.source()].start)
                posts.append(post + span[c.target()].start)
                n_syn.append(len(pre))
                wdicts.append(wum_c.var_vals)
            pre_all, post_all = np.concatenate(pres), np.concatenate(posts)
            wvars = _merge_vals(wdicts, n_syn, rng)
            # every per-synapse value must be per synapse (an equal initialiser is sampled per synapse too)
            wvars = {k: (_values(v, len(pre_all), rng) if _is_init(v) else v) for k, v in wvars.items()}
            n_pre = int(sum(int(np.prod(p.shape)) for p in groups[[k for k, g in groups.items()
                                                                   if c0.source() in g][0]]))
            n_post = int(sum(int(np.prod(p.shape)) for p in groups[[k for k, g in groups.items()
                                                                    if c0.target() in g][0]]))
            pre_v = _layout([cbuilt[c][2].pre_var_vals for c in conns], [span[c.source()] for c in conns], n_pre, rng)
            post_v = _layout([cbuilt[c][2].post_var_vals for c in conns], [span[c.target()] for c in conns],
                             n_post, rng)
            psm_v = _layout([cbuilt[c][0].var_vals for c in conns], [span[c.target()] for c in conns], n_post, rng)
            from ..utils.model import SynapseModel, WeightUpdateModel
            psm = SynapseModel(psm0.model, psm0.param_vals, psm_v, psm0.egp_vals, psm0.neuron_var_refs)
            psm.dynamic_param_names = psm0.dynamic_param_names
            wum = WeightUpdateModel(wum0.model, wum0.param_vals, wvars, pre_v, post_v, wum0.egp_vals,
                                    wum0.pre_neuron_var_refs, wum0.post_neuron_var_refs)
            wum.dynamic_param_names = wum0.dynamic_param_names
            snip = Explicit(pre_all, post_all, 0.0, snip0.delay if np.isscalar(snip0.delay) else 0).get_snippet(
                c0, compiler.supported_matrix_type)
            snip = snip._replace(pre_ind=pre_all, post_ind=post_all)
        (psm_m, psm_p, psm_dyn, psm_vv, psm_egp, psm_vegp, psm_refs) = psm.process()
        (wum_m, wum_p, wum_dyn, wum_vv, wum_egp, wum_vegp, wum_pre, wum_post, wum_pre_refs,
         wum_post_refs) = wum.process()
        psm_refs = create_local_var_refs(psm_refs, post_g)
        wum_pre_refs = create_local_var_refs(wum_pre_refs, pre_g)
        wum_post_refs = create_local_var_refs(wum_post_refs, post_g)
        name = c0.name if len(conns) == 1 else "M_" + "_".join(c.name for c in conns)[:200]
        genn_wum = create_weight_update_model("WeightUpdateModel", **wum_m)
        genn_psm = create_postsynaptic_model("PostsynapticModel", **psm_m)
        keep_alive += [genn_wum, genn_psm]     # pygenn needs the custom models alive until the model is built
        gs = genn_model.add_synapse_population(
            name, snip.matrix_type, pre_g, post_g,
            init_weight_update(genn_wum, wum_p, wum_vv, wum_pre, wum_post, wum_pre_refs, wum_post_refs),
            init_postsynaptic(genn_psm, psm_p, psm_vv, psm_refs),
            snip.snippet)
        compiler.apply_delay(gs, c0, snip.delay, compile_state)
        if snip.pre_ind is not None and snip.post_ind is not None:
            gs.set_sparse_connections(snip.pre_ind, snip.post_ind)
        set_dynamic_param(wum_dyn, gs.set_wu_param_dynamic)
        set_dynamic_param(psm_dyn, gs.set_ps_param_dynamic)
        set_egp(wum_egp, gs.extra_global_params)
        set_egp(psm_egp, gs.psm_extra_global_params)
        set_var_egps(wum_vegp, gs.vars)
        set_var_egps(psm_vegp, gs.psm_vars)
        connection_populations[c0] = gs
        for c in conns:
            crep_of[c] = c0
            conn_views[c] = gs if len(conns) == 1 and not (merged_pop[c.source()] or merged_pop[c.target()]) \
                else ConnectionSlice(gs, span[c.source()], span[c.target()])
    # GeNN tells a synapse group's pre side from its post side by "neuron group == source", so two self-connections
    # (which merging makes out of forward links) get their postsynaptic updates fused by the PRE criteria -> wrong
    # fusion (missing arrays at load). Pre/post weight-update fusion is turned off when that can happen.
    self_conns = {}
    for c0 in connection_populations:
        if rep_of[c0.source()] is rep_of[c0.target()]:
            self_conns[rep_of[c0.source()]] = self_conns.get(rep_of[c0.source()], 0) + 1
    genn_model.__dict__["_collapse_no_wu_fuse"] = any(n > 1 for n in self_conns.values())
    _dedupe_state(compile_state, rep_of, crep_of)
    _dedupe_state(compiler, rep_of, crep_of)
    return (_AliasDict(neuron_populations, rep_of), _AliasDict(connection_populations, crep_of), pop_views,
            conn_views, rep_of, crep_of)


class _AliasDict(dict):
    """The representatives' groups; an original population / connection looks up its representative's group (it is
    not iterated, so per-group custom updates are made once)."""
    def __init__(self, d, rep):
        super().__init__(d)
        self._rep = rep

    def __missing__(self, k):
        r = self._rep.get(k)
        if r is None or r is k:
            raise KeyError(k)
        return self[r]

    def __contains__(self, k):
        return dict.__contains__(self, k) or (self._rep.get(k) is not None and dict.__contains__(self, self._rep[k]))


def _dedupe_state(state, rep_of, crep_of):
    """Point the compile state's population / connection lists and dict keys at the representatives (once each)."""
    def m(x):
        if isinstance(x, Population):
            return rep_of.get(x, x)
        if isinstance(x, Connection):
            return crep_of.get(x, x)
        if isinstance(x, tuple):
            return tuple(m(y) for y in x)
        return x
    for k, v in list(vars(state).items()):
        if isinstance(v, list):
            seen, out = set(), []
            for x in v:
                y = m(x)
                key = id(y) if not isinstance(y, tuple) else tuple(id(z) for z in y)
                if key not in seen:
                    seen.add(key)
                    out.append(y)
            setattr(state, k, out)
