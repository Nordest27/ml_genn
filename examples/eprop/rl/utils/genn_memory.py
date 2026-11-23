"""Estimate the device memory a GeNN model will allocate, per group, from its description (after ml_genn's
compile(), before build / load), so that network size can be planned without running out of GPU memory.

Counted (CUDA backend, batch size 1):
  * synapse groups: per-synapse variables (SPARSE: num_pre x max_connections, padded rows; DENSE: num_pre x num_post),
    the sparse indices (uint32, or uint16 with narrow_sparse_ind) and row lengths, the column-major remap built for
    postsynaptic learning (num_post x max_source_connections), presynaptic / postsynaptic WU variables and the
    postsynaptic model's variables and input buffer;
  * custom WU updates (optimiser moments etc.): one per-synapse array per variable, shaped like their synapse group;
  * neuron groups: one value per neuron per variable (plus spike buffers).
Not counted: random-number states (one curandState, 48 bytes, per neuron / per synapse group thread for groups that
draw random numbers), recording buffers, extra global parameters and the CUDA context (~300-500 MB). The estimate is
therefore a lower bound; compare it with the free memory the device reports.
"""
from collections import defaultdict

import numpy as np

_BYTES = {"float": 4, "scalar": 4, "double": 8, "int": 4, "unsigned int": 4, "uint32_t": 4, "int32_t": 4,
          "bool": 1, "uint8_t": 1, "int8_t": 1, "uint16_t": 2, "int16_t": 2, "timepoint": 4}


def _nbytes(var_type, scalar_bytes=4):
    t = str(var_type).strip()
    if t == "scalar":
        return scalar_bytes
    return _BYTES.get(t, 4)


def _var_types(model_vars):
    """{name: type} from a pygenn model's var list (objects with .name/.type or (name, type) tuples)."""
    out = {}
    for v in model_vars:
        if hasattr(v, "name"):
            out[v.name] = v.type
        else:
            out[v[0]] = v[1]
    return out


def _sg_model_vars(sg):
    wu = sg.wu_initialiser.snippet if hasattr(sg, "wu_initialiser") else None
    try:
        return (_var_types(wu.get_vars()), _var_types(wu.get_pre_vars()), _var_types(wu.get_post_vars()))
    except Exception:
        return ({k: "scalar" for k in getattr(sg, "vars", {})}, {k: "scalar" for k in getattr(sg, "pre_vars", {})},
                {k: "scalar" for k in getattr(sg, "post_vars", {})})


def _num(pop):
    return int(pop.num_neurons) if hasattr(pop, "num_neurons") else int(np.prod(pop.shape))


def synapse_shape(sg):
    """(num_pre, num_post, stored synapses per presynaptic row, matrix kind)."""
    n_pre, n_post = _num(sg.src), _num(sg.trg)
    mt = str(sg.matrix_type)
    if "SPARSE" in mt:
        row = int(sg.max_connections)
        if row <= 0 or row > n_post:          # not yet known: fall back to the explicit connections, if any
            row = n_post
        return n_pre, n_post, row, "SPARSE"
    if "DENSE" in mt:
        return n_pre, n_post, n_post, "DENSE"
    return n_pre, n_post, 0, mt                  # procedural / toeplitz: no per-synapse storage


def estimate(genn_model, scalar_bytes=4):
    """Returns a list of rows {group, kind, n_pre, n_post, row, bytes, detail}, one per group."""
    rows = []
    sg_slots = {}
    for name, sg in genn_model.synapse_populations.items():
        n_pre, n_post, row, kind = synapse_shape(sg)
        slots = n_pre * row
        sg_slots[name] = slots
        wu, wpre, wpost = _sg_model_vars(sg)
        b_syn = sum(_nbytes(t, scalar_bytes) for t in wu.values()) * slots
        b_ind = 0
        if kind == "SPARSE":
            ind_bytes = 2 if getattr(sg, "narrow_sparse_ind_enabled", False) else 4
            b_ind = slots * ind_bytes + n_pre * 4
            # column-major remap for postsynaptic learning (learn_post code)
            try:
                learn_post = bool(sg.wu_initialiser.snippet.get_post_spike_syn_code().strip())
            except Exception:
                learn_post = False
            if learn_post:
                col = int(getattr(sg, "max_source_connections", 0) or n_pre)
                b_ind += n_post * col * 4 + n_post * 4
        b_pp = sum(_nbytes(t, scalar_bytes) for t in wpre.values()) * n_pre \
            + sum(_nbytes(t, scalar_bytes) for t in wpost.values()) * n_post + n_post * scalar_bytes
        rows.append(dict(group=name, kind=f"syn/{kind}", n_pre=n_pre, n_post=n_post, row=row,
                         bytes=b_syn + b_ind + b_pp,
                         detail=f"{len(wu)} syn vars x {slots:,} slots = {b_syn / 2**20:.1f} MB, "
                                f"indices {b_ind / 2**20:.1f} MB"))
    for name, cu in getattr(genn_model, "custom_updates", {}).items():
        try:
            cvars = _var_types(cu.model.get_vars())
        except Exception:
            cvars = {k: "scalar" for k in getattr(cu, "vars", {})}
        vb = sum(_nbytes(t, scalar_bytes) for t in cvars.values())
        sg = getattr(cu, "synapse_group", None)
        if sg is not None:                       # custom WU update (optimiser moments etc.): per-synapse arrays
            slots = sg_slots.get(sg.name, 0)
            rows.append(dict(group=name, kind="custom_wu", n_pre=0, n_post=0, row=0, bytes=vb * slots,
                             detail=f"{len(cvars)} vars on {sg.name}"))
        else:
            n = int(getattr(cu, "num_neurons", 0) or 0)
            rows.append(dict(group=name, kind="custom", n_pre=0, n_post=0, row=0, bytes=vb * n,
                             detail=f"{len(cvars)} vars"))
    for name, ng in genn_model.neuron_populations.items():
        n = int(ng.num_neurons)
        try:
            nvars = _var_types(ng.model.get_vars())
        except Exception:
            nvars = {k: "scalar" for k in getattr(ng, "vars", {})}
        b = sum(_nbytes(t, scalar_bytes) for t in nvars.values()) * n + 2 * 4 * n
        rows.append(dict(group=name, kind="neuron", n_pre=n, n_post=0, row=0, bytes=b, detail=f"{len(nvars)} vars"))
    return rows


def report(genn_model, top=25, file=None):
    """Prints a summary by kind and the largest groups; returns the total in bytes."""
    rows = estimate(genn_model)
    total = sum(r["bytes"] for r in rows)
    by_kind = defaultdict(int)
    for r in rows:
        by_kind[r["kind"]] += r["bytes"]
    p = (lambda *a: print(*a, file=file, flush=True))
    p(f"[memory] estimated device memory {total / 2**30:.2f} GB in {len(rows)} groups "
      f"(lower bound: no RNG states / recording / CUDA context)")
    for k, b in sorted(by_kind.items(), key=lambda kv: -kv[1]):
        p(f"[memory]   {k:14s} {b / 2**20:10.1f} MB")
    p(f"[memory] largest groups:")
    for r in sorted(rows, key=lambda r: -r["bytes"])[:top]:
        p(f"[memory]   {r['bytes'] / 2**20:9.1f} MB  {r['kind']:12s} {r['group'][:60]:60s} {r['detail']}")
    return total
