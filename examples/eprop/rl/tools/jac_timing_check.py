"""Device check of the flip-effect timing (2026-12-17, user: "make sure all the conditions are satisfied").

RL_JAC_TIMING=N (run_headless, any backend): for the first N steps, after every step the host pulls every jacobian
population's JacM, JacSig, JacZ, JacC / JacCs and JacBack and the weights (g, or What) of every forward connection
that sends the backward scalar, and recomputes the Back each neuron received:

    Back_j(s) = sum_k Delta(M_k(s-1), w_kj, z_j) C_k(s-1),
    Delta = Phi((M + w (1 - z)) / sigma) - Phi((M - w z) / sigma),

with z_j the source spike that is IN the target's margin M_k(s-1) (the spike of step s-2: GeNN runs the synapse update
before the neuron update) - "aligned" - and, for comparison, with the spike of step s-1 - "stale" (the timing before
2026-12-17). It prints the relative error of both against the device's JacBack and exits. Only instantaneous flip
effects are checked (jacobian_tag_decay 0); weights that changed during the step add a small error."""
import os
import sys

import numpy as np
from scipy.special import erfc


def _vals(gp, name):
    gp.vars[name].pull_from_device()
    return np.asarray(gp.vars[name].values, dtype=np.float64).reshape(-1).copy()


def _weights(sg, name, n_pre, n_post):
    """dense (n_pre, n_post) matrix of a synapse group's variable (0 where there is no synapse)"""
    from pygenn import SynapseMatrixConnectivity
    sg.vars[name].pull_from_device()
    v = np.asarray(sg.vars[name].values, dtype=np.float64).reshape(-1)
    if not (sg.matrix_type & SynapseMatrixConnectivity.SPARSE):
        return v.reshape(n_pre, n_post).copy()
    sg.pull_connectivity_from_device()
    w = np.zeros((n_pre, n_post))
    w[np.asarray(sg.get_sparse_pre_inds()), np.asarray(sg.get_sparse_post_inds())] = v
    return w


class JacTimingCheck:
    def __init__(self, compiled_net, steps):
        self.cn, self.steps, self.n = compiled_net, int(steps), 0
        self.conns = []
        for c, sg in compiled_net.connection_populations.items():
            if not getattr(c, "jac_back", False):
                continue
            if "JacT" in sg.vars:
                print(f"[jac_timing] {c.name}: held flip effect (tag decay), not checked", flush=True)
                continue
            src, tgt = compiled_net.neuron_populations[c.source()], compiled_net.neuron_populations[c.target()]
            w = "What" if "What" in sg.vars else "g"
            self.conns.append((c.name, sg, src, tgt, w))
        self.pops = {}
        for _, _, src, tgt, _ in self.conns:
            for gp in (src, tgt):
                self.pops[gp.name] = gp
        self.hist = []     # snapshots after each step
        self.err = {"aligned": [], "stale": []}
        self.norm = []
        print(f"[jac_timing] checking {len(self.conns)} connections over {self.steps} steps", flush=True)

    def _snap(self):
        snap = {}
        for name, gp in self.pops.items():
            d = {k: _vals(gp, k) for k in ("JacM", "JacSig", "JacZ") if k in gp.vars}
            d["C"] = _vals(gp, "JacCs" if "JacCs" in gp.vars else "JacC")
            if "JacBack" in gp.vars:
                d["Back"] = _vals(gp, "JacBack")
            snap[name] = d
        for cname, sg, src, tgt, w in self.conns:
            snap[cname] = _weights(sg, w, len(snap[src.name]["JacZ"]), len(snap[tgt.name]["JacM"]))
        return snap

    def after_step(self):
        self.hist.append(self._snap())
        self.hist = self.hist[-3:]
        self.n += 1
        if len(self.hist) == 3:
            s2, s1, s0 = self.hist   # s0: now, s1: one step before, s2: two steps before
            pred = {"aligned": {}, "stale": {}}
            for cname, sg, src, tgt, w in self.conns:
                W = s1[cname]                                  # (pre, post)
                M, sig, C = s1[tgt.name]["JacM"], s1[tgt.name]["JacSig"], s1[tgt.name]["C"]
                for kind, z in (("aligned", s2[src.name]["JacZ"]), ("stale", s1[src.name]["JacZ"])):
                    jr = 0.70710678 / sig[None, :]
                    up = M[None, :] + W * (1.0 - z[:, None])
                    dn = M[None, :] - W * z[:, None]
                    d = 0.5 * erfc(-up * jr) - 0.5 * erfc(-dn * jr)
                    d[W == 0] = 0.0
                    p = pred[kind].setdefault(src.name, np.zeros_like(z))
                    p += d @ C
            for kind in pred:
                for name, p in pred[kind].items():
                    if "Back" in s0[name]:
                        self.err[kind].append(float(np.sum((s0[name]["Back"] - p) ** 2)))
                        if kind == "aligned":
                            self.norm.append(float(np.sum(s0[name]["Back"] ** 2)))
        if self.n >= self.steps:
            den = sum(self.norm) + 1e-300
            for kind in ("aligned", "stale"):
                print(f"[jac_timing] {kind}: relative error |Back - predicted|^2 / |Back|^2 = "
                      f"{sum(self.err[kind]) / den:.3e}", flush=True)
            print(f"[jac_timing] sum Back^2 {den:.3e} over {len(self.norm)} population-steps", flush=True)
            sys.exit(0)


def install(compiled_net):
    steps = os.environ.get("RL_JAC_TIMING")
    if not steps:
        return
    chk = JacTimingCheck(compiled_net, steps)
    orig = compiled_net.step_time

    def step_time(*a, **k):
        r = orig(*a, **k)
        chk.after_step()
        return r
    compiled_net.step_time = step_time
