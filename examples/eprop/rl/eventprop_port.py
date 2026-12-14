"""Port of a Snake run's network to ml_genn's EventProp compiler (offline, batched, exact gradients): the ceiling
baseline (user 2026-12-14). The network is built by our own builder from the run's config (same populations, E/I,
connectivity, weights, fields, motor pools); only the models are swapped:
    hidden ALIF -> LIF (same threshold, tau_mem, refractory period; EventProp has no adaptation),
    every synapse -> Exponential(tau_syn) (EventProp's synapse model),
    policy head -> LeakyIntegrate with an avg_var readout (softmax cross-entropy on the mean V over the move;
                   sum_var saturates the softmax: logit spread ~6 at the start = no exploration),
    value head  -> LeakyIntegrate with a var readout (per-timestep MSE),
    feedback-only connections (feedback_name set: e.g. the TD-error transport) removed.
Usage (compile test): RL_CONFIG=cfg.json python rl/eventprop_port.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml_genn.neurons import LeakyIntegrate, LeakyIntegrateFire, AdaptiveLeakyIntegrateFire  # noqa: E402
from ml_genn.synapses import Exponential  # noqa: E402

TAU_SYN = float(os.environ.get("EP_TAU_SYN", 5.0))


def build(hp):
    from rl import envs
    from rl.agent import network as netspec
    from ml_genn.compilers.eprop_compiler import default_params
    vr = hp["visible_range"]
    input_shape = (vr * 4, vr * 4, 3)
    n_act = envs.num_actions(hp, vector_decoder=False)
    spec = netspec.spec_from_hparams(hp, input_shape, n_act, channels=3)
    return netspec.build_network(spec, default_params), input_shape, n_act


def _lif(n):
    tr = getattr(n, "tau_refrac", None)
    return LeakyIntegrateFire(v_thresh=n.v_thresh, v_reset=getattr(n, "v_reset", 0.0), tau_mem=n.tau_mem,
                              tau_refrac=tr, relative_reset=False, integrate_during_refrac=False)


def convert(built, tau_syn=TAU_SYN):
    """Swap the models in place; returns (network, input, policy, value, removed connection names)."""
    net = built.network
    removed = []
    for c in list(net.connections):
        if getattr(c, "is_feedback", False) or c.source() in (built.policy, built.value):
            net.connections.remove(c)
            for pop, lst in ((c.source(), "_outgoing_connections"), (c.target(), "_incoming_connections")):
                setattr(pop, lst, [x for x in getattr(pop, lst) if (x() if callable(x) else x) is not c])
            removed.append(c.name)
    for p in net.populations:
        n = p.neuron
        if p is built.policy:
            p.neuron = LeakyIntegrate(tau_mem=n.tau_mem, bias=0.0, readout=os.environ.get("EP_POLICY_READOUT", "avg_var"))
        elif p is built.value:
            p.neuron = LeakyIntegrate(tau_mem=n.tau_mem, bias=0.0, readout="var")
        elif p is built.input:
            pass
        elif isinstance(n, LeakyIntegrateFire.__mro__[0]) or hasattr(n, "v_thresh"):
            p.neuron = _lif(n)
        else:
            raise NotImplementedError(f"{p.name}: no EventProp port for {type(n).__name__}")
    for c in net.connections:
        c.synapse = Exponential(tau_syn)
    return net, built.input, built.policy, built.value, removed


if __name__ == "__main__":
    from rl import config
    from ml_genn.compilers import EventPropCompiler
    hp = config.load(local=False)
    built, input_shape, n_act = build(hp)
    net, inp, pol, val, removed = convert(built)
    print(f"[port] {len(net.populations)} populations, {len(net.connections)} connections, removed {removed}")
    for p in net.populations:
        print(f"  {p.name} {type(p.neuron).__name__} {p.shape}")
    compiler = EventPropCompiler(example_timesteps=int(hp["move_steps"]),
                                 losses={pol: "sparse_categorical_crossentropy", val: "mean_square_error"},
                                 optimiser="adam", batch_size=32, max_spikes=60)
    cn = compiler.compile(net, name="ep_port_test")
    print("[port] compiled")
