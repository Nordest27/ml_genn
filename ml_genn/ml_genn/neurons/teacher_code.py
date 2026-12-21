from __future__ import annotations

import numpy as np

from typing import TYPE_CHECKING
from .neuron import Neuron
from ..utils.model import NeuronModel

if TYPE_CHECKING:
    from .. import Population


class TeacherCode(Neuron):
    """The teacher's code unit (user 2026-12-21): a fixed random sparse expansion of the input, as the mini_table_toy
    "rfx" teacher, built from neurons. A leaky integrator of its (static, random) input with a homeostatic threshold:
    every step the threshold moves toward the rate target (Th += ThEta (z - Target)), so each unit fires on the inputs
    that drive it most - a sparse, nonlinear code without a global k-winners-take-all. Xtr is the unit's spike trace
    (decay exp(-1 / TauTr), +1 per spike), read by the teacher synapses onto the output neurons. No learning
    signal, no pseudo-derivative: the compiler adds no rule code.

    Args:
        tau_mem:  membrane time constant [timesteps]
        tau_tr:   spike-trace time constant [timesteps]
        target:   target spikes per timestep (sparsity)
        th_eta:   threshold adaptation rate
        th0:      initial threshold
    """

    def __init__(self, tau_mem: float = 10.0, tau_tr: float = 20.0, target: float = 0.01, th_eta: float = 0.01,
                 th0: float = 1.0, readout=None, **kwargs):
        super(TeacherCode, self).__init__(readout, **kwargs)
        self.tau_mem, self.tau_tr, self.target = float(tau_mem), float(tau_tr), float(target)
        self.th_eta, self.th0 = float(th_eta), float(th0)

    def get_model(self, population: Population, dt: float, batch_size: int) -> NeuronModel:
        genn_model = {
            "vars": [("V", "scalar"), ("Th", "scalar"), ("Xtr", "scalar"), ("Z", "scalar")],
            "params": [("Alpha", "scalar"), ("Beta", "scalar"), ("Target", "scalar"), ("ThEta", "scalar")],
            "sim_code": """
                Xtr *= Beta;
                V = Alpha * V + Isyn;
                Th += ThEta * (Z - Target);
                Z = 0.0;
                """,
            "threshold_condition_code": "V >= Th",
            "reset_code": "V = 0.0; Xtr += 1.0; Z = 1.0;"}
        return NeuronModel(genn_model, "V",
                           {"Alpha": float(np.exp(-dt / self.tau_mem)), "Beta": float(np.exp(-dt / self.tau_tr)),
                            "Target": self.target, "ThEta": self.th_eta},
                           {"V": 0.0, "Th": self.th0, "Xtr": 0.0, "Z": 0.0})
