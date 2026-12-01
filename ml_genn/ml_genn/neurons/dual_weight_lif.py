from __future__ import annotations

import numpy as np

from typing import TYPE_CHECKING
from .neuron import Neuron
from ..utils.model import NeuronModel
from ..utils.value import InitValue, ValueDescriptor

if TYPE_CHECKING:
    from .. import Population

from ..utils.decorators import network_default_params


class DualWeightLIF(Neuron):
    """Two leaky integrators sharing one spike: a voltage LIF and a threshold integrator.

        V <- Alpha V + I_V,        M <- clip(AlphaM M + I_M, MMin, MMax),        z = H(V - (Vthresh - M)),

    with a relative reset of V (M has no threshold and no reset of its own). The voltage synapses add to V (Isyn);
    the threshold synapses (connections with ``is_threshold``) add to M (ISynM). Every synapse kind decides by its
    sign whether it writes (M up: easier to fire) or forgets / suppresses (M down). M does not depend on the
    neuron's own spikes, so the exact eligibilities are presynaptic: psi * xbar_V for voltage synapses (xbar
    filtered with Alpha) and psi * xbar_M for threshold synapses (filtered with AlphaM), psi = psi(V - Vthresh + M).

    The e-prop compiler uses the threshold Vthresh - M wherever an ALIF neuron's Vthresh + Beta A appears."""

    v_thresh = ValueDescriptor("Vthresh")
    v_reset = ValueDescriptor("Vreset")
    v = ValueDescriptor("V")
    m = ValueDescriptor("M")
    tau_mem = ValueDescriptor(("Alpha", lambda val, dt: np.exp(-dt / val)))
    tau_thr = ValueDescriptor(("AlphaM", lambda val, dt: np.exp(-dt / val)))
    tau_refrac = ValueDescriptor("TauRefrac")
    m_min = ValueDescriptor("MMin")
    m_max = ValueDescriptor("MMax")

    @network_default_params
    def __init__(self, v_thresh: InitValue = 1.0, v_reset: InitValue = 0.0, v: InitValue = 0.0, m: InitValue = 0.0,
                 tau_mem: InitValue = 20.0, tau_thr: InitValue = 300.0, tau_refrac: InitValue = None,
                 m_min: InitValue = -1.0, m_max: InitValue = 0.9, relative_reset: bool = True,
                 integrate_during_refrac: bool = True, readout=None):
        super(DualWeightLIF, self).__init__(readout)
        self.v_thresh = v_thresh
        self.v_reset = v_reset
        self.v = v
        self.m = m
        self.tau_mem = tau_mem
        self.tau_thr = tau_thr
        self.tau_refrac = tau_refrac
        self.m_min = m_min
        self.m_max = m_max
        self.relative_reset = relative_reset
        self.integrate_during_refrac = integrate_during_refrac

    def get_model(self, population: Population, dt: float, batch_size: int) -> NeuronModel:
        m_update = "M = fmin(MMax, fmax(MMin, AlphaM * M + ISynM));"
        genn_model = {
            "vars": [("V", "scalar"), ("M", "scalar"), ("TdE", "scalar")],
            "params": [("Vthresh", "scalar"), ("Vreset", "scalar"), ("Alpha", "scalar"), ("AlphaM", "scalar"),
                       ("MMin", "scalar"), ("MMax", "scalar")],
            "additional_input_vars": [("ISynM", "scalar", 0.0)],
            "threshold_condition_code": "V >= (Vthresh - M)",
            "reset_code": "V -= (Vthresh - Vreset);" if self.relative_reset else "V = Vreset;"}
        # the integration line is kept verbatim ("V = Alpha * V + Isyn;") so the compiler's edits of the input apply
        if self.tau_refrac is not None:
            genn_model["vars"].append(("RefracTime", "scalar"))
            genn_model["params"].append(("TauRefrac", "scalar"))
            if self.integrate_during_refrac:
                genn_model["sim_code"] = f"""
                if (RefracTime > 0.0) {{
                    RefracTime -= dt;
                }}
                V = Alpha * V + Isyn;
                {m_update}
                """
            else:
                genn_model["sim_code"] = f"""
                if (RefracTime > 0.0) {{
                    RefracTime -= dt;
                    V = Alpha * V;
                }}
                else {{
                    V = Alpha * V + Isyn;
                }}
                {m_update}
                """
            genn_model["reset_code"] += "\nRefracTime = TauRefrac;"
            genn_model["threshold_condition_code"] += " && RefracTime <= 0.0"
        else:
            genn_model["sim_code"] = f"""
                V = Alpha * V + Isyn;
                {m_update}
                """
        var_vals = {"TdE": 0.0}
        if self.tau_refrac is not None:
            var_vals["RefracTime"] = 0.0
        return NeuronModel.from_val_descriptors(genn_model, "V", self, dt, var_vals=var_vals)
