from __future__ import annotations

import numpy as np

from typing import TYPE_CHECKING
from .neuron import Neuron
from ..utils.model import NeuronModel
from ..utils.value import InitValue, ValueDescriptor

if TYPE_CHECKING:
    from .. import Population

from ..utils.decorators import network_default_params


class LatchLIF(Neuron):
    """LIF neuron with a self-latch P in its threshold, whose gain kappa sets the neuron's regime:

        Vd <- Alpha Vd + I                                   (the reset-free input drive, a dendritic-plateau gate)
        P  <- Rho P + (1 - Rho) sigmoid((Vd + Kappa P_old - ThetaP) / S)
        V  <- Alpha V + I,   z = H(V - (Vthresh - Kappa P_old)),   relative reset of V only

    Kappa < 0: depolarisation raises the threshold (resists sustained firing, ALIF-like); 0 < Kappa below the latch
    value: a fading excitability memory; Kappa above it (~0.55-0.6 with ThetaP 0.45, S 0.05, tau_p 30 and a one-move
    write): bistable, a remembering cell switched on by excitation and off by inhibition. Kappa is a per-neuron
    variable (set it, or draw it at random). Phi = sigmoid' / S is exported for the exact eligibility
    (e = psi (xbar + Kappa epsP), epsP <- (Rho + (1 - Rho) Kappa Phi) epsP + (1 - Rho) Phi xbar).
    Vd takes exactly the input V receives: it is updated from V's change across the integration line, so every edit
    the compiler makes to that line (noise, intrinsic plasticity, inhibition channel) reaches both."""

    v_thresh = ValueDescriptor("Vthresh")
    v_reset = ValueDescriptor("Vreset")
    v = ValueDescriptor("V")
    kappa = ValueDescriptor("Kappa")
    tau_mem = ValueDescriptor(("Alpha", lambda val, dt: np.exp(-dt / val)))
    tau_p = ValueDescriptor(("Rho", lambda val, dt: np.exp(-dt / val)))
    tau_refrac = ValueDescriptor("TauRefrac")
    theta_p = ValueDescriptor("ThetaP")
    s = ValueDescriptor("S")

    @network_default_params
    def __init__(self, v_thresh: InitValue = 1.0, v_reset: InitValue = 0.0, v: InitValue = 0.0,
                 kappa: InitValue = 0.0, tau_mem: InitValue = 20.0, tau_p: InitValue = 30.0,
                 theta_p: InitValue = 0.45, s: InitValue = 0.05, tau_refrac: InitValue = None,
                 relative_reset: bool = True, integrate_during_refrac: bool = True, learn: dict = None,
                 readout=None):
        super(LatchLIF, self).__init__(readout)
        # learn: per-neuron learning of Kappa (dict: eta, sigma, eprop, drift, gradient, lam, k_min, k_max); the
        # threshold then uses Kappa + sigma * KXi (KXi a fresh normal sample per step) and the compiler appends the
        # update (neuron_logic.add_latch_kappa_learning). None: Kappa fixed and the model is unchanged.
        self.learn = dict(learn) if learn else None
        self.v_thresh = v_thresh
        self.v_reset = v_reset
        self.v = v
        self.kappa = kappa
        self.tau_mem = tau_mem
        self.tau_p = tau_p
        self.theta_p = theta_p
        self.s = s
        self.tau_refrac = tau_refrac
        self.relative_reset = relative_reset
        self.integrate_during_refrac = integrate_during_refrac

    def get_model(self, population: Population, dt: float, batch_size: int) -> NeuronModel:
        # P and Phi from the state before this step's integration (as the plateau neuron); the threshold uses that P
        pre = """
                const scalar uP = (Vd + Kappa * P - ThetaP) / S;
                const scalar sgP = 1.0 / (1.0 + exp(-uP));
                Phi = sgP * (1.0 - sgP) / S;
                PThr = P;
                P = Rho * P + (1.0 - Rho) * sgP;
                const scalar vOld = V;
                """
        post = """
                Vd = Alpha * Vd + (V - Alpha * vOld);
                """
        genn_model = {
            "vars": [("V", "scalar"), ("Vd", "scalar"), ("P", "scalar"), ("PThr", "scalar"), ("Phi", "scalar"),
                     ("Kappa", "scalar"), ("TdE", "scalar")],
            "params": [("Vthresh", "scalar"), ("Vreset", "scalar"), ("Alpha", "scalar"), ("Rho", "scalar"),
                       ("ThetaP", "scalar"), ("S", "scalar")],
            "threshold_condition_code": ("V >= (Vthresh - (Kappa + KSig * KXi) * PThr)" if self.learn
                                         else "V >= (Vthresh - Kappa * PThr)"),
            "reset_code": "V -= (Vthresh - Vreset);" if self.relative_reset else "V = Vreset;"}
        # the integration line stays verbatim ("V = Alpha * V + Isyn;") so the compiler's edits of the input apply
        if self.tau_refrac is not None:
            genn_model["vars"].append(("RefracTime", "scalar"))
            genn_model["params"].append(("TauRefrac", "scalar"))
            if self.integrate_during_refrac:
                body = """
                if (RefracTime > 0.0) {
                    RefracTime -= dt;
                }
                V = Alpha * V + Isyn;
                """
            else:
                body = """
                if (RefracTime > 0.0) {
                    RefracTime -= dt;
                    V = Alpha * V;
                }
                else {
                    V = Alpha * V + Isyn;
                }
                """
            genn_model["reset_code"] += "\nRefracTime = TauRefrac;"
            genn_model["threshold_condition_code"] += " && RefracTime <= 0.0"
        else:
            body = """
                V = Alpha * V + Isyn;
                """
        if self.learn:
            genn_model["vars"].append(("KXi", "scalar"))
            genn_model["params"].append(("KSig", "scalar"))
            pre = "\n                KXi = gennrand_normal();" + pre
        genn_model["sim_code"] = pre + body + post
        var_vals = {"TdE": 0.0, "Vd": 0.0, "P": 0.0, "PThr": 0.0, "Phi": 0.0}
        if self.learn:
            var_vals["KXi"] = 0.0
        if self.tau_refrac is not None:
            var_vals["RefracTime"] = 0.0
        param_vals = {"KSig": float(self.learn.get("sigma", 0.02))} if self.learn else {}
        return NeuronModel.from_val_descriptors(genn_model, "V", self, dt, param_vals=param_vals, var_vals=var_vals)
