"""Event-driven version of e-prop's hidden rule (see event_rule.py for the perturbation rule): the same traces,
updated when a synapse's presynaptic spike is delivered and at the end of each window of W steps.

Per step j (synapse dynamics; Z = ZFilter, which between presynaptic spikes decays by Alpha):

    d_j     = c R_j + cF E_{j+1}                      (DeltaG increment; c = reward - TdMean, cF = CReg (FAvg - FTarget))
    eps'    = a eps + psi Z                           (a = Rho - Psi Beta, per neuron and step)
    E'      = Kappa E - psi Beta eps + psi Z
    R'      = Lambda R + L E'                         (L = PG - eprop_value VE)

so the synapse state x = (epsilonA, eFiltered, RLTrace) follows x_{j+1} = M_j x_j + m_j Z_j with a lower-triangular
M_j and m_j that belong to the postsynaptic neuron. Each neuron archives per step of the window the running product
P = M ... M (6 entries) and the input-driven state V (V <- M V + m Alpha^n; no inverses per step); a synapse with
reference step r and state x_r then has x_j = P_j w + v V_j for j in the window, w = P_r^-1 (x_r - v V_r),
v = Z_r Alpha^-(r - Ts). The per-step gradient is linear in (w, v) through 4 per-neuron basis functions, whose
beta1-filtered sums give the optimiser's exact momentum (the same sampled AdaBelief as event_rule.py).
a = Rho - Psi Beta stays in [0.988, 0.997] for the default Beta = 0.0174, so P_r^-1 is well conditioned.

The firing-rate term reads FAvg after the neuron's spike code, which runs after the post dynamics where the archive
is written; the archive therefore predicts the spike with the neuron's threshold test (V >= Vthresh + Beta A,
not refractory).
"""
import re

import numpy as np
from pygenn import VarAccess

from .event_rule import _norm, _f

_EPROP_RE = re.compile(
    r"^const scalar reward = TdE_post \+ PRew_post; "
    r"const scalar epsA = epsilonA; "
    r"(?P<noise>const scalar SynSig = exp\(LogSynSig\); const scalar normXi = [^;]+; )?"
    r"DeltaG \+= \(\((?P<c>reward - TdMean|reward)\) \* RLTrace\); "
    r"const scalar e = Psi \* ZFilter - Psi \* Beta_post \* epsA; "
    r"epsilonA = Psi \* ZFilter \+ \(Rho \* epsA\) - Psi \* Beta_post \* epsA; "
    r"eFiltered = \(eFiltered \* Kappa\) \+ e; "
    r"(?P<creg>DeltaG \+= CReg \* \(FAvg - FTarget\) \* eFiltered; )?"
    r"(?:const scalar thV = Vthresh_post \+ Beta_post \* A_post; "
    r"const scalar vregP = fmax\(0\.0, V_post - thV\); const scalar vregN = fmax\(0\.0, -V_post - thV\); "
    r"DeltaG \+= (?P<vg>[-0-9.eE]+) \* \(\(vregP - vregN\) \* ZFilter - \(vregP \+ vregN\) \* Beta_post \* epsA\); )?"
    r"RLTrace = Lambda \* RLTrace \+ eFiltered \* (?P<L>PG_post|\(PG_post - [-0-9.eE]+ \* VE_post\));"
    r"(?P<ndec> NoiseTrace \*= Alpha;)?$")
_PRE_PLAIN = "addToPost(g);"
_PRE_NOISE = ("const scalar SynSig = exp(LogSynSig); const scalar eps = SynSig * Noise1; "
              "addToPost(g + eps); NoiseTrace += eps;")


def eprop_supported(kw, rule):
    m = kw["model"]
    if getattr(rule, "relevance", False):
        return "the relevance gate is not in the event-driven closed form"
    if _EPROP_RE.match(_norm(m.get("synapse_dynamics_code", ""))) is None:
        return "the per-step code is not the supported e-prop form"
    pre = _norm(m.get("pre_spike_syn_code", ""))
    if pre != _norm(_PRE_PLAIN) and not (pre == _norm(_PRE_NOISE) and rule.const_syn_sigma):
        return "unsupported spike delivery (noise needs const_syn_sigma)"
    return None


def make_event_driven_eprop(kw, *, rule, window, num_post, alpha, lam, kappa, optimiser, check=False):
    m = kw["model"]
    match = _EPROP_RE.match(_norm(m["synapse_dynamics_code"]))
    if match is None:
        raise NotImplementedError("event_driven e-prop: unsupported form:\n" + m["synapse_dynamics_code"])
    if not getattr(optimiser, "step_from_time", False) or type(optimiser).__name__ != "AdaBelief":
        raise NotImplementedError("event_driven: needs AdaBelief with step_from_time")
    W = int(window)
    NP = int(num_post)
    AW = 24
    B1 = float(optimiser.beta1)
    B2 = float(optimiser.beta2)
    epsv = float(optimiser.epsilon)
    l2 = optimiser.l2_init_strength
    cexpr = "(" + match.group("c") + ")"
    Lexpr = match.group("L")
    creg = match.group("creg") is not None
    vg = match.group("vg")                     # vreg_gradient weight (None: no voltage-gradient term)
    noisy = _norm(m["pre_spike_syn_code"]) == _norm(_PRE_NOISE)
    sig = float(np.exp(np.float32(rule.log_syn_sigma))) if noisy else 0.0
    orig_syn = m["synapse_dynamics_code"]

    # EvTab[n * 8 + k]: 3 Alpha^n, 4 beta1^n, 5 beta2^n (n = 0..W + 1)
    tab = np.zeros((W + 2, 8))
    nn = np.arange(W + 2, dtype=np.float64)
    tab[:, 3], tab[:, 4], tab[:, 5] = alpha ** nn, B1 ** nn, B2 ** nn

    def T(k, n):
        return f"EvTab[(int)(({n}) + 0.5) * 8 + {k}]"

    def arc(k, slot):
        return f"((({slot}) * {NP} + id) * {AW} + {k})"

    def A(k, slot):
        return f"EvArc[((({slot}) * {NP} + id_post) * {AW} + {k})]"

    # ---- archive layout per (slot, neuron): 0-5 P (p11 p21 p22 p31 p32 p33), 6-8 V, 9-12 Psi_1..4 (beta1-filtered
    # basis functions), 13-16 their running totals, 17-20 K_1..3, S (the DeltaG sums, for the check). Slot 0 = P = I.
    # this step's spike, predicted with the neuron's threshold test (the post dynamics run before threshold / reset)
    spk = "(((V_post >= Vthresh_post + Beta_post * A_post) && (RefracTime_post <= 0.0)) ? 1.0 : 0.0)"
    cF = f"CReg * (FAvg + evSpk * (1.0 - AlphaFAv) - FTarget)" if creg else "0.0"
    # the voltage-gradient term reads V and A after the reset (V -= Vthresh, A += 1 on a spike)
    vreg_post = "" if vg is None else f"""
const scalar evVr = V_post - evSpk * Vthresh_post;
const scalar evThr = Vthresh_post + Beta_post * (A_post + evSpk);
const scalar evVp = fmax(0.0, evVr - evThr);
const scalar evVn = fmax(0.0, -evVr - evThr);
const scalar vA = {vg} * (evVp - evVn);
const scalar vB = {vg} * (evVp + evVn) * Beta_post;"""
    psi_lines = "\n".join(
        f"const scalar ps{b} = {_f(B1)} * EvArc[{arc(8 + b, 'evN')}] + f{b};\n"
        f"EvArc[{arc(8 + b, 'evN + 1')}] = ps{b};\n"
        f"EvArc[{arc(12 + b, 'evN + 1')}] = EvArc[{arc(12 + b, 'evN')}] + ps{b};" for b in range(1, 5))
    chk_lines = "\n".join(f"EvArc[{arc(16 + b, 'evN + 1')}] = EvArc[{arc(16 + b, 'evN')}] + f{b};"
                          for b in range(1, 5)) if check else ""
    post = f"""
{{
const unsigned int evIt = (unsigned int)rint(t / dt);   // the step index (exact while t < 2^24 steps in float; time_precision double beyond)
const int evN = (int)((evIt + 1u) % {W}u);
EvBc1 = 1.0 / (1.0 - exp(((scalar)evIt + 2.0) * {_f(np.log(B1))}));
EvBc2 = 1.0 / (1.0 - exp(((scalar)evIt + 2.0) * {_f(np.log(B2))}));
EvAn = (evN == 0) ? 1.0 : EvAn * {_f(alpha)};
const scalar psi = Psi;
const scalar aa = Rho - Psi * Beta_post;
const scalar cc = {cexpr.replace("reward", "(TdE_post + PRew_post)")};
const scalar LL = {Lexpr};
const scalar evSpk = {spk};
const scalar cF = {cF};
{vreg_post if vg is not None else "const scalar vA = 0.0;\nconst scalar vB = 0.0;"}
const scalar p11 = EvArc[{arc(0, "evN")}];
const scalar p21 = EvArc[{arc(1, "evN")}];
const scalar p22 = EvArc[{arc(2, "evN")}];
const scalar p31 = EvArc[{arc(3, "evN")}];
const scalar p32 = EvArc[{arc(4, "evN")}];
const scalar p33 = EvArc[{arc(5, "evN")}];
const scalar v1 = EvArc[{arc(6, "evN")}];
const scalar v2 = EvArc[{arc(7, "evN")}];
const scalar v3 = EvArc[{arc(8, "evN")}];
const scalar q1 = -cF * psi * Beta_post - vB;
const scalar q2 = cF * Kappa;
const scalar q3 = cc;
const scalar f1 = q1 * p11 + q2 * p21 + q3 * p31;
const scalar f2 = q2 * p22 + q3 * p32;
const scalar f3 = q3 * p33;
const scalar f4 = q1 * v1 + q2 * v2 + q3 * v3 + (cF * psi + vA) * EvAn;
const scalar m21 = -psi * Beta_post;
const scalar m31 = -LL * psi * Beta_post;
const scalar m32 = LL * Kappa;
EvArc[{arc(0, "evN + 1")}] = aa * p11;
EvArc[{arc(1, "evN + 1")}] = m21 * p11 + Kappa * p21;
EvArc[{arc(2, "evN + 1")}] = Kappa * p22;
EvArc[{arc(3, "evN + 1")}] = m31 * p11 + m32 * p21 + Lambda * p31;
EvArc[{arc(4, "evN + 1")}] = m32 * p22 + Lambda * p32;
EvArc[{arc(5, "evN + 1")}] = Lambda * p33;
EvArc[{arc(6, "evN + 1")}] = aa * v1 + psi * EvAn;
EvArc[{arc(7, "evN + 1")}] = m21 * v1 + Kappa * v2 + psi * EvAn;
EvArc[{arc(8, "evN + 1")}] = m31 * v1 + m32 * v2 + Lambda * v3 + LL * psi * EvAn;
{psi_lines}
{chk_lines}
}}"""
    m["post_dynamics_code"] = m["post_dynamics_code"] + "\n" + post
    m["post_vars"] = m["post_vars"] + [("EvAn", "scalar"), ("EvBc1", "scalar"), ("EvBc2", "scalar")]
    kw["post_var_vals"].update({"EvAn": 1.0, "EvBc1": 1.0, "EvBc2": 1.0})
    for name, val in (("FAvg", 0.0),):
        kw["post_var_vals"].setdefault(name, val)
    if creg and not any(p[0] == "AlphaFAv" for p in m["params"]):
        raise NotImplementedError("event_driven e-prop: the firing-rate term needs AlphaFAv")

    # ---- presynaptic bookkeeping (as event_rule.py)
    m["pre_spike_code"] = m["pre_spike_code"] + "\nPrevEvt = LastEvt;\nPrevZ = ZAtEvt;\nLastEvt = t + dt;\nZAtEvt = ZFilter;"
    m["pre_vars"] = m["pre_vars"] + [("LastEvt", "timepoint"), ("ZAtEvt", "scalar"), ("PrevEvt", "timepoint"),
                                     ("PrevZ", "scalar")]
    kw["pre_var_vals"].update({"LastEvt": -1e9, "ZAtEvt": 0.0, "PrevEvt": -1e9, "PrevZ": 0.0})

    def Q(slot, base):
        return (f"(y1 * {A(base, slot)} + y2 * {A(base + 1, slot)} + y3 * {A(base + 2, slot)} "
                f"+ y4 * {A(base + 3, slot)})")

    dg_check = ""
    if check:
        dg_check = (f"DeltaG += y1 * ({A(17, 's1')} - {A(17, 's0')}) + y2 * ({A(18, 's1')} - {A(18, 's0')}) "
                    f"+ y3 * ({A(19, 's1')} - {A(19, 's0')}) + y4 * ({A(20, 's1')} - {A(20, 's0')});")
    catch = f"""
const unsigned int evIt = (unsigned int)rint(t / dt);   // the step index (exact while t < 2^24 steps in float; time_precision double beyond)
const timepoint evTs0 = (timepoint)(evIt - evIt % {W}u) * dt;
const bool evPend = (LastEvt == t);
const timepoint evE = evPend ? PrevEvt : LastEvt;
const scalar evZr = evPend ? PrevZ : ZAtEvt;
const timepoint evR = fmax(evE + 1.0, evTs0);
const scalar evK = (scalar)(t - evR + 1.0);
const int s0 = (int)(evR - evTs0);          // whole steps: no half-step constants next to t (fast-math reassociates them)
const int s1 = (int)(evIt % {W}u) + 1;
const scalar y4 = evZr * exp((evTs0 - evE) * {_f(np.log(alpha))});
const scalar i11 = 1.0 / {A(0, "s0")};
const scalar i22 = 1.0 / {A(2, "s0")};
const scalar i33 = 1.0 / {A(5, "s0")};
const scalar i21 = -{A(1, "s0")} * i11 * i22;
const scalar i32 = -{A(4, "s0")} * i22 * i33;
const scalar i31 = -({A(3, "s0")} * i11 + {A(4, "s0")} * i21) * i33;
const scalar d1 = epsilonA - y4 * {A(6, "s0")};
const scalar d2 = eFiltered - y4 * {A(7, "s0")};
const scalar d3 = RLTrace - y4 * {A(8, "s0")};
const scalar y1 = i11 * d1;
const scalar y2 = i21 * d1 + i22 * d2;
const scalar y3 = i31 * d1 + i32 * d2 + i33 * d3;
{dg_check}
epsilonA = {A(0, "s1")} * y1 + y4 * {A(6, "s1")};
eFiltered = {A(1, "s1")} * y1 + {A(2, "s1")} * y2 + y4 * {A(7, "s1")};
RLTrace = {A(3, "s1")} * y1 + {A(4, "s1")} * y2 + {A(5, "s1")} * y3 + y4 * {A(8, "s1")};"""

    l2_line = "" if l2 is None else f"g -= evK * OptAlpha * {_f(l2)} * (g - OptVarInit);"
    init_line = "OptVarInit = g;" if l2 is not None else ""
    chk_line = "EvDW -= dW; EvDGTot += DeltaG; DeltaG = 0.0;" if check else ""
    opt = f"""
{{
const scalar B1k = {T(4, "evK")};
const scalar G1 = {_f(B1)} * (1.0 - B1k) / {_f(1.0 - B1)};
const scalar Qs0 = {Q("s0", 9)};
scalar Mt = B1k * OptM + {_f(1.0 - B1)} * ({Q("s1", 9)} - B1k * Qs0);
scalar SumM = OptM * G1 + {_f(1.0 - B1)} * (({Q("s1", 13)} - {Q("s0", 13)}) - Qs0 * G1);
Mt += {_f(1.0 - B1)} * evX;
SumM += {_f(1.0 - B1)} * evX;
uint32_t hx = ((uint32_t)id_pre * 73856093u) ^ ((uint32_t)id_post * 19349663u) ^ ((uint32_t)evIt * 83492791u);
hx = hx ^ (hx / 65536u);
hx = hx * 0x7feb352du;
hx = hx ^ (hx / 32768u);
hx = hx * 0x846ca68bu;
hx = hx ^ (hx / 65536u);
const scalar mtau = fmin(floor(((scalar)hx + 0.5) / 4294967296.0 * evK), evK - 1.0);
const int ntau = s0 + (int)(mtau + 0.5);
const scalar B1m = {T(4, "mtau + 1.0")};
scalar dtau = {Q("ntau + 1", 9)} - {_f(B1)} * {Q("ntau", 9)};
scalar Mtau = B1m * OptM + {_f(1.0 - B1)} * ({Q("ntau + 1", 9)} - B1m * Qs0);
if (mtau > evK - 1.5) {{
    dtau += evX;
    Mtau += {_f(1.0 - B1)} * evX;
}}
const scalar devt = dtau - Mtau;
const scalar B2k = {T(5, "evK")};
if (OptS == 0.0) {{
    {init_line}
}}
OptS = B2k * OptS + {_f(1.0 - B2)} * evK * {T(5, "evK - 1.0 - mtau")} * devt * devt
       + {_f(epsv)} * (1.0 - B2k) / {_f(1.0 - B2)};
OptM = Mt;
const scalar dW = OptAlpha * SumM * EvBc1 / (sqrt(OptS * EvBc2) + {_f(epsv)});
g -= dW;
{l2_line}
{chk_line}
}}"""

    # jump correction of a delivered spike: Z(t) has the jump (+1) the geometric catch-up left out
    jump = f"""
const scalar evThrX = Vthresh_post + Beta_post * A_post;
const scalar evX = {"CReg * (FAvg - FTarget) * Psi" if creg else "0.0"}{"" if vg is None else f" + {vg} * (fmax(0.0, V_post - evThrX) - fmax(0.0, -V_post - evThrX))"};
{"DeltaG += evX;" if check else ""}
epsilonA += Psi;
eFiltered += Psi;
RLTrace += ({Lexpr}) * Psi;"""

    shadow_vars, shadow_step = [], ""
    if check:   # the original per-step code on renamed variables, plus per-step AdaBelief on its gradient
        shadow_vars = [("RefEps", "scalar"), ("RefEF", "scalar"), ("RefR", "scalar"), ("RefDG", "scalar"),
                       ("EvDGTot", "scalar"), ("RefM", "scalar"), ("RefS", "scalar"), ("RefDW", "scalar"),
                       ("EvDW", "scalar"), ("RefNT", "scalar")]
        ref = orig_syn
        for a_, b_ in (("epsilonA", "RefEps"), ("eFiltered", "RefEF"), ("RLTrace", "RefR"), ("DeltaG", "RefDG"),
                       ("NoiseTrace", "RefNT")):
            ref = re.sub(rf"\b{a_}\b", b_, ref)
        lb1, lb2 = np.log(B1), np.log(B2)
        shadow_step = f"""
{{
const scalar refD0 = RefDG;
{ref}
const scalar dstep = RefDG - refD0;
RefM = {_f(B1)} * RefM + {_f(1.0 - B1)} * dstep;
RefS = {_f(B2)} * RefS + {_f(1.0 - B2)} * (dstep - RefM) * (dstep - RefM) + {_f(epsv)};
const scalar stp0 = t / dt + 1.0;
RefDW -= OptAlpha * (RefM / (1.0 - exp(stp0 * {_f(lb1)}))) / (sqrt(RefS / (1.0 - exp(stp0 * {_f(lb2)}))) + {_f(epsv)});
}}"""

    deliver = f"addToPost(g + {_f(sig)} * Noise1);" if noisy else "addToPost(g);"
    m["synapse_dynamics_code"] = shadow_step + f"""
if ((unsigned int)rint(t / dt) % {W}u == {W - 1}u) {{
{catch}
const scalar evX = 0.0;
{opt}
}}"""
    m["pre_spike_syn_code"] = f"""
if ((unsigned int)rint(t / dt) % {W}u != {W - 1}u) {{
{catch}
{jump}
{opt}
}}
else {{
{jump}
OptM += {_f(1.0 - B1)} * evX;
const scalar dWx = OptAlpha * {_f(1.0 - B1)} * evX * EvBc1 / (sqrt(OptS * EvBc2) + {_f(epsv)});
g -= dWx;
{"EvDW -= dWx;" if check else ""}
}}
{deliver}
"""
    # variables: the per-step model's minus the noise trace (e-prop never reads it), plus the optimiser's
    m["vars"] = [(v[0], v[1], VarAccess.READ_WRITE) if v[0] == "g" else v for v in m["vars"]
                 if v[0] not in (() if check else ("NoiseTrace",))]
    kw["var_vals"] = {k: v for k, v in kw["var_vals"].items() if any(k == x[0] for x in m["vars"])}
    m["vars"] = m["vars"] + [("OptM", "scalar"), ("OptS", "scalar")] + ([("OptVarInit", "scalar")] if l2 else []) \
        + shadow_vars
    kw["var_vals"].update({"OptM": 0.0, "OptS": 0.0, **({"OptVarInit": 0.0} if l2 else {}),
                           **{v[0]: 0.0 for v in shadow_vars}})
    m["params"] = list(m["params"]) + [("OptAlpha", "scalar")]
    kw["param_vals"]["OptAlpha"] = optimiser.alpha
    kw.setdefault("dynamic_params", []).append("OptAlpha")
    arc0 = np.zeros((W + 1, NP, AW), dtype=np.float32)
    arc0[0, :, 0] = arc0[0, :, 2] = arc0[0, :, 5] = 1.0           # slot 0: P = identity
    # slot 1 of the first window would be written by the neuron update before step 0, which does not exist: it holds
    # the product after step 0, M_0 = diag(Rho, Kappa, Lambda) (Psi and the learning signal start at 0), V = 0
    arc0[1, :, 0] = float(kw["param_vals"]["Rho"])
    arc0[1, :, 2] = float(kw["param_vals"].get("Kappa", kappa))
    arc0[1, :, 5] = float(lam)
    m["extra_global_params"] = list(m.get("extra_global_params", [])) + [("EvArc", "scalar*"), ("EvTab", "scalar*")]
    kw.setdefault("egp_vals", {}).update({"EvArc": arc0.ravel(), "EvTab": tab.astype(np.float32).ravel()})
    return kw
