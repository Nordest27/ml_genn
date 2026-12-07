"""Event-driven version of the perturbation hidden rule ("ours"): the same traces, updated only when a synapse is
"executed" (its presynaptic spike is delivered) and at the end of each window of W steps, instead of every step.

Why it is exact (for the traces). Between two presynaptic spikes the synapse's inputs only decay: ZFilter and
NoiseTrace both by Alpha per step, so u = c * ZFilter * NoiseTrace (c = (1 - Alpha^2) / (SynSig^2 + 1e-6)) decays
by a = Alpha^2. Every other factor of the per-step rule

    DeltaG += cp * P + cg * G - lb * u ;   P = Lambda * P + p * u ;   G = Lambda * G - b * u ;   NoiseTrace *= Alpha

belongs to the postsynaptic neuron (cp = reward - TdMean, or reward when the drift is not centred; cg = the same
for the gradient + K (ContrR - ContrMean); p = Psi - PsiBar,
b = PsiBar, lb = (LocR - LocMean) PsiBar). So the state after any number of steps is a closed form of its value at
the last update and of 7 per-neuron cumulative sums over the window (archived per step in EvArc, one slot per
step). A synapse is brought up to date (i) when its presynaptic spike is delivered (the one step whose ZFilter
already contains the spike but whose NoiseTrace does not yet contain the new noise is corrected explicitly), and
(ii) at the window's last step (a sync, so silent synapses never fall more than W steps behind and the archive
can restart). Verified against the per-step rule in numpy (2e-14 relative in float64, ~3e-6 in float32 at W = 16).

The optimiser. AdaBelief runs at each update of the synapse (spike delivery or sync) over the k steps since the
last one: the momentum follows its exact per-step path (its end value and its sum over the k steps come from
beta1-filtered per-neuron sums of the gradient's basis functions, archived like the trace sums), and the second
moment gets k times the exact squared deviation of one pseudo-random step of the interval (an unbiased estimate of
the per-step sum; S averages over ~1 / (1 - beta2) steps, so the sampling noise averages out). The weight step is
the sum of the k per-step momentum terms over sqrt(S) at the update. So the optimiser matches per-step AdaBelief
in expectation (numpy: weight change ratio 1.00 +- 0.01 at any spike rate and gradient autocorrelation; GeNN: the
ratio approaches 1 as S accumulates samples, 1.12 after 3200 steps), except that the weights change at the
synapse's updates rather than every step.

Supported: the configuration whose per-step synapse code matches the form above (WEIGHT_SHARED synapse noise, no
e-prop / adaptation factor, drift and gradient centred or not, optional local GRADIENT_INSTANT and contrast GRADIENT_TRACE
terms), const_syn_sigma, AdaBelief, batch size 1, no episodic trace resets.
"""
import re

import numpy as np
from pygenn import VarAccess

N_ARC = 7      # AP, AB, CPL, CGL, CPA, CGA, LBA


def _norm(code):
    return re.sub(r"\s+", " ", code).strip()


_SYN_RE = re.compile(
    r"^const scalar reward = TdE_post \+ PRew_post; "
    r"const scalar SynSig = exp\(LogSynSig\); "
    r"const scalar normXi = \(1\.0 - Alpha \* Alpha\) \* NoiseTrace / \(SynSig \* SynSig \+ 1e-6\); "
    r"DeltaG \+= \(\((?P<cd>\(reward - TdMean\)|reward)\) \* RLNoisePtrace\) "
    r"\+ \((?P<cg>\(reward - TdMean\)|reward) \* RLNoiseGtrace\)"
    r"(?P<loc> \+ \(LocR - LocMean\) \* \(-PsiBar \* ZFilter \* normXi\))?"
    r"(?: \+ (?P<K>[-0-9.eE]+) \* \(ContrR - ContrMean\) \* RLNoiseGtrace)?; "
    r"RLNoisePtrace = Lambda \* RLNoisePtrace \+ \(Psi - PsiBar\) \* ZFilter \* normXi; "
    r"RLNoiseGtrace = Lambda \* RLNoiseGtrace \+ -PsiBar \* ZFilter \* normXi; "
    r"NoiseTrace \*= Alpha;$")


def _f(x):
    t = f"{float(x):.12g}"
    return t if any(ch in t for ch in ".eEn") else t + ".0"


def event_supported(kw, rule):
    """None if the per-step model has the supported form, else the reason it does not."""
    m = kw["model"]
    if getattr(rule, "relevance", False):
        return "the relevance gate is not in the event-driven closed form"
    if rule.noise_site != "synapse" or not rule.const_syn_sigma:
        return "needs synapse-site weight noise and const_syn_sigma"
    if _SYN_RE.match(_norm(m.get("synapse_dynamics_code", ""))) is None:
        return "the per-step code is not the supported perturbation-rule form"
    return None


def make_event_driven(kw, *, window, num_post, alpha, lam, log_syn_sigma, optimiser, check=False):
    """Transforms the per-step model `kw` (build_td_hidden_model's output) in place into the event-driven model."""
    m = kw["model"]
    match = _SYN_RE.match(_norm(m["synapse_dynamics_code"]))
    if match is None or _norm(m["pre_spike_syn_code"]) != _norm(
            "const scalar SynSig = exp(LogSynSig); const scalar eps = SynSig * Noise1; "
            "addToPost(g + eps); NoiseTrace += eps;"):
        raise NotImplementedError("event_driven: only the perturbation rule (WEIGHT_SHARED synapse noise, drift + "
                                  "gradient centred, optional local / contrast terms, const_syn_sigma) is supported;"
                                  f" got:\n{m['synapse_dynamics_code']}")
    if not getattr(optimiser, "step_from_time", False) or type(optimiser).__name__ != "AdaBelief":
        raise NotImplementedError("event_driven: needs AdaBelief with step_from_time")
    W = int(window)
    K = match.group("K")
    loc = match.group("loc") is not None
    a = alpha * alpha
    sig = float(np.exp(np.float32(log_syn_sigma)))
    c = (1.0 - alpha * alpha) / (sig * sig + 1e-6)
    # the drift's and the gradient's reward factors: centred (reward - TdMean) or not (reward), independently
    drift_c, grad_c = match.group("cd") != "reward", match.group("cg") != "reward"
    cp_expr = "TdE_post + PRew_post" + (" - TdMean" if drift_c else "")
    cpg_expr = "TdE_post + PRew_post" + (" - TdMean" if grad_c else "")
    same = cp_expr == cpg_expr               # both centred or both not: the gradient reuses cp (the original code)
    cg = ("cp" if same else "cpg") + (f" + {K} * (ContrR - ContrMean)" if K is not None else "")
    cpg_line = "" if same else f"const scalar cpg = {cpg_expr};\n"
    lb = "(LocR - LocMean) * PsiBar" if loc else "0.0"

    # ---- per-postsynaptic-neuron archive (end of the post dynamics: the coefficients syndyn(t + dt) will read).
    # Layout EvArc[((slot * NP) + neuron) * 24 + k]; slot n + 1 holds the window-relative sums after step Ts + n,
    # slot 0 = zeros. k: 0 AP, 1 AB (trace sums); 2-6 CPL, CGL, CPA, CGA, LBA (DeltaG sums, used by the check);
    # 7-11 Psi_1..5: the beta1-filtered gradient basis functions phi_1..5 (cp L^n, cg L^n, cp AP, cg AB, lb a^n), whose
    # combination with a synapse's coefficients is its exact per-step momentum; 12-16 their running totals (the
    # momentum summed over steps). a^n and Lambda^n as running products (EvAn, EvLn).
    NP = int(num_post)
    AW = 24
    stride = (W + 1) * AW * NP
    B1 = float(optimiser.beta1)

    def arc(k, slot):                   # slot: an expression; result is an index expression
        return f"((({slot}) * {NP} + id) * {AW} + {k})"
    # EvTab[n * 8 + k], n = 0..W + 1: the powers the catch-up needs, indexed by step offsets (instead of exp()):
    # 0 Lambda^-n, 1 a^-n, 2 Lambda^n, 3 Alpha^n, 4 beta1^n, 5 beta2^n
    tab = np.zeros((W + 2, 8))
    nn = np.arange(W + 2, dtype=np.float64)
    tab[:, 0], tab[:, 1], tab[:, 2] = lam ** -nn, a ** -nn, lam ** nn
    tab[:, 3], tab[:, 4], tab[:, 5] = alpha ** nn, optimiser.beta1 ** nn, optimiser.beta2 ** nn

    def T(k, n):
        return f"EvTab[(int)(({n}) + 0.5) * 8 + {k}]"
    psi_upd = "\n".join(
        f"const scalar ps{n} = {_f(B1)} * EvArc[{arc(6 + n, 'evN')}] + f{n};\n"
        f"EvArc[{arc(6 + n, 'evN + 1')}] = ps{n};\n"
        f"EvArc[{arc(11 + n, 'evN + 1')}] = EvArc[{arc(11 + n, 'evN')}] + ps{n};" for n in range(1, 6))
    post = f"""
{{
const unsigned int evIt = (unsigned int)rint(t / dt);   // the step index (exact while t < 2^24 steps in float; time_precision double beyond)
const int evN = (int)((evIt + 1u) % {W}u);
EvBc1 = 1.0 / (1.0 - exp(((scalar)evIt + 2.0) * {_f(np.log(optimiser.beta1))}));
EvBc2 = 1.0 / (1.0 - exp(((scalar)evIt + 2.0) * {_f(np.log(optimiser.beta2))}));
EvAn = (evN == 0) ? 1.0 : EvAn * {_f(a)};
EvLn = (evN == 0) ? 1.0 : EvLn * Lambda;
const scalar cp = {cp_expr};
{cpg_line}const scalar cgv = {cg};
const scalar pP = Psi - PsiBar;
const scalar lbv = {lb};
const scalar ap0 = EvArc[{arc(0, "evN")}];
const scalar ab0 = EvArc[{arc(1, "evN")}];
EvArc[{arc(0, "evN + 1")}] = Lambda * ap0 + EvAn * pP;
EvArc[{arc(1, "evN + 1")}] = Lambda * ab0 + EvAn * PsiBar;
EvArc[{arc(2, "evN + 1")}] = EvArc[{arc(2, "evN")}] + cp * EvLn;
EvArc[{arc(3, "evN + 1")}] = EvArc[{arc(3, "evN")}] + cgv * EvLn;
EvArc[{arc(4, "evN + 1")}] = EvArc[{arc(4, "evN")}] + cp * ap0;
EvArc[{arc(5, "evN + 1")}] = EvArc[{arc(5, "evN")}] + cgv * ab0;
EvArc[{arc(6, "evN + 1")}] = EvArc[{arc(6, "evN")}] + lbv * EvAn;
const scalar f1 = cp * EvLn;
const scalar f2 = cgv * EvLn;
const scalar f3 = cp * ap0;
const scalar f4 = cgv * ab0;
const scalar f5 = lbv * EvAn;
{psi_upd}
}}"""
    m["post_vars"] = m["post_vars"] + [("EvAn", "scalar"), ("EvLn", "scalar"), ("EvBc1", "scalar"),
                                       ("EvBc2", "scalar")]
    kw["post_var_vals"].update({"EvAn": 1.0, "EvLn": 1.0, "EvBc1": 1.0, "EvBc2": 1.0})
    m["post_dynamics_code"] = m["post_dynamics_code"] + "\n" + post

    # ---- presynaptic bookkeeping: the last two delivered-or-pending spikes (delivery step, ZFilter after the jump)
    m["pre_spike_code"] = m["pre_spike_code"] + "\nPrevEvt = LastEvt;\nPrevZ = ZAtEvt;\nLastEvt = t + dt;\nZAtEvt = ZFilter;"
    m["pre_vars"] = m["pre_vars"] + [("LastEvt", "timepoint"), ("ZAtEvt", "scalar"), ("PrevEvt", "timepoint"),
                                     ("PrevZ", "scalar")]
    kw["pre_var_vals"].update({"LastEvt": -1e9, "ZAtEvt": 0.0, "PrevEvt": -1e9, "PrevZ": 0.0})

    # ---- synapse side. A(k, slot) reads the archive of this synapse's postsynaptic neuron.
    def A(k, slot):
        return f"EvArc[((({slot}) * {NP} + id_post) * {AW} + {k})]"

    def Q(slot, base):                  # the synapse's combination of the 5 basis sums at a slot (base 7: Psi, 12: totals)
        return (f"(y1 * {A(base, slot)} + y2 * {A(base + 1, slot)} "
                f"+ y3 * ({A(base + 2, slot)} - {A(base + 3, slot)} - {A(base + 4, slot)}))")

    l2 = optimiser.l2_init_strength
    lb1, lb2 = np.log(optimiser.beta1), np.log(optimiser.beta2)
    epsv = float(optimiser.epsilon)
    dg_check = ""
    if check:   # the interval's DeltaG (for comparing the traces with the per-step shadow)
        dg_check = (f"{{\nconst scalar dCPL = {A(2, 's1')} - {A(2, 's0')};\n"
                    f"const scalar dCGL = {A(3, 's1')} - {A(3, 's0')};\n"
                    f"DeltaG += RLNoisePtrace * lr * dCPL + q * ar * (({A(4, 's1')} - {A(4, 's0')}) - {A(0, 's0')} * lr * dCPL)\n"
                    f"        + RLNoiseGtrace * lr * dCGL - q * ar * (({A(5, 's1')} - {A(5, 's0')}) - {A(1, 's0')} * lr * dCGL)\n"
                    f"        - q * ar * ({A(6, 's1')} - {A(6, 's0')});\n}}")
    # catch-up from the synapse's reference step r through syndyn(t) inclusive. Before the traces move on, the
    # synapse's coefficients y on the basis functions are taken (its per-step gradient between r and t is
    # d_j = y1 phi_1 + y2 phi_2 + y3 (phi_3 - phi_4 - phi_5)), from which the optimiser gets the exact momentum.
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
const scalar q = {_f(c)} * evZr * exp((evR - evE) * {_f(np.log(alpha))}) * NoiseTrace;
const scalar lr = {T(0, "evR - evTs0")};
const scalar ar = {T(1, "evR - evTs0")};
const scalar lm = {T(2, "evK")};
const scalar y1 = lr * (RLNoisePtrace - q * ar * {A(0, "s0")});
const scalar y2 = lr * (RLNoiseGtrace + q * ar * {A(1, "s0")});
const scalar y3 = q * ar;
{dg_check}
RLNoisePtrace = lm * RLNoisePtrace + q * ar * ({A(0, "s1")} - lm * {A(0, "s0")});
RLNoiseGtrace = lm * RLNoiseGtrace - q * ar * ({A(1, "s1")} - lm * {A(1, "s0")});
NoiseTrace *= {T(3, "evK")};"""

    # optimiser over the k steps r..t: exact momentum path (end value and sum over the steps); the second moment
    # gets k times one step's exact squared deviation at a pseudo-random step tau (unbiased for the sum of the
    # per-step squared deviations); evX = the one-step correction of a delivered spike, part of step t's gradient
    l2_line = "" if l2 is None else f"g -= evK * OptAlpha * {_f(l2)} * (g - OptVarInit);"
    init_line = "OptVarInit = g;" if l2 is not None else ""
    chk_line = "EvDW -= dW; EvDGTot += DeltaG; DeltaG = 0.0;" if check else ""
    opt = f"""
{{
const scalar B1k = {T(4, "evK")};
const scalar G1 = {_f(B1)} * (1.0 - B1k) / {_f(1.0 - B1)};
const scalar Qs0 = {Q("s0", 7)};
scalar Mt = B1k * OptM + {_f(1.0 - B1)} * ({Q("s1", 7)} - B1k * Qs0);
scalar SumM = OptM * G1 + {_f(1.0 - B1)} * (({Q("s1", 12)} - {Q("s0", 12)}) - Qs0 * G1);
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
scalar dtau = {Q("ntau + 1", 7)} - {_f(B1)} * {Q("ntau", 7)};
scalar Mtau = B1m * OptM + {_f(1.0 - B1)} * ({Q("ntau + 1", 7)} - B1m * Qs0);
if (mtau > evK - 1.5) {{
    dtau += evX;
    Mtau += {_f(1.0 - B1)} * evX;
}}
const scalar devt = dtau - Mtau;
const scalar B2k = {T(5, "evK")};
if (OptS == 0.0) {{
    {init_line}
}}
OptS = B2k * OptS + {_f(1.0 - optimiser.beta2)} * evK * {T(5, "evK - 1.0 - mtau")} * devt * devt
       + {_f(epsv)} * (1.0 - B2k) / {_f(1.0 - optimiser.beta2)};
OptM = Mt;
const scalar dW = OptAlpha * SumM * EvBc1 / (sqrt(OptS * EvBc2) + {_f(epsv)});
g -= dW;
{l2_line}
{chk_line}
}}"""

    shadow_vars, shadow_step = [], ""
    if check:   # per-step reference traces and per-step AdaBelief from the same activity (debug only)
        shadow_vars = [("RefP", "scalar"), ("RefG", "scalar"), ("RefN", "scalar"), ("RefDG", "scalar"),
                       ("EvDGTot", "scalar"), ("RefM", "scalar"), ("RefS", "scalar"), ("RefDW", "scalar"),
                       ("EvDW", "scalar")]
        cgr = cg.replace("cpg" if not same else "cp", "(reward - TdMean)" if grad_c else "reward")
        cpr = "(reward - TdMean)" if drift_c else "reward"
        shadow_step = f"""
{{
const scalar reward = TdE_post + PRew_post;
const scalar u = {_f(c)} * ZFilter * RefN;
const scalar dstep = {cpr} * RefP + ({cgr}) * RefG - ({lb}) * u;
RefDG += dstep;
RefP = Lambda * RefP + (Psi - PsiBar) * u;
RefG = Lambda * RefG - PsiBar * u;
RefN *= Alpha;
RefM = {_f(B1)} * RefM + {_f(1.0 - B1)} * dstep;
RefS = {_f(optimiser.beta2)} * RefS + {_f(1.0 - optimiser.beta2)} * (dstep - RefM) * (dstep - RefM) + {_f(epsv)};
const scalar stp0 = t / dt + 1.0;
RefDW -= OptAlpha * (RefM / (1.0 - exp(stp0 * {_f(lb1)}))) / (sqrt(RefS / (1.0 - exp(stp0 * {_f(lb2)}))) + {_f(epsv)});
}}"""

    # Window-end syncs run in the synapse dynamics; the work of a delivered spike runs in the spike delivery
    # (presynaptic update), which only creates threads for rows that spiked (PRESYNAPTIC parallelism, several
    # threads per spike: full warps), at the same point of the step: right after the synapse dynamics, with the same
    # postsynaptic values and noise sample. If this step's sync already caught the synapse up, the spike's one-step
    # correction (part of step t's gradient) goes straight into the momentum and the weight step.
    dg_jump = "DeltaG += evX;" if check else ""
    refn = ("RefN += " + _f(sig) + " * Noise1;") if check else ""
    jump = f"""
const scalar du = {_f(c)} * NoiseTrace / Alpha;
const scalar evX = -({lb}) * du;
{dg_jump}
RLNoisePtrace += (Psi - PsiBar) * du;
RLNoiseGtrace += -PsiBar * du;"""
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
NoiseTrace += {_f(sig)} * Noise1;
{refn}
addToPost(g + {_f(sig)} * Noise1);
"""
    kw.setdefault("egp_vals", {})["EvTab"] = tab.astype(np.float32).ravel()
    # variables: the per-step model's (minus SynSig, a constant here) plus the optimiser's and the archive
    m["vars"] = [(v[0], v[1], VarAccess.READ_WRITE) if v[0] == "g" else v for v in m["vars"]]
    m["vars"] = m["vars"] + [("OptM", "scalar"), ("OptS", "scalar")] + ([("OptVarInit", "scalar")] if l2 else []) \
        + shadow_vars
    kw["var_vals"].update({"OptM": 0.0, "OptS": 0.0, **({"OptVarInit": 0.0} if l2 else {}),
                           **{v[0]: 0.0 for v in shadow_vars}})
    m["params"] = list(m["params"]) + [("OptAlpha", "scalar")]
    kw["param_vals"]["OptAlpha"] = optimiser.alpha
    kw.setdefault("dynamic_params", []).append("OptAlpha")
    m["extra_global_params"] = list(m.get("extra_global_params", [])) + [("EvArc", "scalar*"), ("EvTab", "scalar*")]
    kw.setdefault("egp_vals", {})["EvArc"] = np.zeros(stride, dtype=np.float32)
    return kw
