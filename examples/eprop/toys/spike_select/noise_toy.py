"""Does "was it worth firing" work on ALIF? Spike-gated e-prop eligibility into a long trace, credited by a delayed reward.

Trial: cue (line 0 or 1, Poisson) for Tc steps while the hidden ALIF units integrate; their spike counts in that window
x a FIXED random readout give the action logits; the reward (+1 correct / -1) arrives D steps later (nothing happens
in between: the hidden units keep running on background input, so their later spikes are unrelated to the decision).
Only hidden learning can raise accuracy (the readout is fixed).

ALIF:  V <- alpha V + W x + noise;  thr = 1 + beta A;  z = V > thr;  V -= z thr;  A <- rho A + z
e-prop: ZF <- alpha ZF + x;  psi = gamma max(0, 1 - |V - thr|);  e = psi (ZF - beta epsA);
        epsA <- psi ZF + (rho - psi beta) epsA
Tags:   spike  : Tr <- lam Tr + z e        (the user's rule: only at spikes)
        spike_noA: the same with e = psi ZF (no adaptation term)
        every  : Tr <- lam Tr + e          (three-factor e-prop, every step)
        none
Update at the reward: W += eta (R - Rbar) Tr - eta c sum_spikes z e (per-spike cost, paid as it happens). Optimiser:
plain SGD with a per-synapse RMS normalisation (as Adam-like), so tags of different scale are comparable."""
import argparse

import numpy as np
from scipy.special import erf

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="spike", choices=["spike", "spike_noA", "every", "none", "spike_c", "spike_cA", "bern", "eprop", "eprop_spk"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--fb", default="exact", choices=["exact", "random"],
                help="eprop / eprop_spk learning signal L_j = sum_k B_jk (onehot(a) - pi)_k: B = the readout (exact) or a fixed "
                     "random matrix of the same scale (feedback alignment)")
ap.add_argument("--ro_lr", type=float, default=0.0, help=">0: the readout learns too (policy gradient on the counts), this lr")
ap.add_argument("--w0", type=float, default=0.15, help="initial weight mean (0: hard start, cue spikes rare)")
ap.add_argument("--ro", type=float, default=0.3, help="readout scale")
ap.add_argument("--freeze_bg", action="store_true")
ap.add_argument("--cost_rel", action="store_true", help="cost on (z - zbar) e: only spikes above the neuron's own rate")
ap.add_argument("--drift", type=float, default=0.0, help="weight of the noise-estimated drift term (own RMS normaliser)")
ap.add_argument("--drift_lam", type=float, default=0.95)
ap.add_argument("--drift_gate", default="none", choices=["none", "spike", "p"],
                help="none: dense drift (credit = the short drift trace); spike: the short drift trace is added to a long credit "
                     "trace only at spikes, z_t DTr_t; p: the same gated by the pre-noise firing probability Phi((V - xi - thr)/noise)")
ap.add_argument("--drift_slow_lam", type=float, default=None, help="decay of the gated drift's credit trace (default --lam)")
ap.add_argument("--nhomeo", type=float, default=0.0, help="ours: c_H mean|delta| min(0, psibar - target) on the drift trace")
ap.add_argument("--nhomeo_warm", type=int, default=1000, help="trials before each neuron captures its own psibar as target")
ap.add_argument("--npop", type=int, default=0, help="noise population size (LMAN-like; fixed weights onto the hidden units)")
ap.add_argument("--np_rate", type=float, default=0.05, help="noise unit base firing probability per step")
ap.add_argument("--np_w", type=float, default=0.6, help="noise -> hidden weight scale (fixed, positive, random)")
ap.add_argument("--np_gate", default="all", choices=["all", "cue"], help="'cue': noise only during the cue window (oracle)")
ap.add_argument("--np_learn", type=float, default=0.0, help="learned noise: context -> noise weights, (z - p) x tag, this lr")
ap.add_argument("--np_lam", type=float, default=0.999)
ap.add_argument("--np_type", default="bern", choices=["bern", "tele"], help="tele: stochastic latch, switches on with p_on(context), holds, off with --np_off")
ap.add_argument("--np_off", type=float, default=1 / 30, help="telegraph switch-off probability per step")
ap.add_argument("--np_amp", type=float, default=0.15, help="telegraph drive while on (x fixed random weights)")
ap.add_argument("--np_rule", default="score", choices=["score", "event"], help="score: (z - p) x every step; event: z x only at events")
ap.add_argument("--np_cost", type=float, default=0.0, help="per-event cost for the noise units")
ap.add_argument("--frust", type=float, default=0.0, help="frustration generator strength k")
ap.add_argument("--frust_mode", default="global", choices=["global", "neuron", "thr", "thr_signed"], help="global/neuron: noise x (1 + k F); thr: near-miss neurons lower threshold after failures (leak 0.999/trial); thr_signed: also raise after success")
ap.add_argument("--quiet", type=float, default=0.0, help="quiet trace Q <- lam Q + (1 - z) e: near-miss neurons")
ap.add_argument("--quiet_mode", default="neg", choices=["neg", "signed"], help="neg: delta<0 -> w += c|delta|Q; signed: w -= c delta Q")
ap.add_argument("--p_mode", default="probit", choices=["probit", "probit_raw", "sig", "sig_pre", "user", "prev", "oracle"],
                help="bern (spikes as Bernoulli actions, Tr <- lam Tr + score x dV/dw): probit = exact p from this step's "
                     "membrane noise, Phi((V - xi - thr)/noise); sig = logistic surrogate p = sigmoid((V - thr)/T), score (z-p)/T; "
                     "user = literal (z - p_sig) x e (e = psi x presyn, psi already a surrogate dz/dV)")
ap.add_argument("--p_temp", type=float, default=0.1, help="sig/user: logistic temperature T")
ap.add_argument("--prev_width", default="fixed", choices=["fixed", "var"], help="prev: width = --p_temp, or the running std of the input current")
ap.add_argument("--prev_elig", default="full", choices=["past", "full"], help="prev: dV/dw from the past only, or + the expected input this step")
ap.add_argument("--prev_centre", action="store_true", help="prev: subtract each neuron's running mean of (z - p) (calibration)")
ap.add_argument("--ok", type=int, default=1, help="oracle: condition on the state k steps back")
ap.add_argument("--oK", type=int, default=32, help="oracle: input rollouts per neuron-step")
ap.add_argument("--oh", type=float, default=0.05, help="oracle: kernel width for dp/dw at threshold")
ap.add_argument("--nm", type=float, default=0.0, help="near-miss EVENT credit: no spike but V within --nm_margin of thr")
ap.add_argument("--nm_margin", type=float, default=0.1)
ap.add_argument("--nm_mode", default="neg", choices=["neg", "signed"])
ap.add_argument("--cost_floor", type=float, default=0.0, help="cost only on the rate above this floor: per neuron x clip((zrate - f)/f, 0, 1)")
ap.add_argument("--cost_absd", action="store_true", help="scale the spike cost by the running mean |delta| (fades once solved)")
ap.add_argument("--np_shuffle", action="store_true", help="control: the noise units get delta permuted across the batch")
ap.add_argument("--np_centre", action="store_true", help="noise credit relative to the population mean (removes the common drift)")
ap.add_argument("--clamp", action="store_true", help="excitatory inputs: W >= 0")
ap.add_argument("--np_stop", type=int, default=0, help=">0: silence the noise units from this trial on (does the hidden pathway keep it?)")
ap.add_argument("--np_tdecay", type=float, default=0.0, help=">0: the noise trace is carried across trials, x this per trial")
ap.add_argument("--np_base_lr", type=float, default=0.0, help=">0: the noise units' own (slow) per-cue baseline; 0 = the critic")
ap.add_argument("--homeo", type=float, default=0.0, help="intrinsic threshold bias step towards --target")
ap.add_argument("--target", type=float, default=0.03, help="homeostat target rate (spikes/step)")
ap.add_argument("--cue_only", action="store_true", help="oracle: only cue-window spikes write the trace")
ap.add_argument("--sgd", type=float, default=0.0, help="plain SGD with this lr instead of the RMS-normalised step")
ap.add_argument("--pre_c", action="store_true", help="centre the presynaptic trace by its running mean")
ap.add_argument("--oracle", type=float, default=0.0, help="set the cue weights to w0 +- k along the useful direction")
ap.add_argument("--trials", type=int, default=6000)
ap.add_argument("--batch", type=int, default=20)
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--nb", type=int, default=20)
ap.add_argument("--Tc", type=int, default=30)
ap.add_argument("--D", type=int, default=0, help="reward delay (steps after the decision window)")
ap.add_argument("--lam", type=float, default=0.999)
ap.add_argument("--eta", type=float, default=0.003)
ap.add_argument("--cost", type=float, default=0.0)
ap.add_argument("--beta", type=float, default=1.0)
ap.add_argument("--noise", type=float, default=0.3)
ap.add_argument("--block", type=int, default=1000)
ap.add_argument("--align_after", type=int, default=0, help="align: learn normally for this many trials first, then freeze and measure")
ap.add_argument("--align", action="store_true", help="no learning: accumulate the update and compare with the useful direction")
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
L, n, B = 2 + a.nb, a.n, a.batch
alpha, rho, gamma = np.exp(-1 / 20), np.exp(-1 / 200), 0.3
W = rng.normal(a.w0, 0.1, (n, L))
Rfix = rng.normal(0, 1, (n, 2)) / np.sqrt(n) * a.ro          # fixed random readout of spike counts
Bfb = Rfix.copy() if a.fb == "exact" else np.random.default_rng(a.seed + 7919).normal(0, 1, (n, 2)) / np.sqrt(n) * a.ro
v2 = np.full((n, L), 1e-6)
if a.npop:
    Wn = np.abs(rng.normal(a.np_w, a.np_w * 0.5, (n, a.npop))) * (rng.random((n, a.npop)) < 0.3)   # fixed noise -> hidden
    Un = np.zeros((a.npop, L)); bn = np.full(a.npop, np.log(a.np_rate / (1 - a.np_rate)))       # context -> noise logits
    v2n = np.full((a.npop, L), 1e-6); v2b = np.full(a.npop, 1e-6)
if a.oracle:
    u = np.sign(Rfix[:, 0] - Rfix[:, 1]); W[:, 0] = np.maximum(0.15 + a.oracle * u, 0); W[:, 1] = np.maximum(0.15 - a.oracle * u, 0)                                   # RMS normaliser
rbar, out, accs, rates = np.zeros(2), [], [], []
rbn = np.zeros(2)
zbar = np.full(n, 0.05)
zc = np.full(n, 0.05)
psibar = np.zeros(n)
psitgt = None
absd = 0.5
v2h = np.full((n, L), 1e-6)
v2d = np.full((n, L), 1e-6)                                        # running rate for the relative cost
zfbar = np.zeros(L)
Ffr = 0.0; Fi = np.zeros(n)
bias = np.zeros(n)                                           # homeostat: intrinsic excitability (kept across trials)                                     # each neuron's running spike rate (per step)
Gacc = np.zeros((n, L)); Gn = 0
nmcount = 0.0
active = 0.0
Imean = np.zeros(n); Ivar = np.full(n, 0.01); xbar = np.full(L, 0.05); zpbar = np.zeros(n)

for b0 in range(0, a.trials, B):
    cue = rng.integers(2, size=B)
    V = np.zeros((B, n)); A = np.zeros((B, n)); ZF = np.zeros((B, L)); epsA = np.zeros((B, n, L))
    NT = np.zeros((B, n)); DTr = np.zeros((B, n, L)); HTr = np.zeros((B, n, L)); DSTr = np.zeros((B, n, L))
    if a.npop:
        if a.np_tdecay and b0 > 0:
            NTr *= a.np_tdecay; NTb *= a.np_tdecay
        else:
            NTr = np.zeros((B, a.npop, L)); NTb = np.zeros((B, a.npop))
        nfire = 0.0; sN = np.zeros((B, a.npop)); ncnt = np.zeros((B, a.npop, L)); ncb = np.zeros((B, a.npop)); ncue = 0.0; ndel = 0.0
    Tr = np.zeros((B, n, L)); costg = np.zeros((B, n, L)); cnt = np.zeros((B, n)); nspk = 0.0
    QTr = np.zeros((B, n, L))
    hV, hA, hZF = [np.zeros((B, n))], [np.zeros((B, n))], [np.zeros((B, L))]   # state after each step (index 0 = trial start)
    Pq = np.zeros((B, n))
    nscale = (1.0 + a.frust * Ffr) if a.frust_mode == "global" else (1.0 + a.frust * Fi)[None, :]
    for t in range(a.Tc + a.D):
        rate = np.full((B, L), 0.05)
        if t < a.Tc:
            rate[np.arange(B), cue] = 0.4
        x = (rng.random((B, L)) < rate).astype(float)
        ZF = alpha * ZF + x
        zfbar = 0.9995 * zfbar + 0.0005 * ZF.mean(0)
        ZFc = ZF - zfbar if a.pre_c else ZF
        xi = a.noise * rng.normal(size=(B, n)) * (nscale if a.frust and a.frust_mode in ("global", "neuron") else 1.0)
        Iin = x @ W.T
        if a.npop:
            on_n = ((a.np_gate == "all") or (t < a.Tc)) and not (a.np_stop and b0 >= a.np_stop)
            pn = 1.0 / (1.0 + np.exp(-(x @ Un.T + bn))) if on_n else np.zeros((B, a.npop))
            if a.np_type == "tele":                            # stochastic latch: the switch-on is the action
                free = 1.0 - sN
                zn = free * (rng.random((B, a.npop)) < pn)
                pn = free * pn
                sN = np.maximum(sN * (rng.random((B, a.npop)) >= a.np_off), zn)
                Iin = Iin + a.np_amp * sN @ Wn.T
                held = sN
            else:
                zn = (rng.random((B, a.npop)) < pn).astype(float)
                Iin = Iin + zn @ Wn.T
                held = zn
            nfire += held.mean()
            if t < a.Tc: ncue += held.mean() / a.Tc
            else: ndel += held.mean() / max(a.D, 1)
            if a.np_learn:                                     # the noise units' own events as actions
                sc = zn - pn if a.np_rule == "score" else zn
                NTr = a.np_lam * NTr + sc[:, :, None] * x[:, None, :]
                NTb = a.np_lam * NTb + sc
                ncnt += zn[:, :, None] * x[:, None, :]; ncb += zn
        Vprev = V.copy()
        V = alpha * V + Iin + xi
        NT = alpha * NT + xi                                   # the noise as it sits in V
        thr = 1.0 + a.beta * A - bias
        psi = gamma * np.maximum(0.0, 1.0 - np.abs(V - thr))
        if a.tag == "spike_noA":
            e = psi[:, :, None] * ZFc[:, None, :]
        else:
            e = psi[:, :, None] * (ZFc[:, None, :] - a.beta * epsA)
        epsA = psi[:, :, None] * ZFc[:, None, :] + (rho - psi * a.beta)[:, :, None] * epsA
        if a.drift or a.nhomeo:                                # drift: (psi - psibar) pre normXi, short trace
            DTr = a.drift_lam * DTr + ((psi - psibar)[:, :, None] * ZF[:, None, :] * (NT / a.noise ** 2)[:, :, None])
            psibar = 0.999 * psibar + 0.001 * psi.mean(0)
            HTr += DTr / (a.Tc + a.D)                          # the homeostat is applied every step: mean trace
        z = (V > thr).astype(float)
        if a.drift and a.drift_gate != "none":              # gated drift: the short drift trace enters the credit trace at spikes
            if a.drift_gate == "spike":
                dg_ = z
            else:
                dg_ = 0.5 * (1.0 + erf((V - xi - thr) / (a.noise * np.sqrt(2.0))))
            DSTr = (a.lam if a.drift_slow_lam is None else a.drift_slow_lam) * DSTr + dg_[:, :, None] * DTr
        if a.frust:
            Pq += (1.0 - z) * psi / (a.Tc + a.D)
        if a.quiet:
            QTr = a.lam * QTr + (1.0 - z)[:, :, None] * e
        if a.nm:
            nmz = ((1.0 - z) * (V > thr - a.nm_margin))
            nmcount += nmz.mean()
            QTr = a.lam * QTr + nmz[:, :, None] * e
        V -= z * thr
        zc = 0.999 * zc + 0.001 * z.mean(0)
        if a.homeo:
            bias += a.homeo * (a.target - z.mean(0))
        A = rho * A + z
        if a.tag == "bern" and a.p_mode == "oracle":
            hV.append(V.copy()); hA.append(A.copy()); hZF.append(ZF.copy())
        if t < a.Tc:
            cnt += z
        nspk += z.mean()
        if a.tag in ("spike_c", "spike_cA"):                  # was this spike more than usual: (z - zbar) e
            ee = e if a.tag == "spike_c" else psi[:, :, None] * ZFc[:, None, :]
            Tr = a.lam * Tr + (z - zbar)[:, :, None] * ee
            costg += ((z - zc) if a.cost_rel else z)[:, :, None] * e
            zbar = 0.999 * zbar + 0.001 * z.mean(0)
        if a.tag == "bern":
            dvdw = ZFc[:, None, :] - a.beta * epsA                 # dV/dw (adaptation via the e-prop epsA)
            if a.p_mode == "oracle":                               # exact p_t = P(z_t | F_{t-k}) by input rollouts (no injected noise)
                r0 = max(0, t + 1 - a.ok)                             # state index to start from (after step r0-1)
                Vr = np.broadcast_to(hV[r0], (a.oK, B, n)).copy(); Ar = np.broadcast_to(hA[r0], (a.oK, B, n)).copy()
                ZFr = np.broadcast_to(hZF[r0], (a.oK, B, L)).copy()
                for s_ in range(r0, t + 1):
                    rt = np.full((B, L), 0.05)
                    if s_ < a.Tc:
                        rt[np.arange(B), cue] = 0.4
                    xr = (rng.random((a.oK, B, L)) < rt[None]).astype(float)
                    ZFr = alpha * ZFr + xr
                    Vr = alpha * Vr + xr @ W.T
                    thr_r = 1.0 + a.beta * Ar - bias
                    zr = (Vr > thr_r).astype(float)
                    if s_ < t:
                        Vr -= zr * thr_r; Ar = rho * Ar + zr
                pp = np.clip(zr.mean(0), 0.5 / a.oK, 1 - 0.5 / a.oK)
                ker = np.exp(-0.5 * ((Vr - thr_r) / a.oh) ** 2) / (np.sqrt(2 * np.pi) * a.oh)
                dpdw = np.einsum("kbn,kbl->bnl", ker, ZFr) / a.oK
                Tr = a.lam * Tr + ((z - pp) / (pp * (1 - pp)))[:, :, None] * dpdw
                active += (zr.mean(0) > 0).mean()
            elif a.p_mode == "prev":                                     # p from the previous step: no injected noise needed
                mu_i = Imean[None, :]
                width = a.p_temp if a.prev_width == "fixed" else np.sqrt(np.maximum(Ivar, 1e-6))[None, :]
                m = (alpha * Vprev + mu_i - thr) / width
                pp = np.clip(0.5 * (1.0 + erf(m / np.sqrt(2.0))), 1e-6, 1 - 1e-6)
                dz = z - pp
                if a.prev_centre:
                    dz = dz - zpbar[None, :]
                zpbar = 0.999 * zpbar + 0.001 * (z - pp).mean(0)
                sc = dz * np.exp(-0.5 * m * m) / np.sqrt(2 * np.pi) / (width * pp * (1 - pp))
                past = ZFc - x                                         # alpha ZF_{t-1}
                el = (past + xbar[None, :]) if a.prev_elig == "full" else past
                Tr = a.lam * Tr + sc[:, :, None] * (el[:, None, :] - a.beta * epsA)
                Imean = 0.999 * Imean + 0.001 * Iin.mean(0)
                Ivar = 0.999 * Ivar + 0.001 * ((Iin - Imean[None, :]) ** 2).mean(0)
                xbar = 0.999 * xbar + 0.001 * x.mean(0)
                active += (pp > 1e-3).mean()
            elif a.p_mode in ("probit", "probit_raw"):
                m = (V + z * thr - xi - thr) / a.noise                 # V was reset already: undo it; drop this step's noise
                pp = np.clip(0.5 * (1.0 + erf(m / np.sqrt(2.0))), 1e-6, 1 - 1e-6)
                sc = (z - pp) * (np.exp(-0.5 * m * m) / np.sqrt(2 * np.pi) / (a.noise * pp * (1 - pp)) if a.p_mode == "probit" else 1.0)
                active += (pp > 1e-3).mean()
                Tr = a.lam * Tr + sc[:, :, None] * dvdw
            else:
                vp = V + z * thr - (xi if a.p_mode == "sig_pre" else 0.0)     # sig_pre: p from the pre-noise membrane
                pp = 1.0 / (1.0 + np.exp(-np.clip((vp - thr) / a.p_temp, -50, 50)))
                if a.p_mode in ("sig", "sig_pre"):
                    Tr = a.lam * Tr + ((z - pp) / a.p_temp)[:, :, None] * dvdw
                else:
                    Tr = a.lam * Tr + (z - pp)[:, :, None] * e
            costg += z[:, :, None] * e
        if a.tag in ("spike", "spike_noA"):
            Tr = a.lam * Tr + (0.0 if (a.cue_only and t >= a.Tc) else 1.0) * z[:, :, None] * e
            costg += ((z - zc) if a.cost_rel else z)[:, :, None] * e
        elif a.tag in ("eprop", "eprop_spk"):              # reward-based e-prop: e every step, or only at spikes
            Tr = a.lam * Tr + (e if a.tag == "eprop" else z[:, :, None] * e)
            costg += ((z - zc) if a.cost_rel else z)[:, :, None] * e
        elif a.tag == "every":
            Tr = a.lam * Tr + e
            costg += ((z - zc) if a.cost_rel else z)[:, :, None] * e
    logits = cnt @ Rfix
    if b0 == 0: print("logit gap std", round(float((logits[:, 1] - logits[:, 0]).std()), 2))
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    act = (rng.random(B) < p[:, 1]).astype(int)
    R = np.where(act == cue, 1.0, -1.0)
    measuring = a.align and b0 >= a.align_after
    if measuring:
        Gacc += np.einsum("b,bnl->nl", R - rbar[cue], Tr); Gn += B
    if (a.tag != "none" or a.drift or a.nhomeo) and not measuring:
        if a.tag in ("eprop", "eprop_spk"):               # per-neuron learning signal through the feedback B
            oh = np.zeros((B, 2)); oh[np.arange(B), act] = 1.0
            Lsig = (oh - p) @ Bfb.T                            # (B, n)
            gtd = np.einsum("b,bn,bnl->nl", R - rbar[cue], Lsig, Tr) / B
        else:
            gtd = np.einsum("b,bnl->nl", R - rbar[cue], Tr) / B
        g = gtd - a.cost * (absd if a.cost_absd else 1.0) * costg.mean(0) * (np.clip((zc - a.cost_floor) / a.cost_floor, 0, 1)[:, None] if a.cost_floor else 1.0)
        if a.frust:
            dn = R - rbar[cue]; neg = np.maximum(-dn, 0.0)
            if a.frust_mode == "global":
                Ffr = 0.99 * Ffr + 0.01 * neg.mean()
            elif a.frust_mode == "neuron":
                share = Pq / (Pq.mean() + 1e-9)
                Fi = 0.99 * Fi + 0.01 * (neg[:, None] * share).mean(0)
            elif a.frust_mode == "thr":
                bias = 0.999 * bias + a.frust * (neg[:, None] * Pq).mean(0)
            else:
                bias = bias - a.frust * (dn[:, None] * Pq).mean(0)
        if a.quiet or a.nm:
            dq = R - rbar[cue]
            cq = a.quiet or a.nm
            if (a.quiet_mode if a.quiet else a.nm_mode) == "neg":
                g = g + cq * np.einsum("b,bnl->nl", np.maximum(-dq, 0.0), QTr) / B
            else:
                g = g - cq * np.einsum("b,bnl->nl", dq, QTr) / B
        v2 = 0.999 * v2 + 0.001 * g * g
        dW = a.sgd * g if a.sgd else a.eta * g / (np.sqrt(v2) + 1e-8)
        if a.drift:
            gd = np.einsum("b,bnl->nl", R - rbar[cue], DTr if a.drift_gate == "none" else DSTr) / B
            v2d = 0.999 * v2d + 0.001 * gd * gd
            dW -= a.drift * a.eta * gd / (np.sqrt(v2d) + 1e-8)       # descended, as DeltaG in ml_genn: good -> less psi (freeze), bad -> more (explore)
        if a.nhomeo and psitgt is not None:                   # descended: below target -> raise sensitivity
            dev = np.minimum(psibar - psitgt, 0.0)
            gh = absd * dev[:, None] * HTr.mean(0)
            v2h = 0.999 * v2h + 0.001 * gh * gh
            dW -= a.nhomeo * a.eta * gh / (np.sqrt(v2h) + 1e-8)
        if a.freeze_bg:
            dW[:, 2:] = 0.0
        if a.npop and a.np_learn:                             # learned noise: fast, its own normaliser
            dn = R - (rbn[cue] if a.np_base_lr else rbar[cue])
            if a.np_shuffle:
                dn = rng.permutation(dn)
            gn = np.einsum("b,bkl->kl", dn, NTr) / B - a.np_cost * ncnt.mean(0); gb = (dn[:, None] * NTb).mean(0) - a.np_cost * ncb.mean(0)
            if a.np_centre:
                gn = gn - gn.mean(0, keepdims=True); gb = gb - gb.mean()
            v2n = 0.999 * v2n + 0.001 * gn * gn; v2b = 0.999 * v2b + 0.001 * gb * gb
            Un += a.np_learn * gn / (np.sqrt(v2n) + 1e-8); bn += a.np_learn * gb / (np.sqrt(v2b) + 1e-8)
        W += dW
        if a.clamp:
            np.maximum(W, 0.0, out=W)
    if a.ro_lr and not measuring:                             # readout policy gradient (the forward weights FA aligns)
        oh_ = np.zeros((B, 2)); oh_[np.arange(B), act] = 1.0
        Rfix += a.ro_lr * np.einsum("b,bn,bk->nk", R - rbar[cue], cnt, oh_ - p) / B
        if a.fb == "exact":
            Bfb = Rfix.copy()
    absd = 0.99 * absd + 0.01 * np.abs(R - rbar[cue]).mean()
    if a.nhomeo and psitgt is None and b0 + B >= a.nhomeo_warm:
        psitgt = np.maximum(psibar.copy(), 1e-4)
    for c in (0, 1):                                          # the noise units' slow baseline
        if a.np_base_lr and (cue == c).any():
            rbn[c] += a.np_base_lr * (R[cue == c].mean() - rbn[c])
    for c in (0, 1):                                          # the critic: V(cue)
        if (cue == c).any():
            rbar[c] += 0.02 * (R[cue == c].mean() - rbar[c])
    accs += list(R > 0); rates.append(nspk / (a.Tc + a.D))
    if a.npop:
        if b0 == 0: nq = [ncue, ndel, 0, 0]
        nq[2], nq[3] = ncue, ndel
    if (b0 + B) % a.block == 0:
        out.append((b0 + B, np.mean(accs), np.mean(rates))); accs, rates = [], []

print(f"drift {a.drift} tag {a.tag:9s} D {a.D:4d} lam {a.lam} seed {a.seed} cost {a.cost}: acc per block "
      + " ".join(f"{r[1]:.2f}" for r in out) + f" | spikes/step/neuron {out[0][2]:.3f} -> {out[-1][2]:.3f}"
      + (f" | noise on cue/delay {nq[0]:.3f}/{nq[1]:.3f} -> {nq[2]:.3f}/{nq[3]:.3f}" if a.npop else ""))
if a.tag == "bern": print(f"steps with p > 1e-3 (writes that matter): {active / (a.trials / B * (a.Tc + a.D)):.4f} per neuron-step")
if a.nm: print(f"near-miss events/step/neuron {nmcount / (a.trials / B * (a.Tc + a.D)):.4f}")
print(f"W end: cue lines mean {W[:, :2].mean():+.3f}, bg lines mean {W[:, 2:].mean():+.3f}, frac bg<0 {(W[:, 2:] < 0).mean():.2f}")
if a.align:
    useful = Rfix[:, 0] - Rfix[:, 1]                 # cue 0 line: raise neurons that vote for action 0
    g0, g1 = Gacc[:, 0] / Gn, Gacc[:, 1] / Gn
    target = np.concatenate([useful, -useful]); got = np.concatenate([g0, g1])
    se = np.concatenate([g0, g1]).std() / np.sqrt(1)
    print(f"ALIGN tag {a.tag} D {a.D} lam {a.lam}: sign agreement {np.mean(np.sign(got) == np.sign(target)):.2f}, "
          f"corr {np.corrcoef(got, target)[0, 1]:.2f}, bg-line mean update {Gacc[:, 2:].mean() / Gn:+.4f} vs cue |mean| {np.abs(got).mean():.4f}")
