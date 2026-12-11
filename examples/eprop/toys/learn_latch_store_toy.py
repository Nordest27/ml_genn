"""Many-valued store (2026-12-11, nav toy diagnosis): can writers + latches learn to hold ONE OF V values and overwrite it?
A cue (one of V channel groups, rate 0.6 for TC steps) arrives at t = 0 and then with prob P_C per step; between cues
the input is background noise. Every step the output (softmax over V) must report the last cue m_t. Scored on hidden
steps (>= TC after the last onset: only memory can answer). Chance 1 / V.
Network as learn_latch_fast_toy.py: inputs -> writers (plastic) -> latches (sticky stochastic switches, Wl sparse,
+L learns it) -> readers (latches + inputs, plastic) -> output softmax (plastic). Readers / output: exact credit.
Latch credit C_k = sum_r Dread_rk C_r. Writers: tagsepg (device form: held flip tag T on writer->latch, reach-gated
writer trace), latches +L (held switch tag).
   oracle   latch k = 1[m == k] (k < V): the readout ceiling
   frozen   writers / latches fixed
   tagsepg+L
Env: TOY_V (7) TOY_HL (32) TOY_HW (48) TOY_T (200) TOY_PC (1/40) TOY_LAM (0.99) TOY_TH_OFF (3.5) TOY_POOL
Usage: python learn_latch_store_toy.py seeds [batches] [eta] [arms]
"""
import os
import sys
import numpy as np
from multiprocessing import Pool

E = os.environ.get
V, HL, HW, HR = int(E("TOY_V", 7)), int(E("TOY_HL", 32)), int(E("TOY_HW", 48)), 48
T, P_C, LAM = int(E("TOY_T", 200)), float(E("TOY_PC", 1 / 40)), float(E("TOY_LAM", 0.99))
TC, NOISE, NOISE_O, TH_ON, TH_OFF = 5, 0.4, 0.3, float(E("TOY_TH_ON", 1.5)), float(E("TOY_TH_OFF", 3.5))
NCH = 4
CONJ = E("TOY_CONJ", "0") == "1"   # the target needs the stored value WITH a changing input (nav-like readout):
P_P = float(E("TOY_PP", 0.2))      # a position p (one-hot, always visible) moves +-1 with prob P_P; target sign(m - p)
NOUT = 3 if CONJ else V
AUX = E("TOY_AUX", "0")   # "1": an auxiliary head reports m (softmax over V) every step; "vis": only on cue-visible steps            # (left / here / right)
NIN = V * NCH + (V if CONJ else 0)
B = 16
GROUP = int(os.environ.get("TOY_GROUP", 1))   # exclusion latch groups of this size (HL must divide)


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def unit(G):
    return G / (np.sqrt((G ** 2).mean()) + 1e-12)


def p_on(s, a):
    return np.where(s == 0, sig((a - TH_ON) / NOISE), 1 - sig((-a - TH_OFF) / NOISE))


def schedule(rng):
    rate = np.full((B, T, NIN), 0.02)
    m = np.zeros((B, T), int); hid = np.zeros((B, T), bool); pos = np.zeros((B, T), int)
    for b in range(B):
        cur, since, pp = int(rng.integers(0, V)), 0, int(rng.integers(0, V))
        for t in range(T):
            if CONJ:
                if rng.random() < P_P:
                    pp = int(np.clip(pp + rng.choice((-1, 1)), 0, V - 1))
                pos[b, t] = pp
                rate[b, t, V * NCH + pp] = 0.9
            if t == 0 or (t >= TC and rng.random() < P_C):
                cur, since = int(rng.integers(0, V)), 0
                rate[b, t:t + TC, NCH * cur:NCH * cur + NCH] = 0.6
            m[b, t], hid[b, t] = cur, since >= TC
            since += 1
    return rate, m, hid, pos


def run(args):
    seed, batches, eta, arm = args
    learn_l = arm.endswith("+L")
    arm = arm[:-2] if learn_l else arm
    rng = np.random.default_rng(seed)
    Win = rng.normal(0, 1.5, (HW, NIN)); bw = rng.normal(-2.5, 0.3, HW)
    Wl = rng.normal(0, 1.2, (HL, HW)) * (rng.random((HL, HW)) < 0.4); bl = rng.normal(-0.5, 0.2, HL)
    mask_l = Wl != 0
    Wrs = rng.normal(0, 1.0, (HR, HL)); Wrx = rng.normal(0, 0.8, (HR, NIN)); br = rng.normal(-1.0, 0.2, HR)
    Wo = rng.normal(0, 0.3, (HR, NOUT)); Wa = rng.normal(0, 0.3, (HR, V))
    rng = np.random.default_rng(10_000 + seed)
    acc_h, acc_v, ch, cvv = [], [], [], []
    for it in range(batches):
        rate, m, hid, pos = schedule(rng)
        x = (rng.random((B, T, NIN)) < rate).astype(float)
        s = np.zeros((B, HL))
        GWin = np.zeros_like(Win); GWl = np.zeros_like(Wl); GWrs = np.zeros_like(Wrs); GWrx = np.zeros_like(Wrx)
        GWo = np.zeros_like(Wo); GWa = np.zeros_like(Wa)
        Tt = np.zeros((B, HL, HW)); ew = np.zeros((B, HW, NIN)); S = np.zeros((B, HL, HW))
        hh = nh = hv = nv = 0
        for t in range(T):
            xt = x[:, t]
            pw = sig((xt @ Win.T + bw) / NOISE)
            zw = (rng.random((B, HW)) < pw).astype(float)
            psi_w = pw * (1 - pw) / NOISE
            a = zw @ Wl.T + bl
            up = a[:, None, :] + Wl.T[None] * (1 - zw)[:, :, None]
            dn = a[:, None, :] - Wl.T[None] * zw[:, :, None]
            dlt = p_on(s[:, None, :], up) - p_on(s[:, None, :], dn)                 # (B, HW, HL)
            son, soff = sig((a - TH_ON) / NOISE), sig((-a - TH_OFF) / NOISE)
            slope = np.where(s == 0, son * (1 - son), soff * (1 - soff)) / NOISE
            s_prev = s
            s = (rng.random((B, HL)) < p_on(s, a)).astype(float)
            if GROUP > 1:   # exclusion latches (user 2026-12-11): a latch switching on resets the rest of its group
                new = ((s == 1) & (s_prev == 0)).reshape(B, HL // GROUP, GROUP)
                win = (new * rng.random(new.shape)).argmax(2)                      # one newcomer per group wins
                onehot = (np.arange(GROUP)[None, None, :] == win[..., None])
                anyn = new.any(2, keepdims=True)
                s = np.where(anyn, onehot, s.reshape(B, HL // GROUP, GROUP)).reshape(B, HL).astype(float)
            if arm == "oracle":
                s = np.zeros((B, HL)); s[np.arange(B), m[:, t]] = 1.0
            ar = s @ Wrs.T + xt @ Wrx.T + br
            pr = sig(ar / NOISE)
            zr = (rng.random((B, HR)) < pr).astype(float)
            lo = zr @ Wo / NOISE_O
            po = np.exp(lo - lo.max(1, keepdims=True)); po /= po.sum(1, keepdims=True)
            lab = (np.sign(m[:, t] - pos[:, t]) + 1) if CONJ else m[:, t]
            tgt = np.zeros((B, NOUT)); tgt[np.arange(B), lab] = 1.0
            L = tgt - po
            ok = po.argmax(1) == lab
            h = hid[:, t]
            hh += ok[h].sum(); nh += h.sum(); hv += ok[~h].sum(); nv += (~h).sum()
            GWo += zr.T @ L
            Cr = (L @ Wo.T) / NOISE_O
            if AUX != "0":
                la = zr @ Wa / NOISE_O
                pa_ = np.exp(la - la.max(1, keepdims=True)); pa_ /= pa_.sum(1, keepdims=True)
                ta = np.zeros((B, V)); ta[np.arange(B), m[:, t]] = 1.0
                La = (ta - pa_) * ((~hid[:, t])[:, None] if AUX == "vis" else 1.0)
                GWa += zr.T @ La
                Cr = Cr + (La @ Wa.T) / NOISE_O
            psi_r = pr * (1 - pr) / NOISE
            GWrs += (Cr * psi_r).T @ s
            GWrx += (Cr * psi_r).T @ xt
            if arm in ("frozen", "oracle"):
                continue
            ru = ar[:, :, None] + Wrs[None] * (1 - s)[:, None, :]
            rd = ar[:, :, None] - Wrs[None] * s[:, None, :]
            Ck = np.einsum("brk,br->bk", sig(ru / NOISE) - sig(rd / NOISE), Cr)
            if GROUP > 1 and E("TOY_GCRED", "1") == "1":   # a switch-on also wipes the group's held latch: subtract its credit
                held = (s_prev * Ck).reshape(B, HL // GROUP, GROUP).sum(2, keepdims=True)
                Ck = (Ck.reshape(B, HL // GROUP, GROUP) - held * (1 - s_prev.reshape(B, HL // GROUP, GROUP))).reshape(B, HL)
            Tt = LAM * Tt + dlt.transpose(0, 2, 1)
            g = np.abs(dlt).sum(2)
            ew = LAM * ew + (g * psi_w)[:, :, None] * xt[:, None, :]
            GWin += np.einsum("bj,bji->ji", np.einsum("bkj,bk->bj", Tt, Ck), ew)
            WC = float(E("TOY_WCOST", 0))
            if WC > 0:   # per-spike cost on the writers (the device's spike_cost): pushes their rates down
                GWin -= WC * np.einsum("bj,bi->ji", psi_w, xt)
            if learn_l:
                S = LAM * S + slope[:, :, None] * zw[:, None, :]
                GWl += np.einsum("bk,bkj->kj", Ck, S)
        acc_h.append(hh / max(nh, 1)); acc_v.append(hv / max(nv, 1))
        Wo += eta * unit(GWo)
        if AUX != "0":
            Wa += eta * unit(GWa)
        Wrs += eta * unit(GWrs); Wrx += eta * unit(GWrx)
        if arm not in ("frozen", "oracle"):
            Win += eta * unit(GWin)
            if learn_l:
                Wl += eta * unit(GWl) * mask_l
    n = len(acc_h)
    return float(np.mean(acc_v[int(0.8 * n):])), float(np.mean(acc_h[int(0.8 * n):]))


def summary(a):
    a = np.array(a, float)
    return f"{a.mean():.3f}+-{a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0:.3f}"


if __name__ == "__main__":
    NS = int(sys.argv[1])
    batches = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    eta = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
    arms = sys.argv[4].split(",") if len(sys.argv) > 4 else ["oracle", "frozen", "tagsepg+L"]
    jobs = [(s, batches, eta, a) for a in arms for s in range(NS)]
    with Pool(min(len(jobs), int(E("TOY_POOL", 12)))) as p:
        res = p.map(run, jobs)
    print(f"store toy  V {V}  writers {HW} latches {HL} readers {HR}  T {T}  P_C {P_C:.3g}  TH_OFF {TH_OFF}  "
          f"batches {batches} x {B}  eta {eta}  seeds {NS}")
    print(f"last 20% accuracy: cue visible | hidden (chance {1 / V:.3f})")
    for a in arms:
        r = [x for (s, b, e, aa), x in zip(jobs, res) if aa == a]
        print(f"{a:10s} {summary([v for v, h in r])} | {summary([h for v, h in r])}", flush=True)
