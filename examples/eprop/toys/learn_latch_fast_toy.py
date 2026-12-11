"""Latch credit inside a fast task (user 2026-12-11): a decision every step, mostly reactive, sometimes needing memory
(like snake: the apple visible -> react; hidden -> remember where it was).

Every step t the output must report y_t:
    y_t = r_t                 outside memory blocks (q_t = 0): the reactive input r_t (flips with prob P_R per step)
    y_t = r_t XOR m_t         inside memory blocks (q_t = 1, entered / left with prob P_Q per step)
m_t = the last cue: cues (one of two 4-channel groups, rate 0.6 for TC steps) arrive at t = 0 and then with prob P_C per
step, so the latches must be overwritten by cues and ignore the reactive input (which also drives the writers).
A reactive-only network scores ~1.0 outside and 0.5 inside the memory blocks.

Network (all Bernoulli, noise NOISE): inputs x (cue 8, reactive 8, context q 4) -> writers (Win, plastic) -> latches
(stochastic sticky switches as in learn_latch_src_toy.py, Wl fixed sparse; learned with +L) -> readers (see the latch
states and the reactive + context inputs; plastic) -> output p_t = sig(Wo zr / NOISE_O) (plastic). Readers and output
always learn (exact output credit, e-prop form), so every arm keeps the reactive part; the arms differ in the writers'
(and latches') credit. Latch credit each step: C_k(t) = sum_r Dread_rk(t) C_r(t) (the latch state's flip effect on the
readers x the readers' credit C_r = Wo_r L_t / NOISE_O).
   oracle    the ceiling: latches 0 / 1 hold m_t / 1 - m_t exactly (the rest off); writers do not learn
   frozen    writers and latches do not learn (the reactive-only network + whatever the random latches hold)
   out       instantaneous: credit_j(t) = sum_k Delta_kj(t) C_k(t), dWin = sum_t credit psi x
   tag       held write tag per (writer synapse, latch): E_kji <- LAM E + Delta_kj psi_j x_i, dWin = sum_t sum_k C_k E_kji
   tagsepg   the device form: T_kj <- LAM T + Delta_kj on the writer->latch synapse, the writer's trace gated by its
             reach e_ji <- LAM e + g_j psi_j x_i (g_j = sum_k |Delta_kj|), dWin = sum_t (sum_k T_kj C_k) e_ji
   {arm}+L   the latch inputs learn by their held switch tag: S_kj <- LAM S + slope_k z_j, dWl = sum_t C_k S_kj
Device-gap switches (env): TOY_CREDIT "exact" | "back" | "c". "back" (the device default): the readers' C_r = b_r L_t learned by NLMS toward their
exact credit, and the latches' credit is the one hop Back_k = sum_r Dread_rk C_r over those learned C_r. "c": the latches' credit is the learned mean Jacobian C_k = b_k L_t
(one scalar per latch, NLMS toward the exact one-hop Back_k = sum_r Dread_rk C_r, rate TOY_BETA 0.01: the device's
feedback links, L the output's signal) instead of the exact C_k; TOY_OUT_FROZEN 1: the output weights stay random (the
motor-frozen snake: the readers are the only reading layer that learns).
Updates: unit rms per batch, step eta, every population. Env: TOY_LAM (0.99) TOY_T (200) TOY_PC (1/60) TOY_PR (0.2)
TOY_PQ (0.05) TOY_POOL.
Usage: python learn_latch_fast_toy.py seeds [batches] [eta] [arms]
"""
import os
import sys
import numpy as np
from multiprocessing import Pool

NC, NRE, NQ = 8, 8, 4
NIN = NC + NRE + NQ
HW, HL, HR = 32, 16, 32
TC, NOISE, NOISE_O, TH_ON, TH_OFF = 5, 0.4, 0.3, 1.5, 3.5
B = 16
LAM = float(os.environ.get("TOY_LAM", 0.99))
T = int(os.environ.get("TOY_T", 200))
P_C = float(os.environ.get("TOY_PC", 1 / 60))
P_R = float(os.environ.get("TOY_PR", 0.2))
P_Q = float(os.environ.get("TOY_PQ", 0.05))
CREDIT = os.environ.get("TOY_CREDIT", "exact")
BETA = float(os.environ.get("TOY_BETA", 0.01))
OUT_FROZEN = os.environ.get("TOY_OUT_FROZEN", "0") == "1"
DEEP = os.environ.get("TOY_DEEP", "0") == "1"   # (2026-12-11) a second reader layer: latches -> readers -> readers2 -> output
ARMS = ("oracle", "frozen", "out", "tag", "tagsepg", "out+L", "tag+L", "tagsepg+L")


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def unit(G):
    return G / (np.sqrt((G ** 2).mean()) + 1e-12)


def make(rng):
    Win = rng.normal(0, 1.5, (HW, NIN))
    bw = rng.normal(-2.5, 0.3, HW)
    Wl = rng.normal(0, 1.2, (HL, HW)) * (rng.random((HL, HW)) < 0.4)
    bl = rng.normal(-0.5, 0.2, HL)
    Wrs = rng.normal(0, 1.0, (HR, HL))
    Wrx = rng.normal(0, 1.0, (HR, NRE + NQ))
    br = rng.normal(-0.5, 0.2, HR)
    Wo = rng.normal(0, 0.3, HR)
    W2 = rng.normal(0, 1.0, (HR, HR)) * (rng.random((HR, HR)) < 0.5)
    b2 = -0.25 * W2.sum(1) - 0.3
    return Win, bw, Wl, bl, Wrs, Wrx, br, Wo, W2, b2


def p_on(s, a):
    """P(latch on after the step) in its current state"""
    return np.where(s == 0, sig((a - TH_ON) / NOISE), 1 - sig((-a - TH_OFF) / NOISE))


def schedule(rng):
    """(B, T) cue onsets / labels, reactive r_t, context q_t, memory m_t, target y_t; inputs rates (B, T, NIN)"""
    rate = np.full((B, T, NIN), 0.02)
    m = np.zeros((B, T), int); r = np.zeros((B, T), int); q = np.zeros((B, T), int)
    for b in range(B):
        cur_m, cur_r, cur_q = int(rng.integers(0, 2)), int(rng.integers(0, 2)), 0
        onsets = [0] + [t for t in range(TC, T) if rng.random() < P_C]
        lab = {t: (cur_m if t == 0 else int(rng.integers(0, 2))) for t in onsets}
        for t in range(T):
            if t in lab:
                cur_m = lab[t]
                rate[b, t:t + TC, 4 * cur_m:4 * cur_m + 4] = 0.6
            if t > 0 and rng.random() < P_R:
                cur_r = 1 - cur_r
            if t > TC and rng.random() < P_Q:
                cur_q = 1 - cur_q
            m[b, t], r[b, t], q[b, t] = cur_m, cur_r, cur_q
            rate[b, t, NC + 4 * cur_r:NC + 4 * cur_r + 4] = 0.6
            if cur_q:
                rate[b, t, NC + NRE:] = 0.6
    y = np.where(q == 1, r ^ m, r)
    return rate, y, q, m


def run(args):
    seed, batches, eta, arm = args
    learn_l = arm.endswith("+L")
    arm = arm[:-2] if learn_l else arm
    rng = np.random.default_rng(seed)
    Win, bw, Wl, bl, Wrs, Wrx, br, Wo, W2, b2 = make(rng)
    brd2 = np.zeros(HR)
    mask_l = Wl != 0
    bk = np.zeros(HL); brd = np.zeros(HR)
    rng = np.random.default_rng(10_000 + seed)
    curve_r, curve_m, acc_r, acc_m = [], [], [], []
    for it in range(batches):
        rate, y, q, mm = schedule(rng)
        x = (rng.random((B, T, NIN)) < rate).astype(float)
        s = np.zeros((B, HL))
        GWin = np.zeros((HW, NIN)); GWl = np.zeros((HL, HW))
        GWrs = np.zeros((HR, HL)); GWrx = np.zeros((HR, NRE + NQ)); GWo = np.zeros(HR); GW2 = np.zeros((HR, HR))
        E = np.zeros((B, HL, HW, NIN)) if arm == "tag" else None
        Tt = np.zeros((B, HL, HW)); ew = np.zeros((B, HW, NIN)); S = np.zeros((B, HL, HW))
        hit_r = hit_m = n_r = n_m = 0
        for t in range(T):
            xt = x[:, t]
            pw = sig((xt @ Win.T + bw) / NOISE)
            zw = (rng.random((B, HW)) < pw).astype(float)
            psi_w = pw * (1 - pw) / NOISE
            a = zw @ Wl.T + bl
            # writers' flip effect on the latches' switch (B, HW, HL), and the latches' own switch slope
            up = a[:, None, :] + Wl.T[None] * (1 - zw)[:, :, None]
            dn = a[:, None, :] - Wl.T[None] * zw[:, :, None]
            sx = s[:, None, :]
            dlt = p_on(sx, up) - p_on(sx, dn)
            son, soff = sig((a - TH_ON) / NOISE), sig((-a - TH_OFF) / NOISE)
            slope = np.where(s == 0, son * (1 - son), soff * (1 - soff)) / NOISE
            pon = p_on(s, a)
            s = (rng.random((B, HL)) < pon).astype(float)
            if arm == "oracle":
                s = np.zeros((B, HL)); s[:, 0] = mm[:, t]; s[:, 1] = 1 - mm[:, t]
            # readers and output
            xr = xt[:, NC:]
            ar = s @ Wrs.T + xr @ Wrx.T + br
            pr = sig(ar / NOISE)
            zr = (rng.random((B, HR)) < pr).astype(float)
            if DEEP:
                a2 = zr @ W2.T + b2
                p2 = sig(a2 / NOISE)
                z2 = (rng.random((B, HR)) < p2).astype(float)
                po = sig(z2 @ Wo / NOISE_O)
            else:
                po = sig(zr @ Wo / NOISE_O)
            L = y[:, t] - po
            ok = (po > 0.5) == (y[:, t] == 1)
            mq = q[:, t] == 1
            hit_m += ok[mq].sum(); n_m += mq.sum(); hit_r += ok[~mq].sum(); n_r += (~mq).sum()
            # output and readers learn every step (exact credit)
            if DEEP:   # exact credit through readers2 (they learn too)
                GWo += z2.T @ L
                C2 = Wo[None, :] * L[:, None] / NOISE_O
                psi_2 = p2 * (1 - p2) / NOISE
                GW2 += (C2 * psi_2).T @ zr
                u2 = a2[:, :, None] + W2[None] * (1 - zr)[:, None, :]
                d2 = a2[:, :, None] - W2[None] * zr[:, None, :]
                D21 = sig(u2 / NOISE) - sig(d2 / NOISE)          # (B, r2, r1)
                Cr = np.einsum("bqr,bq->br", D21, C2)
            else:
                GWo += zr.T @ L
                Cr = Wo[None, :] * L[:, None] / NOISE_O
            psi_r = pr * (1 - pr) / NOISE
            GWrs += (Cr * psi_r).T @ s
            GWrx += (Cr * psi_r).T @ xr
            if arm in ("frozen", "oracle"):
                continue
            # latch credit through the readers: flip effect of s_k on reader r
            ru = ar[:, :, None] + Wrs[None] * (1 - s)[:, None, :]
            rd = ar[:, :, None] - Wrs[None] * s[:, None, :]
            dread = sig(ru / NOISE) - sig(rd / NOISE)                 # (B, HR, HL)
            Ck = np.einsum("brk,br->bk", dread, Cr)                    # (B, HL)
            if DEEP and CREDIT in ("back", "back2"):
                # readers2 learn C2l = b2 L (NLMS toward their exact credit); readers learn C1l = b1 L toward their
                # one-hop Back1 = sum D21 C2l; back: latches get sum dread C1l; back2: two hops of state, sum dread Back1
                C2l = brd2[None, :] * L[:, None]
                brd2 += BETA * ((C2 - C2l) * L[:, None]).mean(0) / ((L ** 2).mean() + 1e-6)
                back1 = np.einsum("bqr,bq->br", D21, C2l)
                C1l = brd[None, :] * L[:, None]
                brd += BETA * ((back1 - C1l) * L[:, None]).mean(0) / ((L ** 2).mean() + 1e-6)
                Ck = np.einsum("brk,br->bk", dread, back1 if CREDIT == "back2" else C1l)
            elif CREDIT == "back":                                       # one hop over the readers' learned C
                Crl = brd[None, :] * L[:, None]
                brd += BETA * ((Cr - Crl) * L[:, None]).mean(0) / ((L ** 2).mean() + 1e-6)
                Ck = np.einsum("brk,br->bk", dread, Crl)
            elif CREDIT == "c":                                          # the learned mean Jacobian, NLMS on Back
                back = Ck
                Ck = bk[None, :] * L[:, None]
                bk += BETA * ((back - Ck) * L[:, None]).mean(0) / ((L ** 2).mean() + 1e-6)
            if arm == "out":
                cred = np.einsum("bjk,bk->bj", dlt, Ck)
                GWin += (cred * psi_w).T @ xt
            elif arm == "tag":
                E = LAM * E + np.einsum("bjk,bj,bi->bkji", dlt, psi_w, xt)
                GWin += np.einsum("bk,bkji->ji", Ck, E)
            elif arm == "tagsepg":
                Tt = LAM * Tt + dlt.transpose(0, 2, 1)
                g = np.abs(dlt).sum(2)
                ew = LAM * ew + (g * psi_w)[:, :, None] * xt[:, None, :]
                GWin += np.einsum("bj,bji->ji", np.einsum("bkj,bk->bj", Tt, Ck), ew)
            if learn_l:
                lam_l = 0.0 if arm == "out" else LAM
                S = lam_l * S + slope[:, :, None] * zw[:, None, :]
                GWl += np.einsum("bk,bkj->kj", Ck, S)
        acc_r.append(hit_r / max(n_r, 1)); acc_m.append(hit_m / max(n_m, 1))
        if not OUT_FROZEN:
            Wo += eta * unit(GWo)
        Wrs += eta * unit(GWrs); Wrx += eta * unit(GWrx)
        if DEEP:
            W2 += eta * unit(GW2) * (W2 != 0)
        if arm not in ("frozen", "oracle"):
            Win += eta * unit(GWin)
            if learn_l:
                Wl += eta * unit(GWl) * mask_l
        if (it + 1) % 25 == 0:
            curve_r.append(float(np.mean(acc_r[-25:]))); curve_m.append(float(np.mean(acc_m[-25:])))
    return dict(r=curve_r, m=curve_m)


def summary(a):
    a = np.array(a, float)
    return f"{a.mean():.3f}+-{a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0:.3f}"


if __name__ == "__main__":
    NS = int(sys.argv[1])
    batches = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    eta = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
    if len(sys.argv) > 4:
        ARMS = tuple(sys.argv[4].split(","))
    jobs = [(s, batches, eta, arm) for arm in ARMS for s in range(NS)]
    with Pool(min(len(jobs), int(os.environ.get("TOY_POOL", 12)))) as pool:
        out = pool.map(run, jobs)
    res = {(j[3], j[0]): o for j, o in zip(jobs, out)}
    print(f"credit {CREDIT} (beta {BETA})  output frozen {OUT_FROZEN}")
    print(f"latch fast-task toy  writers {HW} latches {HL} readers {HR}  T {T}  P_C {P_C:.3g} P_R {P_R} P_Q {P_Q}  "
          f"LAM {LAM}  batches {batches} x {B}  eta {eta}  seeds {NS}")
    print("accuracy (last 20%): reactive steps | memory steps (reactive-only ~1.0 | 0.5)")
    for arm in ARMS:
        cr = [np.array(res[(arm, s)]["r"]) for s in range(NS)]
        cm = [np.array(res[(arm, s)]["m"]) for s in range(NS)]
        n = len(cr[0])
        print(f"{arm:10s} {summary([c[int(0.8 * n):].mean() for c in cr])} | "
              f"{summary([c[int(0.8 * n):].mean() for c in cm])}   (memory first 25: {summary([c[0] for c in cm])})",
              flush=True)
