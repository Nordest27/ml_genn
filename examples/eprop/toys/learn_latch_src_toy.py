"""Learning a delayed cue through latches: output-Jacobian credit vs the latches as sources (user 2026-12-10, "sources
beyond the outputs": a source only helps where its credit carries information the outputs' current Jacobian lacks).
Network (latch_cf_toy.py): cue c in {0, 1} drives input channels for TC steps, then a hold of D steps; Bernoulli writers
(input -> writers, PLASTIC) drive latches (writers -> latches, fixed, mixed sign); latch k switches off -> on with prob
sig((a_k - TH_ON) / NOISE), on -> off with prob sig((-a_k - TH_OFF) / NOISE), else holds. Fixed readout at the end:
p_out = sig(Wo . s(T) / NOISE_O), target y = c. The output's learning signal L = y - p_out exists only at T.
Writer weight update (e-prop form), unit rms per batch: dWin_ji = sum_t credit_j(t) psi_j(t) x_i(t), psi = p(1 - p) / NOISE.
Latch credit at T (what the outputs' Jacobian gives a latch): C_k = (p_out(s_k = 1) - p_out(s_k = 0)) L.
Delta_kj(t) = expected effect of z_j(t) = 1 vs 0 on latch k's switch at t + 1 in its current state (the flip effect).
   frozen    no writer learning
   out       the learned-feedback design as it stands: one step at T, credit_j = sum_k Delta_kj(T) C_k for every t
             (an e-prop trace over the trial; the writers' influence on the latches NOW, in the latches' state NOW)
   tag       the latches as sources with a held write tag: credit_j(t) = sum_k Delta_kj(t) C_k (the flip effect at the
             write, held by the synapse until the latch's credit arrives at T)
   mix{a}    unit(out) + a (unit(tag) - unit(out)) per batch (the C + a (L - C) blend; mix0 = out, mix1 = tag)
   noise     REINFORCE: (r - rbar) (z_j(t) - p_j(t)) / psi_j(t), r = -L^2 / 2 (Bernoulli credit, no Jacobian)
   tagsep    the device form of tag (product of sums): a tag on each writer -> latch synapse, tag_kj = sum_t
             Delta_kj(t), times the writer's own e-prop trace e_ji = sum_t psi_j(t) x_i(t):
             dWin_ji = (sum_k tag_kj C_k) e_ji  (state: one number per writer->latch synapse, none per (i, j, k))
   tagsepg   tagsep whose writer trace is gated by the writer's current reach into the latches, g_j(t) = sum_k
             |Delta_kj(t)| (one scalar per writer, sent back over the same synapses): e_ji = sum_t g_j psi_j x_i
             (the hold-time noise in the writer's trace stops diluting the write-time terms)
   act       the latch switch as an ACTION (user 2026-12-11): latch k's transition is a Bernoulli decision with
             P_k = P(on after the step); its score sc_k = (s_k' - P_k) / (P_k (1 - P_k)) (writes and forgets alike);
             the writers' Jacobian to that action is the flip effect Delta_kj (exact here, learned on the device);
             credit_j(t) = sum_k sc_k(t) Delta_kj(t) is written into a trial-long trace (lambda 1) and judged by the
             end-of-trial delta = r - rbar, r = -L^2/2: dWin_ji = delta sum_t credit_j psi_j x_i (no readout Jacobian)
   tagd{lam} tag with the device's running-mean tag: the write at t is weighted lam^(T-1-t) at the read (the
             device's jacobian_tag_decay; tag = held for the whole trial)
   actg      act with the score's division dropped, sc = s' - P (the decision's own uncertainty P(1-P) gates it:
             near-certain hold steps write ~nothing; biased like spike_write_kappa)
   actev     act with only the switch steps written (s' != s): the event-only form, biased like spike_write
   {arm}+L   the latch input weights Wl learn too, by their own switch tag: dWl_kj = C_k sum_t dP_k(t)/da_k z_j(t)
             (dP/da the switch probability's slope in the latch's current state), same eta, unit rms per batch
Usage: python learn_latch_src_toy.py seeds D[,D...] [batches] [eta] [arms]
"""
import os
import sys
import numpy as np
from multiprocessing import Pool

DIST = float(os.environ.get("TOY_DIST", 0.0))   # distractors (user 2026-12-11: inputs overwrite the latches all the
# time, the latches must learn which input matters): 8 more channels; bursts of a random label (one of two 4-channel
# groups at rate 0.6 for TC steps) start with probability DIST per step over the whole trial, cue window included
NIN, HW, HL = (16 if DIST > 0 else 8), 32, 16
TC, NOISE, NOISE_O, TH_ON = 5, 0.4, 0.3, 1.5
TH_OFF = float(os.environ.get("TOY_TH_OFF", 2.5))   # larger: stickier latches (fewer hold-time losses)
R_KIND = os.environ.get("TOY_R", "l2")             # act reward: "l2" -L^2/2 | "logp" log p(correct)
RBAR = os.environ.get("TOY_RBAR", "global")        # act baseline: "global" | "cue" (one running mean per cue)
B = 16
ARMS = ("frozen", "out", "tag", "mix0.3", "noise")


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def make(rng):
    Win = rng.normal(0, 1.5, (HW, NIN))
    bw = rng.normal(-2.5, 0.3, HW)
    Wl = rng.normal(0, 1.2, (HL, HW)) * (rng.random((HL, HW)) < 0.4)
    bl = rng.normal(-0.5, 0.2, HL)
    Wo = rng.normal(0, 1.0, HL)
    return Win, bw, Wl, bl, Wo


def latch_step(s, a, u):
    on = (s == 0) & (u < sig((a - TH_ON) / NOISE))
    off = (s == 1) & (u < sig((-a - TH_OFF) / NOISE))
    return np.where(on, 1.0, np.where(off, 0.0, s))


def flip_effect(s, a, zw, Wl):
    """(B, HW, HL): expected effect of z_j = 1 vs 0 on latch k's state after the switch, in its current state"""
    pon = lambda aa: np.where(s[:, None, :] == 0, sig((aa - TH_ON) / NOISE), 1 - sig((-aa - TH_OFF) / NOISE))
    up = a[:, None, :] + Wl.T[None] * (1 - zw)[:, :, None]
    dn = a[:, None, :] - Wl.T[None] * zw[:, :, None]
    return pon(up) - pon(dn)


def unit(G):
    return G / (np.sqrt((G ** 2).mean()) + 1e-12)


def switch_slope(s, a):
    """(B, HL): d P(latch on after the step) / d a, in the latch's current state"""
    son = sig((a - TH_ON) / NOISE)
    soff = sig((-a - TH_OFF) / NOISE)
    return np.where(s == 0, son * (1 - son), soff * (1 - soff)) / NOISE


def run(args):
    seed, D, batches, eta, arm = args
    learn_l = arm.endswith("+L")
    arm = arm[:-2] if learn_l else arm
    rng = np.random.default_rng(seed)
    Win, bw, Wl, bl, Wo = make(rng)
    rng = np.random.default_rng(10_000 + seed)
    T = TC + D
    pout = lambda s: sig(s @ Wo / NOISE_O)
    rbar = 0.0
    rbc = [0.0, 0.0]
    acc, curve = [], []
    for it in range(batches):
        c = rng.integers(0, 2, B)
        r_in = np.full((B, T, NIN), 0.02)
        for b in range(B):
            r_in[b, :TC, 4 * c[b]: 4 * c[b] + 4] = 0.6
            if DIST > 0:
                for t0 in np.nonzero(rng.random(T) < DIST)[0]:
                    g = 8 + 4 * int(rng.integers(0, 2))
                    r_in[b, t0:t0 + TC, g:g + 4] = 0.6
        x = (rng.random((B, T, NIN)) < r_in).astype(float)
        s = np.zeros((B, HL))
        zs, ps, dl, sl, acred = [], [], [], np.zeros((B, HL, HW)), []
        for t in range(T):
            pw = sig((x[:, t] @ Win.T + bw) / NOISE)
            zw = (rng.random((B, HW)) < pw).astype(float)
            a = zw @ Wl.T + bl
            if arm in ("tag", "tagsep", "tagsepg", "out") or arm.startswith("mix") or arm.startswith("tagd"):
                dl.append(flip_effect(s, a, zw, Wl))
            if arm in ("act", "actev", "actg"):
                P = np.where(s == 0, sig((a - TH_ON) / NOISE), 1 - sig((-a - TH_OFF) / NOISE))
                dk = flip_effect(s, a, zw, Wl)                   # (B, HW, HL)
                s_new = latch_step(s, a, rng.random((B, HL)))
                sc = (s_new - P) if arm == "actg" else (s_new - P) / np.maximum(P * (1 - P), 1e-3)
                if arm == "actev":
                    sc = np.where(s_new != s, sc, 0.0)
                acred.append(np.einsum("bjk,bk->bj", dk, sc))
                if learn_l:
                    sl += (sc * switch_slope(s, a))[:, :, None] * zw[:, None, :]
                s = s_new
                zs.append(zw); ps.append(pw)
                continue
            if learn_l:
                sl += switch_slope(s, a)[:, :, None] * zw[:, None, :]
            s = latch_step(s, a, rng.random((B, HL)))
            zs.append(zw); ps.append(pw)
        po = pout(s)
        L = c - po                                               # (B,)
        acc.append(float(((po > 0.5) == (c == 1)).mean()))
        if arm != "frozen":
            zs, ps = np.stack(zs, 1), np.stack(ps, 1)            # (B, T, HW)
            psi = ps * (1 - ps) / NOISE
            if arm == "noise":
                r = -0.5 * L ** 2
                cred = (r - rbar)[:, None, None] * (zs - ps) / np.maximum(psi * NOISE, 1e-3) * NOISE
                rbar += (float(r.mean()) - rbar) / 20.0
                G = {"noise": np.einsum("btj,btj,bti->ji", cred, psi, x)}
            if arm in ("act", "actev", "actg"):
                r = np.log(np.where(c == 1, po, 1 - po) + 1e-6) if R_KIND == "logp" else -0.5 * L ** 2
                if RBAR == "cue":
                    rb = np.array([rbc[ci] for ci in c])
                    dlt = r - rb
                    for ci in (0, 1):
                        if (c == ci).any():
                            rbc[ci] += (float(r[c == ci].mean()) - rbc[ci]) / 20.0
                else:
                    dlt = r - rbar
                    rbar += (float(r.mean()) - rbar) / 20.0
                G = {arm: np.einsum("b,btj,btj,bti->ji", dlt, np.stack(acred, 1), psi, x)}
                if learn_l:
                    Wl += eta * unit(np.einsum("b,bkj->kj", dlt, sl)) * (Wl != 0)
            elif arm != "noise" or learn_l:
                s1, s0 = s.copy(), s.copy()
                Ck = np.zeros((B, HL))
                for k in range(HL):
                    s1[:, k], s0[:, k] = 1.0, 0.0
                    Ck[:, k] = (pout(s1) - pout(s0)) * L
                    s1[:, k], s0[:, k] = s[:, k], s[:, k]
            if arm not in ("noise", "act", "actev", "actg"):
                dl = np.stack(dl, 1)                             # (B, T, HW, HL)
                c_out = np.einsum("bjk,bk->bj", dl[:, -1], Ck)[:, None, :] * np.ones((1, T, 1))
                c_tag = np.einsum("btjk,bk->btj", dl, Ck)
                if arm.startswith("tagd"):
                    c_tag = c_tag * (float(arm[4:]) ** np.arange(T - 1, -1, -1))[None, :, None]
                G = {"out": np.einsum("btj,btj,bti->ji", c_out, psi, x),
                     "tag": np.einsum("btj,btj,bti->ji", c_tag, psi, x)}
                if arm.startswith("tagd"):
                    G[arm] = G["tag"]
                if arm in ("tagsep", "tagsepg"):
                    tagc = np.einsum("bjk,bk->bj", dl.sum(1), Ck)            # sum_k tag_kj C_k
                    gate = np.abs(dl).sum(3) if arm == "tagsepg" else 1.0   # (B, T, HW): reach into the latches
                    G[arm] = np.einsum("bj,btj,bti->ji", tagc, psi * gate, x)
            if arm.startswith("mix"):
                al = float(arm[3:])
                dW = unit(G["out"]) + al * (unit(G["tag"]) - unit(G["out"]))
            else:
                dW = G[arm]
            Win += eta * unit(dW)
            if learn_l and arm not in ("act", "actev", "actg"):
                Wl += eta * unit(np.einsum("bk,bkj->kj", Ck, sl)) * (Wl != 0)
        if (it + 1) % 50 == 0:
            curve.append(float(np.mean(acc[-50:])))
    return dict(curve=curve)


def summary(a):
    a = np.array(a, float)
    return f"{a.mean():.3f}+-{a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0:.3f}"


if __name__ == "__main__":
    NS = int(sys.argv[1])
    Ds = [int(v) for v in sys.argv[2].split(",")]
    batches = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    eta = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01
    if len(sys.argv) > 5:
        ARMS = tuple(sys.argv[5].split(","))
    jobs = [(s, D, batches, eta, arm) for D in Ds for arm in ARMS for s in range(NS)]
    with Pool(min(len(jobs), int(os.environ.get("TOY_POOL", 12)))) as pool:
        out = pool.map(run, jobs)
    res = {(j[1], j[4], j[0]): o for j, o in zip(jobs, out)}
    print(f"latch source learning toy  writers {HW} latches {HL}  cue {TC}  batches {batches} x {B}  eta {eta}  seeds {NS}")
    for D in Ds:
        n = len(res[(D, ARMS[0], 0)]["curve"])
        print(f"\n== hold D {D}   accuracy: first 50 batches -> last 20%")
        for arm in ARMS:
            cs = [np.array(res[(D, arm, s)]["curve"]) for s in range(NS)]
            print(f"{arm:8s} {summary([c[0] for c in cs])} -> {summary([c[int(0.8 * n):].mean() for c in cs])}",
                  flush=True)
