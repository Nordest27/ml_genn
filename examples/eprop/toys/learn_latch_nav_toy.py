"""Latch credit when the memory must be UPDATED by the agent's own moves (user 2026-12-11: in memory snake the apple's
relative position is not something to just store - every move shifts it).

A 2-D offset d = (dx, dy) of the apple from the agent. The agent sees d (one-hot dx and dy in [-K, K], plus a
'visible' channel) only while |dx| + |dy| > R; inside radius R the apple disappears and d must be tracked from the
last view and the agent's own moves. Every step the agent samples one of 4 moves from its output (closed loop), d
shifts by it, and reaching d = 0 eats the apple (a new one appears at a random visible offset). The per-step target
is the set of moves that reduce |dx| + |dy| (uniform over them); L_a = target_a - p_a (supervised, like the output's
learning signal). The agent also gets an efference copy of its last move (4 x 2 channels).
Network (Bernoulli, as learn_latch_fast_toy.py): writers see the inputs AND the latch states (recurrent, so the
latches can be rewritten from what they hold and the last move); latches (sticky stochastic switches, Wl fixed sparse,
learned with +L); readers see the latches + the visible inputs + the efference copy; output p = softmax(Wo zr /
NOISE_O) over 4 moves. Readers and output always learn (exact credit); latch credit C_k = sum_r Dread_rk C_r.
   oracle    latches replaced by the true d (one-hot dx, dy: 2 (2K+1) units, the rest off) - the ceiling
   frozen    writers and latches do not learn (a memoryless agent + random latch dynamics)
   out / tag / tagsepg (+L)   as in learn_latch_fast_toy.py (writer inputs include the latch states)
   bptt      the ceiling of the architecture: exact flip-effect credit backward through time over the trial, every path
             (the latch's own persistence, latch -> writer -> latch rewrites, the readers at every step):
             gs(t-1) = C(t-1) + pers(t) gs(t) + sum_j Dw_jk(t) gw_j(t),  gw(t) = sum_k Delta_kj(t) gs_k(t);
             dWin = sum_t gw psi u, +L: dWl = sum_t gs_k slope_k z_j
Reported: P(the sampled move is optimal) on visible and on hidden steps; apples per 100 steps.
Env: TOY_K (6) TOY_R (3) TOY_T (200) TOY_LAM (0.99) TOY_POOL.
Usage: python learn_latch_nav_toy.py seeds [batches] [eta] [arms]
"""
import os
import sys
import numpy as np
from multiprocessing import Pool

K = int(os.environ.get("TOY_K", 6))
R = int(os.environ.get("TOY_R", 3))
T = int(os.environ.get("TOY_T", 200))
LAM = float(os.environ.get("TOY_LAM", 0.99))
ND = 2 * K + 1
ALLO = os.environ.get("TOY_ALLO", "0") in ("1", "2")
MAP = os.environ.get("TOY_ALLO", "0") == "2"   # board-map view: the visible apple is given by its board cell, not its offset   # (2026-12-11) the agent sees its own board position (snake: walls in
# view), board [0, K]^2, moves clamp at the walls: in board coordinates the apple does not move, memory = store once
NIN = 2 * ND + 1 + 8 + (2 * (K + 1) if ALLO else 0)   # one-hot dx, dy, visible, efference (4 x 2) [, own x, y]
HW, HL, HR, NA = int(os.environ.get("TOY_HW", 48)), int(os.environ.get("TOY_HL", 32)), 48, 4
NOISE, NOISE_O, TH_ON = 0.4, 0.3, 1.5
TH_OFF = float(os.environ.get("TOY_TH_OFF", 3.5))   # 1.5: symmetric, easily rewritten latches
B = 16
GROUP = int(os.environ.get("TOY_GROUP", 1))   # exclusion latch groups of this size (HL must divide)
MOVES = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)])   # the agent moves -> d shifts by -move
ARMS = ("oracle", "frozen", "out", "tag", "tag+L", "tagsepg+L")


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def unit(G):
    return G / (np.sqrt((G ** 2).mean()) + 1e-12)


def p_on(s, a):
    return np.where(s == 0, sig((a - TH_ON) / NOISE), 1 - sig((-a - TH_OFF) / NOISE))


def spawn(rng, n):
    out = np.zeros((n, 2), int)
    for i in range(n):
        while True:
            d = rng.integers(-K, K + 1, 2)
            if np.abs(d).sum() > R:
                out[i] = d
                break
    return out


def respawn(rng, pa):
    """board mode: apple at a random board cell farther than R from the agent; returns the offsets"""
    out = np.zeros_like(pa)
    for i in range(len(pa)):
        while True:
            ap = rng.integers(0, K + 1, 2)
            if np.abs(ap - pa[i]).sum() > R:
                out[i] = ap - pa[i]
                break
    return out


def run(args):
    seed, batches, eta, arm = args
    learn_l = arm.endswith("+L")
    arm = arm[:-2] if learn_l else arm
    CH = arm.startswith("chan")
    HLc = 2 * ND if CH else HL
    rng = np.random.default_rng(seed)
    NU = NIN + HLc                                          # writer inputs: x and the latch states
    Win = rng.normal(0, 1.2, (HW, NU)); bw = rng.normal(-2.5, 0.3, HW)
    Wl = rng.normal(0, 1.2, (HL, HW)) * (rng.random((HL, HW)) < 0.3); bl = rng.normal(-0.5, 0.2, HL)
    mask_l = Wl != 0
    NRX = NIN
    Wrs = rng.normal(0, 1.0, (HR, HLc)); Wrx = rng.normal(0, 0.8, (HR, NRX)); br = rng.normal(-1.0, 0.2, HR)
    Wo = rng.normal(0, 0.3, (HR, NA))
    rng = np.random.default_rng(10_000 + seed)
    pa = rng.integers(0, K + 1, (B, 2))
    d = respawn(rng, pa) if ALLO else spawn(rng, B)
    s = np.zeros((B, HLc)); last = rng.integers(0, 4, B)
    cv, ch, ca = [], [], []
    if CH:   # channel latches (user 2026-12-11): 2 latches (dx, dy) of ND channels; choice stay / set channel i
        Wc = rng.normal(0, 0.5, (2, ND + 1, HW)); bc = np.zeros((2, ND + 1)); bc[:, 0] = 2.0
        cl = rng.integers(0, ND, (B, 2))
        ec = np.zeros((B, 2, ND + 1, HW)); ewc = np.zeros((B, 2, HW, NU))
    hv = nv = hh = nh = apples = 0
    for it in range(batches):
        GWin = np.zeros_like(Win); GWl = np.zeros_like(Wl); GWrs = np.zeros_like(Wrs); GWrx = np.zeros_like(Wrx)
        GWo = np.zeros_like(Wo)
        if CH:
            GWc = np.zeros_like(Wc); GWin = np.zeros_like(Win)
        E = np.zeros((B, HL, HW, NU)) if arm == "tag" else None
        Tt = np.zeros((B, HL, HW)); ew = np.zeros((B, HW, NU)); S = np.zeros((B, HL, HW))
        hist = []
        for t in range(T):
            vis = np.abs(d).sum(1) > R
            x = np.zeros((B, NIN))
            if MAP:
                x[np.arange(B), pa[:, 0] + d[:, 0]] = vis * 0.9
                x[np.arange(B), ND + pa[:, 1] + d[:, 1]] = vis * 0.9
            else:
                x[np.arange(B), d[:, 0] + K] = vis * 0.9
                x[np.arange(B), ND + d[:, 1] + K] = vis * 0.9
            x[:, 2 * ND] = vis * 0.9
            x[np.arange(B), 2 * ND + 1 + 2 * last] = 0.9
            x[np.arange(B), 2 * ND + 2 + 2 * last] = 0.9
            if ALLO:
                x[np.arange(B), 2 * ND + 9 + pa[:, 0]] = 0.9
                x[np.arange(B), 2 * ND + 9 + K + 1 + pa[:, 1]] = 0.9
            x = (rng.random((B, NIN)) < np.maximum(x, 0.02)).astype(float)
            u = np.concatenate([x, s], 1)
            pw = sig((u @ Win.T + bw) / NOISE)
            zw = (rng.random((B, HW)) < pw).astype(float)
            psi_w = pw * (1 - pw) / NOISE
            if CH:
                lg = (np.einsum("lij,bj->bli", Wc, zw) + bc[None]) / NOISE          # (B, 2, ND + 1)
                pc = np.exp(lg - lg.max(2, keepdims=True)); pc /= pc.sum(2, keepdims=True)
                chz = (rng.random((B, 2, 1)) < np.cumsum(pc, 2)).argmax(2)          # 0 stay, i + 1 set i
                cl = np.where(chz > 0, chz - 1, cl)
                onec = np.zeros((B, 2, ND + 1)); onec[np.arange(B)[:, None], np.arange(2)[None], chz] = 1
                sc = (onec - pc) / NOISE                                             # d log p / d logit
                ec = LAM * ec + sc[..., None] * zw[:, None, None, :]
                gwz = np.einsum("bli,lij->blj", sc, Wc)                              # d log p / d z_w
                ewc = LAM * ewc + (gwz * psi_w[:, None, :])[..., None] * u[:, None, None, :]
                s = np.zeros((B, HLc)); s[np.arange(B), cl[:, 0]] = 1; s[np.arange(B), ND + cl[:, 1]] = 1
            sL = np.zeros((B, HL)) if CH else s
            a = zw @ Wl.T + bl
            up = a[:, None, :] + Wl.T[None] * (1 - zw)[:, :, None]
            dn = a[:, None, :] - Wl.T[None] * zw[:, :, None]
            dlt = p_on(sL[:, None, :], up) - p_on(sL[:, None, :], dn)
            son, soff = sig((a - TH_ON) / NOISE), sig((-a - TH_OFF) / NOISE)
            slope = np.where(sL == 0, son * (1 - son), soff * (1 - soff)) / NOISE
            if arm == "bptt":
                pers = (1 - soff) - son                                       # dE[s(t)] / ds(t-1)
                hu = u @ Win.T + bw                                           # writers' drive; latch inputs NIN..
                Wsl = Win[:, NIN:]                                            # (HW, HL)
                dw_ = sig((hu[:, :, None] + Wsl[None] * (1 - s)[:, None, :]) / NOISE) \
                    - sig((hu[:, :, None] - Wsl[None] * s[:, None, :]) / NOISE)   # (B, HW, HL): s(t-1) -> writer at t
            s_prev = s
            if not CH:
              s = (rng.random((B, HL)) < p_on(s, a)).astype(float)
            if GROUP > 1:   # exclusion latches (user 2026-12-11): a latch switching on resets the rest of its group
                new = ((s == 1) & (s_prev == 0)).reshape(B, HL // GROUP, GROUP)
                win = (new * rng.random(new.shape)).argmax(2)                      # one newcomer per group wins
                onehot = (np.arange(GROUP)[None, None, :] == win[..., None])
                anyn = new.any(2, keepdims=True)
                s = np.where(anyn, onehot, s.reshape(B, HL // GROUP, GROUP)).reshape(B, HL).astype(float)
            if arm == "oracle" and ALLO:   # the apple's board position
                s = np.zeros((B, HL))
                s[np.arange(B), pa[:, 0] + d[:, 0]] = 1.0
                s[np.arange(B), K + 1 + pa[:, 1] + d[:, 1]] = 1.0
            elif arm == "oracle":
                s = np.zeros((B, HL))
                s[np.arange(B), d[:, 0] + K] = 1.0
                s[np.arange(B), ND + d[:, 1] + K] = 1.0
            xr = x
            ar = s @ Wrs.T + xr @ Wrx.T + br
            pr = sig(ar / NOISE)
            zr = (rng.random((B, HR)) < pr).astype(float)
            lo = zr @ Wo / NOISE_O
            po = np.exp(lo - lo.max(1, keepdims=True)); po /= po.sum(1, keepdims=True)
            act = (rng.random((B, 1)) < np.cumsum(po, 1)).argmax(1)
            # target: moves that reduce |dx| + |dy| (d shifts by -move)
            nd = d[:, None, :] - MOVES[None]
            good = (np.abs(nd).sum(2) < np.abs(d).sum(1)[:, None]).astype(float)
            tgt = good / good.sum(1, keepdims=True)
            L = tgt - po
            ok = good[np.arange(B), act] > 0
            hv += ok[vis].sum(); nv += vis.sum(); hh += ok[~vis].sum(); nh += (~vis).sum()
            GWo += zr.T @ L
            Cr = (L @ Wo.T) / NOISE_O
            psi_r = pr * (1 - pr) / NOISE
            GWrs += (Cr * psi_r).T @ s; GWrx += (Cr * psi_r).T @ xr
            if arm not in ("frozen", "oracle"):
                ru = ar[:, :, None] + Wrs[None] * (1 - s)[:, None, :]
                rd = ar[:, :, None] - Wrs[None] * s[:, None, :]
                Ck = np.einsum("brk,br->bk", sig(ru / NOISE) - sig(rd / NOISE), Cr)
                if CH:   # the held channel's value relative to the latch's mean channel credit, into the choice traces
                    Ck2 = Ck.reshape(B, 2, ND)
                    Rv = Ck2[np.arange(B)[:, None], np.arange(2)[None], cl] - Ck2.mean(2)          # (B, 2)
                    GWc += np.einsum("bl,blij->lij", Rv, ec)
                    GWin += np.einsum("bl,blji->ji", Rv, ewc)
                elif arm == "bptt":
                    hist.append((dlt, pers, dw_, Ck, psi_w, u, slope, zw))
                elif arm == "out":
                    GWin += (np.einsum("bjk,bk->bj", dlt, Ck) * psi_w).T @ u
                elif arm == "tag":
                    E = LAM * E + np.einsum("bjk,bj,bi->bkji", dlt, psi_w, u)
                    GWin += np.einsum("bk,bkji->ji", Ck, E)
                elif arm == "tagsepg":
                    Tt = LAM * Tt + dlt.transpose(0, 2, 1)
                    ew = LAM * ew + (np.abs(dlt).sum(2) * psi_w)[:, :, None] * u[:, None, :]
                    GWin += np.einsum("bj,bji->ji", np.einsum("bkj,bk->bj", Tt, Ck), ew)
                if learn_l and arm != "bptt":
                    S = (0.0 if arm == "out" else LAM) * S + slope[:, :, None] * zw[:, None, :]
                    GWl += np.einsum("bk,bkj->kj", Ck, S)
            # move; eat; respawn
            if ALLO:   # clamp at the walls: a blocked move leaves the agent (and d) where they are
                npa = np.clip(pa + MOVES[act], 0, K)
                d = d - (npa - pa)
                pa = npa
            else:
                d = d - MOVES[act]
                if CH and arm == "chan":   # built-in shift: the channels move with the agent (efference)
                    cl = np.clip(cl - MOVES[act], 0, ND - 1)
            eat = (d == 0).all(1)
            apples += eat.sum()
            if eat.any():
                d[eat] = respawn(rng, pa[eat]) if ALLO else spawn(rng, int(eat.sum()))
            d = np.clip(d, -K, K)
            last = act
        if arm == "bptt" and hist:
            gs = np.zeros((B, HL))
            for dlt_, pers_, dw__, Ck_, psi_, u_, sl_, zw_ in reversed(hist):
                gs = gs + Ck_                                                   # gs(t): readout now + the future
                gw = np.einsum("bjk,bk->bj", dlt_, gs)                          # writer spike at t
                GWin += (gw * psi_).T @ u_
                if learn_l:
                    GWl += np.einsum("bk,bj->kj", gs * sl_, zw_)
                gs = pers_ * gs + np.einsum("bjk,bj->bk", dw__, gw)             # -> gs(t-1)
                m_ = np.abs(gs).max()
                if m_ > 1e6:
                    gs /= m_
        Wo += eta * unit(GWo); Wrs += eta * unit(GWrs); Wrx += eta * unit(GWrx)
        if arm not in ("frozen", "oracle"):
            Win += eta * unit(GWin)
            if CH:
                Wc += eta * unit(GWc)
            if learn_l:
                Wl += eta * unit(GWl) * mask_l
        if (it + 1) % 25 == 0:
            cv.append(hv / max(nv, 1)); ch.append(hh / max(nh, 1)); ca.append(100.0 * apples / (25 * T * B))
            hv = nv = hh = nh = apples = 0
    return dict(v=cv, h=ch, a=ca)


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
    print(f"latch navigation toy  K {K} R {R}  writers {HW} latches {HL} readers {HR}  T {T}  LAM {LAM}  "
          f"batches {batches} x {B}  eta {eta}  seeds {NS}")
    print("last 20%: P(optimal move) visible | hidden   apples per 100 steps")
    for arm in ARMS:
        n = len(res[(arm, 0)]["v"])
        f = lambda key: summary([np.mean(res[(arm, s)][key][int(0.8 * n):]) for s in range(NS)])
        print(f"{arm:10s} {f('v')} | {f('h')}   {f('a')}", flush=True)
