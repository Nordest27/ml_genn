"""GPU (cupy) port of the learned-feedback arms of learn_jacobian_toy.py (user 2026-12-21: speed up the sweeps).
Only the paths in use: fbl (plain learned links) and fblin (input-conditioned links, random input groups x taus),
synapse-local normalisation (own carrier power + instantaneous L^2; U also / (1 + F^2)), flipped readout, pulsed
carriers, feedback-weight optimisers. Every replica (seed x variant) runs in a leading batch axis R: R independent
networks (built by deep_jacobian_toy.make_net from the seed, exactly as the CPU toy), the same context schedule.
Random streams differ from the CPU toy (cupy RNG): compare statistically, not bit-for-bit.

Variants: TOY_U_ETAS (comma list, per replica) x seeds. Other options as in the CPU toy (env):
  TOY_FLIPRO, TOY_L_PULSE, TOY_FB_OPT (sgd/mom/adabelief/idbd), TOY_FB_MOM, TOY_FB_AB_ETA, TOY_IDBD_THETA,
  TOY_IN_TAUS, TOY_IN_K, TOY_LOCAL_NORM (default 1 here), TOY_U_FINST (default 1 here)
Usage: python learn_jacobian_gpu.py seeds L steps eta plastic arm     (plastic: all / low = bottom half, as the CPU toy)
"""
import os
import sys
import time
import numpy as np
import cupy as xp
import deep_jacobian_toy as T

E = os.environ.get
FLIPRO = E("TOY_FLIPRO", "") == "1"
L_PULSE = float(E("TOY_L_PULSE", 1.0))
FB_OPT = E("TOY_FB_OPT", "sgd")
FB_MOM, FB_AB_ETA, FB_THETA = float(E("TOY_FB_MOM", 0.9)), float(E("TOY_FB_AB_ETA", 1e-3)), float(E("TOY_IDBD_THETA", 0.01))
LOCAL_NORM = E("TOY_LOCAL_NORM", "1") == "1"
U_FINST = E("TOY_U_FINST", "1") == "1"
TAUS = np.array([float(x) for x in E("TOY_IN_TAUS", "30,100,300").split(",")])
KIN = int(E("TOY_IN_K", 4))
ETA_B, WMAX, WIN, TAU_M = 0.002, 4.0, 400, 4000.0
F = xp.float32
NOISE, M, B = T.NOISE, T.M, T.B


def sig(x):
    return 1.0 / (1.0 + xp.exp(-xp.clip(x, -30, 30)))


def fb_opt(st, W, g, eta, x2):
    """per-weight optimiser on the normalised LMS direction g (eta: scalar or (R,) broadcast on axis 0)"""
    if FB_OPT == "sgd":
        W += eta * g
    elif FB_OPT == "mom":
        m = st.setdefault("m", xp.zeros_like(W))
        m *= FB_MOM; m += (1.0 - FB_MOM) * g
        W += eta * m
    elif FB_OPT == "adabelief":
        m = st.setdefault("m", xp.zeros_like(W)); v = st.setdefault("v", xp.zeros_like(W))
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * (g - m) ** 2
        W += FB_AB_ETA * m / (xp.sqrt(v) + 1e-8)
    elif FB_OPT == "idbd":
        le = xp.log(eta) * xp.ones_like(W)
        beta = st.setdefault("beta", le.copy()); h = st.setdefault("h", xp.zeros_like(W))
        beta += FB_THETA * g * h
        xp.clip(beta, le - 6.0, 0.0, out=beta)
        a = xp.exp(beta)
        W += a * g
        h *= xp.clip(1.0 - a * x2, 0.0, None); h += a * g
    else:
        raise ValueError(FB_OPT)


def rshape(v, nd):
    """(R,) per-replica value -> broadcastable over nd trailing axes"""
    return v.reshape((-1,) + (1,) * nd)


def main():
    NS, L, steps, eta = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    plastic, arm = sys.argv[5], sys.argv[6]
    etas = [float(x) for x in E("TOY_U_ETAS", "0.1").split(",")] if arm == "fblin" else [0.0]
    reps = [(s, u) for u in etas for s in range(NS)]
    R = len(reps)
    nets = [T.make_net(np.random.default_rng(s), L) for s, _ in reps]
    pops, size = nets[0]["pops"], nets[0]["size"]
    conns = [(src, tgt) for (src, tgt, _, _) in nets[0]["conns"]]
    W = [xp.asarray(np.stack([n["conns"][i][2] for n in nets]), F) for i in range(len(conns))]
    Mk = [xp.asarray(np.stack([n["conns"][i][3] for n in nets]), F) for i in range(len(conns))]
    Wo0 = xp.asarray(np.stack([n["Wo"] for n in nets]), F)
    bias = {p: xp.asarray(np.stack([n["bias"][p] for n in nets]), F)[:, None, :] for p in pops[1:]}
    EL = f"E{L}"
    learn = [l for l in range(1, L + 1) if plastic == "all" or l <= max(1, L // 2)]
    lpops = [f"E{l}" for l in learn]
    plastic_c = [i for i, (s_, t_) in enumerate(conns) if t_ in lpops and (s_[0] == "E" or s_ == "IN")]
    eta_u = xp.asarray([u for _, u in reps], F)
    Mc = M
    Bfb = {q: xp.zeros((R, size[q], Mc), F) for q in pops[1:]}
    stB = {q: {} for q in Bfb}
    fin_on = arm == "fblin"
    if fin_on:
        ntau, KF = len(TAUS), KIN * len(TAUS)
        taus = xp.asarray(TAUS, F)
        # the CPU toy draws every connection's groups from one rng(4000 + seed) in connection order
        gl = {}
        for r, (s, _) in enumerate(reps):
            rg = np.random.default_rng(4000 + s)
            for i in range(len(conns)):
                gl.setdefault(i, []).append(rg.integers(0, KIN, size=nets[r]["conns"][i][2].shape))
        Wg = {i: [xp.asarray(np.stack(gl[i]) == k, F) for k in range(KIN)] for i in range(len(conns))}
        Ufb = {q: xp.zeros((R, size[q], KF, Mc), F) for q in Bfb}
        stU = {q: {} for q in Bfb}
        fbar = {q: xp.zeros((R, B, size[q], KIN, ntau), F) for q in Bfb}
        fmu = {q: xp.zeros((R, size[q], KF), F) for q in Bfb}
        fvar = {q: xp.ones((R, size[q], KF), F) for q in Bfb}
    Pcar = xp.ones((R, Mc), F)
    rs = xp.random.RandomState(12345 + NS * 7 + L)
    z = {p: (rs.random_sample((R, B, size[p])) < 0.1).astype(F) for p in pops}
    p = {q: xp.full((R, B, size[q]), 0.1, F) for q in pops}
    zprev = z
    tgt0 = xp.asarray([0.9, 0.1], F)
    loss_w = xp.zeros(R, F); acc_w = xp.zeros(R, F)
    curve = []
    t0 = time.time()
    for t in range(steps):
        ctx = (t // T.BLOCK) % 2
        Wo = Wo0 if (not FLIPRO or ctx == 0) else -Wo0
        tg = tgt0 if (FLIPRO or ctx == 0) else tgt0[::-1]
        # dynamics: a(t+1) from z(t)
        a = {q: bias[q] + 0.0 for q in pops[1:]}
        for i, (src, tgt) in enumerate(conns):
            a[tgt] = a[tgt] + xp.matmul(z[src], W[i].transpose(0, 2, 1))
        pnew = {q: sig(a[q] / NOISE) for q in pops[1:]}
        znew = {q: (rs.random_sample(pnew[q].shape) < pnew[q]).astype(F) for q in pops[1:]}
        rin = xp.asarray(T.in_rate(ctx), F)
        pnew["IN"] = xp.broadcast_to(rin, (R, B, size["IN"]))
        znew["IN"] = (rs.random_sample((R, B, size["IN"])) < rin).astype(F)
        ao = xp.matmul(z[EL], Wo.transpose(0, 2, 1))               # (R, B, M)
        po = sig(ao / NOISE)
        err = tg[None, None] - po
        loss_w += (err ** 2).mean((1, 2))
        tc = 0 if (FLIPRO or ctx == 0) else 1   # the output the target favours
        acc_w += (po[..., tc] > po[..., 1 - tc]).astype(F).mean(1)
        Lall = err
        if L_PULSE < 1.0:
            Lall = Lall * ((rs.random_sample((R, B, 1)) < L_PULSE).astype(F) / L_PULSE)
        Cf = {q: xp.einsum("rjm,rbm->rbj", Bfb[q], Lall) for q in Bfb}
        if fin_on:
            fin = {}
            for q in Bfb:
                d = xp.zeros((R, B, size[q], KIN), F)
                for i, (src, tgt) in enumerate(conns):
                    if tgt == q:
                        for k in range(KIN):
                            d[..., k] += xp.matmul(z[src], (W[i] * Wg[i][k]).transpose(0, 2, 1))
                fbar[q] += (d[..., None] - fbar[q]) / taus
                ff = fbar[q].reshape(R, B, size[q], KF)
                fmu[q] += (ff.mean(1) - fmu[q]) / TAU_M
                fvar[q] += (((ff - fmu[q][:, None]) ** 2).mean(1) - fvar[q]) / TAU_M
                fin[q] = (ff - fmu[q][:, None]) / xp.sqrt(fvar[q][:, None] + 1e-6)
                Cf[q] = Cf[q] + xp.einsum("rbjk,rjkm,rbm->rbj", fin[q], Ufb[q], Lall)
        # backward first hop: back_j = sum_k Delta_kj C_k (exact flip effect), top layer into the outputs' error
        back = {q: xp.zeros_like(v) for q, v in Cf.items()}
        for i, (src, tgt) in enumerate(conns):
            if src != "IN":
                zj = z[src][:, :, None, :]
                ak = a[tgt][..., None]
                Wi = W[i][:, None]
                D = sig((ak + Wi * (1 - zj)) / NOISE) - sig((ak - Wi * zj) / NOISE)   # (R, B, k, j)
                back[src] += xp.einsum("rbkj,rbk->rbj", D, Cf[tgt])
        zj = z[EL][:, :, None, :]
        Wi = Wo[:, None]
        D = sig((ao[..., None] + Wi * (1 - zj)) / NOISE) - sig((ao[..., None] - Wi * zj) / NOISE)
        back[EL] += xp.einsum("rbmj,rbm->rbj", D, err)
        # feedback-weight learning (synapse-local normalisation)
        if LOCAL_NORM:
            Pcar += ((Lall ** 2).mean(1) - Pcar) / 1000.0
            nl = (Pcar[:, None, :] + Lall ** 2)[:, :, None, :] + 1e-6          # (R, B, 1, Mc)
        else:
            nl = (Lall ** 2).sum(2)[:, :, None, None] + 1e-6
        for q in Bfb:
            e = (back[q] - Cf[q])[..., None]                                     # (R, B, n, 1)
            g = (e * Lall[:, :, None, :] / nl).mean(1)
            x2 = xp.broadcast_to((Lall[:, :, None, :] ** 2 / nl).mean(1), g.shape)
            fb_opt(stB[q], Bfb[q], g, ETA_B, x2)
            if fin_on:
                nf = nl[:, :, :, None, :]                                        # (R, B, 1, 1, Mc)
                if U_FINST:
                    nf = nf * (1.0 + fin[q] ** 2)[..., None]
                gu = (e[..., None] * fin[q][..., None] * Lall[:, :, None, None, :] / nf).mean(1)
                x2u = (fin[q][..., None] ** 2 * Lall[:, :, None, None, :] ** 2 / nf).mean(1)
                fb_opt(stU[q], Ufb[q], gu, rshape(eta_u, 3), x2u)
        # hidden-weight learning: Ls = unit(back), dW = (Ls psi)^T z_pre(t-1) / B
        if t >= T.WARM:
            for i in plastic_c:
                src, tgt = conns[i]
                bq = back[tgt]
                Ls = bq / (xp.sqrt((bq ** 2).mean((1, 2), keepdims=True)) + 1e-12)
                psi = p[tgt] * (1 - p[tgt]) / NOISE
                dW = xp.matmul((Ls * psi).transpose(0, 2, 1), zprev[src]) / B
                W[i] += eta * dW * Mk[i]
                xp.clip(W[i], 0.0, WMAX, out=W[i])
                if src == tgt:
                    idx = xp.arange(size[src])
                    W[i][:, idx, idx] = 0.0
        if (t + 1) % WIN == 0:
            curve.append((xp.asnumpy(loss_w / WIN), xp.asnumpy(acc_w / WIN)))
            loss_w[:] = 0; acc_w[:] = 0
        zprev, z, p = z, znew, pnew
    rate = xp.asnumpy(xp.stack([z[f"E{l}"].mean((1, 2)) for l in range(1, L + 1)]).mean(0))
    nb = len(curve)
    lossc = np.stack([c[0] for c in curve]); accc = np.stack([c[1] for c in curve])     # (nb, R)
    first, last = slice(1, 3), slice(int(0.8 * nb), nb)
    print(f"learn_jacobian_gpu  L {L}  arm {arm}  plastic {plastic}  steps {steps}  opt {FB_OPT}  flipro {FLIPRO}  "
          f"pulse {L_PULSE}  local {LOCAL_NORM}  finst {U_FINST}  ({time.time() - t0:.0f} s)")
    for u in etas:
        rr = [r for r, (_, uu) in enumerate(reps) if uu == u]
        lf, ll = lossc[first][:, rr].mean(0), lossc[last][:, rr].mean(0)
        af = accc[last][:, rr].mean(0)
        se = lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
        print(f"  {arm:6s} U_eta {u:<6g} loss {lf.mean():.3f} -> {ll.mean():.3f}+-{se(ll):.3f}   acc {af.mean():.3f}+-{se(af):.3f}"
              f"   rate {rate[rr].mean():.3f}   per seed " + " ".join(f"{v:.3f}" for v in ll), flush=True)


if __name__ == "__main__":
    main()
