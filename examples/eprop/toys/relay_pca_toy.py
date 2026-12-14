"""Relay designs for low-rank AND high-rank credit (2026-12-14, user: "a design that gives us everything").

Linear, time-varying sources L(t) = U s(t) + sigma n(t) (M sources, P latent error directions, isotropic noise). A layered
relay of DEPTH layers, N neurons each, R random links per channel, K channels. A neuron at depth d regresses a clean target
credit y = g . U s(t) (g random) on the K R carriers it reads; fit on T_FIT steps, scored on fresh steps (correlation):
how much of an arbitrary credit in the error subspace a deep neuron can reach, noise included.

Designs (carrier of channel k of a neuron, from its R linked carriers of the same channel in the layer above):
  positive  mean of the linked carriers (the device relay, averaged form)
  signed    fixed random +-1 per link, sum / sqrt(R)
  mixed     channel 0 positive, channels 1..K-1 signed (no learning)
  deflate   mixed, and channels 1..K-1 subtract their regression on channel 0 (learned per neuron, one weight each)
  sanger    all channels positive averages; channel k subtracts its regression on channels < k (learned per neuron, anti-
            Hebbian D, Gram-Schmidt order) and is rescaled to unit running RMS: subspace iteration over depth -> the top-K
            principal subspace of the source errors
  gravity   (user 2026-12-14) similarity-weighted average: each link keeps a running correlation rho between the neuron's
            carrier and the linked one; carrier = sum w c / sum |w|, w = sign(rho) |rho|^GAMMA (TOY_GAMMA): similar
            relays attract, dissimilar ones do not mix -> groups on the important directions (mean-shift)
  oja       (user: the similarity embedded in the update) learned relay weights, carrier c = sum w v, Oja's rule
            dw = eta c (v - c w): the Hebbian term is the attraction, the decay the normalisation (top PC per channel)
  gha       oja with Sanger's competition across the neuron's K channels: dw_k = eta c_k (v_k - sum_{k'<=k} c_k' w_k')
            (channel k's inputs read through the same links; channels learn successive principal directions)
Usage: python relay_pca_toy.py   (env: TOY_P latent dims, TOY_SIGMA noise, TOY_K, TOY_DEPTH)"""
import os
import numpy as np

E = os.environ.get
M, N, R, K = 64, 64, 4, int(E("TOY_K", 4))
DEPTH, SEEDS = int(E("TOY_DEPTH", 32)), int(E("TOY_SEEDS", 3))
T_LEARN, T_FIT, T_TEST = 6000, 3000, 2000
ETA, RMS_D = 0.01, 0.999
SHOW = (1, 2, 4, 8, 16, 32)


def run(design, P, sigma, seed):
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((M, P)) / np.sqrt(P)
    links = [rng.integers(0, M if d == 0 else N, (N, K, R)) for d in range(DEPTH)]
    signs = [rng.choice([-1.0, 1.0], (N, K, R)) for d in range(DEPTH)]
    signed_ch = np.zeros(K, bool)
    if design == "signed":
        signed_ch[:] = True
    elif design in ("mixed", "deflate"):
        signed_ch[1:] = True
    D = [np.zeros((N, K, K)) for _ in range(DEPTH)]
    GAMMA = float(E("TOY_GAMMA", 1.0))
    # gravity: running moments per link (own carrier x linked carrier, and both powers)
    Cxy = [np.zeros((N, K, R)) for _ in range(DEPTH)]
    Vx = [np.ones((N, K)) for _ in range(DEPTH)]
    Vy = [np.ones((N, K, R)) for _ in range(DEPTH)]
    own = [np.zeros((N, K)) for _ in range(DEPTH)]
    Wr = [np.full((N, K, R), 1.0 / np.sqrt(R)) + 0.1 * rng.standard_normal((N, K, R)) for _ in range(DEPTH)]
    ETA_H = float(E("TOY_ETA_H", 0.002))
    rms = [np.ones((N, K)) for _ in range(DEPTH)]

    def step(learn):
        s = rng.standard_normal(P)
        L = U @ s + sigma * rng.standard_normal(M)
        prev = np.repeat(L[:, None], K, 1)            # sources: every channel carries L
        layers = []
        for d in range(DEPTH):
            v = prev[links[d], np.arange(K)[None, :, None]]      # (N, K, R)
            a = np.where(signed_ch[None, :], (v * signs[d]).sum(-1) / np.sqrt(R), v.mean(-1))
            if design in ("oja", "gha"):
                if design == "gha":   # every channel reads the SAME links (channel 0's), each its own channel above
                    v = prev[links[d][:, :1, :], np.arange(K)[None, :, None]]
                a = (Wr[d] * v).sum(-1)
                # unit running RMS per carrier (local gain control): unit-norm Oja weights over R correlated inputs
                # otherwise gain up to sqrt(R) per layer and the carriers diverge with depth
                if learn:
                    rms[d] = RMS_D * rms[d] + (1 - RMS_D) * a ** 2
                a = a / np.sqrt(rms[d] + 1e-12)
                if learn:
                    if design == "oja":
                        Wr[d] += ETA_H * a[..., None] * (v - a[..., None] * Wr[d])
                    else:
                        back = np.cumsum(a[..., None] * Wr[d], 1)          # sum_{k' <= k} c_k' w_k'
                        Wr[d] += ETA_H * a[..., None] * (v - back)
            if design == "gravity":
                rho = Cxy[d] / np.sqrt(Vx[d][..., None] * Vy[d] + 1e-12)
                w = np.sign(rho) * np.abs(rho) ** GAMMA + 1e-3        # + tiny floor: starts as the plain average
                a = (w * v).sum(-1) / np.abs(w).sum(-1)
                if learn:   # correlation with the neuron's own previous carrier (the carrier it published)
                    x = own[d]
                    Cxy[d] = RMS_D * Cxy[d] + (1 - RMS_D) * x[..., None] * v
                    Vx[d] = RMS_D * Vx[d] + (1 - RMS_D) * x ** 2
                    Vy[d] = RMS_D * Vy[d] + (1 - RMS_D) * v ** 2
                own[d] = a
            if design in ("deflate", "sanger"):
                c = np.empty_like(a)
                for k in range(K):
                    if design == "deflate" and k > 0:
                        c[:, k] = a[:, k] - D[d][:, k, 0] * c[:, 0]
                    elif design == "sanger" and k > 0:
                        c[:, k] = a[:, k] - (D[d][:, k, :k] * c[:, :k]).sum(-1)
                    else:
                        c[:, k] = a[:, k]
                    if design == "sanger":
                        if learn:
                            rms[d][:, k] = RMS_D * rms[d][:, k] + (1 - RMS_D) * c[:, k] ** 2
                        c[:, k] = c[:, k] / np.sqrt(rms[d][:, k] + 1e-12)
                if learn:   # anti-Hebbian: D_kk' tracks the regression of a_k on the (unit-RMS) c_k'
                    if design == "sanger":
                        for k in range(1, K):
                            D[d][:, k, :k] += ETA * (c[:, k:k + 1] * c[:, :k])
                    else:
                        D[d][:, 1:, 0] += ETA * c[:, 1:] * c[:, :1] / (c[:, :1] ** 2 + 1e-3)
            else:
                c = a
            layers.append(c)
            prev = c
        return s, layers

    for _ in range(T_LEARN):
        step(True)
    g = rng.standard_normal(P)
    res = {}
    rows = {d: [] for d in SHOW}
    ys = []
    for t in range(T_FIT + T_TEST):
        s, layers = step(False)
        ys.append(g @ s)
        for d in SHOW:
            src = layers[d - 2] if d >= 2 else None
            # the neuron (index 0) at depth d reads its K R links' carriers in the layer above
            if d == 1:
                L_ = None
            rows[d].append(None)
            rows[d][-1] = (layers[d - 1], src)
    ys = np.array(ys)
    for d in SHOW:
        out = []
        for i in range(8):
            if d >= 2:
                X = np.array([r[1][links[d - 1][i], np.arange(K)[:, None]].ravel() for r in rows[d]])
            else:
                X = np.array([r[0][i] for r in rows[d]])
            Xf, yf = X[:T_FIT], ys[:T_FIT]
            sc = Xf.std(0) + 1e-12
            w = np.linalg.solve((Xf / sc).T @ (Xf / sc) + 1e-3 * T_FIT * np.eye(X.shape[1]), (Xf / sc).T @ yf)
            pr = (X[T_FIT:] / sc) @ w
            out.append(np.corrcoef(pr, ys[T_FIT:])[0, 1])
        res[d] = float(np.nanmean(out))
    return res


if __name__ == "__main__":
    cases = [("low rank P=3, no noise", 3, 0.0), ("low rank P=3, noise 1", 3, 1.0), ("high rank P=32", 32, 0.0),
             ("high rank P=32, noise 1", 32, 1.0)]
    print(f"M {M} N {N} R {R} K {K} DEPTH {DEPTH} seeds {SEEDS}; test correlation with a random credit in the error "
          f"subspace, by depth {SHOW}")
    for name, P, sig in cases:
        print(name)
        for design in tuple(E("TOY_DESIGNS", "positive,signed,mixed,deflate,sanger").split(",")):
            rr = [run(design, P, sig, s) for s in range(SEEDS)]
            print(f"  {design:9s}" + "  ".join(f"d{d}:{np.mean([r[d] for r in rr]):5.2f}" for d in SHOW), flush=True)
