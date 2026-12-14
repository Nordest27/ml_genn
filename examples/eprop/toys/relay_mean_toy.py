"""Which mean do positive relays converge to? (2026-12-14, user.) Deep carriers -> r^(d/2) pi . L, the same for every
neuron of a channel. pi is the distribution of where a random backward relay path ends among the sources: fixed by the
link graph, not by any Jacobian. Prediction: pi is set mostly by the top relay layer's links (how many links each source
receives, weighted by its readers' own fan-out downstream), so pi = uniform + a large fixed random deviation eps, and for
centred credit (sum L = 0, pooled policy credit) the deep carrier is eps . L: a fixed random projection of the sources.
Measured: cos(pi, top in-degree), |eps| / |uniform|, and for K channels the rank of [pi_1 .. pi_K] restricted to a P-pool
centred subspace (pooled credit: 4 pools of 16 sources). Usage: python relay_mean_toy.py"""
import numpy as np
from relay_rank_toy import layer

M, N, R, D, SEEDS, POOLS = 64, 64, 4, 16, 5, 4
rng0 = np.random.default_rng(0)
pool = np.repeat(np.arange(POOLS), M // POOLS)
Pc = np.stack([(pool == k).astype(float) for k in range(POOLS)], 1)
Pc -= Pc.mean(0)                                  # centred pool indicators: pooled credit L = Pc @ s
Qp, _ = np.linalg.qr(Pc)                          # orthonormal basis of the pooled-credit subspace (rank P - 1)
Qp = Qp[:, :POOLS - 1]
for seed in range(SEEDS):
    rng = np.random.default_rng(seed)
    pis, cos_deg, eps_rel = [], [], []
    for k in range(4):                            # 4 channels, independent graphs
        A1 = layer(rng, N, M, False)
        P = A1.copy()
        for _ in range(D - 1):
            P = layer(rng, N, N, False) @ P
        pi = P.mean(0); pi /= pi.sum()
        rows = P / P.sum(1, keepdims=True)
        spread = np.abs(rows - pi).sum(1).mean()  # rows' L1 distance to pi: ~0 = all neurons share pi
        indeg = (A1 > 0).sum(0).astype(float)
        u = np.full(M, 1.0 / M)
        cos_deg.append(np.corrcoef(pi - u, indeg - indeg.mean())[0, 1])
        eps_rel.append(np.linalg.norm(pi - u) / np.linalg.norm(u))
        pis.append(pi)
    W = np.stack(pis)                              # (K, M): the K channels' deep projections
    proj = W @ Qp                                  # their components in the pooled subspace (rank 3)
    sv = np.linalg.svd(proj, compute_uv=False)
    print(f"seed {seed}: rows' spread around pi {spread:.3f} | corr(pi - u, top in-degree) {np.mean(cos_deg):.2f} | "
          f"|pi - u|/|u| {np.mean(eps_rel):.2f} | pooled-subspace singular values of the 4 channels "
          + " ".join(f"{x:.3f}" for x in sv / sv.max()))
