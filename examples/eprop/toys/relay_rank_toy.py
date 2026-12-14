"""Relay carriers as products of random sparse matrices (2026-12-14, user: why do relays give a rank-K projection and not
the mean?). A carrier of a neuron d layers below the sources is p_i . L, p_i a row of P_d = A_d ... A_1, each A with r
random entries per row (the neuron's links into the layer above). Positive links (normalised sum, positive gates in
expectation): A = sqrt(r) S with S row-stochastic, so P_d -> r^(d/2) 1 pi^T (all rows the same weighted mean of the
sources) at the rate of S's second eigenvalue. Fixed random signs: E[p_i . p_j] = 0, rows stay decorrelated random
projections at any depth. Measured per depth: the mean |cos| between two neurons' rows, the effective rank of P (participation
ratio of its singular values), and the cosine a neuron's K r regressors (its links' rows, K channels) can reach with a
random target g, plain and mean-free (g . 1 = 0, as pooled credit minus the pool mean), by ridge regression of
relative strength RIDGE (env, 1e-3): a finite-time regression cannot use ill-conditioned directions.
Usage: python relay_rank_toy.py   (numpy, seconds)"""
import numpy as np

M, N, DEPTHS, SEEDS = 64, 64, (1, 2, 4, 8, 16, 32), 5
R = int(__import__("os").environ.get("RELAY_R", 4))
import os
RIDGE = float(os.environ.get("RIDGE", 1e-3))


def layer(rng, n_out, n_in, signed):
    A = np.zeros((n_out, n_in))
    if signed == "orth":   # random butterfly (user 2026-12-14: better than signed?): random pairs of inputs, one output
        # takes (a + b) / sqrt2 and the other (a - b) / sqrt2, random signs and output positions: an exactly orthogonal
        # step with 2 links per neuron, so the product over layers stays orthogonal (no spread with depth)
        assert n_out == n_in and n_in % 2 == 0
        pin, pout = rng.permutation(n_in), rng.permutation(n_out)
        sg = rng.choice([-1.0, 1.0], n_in)
        for q in range(n_in // 2):
            a, b = pin[2 * q], pin[2 * q + 1]
            o1, o2 = pout[2 * q], pout[2 * q + 1]
            A[o1, a], A[o1, b] = sg[a] / np.sqrt(2), sg[b] / np.sqrt(2)
            A[o2, a], A[o2, b] = sg[a] / np.sqrt(2), -sg[b] / np.sqrt(2)
        return A
    for i in range(n_out):
        j = rng.choice(n_in, R, replace=False)
        A[i, j] = (rng.choice([-1.0, 1.0], R) if signed else 1.0) / np.sqrt(R)
    return A


def stats(signed, K, rng):
    out = {d: [] for d in DEPTHS}
    chans = []
    for _ in range(K):                       # K channels: independent link graphs
        P = np.eye(M)[:N] if N <= M else None
        rows, P = [], layer(rng, N, M, signed)          # first hidden layer reads the M sources
        rows.append(P)
        for d in range(2, max(DEPTHS) + 1):
            P = layer(rng, N, N, signed) @ P
            rows.append(P)
        chans.append(rows)
    for d in DEPTHS:
        P = chans[0][d - 1]
        U = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-30)
        C = np.abs(U @ U.T)[~np.eye(N, dtype=bool)].mean()
        s = np.linalg.svd(P, compute_uv=False) ** 2
        er = s.sum() ** 2 / (s ** 2).sum()
        # a neuron at depth d regresses on its links' carriers: K channels x R rows of depth d-1 (sources at d = 1)
        reach, reach0 = [], []
        for i in range(16):
            regs = []
            for c in range(K):
                prev = chans[c][d - 2] if d >= 2 else np.eye(M)
                regs.append(prev[rng.choice(prev.shape[0], R, replace=False)])
            Q = np.concatenate(regs)
            for g, lst in ((rng.standard_normal(M), reach), (None, reach0)):
                if g is None:
                    g = rng.standard_normal(M); g -= g.mean()
                # ridge, relative strength RIDGE: what a finite-time regression (NLMS) can use; ill-conditioned
                # directions (the rows' differences, once they align) are lost
                G = Q @ Q.T
                coef = np.linalg.solve(G + RIDGE * np.trace(G) / len(G) * np.eye(len(G)), Q @ g)
                gh = Q.T @ coef
                lst.append(gh @ g / (np.linalg.norm(gh) * np.linalg.norm(g) + 1e-30))
        out[d].append((C, er, np.mean(reach), np.mean(reach0)))
    return out


if __name__ == "__main__":
    print(f"M {M} sources, N {N} per layer, r {R} links, {SEEDS} seeds; columns per depth (layers below the sources)")
    for K in tuple(int(k) for k in __import__("os").environ.get("RELAY_K", "1,4").split(",")):
        for signed in tuple({"pos": False, "signed": True, "orth": "orth"}[x]
                            for x in __import__("os").environ.get("RELAY_DESIGNS", "pos,signed").split(",")):
            res = {d: [] for d in DEPTHS}
            for s in range(SEEDS):
                o = stats(signed, K, np.random.default_rng(s))
                for d in DEPTHS:
                    res[d] += o[d]
            name = f"{signed if isinstance(signed, str) else ('signed' if signed else 'positive')} K{K}"
            for k, lab in enumerate(("|cos| rows", "eff rank", "reach g", "reach g0")):
                print(f"{name:12s} {lab:11s} " + "  ".join(f"d{d}:{np.mean([r[k] for r in res[d]]):6.3f}" for d in DEPTHS))
            print()
