"""Traced hop weight on a backward graph drawn independently of the forward synapses (user 2026-12-18).

Question: the learned hop weight w^_kj (NLMS of k's synaptic input on j's noise residual) learns the one-step
effect of j on k, i.e. 0 for a backward link with no forward synapse under it. With a trace of the residual
(Xi = lam Xi + xi_j) the regression learns (1 - lam^2) sum_tau lam^tau a_tau, a_tau = mean effect of j on k's input
tau + 1 steps later (exact: the residuals are martingale differences, so lags do not mix); divided by (1 + lam) it is
a normalised mixture. User: the trace should GROW when w^ is too close to 0, with a max (per link: lam grows while
|mean w^| < TOY_HC * sd(w^), up to TOY_LMAX).

Network: Bernoulli-sigmoid neurons on rings, TOY_LAYERS layers of TOY_N, forward + lateral synapses drawn from a
Gaussian locality prior (ring distance, width TOY_SIG), input layer driven by random input, a random readout u on the
top layer. True mean credit g = u + gamma J^T g (J = state-averaged flip effects of the real synapses).
Estimators: C = u + gamma D^T C with D the state-averaged flip effect computed from w^ on the BACKWARD graph:
  exact     forward synapses, true w (= g by construction; sanity)
  mirror0   forward pairs, learned w^, lam 0 (estimation noise only)
  sep0      independently redrawn pairs, lam 0 (the device's 'separate' route)
  sepL      redrawn pairs, fixed lam TOY_LAM
  oracX     redrawn pairs, the TRUE mixture (1 - X) sum X^tau (J^(tau+1))_kj (X = lam; 'orac0' = true one-step)
  sepR      redrawn pairs, lam 0, links with a non-significant w^ redrawn from the prior every TOY_RWIN steps
            (first half of the run; structural plasticity)
  sep0J     sep0 + links with a non-significant w^ add a DIRECT mean Jacobian (k's spike regressed on j's residual
            trace, lam TOY_LAM) times C_k to j's credit, not propagated (user 2026-12-18)
  mirror0J  the same on the forward pairs (a check that the extra term does not hurt when one hop is complete)
  sepA      redrawn pairs, adaptive lam (grows while w^ is near 0, max TOY_LMAX)
Reports cos(C, g) per layer below the top (mean over seeds).
Env: TOY_N 64 TOY_LAYERS 6 TOY_SIG 3 TOY_PF 0.6 TOY_PL 0.3 TOY_STEPS 40000 TOY_GAMMA 0.9 TOY_ETA 0.002 TOY_LAM 0.5
     TOY_LMAX 0.8 TOY_HC 2 TOY_LGROW 2e-4 TOY_SEEDS 3 TOY_METHODS
"""
import os
import numpy as np

E = os.environ.get
N, NL, SIG = int(E("TOY_N", 64)), int(E("TOY_LAYERS", 6)), float(E("TOY_SIG", 3))
PF, PL = float(E("TOY_PF", 0.6)), float(E("TOY_PL", 0.3))
STEPS, GAMMA, ETA = int(E("TOY_STEPS", 40000)), float(E("TOY_GAMMA", 0.9)), float(E("TOY_ETA", 0.002))
RWIN = int(E("TOY_RWIN", 2000))
LAM, LMAX, HC, LGROW = float(E("TOY_LAM", 0.5)), float(E("TOY_LMAX", 0.8)), float(E("TOY_HC", 2)), float(E("TOY_LGROW", 2e-4))
SEEDS = int(E("TOY_SEEDS", 3))
METHODS = E("TOY_METHODS", "exact,mirror0,sep0,sepL,sepA").split(",")
NT = N * NL


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def draw_pairs(rng):
    """(pre, post) pairs: layer l -> l + 1 (prob PF) and lateral within a layer (prob PL, no self), Gaussian in ring
    distance."""
    pre, post = [], []
    pos = np.arange(N)
    d = np.abs(pos[:, None] - pos[None, :])
    d = np.minimum(d, N - d)
    k = np.exp(-d ** 2 / (2 * SIG ** 2))
    for l in range(NL):
        if l + 1 < NL:
            m = rng.random((N, N)) < PF * k
            a, b = np.nonzero(m)
            pre.append(l * N + a); post.append((l + 1) * N + b)
        m = (rng.random((N, N)) < PL * k) & (d > 0)
        a, b = np.nonzero(m)
        pre.append(l * N + a); post.append(l * N + b)
    return np.concatenate(pre), np.concatenate(post)


def run(seed):
    rng = np.random.default_rng(seed)
    fpre, fpost = draw_pairs(rng)
    w = rng.normal(0, 1.2, fpre.size)
    W = np.zeros((NT, NT)); W[fpost, fpre] = w            # W[post, pre]
    bias = np.full(NT, -1.5)
    u = np.zeros(NT); u[(NL - 1) * N:] = rng.normal(0, 1, N)
    bpre, bpost = draw_pairs(np.random.default_rng(seed + 1000))   # the redrawn graph: j = bpre affects k = bpost
    fset = set(zip(fpre.tolist(), fpost.tolist()))
    on = np.array([(a, b) in fset for a, b in zip(bpre.tolist(), bpost.tolist())])
    graphs = {"exact": (fpre, fpost), "mirror0": (fpre, fpost), "sep0": (bpre, bpost),
              "sepL": (bpre, bpost), "sepA": (bpre, bpost),
              "sepR": (bpre.copy(), bpost.copy()), "sep0J": (bpre, bpost), "mirror0J": (fpre, fpost)}
    lam0 = {"sep0J": 0.0, "mirror0J": 0.0, "sepR": 0.0, "mirror0": 0.0, "sep0": 0.0, "sepL": LAM, "sepA": 0.0}
    st = {}
    for m in METHODS:
        if m == "exact" or m.startswith("orac"):
            continue
        pr, po = graphs[m]
        st[m] = dict(pr=pr, po=po, wh=np.zeros(pr.size), X=np.zeros(pr.size), x2=np.full(pr.size, 1e-2),
                     lam=np.full(pr.size, lam0[m]), m1=np.zeros(pr.size), m2=np.zeros(pr.size),
                     D=np.zeros(pr.size), Dn=0, XJ=np.zeros(pr.size), xj2=np.full(pr.size, 1e-2),
                     dj=np.zeros(pr.size))
    z = np.zeros(NT); xi = np.zeros(NT)
    Imean = np.zeros(NT); zmean = np.full(NT, 0.2)
    Dex = np.zeros(fpre.size)
    burn = STEPS // 2
    for s in range(STEPS):
        I = W @ z                                          # synaptic input from the spikes of s - 1
        ext = np.zeros(NT); ext[:N] = rng.normal(0, 1.5, N)
        V = I + bias + ext
        p = sig(V)
        Imean += 0.001 * (I - Imean)
        Ic = I - Imean
        for m, d in st.items():
            # trace of j's residual of s - 1 (xi), regressed against k's input of s
            d["X"] = d["lam"] * d["X"] + xi[d["pr"]]
            x = d["X"]
            d["x2"] += 0.001 * (x * x - d["x2"])
            d["wh"] += ETA * (Ic[d["po"]] - d["wh"] * x) * x / (d["x2"] + 1e-6)
            d["m1"] += 0.002 * (d["wh"] - d["m1"]); d["m2"] += 0.002 * (d["wh"] ** 2 - d["m2"])
            if m.startswith("sepR") and s < burn and s > 0 and s % RWIN == 0:
                # structural: links whose w^ is not significant are redrawn from the same prior (same j, new k)
                sd = np.sqrt(np.maximum(d["m2"] - d["m1"] ** 2, 0))
                bad = np.nonzero(np.abs(d["m1"]) < HC * sd)[0]
                have = set(zip(d["pr"].tolist(), d["po"].tolist()))
                for i in bad:
                    j, k = int(d["pr"][i]), int(d["po"][i])
                    for _ in range(20):
                        kn = (k // N) * N + int(round(j % N + rng.normal(0, SIG))) % N
                        if kn != j and (j, kn) not in have:
                            have.discard((j, k)); have.add((j, kn)); d["po"][i] = kn; break
                    d["wh"][i] = d["m1"][i] = d["m2"][i] = d["X"][i] = 0.0
            if m == "sepA" and s > 2000:
                sd = np.sqrt(np.maximum(d["m2"] - d["m1"] ** 2, 0))
                d["lam"] = np.where(np.abs(d["m1"]) < HC * sd, np.minimum(LMAX, d["lam"] + LGROW), d["lam"])
            if s >= burn:
                wn = d["wh"] / (1.0 + d["lam"])          # normalised mixture
                zj = z[d["pr"]]; Vk = V[d["po"]]
                d["D"] += sig(Vk + wn * (1 - zj)) - sig(Vk - wn * zj); d["Dn"] += 1
        if s >= burn:
            zj = z[fpre]; Vk = V[fpost]
            Dex += sig(Vk + w * (1 - zj)) - sig(Vk - w * zj)
        znew = (rng.random(NT) < p).astype(float)
        zmean += 0.001 * (znew - zmean)
        for m, d in st.items():
            if m.endswith("J"):
                # direct mean Jacobian of k's spike at s on j's residual trace up to s - 1 (lam TOY_LAM), not via a w
                d["XJ"] = LAM * d["XJ"] + xi[d["pr"]]
                x = d["XJ"]
                d["xj2"] += 0.001 * (x * x - d["xj2"])
                d["dj"] += ETA * ((znew - zmean)[d["po"]] - d["dj"] * x) * x / (d["xj2"] + 1e-6)
        xi = znew - p
        z = znew
    Dex /= (STEPS - burn)
    J = np.zeros((NT, NT)); J[fpost, fpre] = Dex
    g = np.linalg.solve(np.eye(NT) - GAMMA * J.T, u)
    out = {}
    for m in METHODS:
        if m == "exact":
            Dm, pr, po = Dex, fpre, fpost
        elif m.startswith("orac"):   # oracle: each redrawn link gets the true normalised mixture (1 - lam) sum lam^tau (J^(tau+1))_kj
            lo = float(m[4:] or LAM); Jp, M = J.copy(), np.zeros_like(J)
            for t in range(40):
                M += (1 - lo) * lo ** t * Jp; Jp = Jp @ J
            Dm, pr, po = M[bpost, bpre], bpre, bpost
        else:
            d = st[m]; Dm, pr, po = d["D"] / d["Dn"], d["pr"], d["po"]
        Jm = np.zeros((NT, NT)); np.add.at(Jm, (po, pr), Dm)
        C = np.linalg.solve(np.eye(NT) - GAMMA * Jm.T, u)
        if m.endswith("J"):
            # non-propagated: the links whose one-hop w^ is not significant add their direct mean Jacobian times C_k to
            # j's credit only (j does not send it on)
            d = st[m]
            sd = np.sqrt(np.maximum(d["m2"] - d["m1"] ** 2, 0))
            off = np.abs(d["m1"]) < HC * sd
            Dj = np.zeros((NT, NT)); np.add.at(Dj, (d["po"][off], d["pr"][off]), d["dj"][off] / (1 + LAM))
            C = C + GAMMA * Dj.T @ C
            out[m + "_off"] = float(off.mean())
        cs = []
        for l in range(NL - 2, -1, -1):
            a, b = C[l * N:(l + 1) * N], g[l * N:(l + 1) * N]
            cs.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
        out[m] = cs
        if m == "sepR":
            out["sepR_on"] = float(np.mean([(a, b) in fset for a, b in zip(st[m]["pr"].tolist(), st[m]["po"].tolist())]))
        if m == "sepA":
            out["sepA_lam"] = (float(st[m]["lam"][on].mean()), float(st[m]["lam"][~on].mean()))
    out["overlap"] = float(on.mean())
    return out


if __name__ == "__main__":
    res = [run(s) for s in range(SEEDS)]
    print(f"N {N} layers {NL} sig {SIG} steps {STEPS} gamma {GAMMA} eta {ETA} lam {LAM} lmax {LMAX} hc {HC} "
          f"| overlap of the redrawn graph {np.mean([r['overlap'] for r in res]):.2f}")
    print("cos(C, g) by layer below the top (1 .. %d), mean over %d seeds" % (NL - 1, SEEDS))
    for m in METHODS:
        a = np.array([r[m] for r in res])
        print(f"  {m:8s} " + " ".join(f"{v:5.2f}" for v in a.mean(0)) + "   sd " + " ".join(f"{v:4.2f}" for v in a.std(0)))
    for m in ("sep0J", "mirror0J"):
        if m in METHODS:
            print("  %s fraction of links treated as beyond one hop: %.2f" % (m, np.mean([r[m + "_off"] for r in res])))
    if "sepR" in METHODS:
        print("  sepR links on a forward synapse after redrawing: %.2f" % np.mean([r["sepR_on"] for r in res]))
    if "sepA" in METHODS:
        print("  sepA mean lam on / off a forward synapse: %.2f / %.2f" % tuple(np.mean([r["sepA_lam"] for r in res], 0)))
