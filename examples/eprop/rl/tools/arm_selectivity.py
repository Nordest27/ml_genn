"""State specificity of the arm's hidden code (outputs/*_armprobe.npz from the "arm_probe" config option): do
different states of the environment activate different neurons?

    python rl/tools/arm_selectivity.py RUN(0)_armprobe.npz [more.npz ...] [--clusters 16] [--pops E]

The state of a move is the arm's configuration and the target (cos / sin of both joint angles, target x, y; each
dimension normalised), not anything about the action. Moves are grouped into --clusters state clusters (k-means).
Pairs of moves are only compared when they belong to different targets at least --gap moves apart, so the
autocorrelation within one reach does not count as specificity. Per recorded window (a run of consecutive recorded
segments: early / middle / late in training) and per hidden population:
  rate      spikes per neuron per move;  active  fraction of neurons with >= 1 spike in a move
  SI        neuron selectivity across state clusters: (max - mean) / (max + mean) of its mean count per cluster,
            median over the neurons that fire, minus the same with the cluster labels shuffled
  J_in      Jaccard overlap of the active sets of two moves in the SAME state cluster; J_out: DIFFERENT clusters
  spec      J_out / J_in: below 1 = different states use different neurons (the footprint of an activity-selection
            update such as drift is state-specific); 1 = the same neurons whatever the state
  r_dist    correlation, over move pairs, between their state distance and their active-set overlap (negative =
            the further apart two states are, the fewer neurons they share)
  dec       cross-validated accuracy of a linear decoder of the state cluster from the population's counts
            (chance = 1 / clusters)
"""
import argparse

import numpy as np


def state_features(state):
    th0, th1, tx, ty = state[:, 0], state[:, 1], state[:, 2], state[:, 3]
    f = np.stack([np.cos(th0), np.sin(th0), np.cos(th1), np.sin(th1), tx, ty], 1).astype(np.float64)
    return (f - f.mean(0)) / (f.std(0) + 1e-9)


def kmeans(x, k, rng, iters=50):
    c = x[rng.choice(len(x), k, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((x[:, None, :] - c[None]) ** 2).sum(-1), 1)
        new = np.stack([x[lab == j].mean(0) if np.any(lab == j) else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return lab


def windows(segment):
    """Contiguous runs of recorded segments."""
    segs = np.unique(segment)
    groups, cur = [], [segs[0]]
    for s in segs[1:]:
        if s == cur[-1] + 1:
            cur.append(s)
        else:
            groups.append(cur); cur = [s]
    groups.append(cur)
    return [np.isin(segment, g) for g in groups], [(g[0], g[-1]) for g in groups]


def selectivity(x, b, nb):
    """Median (max - mean) / (max + mean) of the per-cluster mean counts over neurons that fire."""
    m = np.stack([x[b == k].mean(0) if np.any(b == k) else np.zeros(x.shape[1]) for k in range(nb)])
    mx, mean = m.max(0), m.mean(0)
    ok = mean > 0
    return float(np.median((mx[ok] - mean[ok]) / (mx[ok] + mean[ok]))) if ok.any() else float("nan")


def pairs(n, tgt, gap, rng, want=20000):
    """Random move pairs from different targets at least `gap` moves apart."""
    i, j = rng.integers(0, n, 4 * want), rng.integers(0, n, 4 * want)
    keep = (tgt[i] != tgt[j]) & (np.abs(i - j) >= gap)
    return i[keep][:want], j[keep][:want]


def overlap(act, i, j):
    inter = np.sum(act[i] & act[j], 1)
    union = np.sum(act[i] | act[j], 1)
    return np.where(union > 0, inter / np.maximum(union, 1), np.nan)


def decode(x, b, nb, folds=5):
    n = len(b)
    if n < 50 or x.shape[1] == 0:
        return float("nan")
    order = np.arange(n)
    acc = []
    for f in range(folds):
        test = order[f::folds]
        train = np.setdiff1d(order, test)
        mu, sd = x[train].mean(0), x[train].std(0) + 1e-6
        X = np.c_[(x[train] - mu) / sd, np.ones(len(train))]
        Y = np.eye(nb)[b[train]]
        lam = 1.0 * X.shape[1]                               # ridge, dual form (moves^2, not neurons^2)
        alpha = np.linalg.solve(X @ X.T + lam * np.eye(len(train)), Y)
        Xt = np.c_[(x[test] - mu) / sd, np.ones(len(test))]
        acc.append(np.mean(np.argmax(Xt @ (X.T @ alpha), 1) == b[test]))
    return float(np.mean(acc))


def analyse(path, k, pops, gap, rng):
    z = np.load(path)
    counts, state, seg = z["counts"], z["state"], z["segment"]
    labels, sizes = list(z["labels"]), list(z["sizes"])
    feats = state_features(state)
    tgt = np.unique(np.round(state[:, 2:4], 5), axis=0, return_inverse=True)[1].ravel()
    edges = np.cumsum([0] + sizes)
    print(f"\n== {path}: {len(seg)} moves, {len(np.unique(tgt))} targets, {k} state clusters")
    print(f"  {'window':>12s} {'pop':10s} {'n':>5s} {'rate':>6s} {'active':>6s} {'SI':>6s} {'J_in':>6s} {'J_out':>6s} "
          f"{'spec':>5s} {'r_dist':>6s} {'dec':>5s}  (chance {1 / k:.2f})")
    masks, spans = windows(seg)
    for m, (s0, s1) in zip(masks, spans):
        f, tt = feats[m], tgt[m]
        lab = kmeans(f, k, rng)                              # clusters of this window's states
        i, j = pairs(len(f), tt, gap, rng)
        dist = np.sqrt(((f[i] - f[j]) ** 2).sum(1))
        same = lab[i] == lab[j]
        for q, name in enumerate(labels):
            if pops and not any(p in name for p in pops):
                continue
            x = counts[m][:, edges[q]:edges[q + 1]].astype(np.float32)
            si = selectivity(x, lab, k) - selectivity(x, rng.permutation(lab), k)
            jac = overlap(x > 0, i, j)
            jin, jout = float(np.nanmean(jac[same])), float(np.nanmean(jac[~same]))
            ok = np.isfinite(jac)
            r = float(np.corrcoef(dist[ok], jac[ok])[0, 1]) if ok.sum() > 10 else float("nan")
            print(f"  {f'{s0}-{s1}':>12s} {name:10s} {x.shape[1]:5d} {x.mean():6.3f} {(x > 0).mean():6.3f} "
                  f"{si:+6.3f} {jin:6.3f} {jout:6.3f} {jout / jin if jin > 0 else float('nan'):5.2f} {r:+6.2f} "
                  f"{decode(x, lab, k):5.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--clusters", type=int, default=16)
    ap.add_argument("--gap", type=int, default=50, help="minimum distance in moves between the two moves of a pair")
    ap.add_argument("--pops", nargs="*", default=["E"], help="population label substrings to show (default: E)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for p in a.paths:
        analyse(p, a.clusters, a.pops, a.gap, np.random.default_rng(a.seed))


if __name__ == "__main__":
    main()
