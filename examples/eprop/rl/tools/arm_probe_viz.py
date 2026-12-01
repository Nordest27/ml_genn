"""Figures of what the arm's hidden layers do over training (outputs/*_armprobe.npz from the "arm_probe" option).

    python rl/tools/arm_probe_viz.py RUN(0)_armprobe.npz [-o OUT_DIR] [--pops L1_E L2_E]

Writes four PNGs next to the probe (or into OUT_DIR):
  <prefix>_development.png  the curriculum level with the recorded windows, and per window and layer: rate, active
                            fraction, state specificity (spec, arm_selectivity.py), state decoding, and how well the
                            hand's movement points at the target
  <prefix>_tuning.png       the most state-selective neurons of the last layer, late in training: mean spikes per move
                            against the hand's position in the workspace, early and late (same neurons)
  <prefix>_geometry.png     the last layer's population activity (first two principal components, fitted on the late
                            window) coloured by the direction from the hand to the target, early and late
  <prefix>_behaviour.png    distribution of the cosine between the hand's movement and the direction to the target,
                            early / middle / late
"""
import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_selectivity as sel  # noqa: E402

# reference palette (dataviz skill): categorical slots in fixed order, a single-hue sequential ramp, text inks
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f3f7fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "lines.linewidth": 2})


def hand(state, l1, l2):
    """The hand's position from the joint angles (shoulder at the origin)."""
    th0, th1 = state[:, 0], state[:, 1]
    return np.stack([l1 * np.cos(th0) + l2 * np.cos(th0 + th1), l1 * np.sin(th0) + l2 * np.sin(th0 + th1)], 1)


def moves_info(z):
    state = z["state"]
    l1, l2 = float(z["l1"]), float(z["l2"])
    h = hand(state, l1, l2)
    d = state[:, 2:4] - h
    tgt = np.unique(np.round(state[:, 2:4], 5), axis=0, return_inverse=True)[1].ravel()
    # the hand's movement over the next move, within the same segment and target
    step = np.full_like(h, np.nan)
    same = (z["segment"][1:] == z["segment"][:-1]) & (tgt[1:] == tgt[:-1])
    step[:-1][same] = (h[1:] - h[:-1])[same]
    cos = np.sum(step * d, 1) / (np.linalg.norm(step, axis=1) * np.linalg.norm(d, axis=1) + 1e-12)
    cos[np.linalg.norm(step, axis=1) < 1e-6] = np.nan          # the hand did not move
    return h, d, tgt, cos


def window_metrics(z, pops, rng):
    counts, seg, labels, sizes = z["counts"], z["segment"], list(z["labels"]), list(z["sizes"])
    edges = np.cumsum([0] + sizes)
    feats = sel.state_features(z["state"])
    _, _, tgt, cos = moves_info(z)
    masks, spans = sel.windows(seg)
    out = {"mid": [0.5 * (a + b) for a, b in spans], "cos": [float(np.nanmean(cos[m])) for m in masks]}
    for p in pops:
        q = labels.index(p)
        rows = []
        for m in masks:
            x = counts[m][:, edges[q]:edges[q + 1]].astype(np.float32)
            lab = sel.kmeans(feats[m], 16, rng)
            i, j = sel.pairs(int(m.sum()), tgt[m], 50, rng)
            jac = sel.overlap(x > 0, i, j)
            same = lab[i] == lab[j]
            jin, jout = np.nanmean(jac[same]), np.nanmean(jac[~same])
            rows.append((x.mean(), (x > 0).mean(), jout / jin, sel.decode(x, lab, 16)))
        out[p] = np.array(rows)
    return out, masks, spans


def level_curve(probe_path):
    arm = probe_path.replace("_armprobe.npz", "_arm.csv")
    if not os.path.exists(arm):
        return None
    rows = list(csv.DictReader(open(arm)))
    return np.arange(len(rows)), np.array([float(r["level"]) for r in rows])


def label_end(ax, x, y, text, color):
    ax.annotate(text, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8,
                color=INK2)
    ax.plot([x[-1]], [y[-1]], "o", ms=4, color=color, mec=SURFACE, mew=1.5, zorder=3)


def fig_development(z, path, pops, out, spans, prefix):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), constrained_layout=True)
    ax = axes[0, 0]
    lc = level_curve(path)
    if lc is not None:
        k = max(1, len(lc[0]) // 100)
        sm = np.convolve(lc[1], np.ones(k) / k, mode="valid")        # no edge artefacts
        ax.plot(lc[0][k // 2:k // 2 + len(sm)], sm, color=SERIES[0])
    for a, b in spans:
        ax.axvspan(a, b + 1, color=GRID, lw=0)
    ax.set(title="Curriculum level (recorded windows shaded)", xlabel="segment", ylabel="level", ylim=(0, 1))
    panels = [(0, "spikes per neuron per move", "Rate"), (1, "fraction of neurons", "Active per move"),
              (2, "between / within state overlap", "State specificity (spec, lower = more specific)"),
              (3, "accuracy (chance 0.06)", "State decoding (16 clusters)")]
    where = [(0, 1), (0, 2), (1, 0), (1, 1)]
    for (col, ylab, title), (r, c) in zip(panels, where):
        ax = axes[r, c]
        for s, p in enumerate(pops):
            y = out[p][:, col]
            ax.plot(out["mid"], y, color=SERIES[s], marker="o", ms=4, mec=SURFACE, mew=1.2)
            label_end(ax, out["mid"], y, p, SERIES[s])
        ax.set(title=title, xlabel="segment", ylabel=ylab)
    ax = axes[1, 2]
    ax.plot(out["mid"], out["cos"], color=SERIES[0], marker="o", ms=4, mec=SURFACE, mew=1.2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set(title="Hand moves towards the target", xlabel="segment", ylabel="mean cos(hand step, target direction)")
    fig.suptitle(f"{prefix}: hidden activity over training", fontsize=11, fontweight="bold", color=INK)
    fig.savefig(path_out(path, prefix, "development"), dpi=130)
    plt.close(fig)


def tuning_maps(x, pos, lim, nbin=8):
    """Mean count per neuron in each bin of a 2D grid over [-lim, lim]^2; moves outside it are left out."""
    e = np.linspace(-lim, lim, nbin + 1)
    inside = np.all(np.abs(pos) < lim, 1)
    ix = np.digitize(pos[inside, 0], e) - 1
    iy = np.digitize(pos[inside, 1], e) - 1
    s = np.zeros((nbin, nbin, x.shape[1])); n = np.zeros((nbin, nbin))
    np.add.at(s, (iy, ix), x[inside]); np.add.at(n, (iy, ix), 1)
    with np.errstate(invalid="ignore"):
        return s / n[..., None], n


def fig_tuning(z, path, pop, masks, prefix, k=8, min_moves=10):
    counts, labels, sizes = z["counts"], list(z["labels"]), list(z["sizes"])
    edges = np.cumsum([0] + sizes); q = labels.index(pop)
    h, _, _, _ = moves_info(z)
    lim = 1.02 * (float(z["l1"]) + float(z["l2"]))
    early = np.any(masks[:2], 0) if len(masks) > 3 else masks[0]       # pooled: more moves per bin
    late = np.any(masks[-3:], 0) if len(masks) > 3 else masks[-1]
    xl = counts[late][:, edges[q]:edges[q + 1]].astype(np.float32)
    ml, nl = tuning_maps(xl, h[late], lim)
    ok = nl >= min_moves
    tl = np.where(ok[..., None], ml, np.nan)
    peak, mean = np.nanmax(tl, axis=(0, 1)), np.nanmean(tl, axis=(0, 1))
    score = np.where(mean > 0.02, (peak - mean) / (peak + mean + 1e-9), -1)
    flat = np.nanargmax(np.where(np.isfinite(tl), tl, -1).reshape(-1, tl.shape[-1]), 0)
    pick, used = [], set()
    for nrn in np.argsort(-score):                         # the most selective, with peaks in different places
        if score[nrn] <= 0 or len(pick) == k:
            break
        if flat[nrn] not in used:
            pick.append(nrn); used.add(flat[nrn])
    xe = counts[early][:, edges[q]:edges[q + 1]].astype(np.float32)
    me, ne = tuning_maps(xe, h[early], lim)
    fig, axes = plt.subplots(2, max(len(pick), 1), figsize=(1.75 * max(len(pick), 1), 4.1), constrained_layout=True,
                             squeeze=False)
    for c, nrn in enumerate(pick):
        vmax = max(np.nanmax(tl[..., nrn]), 1e-3)
        for r, (m, n, name) in enumerate(((me, ne, "early"), (ml, nl, "late"))):
            ax = axes[r, c]
            ax.imshow(np.where(n >= min_moves, m[..., nrn], np.nan), origin="lower", extent=(-lim, lim, -lim, lim),
                      cmap=SEQ, vmin=0, vmax=vmax)
            ax.add_patch(plt.Circle((0, 0), lim / 1.02, fill=False, ls=":", lw=0.8, color=INK2))
            ax.plot([0], [0], "+", color=INK, ms=5)               # the shoulder
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if r == 0:
                ax.set_title(f"#{nrn}", fontsize=8)
            if c == 0:
                ax.set_ylabel(name, fontsize=9)
    fig.suptitle(f"{prefix}: {pop}, {len(pick)} of the most state-selective neurons late in training (peaks in "
                 f"different places)\nmean spikes per move vs the hand's position (shoulder +, reach dotted); bins with "
                 f">= {min_moves} moves; one colour scale per neuron; early = first windows, late = last windows",
                 fontsize=8.5, color=INK)
    fig.savefig(path_out(path, prefix, "tuning"), dpi=130)
    plt.close(fig)


def fig_geometry(z, path, pop, masks, prefix):
    counts, labels, sizes = z["counts"], list(z["labels"]), list(z["sizes"])
    edges = np.cumsum([0] + sizes); q = labels.index(pop)
    _, d, _, _ = moves_info(z)
    ang = np.arctan2(d[:, 1], d[:, 0])
    late = masks[-1]
    X = counts[:, edges[q]:edges[q + 1]].astype(np.float32)
    mu = X[late].mean(0)
    _, _, vt = np.linalg.svd(X[late] - mu, full_matrices=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), constrained_layout=True)
    for ax, m, name in ((axes[0], masks[0], "early"), (axes[1], late, "late")):
        pc = (X[m] - mu) @ vt[:2].T
        sc = ax.scatter(pc[:, 0], pc[:, 1], c=ang[m], cmap="twilight", vmin=-np.pi, vmax=np.pi, s=9, lw=0,
                        alpha=0.8)
        ax.set(title=f"{name} (segments {int(z['segment'][m].min())}-{int(z['segment'][m].max())})",
               xlabel="PC 1 (late window)", ylabel="PC 2")
    cb = fig.colorbar(sc, ax=axes, shrink=0.8, ticks=[-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    cb.ax.set_yticklabels(["left", "down", "right", "up", "left"]); cb.set_label("direction hand -> target")
    fig.suptitle(f"{prefix}: {pop} population activity per move", fontsize=11, fontweight="bold", color=INK)
    fig.savefig(path_out(path, prefix, "geometry"), dpi=130)
    plt.close(fig)


def fig_behaviour(z, path, masks, spans, prefix):
    _, _, _, cos = moves_info(z)
    pick = [0, len(masks) // 2, len(masks) - 1]
    fig, ax = plt.subplots(figsize=(6, 3.6), constrained_layout=True)
    bins = np.linspace(-1, 1, 41)
    for s, w in enumerate(pick):
        c = cos[masks[w]]; c = c[np.isfinite(c)]
        h, _ = np.histogram(c, bins, density=True)
        x = 0.5 * (bins[1:] + bins[:-1])
        ax.plot(x, h, color=SERIES[s], drawstyle="steps-mid",
                label=f"segments {spans[w][0]}-{spans[w][1]} (mean {np.mean(c):+.2f})")
    ax.legend(loc="upper left", frameon=False, labelcolor=INK2, fontsize=8)
    ax.set(xlabel="cos(hand step, direction to the target)", ylabel="density", xlim=(-1, 1.02),
           title="Does the hand move towards the target?")
    fig.savefig(path_out(path, prefix, "behaviour"), dpi=130)
    plt.close(fig)


OUT_DIR = None


def path_out(path, prefix, name):
    d = OUT_DIR or os.path.dirname(os.path.abspath(path))
    return os.path.join(d, f"{prefix}_{name}.png")


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--pops", nargs="*", default=None, help="hidden E populations (default: every L*_E)")
    a = ap.parse_args()
    OUT_DIR = a.out
    if OUT_DIR:
        os.makedirs(OUT_DIR, exist_ok=True)
    z = np.load(a.path)
    labels = list(z["labels"])
    pops = a.pops or [l for l in labels if l.startswith("L") and l.endswith("_E")]
    prefix = os.path.basename(a.path).split("(")[0]
    rng = np.random.default_rng(0)
    out, masks, spans = window_metrics(z, pops, rng)
    fig_development(z, a.path, pops, out, spans, prefix)
    fig_tuning(z, a.path, pops[-1], masks, prefix)
    fig_geometry(z, a.path, pops[-1], masks, prefix)
    fig_behaviour(z, a.path, masks, spans, prefix)
    print("wrote", ", ".join(path_out(a.path, prefix, n) for n in ("development", "tuning", "geometry", "behaviour")))


if __name__ == "__main__":
    main()
