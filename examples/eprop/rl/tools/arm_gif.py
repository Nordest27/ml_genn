"""GIF of recorded arm episodes (the npz files the arm writes with record_every / record_dir).

    python rl/tools/arm_gif.py outputs/arm_episodes_X/ep000100.npz out.gif [--every 10] [--fps 25]
    python rl/tools/arm_gif.py outputs/arm_episodes_X/ep000100.npz outputs/arm_episodes_X/ep003300.npz out.gif

Several episodes are shown side by side (e.g. early vs late training). Each panel: the two links (shoulder at the
origin), the hand's recent trail, the target with its current reach radius (green flash when reached), and the
curriculum level, step and reach count."""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def load(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+", help="one or more episode .npz files, then the output .gif")
    ap.add_argument("--every", type=int, default=10, help="draw every k-th step (stride; 10-15 renders quickly)")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--trail", type=int, default=60, help="steps of hand trail")
    ap.add_argument("--max-steps", type=int, default=3000)
    a = ap.parse_args()
    *eps, out = a.paths
    E = [load(p) for p in eps]
    n = min(min(len(e["hand"]) for e in E), a.max_steps)
    reach = float(E[0]["l1"] + E[0]["l2"])
    fig, axes = plt.subplots(1, len(E), figsize=(4 * len(E), 4.3), dpi=80, squeeze=False)
    arts = []
    for ax, e in zip(axes[0], E):
        ax.set_xlim(-1.1 * reach, 1.1 * reach); ax.set_ylim(-1.1 * reach, 1.1 * reach); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.add_patch(plt.Circle((0, 0), reach, fill=False, ls=":", color="0.7"))
        ax.set_title(f"episode {int(e['episode'])}  level {float(e['level']):.2f}", fontsize=10)
        link, = ax.plot([], [], "-o", color="0.25", lw=3, ms=4)
        trail, = ax.plot([], [], "-", color="tab:blue", lw=1, alpha=0.6)
        tgt = plt.Circle((0, 0), 0.05, color="tab:red", alpha=0.5)
        ax.add_patch(tgt)
        txt = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=8, family="monospace")
        targets = e["targets"]
        # a reach: the target jumps to a new position after the hand was within the radius
        jumps = np.flatnonzero(np.any(np.abs(np.diff(targets, axis=0)) > 1e-9, axis=1)) + 1
        # (the reach registers on the step the hand arrives, which is also the step the new target is recorded)
        reached = [j for j in jumps if min(np.linalg.norm(e["hand"][j - 1] - targets[j - 1]),
                                           np.linalg.norm(e["hand"][j] - targets[j - 1])) <= e["radii"][j - 1] * 1.05]
        arts.append((e, link, trail, tgt, txt, targets, np.array(reached)))

    def frame(i):
        t = min(i * a.every, n - 1)
        out_arts = []
        for e, link, trail, tgt, txt, targets, reached in arts:
            el, hd = e["elbow"][t], e["hand"][t]
            link.set_data([0, el[0], hd[0]], [0, el[1], hd[1]])
            lo = max(0, t - a.trail)
            trail.set_data(e["hand"][lo:t + 1, 0], e["hand"][lo:t + 1, 1])
            tgt.center = tuple(targets[t]); tgt.set_radius(float(e["radii"][t]))
            recent = len(reached) and np.any((reached <= t) & (reached > t - 15))
            tgt.set_color("tab:green" if recent else "tab:red")
            txt.set_text(f"step {t:4d}\nreaches {int(np.sum(reached <= t)) if len(reached) else 0}")
            out_arts += [link, trail, tgt, txt]
        return out_arts

    frames = (n + a.every - 1) // a.every
    anim = FuncAnimation(fig, frame, frames=frames, blit=True)
    anim.save(out, writer=PillowWriter(fps=a.fps))
    print(f"{out}: {frames} frames, {len(E)} panel(s)")


if __name__ == "__main__":
    main()
