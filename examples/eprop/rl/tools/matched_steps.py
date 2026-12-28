"""Snake runs side by side at matched environment steps (run from examples/eprop).

    python rl/tools/matched_steps.py                      # every run whose CSV changed in the last 12 h
    python rl/tools/matched_steps.py nar4_ours_pools nar8_ours_pools_plobal_eps12 ...
    watch -n 60 python rl/tools/matched_steps.py          # live

Per run: steps so far, mean of the last 200 games, the best and latest 100k-step window (a collapse shows as
latest << best), the score at each step mark it has passed (mean +- s.e. over the games in +-0.25M), the CSV
frequency, and the top two layers' mean V / voltage loss from logs_<run>.log when that log exists.
"""
import csv
import glob
import os
import re
import sys
import time

import numpy as np

MARKS = [0.5e6, 1e6, 2e6, 3e6, 5e6, 8e6, 10e6, 15e6, 20e6, 30e6]


def load(run):
    rows = list(csv.DictReader(open(f"outputs/{run}(1).csv")))
    s = np.array([float(x["score"]) for x in rows])
    st = np.cumsum([float(x["ep_steps"]) for x in rows])
    fr = np.array([float(x["frequency"]) for x in rows])
    return s, st, fr


def windows(s, st, w=1e5):
    """Mean score per 100k-step window: (best, latest)."""
    edges = np.arange(0, st[-1] + w, w)
    means = [s[(st > a) & (st <= a + w)].mean() for a in edges[:-1] if ((st > a) & (st <= a + w)).sum() >= 20]
    return (max(means), means[-1]) if means else (np.nan, np.nan)


def top_layers(run):
    log = f"logs_{run}.log"
    if not os.path.exists(log):
        return ""
    last = None
    with open(log, errors="ignore") as f:
        for line in f:
            if "layers:" in line:
                last = line
    if last is None:
        return ""
    parts = re.findall(r"(L\d+_E) V (-?[\d.]+) \(vloss ([\d.]+)", last)
    return " ".join(f"{p} {v}/{l}" for p, v, l in parts[-2:])


def runs_from_args():
    if len(sys.argv) > 1:
        return sys.argv[1:]
    now = time.time()
    out = []
    for f in sorted(glob.glob("outputs/*(1).csv"), key=os.path.getmtime):
        if now - os.path.getmtime(f) < 12 * 3600:
            out.append(os.path.basename(f)[:-len("(1).csv")])
    return out


for run in runs_from_args():
    try:
        s, st, fr = load(run)
    except (OSError, KeyError, ValueError) as e:
        print(f"{run}: {e}")
        continue
    if len(s) == 0:
        continue
    best, latest = windows(s, st)
    marks = []
    for m in MARKS:
        sel = (st > m - 0.25e6) & (st <= m + 0.25e6)
        if st[-1] >= m and sel.sum() > 5:
            marks.append(f"{m / 1e6:g}M {s[sel].mean():.2f}±{s[sel].std() / np.sqrt(sel.sum()):.2f}")
    print(f"{run:32s} @{st[-1] / 1e6:5.2f}M last200 {s[-200:].mean():5.2f} | 100k best {best:5.2f} now {latest:5.2f}"
          f" | freq {fr[-200:].mean():.3f} | {top_layers(run)}")
    if marks:
        print(f"{'':32s}   " + " | ".join(marks))
