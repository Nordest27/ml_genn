"""Per arm (run-name prefix), per seed: at the last probe window, keep and one-vs-rest decoding of the significant
cues (0 good, 1 bad) minus the neutral ones (2-5), and the change of keep over training (last - first window).
usage: mc_summary.py DIR PREFIX [PREFIX ...]"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); import probe_io  # noqa: E402
import sys, glob, numpy as np
sys.argv, D, prefixes = sys.argv[:1], sys.argv[1], sys.argv[2:]
src = open(__file__.replace("mc_summary.py", "mc_analyse.py")).read()
ovr = None; exec(src.split("for run in sys.argv")[0])
def measures(run, k):
    P = probe_io.load(glob.glob(f"{run}/outputs/*_probe.npz")[0]); labels = [str(l) for l in P["labels"]]; sizes = P["sizes"]
    edges = dict(zip(labels, zip(np.r_[0, np.cumsum(sizes)][:-1], np.cumsum(sizes)))); a0, a1 = edges["L1_E"]
    K = len(P["window_starts"]); k = K - 1 if k == -1 else k
    Y = P[f"w{k}_y"]; C = P[f"w{k}_counts"].astype(float)[:, a0:a1]
    cue, ph, d = Y[:, 0].astype(int), Y[:, 1].astype(int), int(np.median(Y[:, 2]))
    m1 = np.array([C[(ph == 1) & (cue == c)].mean(0) for c in range(6)]); md = np.array([C[(ph == d) & (cue == c)].mean(0) for c in range(6)])
    s1, sd_ = m1 - m1.mean(0), md - md.mean(0); sel = ph == d
    keep = np.array([np.corrcoef(s1[c], sd_[c])[0, 1] for c in range(6)])
    dec = np.array([ovr(C[sel], (cue[sel] == c).astype(int)) for c in range(6)])
    return keep, dec, K
for pre in prefixes:
    rows = []
    for run in sorted(glob.glob(f"{D}/{pre}_s*")):
        try: k1, d1, K = measures(run, -1); k0, d0, _ = measures(run, 0)
        except (IndexError, KeyError): continue
        rows.append((k1[:2].mean() - k1[2:].mean(), d1[:2].mean() - d1[2:].mean(), (k1 - k0).mean(), d1.mean(), K))
    if not rows: print(pre, "no probes yet"); continue
    a = np.array(rows)
    print(f"{pre:10s} n={len(rows)} windows {int(a[:,4].min())}-{int(a[:,4].max())} | keep sig-neu {a[:,0].mean():+.3f} (seeds "
          + " ".join(f"{v:+.2f}" for v in a[:, 0]) + f") | dec sig-neu {a[:,1].mean():+.3f} (seeds " + " ".join(f"{v:+.2f}" for v in a[:, 1])
          + f") | keep change {a[:,2].mean():+.2f} | mean dec {a[:,3].mean():.2f}")
