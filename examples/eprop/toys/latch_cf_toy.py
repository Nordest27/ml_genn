"""Latch credit for writers via exact write-time counterfactual tags (user 2026-12-10).
Delayed cue: cue c in {0, 1} drives input channels for TC steps, then a hold of D steps; the readout reads the latch
states at the end: p_out = sig(Wo . s(T) / NOISE_O). Writers (Bernoulli, input -> writers) drive latches (writers -> latches,
mixed sign). Latch k: off -> on with prob sig((a_k - TH_ON) / NOISE), on -> off with prob sig((-a_k - TH_OFF) / NOISE),
else holds; a_k(t+1) = Wl[k] . z_w(t) + bl_k.
Credit question: effect of writer j's action at time t (in the cue window) on p_out(T).
  truth      flip z_j(t), resimulate t+1..T with common random numbers, REPS rollouts, difference of means
  cf_tag     exact counterfactual tag at the write: e_kj(t) = s_k(t+1 | z_j = 1) - s_k(t+1 | z_j = 0) under the realised
             draw of latch k, times the latch's later credit: p_out(T | s_k flipped from t+1 on, realised draws) - p_out(T)
             (the latch keeps a shadow "would-be" state; known at readout time). One realised future, no noise regression
  cf_tag_mean e_kj(t) x the latch's average credit (state-free; what a slowly learned latch value would give)
  fh_exp     expected flip probability of latch k's switch (current state) x the latch's average credit
  noise      single-trial node perturbation: (z_j - p_j) / psi_j x (p_out(T) - baseline)
Metrics per seed: cosine with the truth per (trial, t) over writers; pooled correlation over all (trial, t, j);
and the cosine of N-trial averages (how fast each estimator's average converges to the average truth).
Usage: python latch_cf_toy.py seeds [trials] [D]
"""
import sys
import numpy as np
from multiprocessing import Pool

NIN, HW, HL = 8, 32, 16
TC, NOISE, NOISE_O, TH_ON, TH_OFF = 5, 0.4, 0.3, 1.5, 2.5
REPS = 64


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def make(rng):
    Win = rng.normal(0, 1.5, (HW, NIN))
    bw = rng.normal(-2.5, 0.3, HW)
    Wl = rng.normal(0, 1.2, (HL, HW)) * (rng.random((HL, HW)) < 0.4)
    bl = rng.normal(-0.5, 0.2, HL)
    Wo = rng.normal(0, 1.0, HL)
    return Win, bw, Wl, bl, Wo


def inputs(rng, c, T, n):
    r = np.full((T, NIN), 0.02)
    r[:TC, 4 * c: 4 * c + 4] = 0.6
    return (rng.random((n, T, NIN)) < r[None]).astype(float)


def latch_step(s, a, u):
    on = (s == 0) & (u < sig((a - TH_ON) / NOISE))
    off = (s == 1) & (u < sig((-a - TH_OFF) / NOISE))
    return np.where(on, 1.0, np.where(off, 0.0, s))


def run(args):
    seed, trials, D = args
    rng = np.random.default_rng(seed)
    Win, bw, Wl, bl, Wo = make(rng)
    T = TC + D
    pout = lambda s: sig(s @ Wo / NOISE_O)
    # pass 1: the latch's average credit per (t, k) (state-free), and the baseline, from training trials
    avg_credit, base, nav = np.zeros((T + 1, HL)), 0.0, 0
    res = {k: [] for k in ("cf_tag", "cf_tag_mean", "fh_exp", "noise", "random")}
    pooled = {k: ([], []) for k in res}
    means = {k: [] for k in res}; means["truth"] = []
    for tr in range(2 * trials):
        c = int(rng.integers(2))
        x = inputs(rng, c, T, 1)[0]
        uw = rng.random((T, HW)); ul = rng.random((T + 1, HL))
        zw = np.zeros((T, HW)); pw = np.zeros((T, HW))
        s = np.zeros((T + 1, HL)); a = np.zeros((T + 1, HL))
        for t in range(T):
            pw[t] = sig((Win @ x[t] + bw) / NOISE)
            zw[t] = (uw[t] < pw[t]).astype(float)
            a[t + 1] = Wl @ zw[t] + bl
            s[t + 1] = latch_step(s[t], a[t + 1], ul[t + 1])
        pT = pout(s[T])
        # latch credit: flip s_k(t+1) and follow it with the same draws (latches are independent of each other)
        credit = np.zeros((T + 1, HL))
        for t1 in range(1, T + 1):
            sf = s[t1].copy()
            sf = 1 - sf                                          # every latch flipped (independent, one at a time below)
            cur = sf
            for t2 in range(t1 + 1, T + 1):
                cur = latch_step(cur, a[t2], ul[t2])
            for k in range(HL):
                sk = s[T].copy(); sk[k] = cur[k]
                credit[t1, k] = pout(sk) - pT
        if tr < trials:                                          # training trials: averages only
            nav += 1
            avg_credit += (credit * np.where(s == 1, -1.0, 1.0) - avg_credit) / nav   # credit of turning ON (sign-fixed)
            base += (pT - base) / nav
            continue
        for t in range(TC):
            # truth: flip writer j at t, CRN rollouts (writers are feed-forward: only latches downstream)
            uL = rng.random((REPS, T + 1, HL))
            ac = a[t + 1][None, :] + Wl.T[:, :] * (1 - 2 * zw[t])[:, None]           # (HW, HL): drive with j flipped
            est_t = np.zeros(HW)
            # rollouts: future writer activity resampled too (it does not depend on the flip)
            uwr = rng.random((REPS, T, HW))
            zwr = np.zeros((REPS, T, HW))
            for t2 in range(t + 1, T):
                zwr[:, t2] = (uwr[:, t2] < pw[t2][None]).astype(float)
            ar = np.einsum("rth,kh->rtk", zwr, Wl) + bl                              # (REPS, T, HL)
            def roll(d1):                                       # d1: (Nb, HL) drive at t+1 -> p_out(T) (REPS, Nb)
                cur = np.broadcast_to(s[t], (REPS,) + d1.shape).copy()
                cur = latch_step(cur, d1[None], uL[:, t + 1][:, None, :])
                for t2 in range(t + 2, T + 1):
                    cur = latch_step(cur, ar[:, t2 - 1][:, None, :], uL[:, t2][:, None, :])
                return pout(cur)
            p_flip = roll(ac).mean(0)                                                  # (HW,)
            p_base = roll(a[t + 1][None, :]).mean(0)[0]
            J = (p_flip - p_base) * np.where(zw[t] == 1, -1.0, 1.0)                    # effect of z_j = 1 vs 0
            # estimators
            s1 = latch_step(np.repeat(s[t][None], HW, 0), a[t + 1][None] + Wl.T * (1 - zw[t])[:, None], ul[t + 1][None])
            s0 = latch_step(np.repeat(s[t][None], HW, 0), a[t + 1][None] - Wl.T * zw[t][:, None], ul[t + 1][None])
            e = s1 - s0                                                                 # (HW, HL)
            # realised credit of flipping s_k(t+1): sign so that it is "credit of s_k = 1 vs 0"
            cred_real = credit[t + 1] * np.where(s[t + 1] == 1, -1.0, 1.0)
            est = {"cf_tag": e @ cred_real, "cf_tag_mean": e @ avg_credit[t + 1]}
            pon = lambda aa: np.where(s[t] == 0, sig((aa - TH_ON) / NOISE), 1 - sig((-aa - TH_OFF) / NOISE))
            dexp = pon(a[t + 1][None] + Wl.T * (1 - zw[t])[:, None]) - pon(a[t + 1][None] - Wl.T * zw[t][:, None])
            est["fh_exp"] = dexp @ avg_credit[t + 1]
            est["noise"] = (zw[t] - pw[t]) / np.maximum(pw[t] * (1 - pw[t]), 0.02) * (pT - base)
            est["random"] = rng.normal(size=HW)
            for k, v in est.items():
                if np.linalg.norm(v) > 0 and np.linalg.norm(J) > 0:
                    res[k].append(float(v @ J / (np.linalg.norm(v) * np.linalg.norm(J))))
                pooled[k][0].append(v); pooled[k][1].append(J)
                means[k].append(v)
            means["truth"].append(J)
    out = {k: float(np.mean(v)) if v else 0.0 for k, v in res.items()}
    for k, (vs, js) in pooled.items():
        out["pooled_" + k] = float(np.corrcoef(np.concatenate(vs), np.concatenate(js))[0, 1])
    Jall = np.array(means["truth"])
    for k in res:
        V = np.array(means[k])
        for N in (10, 100):
            cs = []
            for i in range(0, len(V) - N + 1, N):
                a_, b_ = V[i:i + N].mean(0), Jall[i:i + N].mean(0)
                cs.append(float(a_ @ b_ / (np.linalg.norm(a_) * np.linalg.norm(b_) + 1e-12)))
            out[f"avg{N}_{k}"] = float(np.mean(cs)) if cs else 0.0
    out["latch_on_frac"] = float(s[T].mean())
    return out


if __name__ == "__main__":
    NS = int(sys.argv[1])
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    D = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    with Pool(min(NS, 16)) as pool:
        res = pool.map(run, [(s, trials, D) for s in range(NS)])
    print(f"latch counterfactual toy  writers {HW} latches {HL}  cue {TC} hold {D}  trials {trials} (+{trials} for averages)  seeds {NS}")
    keys = ["cf_tag", "cf_tag_mean", "fh_exp", "noise", "random"]
    for metric in ("", "pooled_", "avg10_", "avg100_"):
        print({"": "cosine per (trial, t)", "pooled_": "pooled correlation", "avg10_": "cosine of 10-sample averages",
               "avg100_": "cosine of 100-sample averages"}[metric])
        for k in keys:
            a = np.array([r[metric + k] for r in res])
            print(f"   {k:12s} {a.mean():.3f} +- {a.std(ddof=1) / np.sqrt(NS):.3f}")
