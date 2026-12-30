"""Steady-state genetic search over training runs, until convergence (cf. rl/tools/architecture_evolution.py, which
searches untrained networks). Built on sweep.py's runner (Job, run_config, scores, gates).

    python hpo/evolve.py run STUDY [--root DIR] [--workers 3] [--hours 72]
    python hpo/evolve.py report STUDY [--root DIR] [--top 10]

A study (hpo/studies.py, EVOLVE[name]) gives a base config, a gene space in sweep.py's format ("log" / "lin" ranges,
"choice" lists; a key starting with "*" holds a list of whole override dicts, applied after the path genes), an
optional seed genome, a budget (timesteps per run), a score (sweep.py's SCORE modes, e.g. "arm_device") and its window.

Loop: whenever a worker is free it starts, in this order of priority,
1. another seed of an elite candidate (one of the current top `elite` by mean score) that has fewer than `seeds`
   runs, so that parents are judged on several seeds (paired: seed k is the same environment for every candidate);
2. a new candidate: the seed genome first, then `random` random ones, then with probability `p_random` a fresh random
   genome, otherwise a mutant of a parent picked from the elites (rank-weighted), crossed first (uniform) with a
   second elite with probability `p_cross`; a mutant changes 1-3 genes (log: x exp(N(0, 0.35)); lin: + N(0, 0.12
   x range), clipped; choice: another option).
Two stages (screen_budget set): every new candidate is screened once at screen_budget (seed 0); the screen_top best
screens are promoted to `seeds` full-length runs, and only full runs count. With `batch` set, new candidates come
in batches of that size and only completed batches compete for promotion (explore a batch, then confirm its best). Fitness = the mean full-stage score;
only candidates with `seeds` full runs can be the best. Convergence: the
best (fully seeded) mean has not improved by more than `tol` (relative) during the last `patience` finished runs.
Everything is appended to ROOT/STUDY/results.jsonl, so the search resumes where it stopped; Ctrl-C (or SIGTERM)
stops it and its runs.
"""
import argparse
import copy
import json
import math
import random
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sweep  # noqa: E402

POLL_S = 10.0


# ------------------------------------------------------------------------------------------------ genomes
def sample_gene(rng, spec):
    kind = spec[0]
    if kind == "log":
        return float(math.exp(rng.uniform(math.log(spec[1]), math.log(spec[2]))))
    if kind == "lin":
        return float(rng.uniform(spec[1], spec[2]))
    if kind == "choice":
        return copy.deepcopy(rng.choice(spec[1]))
    raise ValueError(f"unknown gene kind {kind!r}")


def random_genome(rng, space):
    return {k: sample_gene(rng, v) for k, v in space.items()}


def sobol_genome(space, index, seed=0):
    """Point `index` of a scrambled Sobol sequence over the space (one dimension per gene, in the space's order):
    an even cover of a large space, and the same genomes for every study with the same gene order and seed (the
    rule-specific gene last, so the two rules' searches are paired)."""
    from scipy.stats import qmc
    n = 1 << max(6, (index + 1 - 1).bit_length())
    u = qmc.Sobol(d=len(space), scramble=True, seed=seed).random(n)[index]
    g = {}
    for x, (k, spec) in zip(u, space.items()):
        if spec[0] == "log":
            g[k] = float(math.exp(math.log(spec[1]) + x * (math.log(spec[2]) - math.log(spec[1]))))
        elif spec[0] == "lin":
            g[k] = float(spec[1] + x * (spec[2] - spec[1]))
        else:
            g[k] = copy.deepcopy(spec[1][min(int(x * len(spec[1])), len(spec[1]) - 1)])
    return g


def mutate_all(rng, genome, space, log_sd=0.15, lin_sd=0.05, p_cat=0.1):
    """Every numeric gene perturbed (log: x exp(N(0, log_sd)); lin: + N(0, lin_sd x range)), clipped to its range;
    every categorical gene switched to another option with probability p_cat."""
    g = copy.deepcopy(genome)
    for k, spec in space.items():
        if spec[0] == "log":
            v = g.get(k, sample_gene(rng, spec)) * math.exp(rng.gauss(0.0, log_sd))
            g[k] = float(min(max(v, spec[1]), spec[2]))
        elif spec[0] == "lin":
            v = g.get(k, sample_gene(rng, spec)) + rng.gauss(0.0, lin_sd * (spec[2] - spec[1]))
            g[k] = float(min(max(v, spec[1]), spec[2]))
        elif rng.random() < p_cat:
            others = [o for o in spec[1] if o != g.get(k)]
            g[k] = copy.deepcopy(rng.choice(others or spec[1]))
    return g


def mutate(rng, genome, space, n=None, study=None):
    if study is not None and study.get("mutation") == "gaussian_all":
        m = study.get("mutation_sd", {})
        return mutate_all(rng, genome, space, m.get("log", 0.15), m.get("lin", 0.05), m.get("p_cat", 0.1))
    g = copy.deepcopy(genome)
    keys = list(space)
    for k in rng.sample(keys, min(len(keys), n or rng.choice((1, 1, 2, 3)))):
        spec = space[k]
        if spec[0] == "log":
            v = g.get(k, sample_gene(rng, spec)) * math.exp(rng.gauss(0.0, 0.35))
            g[k] = float(min(max(v, spec[1]), spec[2]))
        elif spec[0] == "lin":
            v = g.get(k, sample_gene(rng, spec)) + rng.gauss(0.0, 0.12 * (spec[2] - spec[1]))
            g[k] = float(min(max(v, spec[1]), spec[2]))
        else:
            others = [o for o in spec[1] if o != g.get(k)]
            g[k] = copy.deepcopy(rng.choice(others or spec[1]))
    return g


def crossover(rng, a, b):
    return {k: copy.deepcopy(a[k] if rng.random() < 0.5 else b[k]) for k in a}


TASKS = ("snake", "arm")


def upgrade_genome(genome, space):
    """A genome from before task-specific genes were added: a missing "task:path" gene of the space takes the old
    shared "path" value, and shared genes that the space now splits per task are dropped (so the parent of a
    mutant keeps exactly what it was evaluated with)."""
    g = copy.deepcopy(genome)
    for k in space:
        t, sep, path = k.partition(":")
        if sep and t in TASKS and k not in g and path in genome:
            g[k] = copy.deepcopy(genome[path])
    for k in list(g):
        if any(f"{t}:{k}" in space for t in TASKS):
            del g[k]
    return g


def task_genome(genome, task):
    """The genes that apply to a run of `task`: the shared genes, then that task's "task:path" genes in their
    place; the other tasks' genes dropped."""
    g = {k: v for k, v in genome.items() if k.partition(":")[0] not in TASKS or ":" not in k}
    for k, v in genome.items():
        t, sep, path = k.partition(":")
        if sep and t == task:
            g[path] = v
    return g


def genome_key(g):
    return json.dumps(g, sort_keys=True)


def apply_genome(base, genome, derive=None):
    """Path genes first, then the "*..." override genes (whole dicts, deep-merged; None values replace), then the
    wildcard path genes ("a.*.b": key b set in every element of the list at a, e.g. every hidden layer whatever the
    depth an override gene chose). Genes starting with "~" are not paths: a study's `derive(cfg, genome)` reads
    them (e.g. depth profiles turned into per-layer settings) and returns the final config."""
    cfg = copy.deepcopy(base)
    for k, v in genome.items():
        if not k.startswith(("*", "~")) and ".*." not in k:
            sweep.set_path(cfg, k, v)
    for k, v in genome.items():
        if k.startswith("*") and v:
            cfg = sweep.deep_merge(cfg, v)
    for k, v in genome.items():
        if not k.startswith(("*", "~")) and ".*." in k:
            head, tail = k.split(".*.", 1)
            for el in sweep.get_path(cfg, head) or []:
                if isinstance(el, dict):
                    sweep.set_path(el, tail, v)
    return derive(cfg, genome) if derive is not None else cfg


def control_config(cfg, pair):
    """The paired control run of a "pair" study: the candidate's config with pair["override"] deep-merged and, with
    pair["freeze_hidden"], every hidden layer's synapses frozen (optimiser lr 0: static, freeze_zero_lr) - the motor
    pools and the value field still learn, IP still acts."""
    c = sweep.deep_merge(cfg, pair.get("override") or {})
    if pair.get("freeze_hidden"):
        net = c.setdefault("network", {})
        layers = net.get("layers") or [{} for _ in range(int(c.get("ei_layers", 1)))]
        net["layers"] = [{**L, "optimiser": {**(L.get("optimiser") or {}), "lr": 0.0}} for L in layers]
    return c


class PairJob:
    """A candidate run and its control on the same seed, side by side (run_dir/main, run_dir/ctrl). Score: the gap
    main - control, minus floor_weight x (floor - main) when main is below `floor` (a gap is only worth something
    if the rule still learns). A control that fails (gated, crashed) counts as `ctrl_fail_score`."""

    def __init__(self, key, run_dir, cfg, budget, gates, meta, pair):
        self.key, self.pair = key, pair
        self.main = sweep.Job(key, run_dir / "main", cfg, budget, gates, meta)
        ctrl = control_config(cfg, pair)
        ctrl["csv_prefix"] = f"{cfg['csv_prefix']}c"
        self.ctrl = sweep.Job(key + "c", run_dir / "ctrl", ctrl, budget, gates, meta)
        self.done = {}

    def check(self):
        for k, j in (("main", self.main), ("ctrl", self.ctrl)):
            if k not in self.done:
                st = j.check()
                if st is not None:
                    self.done[k] = st
        return None if len(self.done) < 2 else self.done["main"]

    def result(self, frac):
        rm, rc = self.main.result(frac), self.ctrl.result(frac)
        p = self.pair
        sm = rm["score"]
        sc = rc["score"] if np.isfinite(rc["score"]) else p.get("ctrl_fail_score", 0.0)
        score = float("-inf")
        if np.isfinite(sm):
            score = sm - sc
            if p.get("floor") is not None:
                score -= p.get("floor_weight", 1.0) * max(0.0, p["floor"] - sm)
        extra = {f"{k}_ctrl": rc[k] for k in ("level", "reaches", "final_hz", "status") if k in rc}
        return {**rm, **extra, "score": score, "main": sm, "ctrl": rc["score"]}

    def stop(self):
        for j in (self.main, self.ctrl):
            sweep.stop(j.proc)


class MultiJob:
    """One candidate on several (task, depth) runs at once (a "multi" study, hpo/scale_search_plan.md). Per run spec
    r of s["multi"]["runs"]: the genome on the Snake base of r's depth (multi["bases"][depth]), the arm task parts
    (hpo/scale_base.to_arm) when r is an arm run, e-prop's rule switches with multi["eprop"], the layer-by-layer
    calibration to the genome's "~calib_hz" (default multi["calibrate_hz"]; cached per architecture in
    STUDY/calib), the motor pools frozen with multi["pools_frozen"]. Each run is scored on its own task:
      snake: mean game score (apples) of the games ending in the last `frac` of the run's steps,
      arm:   mean curriculum level over the last `frac` of the segments (rl/envs/arm_gpu.py's _arm.csv),
    normalised n = (raw - floor) / (ref - floor) with r's floor (hidden layers frozen; a number, or per stage
    {"screen": .., "full": ..} when the floor itself learns, e.g. learning motor pools) and ref (the target), minus
    multi["rate_cost"] x log2(f / multi["rate_ref_hz"]) for a mean hidden rate f above it (the same rate penalty on
    every task), clipped below at multi["n_min"] when set. A failed or gated run counts as multi["fail_score"]. Fitness = the mean of the normalised scores."""

    def __init__(self, key, run_dir, genome, s, seed, stage, sdir):
        self.key, self.s, self.m, self.stage = key, s, s["multi"], stage
        self.jobs = {}
        for r in self.m["runs"]:
            budget = r["screen_budget"] if stage == "screen" else r["budget"]
            cfg = multi_config(s, genome, r, sdir / "calib")
            cfg = sweep.run_config(cfg, None, seed, budget, f"{key}_{r['name']}")
            self.jobs[r["name"]] = sweep.Job(f"{key}_{r['name']}", run_dir / r["name"], cfg, budget,
                                             s.get("gates", {}), {})
        self.done = {}

    def check(self):
        for k, j in self.jobs.items():
            if k not in self.done:
                st = j.check()
                if st is not None:
                    self.done[k] = st
        if len(self.done) < len(self.jobs):
            return None
        bad = [f"{k}: {v}" for k, v in self.done.items() if v != "ok"]
        return "ok" if not bad else "; ".join(bad)

    def raw(self, r, job, frac):
        data = sweep.read_csv(job.csv)
        if job.status != "ok" or data is None:
            return float("nan"), float("nan")
        score, steps, hz = data
        t = float(steps.sum())
        sel = np.cumsum(steps) > t * (1 - frac)
        f = float(np.mean(hz[sel])) if sel.any() else float("nan")
        if r["task"] == "arm":
            parts = sweep.arm_device_score(job.csv.with_name(job.csv.stem + "_arm.csv"), hz / 1000.0, frac)
            return float(parts.get("level", float("nan"))), f
        return (float(np.mean(score[sel])) if sel.any() else float("nan")), f

    def result(self, frac):
        m, out, ns = self.m, {"key": self.key}, []
        for r in m["runs"]:
            job = self.jobs[r["name"]]
            raw, f = self.raw(r, job, frac)
            fl = r["floor"][self.stage] if isinstance(r["floor"], dict) else r["floor"]
            if np.isfinite(raw):
                n = (raw - fl) / (r["ref"] - fl)
                if np.isfinite(f) and f > m.get("rate_ref_hz", 30.0):
                    n -= m.get("rate_cost", 0.05) * math.log2(f / m.get("rate_ref_hz", 30.0))
            else:
                n = m.get("fail_score", 0.0)
            if m.get("n_min") is not None:      # a run below its floor loses at most this much (no single task swamps
                n = max(n, float(m["n_min"]))  # the mean); gains are not clipped
            ns.append(n)
            out.update({f"{r['name']}_raw": round(raw, 4) if np.isfinite(raw) else None,
                        f"{r['name']}_hz": round(f, 2) if np.isfinite(f) else None,
                        f"{r['name']}_n": round(n, 4), f"{r['name']}_status": job.status})
        st = self.check()
        return {**out, "score": float(np.mean(ns)), "status": st,
                "wall_s": round(max(time.time() - j.t0 for j in self.jobs.values()), 1)}

    def stop(self):
        for j in self.jobs.values():
            sweep.stop(j.proc)


def multi_config(s, genome, r, calib_dir):
    """The config of run spec r of a multi study for this genome (see MultiJob)."""
    import scale_base
    m = s["multi"]
    genome = task_genome(upgrade_genome(genome, s["space"]), r["task"])
    cfg = apply_genome(m["bases"][str(r["depth"])], genome, s.get("derive"))
    if r["task"] == "arm":
        cfg = scale_base.to_arm(cfg, wrist=bool(m.get("wrist")), momentum=float(m.get("momentum", 0.0)))
    if m.get("eprop"):
        cfg = scale_base.to_eprop(cfg)
    hz = float(genome.get("~calib_hz", m.get("calibrate_hz", 0.0)) or 0.0)
    if hz > 0:
        cfg = calibrated(cfg, hz, calib_dir)
    if m.get("pools_frozen"):
        cfg = scale_base.freeze_pools(cfg)
    return cfg


CAL_KEYS = ("toroidal", "local", "network")


def calibrated(cfg, hz, calib_dir):
    """cfg with its weight scales calibrated layer by layer to hz (calib_narrow/calibrate_config, rates only, CPU,
    seconds); the calibrated architecture keys are cached per (architecture, task, hz)."""
    import hashlib
    sys.path.insert(0, str(HERE.parent / "calib_narrow"))
    from calibrate_config import ARCH_KEYS, calibrate_config
    task = "arm" if isinstance(cfg.get("arm"), dict) else "snake"
    key = hashlib.sha1(json.dumps([{k: cfg.get(k) for k in ARCH_KEYS}, task, round(hz, 3)],
                                  sort_keys=True).encode()).hexdigest()[:16]
    calib_dir.mkdir(parents=True, exist_ok=True)
    path = calib_dir / f"{key}.json"
    if path.exists():
        got = json.loads(path.read_text())
    else:
        out, rep = calibrate_config(copy.deepcopy(cfg), hz, str(calib_dir / "work"), evaluate=False,
                                    backend="single_threaded_cpu", log=lambda *a: None)
        got = {"keys": {k: out.get(k) for k in CAL_KEYS}, "report": rep}
        path.write_text(json.dumps(got))
    cfg = copy.deepcopy(cfg)
    for k, v in got["keys"].items():
        cfg[k] = v
    return cfg


# ------------------------------------------------------------------------------------------------ state
class Population:
    def __init__(self, path):
        self.path = path
        self.cands = {}      # id -> {"genome", "origin", "runs": [results]}
        self.order = []      # finished results in completion order
        if path.exists():
            for line in path.read_text().splitlines():
                r = json.loads(line)
                if r.get("type") == "candidate":
                    self.cands[r["id"]] = {"genome": r["genome"], "origin": r.get("origin"), "runs": [],
                                           "batch": r.get("batch", 0)}
                elif r.get("type") == "run":
                    self.cands[r["id"]]["runs"].append(r)
                    self.order.append(r)

    def log(self, rec):
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def add(self, genome, origin, batch=0):
        cid = f"g{len(self.cands):04d}"
        self.cands[cid] = {"genome": genome, "origin": origin, "runs": [], "batch": batch}
        self.log({"type": "candidate", "id": cid, "genome": genome, "origin": origin, "batch": batch})
        return cid

    def batch_of_next(self, first, size):
        """The batch a new candidate belongs to: batch 0 holds the first `first` candidates (seeds + random phase),
        then batches of `size`."""
        n = len(self.cands)
        return 0 if (not size or n < first) else 1 + (n - first) // size

    def batch_complete(self, b, size=None, first=None):
        """Every member screened and, for b > 0, the batch full (`size` members; batch 0: `first`)."""
        ids = [c for c, v in self.cands.items() if v.get("batch", 0) == b]
        need = (first if b == 0 else size) or 0
        return len(ids) >= need and bool(ids) and all(self.runs(c, "screen") or self.runs(c, "full") for c in ids)

    def record(self, cid, result):
        rec = {"type": "run", "id": cid, **result}
        self.cands[cid]["runs"].append(rec)
        self.order.append(rec)
        self.log(rec)

    def runs(self, cid, stage="full"):
        return [r for r in self.cands[cid]["runs"] if r.get("stage", "full") == stage]

    def fitness(self, cid, stage="full"):
        s = [r["score"] if np.isfinite(r["score"]) else -1e9 for r in self.runs(cid, stage)]
        return float(np.mean(s)) if s else float("-inf")

    def ranked(self, min_runs=1, stage="full"):
        ids = [c for c in self.cands if len(self.runs(c, stage)) >= min_runs]
        return sorted(ids, key=lambda c: self.fitness(c, stage), reverse=True)

    def best_history(self, seeds):
        """The best fully-seeded (full-stage) mean after each finished run."""
        runs, hist, best = {}, [], float("-inf")
        for r in self.order:
            if r.get("stage", "full") == "full":
                runs.setdefault(r["id"], []).append(r["score"] if np.isfinite(r["score"]) else -1e9)
                if len(runs[r["id"]]) >= seeds:
                    best = max(best, float(np.mean(runs[r["id"]][:seeds])))
            hist.append(best)
        return hist


def warmup_end(pop, s):
    """Index into pop.order after which runs count towards convergence: with `batch` and `min_generations` g, the run
    that completed batch g (batches 1..g are exploration that never counts); None while batch g is incomplete."""
    g = s.get("min_generations", 0) if s.get("batch") else 0
    if not g:
        return 0
    n_seed_g = len(s.get("seed_genomes") or ([s["seed_genome"]] if s.get("seed_genome") else []))
    first = s.get("promote_after", s.get("random", 16) + n_seed_g)
    if not all(pop.batch_complete(b, s["batch"], first) for b in range(g + 1)):
        return None
    ids = {c for c, v in pop.cands.items() if v.get("batch", 0) <= g}
    return 1 + max(i for i, r in enumerate(pop.order) if r["id"] in ids)


def converged(pop, s):
    hist = pop.best_history(s["seeds"])
    start = warmup_end(pop, s)
    if start is None:
        return False
    hist = hist[max(start - 1, 0):]       # the window may start from the best at the end of the warm-up
    p = s.get("patience", 40)
    if len(hist) <= p or not np.isfinite(hist[-1]) or not np.isfinite(hist[-p - 1]):
        return False
    old, new = hist[-p - 1], hist[-1]
    return new - old <= s.get("tol", 0.01) * max(abs(old), 1e-9)


# ------------------------------------------------------------------------------------------------ search
def next_task(pop, s, rng, busy):
    """(candidate id, stage, seed) to run next. Two stages when the study sets screen_budget: every new candidate is
    screened once (seed 0, screen_budget); the `screen_top` best screens are promoted and get `seeds` full-length
    runs, which alone count for fitness, parents and convergence."""
    two = bool(s.get("screen_budget"))
    busy_full = {(c, sd) for c, st, sd in busy if st == "full"}
    if two:
        # promote only once enough candidates are screened to compare against (by default the seed and random
        # phase), then the screen_top best screens
        n_seed_g = len(s.get("seed_genomes") or ([s["seed_genome"]] if s.get("seed_genome") else []))
        first = s.get("promote_after", s.get("random", 16) + n_seed_g)
        if s.get("batch"):
            # batches: only candidates of COMPLETED batches compete for promotion (explore a whole batch, then
            # confirm its best), batch 0 = the seed + random phase
            done_b = {b for b in {v.get("batch", 0) for v in pop.cands.values()}
                      if pop.batch_complete(b, s["batch"], first)}
            screened = [c for c in pop.ranked(1, "screen") if pop.cands[c].get("batch", 0) in done_b]
            enough = 0 in done_b and sum(1 for v in pop.cands.values() if v.get("batch", 0) == 0) >= first
        else:
            screened = pop.ranked(1, "screen")
            enough = len(screened) >= first
        if s.get("min_good_screens"):
            # promote only once enough screens have a valid score (gated / crashed runs do not count): until then
            # every free worker screens new candidates
            good = sum(1 for c in pop.cands if any(np.isfinite(r["score"]) for r in pop.runs(c, "screen")))
            enough = enough and good >= s["min_good_screens"]
        promoted = screened[: s.get("screen_top", 10)] if enough else []
    else:
        promoted = pop.ranked(1, "full")[: s.get("elite", 5)]
    for cid in promoted:                                 # 1. full seeds of the promoted / elite candidates
        have = {r["seed"] for r in pop.runs(cid, "full")} | {sd for c, sd in busy_full if c == cid}
        for sd in range(s["seeds"]):
            if sd not in have:
                return cid, "full", sd
    busy_ids = {c for c, _, _ in busy}                     # 2. candidates left without any run (a restart)
    if s.get("max_candidates") and len(pop.cands) >= s["max_candidates"]:
        for cid, v in pop.cands.items():
            if not v["runs"] and cid not in busy_ids:
                return cid, ("screen" if two else "full"), 0
        return None                                        # the compute budget is spent: no new candidates
    for cid, v in pop.cands.items():
        if not v["runs"] and cid not in busy_ids:
            return cid, ("screen" if two else "full"), 0
    # parents: the fully seeded full-stage elites; before any exist, the best screens
    elites = pop.ranked(s["seeds"], "full")[: s.get("elite", 5)]
    if not elites:
        elites = (pop.ranked(1, "screen") if two else pop.ranked(1, "full"))[: s.get("elite", 5)]
    space = s["space"]
    seeds_g = list(s.get("seed_genomes") or ([s["seed_genome"]] if s.get("seed_genome") else []))
    n_seeded = sum(1 for v in pop.cands.values() if v["origin"].startswith("seed"))
    n_new = len(pop.cands) - n_seeded
    if n_seeded < len(seeds_g):                          # the known genomes first
        g, origin = {**random_genome(rng, space), **seeds_g[n_seeded]}, "seed" if n_seeded == 0 else f"seed{n_seeded + 1}"
    elif s.get("sampler") == "sobol" and n_new < s.get("random", 16):
        g, origin = sobol_genome(space, n_new, s.get("rng_seed", 0)), "sobol"
    elif n_new < s.get("random", 16) or not elites or rng.random() < s.get("p_random", 0.3):
        g, origin = random_genome(rng, space), "random"
    else:
        w = np.array([1.0 / (k + 1) for k in range(len(elites))]); w /= w.sum()
        pa = pop.cands[elites[int(rng.choices(range(len(elites)), weights=w)[0])]]["genome"]
        origin = "mutant"
        if len(elites) > 1 and rng.random() < s.get("p_cross", 0.2):
            pb = pop.cands[rng.choice([e for e in elites if pop.cands[e]["genome"] is not pa])]["genome"]
            pa, origin = crossover(rng, upgrade_genome(pa, space), upgrade_genome(pb, space)), "cross+mutant"
        g = mutate(rng, upgrade_genome(pa, space), space, study=s)
    known = {genome_key(v["genome"]): c for c, v in pop.cands.items()}
    if genome_key(g) in known:                           # never evaluate a duplicate as new
        g = mutate(rng, g, space, n=1, study=s)
    first = s.get("promote_after", s.get("random", 16) + len(seeds_g))
    return pop.add(g, origin, pop.batch_of_next(first, s.get("batch"))), ("screen" if two else "full"), 0


def run(name, root, workers, hours):
    s = EVOLVE()[name]
    sdir = root / name
    sdir.mkdir(parents=True, exist_ok=True)
    lock = sweep.lock_root(root)
    sweep.SCORE["mode"] = s.get("score", "arm_device")
    base = copy.deepcopy(s.get("base"))
    pop = Population(sdir / "results.jsonl")
    rng = random.Random(s.get("rng_seed", 0) + len(pop.order))
    t_end = time.time() + hours * 3600
    running = []   # (job, cid, stage, seed)
    print(f"[{name}] {len(pop.cands)} candidates, {len(pop.order)} runs so far", flush=True)
    try:
        while True:
            done = converged(pop, s)
            while not done and time.time() < t_end and len(running) < workers:
                task = next_task(pop, s, rng, [(c, x, y) for _, c, x, y in running])
                if task is None:
                    break
                cid, st, sd = task
                budget = s.get("screen_budget") if st == "screen" else s.get("budget")
                tag = f"{cid}_{st[0]}{sd}"
                cfg = None if s.get("multi") else sweep.run_config(
                    apply_genome(base, pop.cands[cid]["genome"], s.get("derive")), None, sd, budget, tag)
                meta = {"origin": pop.cands[cid]["origin"]}
                if s.get("multi"):       # every (task, depth) run of the candidate; a worker runs them all
                    job = MultiJob(tag, sdir / "runs" / tag, pop.cands[cid]["genome"], s, sd, st, sdir)
                elif s.get("pair"):      # the candidate and its control, same seed; a worker runs both
                    job = PairJob(tag, sdir / "runs" / tag, cfg, budget, s.get("gates", {}), meta, s["pair"])
                else:
                    job = sweep.Job(tag, sdir / "runs" / tag, cfg, budget, s.get("gates", {}), meta)
                running.append((job, cid, st, sd))
                print(f"  start {cid} {st} seed {sd} ({pop.cands[cid]['origin']})", flush=True)
            if not running:
                print(f"[{name}] {'converged' if done else 'time is up'}: best "
                      f"{pop.ranked(s['seeds'])[:1]}", flush=True)
                break
            time.sleep(POLL_S)
            for item in list(running):
                job, cid, st, sd = item
                try:
                    finished = job.check() is not None
                except Exception:                     # e.g. the trainer is still writing its CSV: read it again later
                    traceback.print_exc()
                    finished = False
                if finished:
                    running.remove(item)
                    try:
                        r = job.result(s.get("window", 0.5))
                    except Exception:                 # never lose the search over one unreadable run
                        traceback.print_exc()
                        r = {"key": job.key, "score": float("-inf"), "status": "error reading the result"}
                    r["seed"], r["stage"] = sd, st
                    pop.record(cid, r)
                    best = pop.ranked(s["seeds"])
                    bl = f"{best[0]} {pop.fitness(best[0]):+.3f}" if best else "-"
                    print(f"  done  {cid} {st} seed {sd}: {r['status']}, score {r['score']:+.3f} (mean "
                          f"{pop.fitness(cid, st):+.3f}, {len(pop.runs(cid, st))} {st} runs); best seeded: {bl}",
                          flush=True)
    finally:
        for job, _, _, _ in running:
            job.stop() if isinstance(job, (PairJob, MultiJob)) else sweep.stop(job.proc)
        lock.close()


SHORT = (("headless.motor_optimiser.", "mopt."), ("headless.motor_rule.", "m."), ("headless.", ""),
         ("hidden_rule.local.", "h.local."), ("hidden_rule.", "h."), ("intrinsic_plasticity.", "ip."))
STAR_NAMES = {"*ip": "IP", "*pool": "pooled", "*motor_local": "m.local_reg", "*depth": "depth"}


def short(k):
    if k in STAR_NAMES:
        return STAR_NAMES[k]
    for a, b in SHORT:
        if k.startswith(a):
            return b + k[len(a):]
    return k


def show(k, v):
    """A gene value for the table: the "*" override genes as switches, numbers to 3 significant digits."""
    if k == "*ip":
        return "off" if (v or {}).get("intrinsic_plasticity", 0) is None else "on"
    if k == "*depth":
        return str((v or {}).get("ei_layers", 2))
    if k == "*pool":
        return "no" if v else "yes"
    if k.startswith("*"):
        return "on" if v else "off"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.3g}"
    if isinstance(v, list):
        return "/".join(f"{x:g}" for x in v)
    return str(v)


def report(name, root, top, genes=6):
    s = EVOLVE()[name]
    pop = Population(root / name / "results.jsonl")
    hist = pop.best_history(s["seeds"])
    two = bool(s.get("screen_budget"))
    n_scr = sum(1 for r in pop.order if r.get("stage") == "screen")
    n_full = sum(1 for r in pop.order if r.get("stage", "full") == "full")
    best = hist[-1] if hist and np.isfinite(hist[-1]) else None
    print(f"[{name}] {len(pop.cands)} candidates; runs: {n_scr} screens, {n_full} full; best fully seeded mean: "
          f"{'-' if best is None else f'{best:+.3f}'}; converged: {converged(pop, s)}")
    order = pop.ranked(1, "full") + [c for c in (pop.ranked(1, "screen") if two else []) if not pop.runs(c, "full")]
    order = order[:top]
    m = lambda rs, k: float(np.nanmean([r.get(k, np.nan) for r in rs])) if rs else float("nan")
    pair = bool(s.get("pair"))
    curric = s.get("score") == "delay_curriculum"    # columns: delay reached and final accuracy instead of the arm's
    c1, c2 = (("delay", "acc"), ("delay", "acc_last")) if curric else (("level", "reaches"), ("level", "reaches"))
    print(f"\n  {'id':6s} {'origin':13s} {'screen':>7s} {'full mean':>10s} {'sd':>6s} {'n':>2s} {c1[0]:>6s} "
          f"{c1[1]:>7s} {'Hz':>5s}" + (f" {'ours':>6s} {'ctrl':>6s} {'lvl_c':>6s}" if pair else ""))
    for cid in order:
        c = pop.cands[cid]
        f, sc = pop.runs(cid, "full"), pop.runs(cid, "screen")
        rs = f or sc
        sd = f"{float(np.std([r['score'] for r in f])):6.3f}" if len(f) > 1 else f"{'-':>6s}"
        fm = f"{pop.fitness(cid):+10.3f}" if f else f"{'-':>10s}"
        scr = f"{pop.fitness(cid, 'screen'):+7.3f}" if sc else f"{'-':>7s}"
        print(f"  {cid:6s} {c['origin']:13s} {scr} {fm} {sd} {len(f):2d} {m(rs, c2[0]):6.3f} "
              f"{m(rs, c2[1]):7.2f} {1000 * m(rs, 'freq'):5.1f}"
              + (f" {m(rs, 'main'):+6.2f} {m(rs, 'ctrl'):+6.2f} {m(rs, 'level_ctrl'):6.3f}" if pair else ""))
    if order and genes:
        cols = order[:genes]
        seed = s.get("seed_genome") or {}
        print(f"\n  genes (* = differs from the seed genome){' ' * 6}" + "".join(f"{c:>14s}" for c in cols))
        for k in s["space"]:
            vals = []
            for c in cols:
                gen = pop.cands[c]["genome"]
                v = gen[k] if k in gen else (None if k.startswith("*") else sweep.get_path(s["base"], k))
                txt = show(k, v)
                diff = k in seed and show(k, seed[k]) != txt
                vals.append(f"{txt + ('*' if diff else ' '):>14s}")
            print(f"  {short(k):44s}" + "".join(vals))
    if pop.ranked(s["seeds"]):
        b = pop.ranked(s["seeds"])[0]
        out = root / name / "best.json"
        out.write_text(json.dumps(apply_genome(s["base"], pop.cands[b]["genome"], s.get("derive")), indent=1))
        print(f"\nbest fully seeded: {b} -> {out}")


def EVOLVE():
    import studies
    return studies.EVOLVE


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("study")
    ap.add_argument("--root", type=Path, default=HERE / "evolve")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--hours", type=float, default=72.0)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--genes", type=int, default=6, help="gene table for the top N candidates (0: none)")
    a = ap.parse_args(argv)
    a.root = a.root.resolve()
    a.root.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        run(a.study, a.root, a.workers, a.hours)
    else:
        report(a.study, a.root, a.top, a.genes)


if __name__ == "__main__":
    main()
