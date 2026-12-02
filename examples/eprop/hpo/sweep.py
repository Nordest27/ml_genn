"""Hyperparameter search for the Snake e-prop variants: successive halving over short runs.

    python sweep.py plan [STUDY ...] [--throughput TS_PER_S] [--jobs N]
    python sweep.py calibrate [--timesteps 300000]           # measures simulation speed
    python sweep.py proxy CSV [CSV ...]                      # does a short run predict a long one?
    python sweep.py run STUDY [STUDY ...] [--jobs N]         # resumable; reruns nothing that finished
    python sweep.py report STUDY
    python sweep.py evaluate STUDY --seeds 100-104           # full-length runs of the study's best config

Each study (studies.py) samples `n` configurations (the inherited/hand-tuned point plus a scrambled Sobol
sequence over `space`; or, with "sampler": "mutate", a parent point and mutants of it, each gene mutating with its
own probability and step from "mutate": {gene: (probability, step)}), runs all of them for rungs[0] timesteps, keeps the best `keep` fraction, reruns those
for rungs[1] timesteps with more seeds, and so on. Every run is an independent `rl/run_headless.py` process with
its own folder and a complete RL_CONFIG json. The study's winner is written to studies/<study>/best.json:

    RL_CONFIG=hpo/studies/proposed/best.json python rl/run_headless.py

Score of a run: reward per environment step over the last `window` fraction of its timesteps (from the
CSV the Snake script writes; independent of episode length). Runs are compared on common seeds. A study with
"score": "arm_cos" (the arm) is scored instead by the mean cosine between the hand's movement and the target
direction in the move log over the last `window` of its timesteps; "arm_progress" by the mean progress toward the
target per move-log window (displacement x cosine: direction and speed).
"""
import argparse
import atexit
import copy
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(EXAMPLES))   # hpo, the rl package
from studies import STUDIES, DEFAULT_SCHEDULE  # noqa: E402

WAIT_INC = 30                     # simulation timesteps per environment step (snake.py)
POLL_S = float(os.environ.get("HPO_POLL_S", "20"))
BUILD_JOBS = os.environ.get("BUILD_JOBS", "4")   # parallel compile jobs per GeNN build
def code_dir(cfg):
    """The run's GeNN build folder (rl/run.py: model_name + compiler)."""
    import re
    from rl import config
    hp = {**config.defaults_with_local(), **cfg}
    return re.sub(r"\W", "_", f"rl_{hp['csv_prefix']}_{hp['repetition']}") + "EPropCompiler_CODE"
RUNTIME_KEYS = {"max_timesteps", "min_episodes", "csv_prefix", "repetition", "trace_log", "_meta"}


# ------------------------------------------------------------------------------------------------
# configs
# ------------------------------------------------------------------------------------------------

def deep_merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def set_path(cfg, key, value):
    *head, last = key.split(".")
    d = cfg
    for h in head:
        if not isinstance(d.get(h), dict):
            d[h] = {"preset": d[h]} if isinstance(d.get(h), str) else {}
        d = d[h]
    d[last] = value


def get_path(cfg, key):
    d = cfg
    for h in key.split("."):
        if not isinstance(d, dict) or h not in d:
            return None
        d = d[h]
    return d


def study(name):
    if name not in STUDIES:
        raise SystemExit(f"unknown study '{name}'; available: {', '.join(STUDIES)}")
    s = {**DEFAULT_SCHEDULE, **STUDIES[name]}
    if s.get("grid"):                                  # every combination of the listed values, no base point
        s["n"] = math.prod(len(v[1]) for v in s["space"].values())
    return s


def base_config(name, root):
    """The study's starting point: the inherited study's best config, then the study's own base."""
    s = study(name)
    cfg = {}
    parents = s.get("inherit") or []
    for parent in [parents] if isinstance(parents, str) else parents:     # later parents override earlier ones
        best = root / parent / "best.json"
        if not best.exists():
            raise SystemExit(f"study '{name}' inherits from '{parent}', which has no best.json yet: run it first")
        p = json.loads(best.read_text())
        p.pop("_meta", None)
        if isinstance(p.get("hidden_rule"), str):
            p["hidden_rule"] = {"preset": p["hidden_rule"]}
        cfg = deep_merge(cfg, p)
    if isinstance(cfg.get("hidden_rule"), dict) and isinstance(s.get("base", {}).get("hidden_rule"), dict):
        cfg["hidden_rule"].pop("preset", None)              # the study's own preset wins
    return deep_merge(cfg, s.get("base", {}))


def sample(space, n, seed):
    """n points: index 0 is None (= the base config), the rest a scrambled Sobol sequence over `space`."""
    keys = list(space)
    if n <= 1 or not keys:
        return [None]
    try:
        from scipy.stats import qmc
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u = qmc.Sobol(len(keys), scramble=True, seed=seed).random(n - 1)
    except ImportError:
        u = np.random.default_rng(seed).random((n - 1, len(keys)))
    points = [None]
    for row in u:
        p = {}
        for k, x in zip(keys, row):
            kind, *args = space[k]
            if kind == "log":
                v = float(math.exp(math.log(args[0]) + x * (math.log(args[1]) - math.log(args[0]))))
            elif kind == "lin":
                v = float(args[0] + x * (args[1] - args[0]))
            elif kind == "choice":
                v = args[0][min(int(x * len(args[0])), len(args[0]) - 1)]
            else:
                raise ValueError(f"{k}: unknown kind {kind}")
            p[k] = float(f"{v:.4g}") if isinstance(v, float) else v
        points.append(p)
    return points


def parent_point(s, root):
    """The parent of a "mutate" study: s["parent"] ({gene: value}), or the gene values of the config in
    s["parent_from"] (a best.json path, absolute or relative to the studies root). Gene "*" (a whole override,
    e.g. intrinsic plasticity on / off) is read as its non-empty choice if the parent matches it, else {}."""
    if s.get("parent") is not None:
        return dict(s["parent"])
    path = Path(s["parent_from"])
    cfg = json.loads((path if path.is_absolute() else root / path).read_text())
    out = {}
    for k, spec in s["space"].items():
        if k == "*":                     # the "off" override: matched when the parent has those keys set to it
            off = next((v for v in spec[1] if v), {})
            out[k] = off if off and all(cfg.get(kk, None) == vv for kk, vv in off.items()) else {}
        else:
            out[k] = get_path(cfg, k)
    missing = [k for k, v in out.items() if v is None]
    if missing:
        raise SystemExit(f"parent {path} has no value for {missing}")
    return out


def sample_mutate(space, mutate, parent, n, seed):
    """n points around `parent`: index 0 is the parent itself, the rest mutants. Gene k mutates with probability
    mutate[k][0]: "log" genes are multiplied by exp(N(0, step)), "lin" genes move by N(0, step x range), both
    clipped to the space's range; "choice" genes switch to another value. Every mutant changes at least one gene."""
    rng = np.random.default_rng(seed)
    keys = list(space)
    points = [dict(parent)]
    while len(points) < n:
        p, changed = dict(parent), False
        for k in keys:
            prob, step = mutate.get(k, (0.0, 0.0))
            if rng.random() >= prob:
                continue
            kind, *args = space[k]
            if kind == "log":
                v = float(np.clip(parent[k] * math.exp(rng.normal(0, step)), args[0], args[1]))
            elif kind == "lin":
                v = float(np.clip(parent[k] + rng.normal(0, step * (args[1] - args[0])), args[0], args[1]))
            elif kind == "choice":
                others = [x for x in args[0] if x != parent[k]]
                v = others[rng.integers(len(others))] if others else parent[k]
            else:
                raise ValueError(f"{k}: unknown kind {kind}")
            p[k] = float(f"{v:.4g}") if isinstance(v, float) else v
            changed = changed or p[k] != parent[k]
        if changed:
            points.append(p)
    return points


def grid_points(space):
    import itertools
    keys = list(space)
    for k in keys:
        if space[k][0] != "choice":
            raise ValueError(f"grid studies take ('choice', [values]) only; {k} is {space[k][0]}")
    return [dict(zip(keys, combo)) for combo in itertools.product(*(space[k][1] for k in keys))]


def apply_point(cfg, point):
    """Set the sampled values; the key "*" holds a whole override dict (compare complete variants)."""
    for k, v in (point or {}).items():
        if k == "*":
            cfg = deep_merge(cfg, v)
        else:
            set_path(cfg, k, v)
    return cfg


def run_config(base, point, seed, budget, prefix):
    cfg = apply_point(copy.deepcopy(base), point)
    cfg.update(seed=seed, max_timesteps=budget, min_episodes=0, csv_prefix=prefix, repetition=0, trace_log=False)
    cfg["_meta"] = {**(cfg.get("_meta") or {}), "local_config": False}   # the run is its config: no rl/local_config.py
    if isinstance(cfg.get("arm"), dict):
        # paired design: within a seed every configuration reaches for the same sequence of targets
        cfg["arm"] = {**cfg["arm"], "seed": seed}
    if isinstance(cfg.get("switch"), dict):
        # paired design: within a seed every rule gets the same sequence of task switches; seeds get different ones
        cfg["switch"] = {**cfg["switch"], "seed": seed}
    return cfg


# ------------------------------------------------------------------------------------------------
# metric
# ------------------------------------------------------------------------------------------------

def read_csv(path):
    """(score, ep_steps, hz) per episode from the Snake CSV."""
    try:
        a = np.genfromtxt(path, delimiter=",", names=True)
    except (OSError, ValueError, StopIteration):
        return None
    if a.size == 0 or a.dtype.names is None:
        return None
    a = np.atleast_1d(a)
    return a["score"], a["ep_steps"], 1000.0 * a["frequency"]


def delay_curriculum_score(log_path, seg_score, cfg, last_segments=20):
    """Delayed cue with grow_delay: the delay reached (last "delay -> N" line of the run log, else the start delay) plus
    4 x (accuracy over the last `last_segments` logging segments - 0.75): reaching 16 and holding 0.9 scores 16.6,
    reaching 16 and collapsing to chance 15.0. Accuracy of a segment = (sum of +-1 rewards / segment_trials + 1) / 2."""
    dc = cfg.get("delayed_cue") or {}
    delay = int(dc.get("delay", 1))
    try:
        found = re.findall(r"delay -> (\d+)", Path(log_path).read_text(errors="ignore"))
        if found:
            delay = int(found[-1])
    except OSError:
        pass
    n = float(dc.get("segment_trials", 50))
    seg = np.asarray(seg_score, dtype=float)[-last_segments:]
    acc = float(np.mean((seg / n + 1.0) / 2.0)) if seg.size else float("nan")
    return {"score": delay + 4.0 * (acc - 0.75), "delay": delay, "acc_last": round(acc, 4)}


def window_rate(score, steps, t_end, frac):
    """Reward per environment step over the episodes ending in (t_end * (1 - frac), t_end]."""
    cum = np.cumsum(steps)
    sel = (cum > t_end * (1 - frac)) & (cum <= t_end)
    if steps[sel].sum() == 0:
        return float("nan")
    return float(WAIT_INC * score[sel].sum() / steps[sel].sum())


# ------------------------------------------------------------------------------------------------
# running
# ------------------------------------------------------------------------------------------------

def trainer_cmd():
    """Command that trains with RL_CONFIG (HPO_TRAINER overrides it, e.g. for tests)."""
    if os.environ.get("HPO_TRAINER"):
        return os.environ["HPO_TRAINER"].split()
    return [os.environ.get("PYTHON", sys.executable), str(EXAMPLES / "rl" / "run_headless.py")]


class Job:
    def __init__(self, key, run_dir, cfg, budget, gates, meta):
        self.key, self.dir, self.cfg, self.budget, self.gates, self.meta = key, run_dir, cfg, budget, gates, meta
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(cfg, indent=1))
        self.csv = self.dir / "outputs" / f"{cfg['csv_prefix']}({cfg['repetition']}).csv"
        if self.csv.exists():
            self.csv.unlink()
        link_build_cache(self.dir, cfg)
        env = dict(os.environ, RL_CONFIG=str(self.dir / "config.json"), MPLBACKEND="Agg", BUILD_JOBS=BUILD_JOBS)
        self.log = open(self.dir / "log.txt", "w")
        self.t0 = time.time()
        # own process group (stopped as a whole) and SIGTERM to the run if the sweep itself dies
        self.proc = subprocess.Popen(trainer_cmd(), cwd=self.dir, env=env, stdout=self.log, stderr=subprocess.STDOUT,
                                     start_new_session=True, preexec_fn=_die_with_parent)
        RUNNING.add(self.proc)
        self.status = None

    def check(self):
        """None while running; else 'ok' | 'failed' | 'gated: ...' | 'timeout'."""
        data = read_csv(self.csv)
        if data is not None and self.status is None:
            score, steps, hz = data
            t = steps.sum()
            if not np.all(np.isfinite(score)):
                self.status = "gated: non-finite reward"
            elif self.gates.get("max_hz") and t > self.gates.get("hz_after", 0.2) * self.budget \
                    and hz[-1] > self.gates["max_hz"]:
                self.status = f"gated: {hz[-1]:.0f} Hz > {self.gates['max_hz']}"
            elif self.gates.get("min_hz") is not None and t > self.gates.get("hz_after", 0.2) * self.budget \
                    and hz[-1] < self.gates["min_hz"]:
                self.status = f"gated: {hz[-1]:.1f} Hz < {self.gates['min_hz']}"
        if self.status is None and self.gates.get("timeout_s") and time.time() - self.t0 > self.gates["timeout_s"]:
            self.status = "timeout"
        if self.status is not None and self.proc.poll() is None:
            stop(self.proc)
        rc = self.proc.poll()
        if rc is None:
            return None
        RUNNING.discard(self.proc)
        self.log.close()
        if self.status is None:
            self.status = "ok" if rc == 0 else f"failed (exit {rc})"
        return self.status

    def result(self, frac):
        data = read_csv(self.csv)
        timesteps = float(data[1].sum()) if data is not None else 0.0
        score = float("-inf")
        if self.status == "ok" and data is not None:
            # the run exits normally only after max_timesteps; the CSV's ep_steps add up to a few % less than
            # the simulation's timesteps, so the window is placed on the CSV's own timeline
            score = window_rate(data[0], data[1], timesteps, frac)
            if SCORE["mode"] in ("arm_cos", "arm_progress"):
                score = arm_cos(self.csv.with_name(self.csv.stem + "_moves.csv"), frac,
                                progress=SCORE["mode"] == "arm_progress")
            elif SCORE["mode"] == "delay_curriculum":
                parts = delay_curriculum_score(self.dir / "log.txt", data[0], self.cfg)
                score = parts.pop("score")
                self.meta = {**self.meta, **parts}
            elif SCORE["mode"] == "arm_device":
                parts = arm_device_score(self.csv.with_name(self.csv.stem + "_arm.csv"), data[2] / 1000.0, frac)
                score = parts.pop("score")
                self.meta = {**self.meta, **parts}
            score = score if np.isfinite(score) else float("-inf")
            if self.cfg.get("switch"):
                # snake_switch: the score is the number of task switches reached; the reward rate at the end
                # (|rate| < 1) only breaks ties
                sw = self.csv.with_name(self.csv.stem + "_switches.csv")
                n = max(sum(1 for _ in open(sw)) - 1, 0) if sw.exists() else 0
                score = n + 1e-3 * (score if np.isfinite(score) else -1.0)
        hz = float(data[2][-1]) if data is not None and len(data[2]) else float("nan")
        return {**self.meta, "key": self.key, "score": score, "status": self.status, "timesteps": timesteps,
                "final_hz": hz, "wall_s": round(time.time() - self.t0, 1)}


RUNNING = set()
SCORE = {"mode": "reward"}          # set per study by run_study / evaluate ("reward" | "arm_cos" | "arm_progress")


ARM_DEVICE_FREQ_REF = 0.015     # spikes per step (15 Hz): no penalty at or below it


def arm_device_score(arm_path, freq, frac):
    """The device arm (rl/envs/arm_gpu.py, its per-segment _arm.csv), over the last `frac` of the segments: the
    curriculum level first, then reaches, and low firing rates: score = 10 level + reaches / 12 - 0.5 log2(f / f_ref)
    for f above f_ref (15 Hz), f the network's hidden firing rate per step from the main CSV. A level difference of
    0.1 outweighs the whole reach range (0-12 per segment); each doubling of the rate above 15 Hz costs 0.5 (half the
    reach range, 0.05 level)."""
    try:
        a = np.atleast_1d(np.genfromtxt(arm_path, delimiter=",", names=True))
    except (OSError, ValueError, StopIteration):
        return {"score": float("nan")}
    if a.size == 0 or a.dtype.names is None or "level" not in a.dtype.names:
        return {"score": float("nan")}
    k = max(1, int(round(len(a) * frac)))
    level, reaches = float(np.mean(a["level"][-k:])), float(np.mean(a["reaches"][-k:]))
    f = float(np.mean(np.asarray(freq)[-k:])) if len(freq) else float("nan")
    pen = 0.5 * max(0.0, math.log2(f / ARM_DEVICE_FREQ_REF)) if np.isfinite(f) and f > 0 else 0.0
    return {"score": 10.0 * level + reaches / 12.0 - pen, "level": round(level, 4), "reaches": round(reaches, 3),
            "freq": round(f, 5), "freq_penalty": round(pen, 3)}


def arm_cos(moves_path, frac, progress=False):
    """Mean cosine (hand movement vs target direction) of the move log over its last `frac` of timesteps; with
    progress, the mean progress toward the target per window instead (the hand's displacement x that cosine:
    direction and speed, so a slow arm that only points at the target does not score as one that gets there)."""
    try:
        a = np.genfromtxt(moves_path, delimiter=",", names=True)
    except (OSError, ValueError, StopIteration):
        return float("nan")
    if a.size == 0 or a.dtype.names is None or "cos" not in a.dtype.names:
        return float("nan")
    a = np.atleast_1d(a)
    t = a["timestep"]
    sel = (t > t.max() * (1 - frac)) & np.isfinite(a["cos"])
    if not sel.any():
        return float("nan")
    return float((a["cos"][sel] * a["speed"][sel]).mean() if progress else a["cos"][sel].mean())


def _die_with_parent():
    """In the child: receive SIGTERM when the sweep process dies (Linux), so no run is left orphaned."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)    # PR_SET_PDEATHSIG
    except OSError:
        pass


def stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


@atexit.register
def _stop_all():
    for p in list(RUNNING):
        if p.poll() is None:
            stop(p)


def _on_signal(signum, frame):
    raise SystemExit(f"stopped by signal {signum}")    # runs atexit -> stops the runs


def code_key(cfg):
    """Configs that differ only in run-time keys generate the same GeNN code and can share a build."""
    code = {k: v for k, v in cfg.items() if k not in RUNTIME_KEYS}
    return hashlib.sha1(json.dumps(code, sort_keys=True).encode()).hexdigest()[:16]


def link_build_cache(run_dir, cfg):
    """Point the run's GeNN build folder at a shared cache entry. A configuration promoted to the next rung
    (same seed) or re-evaluated then reuses its build instead of compiling again. Concurrent runs never share
    an entry: within a rung every run differs in configuration or seed."""
    cache = run_dir.parents[2] / "_build" / code_key(cfg) if run_dir.parent.name == "runs" else None
    if cache is None:
        return
    cache.mkdir(parents=True, exist_ok=True)
    link = run_dir / code_dir(cfg)
    if link.is_symlink() or link.exists():
        return
    link.symlink_to(cache, target_is_directory=True)


def lock_root(root):
    """Only one sweep per studies folder (runs are meant to go one at a time)."""
    f = open(root / ".lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another sweep is running on {root} (lock {root / '.lock'})")
    return f


def run_jobs(specs, jobs, results_path, frac):
    """specs: list of (key, run_dir, cfg, budget, gates, meta). Runs `jobs` at a time; appends results."""
    pending, running = list(specs), []
    while pending or running:
        while pending and len(running) < jobs:
            running.append(Job(*pending.pop(0)))
            print(f"  start {running[-1].key}", flush=True)
        time.sleep(POLL_S)
        for j in list(running):
            try:
                finished = j.check() is not None
            except (IndexError, ValueError):     # the trainer is still writing its CSV: read it again next poll
                finished = False
            if finished:
                running.remove(j)
                r = j.result(frac)
                with open(results_path, "a") as f:
                    f.write(json.dumps(r) + "\n")
                print(f"  done  {r['key']}: {r['status']}, score {r['score']:+.4f}, {r['wall_s'] / 60:.0f} min",
                      flush=True)


def load_results(path):
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


def rung_scores(results, rung):
    """{config index: mean score over its seeds} for completed configs at a rung."""
    by = {}
    for r in results.values():
        if r["rung"] == rung:
            by.setdefault(r["config"], []).append(r["score"])
    return {c: (float(np.mean(v)) if all(np.isfinite(v)) else float("-inf")) for c, v in by.items()}


def n_keep(s, rung, alive):
    """Configurations promoted to `rung` (>= 1): s["keep"] is a fraction for every rung, or a list per promotion
    whose entries are fractions (< 1) or counts (>= 1)."""
    k = s["keep"][rung - 1] if isinstance(s["keep"], (list, tuple)) else s["keep"]
    return max(1, min(alive, int(k) if k >= 1 else math.ceil(alive * k)))


def plan_study(name):
    s = study(name)
    configs = [s["n"]]
    for r in range(1, len(s["rungs"])):
        configs.append(n_keep(s, r, configs[-1]))
    runs = [c * k for c, k in zip(configs, s["seeds"])]
    return configs, runs, sum(r * b for r, b in zip(runs, s["rungs"]))


def run_study(name, root, jobs, retry_failed=False):
    s = study(name)
    SCORE["mode"] = s.get("score", "reward")
    sdir = root / name
    sdir.mkdir(parents=True, exist_ok=True)
    base = base_config(name, root)
    if s.get("grid"):
        points = grid_points(s["space"])
    elif s.get("sampler") == "mutate":         # mutants of a parent (e.g. another task's winner)
        points = sample_mutate(s["space"], s["mutate"], parent_point(s, root), s["n"], s.get("sobol_seed", 0))
    else:
        points = sample(s["space"], s["n"], s.get("sobol_seed", 0))
    (sdir / "points.json").write_text(json.dumps({"base": base, "points": points}, indent=1))
    res_path = sdir / "results.jsonl"
    alive = list(range(len(points)))
    for rung, (budget, n_seeds) in enumerate(zip(s["rungs"], s["seeds"])):
        results = load_results(res_path)
        if rung > 0:
            prev = rung_scores(results, rung - 1)
            k = n_keep(s, rung, len(alive))
            alive = sorted(alive, key=lambda c: -prev.get(c, float("-inf")))[:k]
        specs = []
        for c in alive:
            for seed in range(n_seeds):
                key = f"r{rung}_c{c:02d}_s{seed}"
                done = results.get(key)
                if done and (done["status"] == "ok" or not retry_failed or done["status"].startswith("gated")):
                    continue
                prev_key = f"r{rung - 1}_c{c:02d}_s{seed}"
                if rung > 0 and s["rungs"][rung - 1] == budget and prev_key in results:
                    # the same run at the same length already exists (the previous rung): count it for this rung too
                    rec = {**results[prev_key], "key": key, "rung": rung, "reused": prev_key}
                    with open(res_path, "a") as f_:
                        f_.write(json.dumps(rec) + "\n")
                    continue
                cfg = run_config(base, points[c], seed, budget, key)
                meta = {"study": name, "rung": rung, "config": c, "seed": seed, "point": points[c]}
                specs.append((key, sdir / "runs" / key, cfg, budget, s.get("gates", {}), meta))
        print(f"[{name}] rung {rung}: {len(alive)} configs x {n_seeds} seeds x {budget:.3g} timesteps "
              f"({len(specs)} runs to do)", flush=True)
        run_jobs(specs, jobs, res_path, s["window"])
    final = rung_scores(load_results(res_path), len(s["rungs"]) - 1)
    best = max(alive, key=lambda c: final.get(c, float("-inf")))
    cfg = apply_point(copy.deepcopy(base), points[best])
    cfg["_meta"] = {"study": name, "config": best, "point": points[best], "final_rung_score": final.get(best),
                    "rungs": s["rungs"], "seeds": s["seeds"]}
    (sdir / "best.json").write_text(json.dumps(cfg, indent=1))
    print(f"[{name}] best: config {best} {points[best] or '(base)'} -> {sdir / 'best.json'}")
    report(name, root)


def report(name, root):
    s = study(name)
    results = load_results(root / name / "results.jsonl")
    if not results:
        print(f"[{name}] no results yet"); return
    points = json.loads((root / name / "points.json").read_text())["points"]
    keys = list(s["space"])
    what = {"arm_device": "10 level + reaches / 12 - rate penalty"}.get(s.get("score"), "reward per env step")
    print(f"\n[{name}] score = {what}, last {s['window']:.2g} of each run; mean over seeds")
    print("  config  " + "  ".join(f"{k.split('.')[-1]:>14s}" for k in keys) + "".join(
        f"  {'rung ' + str(r) + ' (' + format(b, '.2g') + ')':>18s}" for r, b in enumerate(s["rungs"])))
    per_rung = [rung_scores(results, r) for r in range(len(s["rungs"]))]
    order = sorted({r["config"] for r in results.values()},
                   key=lambda c: tuple(-per_rung[r].get(c, float("-inf")) for r in reversed(range(len(s["rungs"])))))
    for c in order:
        p = points[c] or {}
        show = lambda v: v.get("_meta", {}).get("variant", "variant") if isinstance(v, dict) else v
        cells = "  ".join(f"{show(p[k]) if k in p else '(base)':>14}" for k in keys)
        sc = "".join(f"  {per_rung[r][c]:>18.4f}" if c in per_rung[r] else f"  {'':>18s}" for r in range(len(s["rungs"])))
        print(f"  {c:>6d}  {cells}{sc}")
    bad = [r for r in results.values() if r["status"] != "ok"]
    if bad:
        print(f"  not ok: " + ", ".join(f"{r['key']} ({r['status']})" for r in bad))


def peek(name, root, block=2e5):
    """Progress of every run of a study, finished or not, from the CSVs written so far."""
    runs = sorted((root / name / "runs").glob("*/config.json"))
    if not runs:
        print(f"[{name}] no runs yet"); return
    for cfg_path in runs:
        cfg = json.loads(cfg_path.read_text())
        d = read_csv(cfg_path.parent / "outputs" / f"{cfg['csv_prefix']}({cfg['repetition']}).csv")
        label = cfg.get("_meta", {}).get("variant", cfg_path.parent.name)
        if d is None or len(np.atleast_1d(d[1])) < 2:
            print(f"  {cfg_path.parent.name:14s} {label:28s} no episodes yet"); continue
        score, steps, hz = (np.atleast_1d(x) for x in d)
        t = np.cumsum(steps)
        blocks = [window_rate(score, steps, (i + 1) * block, 1.0 / (i + 1)) for i in range(int(t[-1] // block))]
        sw = cfg_path.parent / "outputs" / f"{cfg['csv_prefix']}({cfg['repetition']})_switches.csv"
        n_sw = max(sum(1 for _ in open(sw)) - 1, 0) if sw.exists() else None
        print(f"  {cfg_path.parent.name:14s} {label:28s} {t[-1] / 1e6:5.2f}M ts {hz[-1]:5.0f} Hz"
              + (f" {n_sw} switches" if n_sw is not None else "")
              + " | per " + format(block, ".2g") + ": " + " ".join(f"{b:+.3f}" for b in blocks[-8:]))


def evaluate(name, root, seeds, jobs, budget):
    best = root / name / "best.json"
    if not best.exists():
        raise SystemExit(f"{best} not found: run the study first")
    SCORE["mode"] = study(name).get("score", "reward")
    cfg0 = json.loads(best.read_text())
    edir = root / name / "eval"
    res_path = edir / "results.jsonl"
    done = load_results(res_path)
    specs = []
    for seed in seeds:
        key = f"eval_s{seed}"
        if key in done and done[key]["status"] == "ok":
            continue
        cfg = {**cfg0, "seed": seed, "max_timesteps": budget, "min_episodes": 0, "csv_prefix": f"{name}_eval",
               "repetition": seed, "trace_log": True}
        specs.append((key, edir / key, cfg, budget, {}, {"study": name, "rung": -1, "config": -1, "seed": seed}))
    run_jobs(specs, jobs, res_path, study(name)["window"])
    for r in load_results(res_path).values():
        print(f"  {r['key']}: {r['status']}, score {r['score']:+.4f}")


# ------------------------------------------------------------------------------------------------
# calibration and proxy check
# ------------------------------------------------------------------------------------------------

def calibrate(root, timesteps, jobs):
    """Runs `jobs` copies of the default proposed config at once and reports timesteps per second per run."""
    cdir = root / "_calibrate"
    specs = [(f"cal_{i}", cdir / f"cal_{i}", run_config({"hidden_rule": "proposed"}, None, i, timesteps, f"cal_{i}"),
              timesteps, {}, {"study": "_calibrate", "rung": 0, "config": 0, "seed": i}) for i in range(jobs)]
    res_path = cdir / "results.jsonl"
    if res_path.exists():
        res_path.unlink()
    run_jobs(specs, jobs, res_path, 1 / 3)
    rs = list(load_results(res_path).values())
    ok = [r for r in rs if r["status"] == "ok"]
    if not ok:
        raise SystemExit("calibration failed: see " + str(cdir))
    # wall time includes code generation and compilation (~once per run); report it separately
    tps = float(np.mean([r["timesteps"] / r["wall_s"] for r in ok]))
    (root / "throughput.json").write_text(json.dumps({"timesteps_per_s_per_run": tps, "jobs": jobs}))
    print(f"{tps:.0f} timesteps/s per run with {jobs} concurrent run(s) "
          f"(a 30M-timestep run: {30e6 / tps / 3600:.1f} h); saved to {root / 'throughput.json'}")


def proxy(csvs, budgets, final, frac):
    """Spearman rank correlation, across finished runs, between the score at each short budget and at `final`."""
    from scipy.stats import spearmanr
    rows = []
    for p in csvs:
        d = read_csv(p)
        if d is None or d[1].sum() < final * 0.95:
            print(f"  skip {p} (shorter than {final:.3g} timesteps)"); continue
        rows.append([window_rate(d[0], d[1], b, frac) for b in budgets] + [window_rate(d[0], d[1], final, frac)])
    rows = np.array(rows)
    if len(rows) < 5:
        raise SystemExit(f"need at least 5 finished runs, have {len(rows)}")
    print(f"{len(rows)} runs; score = reward per env step over the last {frac:.2g} of the budget")
    print(f"  {'budget':>10s}  {'Spearman vs ' + format(final, '.3g'):>18s}  {'top-1/3 kept the best?':>24s}")
    best = np.argmax(rows[:, -1])
    for i, b in enumerate(budgets):
        rho = spearmanr(rows[:, i], rows[:, -1]).correlation
        k = math.ceil(len(rows) / 3)
        kept = best in np.argsort(-rows[:, i])[:k]
        print(f"  {b:>10.3g}  {rho:>18.2f}  {str(kept):>24s}")


# ------------------------------------------------------------------------------------------------

def parse_seeds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=HERE / "studies", help="where studies are stored")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan"); p.add_argument("studies", nargs="*")
    p.add_argument("--throughput", type=float, help="timesteps/s per run (default: from calibrate)")
    p.add_argument("--jobs", type=int, default=None)
    p = sub.add_parser("calibrate"); p.add_argument("--timesteps", type=float, default=3e5)
    p.add_argument("--jobs", type=int, default=1)
    p = sub.add_parser("proxy"); p.add_argument("csvs", nargs="+")
    p.add_argument("--budgets", default="1e6,3e6,9e6"); p.add_argument("--final", type=float, default=30e6)
    p.add_argument("--window", type=float, default=1 / 3)
    p = sub.add_parser("run"); p.add_argument("studies", nargs="+"); p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--retry-failed", action="store_true")
    p = sub.add_parser("report"); p.add_argument("studies", nargs="+")
    p = sub.add_parser("peek"); p.add_argument("studies", nargs="+"); p.add_argument("--block", type=float, default=2e5)
    p = sub.add_parser("evaluate"); p.add_argument("study"); p.add_argument("--seeds", default="100-104")
    p.add_argument("--jobs", type=int, default=1); p.add_argument("--timesteps", type=float, default=30e6)
    a = ap.parse_args(argv)
    a.root.mkdir(parents=True, exist_ok=True)
    if a.cmd in ("run", "evaluate", "calibrate"):
        _lock = lock_root(a.root)  # noqa: F841  (held until exit)
        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGHUP, _on_signal)

    if a.cmd == "plan":
        cal = a.root / "throughput.json"
        tp = a.throughput or (json.loads(cal.read_text())["timesteps_per_s_per_run"] if cal.exists() else None)
        jobs = a.jobs or (json.loads(cal.read_text())["jobs"] if cal.exists() else 1)
        total = 0
        print(f"  {'study':34s} {'configs per rung':>18s} {'runs':>12s} {'timesteps':>10s}" + ("  hours" if tp else ""))
        for name in a.studies or STUDIES:
            configs, runs, ts = plan_study(name)
            total += ts
            h = f"  {ts / tp / jobs / 3600:5.1f}" if tp else ""
            print(f"  {name:34s} {'/'.join(map(str, configs)):>18s} {'/'.join(map(str, runs)):>12s} {ts / 1e6:9.0f}M{h}")
        h = f", {total / tp / jobs / 3600:.1f} h with {jobs} job(s) at {tp:.0f} timesteps/s each" if tp else \
            " (run `calibrate` or pass --throughput for hours)"
        print(f"  total {total / 1e6:.0f}M timesteps = {total / 30e6:.1f} full-length runs{h}")
    elif a.cmd == "calibrate":
        calibrate(a.root, a.timesteps, a.jobs)
    elif a.cmd == "proxy":
        proxy(a.csvs, [float(b) for b in a.budgets.split(",")], a.final, a.window)
    elif a.cmd == "run":
        for name in a.studies:
            run_study(name, a.root, a.jobs, a.retry_failed)
    elif a.cmd == "report":
        for name in a.studies:
            report(name, a.root)
    elif a.cmd == "peek":
        for name in a.studies:
            peek(name, a.root, a.block)
    elif a.cmd == "evaluate":
        evaluate(a.study, a.root, parse_seeds(a.seeds), a.jobs, a.timesteps)


if __name__ == "__main__":
    main()
