"""Run a queue of RL runner experiments one after the other (one GPU job at a time), resumably.

    python run_queue.py run    queue.json          # run every job that is not done (re-reads queue.json between jobs)
    python run_queue.py status queue.json          # table of all jobs: state, time, episodes, last score
    python run_queue.py reset  queue.json NAME     # forget a job's state (it runs again next time)

queue.json: a list of jobs (later edits and appended jobs are picked up between jobs):

    [
      {"name": "deep8_event", "config": "configs/foo.json",          # optional base config (json of hparams)
       "overrides": {"hidden_rule": {"event_driven": 16}},           # optional: merged over the base config
       "seeds": [0, 1, 2],                                           # one job per seed (default [0])
       "min_episodes_out": 100,                                      # optional: done only with >= this many rows
       "env": {"SOME_VAR": "1"}},                                    # optional: extra environment for this job
      {"name": "baseline", "overrides": {"lr": 1e-6}, "seeds": [0, 1]},
      {"name": "depth16", "depth": 16, "move_steps_per_layer": 2.5, "seeds": [0, 1, 2]}
    ]

"depth": L resizes network.layers to L entries (the base config's, or rl/config.py's (with rl/local_config.py)): the last entry (the
output end, no to_next) stays last, the inner entries are truncated or extended by repeating the last inner one;
sets ei_layers; "move_steps_per_layer": k then sets move_steps = max(min_move_steps (30),
k * L), so the decision window grows with the stack.

Each (job, seed) runs rl/run_headless.py (the runner without the viewers) with RL_CONFIG pointing at a generated config in <queue dir>/<queue name>_runs/
(base config + overrides + {"seed": s, "repetition": s, "csv_prefix": name}), so its outputs are
outputs/<name>(<seed>).csv etc. and its log is <runs dir>/<name>(<seed>).log. A job is done when the runner
exits with code 0 AND outputs/<name>(<seed>).csv exists with at least min_episodes_out rows (default 1); failed jobs
are retried up to --retries times. State lives in <runs dir>/state.json, so a crash or a reboot loses at most the
running job: run the same command again to continue. A lock file stops a second scheduler from starting on the same
queue; Ctrl+C stops the running job (by its PID) and exits.
"""
import argparse
import copy
import csv
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent  # examples/eprop/rl
EXAMPLES = HERE.parent                  # examples/eprop (configs/, queues/)
REPO = EXAMPLES.parent.parent
SNAKE = HERE / "run_headless.py"        # the runner without the viewers (no windows, no frame rendering)


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def deep_merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_queue(path):
    jobs = json.loads(Path(path).read_text())
    if not isinstance(jobs, list):
        raise ValueError(f"{path}: the queue must be a JSON list of jobs")
    out = []
    for j in jobs:
        if "name" not in j:
            raise ValueError(f"{path}: every job needs a 'name': {j}")
        for s in j.get("seeds", [0]):
            out.append((j, int(s)))
    names = [f"{j['name']}({s})" for j, s in out]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise ValueError(f"{path}: duplicate job/seed: {sorted(dup)}")
    return out


class State:
    def __init__(self, runs_dir):
        self.path = runs_dir / "state.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, key):
        return self.data.setdefault(key, {"state": "pending", "attempts": 0})

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(self.path)


def output_rows(name, seed):
    p = REPO / "outputs" / f"{name}({seed}).csv"
    if not p.exists():
        return 0, None
    with open(p) as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        return 0, None
    try:
        last = float(rows[-1][1])
    except (ValueError, IndexError):
        last = None
    return len(rows) - 1, last


def _defaults():
    sys.path.insert(0, str(EXAMPLES))
    from rl import config
    return dict(config.DEFAULTS)                # queue jobs do not read rl/local_config.py


def make_config(job, seed, runs_dir, queue_dir):
    cfg = {}
    if job.get("config"):
        p = Path(job["config"])
        p = p if p.is_absolute() else (queue_dir / p if (queue_dir / p).exists() else EXAMPLES / p)
        cfg = json.loads(p.read_text())
    cfg = deep_merge(cfg, job.get("overrides", {}))
    if "depth" in job:                    # resize the layer stack: truncate, or repeat the last layer's entry
        L = int(job["depth"])
        net = copy.deepcopy(cfg.get("network") or _defaults()["network"])
        layers = list(net.get("layers") or [{}])
        # the last layer's entry describes the stack's output end (it has no to_next): keep it last, and fill the
        # added layers with the last inner layer's entry (its to_next is the tuned layer-to-layer projection)
        inner, last = (layers[:-1], layers[-1]) if len(layers) > 1 else (layers, layers[-1])
        inner = (inner + [copy.deepcopy(inner[-1])] * L)[:max(L - 1, 0)]
        net["layers"] = (inner + [copy.deepcopy(last)])[-L:] if L > 1 else [copy.deepcopy(last)]
        cfg["network"], cfg["ei_layers"] = net, L
        if "move_steps_per_layer" in job:  # a spike needs >= 1 step per layer to cross the stack
            cfg["move_steps"] = max(int(job.get("min_move_steps", 30)), int(round(job["move_steps_per_layer"] * L)))
    cfg.update({"seed": seed, "repetition": seed, "csv_prefix": job["name"]})
    cfg["_meta"] = {**(cfg.get("_meta") or {}), "local_config": False}   # independent of rl/local_config.py
    out = runs_dir / f"{job['name']}({seed}).json"
    out.write_text(json.dumps(cfg, indent=1))
    return out


def run_job(job, seed, cfg_path, log_path, env_extra):
    env = {**os.environ, "RL_CONFIG": str(cfg_path), **env_extra}
    with open(log_path, "w") as log:
        log.write(f"# {now()} {job['name']}({seed}) config {cfg_path}\n")
        log.flush()
        proc = subprocess.Popen([sys.executable, str(SNAKE)], cwd=REPO, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return proc.wait(), proc.pid
        except KeyboardInterrupt:
            os.killpg(proc.pid, signal.SIGTERM)          # by PID (its own process group), never by name
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            raise


def cmd_run(args):
    qpath = Path(args.queue).resolve()
    runs_dir = qpath.parent / f"{qpath.stem}_runs"
    runs_dir.mkdir(exist_ok=True)
    lock = runs_dir / "scheduler.lock"
    if lock.exists():
        pid = int(lock.read_text().split()[0])
        try:
            os.kill(pid, 0)
            sys.exit(f"another scheduler (PID {pid}) is running this queue; lock {lock}")
        except ProcessLookupError:
            print(f"removing stale lock of PID {pid}")
    lock.write_text(f"{os.getpid()} {now()}\n")
    state = State(runs_dir)
    try:
        while True:
            jobs = load_queue(qpath)                      # re-read: edits and new jobs are picked up
            todo = None
            for job, seed in jobs:
                st = state.get(f"{job['name']}({seed})")
                if st["state"] == "running":              # a crash left it running: it starts over
                    st["state"] = "failed"
                if st["state"] == "pending" or (st["state"] == "failed" and st["attempts"] <= args.retries):
                    todo = (job, seed)
                    break
            if todo is None:
                print(f"{now()} queue finished")
                break
            job, seed = todo
            key = f"{job['name']}({seed})"
            st = state.get(key)
            cfg = make_config(job, seed, runs_dir, qpath.parent)
            st.update(state="running", attempts=st["attempts"] + 1, started=now(), config=str(cfg))
            state.save()
            print(f"{now()} start {key} (attempt {st['attempts']})", flush=True)
            t0 = time.time()
            code, pid = run_job(job, seed, cfg, runs_dir / f"{key}.log",
                                {**args.env, **{k: str(v) for k, v in job.get("env", {}).items()}})
            rows, last = output_rows(job["name"], seed)
            need = int(job.get("min_episodes_out", 1))
            ok = code == 0 and rows >= need
            st.update(state="done" if ok else "failed", exit_code=code, pid=pid, ended=now(),
                      hours=round((time.time() - t0) / 3600, 3), episodes=rows, last_score=last)
            if not ok:
                st["why"] = f"exit code {code}" if code != 0 else f"{rows} output rows < {need}"
            state.save()
            print(f"{now()} {'done ' if ok else 'FAILED'} {key}: exit {code}, {rows} episodes, "
                  f"{st['hours']} h" + ("" if ok else f" ({st['why']}; log {runs_dir / (key + '.log')})"),
                  flush=True)
    except KeyboardInterrupt:
        print("\ninterrupted: the running job was stopped and will start over next time")
        for st in state.data.values():
            if st.get("state") == "running":
                st["state"] = "pending"
                st["attempts"] -= 1
        state.save()
    finally:
        lock.unlink(missing_ok=True)


def cmd_status(args):
    qpath = Path(args.queue).resolve()
    state = State(qpath.parent / f"{qpath.stem}_runs")
    jobs = load_queue(qpath)
    counts = {}
    print(f"{'job':40s} {'state':8s} {'try':>3s} {'hours':>6s} {'episodes':>8s} {'last':>6s}  ended")
    for job, seed in jobs:
        key = f"{job['name']}({seed})"
        st = state.data.get(key, {"state": "pending", "attempts": 0})
        rows, last = output_rows(job["name"], seed)
        counts[st["state"]] = counts.get(st["state"], 0) + 1
        print(f"{key:40s} {st['state']:8s} {st.get('attempts', 0):3d} {st.get('hours', ''):>6} {rows:8d} "
              f"{'' if last is None else f'{last:6.2f}':>6s}  {st.get('ended', '')}"
              + (f"  [{st['why']}]" if st.get("state") == "failed" and st.get("why") else ""))
    print("  ".join(f"{k}: {v}" for k, v in sorted(counts.items())))


def cmd_reset(args):
    qpath = Path(args.queue).resolve()
    state = State(qpath.parent / f"{qpath.stem}_runs")
    removed = [k for k in list(state.data) if k == args.name or k.startswith(args.name + "(")]
    for k in removed:
        del state.data[k]
    state.save()
    print("reset:", removed or "nothing matched")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("queue")
    r.add_argument("--retries", type=int, default=1, help="extra attempts for a failed job (default 1)")
    r.add_argument("--env", type=lambda s: dict(kv.split("=", 1) for kv in s.split(",")), default={},
                   help="extra environment variables for the runner, e.g. CUDA_VISIBLE_DEVICES=0")
    s = sub.add_parser("status")
    s.add_argument("queue")
    x = sub.add_parser("reset")
    x.add_argument("queue")
    x.add_argument("name", help="job name (all its seeds) or name(seed)")
    args = ap.parse_args()
    {"run": cmd_run, "status": cmd_status, "reset": cmd_reset}[args.cmd](args)


if __name__ == "__main__":
    main()
