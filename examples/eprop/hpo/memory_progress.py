"""Live progress of delayed-cue curriculum runs (grow_delay), e.g. the memory_curriculum search.

    python hpo/memory_progress.py                       # hpo/evolve/memory_curriculum/runs
    python hpo/memory_progress.py path/to/runs_dir      # any folder of run dirs (each with log.txt + outputs/*.csv)
    python hpo/memory_progress.py --watch [30]          # live: redraw every 30 s (Ctrl-C to stop)

Per run: env steps, current delay (from the "delay -> N" log lines), the trial at which it reached the maximum delay,
accuracy over the last 500 trials, and the trajectory per 2500 trials."""
import glob
import os
import re
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
watch = None
if "--watch" in args:
    i = args.index("--watch")
    watch = float(args[i + 1]) if i + 1 < len(args) and args[i + 1].replace(".", "").isdigit() else 30.0
    del args[i:i + (2 if i + 1 < len(args) and args[i + 1].replace(".", "").isdigit() else 1)]
root = args[0] if args else os.path.join(HERE, "evolve", "memory_curriculum", "runs")


def show():
  for d in sorted(glob.glob(os.path.join(root, "*"))):
      if not os.path.isdir(d):
          continue
      name = os.path.basename(d)
      csvs = [c for c in glob.glob(os.path.join(d, "outputs", "*.csv")) if c.endswith("(0).csv")]
      log_path = os.path.join(d, "log.txt")
      log = open(log_path, errors="ignore").read() if os.path.exists(log_path) else ""
      if not csvs:
          print(f"{name:12s} {'ERROR' if 'Traceback' in log else 'starting'}")
          continue
      growth = re.findall(r"at trial (\d+): delay -> (\d+)", log)
      delay = int(growth[-1][1]) if growth else 4
      t_max = growth[-1][0] if growth and delay >= 16 else "-"
      df = pd.read_csv(csvs[0])
      acc = (df["score"] / 50 + 1) / 2
      traj = " ".join(f"{acc.iloc[i:i + 50].mean():.2f}" for i in range(0, len(acc), 50))
      status = "ERROR" if "Traceback" in log else ""
      print(f"{name:12s} {df['ep_steps'].sum() / 1e6:4.1f}M  delay {delay:2d}  d16 at {t_max:>6}  "
            f"last500 {acc.iloc[-10:].mean():.2f} {status}| {traj}")


if watch is None:
    show()
else:
    try:
        while True:
            print("\033[H\033[2J", end="")
            print(f"{root}   (refresh every {watch:.0f} s, {time.strftime('%H:%M:%S')})\n")
            show()
            sys.stdout.flush()
            time.sleep(watch)
    except KeyboardInterrupt:
        pass
