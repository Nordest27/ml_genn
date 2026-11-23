"""The RL runner without the visualiser windows. Hyperparameters: RL_CONFIG=config.json (see rl/config.py; the
legacy SNAKE_CONFIG also works). BUILD_JOBS=N limits the parallel compile jobs of the GeNN build (default: all
physical cores)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the rl package
os.environ.setdefault("MPLBACKEND", "Agg")
if os.environ.get("BUILD_JOBS"):
    import pygenn.genn_model
    pygenn.genn_model.cpu_count = lambda logical=False: int(os.environ["BUILD_JOBS"])
from rl import run
try:
    run.train_agent(metrics_q=None, best_run_q=None, random_run_q=None, sigma_q=None,
                    compress_frames=True, compress_quality=80)
finally:
    run.trace_logger.close()
