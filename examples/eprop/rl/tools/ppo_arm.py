"""PPO baseline on the CPU arm (rl/envs/arm.py): how hard is a given arm task for a conventional deep RL agent?

Runs Stable-Baselines3 PPO (MLP policy on the flattened 3-channel hand-view image, Gaussian actions = the two joint
velocities in [-1, 1]) on ArmEnv with the arm settings of an RL config (its "arm" block, same curriculum, time limits
and latency), optionally overridden. Each ArmEnv logging segment (segment_steps) is one truncated episode; the arm
carries on across segments, as in the spiking runs. Logs one CSV row per finished segment: total env steps, env id,
curriculum level, reaches, timeouts, mean |action| (speed proxy).

Needs torch + stable-baselines3 + gymnasium (the `ppo` conda env, not srnn):
    /home/nordest/anaconda3/envs/ppo/bin/python rl/tools/ppo_arm.py --config <run>/config.json \
        --set dwell_steps=10 --set trail_decay=0.99 --steps 1e7 --out outputs/ppo_arm/dwell10.csv
"""
import argparse
import csv
import importlib.util
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("arm_env", os.path.join(_HERE, "..", "envs", "arm.py"))
_arm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_arm)      # the env file alone (the rl package pulls in GeNN / cv2)

import gymnasium as gym
from gymnasium import spaces


def arm_kwargs(cfg, overrides):
    a = {k: v for k, v in dict(cfg["arm"]).items()
         if k not in ("device", "frame_every", "latency_per_layer", "record_every", "record_dir")}
    lpl = cfg["arm"].get("latency_per_layer")
    if lpl is not None:      # the spiking network's latency room, so time limits match
        a["latency_steps"] = float(lpl) * int(cfg.get("ei_layers", 1))
    for k, v in overrides.items():
        cur = a
        *path, last = k.split(".")
        for p in path:
            cur = cur.setdefault(p, {})
        cur[last] = v
    return a


class ArmGym(gym.Env):
    def __init__(self, kwargs, shape, seed):
        super().__init__()
        self.env = _arm.ArmEnv(30, shape, **{**kwargs, "seed": seed})
        self.observation_space = spaces.Box(0.0, 1.0, (int(np.prod(shape)),), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self._abs, self._n = 0.0, 0

    def reset(self, seed=None, options=None):
        obs = self.env.reset()
        self._abs, self._n, self._r0, self._t0 = 0.0, 0, self.env.reaches, self.env.timeouts
        return np.asarray(obs, np.float32).ravel(), {}

    def step(self, action):
        a = np.clip(action, -1.0, 1.0)
        self._abs += float(np.abs(a).mean()); self._n += 1
        obs, r, done = self.env.step(a)
        info = {}
        if done:
            info["segment"] = {"level": self.env.level, "reaches": self.env.reaches - self._r0,
                               "timeouts": self.env.timeouts - self._t0, "speed": self._abs / max(self._n, 1)}
        return np.asarray(obs, np.float32).ravel(), float(r), False, bool(done), info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="an RL config json with an 'arm' block")
    ap.add_argument("--set", action="append", default=[], help="arm override key=value (json value), dotted keys ok")
    ap.add_argument("--steps", type=float, default=1e7, help="total env steps (all envs)")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--shape", default="20,20,3")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv
    torch.set_num_threads(2)

    cfg = json.load(open(args.config))
    over = {}
    for s in args.set:
        k, v = s.split("=", 1)
        over[k] = json.loads(v)
    kw = arm_kwargs(cfg, over)
    shape = tuple(int(x) for x in args.shape.split(","))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    json.dump({"arm": kw, "args": vars(args)}, open(args.out + ".json", "w"), indent=2)
    print("arm settings:", json.dumps(kw), flush=True)

    venv = SubprocVecEnv([(lambda i=i: ArmGym(kw, shape, args.seed * 1000 + i)) for i in range(args.envs)])

    class Log(BaseCallback):
        def __init__(self):
            super().__init__()
            self.f = open(args.out, "w", newline="")
            self.w = csv.writer(self.f)
            self.w.writerow(["steps", "env", "level", "reaches", "timeouts", "speed"])
            self.k = 0

        def _on_step(self):
            for i, info in enumerate(self.locals["infos"]):
                s = info.get("segment")
                if s is not None:
                    self.w.writerow([self.num_timesteps, i, f"{s['level']:.4f}", s["reaches"], s["timeouts"],
                                     f"{s['speed']:.3f}"])
                    self.k += 1
                    if self.k % (4 * args.envs) == 0:
                        self.f.flush()
                        print(f"{self.num_timesteps:>10d} steps  env {i}  level {s['level']:.3f}  reaches "
                              f"{s['reaches']}  timeouts {s['timeouts']}  speed {s['speed']:.3f}", flush=True)
            return True

    model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=512, n_epochs=5, gamma=args.gamma, gae_lambda=0.95,
                learning_rate=3e-4, ent_coef=0.0, clip_range=0.2, policy_kwargs={"net_arch": [256, 256]},
                seed=args.seed, verbose=0, device="cpu")
    model.learn(total_timesteps=int(args.steps), callback=Log())
    model.save(args.out + ".model")


if __name__ == "__main__":
    sys.exit(main())
