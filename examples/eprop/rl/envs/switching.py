"""SwitchingEnv: Snake with performance-triggered task switches (channel / action / view mangles)."""
import csv
import os
from collections import deque

import numpy as np

MANGLES = ("channels", "actions", "flip")


class SwitchingEnv:
    def __init__(self, env, criterion=0.08, window=20000, mangles=("channels", "actions"), seed=0,
                 log_path=None, wait_inc=30):
        unknown = set(mangles) - set(MANGLES)
        if unknown:
            raise ValueError(f"unknown mangles {sorted(unknown)}; available: {MANGLES}")
        self.env, self.criterion, self.window, self.mangles = env, criterion, int(window), tuple(mangles)
        self.rng = np.random.default_rng(seed)
        self.n_channels = env.inp_shape[2]
        self.n_actions = 4
        self.chan = np.arange(self.n_channels)
        self.act = np.arange(self.n_actions)
        self.flip = (False, False)
        self.switches = 0
        self.seen = {self._key(self.chan, self.act, self.flip)}   # mappings used so far (never repeated)
        self.moves = 0                     # environment moves (excluding the waiting steps)
        self.moves_at_switch = 0
        self.recent = deque(maxlen=self.window)
        self.recent_sum = 0.0
        self.log_path, self.wait_inc = log_path, wait_inc
        if log_path:
            os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
            with open(log_path, "w", newline="") as f:
                csv.writer(f).writerow(["switch", "moves", "moves_since_last", "channels", "actions", "flip"])

    # ---- delegation: the training loop reads env.wait_count, env.dir_idx, env.img(...), ...
    def __getattr__(self, name):
        return getattr(self.env, name)

    def __setattr__(self, name, value):
        if name in ("wait_count",):
            setattr(self.env, name, value)
        else:
            object.__setattr__(self, name, value)

    def _mangle(self, obs):
        obs = obs[:, :, self.chan]
        if self.flip[0]:
            obs = obs[::-1]
        if self.flip[1]:
            obs = obs[:, ::-1]
        return np.ascontiguousarray(obs)

    def reset(self):
        return self._mangle(self.env.reset())

    def step(self, action):
        moving = self.env.wait_count == 0
        obs, reward, done = self.env.step(int(self.act[action]))
        if moving or done:
            self.moves += 1
            if len(self.recent) == self.window:
                self.recent_sum -= self.recent[0]
            self.recent.append(reward)
            self.recent_sum += reward
            if self.ready():
                self._switch()
        return self._mangle(obs), reward, done

    def env_probs(self, probs):
        """Policy probabilities in the environment's action order (index = real direction), for plots."""
        out = np.zeros_like(np.asarray(probs, dtype=float))
        out[self.act] = probs
        return out

    def agent_view(self):
        """The observation the network receives now (mangled), as a uint8 image."""
        return (np.clip(self._mangle(self.env.get_local_img_observation()), 0, 1) * 255).astype(np.uint8)

    def img(self, scale=10):
        """Frame for the viewers: the real board, what the agent sees, and the current task in a header."""
        import cv2
        board = (self.env.board_img if hasattr(self.env, "board_img") else self.env.img)(scale=scale)
        h = board.shape[0]
        view = cv2.resize(self.agent_view(), (h, h), interpolation=cv2.INTER_NEAREST)
        sep = np.full((h, 4, 3), 255, np.uint8)
        frame = np.concatenate([board, sep, view], axis=1)
        header = np.zeros((34, frame.shape[1], 3), np.uint8)
        flip = "".join(("V" if self.flip[0] else "") + ("H" if self.flip[1] else "")) or "-"
        cv2.putText(header, f"task {self.switches}   board | agent sees", (4, 13), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(header, f"ch {''.join(map(str, self.chan))} act {''.join(map(str, self.act))} flip {flip}",
                    (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 255), 1, cv2.LINE_AA)
        return np.concatenate([header, frame], axis=0)

    def rate(self):
        """Reward per environment move over the window (moves since the last switch only)."""
        return self.recent_sum / max(len(self.recent), 1)

    def ready(self):
        return len(self.recent) == self.window and self.rate() >= self.criterion

    @staticmethod
    def _key(chan, act, flip):
        return (tuple(int(c) for c in chan), tuple(int(a) for a in act), tuple(flip))

    def _draw(self):
        chan = self.rng.permutation(self.n_channels) if "channels" in self.mangles else self.chan
        act = self.rng.permutation(self.n_actions) if "actions" in self.mangles else self.act
        flip = (tuple(bool(x) for x in self.rng.integers(0, 2, 2)) if "flip" in self.mangles else self.flip)
        return chan, act, flip

    def _switch(self):
        """A uniformly random mapping the agent has not seen before (once all are used, any other than the
        current one), so improvements across tasks cannot come from remembering an earlier mapping."""
        for attempt in range(10000):
            chan, act, flip = self._draw()
            key = self._key(chan, act, flip)
            if key not in self.seen or (attempt > 5000 and key != self._key(self.chan, self.act, self.flip)):
                break
        self.chan, self.act, self.flip = np.asarray(chan), np.asarray(act), flip
        self.seen.add(key)
        self.switches += 1
        since = self.moves - self.moves_at_switch
        self.moves_at_switch = self.moves
        self.recent.clear()
        self.recent_sum = 0.0
        print(f"[switch {self.switches}] after {since} moves: channels {self.chan.tolist()}, "
              f"actions {self.act.tolist()}, flip {self.flip}", flush=True)
        if self.log_path:
            with open(self.log_path, "a", newline="") as f:
                csv.writer(f).writerow([self.switches, self.moves, since, " ".join(map(str, self.chan)),
                                        " ".join(map(str, self.act)), "".join("1" if x else "0" for x in self.flip)])
