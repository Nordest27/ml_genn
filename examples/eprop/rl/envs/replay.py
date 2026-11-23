"""ReplayEnv: replays a recorded agent's states (e.g. to probe an untrained reservoir on them)."""
import numpy as np

class ReplayEnv:
    """Replays a probe recording (ProbeRecorder with its input frames and board state) instead of playing: every move
    the network is given the recorded agent's frame, whatever its own actions, so another network (e.g. the untrained
    reservoir) can be probed on exactly the states a trained agent visited. The board state behind each frame (body,
    apple, heading) is set on the wrapped SnakeEnv for the probe's task variables and the viewers.

    Episodes follow the recording's episode index. A recorded sample is the frame after a move; the first sample of
    each episode is presented at reset (its own move was not recorded), the following ones after each move.
    `exhausted` turns True when the last recorded episode ends (snake.py then stops)."""
    DIRS = ["left", "up", "right", "down"]

    def __init__(self, env, probe, window="last"):
        z = np.load(probe, allow_pickle=False)
        if f"{window}_inp" not in z.files or z[f"{window}_inp"].size == 0:
            raise ValueError(f"replay: {probe} has no input frames for window {window!r}")
        if int(z["board"]) != env.size:
            raise ValueError(f"replay: recorded board {int(z['board'])} != this board {env.size}")
        self.env = env
        self.frames, self.body, self.apple = z[f"{window}_inp"], z[f"{window}_body"], z[f"{window}_apple"]
        self.heading = z[f"{window}_y"][:, 6].astype(int)
        ep = z[f"{window}_extra"][:, 4]
        starts = np.r_[0, np.where(ep[1:] != ep[:-1])[0] + 1]
        self.episodes = list(zip(starts, np.r_[starts[1:], len(ep)]))
        self.shape = env.get_local_img_observation().shape
        if int(np.prod(self.shape)) != self.frames.shape[1]:
            raise ValueError(f"replay: recorded frames have {self.frames.shape[1]} values, this input {self.shape}")
        self.k, self.i, self.end = 0, 0, 0
        self.wait_inc, self.wait_count = env.wait_inc, env.wait_inc
        self.done, self.exhausted = False, False

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _frame(self, i):
        return (self.frames[i].astype(np.float32) / 255.0).reshape(self.shape)

    def _set_state(self, i):
        self.env.snake = [tuple(int(v) for v in b) for b in self.body[i] if b[0] >= 0]
        self.env.apples = [tuple(int(v) for v in self.apple[i])] if self.apple[i][0] >= 0 else []
        self.env.direction = self.DIRS[self.heading[i]]

    def reset(self):
        self.i, self.end = self.episodes[self.k]
        self.k += 1
        self._set_state(self.i)
        self.wait_count, self.done = self.wait_inc, False
        return self._frame(self.i)

    def step(self, action):
        if self.wait_count > 0:
            self.wait_count -= 1
            return self._frame(self.i), 0.0, False
        self.i += 1
        if self.i >= self.end:                  # the recorded episode ended here
            self.done = True
            self.exhausted = self.k >= len(self.episodes)
            return self._frame(self.end - 1), 0.0, True
        self._set_state(self.i)
        self.wait_count = self.wait_inc
        return self._frame(self.i), 0.0, False
