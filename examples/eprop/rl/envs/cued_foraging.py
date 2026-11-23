"""CuedForagingEnv: two apple types, a cue says which one is good."""
import numpy as np

class CuedForagingEnv:
    """Cued foraging: two apples on the board, type A and type B, each drawn in its own input channel (channels 2 and
    3 of a 4-channel observation; 0 and 1 as in Snake). A cue says which type is good; it is re-drawn at random at
    every spawn and exposed as `cue` (0: A is good, 1: B is good) for the training script to feed to the network's
    cue population. Eating the good apple works as in Snake (+1, the snake grows); eating the bad one gives
    `bad_reward` and no growth. Either way both apples respawn with a new cue. The value of heading for an apple is
    cue x type, a contextual XOR that a linear readout of the frame and the cue cannot represent.

    Apples never spawn on a cell next to the head, so no move can be forced onto one. From a snake length (cells,
    head included) of `max_bad_length` on, only the good apple spawns. Starvation (no good apple for size^2 moves)
    is the wrapped Snake's rule; a bad apple does not reset it. fixed_cue=0 or 1 keeps the cue constant (always the same
    type good): the control in which no conjunction with the cue is needed."""

    def __init__(self, env, bad_reward=-1.0, max_bad_length=10, seed=None, fixed_cue=None):
        self.env, self.bad_reward, self.max_bad_length = env, float(bad_reward), int(max_bad_length)
        self.fixed_cue = None if fixed_cue is None else int(fixed_cue)
        self.rng = np.random.default_rng(seed)
        self.cue, self.bad, self._good = 0, None, None

    def __getattr__(self, name):
        return getattr(self.env, name)

    def __setattr__(self, name, value):
        if name in ("wait_count",):
            setattr(self.env, name, value)
        else:
            object.__setattr__(self, name, value)

    def _spawn(self):
        snake, size = self.env.snake, self.env.size
        hy, hx = snake[0]
        near = {(hy + dy, hx + dx) for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0))}
        free = [(i, j) for i in range(size) for j in range(size) if (i, j) not in snake]
        safe = [c for c in free if c not in near] or free
        if not safe:                                       # the board is full
            self.env.apples, self.bad, self._good = [], None, None
            return
        self._good = safe.pop(int(self.rng.integers(len(safe))))
        self.env.apples = [self._good]
        self.bad = (safe[int(self.rng.integers(len(safe)))]
                    if len(snake) < self.max_bad_length and safe else None)
        self.cue = int(self.rng.integers(2)) if self.fixed_cue is None else self.fixed_cue

    def reset(self):
        self.env.reset()
        self._spawn()
        return self.get_local_img_observation()

    def step(self, action):
        moving = self.env.wait_count == 0
        _, reward, done = self.env.step(action)
        if moving and not done:
            if self.bad is not None and self.env.snake[0] == self.bad:
                reward += self.bad_reward
                self._spawn()
            elif list(self.env.apples) != ([self._good] if self._good is not None else []):
                self._spawn()                              # the good apple was eaten (Snake respawned its own)
        return self.get_local_img_observation(), reward, done

    def get_local_img_observation(self):
        good = list(self.env.apples)
        try:
            g = self.env.get_local_img_observation()
            self.env.apples = [self.bad] if self.bad is not None else []
            b = self.env.get_local_img_observation()
        finally:
            self.env.apples = good
        a_map, b_map = (g[..., 2], b[..., 2]) if self.cue == 0 else (b[..., 2], g[..., 2])
        return np.stack([g[..., 0], g[..., 1], a_map, b_map], axis=-1).astype(np.float32)

    def img(self, scale=10):
        """The board with both apples (the good one in Snake's apple colour, red; the bad one blue)."""
        board = self.env.img(scale=scale)
        if self.bad is not None:
            y, x = self.bad
            board[y * scale:(y + 1) * scale, x * scale:(x + 1) * scale] = (255, 0, 0)       # BGR: blue
        return board
