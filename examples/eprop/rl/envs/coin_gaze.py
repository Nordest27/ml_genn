"""CoinGazeEnv: the arm collecting coins."""
import os

import numpy as np

class CoinGazeEnv:
    """Embodied coin collection in the dark, with a player light and a movable gaze light. A point body moves on a
    bounded square world ([-`world`, `world`]^2, clipped at the walls); `n_coins` coins lie at random places;
    touching one (within `coin_radius`) gives `coin_reward` and it reappears at a random place.
    The agent sees a frame centred on its body (never rotated), spanning +-(`reach` + the starting light radius)
    world units, in which only lit places show anything: the player light, a disc of radius `light` around the body,
    and the gaze light, a disc of the same radius around the gaze point. The gaze is a joystick: the gaze command
    sets the gaze point's offset from the body, offset -> `reach` x command per axis (smoothed: each step it moves
    `gaze_smooth` of the way there), so releasing it brings the gaze back onto the body; the reach never changes.
    Every step the action is 4 velocities in [-1, 1]: the body's x, y (`body_speed` per step) and the gaze's x, y.
    `render` "image" (default, a picture as in Snake): channel 0 the body (a square of half-size `blob` cells at the
    centre), channel 1 the lit coins (squares), channel 2 the lit floor (lit and inside the world: the discs show
    where the agent looks, and the floor ends at the walls); "bumps": the same as Gaussian bumps of `sigma` cells
    (channel 0 also a bump of `gaze_amp` at the gaze point).
    `curriculum`: None or {"n0": 8, "n1": 2, "light0": 0.3, "light1": 0.1, "mode": "staircase", "step": 0.05,
    "up": 10, "down": 2, "steps": 1e6}: a level in [0, 1] sets the number of coins (round(n0 + level (n1 - n0))) and
    the radius of both lights (light0 + level (light1 - light0)): sparser coins and smaller lights as it rises, the
    gaze's reach unchanged; "staircase": after each segment the level rises by `step` if it collected >= `up` coins
    and falls by `step` if <= `down`; "time": level = steps so far / `steps`.
    `done` only every `segment_steps` steps, for logging (the world carries on), len(snake) - 1 the coins collected
    in the segment. `frame`: the frame's half-width (default reach + the largest light radius; set it to compare a
    no-gaze control, reach 0, at the same scale). Move log: ctype = 8 directions to the nearest coin; good = the body moved within 45 degrees of
    it over the last window; move_info: cos, speed, dist, lit (a coin lit), gaze (offset length), light, level.
    img(): the whole world from above (floor, lit discs, coins, body) next to the agent's view, for replays."""

    n_axes = 4

    def __init__(self, wait_inc, inp_shape, world=1.0, n_coins=8, body_speed=0.02, reach=0.6, light=0.3,
                 gaze_smooth=0.3, coin_radius=0.06, coin_reward=1.0, render="image", blob=1, sigma=1.5, gaze_amp=0.5,
                 segment_steps=3000, noise=0.0, seed=None, task="coins", curriculum=None, frame=None,
                 record_every=0, record_dir=None):                     # recording: not supported (ignored)
        self.wait_inc, self.wait_count = int(wait_inc), int(wait_inc)
        self.inp_shape = tuple(inp_shape)
        self.world, self.n_coins, self.body_speed = float(world), int(n_coins), float(body_speed)
        self.reach, self.light, self.gaze_smooth = float(reach), float(light), float(gaze_smooth)
        self.coin_radius, self.coin_reward = float(coin_radius), float(coin_reward)
        self.render_mode, self.blob, self.sigma, self.gaze_amp = render, int(blob), float(sigma), float(gaze_amp)
        self.segment_steps, self.noise = int(segment_steps), float(noise)
        if render not in ("image", "bumps") or self.n_coins < 1 or self.light <= 0 or self.reach < 0 \
                or not 0 < self.gaze_smooth <= 1:
            raise ValueError("coins: render 'image' | 'bumps', n_coins >= 1, light > 0, reach >= 0, "
                             "0 < gaze_smooth <= 1")
        self.curriculum = None if curriculum is None else {"n0": 8, "n1": 2, "light0": 0.3, "light1": 0.1,
                                                           "mode": "staircase", "step": 0.05, "up": 10, "down": 2,
                                                           "steps": 1e6, **dict(curriculum)}
        c = self.curriculum
        if c is not None and (c["mode"] not in ("staircase", "time") or min(c["n0"], c["n1"]) < 1
                              or min(c["light0"], c["light1"]) <= 0):
            raise ValueError("coins curriculum: mode 'staircase' | 'time', n0, n1 >= 1, light0, light1 > 0")
        self.half = (self.reach + (self.light if c is None else max(c["light0"], c["light1"]))   # the frame
                     if frame is None else float(frame))
        self.rng = np.random.default_rng(seed)
        self.switches, self.level, self.total_steps = 0, 0.0, 0
        self.snake, self.done, self.steps, self.episode = [None], False, 0, -1
        self.body, self.gaze_off = np.zeros(2), np.zeros(2)
        self.coins = None
        self.collected = 0
        self.last_cos, self.last_speed = float("nan"), 0.0
        self._win, self._obs = None, None
        if c is not None:
            self._apply_level()

    # ---- curriculum
    def _apply_level(self):
        c = self.curriculum
        self.light = c["light0"] + self.level * (c["light1"] - c["light0"])
        n = int(round(c["n0"] + self.level * (c["n1"] - c["n0"])))
        self.n_coins = n
        if self.coins is not None and len(self.coins) != n:
            if len(self.coins) > n:
                self.coins = self.coins[self.rng.permutation(len(self.coins))[:n]]
            else:
                self.coins = np.concatenate([self.coins, np.stack([self._spawn() for _ in range(n - len(self.coins))])])

    # ---- state
    def _spawn(self):
        while True:
            c = self.rng.uniform(-self.world, self.world, 2)
            if np.linalg.norm(c - self.body) > 3 * self.coin_radius:
                return c

    @property
    def gaze(self):
        return self.body + self.gaze_off

    def lit(self, p):
        """Lit places: within `light` of the body or of the gaze point (p: (..., 2))."""
        p = np.asarray(p, dtype=np.float64)
        return (np.linalg.norm(p - self.body, axis=-1) <= self.light) | (np.linalg.norm(p - self.gaze, axis=-1) <= self.light)

    def nearest(self):
        d = self.coins - self.body
        return d[int(np.argmin(np.linalg.norm(d, axis=1)))]

    @property
    def offset(self):
        return self.nearest()

    @property
    def ctype(self):
        d = self.nearest()
        return int(np.floor((np.arctan2(d[1], d[0]) + np.pi) / (2 * np.pi) * 8)) % 8

    @property
    def good(self):
        return bool(self.last_cos > np.cos(np.pi / 4))

    def move_info(self):
        dist = float("nan") if self.coins is None else float(np.linalg.norm(self.nearest()))
        seen = 0.0 if self.coins is None else float(self.lit(self.coins).any())
        return {"cos": self.last_cos, "speed": self.last_speed, "dist": dist, "lit": seen,
                "gaze": float(np.linalg.norm(self.gaze_off)), "light": self.light, "level": self.level}

    # ---- view
    def _grid(self):
        """World coordinates of the frame's cell centres, (h, w, 2)."""
        h, w, _ = self.inp_shape
        xs = self.body[0] + ((np.arange(w) + 0.5) / w * 2 - 1) * self.half
        ys = self.body[1] + (1 - (np.arange(h) + 0.5) / h * 2) * self.half
        return np.stack(np.broadcast_arrays(xs[None, :], ys[:, None]), -1)

    def _cell(self, p):
        h, w, _ = self.inp_shape
        u = (np.asarray(p) - self.body) / self.half
        return (int(np.floor((1 - u[1]) / 2 * h)), int(np.floor((u[0] + 1) / 2 * w)))

    def _bump(self, p, amp=1.0):
        h, w, _ = self.inp_shape
        u = (np.asarray(p) - self.body) / self.half
        cx, cy = (u[0] + 1) / 2 * w - 0.5, (1 - u[1]) / 2 * h - 0.5
        return amp * np.exp(-((np.arange(h)[:, None] - cy) ** 2 + (np.arange(w)[None, :] - cx) ** 2)
                            / (2 * self.sigma ** 2))

    def _square(self, img, ch, p):
        h, w, _ = self.inp_shape
        y, x = self._cell(p)
        if 0 <= y < h and 0 <= x < w:
            b = self.blob
            img[max(0, y - b):y + b + 1, max(0, x - b):x + b + 1, ch] = 1.0

    def _render(self):
        h, w, c = self.inp_shape
        img = np.zeros((h, w, c))
        grid = self._grid()
        coins = [p for p in self.coins if self.lit(p)]
        if self.render_mode == "image":
            self._square(img, 0, self.body)
            if c > 1:
                for p in coins:
                    self._square(img, 1, p)
        else:
            img[..., 0] = np.maximum(self._bump(self.body), self._bump(self.gaze, self.gaze_amp))
            if c > 1:
                for p in coins:
                    img[..., 1] = np.maximum(img[..., 1], self._bump(p))
        if c > 2:
            inside = np.all(np.abs(grid) <= self.world, axis=-1)
            img[..., 2] = (self.lit(grid) & inside).astype(float)
        if self.noise > 0:
            img = np.where(self.rng.random(img.shape) < self.noise, 1.0 - img, img)
        self._obs = img

    def reset(self):
        if self.curriculum is not None and self.episode >= 0 and self.curriculum["mode"] == "staircase":
            c, got = self.curriculum, len(self.snake) - 1      # the segment that ended
            if got >= c["up"]:
                self.level = min(1.0, self.level + c["step"])
            elif got <= c["down"]:
                self.level = max(0.0, self.level - c["step"])
            self._apply_level()
        self.snake, self.done, self.steps = [None], False, 0
        self.wait_count = self.wait_inc
        self.episode += 1
        if self.coins is None:                                # the first segment: a new world
            self.body = np.zeros(2); self.gaze_off = np.zeros(2)
            self.coins = np.stack([self._spawn() for _ in range(self.n_coins)])
        self.last_cos, self.last_speed = float("nan"), 0.0
        self._win = (self.body.copy(), self.nearest())
        self._render()
        return self._obs

    def get_local_img_observation(self):
        return self._obs

    def step(self, action):
        if self.done:
            raise Exception("Environment needs reset. Call env.reset().")
        boundary = self.wait_count == 0
        self.wait_count = self.wait_inc if boundary else self.wait_count - 1
        a = np.clip(np.asarray(action, dtype=np.float64).ravel()[:4], -1.0, 1.0)
        self.body = np.clip(self.body + self.body_speed * a[:2], -self.world, self.world)
        self.gaze_off = self.gaze_off + self.gaze_smooth * (self.reach * a[2:] - self.gaze_off)
        self.steps += 1
        self.total_steps += 1
        if self.curriculum is not None and self.curriculum["mode"] == "time" and self.total_steps % 100 == 0:
            lv = min(1.0, self.total_steps / float(self.curriculum["steps"]))
            if lv != self.level:
                self.level = lv; self._apply_level()
        reward = 0.0
        hit = np.linalg.norm(self.coins - self.body, axis=1) < self.coin_radius
        for i in np.flatnonzero(hit):
            reward += self.coin_reward
            self.snake.append(None); self.collected += 1
            self.coins[i] = self._spawn()
        if boundary:
            b0, o0 = self._win
            db = self.body - b0
            nd, no = np.linalg.norm(db), np.linalg.norm(o0)
            self.last_cos = float(db @ o0 / (nd * no)) if nd > 1e-12 and no > 1e-12 else 0.0
            self.last_speed = float(nd)
            self._win = (self.body.copy(), self.nearest())
        if self.steps >= self.segment_steps:
            self.done = True
        self._render()
        return self._obs, reward, self.done

    def world_img(self, size=80):
        """The whole world from above, RGB uint8 (size x size): dark floor, lit discs, coins, body, gaze point."""
        xs = ((np.arange(size) + 0.5) / size * 2 - 1) * self.world
        g = np.stack(np.broadcast_arrays(xs[None, :], xs[::-1][:, None]), -1)
        img = np.full((size, size, 3), 25, np.uint8)
        img[self.lit(g)] = (90, 90, 70)
        def dot(p, col, r):
            m = np.linalg.norm(g - p, axis=-1) <= r
            img[m] = col
        for p in self.coins:
            dot(p, (240, 200, 40) if self.lit(p) else (110, 95, 40), self.coin_radius)
        dot(self.gaze, (200, 200, 255), 0.02)
        dot(self.body, (60, 140, 255), 0.04)
        return img

    def img(self, scale=10):
        view = np.kron((np.clip(self._obs, 0, 1) * 255).astype(np.uint8), np.ones((scale, scale, 1), dtype=np.uint8))
        h = view.shape[0]
        wimg = self.world_img(h)
        return np.concatenate([wimg, np.full((h, 4, 3), 255, np.uint8), view], axis=1)
