"""ShooterEnv: the arm aiming and shooting."""
import os

import numpy as np

class ShooterEnv:
    """A simple top-down twin-stick shooter. A point body moves on a bounded square world ([-`world`, `world`]^2,
    clipped at the walls); `n_enemies` enemies spawn at least `spawn_dist` away and walk toward the body at
    `enemy_speed` per step. Every step the action is 4 values in [-1, 1]: the body's velocity x, y (`body_speed` per
    step) and the aim x, y: when the aim is pushed past `fire_threshold` (its length) and the cooldown (`cooldown`
    steps) is over, a projectile leaves the body in the aim's direction at `shot_speed` per step and flies until it
    hits an enemy (within `hit_radius`: `kill_reward`, the enemy respawns) or leaves the world. An enemy that reaches
    the body (within `touch_radius`) costs `hit_penalty` and respawns.
    View (a picture, as in Snake), a frame centred on the body (never rotated) spanning +-`frame` world units:
    channel 0 the body (a square of half-size `blob` cells at the centre) and the projectiles (single cells), channel
    1 the enemies (squares), channel 2 the floor (cells inside the world: the walls are where it ends).
    `curriculum`: None or {"e0": 1, "e1": 4, "v0": 0.005, "v1": 0.015, "step": 0.05, "up": 15, "down": 3}: a level in
    [0, 1] sets the number of enemies (round(e0 + level (e1 - e0))) and their speed (v0 + level (v1 - v0)); after
    each segment it rises by `step` if the segment's kills - hits >= `up` and falls by `step` if <= `down`.
    `done` only every `segment_steps` steps (the world carries on), len(snake) - 1 the kills in the segment, `hits`
    the times the body was touched. Move log: ctype = 8 directions to the nearest enemy; good = the last shot went
    within 22.5 degrees of it; move_info: dist (nearest enemy), kills, hits, shots, level. Exposes the Snake
    interface the training loop uses; img(): the world from above next to the agent's view."""

    n_axes = 4

    def __init__(self, wait_inc, inp_shape, world=1.0, n_enemies=1, body_speed=0.02, enemy_speed=0.005,
                 shot_speed=0.06, cooldown=8, fire_threshold=0.5, hit_radius=0.07, touch_radius=0.06, spawn_dist=0.6,
                 kill_reward=1.0, hit_penalty=1.0, frame=1.0, blob=1, segment_steps=3000, noise=0.0, seed=None,
                 task="shooter", curriculum=None, record_every=0, record_dir=None):   # recording: ignored
        self.wait_inc, self.wait_count = int(wait_inc), int(wait_inc)
        self.inp_shape = tuple(inp_shape)
        self.world, self.n_enemies, self.body_speed = float(world), int(n_enemies), float(body_speed)
        self.enemy_speed, self.shot_speed, self.cooldown = float(enemy_speed), float(shot_speed), int(cooldown)
        self.fire_threshold, self.hit_radius, self.touch_radius = float(fire_threshold), float(hit_radius), float(touch_radius)
        self.spawn_dist, self.kill_reward, self.hit_penalty = float(spawn_dist), float(kill_reward), float(hit_penalty)
        self.half, self.blob, self.segment_steps, self.noise = float(frame), int(blob), int(segment_steps), float(noise)
        if self.n_enemies < 1 or self.spawn_dist >= 2 * self.world or self.cooldown < 1:
            raise ValueError("shooter: n_enemies >= 1, spawn_dist < 2 world, cooldown >= 1")
        self.curriculum = None if curriculum is None else {"e0": 1, "e1": 4, "v0": 0.005, "v1": 0.015, "step": 0.05,
                                                           "up": 15, "down": 3, **dict(curriculum)}
        self.rng = np.random.default_rng(seed)
        self.switches, self.level = 0, 0.0
        self.snake, self.done, self.steps, self.episode = [None], False, 0, -1
        self.body = np.zeros(2)
        self.enemies, self.shots = None, np.zeros((0, 4))       # shots: x, y, vx, vy
        self.cool, self.hits, self.n_shots, self.kills_total = 0, 0, 0, 0
        self.last_aim_cos = float("nan")
        self._obs = None
        if self.curriculum is not None:
            self._apply_level()

    def _apply_level(self):
        c = self.curriculum
        self.enemy_speed = c["v0"] + self.level * (c["v1"] - c["v0"])
        n = int(round(c["e0"] + self.level * (c["e1"] - c["e0"])))
        self.n_enemies = n
        if self.enemies is not None and len(self.enemies) != n:
            if len(self.enemies) > n:
                self.enemies = self.enemies[self.rng.permutation(len(self.enemies))[:n]]
            else:
                self.enemies = np.concatenate([self.enemies, np.stack([self._spawn() for _ in range(n - len(self.enemies))])])

    def _spawn(self):
        for _ in range(10000):
            p = self.rng.uniform(-self.world, self.world, 2)
            if np.linalg.norm(p - self.body) >= self.spawn_dist:
                return p
        return -np.sign(self.body + 1e-9) * self.world * 0.9

    def nearest(self):
        d = self.enemies - self.body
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
        return bool(self.last_aim_cos > np.cos(np.pi / 8))

    def move_info(self):
        dist = float("nan") if self.enemies is None else float(np.linalg.norm(self.nearest()))
        return {"dist": dist, "kills": len(self.snake) - 1, "hits": self.hits, "shots": self.n_shots,
                "aim_cos": self.last_aim_cos, "level": self.level}

    # ---- view
    def _cell(self, p):
        h, w, _ = self.inp_shape
        u = (np.asarray(p) - self.body) / self.half
        return (int(np.floor((1 - u[1]) / 2 * h)), int(np.floor((u[0] + 1) / 2 * w)))

    def _square(self, img, ch, p, b):
        h, w, _ = self.inp_shape
        y, x = self._cell(p)
        if -b <= y < h + b and -b <= x < w + b:
            img[max(0, y - b):max(0, y + b + 1), max(0, x - b):max(0, x + b + 1), ch] = 1.0

    def _render(self):
        h, w, c = self.inp_shape
        img = np.zeros((h, w, c))
        self._square(img, 0, self.body, self.blob)
        for sh in self.shots:
            self._square(img, 0, sh[:2], 0)
        if c > 1:
            for e in self.enemies:
                self._square(img, 1, e, self.blob)
        if c > 2:
            xs = self.body[0] + ((np.arange(w) + 0.5) / w * 2 - 1) * self.half
            ys = self.body[1] + (1 - (np.arange(h) + 0.5) / h * 2) * self.half
            img[..., 2] = ((np.abs(ys)[:, None] <= self.world) & (np.abs(xs)[None, :] <= self.world)).astype(float)
        if self.noise > 0:
            img = np.where(self.rng.random(img.shape) < self.noise, 1.0 - img, img)
        self._obs = img

    def reset(self):
        if self.curriculum is not None and self.episode >= 0:
            c, score = self.curriculum, (len(self.snake) - 1) - self.hits      # the segment that ended
            if score >= c["up"]:
                self.level = min(1.0, self.level + c["step"])
            elif score <= c["down"]:
                self.level = max(0.0, self.level - c["step"])
            self._apply_level()
        self.snake, self.done, self.steps, self.hits, self.n_shots = [None], False, 0, 0, 0
        self.wait_count = self.wait_inc
        self.episode += 1
        if self.enemies is None:
            self.body = np.zeros(2)
            self.enemies = np.stack([self._spawn() for _ in range(self.n_enemies)])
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
        reward = 0.0
        self.cool = max(0, self.cool - 1)
        aim = a[2:]; na = np.linalg.norm(aim)
        if na >= self.fire_threshold and self.cool == 0:
            d = aim / na
            self.shots = np.concatenate([self.shots, np.r_[self.body, self.shot_speed * d][None]])
            self.cool, self.n_shots = self.cooldown, self.n_shots + 1
            o = self.nearest(); no = np.linalg.norm(o)
            self.last_aim_cos = float(d @ o / no) if no > 1e-12 else 0.0
        if len(self.shots):
            self.shots[:, :2] += self.shots[:, 2:]
        to = self.body - self.enemies
        dist = np.linalg.norm(to, axis=1, keepdims=True)
        self.enemies = self.enemies + self.enemy_speed * to / np.maximum(dist, 1e-9)
        keep = np.ones(len(self.shots), bool)
        for i in range(len(self.enemies)):
            if len(self.shots):
                hit = keep & (np.linalg.norm(self.shots[:, :2] - self.enemies[i], axis=1) < self.hit_radius)
                if hit.any():
                    keep[np.flatnonzero(hit)[0]] = False
                    reward += self.kill_reward; self.snake.append(None); self.kills_total += 1
                    self.enemies[i] = self._spawn()
                    continue
            if np.linalg.norm(self.enemies[i] - self.body) < self.touch_radius:
                reward -= self.hit_penalty; self.hits += 1
                self.enemies[i] = self._spawn()
        if len(self.shots):
            keep &= np.all(np.abs(self.shots[:, :2]) <= self.world, axis=1)
            self.shots = self.shots[keep]
        self.steps += 1
        if self.steps >= self.segment_steps:
            self.done = True
        self._render()
        return self._obs, reward, self.done

    def world_img(self, size=80):
        xs = ((np.arange(size) + 0.5) / size * 2 - 1) * self.world
        g = np.stack(np.broadcast_arrays(xs[None, :], xs[::-1][:, None]), -1)
        img = np.full((size, size, 3), 40, np.uint8)
        def dot(p, col, r):
            img[np.linalg.norm(g - p, axis=-1) <= r] = col
        for e in self.enemies:
            dot(e, (230, 60, 60), 0.05)
        for sh in self.shots:
            dot(sh[:2], (255, 255, 120), 0.02)
        dot(self.body, (60, 140, 255), 0.05)
        return img

    def img(self, scale=10):
        view = np.kron((np.clip(self._obs, 0, 1) * 255).astype(np.uint8), np.ones((scale, scale, 1), dtype=np.uint8))
        h = view.shape[0]
        return np.concatenate([self.world_img(h), np.full((h, 4, 3), 255, np.uint8), view], axis=1)
