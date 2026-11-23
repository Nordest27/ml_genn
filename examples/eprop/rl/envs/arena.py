"""ArenaEnv: the arm in an arena task."""
import os

import numpy as np

class ArenaEnv:
    """Coins and enemies in the dark: the coin task's lights joined with the shooter's enemies, seen as an RGB
    picture. A point body moves on a bounded square world ([-`world`, `world`]^2, clipped at the walls), with
    `n_coins` coins (touch: `coin_reward`, respawn) and `n_enemies` enemies that spawn at least `spawn_dist` away and
    walk toward the body at `enemy_speed` per step (touch: -`hit_penalty`, respawn). Lights: the player light (radius
    `light` around the body) and the gaze light (the same radius around the gaze point); the gaze is a joystick
    (offset -> `reach` x stick per axis, smoothed by `gaze_smooth`; released, it returns to the body) and also the aim:
    with the stick pushed past `fire_threshold` and the cooldown over, a projectile leaves the body toward the gaze
    (`shot_speed` per step) and kills the first enemy it touches (`kill_reward`, respawn) or leaves the world.
    Every step the action is 4 values in [-1, 1]: body x, y (`body_speed` per step) and the gaze / aim stick x, y.
    View: a frame centred on the body (never rotated), +-`frame` world units (default reach + the largest light),
    an RGB picture: lit floor grey (`floor` in each channel), unlit floor `dark`, outside the world black; enemies red
    (1, 0, 0), coins yellow (1, 1, 0), the body and its projectiles blue (0, 0, 1); unlit coins and enemies glow at
    `glow` of their colour. `render` "bumps" (default): objects are Gaussian bumps of `sigma` cells at their exact
    positions (sub-pixel: the share of brightness between neighbouring cells encodes where in the cell an object is;
    drawn over the floor with a maximum per channel); "pixels": single cells (`blob` 0; squares of half-size `blob`
    cells otherwise). Projectiles are bumps / single cells too.
    `curriculum`: None or {"n0": 16, "n1": 2, "e0": 0, "e1": 3, "v0": 0.004, "v1": 0.012, "light0": 0.6,
    "light1": 0.2, "step": 0.05, "up": 15, "down": 3, "d0": 0, "d1": 4} (PPO learns this one: foraging first, no
    enemies and big lights at level 0; with 8 coins, 1 enemy and 0.45 lights it learned to hide instead): a level in [0, 1] sets coins, enemies, their speed and both
    lights' radius (each from its first to its second value); after each segment the level rises by `step` if
    coins - hits >= `up`, falls if <= `down`.
    Only coins pay (`kill_reward` 0 by default: with a kill reward, enemies that respawn and chase the body were
    farmed from a corner, coins ignored); shooting is defence against `hit_penalty`.
    `done` only every `segment_steps` steps (the world carries on); len(snake) - 1 the coins of the segment.
    Move log: ctype = 8 directions to the nearest coin; good = the body moved within 45 degrees of it over the last
    window; move_info: coins, kills, hits, shots, lit (a coin or enemy lit), gaze, light, level.
    img(): the world from above next to the agent's view.
    `n_coin_decoys`, `n_enemy_decoys` (0): confounds that glow exactly like a coin / an enemy in the dark (enemy
    decoys also walk toward the body like enemies) but are nothing: lit, they are not drawn, and touching them does
    nothing, so a glow only says "maybe" and the light is needed to know. With a curriculum, "d0" / "d1" (default 0 /
    0) set the number of decoys of each kind from level 0 to 1 (overriding the two counts).
    `record_every`: every that many segments (0: never) the segment is saved to `record_dir`/seg<index>.npz for
    replays: per step the body, gaze point, coins, enemies (padded with nan to the most), shots (the same), the
    light radius and the reward."""

    n_axes = 4

    def __init__(self, wait_inc, inp_shape, world=1.0, n_coins=8, n_enemies=1, body_speed=0.02, enemy_speed=0.004,
                 reach=0.6, light=0.45, gaze_smooth=0.3, shot_speed=0.06, cooldown=8, fire_threshold=0.5,
                 coin_radius=0.06, hit_radius=0.07, touch_radius=0.06, spawn_dist=0.6, coin_reward=1.0,
                 kill_reward=0.0, hit_penalty=1.0, floor=0.3, dark=0.01, glow=0.05, blob=0, frame=None,
                 segment_steps=3000, noise=0.0, seed=None, task="arena", curriculum=None, render="bumps",
                 sigma=0.8, record_every=0, record_dir="outputs/arena_segments", n_coin_decoys=0, n_enemy_decoys=0):
        self.wait_inc, self.wait_count = int(wait_inc), int(wait_inc)
        self.inp_shape = tuple(inp_shape)
        self.world, self.n_coins, self.n_enemies = float(world), int(n_coins), int(n_enemies)
        self.body_speed, self.enemy_speed, self.reach, self.light = float(body_speed), float(enemy_speed), float(reach), float(light)
        self.gaze_smooth, self.shot_speed, self.cooldown = float(gaze_smooth), float(shot_speed), int(cooldown)
        self.fire_threshold, self.coin_radius, self.hit_radius = float(fire_threshold), float(coin_radius), float(hit_radius)
        self.touch_radius, self.spawn_dist = float(touch_radius), float(spawn_dist)
        self.coin_reward, self.kill_reward, self.hit_penalty = float(coin_reward), float(kill_reward), float(hit_penalty)
        self.floor, self.dark, self.glow, self.blob = float(floor), float(dark), float(glow), int(blob)
        self.segment_steps, self.noise = int(segment_steps), float(noise)
        self.render_mode, self.sigma = render, float(sigma)
        self.record_every, self.record_dir, self._rec = int(record_every), str(record_dir), None
        self.n_coin_decoys, self.n_enemy_decoys = int(n_coin_decoys), int(n_enemy_decoys)
        self.coin_decoys, self.enemy_decoys = None, None
        if render not in ("bumps", "pixels"):
            raise ValueError("arena render: 'bumps' or 'pixels'")
        if self.inp_shape[2] != 3 or self.n_coins < 1 or self.n_enemies < 0 or self.light <= 0 or self.cooldown < 1:
            raise ValueError("arena: 3 input channels (RGB), n_coins >= 1, n_enemies >= 0, light > 0, cooldown >= 1")
        self.curriculum = None if curriculum is None else {"n0": 16, "n1": 2, "e0": 0, "e1": 3, "v0": 0.004,
                                                           "v1": 0.012, "light0": 0.6, "light1": 0.2, "step": 0.05,
                                                           "up": 15, "down": 3, "d0": 0, "d1": 4,
                                                           **dict(curriculum)}
        c = self.curriculum
        self.half = (self.reach + (self.light if c is None else max(c["light0"], c["light1"]))) if frame is None \
            else float(frame)
        self.rng = np.random.default_rng(seed)
        self.switches, self.level = 0, 0.0
        self.snake, self.done, self.steps, self.episode = [None], False, 0, -1
        self.body, self.gaze_off = np.zeros(2), np.zeros(2)
        self.coins, self.enemies, self.shots = None, None, np.zeros((0, 4))
        self.cool, self.n_got, self.kills, self.hits, self.n_shots = 0, 0, 0, 0, 0
        self.last_cos, self.last_speed = float("nan"), 0.0
        self._win, self._obs = None, None
        if c is not None:
            self._apply_level()

    def _apply_level(self):
        c, lv = self.curriculum, self.level
        self.light = c["light0"] + lv * (c["light1"] - c["light0"])
        self.enemy_speed = c["v0"] + lv * (c["v1"] - c["v0"])
        self.n_coins = int(round(c["n0"] + lv * (c["n1"] - c["n0"])))
        self.n_enemies = int(round(c["e0"] + lv * (c["e1"] - c["e0"])))
        if c.get("d0") is not None or c.get("d1") is not None:
            d0, d1 = c.get("d0") or 0, c.get("d1") or 0
            self.n_coin_decoys = self.n_enemy_decoys = int(round(d0 + lv * (d1 - d0)))
        for name, n, spawn in (("coin_decoys", self.n_coin_decoys, self._spawn_coin),
                               ("enemy_decoys", self.n_enemy_decoys, self._spawn_enemy)):
            arr = getattr(self, name)
            if arr is None or len(arr) == n:
                continue
            arr = arr[:n] if len(arr) > n else np.concatenate([arr.reshape(-1, 2), np.stack([spawn() for _ in range(n - len(arr))])])
            setattr(self, name, arr)
        for name, n, spawn in (("coins", self.n_coins, self._spawn_coin), ("enemies", self.n_enemies, self._spawn_enemy)):
            arr = getattr(self, name)
            if arr is None or len(arr) == n:
                continue
            if len(arr) > n:
                arr = arr[self.rng.permutation(len(arr))[:n]]
            else:
                arr = np.concatenate([arr.reshape(-1, 2), np.stack([spawn() for _ in range(n - len(arr))])])
            setattr(self, name, arr)

    def _spawn_coin(self):
        while True:
            p = self.rng.uniform(-self.world, self.world, 2)
            if np.linalg.norm(p - self.body) > 3 * self.coin_radius:
                return p

    def _spawn_enemy(self):
        for _ in range(10000):
            p = self.rng.uniform(-self.world, self.world, 2)
            if np.linalg.norm(p - self.body) >= self.spawn_dist:
                return p
        return -np.sign(self.body + 1e-9) * self.world * 0.9

    @property
    def gaze(self):
        return self.body + self.gaze_off

    def lit(self, p):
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
        seen = 0.0
        if self.coins is not None:
            seen = float(self.lit(self.coins).any() or (len(self.enemies) > 0 and self.lit(self.enemies).any()))
        return {"cos": self.last_cos, "speed": self.last_speed, "coins": self.n_got, "kills": self.kills,
                "hits": self.hits, "shots": self.n_shots, "lit": seen, "gaze": float(np.linalg.norm(self.gaze_off)),
                "light": self.light, "level": self.level}

    # ---- view
    def _grid(self):
        h, w, _ = self.inp_shape
        xs = self.body[0] + ((np.arange(w) + 0.5) / w * 2 - 1) * self.half
        ys = self.body[1] + (1 - (np.arange(h) + 0.5) / h * 2) * self.half
        return np.stack(np.broadcast_arrays(xs[None, :], ys[:, None]), -1)

    def _cell(self, p):
        h, w, _ = self.inp_shape
        u = (np.asarray(p) - self.body) / self.half
        return (int(np.floor((1 - u[1]) / 2 * h)), int(np.floor((u[0] + 1) / 2 * w)))

    def _paint(self, img, p, colour, b):
        h, w, _ = self.inp_shape
        y, x = self._cell(p)
        if -b <= y < h + b and -b <= x < w + b:
            img[max(0, y - b):max(0, y + b + 1), max(0, x - b):max(0, x + b + 1)] = colour

    def _bump(self, p):
        h, w, _ = self.inp_shape
        u = (np.asarray(p) - self.body) / self.half
        cx, cy = (u[0] + 1) / 2 * w - 0.5, (1 - u[1]) / 2 * h - 0.5
        return np.exp(-((np.arange(h)[:, None] - cy) ** 2 + (np.arange(w)[None, :] - cx) ** 2) / (2 * self.sigma ** 2))

    def _draw(self, img, p, colour, b):
        if self.render_mode == "pixels":
            self._paint(img, p, colour, b)
        else:
            np.maximum(img, self._bump(p)[..., None] * np.asarray(colour)[None, None, :], out=img)

    def _render(self):
        grid = self._grid()
        inside = np.all(np.abs(grid) <= self.world, axis=-1)
        lit = self.lit(grid)
        img = np.where((inside & lit)[..., None], self.floor, np.where(inside[..., None], self.dark, 0.0))
        img = np.broadcast_to(img, self.inp_shape).copy()
        for arr, col in ((self.coins, np.array([1.0, 1.0, 0.0])), (self.enemies, np.array([1.0, 0.0, 0.0]))):
            for p in arr:
                self._draw(img, p, col if self.lit(p) else self.glow * col, self.blob)
        for arr, col in ((self.coin_decoys, np.array([1.0, 1.0, 0.0])), (self.enemy_decoys, np.array([1.0, 0.0, 0.0]))):
            for p in arr:
                if not self.lit(p):                        # a decoy glows like the real thing, and is nothing in the light
                    self._draw(img, p, self.glow * col, self.blob)
        for sh in self.shots:
            self._draw(img, sh[:2], np.array([0.0, 0.0, 1.0]), 0)
        self._draw(img, self.body, np.array([0.0, 0.0, 1.0]), self.blob)
        if self.noise > 0:
            img = np.where(self.rng.random(img.shape) < self.noise, 1.0 - img, img)
        self._obs = img

    def reset(self):
        if self.curriculum is not None and self.episode >= 0:
            c, score = self.curriculum, self.n_got - self.hits              # the segment that ended: coins - hits
            if score >= c["up"]:
                self.level = min(1.0, self.level + c["step"])
            elif score <= c["down"]:
                self.level = max(0.0, self.level - c["step"])
            self._apply_level()
        self.snake, self.done, self.steps = [None], False, 0
        self.n_got, self.kills, self.hits, self.n_shots = 0, 0, 0, 0
        self.wait_count = self.wait_inc
        self.episode += 1
        if self.coins is None:
            self.body = np.zeros(2); self.gaze_off = np.zeros(2)
            self.coins = np.stack([self._spawn_coin() for _ in range(self.n_coins)])
            self.enemies = np.stack([self._spawn_enemy() for _ in range(self.n_enemies)]) if self.n_enemies \
                else np.zeros((0, 2))
            self.coin_decoys = np.stack([self._spawn_coin() for _ in range(self.n_coin_decoys)]) \
                if self.n_coin_decoys else np.zeros((0, 2))
            self.enemy_decoys = np.stack([self._spawn_enemy() for _ in range(self.n_enemy_decoys)]) \
                if self.n_enemy_decoys else np.zeros((0, 2))
        self.last_cos, self.last_speed = float("nan"), 0.0
        self._win = (self.body.copy(), self.nearest())
        self._rec = ({k: [] for k in ("body", "gaze", "coins", "enemies", "shots", "light", "reward")}
                     if self.record_every > 0 and self.episode % self.record_every == 0 else None)
        self._render()
        return self._obs

    def _record(self, reward):
        r = self._rec
        r["body"].append(self.body.copy()); r["gaze"].append(self.gaze.copy())
        r["coins"].append(self.coins.copy()); r["enemies"].append(self.enemies.copy())
        r["shots"].append(self.shots[:, :2].copy()); r["light"].append(self.light); r["reward"].append(reward)
        if self.done:
            import os
            def pad(seq):
                n = max([len(x) for x in seq] + [1])
                out = np.full((len(seq), n, 2), np.nan)
                for t, x in enumerate(seq):
                    out[t, :len(x)] = x
                return out
            os.makedirs(self.record_dir, exist_ok=True)
            np.savez_compressed(os.path.join(self.record_dir, f"seg{self.episode:06d}.npz"), body=np.array(r["body"]),
                                gaze=np.array(r["gaze"]), coins=pad(r["coins"]), enemies=pad(r["enemies"]),
                                shots=pad(r["shots"]), light=np.array(r["light"]), reward=np.array(r["reward"]),
                                level=self.level, episode=self.episode, world=self.world)
            self._rec = None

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
        reward = 0.0
        self.cool = max(0, self.cool - 1)
        stick = a[2:]; ns = np.linalg.norm(stick)
        if ns >= self.fire_threshold and self.cool == 0:
            self.shots = np.concatenate([self.shots, np.r_[self.body, self.shot_speed * stick / ns][None]])
            self.cool, self.n_shots = self.cooldown, self.n_shots + 1
        if len(self.shots):
            self.shots[:, :2] += self.shots[:, 2:]
        if len(self.enemies):
            to = self.body - self.enemies
            self.enemies = self.enemies + self.enemy_speed * to / np.maximum(np.linalg.norm(to, axis=1, keepdims=True), 1e-9)
        if self.enemy_decoys is not None and len(self.enemy_decoys):
            to = self.body - self.enemy_decoys
            self.enemy_decoys = self.enemy_decoys + self.enemy_speed * to / np.maximum(
                np.linalg.norm(to, axis=1, keepdims=True), 1e-9)
            for k in np.flatnonzero(np.linalg.norm(self.enemy_decoys - self.body, axis=1) < self.touch_radius):
                self.enemy_decoys[k] = self._spawn_enemy()       # harmless; it reappears elsewhere
        if self.coin_decoys is not None and len(self.coin_decoys):
            for k in np.flatnonzero(np.linalg.norm(self.coin_decoys - self.body, axis=1) < self.coin_radius):
                self.coin_decoys[k] = self._spawn_coin()
        keep = np.ones(len(self.shots), bool)
        for i in range(len(self.enemies)):
            if len(self.shots):
                hit = keep & (np.linalg.norm(self.shots[:, :2] - self.enemies[i], axis=1) < self.hit_radius)
                if hit.any():
                    keep[np.flatnonzero(hit)[0]] = False
                    reward += self.kill_reward; self.kills += 1
                    self.enemies[i] = self._spawn_enemy()
                    continue
            if np.linalg.norm(self.enemies[i] - self.body) < self.touch_radius:
                reward -= self.hit_penalty; self.hits += 1
                self.enemies[i] = self._spawn_enemy()
        if len(self.shots):
            keep &= np.all(np.abs(self.shots[:, :2]) <= self.world, axis=1)
            self.shots = self.shots[keep]
        for i in np.flatnonzero(np.linalg.norm(self.coins - self.body, axis=1) < self.coin_radius):
            reward += self.coin_reward; self.n_got += 1; self.snake.append(None)
            self.coins[i] = self._spawn_coin()
        if boundary:
            b0, o0 = self._win
            db = self.body - b0
            nd, no = np.linalg.norm(db), np.linalg.norm(o0)
            self.last_cos = float(db @ o0 / (nd * no)) if nd > 1e-12 and no > 1e-12 else 0.0
            self.last_speed = float(nd)
            self._win = (self.body.copy(), self.nearest())
        self.steps += 1
        if self.steps >= self.segment_steps:
            self.done = True
        if self._rec is not None:
            self._record(reward)
        self._render()
        return self._obs, reward, self.done

    def world_img(self, size=80):
        """The whole world from above, RGB uint8 (size x size), drawn at <= 120 px with local discs, then scaled up."""
        k = int(np.ceil(size / 120))
        n = size // k                                          # rendered at n px, scaled by k (n k <= size)
        px = 2 * self.world / n
        img = np.full((n, n, 3), 25, np.uint8)
        xs = ((np.arange(n) + 0.5) / n * 2 - 1) * self.world
        g = np.stack(np.broadcast_arrays(xs[None, :], xs[::-1][:, None]), -1)
        img[self.lit(g)] = (90, 90, 90)
        def dot(p, col, r):
            cx, cy = (p[0] + self.world) / px, (self.world - p[1]) / px
            rr = max(r / px, 0.5)
            x0, x1 = int(max(0, np.floor(cx - rr))), int(min(n, np.ceil(cx + rr) + 1))
            y0, y1 = int(max(0, np.floor(cy - rr))), int(min(n, np.ceil(cy + rr) + 1))
            if x0 >= x1 or y0 >= y1:
                return
            yy, xx = np.mgrid[y0:y1, x0:x1]
            img[y0:y1, x0:x1][(xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= rr * rr] = col
        for p in self.coins:
            dot(p, (240, 220, 40) if self.lit(p) else (100, 90, 30), self.coin_radius)
        for p in self.enemies:
            dot(p, (230, 50, 50) if self.lit(p) else (100, 30, 30), 0.05)
        for p in (self.coin_decoys if self.coin_decoys is not None else []):
            dot(p, (70, 70, 40), self.coin_radius)
        for p in (self.enemy_decoys if self.enemy_decoys is not None else []):
            dot(p, (70, 40, 40), 0.05)
        for sh in self.shots:
            dot(sh[:2], (120, 160, 255), 0.02)
        dot(self.gaze, (220, 220, 255), 0.02)
        dot(self.body, (60, 120, 255), 0.05)
        if k == 1 and n == size:
            return img
        big = np.kron(img, np.ones((k, k, 1), np.uint8))
        pad = size - big.shape[0]
        return np.pad(big, ((pad // 2, pad - pad // 2), (pad // 2, pad - pad // 2), (0, 0)), constant_values=30)

    def img(self, scale=10):
        view = np.kron((np.clip(self._obs, 0, 1) * 255).astype(np.uint8), np.ones((scale, scale, 1), dtype=np.uint8))
        h = view.shape[0]
        return np.concatenate([self.world_img(h), np.full((h, 4, 3), 255, np.uint8), view], axis=1)
