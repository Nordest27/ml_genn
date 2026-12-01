"""PatternMemoryEnv: was the relevant pattern among the items shown? (store what matters, ignore the rest)."""
import numpy as np


class PatternMemoryEnv:
    """A yes / no memory task over a fixed set of look-alike patterns. `n_patterns` sparse random binary images (each
    pixel on with probability `density`, drawn once from `pattern_seed`, in channels 1 and 2 - channel 0 is the go
    signal) all have the same statistics; pattern 0 is the relevant one, but nothing marks it: only the reward reveals
    which pattern matters. Each trial shows `items` patterns, one per move at moves `item_moves` (default 0, 2, ...),
    then blank moves until the go move (`delay` moves after the first item's move); the action of the go move is judged:
    1 = "the relevant pattern was shown", 0 = "it was not" (+correct_reward / wrong_reward). With probability `p_target`
    the relevant pattern is one of the items (at a random position), otherwise all items are other patterns (drawn
    with replacement among 1..n-1). Chance is 50%; a memory that stores every item holds a mixture the readout has to
    pick the relevant pattern out of. No episodes (done marks a logging segment of `segment_trials` trials); the go
    frame has value `go_level` in channel 0. kind "random": random binary pixels (`density`); "textures": the six global
    textures of TEXTURES with period `period` pixels (pattern 0, horizontal stripes, is the relevant one)."""

    def __init__(self, wait_inc, inp_shape, n_patterns=8, density=0.3, pattern_seed=0, items=2, item_moves=None,
                 delay=4, p_target=0.5, go_level=0.1, correct_reward=1.0, wrong_reward=-1.0, segment_trials=50,
                 noise=0.0, kind="random", period=10, seed=None):
        self.wait_inc, self.wait_count = int(wait_inc), int(wait_inc)
        self.inp_shape = tuple(inp_shape)
        h, w, c = self.inp_shape
        if c != 3:
            raise ValueError("pattern memory: the observation needs 3 channels")
        self.n_patterns, self.items, self.delay = int(n_patterns), int(items), int(delay)
        if self.n_patterns < 2 or self.items < 1:
            raise ValueError("pattern memory: n_patterns >= 2, items >= 1")
        self.item_moves = tuple(int(m) for m in (item_moves if item_moves is not None else range(0, 2 * self.items, 2)))
        if len(self.item_moves) != self.items or sorted(self.item_moves) != list(self.item_moves):
            raise ValueError("pattern memory: item_moves needs one increasing move per item")
        if self.item_moves[0] != 0 or self.item_moves[-1] > self.delay:
            raise ValueError("pattern memory: items at moves 0 .. delay (the go move is delay + 1)")
        self.p_target, self.go_level = float(p_target), float(go_level)
        if not 0.0 <= self.go_level <= 1.0:                     # 0: no go signal (the judged move is unannounced)
            raise ValueError("pattern memory: 0 <= go_level <= 1")
        self.correct_reward, self.wrong_reward = float(correct_reward), float(wrong_reward)
        self.segment_trials, self.noise = int(segment_trials), float(noise)
        if kind == "random":
            prng = np.random.default_rng(pattern_seed)
            self.patterns = (prng.random((self.n_patterns, h, w, 2)) < density).astype(float)
        elif kind == "textures":           # global repeating textures (about half the pixels on), both channels alike
            self.patterns = self.textures(h, w, int(period))[:self.n_patterns]
            if len(self.patterns) < self.n_patterns:
                raise ValueError(f"pattern memory: only {len(self.patterns)} textures")
        else:
            raise ValueError("pattern memory: kind 'random' or 'textures'")
        self.rng = np.random.default_rng(seed)
        self.trials = self.corrects = 0
        self.snake, self.done = [None], False
        self._new_trial()

    TEXTURES = ("horizontal stripes", "vertical stripes", "diagonal stripes", "anti-diagonal stripes", "checkerboard",
                "dots")

    @staticmethod
    def textures(h, w, period):
        """Six textures of the given period, each covering about half the pixels, drawn in both channels: horizontal,
        vertical, diagonal and anti-diagonal stripes, a checkerboard, a grid of disks (radius sqrt(0.5 / pi) period)."""
        y, x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        half = period / 2.0
        hs = (y % period) < half
        vs = (x % period) < half
        dg = ((x + y) % period) < half
        ad = ((x - y) % period) < half
        cb = hs ^ vs
        cy, cx = (y % period) - (period - 1) / 2.0, (x % period) - (period - 1) / 2.0
        dots = (cy ** 2 + cx ** 2) <= (np.sqrt(0.5 / np.pi) * period) ** 2
        pats = np.stack([hs, vs, dg, ad, cb, dots]).astype(float)
        return np.repeat(pats[..., None], 2, axis=3)

    def _new_trial(self):
        self.shown = list(self.rng.integers(1, self.n_patterns, self.items))      # distractors (not the target)
        self.target_present = bool(self.rng.random() < self.p_target)
        if self.target_present:
            self.shown[int(self.rng.integers(self.items))] = 0
        self.phase = 0
        self.obs = self._render()

    @property
    def go(self):
        return self.phase == self.delay + 1

    @property
    def answer(self):
        return 1 if self.target_present else 0

    def _render(self):
        h, w, _ = self.inp_shape
        frame = np.zeros((h, w, 3))
        if self.phase in self.item_moves:
            frame[:, :, 1:3] = self.patterns[self.shown[self.item_moves.index(self.phase)]]
        if self.go:
            frame[:, :, 0] = self.go_level
        if self.noise > 0:
            frame = np.clip(frame + self.noise * self.rng.random(frame.shape), 0.0, 1.0)
        return frame

    def reset(self):
        """A logging boundary, not an episode: the trial in progress carries on."""
        self.snake, self.done = [None], False
        self.wait_count = self.wait_inc
        return self.obs

    def get_local_img_observation(self):
        return self.obs

    def probe_variables(self):
        """The move that has just ended: target present, phase, the item shown (-1 none), go, trial."""
        return getattr(self, "last_move", (float(self.target_present), self.phase, -1, float(self.go), self.trials))

    PROBE_VARIABLES = ["target_present", "phase", "item", "go", "trial", "unused5", "unused6"]

    def step(self, action):
        if self.done:
            raise Exception("Environment needs reset. Call env.reset().")
        if self.wait_count > 0:
            self.wait_count -= 1
            return self.obs, 0.0, False
        self.wait_count = self.wait_inc
        reward = 0.0
        item = self.shown[self.item_moves.index(self.phase)] if self.phase in self.item_moves else -1
        self.last_move = (float(self.target_present), self.phase, item, float(self.go), self.trials)
        if self.go:
            ok = int(action) == self.answer
            reward = self.correct_reward if ok else self.wrong_reward
            self.corrects += ok
            self.trials += 1
            if ok:
                self.snake.append(None)
            self._new_trial()
            self.done = self.trials % self.segment_trials == 0
        else:
            self.phase += 1
            self.obs = self._render()
        return self.obs, reward, self.done

    def img(self, scale=10):
        return np.kron((self.obs * 255).astype(np.uint8), np.ones((scale, scale, 1), dtype=np.uint8))
