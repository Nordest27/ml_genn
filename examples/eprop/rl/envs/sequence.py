"""SequenceEnv: press buttons in a fixed, infinite sequence; any mistake restarts it from the beginning."""
import numpy as np

COLOURS = {"idle": (0.35, 0.35, 0.35), "correct": (0.1, 1.0, 0.2), "fail": (1.0, 0.1, 0.1)}


class SequenceEnv:
    """A fixed, infinite sequence of button presses ("Simon says" without the demonstration): at every decision the
    agent presses one of `k` buttons (one action each); the correct button is seq[pos], pos counts the correct presses
    since the last mistake. A correct press earns `correct_reward` and advances pos; a wrong one earns `fail_reward`
    and restarts the sequence (pos = 0). There are no episodes: the sequence and the agent go on, and `done` only
    marks the end of a logging segment every `segment_moves` decisions (reset() keeps the state; use
    episodic_traces False). The sequence is fixed for the run: `sequence` (a list, repeated cyclically) or, if None,
    an endless pseudo-random sequence from `seq_seed` (seq[i] is the same for every run with that seed);
    `no_repeat`: consecutive items differ.

    The image (RGB, the arm's image conventions): the k buttons are soft discs on a ring (k = 2: left / right), grey
    while idle; during the move after a decision the pressed button is green if it was correct, and all buttons are
    red after a mistake (the visible restart), for the first `feedback_steps` steps of that move (None: the whole move),
    then grey until the next decision. `noise`: pixel noise (uniform, added and clipped).
    The input therefore shows the last correct press (and failures), not the position in the sequence: where an item
    has several possible successors, only the network's own state can tell which comes next.
    `counter_cue` N: an ideal counter module's output in the image: the number of correct presses since the last
    mistake (capped at N) as a one-hot cell among N + 1 cells across the top two rows (blue channel). It is computed
    only from the visible events (green advances, red resets), so it stands in for a perfect counter module.
    `view` "signals": no buttons drawn - the input is only two signal populations: the green channel (every pixel) on
    after a correct press, the red channel after a mistake (same timing as the buttons' feedback), so the image says
    whether the last press was right, never which button it was; the position must come from a counter.
    Logged length (`snake`): the longest run of correct presses in the segment + 1."""

    def __init__(self, wait_inc, inp_shape, k=2, sequence=None, seq_seed=0, no_repeat=False, correct_reward=1.0,
                 fail_reward=-1.0, segment_moves=100, noise=0.0, button_radius=0.13, ring=0.3, softness=0.6,
                 feedback_steps=None, counter_cue=None, view="buttons", seed=None):
        self.wait_inc, self.wait_count = int(wait_inc), int(wait_inc)
        self.inp_shape = tuple(inp_shape)
        h, w, c = self.inp_shape
        if c != 3:
            raise ValueError("sequence: the image needs 3 channels (RGB)")
        self.k = int(k)
        if self.k < 2:
            raise ValueError("sequence: k >= 2 buttons")
        if sequence is not None:
            sequence = [int(a) for a in sequence]
            if not sequence or min(sequence) < 0 or max(sequence) >= self.k:
                raise ValueError("sequence: items in 0 .. k - 1")
        self.fixed = sequence
        self.seq_rng = np.random.default_rng(seq_seed)
        self.no_repeat = bool(no_repeat)
        self._seq = []
        self.correct_reward, self.fail_reward = float(correct_reward), float(fail_reward)
        self.segment_moves = int(segment_moves)
        self.noise = float(noise)
        self.feedback_steps = None if feedback_steps is None else int(feedback_steps)
        self._since = 0
        if view not in ("buttons", "signals"):
            raise ValueError("sequence: view 'buttons' or 'signals'")
        self.view = view
        self.counter_cue = None if counter_cue is None else int(counter_cue)
        if self.counter_cue is not None and not 1 <= self.counter_cue < w:
            raise ValueError("sequence: counter_cue N in 1 .. width - 1 (N + 1 cells in the top rows)")
        self.rng = np.random.default_rng(seed)
        # button masks (soft discs on a ring; k = 2: left and right)
        s = min(h, w)
        yy, xx = np.mgrid[0:h, 0:w] + 0.5
        ang = np.pi + 2 * np.pi * np.arange(self.k) / self.k        # button 0 on the left
        cy, cx = h / 2 + ring * s * np.sin(ang), w / 2 + ring * s * np.cos(ang)
        r = button_radius * s
        d = np.sqrt((yy[None] - cy[:, None, None]) ** 2 + (xx[None] - cx[:, None, None]) ** 2)
        self.masks = np.clip((r - d) / max(softness, 1e-6) + 0.5, 0.0, 1.0)          # (k, h, w)
        self.pos, self.moves, self.streak, self.best = 0, 0, 0, 0
        self.feedback = ("idle", None)
        self.corrects, self.fails = 0, 0
        self.snake, self.done = [None], False
        self.obs = self._render()

    def item(self, i):
        """seq[i]: the fixed list (cyclic) or the endless pseudo-random sequence (extended on demand)."""
        if self.fixed is not None:
            return self.fixed[i % len(self.fixed)]
        while len(self._seq) <= i:
            if self.no_repeat and self._seq:
                a = int(self.seq_rng.integers(self.k - 1))
                a = a + 1 if a >= self._seq[-1] else a
            else:
                a = int(self.seq_rng.integers(self.k))
            self._seq.append(a)
        return self._seq[i]

    @property
    def target(self):
        return self.item(self.pos)

    def _render(self):
        h, w, _ = self.inp_shape
        frame = np.zeros((h, w, 3))
        kind, which = self.feedback
        if self.view == "signals":
            if kind == "correct":
                frame[:, :, 1] = 1.0
            elif kind == "fail":
                frame[:, :, 0] = 1.0
        for j in (range(self.k) if self.view == "buttons" else ()):
            state = "fail" if kind == "fail" else ("correct" if kind == "correct" and j == which else "idle")
            frame += self.masks[j][:, :, None] * np.asarray(COLOURS[state])[None, None, :]
        if self.counter_cue is not None:
            n = self.counter_cue + 1
            edges = np.linspace(0, w, n + 1).round().astype(int)
            c = min(self.pos, self.counter_cue)
            frame[0:2, edges[c]:edges[c + 1], 2] = 1.0
        if self.noise > 0:
            frame = frame + self.noise * self.rng.random(frame.shape)
        return np.clip(frame, 0.0, 1.0)

    def reset(self):
        """A logging boundary, not an episode: the sequence position and the buttons' state carry on."""
        self.snake, self.done = [None], False
        self.best = self.streak
        self.wait_count = self.wait_inc
        self.obs = self._render()
        return self.obs

    def get_local_img_observation(self):
        return self.obs

    def step(self, action):
        if self.done:
            raise Exception("Environment needs reset. Call env.reset().")
        if self.wait_count > 0:
            self.wait_count -= 1
            self._since += 1
            if self.feedback_steps is not None and self._since == self.feedback_steps:
                self.obs = self._render()            # feedback over: the buttons are grey again
            return self.obs, 0.0, False
        self.wait_count = self.wait_inc
        self._since = 0
        a = int(action)
        if a == self.target:
            reward = self.correct_reward
            self.pos += 1
            self.streak += 1
            self.corrects += 1
            self.feedback = ("correct", a)
        else:
            reward = self.fail_reward
            self.pos, self.streak = 0, 0
            self.fails += 1
            self.feedback = ("fail", None)
        self.best = max(self.best, self.streak)
        self.snake = [None] * (self.best + 1)
        self.moves += 1
        self.obs = self._render()           # shown during the next move; the move after it is idle again
        self.feedback = ("idle", None)
        self.done = self.moves % self.segment_moves == 0
        return self.obs, reward, self.done

    def img(self, scale=10):
        return np.kron((self.obs * 255).astype(np.uint8), np.ones((scale, scale, 1), dtype=np.uint8))
