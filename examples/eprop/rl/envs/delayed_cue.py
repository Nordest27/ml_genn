"""DelayedCueEnv: delayed response (a cue, a delay, then answer which cue it was)."""
import numpy as np


class DelayedCueEnv:
    PROBE_VARIABLES = ["cue", "phase", "trial_delay", "go", "trial", "shift", "cue2"]
    """Delayed response, one cue out of `k`: each trial shows a cue for one move, then `delay` moves with nothing
    informative, then a go move; the action at the end of the go move is judged (`correct_reward` if it names the cue,
    `wrong_reward` otherwise); the actions of the cue and delay moves are ignored. Trials follow each other with no
    gap (no episodes): `done` marks a logging segment every `segment_trials` trials and reset() keeps the state (use
    episodic_traces False). With delay 0 the cue and the go signal share one move, so no memory is needed (the
    control); every extra delay move has to be bridged by memory. The go frame is the same whatever the cue, so
    without memory the answer is at chance (1 / k).

    Observation (full-field signal channels, as SequenceEnv's "signals" view): cue j lights channel 1 + j (k <= 2:
    channel 1 = cue 0, channel 2 = cue 1; k > 2 uses spatial bands of channels 1-2), the go move lights channel 0;
    `noise` adds uniform pixel noise on every move. `random_delay` (lo, hi): a new delay per trial, uniform in
    [lo, hi] (the network cannot count moves instead of remembering). Logged length (`snake`): correct answers in
    the segment + 1.

    `grow_delay` {"threshold": 0.75, "max": 16, "step": 1, "window": 200}: a curriculum - at the end of every logging
    segment, if the accuracy over the last `window` trials at the current delay reaches `threshold`, the delay grows by
    `step` (up to `max`) from the next trial on, and the window starts again (each delay earns its own `window` trials;
    a single 50-trial segment at 0.75 happens by chance ~5% of the time at a true accuracy of 0.65); every change is
    printed and `delay_log` keeps (trial, new delay).

    `cue_reward` [r_0, r_1, ...]: the reward at the judged move is r_cue whatever the action (a good cue and a bad
    cue: nothing the agent does changes the outcome; for testing which memories a module stores when they only
    correlate with outcomes). `cue_reward_shuffle` True: the reward is drawn from the same values independently of
    the cue (the control). The logged score then counts the trials with a positive reward.
    A None entry in `cue_reward` makes that cue an ordinary judged cue (answer = the cue): mixed tasks where some
    cues must be remembered and acted on and others only predict (or randomise) the outcome.
    `cue_reward_random` [a_0, a_1, ...]: adds +-a_cue at random (p 1/2) to cue_reward: a cue with r 0 and a 1 is a
    "noisy TV" - large |TD error| after it forever, yet it predicts nothing (signed vs surprise-modulated storage).

    `xor` True (k = 2): a constructed feature. Two binary cues A and B are shown together at the cue move, each on its
    own channel over the full field (A = 1 lights channel 1, B = 1 channel 2, a 0 shows nothing), through the same
    input projection as the plain task; the answer is A xor B (with reversals: (A xor B + shift) mod 2). Neither cue
    alone predicts it and no neuron is xor-selective by construction (unlike the plain task, whose cue channels make
    every neuron cue-selective from the start): the conjunction has to be learned. The probe's 1st variable is A and
    its 7th is B (-1 without xor)."""

    def __init__(self, wait_inc, inp_shape, k=2, delay=1, random_delay=None, correct_reward=1.0, wrong_reward=-1.0,
                 segment_trials=50, noise=0.0, reverse_every=None, go_level=1.0, distractor_at=None, grow_delay=None,
                 cue_reward=None, cue_reward_shuffle=False, cue_reward_random=None, xor=False, seed=None):
        self.wait_inc, self.wait_count = int(wait_inc), int(wait_inc)
        self.inp_shape = tuple(inp_shape)
        h, w, c = self.inp_shape
        if c != 3:
            raise ValueError("delayed cue: the observation needs 3 channels")
        self.k, self.delay = int(k), int(delay)
        if self.k < 2 or self.delay < 0:
            raise ValueError("delayed cue: k >= 2, delay >= 0")
        if random_delay is not None:
            lo, hi = (int(x) for x in random_delay)
            if not 0 <= lo <= hi:
                raise ValueError("delayed cue: random_delay (lo, hi) with 0 <= lo <= hi")
            random_delay = (lo, hi)
        self.random_delay = random_delay
        self.correct_reward, self.wrong_reward = float(correct_reward), float(wrong_reward)
        self.segment_trials, self.noise = int(segment_trials), float(noise)
        # pixel value of the go frame (its Poisson rate relative to a full pixel): < 1 is a weaker go signal that drives
        # the network without saturating it; 0: no go signal at all (the judged move comes at its fixed time unannounced,
        # so the network has to keep the answer available rather than recall it on a cue)
        self.go_level = float(go_level)
        if not 0.0 <= self.go_level <= 1.0:
            raise ValueError("delayed cue: 0 <= go_level <= 1")
        # reversal learning: every `reverse_every` trials the cue -> answer mapping shifts by one (k = 2: swaps), so
        # the correct answer for cue j is (j + shift) mod k; shift counts the reversals so far
        self.reverse_every = None if reverse_every is None else int(reverse_every)
        if self.reverse_every is not None and self.reverse_every < 1:
            raise ValueError("delayed cue: reverse_every >= 1")
        self.shift = 0
        # distractor: at move `distractor_at` of the delay (1..delay) a second cue is shown, drawn at random (it matches
        # the target half the time for k = 2) and drawn exactly like a cue; only its position marks it: the answer is
        # still the FIRST cue of the trial (a memory that keeps the latest cue is at chance)
        self.distractor_at = None if distractor_at is None else int(distractor_at)
        if self.distractor_at is not None:
            if random_delay is not None:
                raise ValueError("delayed cue: distractor_at needs a fixed delay")
            if not 1 <= self.distractor_at <= self.delay:
                raise ValueError("delayed cue: 1 <= distractor_at <= delay")
        self.distractor = None
        self.xor = bool(xor)
        if self.xor and (self.k != 2 or self.distractor_at is not None or cue_reward is not None):
            raise ValueError("delayed cue: xor needs k 2, no distractor and no cue_reward")
        self.cue2 = -1
        if grow_delay is not None:
            grow_delay = dict(grow_delay)
            unknown = set(grow_delay) - {"threshold", "max", "step", "window"}
            if unknown:
                raise ValueError(f"delayed cue: grow_delay keys are threshold, max, step, window (not {sorted(unknown)})")
            grow_delay = {"threshold": float(grow_delay.get("threshold", 0.75)), "max": int(grow_delay.get("max", 16)),
                          "step": int(grow_delay.get("step", 1)), "window": int(grow_delay.get("window", 200))}
            if grow_delay["window"] < 1:
                raise ValueError("delayed cue: grow_delay window >= 1")
            if random_delay is not None or self.distractor_at is not None:
                raise ValueError("delayed cue: grow_delay needs a fixed delay and no distractor")
            if grow_delay["step"] < 1 or grow_delay["max"] < self.delay or not 0 < grow_delay["threshold"] <= 1:
                raise ValueError("delayed cue: grow_delay needs step >= 1, max >= delay, 0 < threshold <= 1")
        self.grow_delay = grow_delay
        if cue_reward is not None:
            cue_reward = [None if v is None else float(v) for v in cue_reward]   # None: judged by the action
            if cue_reward_shuffle and None in cue_reward:
                raise ValueError("delayed cue: cue_reward_shuffle needs a reward for every cue")
            if len(cue_reward) != self.k:
                raise ValueError("delayed cue: cue_reward needs one reward per cue")
            if grow_delay is not None or reverse_every is not None:
                raise ValueError("delayed cue: cue_reward takes no grow_delay or reverse_every")
        elif cue_reward_shuffle:
            raise ValueError("delayed cue: cue_reward_shuffle needs cue_reward")
        self.cue_reward, self.cue_reward_shuffle = cue_reward, bool(cue_reward_shuffle)
        if cue_reward_random is not None:
            if cue_reward is None or len(cue_reward_random) != self.k:
                raise ValueError("delayed cue: cue_reward_random needs cue_reward and one amplitude per cue")
            cue_reward_random = [float(v) for v in cue_reward_random]
        self.cue_reward_random = cue_reward_random
        self.seg_corrects = 0
        self.delay_log = []
        self.recent = []                    # grow_delay: outcomes (1/0) of the trials at the current delay
        self.rng = np.random.default_rng(seed)
        self.trials = self.corrects = 0
        self.snake, self.done = [None], False
        self._new_trial()

    def _new_trial(self):
        self.cue = int(self.rng.integers(self.k))
        if self.xor:
            self.cue2 = int(self.rng.integers(self.k))
        self.distractor = None if self.distractor_at is None else int(self.rng.integers(self.k))
        self.trial_delay = (self.delay if self.random_delay is None
                            else int(self.rng.integers(self.random_delay[0], self.random_delay[1] + 1)))
        self.phase = 0                      # move index within the trial: 0 = cue, 1..delay = delay, delay + 1 = go
        self.obs = self._render()

    @property
    def go(self):
        """The judged move: the cue's own move when delay is 0, otherwise the move after the delay."""
        return self.phase == (self.trial_delay + 1 if self.trial_delay > 0 else 0)

    def _render(self):
        h, w, _ = self.inp_shape
        frame = np.zeros((h, w, 3))
        shown = (self.cue if self.phase == 0 else
                 self.distractor if (self.distractor_at is not None and self.phase == self.distractor_at) else None)
        if shown is not None:               # the cue, or the distractor (drawn identically)
            if self.xor and self.phase == 0:   # xor: A on channel 1, B on channel 2, together; a 0 shows nothing
                frame[:, :, 1] = float(self.cue)
                frame[:, :, 2] = float(self.cue2)
            elif self.k <= 2:
                frame[:, :, 1 + shown] = 1.0
            else:                           # k bands across the width, channels 1 and 2 together
                edges = np.linspace(0, w, self.k + 1).round().astype(int)
                frame[:, edges[shown]:edges[shown + 1], 1:3] = 1.0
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

    def step(self, action):
        if self.done:
            raise Exception("Environment needs reset. Call env.reset().")
        if self.wait_count > 0:
            self.wait_count -= 1
            return self.obs, 0.0, False
        self.wait_count = self.wait_inc
        reward = 0.0
        self.last_move = (self.cue, self.phase, self.trial_delay, float(self.go), self.trials, self.shift, self.cue2)
        if (self.go and self.cue_reward is not None
                and (self.cue_reward_shuffle or self.cue_reward[self.cue] is not None)):   # set by the cue, not the action
            j = int(self.rng.integers(self.k)) if self.cue_reward_shuffle else self.cue
            reward = self.cue_reward[j]
            if self.cue_reward_random is not None and self.cue_reward_random[j] != 0.0:   # an unpredictable outcome
                reward += self.cue_reward_random[j] * (1.0 if self.rng.random() < 0.5 else -1.0)
            ok = reward > 0
        elif self.go:                       # the judged answer
            target = self.cue ^ self.cue2 if self.xor else self.cue
            ok = int(action) == (target + self.shift) % self.k
            reward = self.correct_reward if ok else self.wrong_reward
        if self.go:
            self.corrects += ok
            self.seg_corrects += ok
            if self.grow_delay is not None:
                self.recent.append(int(ok))
                del self.recent[:-self.grow_delay["window"]]
            self.trials += 1
            if self.reverse_every is not None and self.trials % self.reverse_every == 0:
                self.shift += 1
            if ok:
                self.snake.append(None)
            self._new_trial()
            self.done = self.trials % self.segment_trials == 0
            if self.done:
                self.seg_corrects = 0
                g = self.grow_delay
                if (g is not None and self.delay < g["max"] and len(self.recent) >= g["window"]
                        and np.mean(self.recent) >= g["threshold"]):
                    acc = float(np.mean(self.recent))
                    self.delay = min(self.delay + g["step"], g["max"])
                    self.trial_delay = self.delay       # the trial just drawn (still at its cue move) uses it too
                    self.recent = []
                    self.delay_log.append((self.trials, self.delay))
                    print(f"delayed cue: accuracy {acc:.2f} over the last {g['window']} trials >= {g['threshold']:.2f}"
                          f" at trial {self.trials}: delay -> {self.delay}", flush=True)
        else:
            self.phase += 1
            self.obs = self._render()
        return self.obs, reward, self.done

    def probe_variables(self):
        """The move that has just ended (the probe samples right after a decision): cue, phase, delay, go, trial."""
        return getattr(self, "last_move", (self.cue, self.phase, self.trial_delay, float(self.go), self.trials, self.shift,
                                           self.cue2))

    def img(self, scale=10):
        return np.kron((self.obs * 255).astype(np.uint8), np.ones((scale, scale, 1), dtype=np.uint8))
