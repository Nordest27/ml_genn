"""SelectionEnv: go / no-go candidate selection."""
import numpy as np

class SelectionEnv:
    """Candidate selection: a go / no-go categorical decision inside the RL loop ("does this instance have what we
    want?"), the simplest test of learning a choice without a defined policy.

    An episode presents up to `n_candidates` candidates, one per move. A candidate has `features` binary features
    (each present with probability p; a list gives one probability per feature), drawn as a fixed random pixel pattern in its own region of the frame (region j:
    quadrant j for 4 features; channel j mod 3), with `noise` pixel flips. A candidate is good iff all `required`
    features are present (default: features 0 and 1, a conjunction). At the end of each candidate's move the agent
    decides: action 0 commits (good: `good_reward`, bad: `bad_reward`, and the episode ends), any other action skips
    to the next candidate. Skipping them all ends the episode with `none_reward`. Exposes the Snake interface the
    training loop uses (wait_count / wait_inc, snake, img); `snake` grows by one on a good commit, so the logged
    length is 1 for a correct choice.

    `switch_moves`: every that many decisions the required features change to the next set in `required_after`
    (cycling through [required] + required_after), so the correct action flips for some candidate types (`switches`
    counts the changes). `ctype` is the shown candidate's type, sum_j present_j 2^j.

    `commit_types` / `skip_types` (lists of candidate types) switch to the contingency table used to test whether a
    rewarded candidate action is reinforced: a commit on a type in `commit_types` or a skip on a type in `skip_types`
    gets `table_reward` (negative: a punishment), everything else 0 (`reward_delay` d > 0: paid d decisions later, the
    rest at the episode end); no decision ends the episode (it ends after
    `n_candidates`), so the two actions differ only in their reward. `good` is then "the type is in commit_types"."""

    def __init__(self, wait_inc, inp_shape, n_candidates=8, features=4, required=(0, 1), p=0.5, good_reward=1.0,
                 bad_reward=-1.0, none_reward=0.0, noise=0.05, seed=None, switch_moves=None, required_after=((2, 3),),
                 commit_types=None, skip_types=None, table_reward=1.0, reward_delay=0, show_previous=None):
        self.table = None if commit_types is None and skip_types is None else (
            {int(t) for t in (commit_types or ())}, {int(t) for t in (skip_types or ())})
        self.table_reward = float(table_reward)
        self.reward_delay = int(reward_delay)              # table mode: a decision's reward is paid reward_delay decisions
        self.reward_queue = []                             # later (other decisions in between); the rest at the episode end
        # show_previous (2026-12-21, for reward_delay): "action" - an efference copy of the last action (commit) drawn in
        # channels the features do not use; "action_candidate" - also the last candidate's features (full information)
        if show_previous not in (None, "action", "action_candidate"):
            raise ValueError("selection: show_previous must be None, 'action' or 'action_candidate'")
        self.show_previous = show_previous
        self.prev_action, self.prev_present = None, None
        self.wait_inc, self.wait_count = int(wait_inc), int(wait_inc)
        self.inp_shape = tuple(inp_shape)
        self.n_candidates, self.features, self.noise = int(n_candidates), int(features), float(noise)
        self.p = (np.full(self.features, float(p)) if np.ndim(p) == 0 else np.asarray(p, dtype=float))   # per-feature list: rare features
        if self.p.shape != (self.features,):
            raise ValueError("selection: p must be a float or one probability per feature")
        self.required = [int(j) for j in required]
        if not self.required or max(self.required) >= self.features:
            raise ValueError("selection: required must name features 0 .. features - 1")
        self.good_reward, self.bad_reward, self.none_reward = float(good_reward), float(bad_reward), float(none_reward)
        self.rng = np.random.default_rng(seed)
        self.required_sets = [list(self.required)] + [[int(j) for j in r] for r in required_after]
        if any(not r or max(r) >= self.features for r in self.required_sets):
            raise ValueError("selection: required_after must name features 0 .. features - 1")
        self.switch_moves = None if switch_moves is None else int(switch_moves)
        self.moves, self.switches = 0, 0
        h, w, c = self.inp_shape
        side = int(np.ceil(np.sqrt(self.features)))
        rh, rw = h // side, w // side
        pattern_rng = np.random.default_rng(12345)        # the feature patterns are fixed across runs
        self.patterns = np.zeros((self.features, h, w, c))
        for j in range(self.features):
            y0, x0 = (j // side) * rh, (j % side) * rw
            self.patterns[j, y0:y0 + rh, x0:x0 + rw, j % c] = pattern_rng.random((rh, rw)) < 0.5
        # previous-candidate patterns (feature j in quadrant j, channel (j + 1) mod c) and the last-commit pattern
        # (quadrant 0, channel 2 mod c): channels the current features do not use when c >= 3
        self.prev_patterns = np.zeros((self.features, h, w, c))
        for j in range(self.features):
            y0, x0 = (j // side) * rh, (j % side) * rw
            self.prev_patterns[j, y0:y0 + rh, x0:x0 + rw, (j + 1) % c] = pattern_rng.random((rh, rw)) < 0.5
        self.commit_pattern = np.zeros((h, w, c))
        self.commit_pattern[0:rh, 0:rw, 2 % c] = pattern_rng.random((rh, rw)) < 0.5
        self.snake, self.done, self.index, self.present, self.obs = [None], False, 0, None, None
        self.won = False

    def _draw(self):
        self.present = self.rng.random(self.features) < self.p
        frame = self.patterns[self.present].sum(axis=0)
        if self.show_previous is not None and self.prev_action is not None:
            if self.prev_action == 0:
                frame = frame + self.commit_pattern
            if self.show_previous == "action_candidate":
                frame = frame + self.prev_patterns[self.prev_present].sum(axis=0)
        frame = np.clip(frame, 0.0, 1.0)
        flips = self.rng.random(frame.shape) < self.noise
        self.obs = np.where(flips, 1.0 - frame, frame)

    @property
    def ctype(self):
        return int((self.present * (2 ** np.arange(self.features))).sum())

    @property
    def good(self):
        if self.table is not None:
            return self.ctype in self.table[0]
        return bool(self.present[self.required].all())

    def reset(self):
        self.snake, self.done, self.index = [None], False, 0
        self.reward_queue = []
        self.prev_action, self.prev_present = None, None
        self.wait_count = self.wait_inc
        self._draw()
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
        good = self.good                                   # judged by the rule in force when the candidate was shown
        self.moves += 1
        if self.table is not None:                         # contingency table: reward by (type, action), no early end
            hit = self.ctype in self.table[0 if int(action) == 0 else 1]
            self.prev_action, self.prev_present = int(action), self.present.copy()
            self.index += 1
            self.done = self.index >= self.n_candidates
            if not self.done:
                self._draw()
            r = self.table_reward if hit else 0.0
            if self.reward_delay > 0:
                self.reward_queue.append(r)
                r = self.reward_queue.pop(0) if len(self.reward_queue) > self.reward_delay else 0.0
                if self.done:                              # pay what is still owed at the episode end
                    r += sum(self.reward_queue)
                    self.reward_queue = []
            return self.obs, r, self.done
        if self.switch_moves and self.moves % self.switch_moves == 0:
            self.switches += 1
            self.required = self.required_sets[self.switches % len(self.required_sets)]
        if int(action) == 0:                               # commit to the candidate shown during the last move
            self.done = True
            if good:
                self.snake.append(None)
            return self.obs, self.good_reward if good else self.bad_reward, True
        self.index += 1                                    # skip
        if self.index >= self.n_candidates:
            self.done = True
            return self.obs, self.none_reward, True
        self._draw()
        return self.obs, 0.0, False

    def img(self, scale=10):
        return np.kron((self.obs * 255).astype(np.uint8), np.ones((scale, scale, 1), dtype=np.uint8))
