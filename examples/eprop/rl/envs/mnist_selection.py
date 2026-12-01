"""MNISTSelectionEnv: go / no-go candidate selection on MNIST digits (SelectionEnv with digit images as candidates)."""
import numpy as np

from .selection import SelectionEnv

_CACHE = {}


def load_mnist(train=True):
    """(images uint8 (N, 28, 28), labels (N,)) of the MNIST training or test set, downloaded once by the `mnist`
    package (as door_key_mnist does) and kept in memory. Tests replace this function."""
    if train not in _CACHE:
        import mnist
        mnist.datasets_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
        _CACHE[train] = ((mnist.train_images(), mnist.train_labels()) if train
                         else (mnist.test_images(), mnist.test_labels()))
    return _CACHE[train]


class MNISTSelectionEnv(SelectionEnv):
    """Candidate selection with MNIST digits: each move shows one digit image; action 0 commits (a target digit:
    `good_reward`, any other digit: `bad_reward`, and the episode ends), any other action skips to the next candidate;
    skipping all `n_candidates` ends the episode with `none_reward`. Same interface, rewards and logging as
    SelectionEnv (`snake` grows by one on a good commit).

    Difficulty knobs (from easy to hard):
      digits       the digits that can appear (default all ten); e.g. [0, 1] for 0-vs-1
      targets      the target digits (default [0]); a category such as [0, 2, 4, 6, 8] is harder than one digit
      n_per_class  use only the first n images of each digit (small n: a few fixed exemplars, nearly a lookup;
                   None: every image of the set)
      p_good       probability that a candidate is a target digit (decoupled from the class frequencies)
      noise        pixel flip probability on the (resized, [0, 1]) image
    `switch_moves` / `targets_after`: every that many decisions the targets change to the next set (cycling through
    [targets] + targets_after), a reversal test; targets_after is required with (and only used with) switch_moves. The image (28 x 28) is resized to the input's height x width (area
    interpolation) and written into `channels`: "all" (the same image in every channel) or one channel index.
    `ctype` is the shown digit."""

    def __init__(self, wait_inc, inp_shape, n_candidates=8, targets=(0,), digits=None, n_per_class=None, p_good=0.5,
                 good_reward=1.0, bad_reward=-1.0, none_reward=0.0, noise=0.0, train=True, seed=None,
                 switch_moves=None, targets_after=None, channels="all"):
        digits = list(range(10)) if digits is None else [int(d) for d in digits]
        if switch_moves is not None and not targets_after:
            raise ValueError("mnist selection: switch_moves needs targets_after (the target sets to switch to)")
        after = targets_after if switch_moves is not None else ()     # only used with switches
        sets = [[int(t) for t in targets]] + [[int(t) for t in s] for s in after]
        for s in sets:
            if not s or any(t not in digits for t in s) or len(set(digits) - set(s)) == 0:
                raise ValueError("mnist selection: every target set needs digits from `digits` and at least one "
                                 "non-target digit left")
        if not 0.0 < float(p_good) < 1.0:
            raise ValueError("mnist selection: p_good in (0, 1)")
        if channels != "all" and not 0 <= int(channels) < int(inp_shape[2]):
            raise ValueError("mnist selection: channels 'all' or a channel index of the input")
        # the parent's bookkeeping: its feature patterns are unused; required / required_sets hold the target sets
        super().__init__(wait_inc, inp_shape, n_candidates=n_candidates, features=1, required=(0,), p=0.5,
                         good_reward=good_reward, bad_reward=bad_reward, none_reward=none_reward, noise=noise,
                         seed=seed, switch_moves=switch_moves, required_after=())
        self.required, self.required_sets = sets[0], sets
        self.digits, self.p_good, self.channels = digits, float(p_good), channels
        images, labels = load_mnist(bool(train))
        self.index_by_digit = {}
        for d in digits:
            idx = np.flatnonzero(np.asarray(labels) == d)
            if n_per_class is not None:
                idx = idx[:int(n_per_class)]
            if len(idx) == 0:
                raise ValueError(f"mnist selection: no images of digit {d}")
            self.index_by_digit[d] = idx
        self.images = images
        self.digit = None

    def _render(self, img):
        import cv2
        h, w, c = self.inp_shape
        x = cv2.resize(np.asarray(img, np.float32) / 255.0, (w, h), interpolation=cv2.INTER_AREA)
        frame = np.zeros((h, w, c))
        if self.channels == "all":
            frame[:] = x[:, :, None]
        else:
            frame[:, :, int(self.channels)] = x
        return np.clip(frame, 0.0, 1.0)

    def _draw(self):
        if self.rng.random() < self.p_good:
            pool = self.required
        else:
            pool = [d for d in self.digits if d not in self.required]
        self.digit = int(self.rng.choice(pool))
        frame = self._render(self.images[int(self.rng.choice(self.index_by_digit[self.digit]))])
        if self.noise > 0:
            flips = self.rng.random(frame.shape) < self.noise
            frame = np.where(flips, 1.0 - frame, frame)
        self.obs = frame
        self.present = None

    @property
    def ctype(self):
        return self.digit

    @property
    def good(self):
        return self.digit in self.required
