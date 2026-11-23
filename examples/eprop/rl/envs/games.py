"""The other games (Pong, tic-tac-toe, connect four, Atari, DoorKey-MNIST, continuous food) for the runner.

    "env": {"type": "pong" | "tic_tac_toe" | "connect_four" | "atari" | "door_key_mnist" | "continuous_food",
            **the game's own constructor arguments}

`make_game(spec, wait_inc)` returns the game ready for the runner: `wait_count` / `wait_inc` timing (a move lasts
`wait_inc` steps), `num_actions`, and `per_step` (True: the game advances and the policy decides every step, as the
arm does; the move only sets the cadence of the logs and frames). Games imported lazily (gymnasium, MNIST).
"""
import numpy as np


class PerStep:
    """A game that advances every call (Pong, Atari) with the runner's move cadence: `wait_count` cycles through
    wait_inc .. 0 for the per-move bookkeeping, as ArmEnv's does; it never holds the game."""
    per_step = True

    def __init__(self, env, wait_inc, num_actions):
        self.env, self.wait_inc, self.wait_count, self.num_actions = env, int(wait_inc), int(wait_inc), num_actions

    def reset(self):
        self.wait_count = self.wait_inc
        return self.env.reset()

    def step(self, action):
        obs, reward, done = self.env.step(int(action))
        boundary = self.wait_count == 0
        self.wait_count = self.wait_inc if boundary else self.wait_count - 1
        return obs, reward, done

    def img(self, scale=4):
        return self.env.img(scale) if hasattr(self.env, "img") else self.env.render()

    def __getattr__(self, name):          # everything else from the game
        return getattr(self.env, name)


class HeadingActions:
    """Discrete headings for a game that takes a 2-D velocity (continuous food): action 0 left, 1 up, 2 right,
    3 down, each a unit vector times `speed` (the population-vector decoding of the old script, quantised)."""
    VECTORS = np.array([[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, -1.0]], dtype=np.float32)
    per_step = False
    num_actions = 4

    def __init__(self, env, speed=1.0):
        self.env, self.speed = env, float(speed)

    def step(self, action):
        return self.env.step(self.speed * self.VECTORS[int(action)])

    @property
    def wait_count(self):                 # the game's own move timer (the runner sets it after a reset)
        return self.env.wait_count

    @wait_count.setter
    def wait_count(self, value):
        self.env.wait_count = value

    def __getattr__(self, name):
        return getattr(self.env, name)


def _per_move(env, num_actions):
    env.per_step = False
    env.num_actions = num_actions
    return env


def make_game(spec, wait_inc):
    spec = dict(spec)
    kind = spec.pop("type")
    if kind == "pong":
        from .pong import PongEnv
        env = PongEnv(**spec)
        return PerStep(env, wait_inc, env.n_actions)
    if kind == "atari":
        from .atari import AtariEnv
        env = AtariEnv(**spec)
        return PerStep(env, wait_inc, env.n_actions)
    if kind == "tic_tac_toe":
        from .tic_tac_toe import TicTacToeEnv, NUM_ACTIONS
        return _per_move(TicTacToeEnv(wait_inc=wait_inc, **spec), NUM_ACTIONS)
    if kind == "connect_four":
        from .connect_four import ConnectFourEnv, NUM_ACTIONS
        return _per_move(ConnectFourEnv(wait_inc=wait_inc, **spec), NUM_ACTIONS)
    if kind == "door_key_mnist":
        from .door_key_mnist import DoorKeyMNISTMemoryEnv
        return _per_move(DoorKeyMNISTMemoryEnv(wait_inc=wait_inc, **spec), len(DoorKeyMNISTMemoryEnv.ACTIONS))
    if kind == "continuous_food":
        from .continuous_food import ContinuousFoodEnv
        speed = spec.pop("speed", 1.0)
        return HeadingActions(ContinuousFoodEnv(wait_inc=wait_inc, **spec), speed)
    raise KeyError(f"env: unknown game {kind!r}")


GAME_TYPES = ("pong", "atari", "tic_tac_toe", "connect_four", "door_key_mnist", "continuous_food")
