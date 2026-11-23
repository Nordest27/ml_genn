"""The environments, and `make_env`, which builds the one a config asks for.

Interface the runner uses (the convention every environment here follows):

    obs = env.reset()                      # an image (H, W, C) in [0, 1] (the input layer's rates)
    obs, reward, done = env.step(action)   # called every simulation step
    env.wait_count, env.wait_inc           # a move lasts wait_inc steps; step() acts when wait_count reaches 0
    env.img(scale)                         # an RGB frame for the viewers (optional)

Optional attributes, read when present: `cue`, `ctype`, `good`, `switches`, `snake`, `dir_idx`, `move_info`,
`exhausted`, `won`, `env_probs(probs)`.

A config names its environment either with the "env" key, {"type": <name>, **its parameters} with optional
"wrappers": {"memory": {...}, "cued_foraging": {...}, "replay": {...}, "switch": {...}}, or with the legacy
top-level keys ("selection", "reach", "arm" with "task", "memory", "cued_foraging", "replay", "switch").
rl.config translates the "env" form into the legacy keys, so both run the same code.
"""
from .snake import SnakeEnv
from .selection import SelectionEnv
from .reach import ReachEnv
from .arm import ArmEnv
from .coin_gaze import CoinGazeEnv
from .shooter import ShooterEnv
from .arena import ArenaEnv
from .memory import MemoryEnv
from .cued_foraging import CuedForagingEnv
from .replay import ReplayEnv
from .switching import SwitchingEnv, MANGLES

# arm tasks (HP["arm"]["task"]); no task = reaching
ARM_TASKS = {"coins": CoinGazeEnv, "shooter": ShooterEnv, "arena": ArenaEnv}

# base environments selectable with {"env": {"type": ...}}; the arm family maps onto HP["arm"]
BASE_TYPES = ("snake", "selection", "reach", "arm", "coins", "shooter", "arena")
WRAPPER_TYPES = ("memory", "cued_foraging", "replay", "switch")


def num_actions(hp, vector_decoder=False):
    """The policy outputs (motor pools) the configured environment needs: the arm tasks 8 (body x / y and gaze or aim
    x / y, as pool pairs), selection 2 (commit / skip), reach 2, the vector decoder 2 (left / right pools), the
    arm's reaching task 4 (flexor / extensor per joint), Snake 4 (absolute directions). The games declare their own."""
    if hp["arm"] and hp["arm"].get("task") in ARM_TASKS:
        return 8
    if hp["selection"] or hp["reach"] or vector_decoder:
        return 2
    return 4


def make_env(hp, wait_inc, input_shape, snake_kwargs, switch_log_path=None, on_base=None, game=None):
    """The environment of config `hp`: the base environment, then the wrappers in a fixed order (memory, cued
    foraging, replay, task switches). `snake_kwargs`: SnakeEnv's arguments (board, camera). `on_base(env)` is called
    with the base environment before wrapping (the move log attaches there). `game`: an already built game
    (rl/envs/games.py) to use as the base environment."""
    env = SnakeEnv(**snake_kwargs) if game is None else game
    if hp["selection"]:
        env = SelectionEnv(wait_inc, input_shape, **hp["selection"])
    if hp["reach"]:
        env = ReachEnv(wait_inc, input_shape, **hp["reach"])
    if hp["arm"]:
        env = ARM_TASKS.get(hp["arm"].get("task"), ArmEnv)(wait_inc, input_shape, **hp["arm"])
    if on_base is not None:
        on_base(env)
    if hp["memory"]:
        env = MemoryEnv(env, **hp["memory"])
    if hp["cued_foraging"]:
        env = CuedForagingEnv(env, **{k: v for k, v in hp["cued_foraging"].items() if k != "cue"},
                              seed=None if hp["seed"] is None else hp["seed"] + 7)
    if hp["replay"]:
        env = ReplayEnv(env, **hp["replay"])
    if hp["switch"]:
        env = SwitchingEnv(env, **hp["switch"], wait_inc=wait_inc, log_path=switch_log_path)
    return env
