# rl: online RL with spiking networks

`rl` trains spiking agents online with the ml_genn e-prop compilers (`ml_genn.compilers.eprop`). Each environment step
is one move. Between moves the network integrates its input for `move_steps` simulation steps.

```
python rl/run.py                          # train, with the live viewers
python rl/run_headless.py                 # train without viewers (sweeps, queues)
RL_CONFIG=job.json python rl/run_headless.py
python rl/run_queue.py run queues/x.json  # a sequential, resumable queue (also: status, reset)
```

Commands are run from `examples/eprop`. Outputs go to `outputs/` in the working directory.

## Configuration

`rl/config.py` holds the defaults and documents every key. This machine's own settings go in
`rl/local_config.py`, which is not in git (start from `local_config.example.py`). A job's JSON file (`RL_CONFIG`)
overrides both. Each override replaces a whole top-level key: a job that changes `headless` or `hidden_rule` must
give the complete dict.

The environment is chosen with `"env"`:

```json
{"env": {"type": "arm", "joint_speed": 0.02, "wrappers": {"memory": {"...": "..."}}}}
```

| type | environment | actions |
|---|---|---|
| `snake` (default) | Snake with an egocentric camera (`board_size`, `visible_range`) | 4 directions |
| `selection` | go / no-go candidate selection | commit / skip |
| `reach` | point reaching | 2 |
| `arm`, `coins`, `shooter`, `arena` | two-link arm: reaching and its tasks (per-step control) | 4 / 8 motor pools |
| `pong`, `atari` | Pong, Atari via gymnasium/ALE (per-step control) | the game's |
| `tic_tac_toe`, `connect_four` | board games against a built-in opponent | 9 / 7 cells |
| `door_key_mnist` | grid memory task with MNIST-labelled doors | 4 |
| `continuous_food` | foraging with a velocity, as 4 discrete headings | 4 |

Wrappers apply in a fixed order: `memory`, `cued_foraging`, `replay`, `switch`. The legacy top-level keys
(`"selection"`, `"arm"`, `"memory"`, ...) still work.

## Layout

| path | contents |
|---|---|
| `run.py`, `run_headless.py`, `run_queue.py` | the runner, its headless entry point, the queue |
| `config.py`, `local_config.py` | hyperparameters |
| `envs/` | the environments; `make_env`, `num_actions`; `games.py` adapts the other games |
| `agent/` | network builder (`network.py`), motor decoding (`motor.py`), CNN head, inhibition normaliser, rewiring |
| `monitors.py` | neuron and policy monitors, probe recorder |
| `utils/` | device-memory estimate, drift check, trace logger, performance visualiser |
| `tools/` | analyses and searches: probes, layer dimensionality, reservoir and architecture search, activity cost, arm replays, arena play |
| `tests/` | tests of the environments, monitors and network builder |

## Adding an environment

An environment needs four things:

- `reset() -> obs`, where `obs` is an (H, W, C) image in [0, 1].
- `step(action) -> (obs, reward, done)`, called on every simulation step.
- `wait_count` / `wait_inc` for move timing.
- optionally, `img(scale)` for the viewers.

Register it in `envs/games.py` (`make_game`, with `num_actions` and `per_step`), and add its name to `_GAMES` in
`config.py`.
