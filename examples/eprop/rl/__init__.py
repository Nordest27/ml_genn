"""Online RL with spiking networks (GeNN / ml_genn e-prop compilers): environments, agent, runner and tools.

    rl/run.py            the runner (with viewers)    rl/run_headless.py   without viewers
    rl/run_queue.py      a sequential, resumable job queue
    rl/config.py         hyperparameters (defaults; rl/local_config.py holds this machine's settings)
    rl/envs/             the environments              rl/agent/   network builder, motor decoding, heads
    rl/monitors.py       neuron / policy monitors, probe recorder
"""
