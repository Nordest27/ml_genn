# Spike / latch selection toys (2026-12-06/07)

- `write_toy.py`: one shared memory slot; the held write is the action (latch_write idea).
- `elig_toy.py`: LatchLIF-like units; which tag for latch_write (ZFilter vs gate eligibility, centred or not).
- `alif_toy.py`: "was it worth firing" on ALIF: e-prop eligibility with epsA written into a long trace only at
  spikes, delayed reward, per-spike cost, drift / noise homeostat / rate homeostat as candidate generators.
- `noise_toy.py`: alif_toy + noise populations (Bernoulli or telegraph "stochastic latch" units), event-only or
  score credit, per-event noise cost, cross-trial noise traces with a slow baseline, noise-off test (`--np_stop`),
  spike cost scaled by mean |delta| (`--cost_absd`).
- `run_noise_toy.sh NAME SEED D ARGS...`: the shared base used for the overnight runs.
