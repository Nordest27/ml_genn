# Morning notes, 2026-11-23

## 05:07: intrinsic-plasticity runs (20L, ours, all plastic, lr 1e-6, 5M steps, one seed each)

Each cell is one 1M-step bin: apples/ep · apples per 100 moves · firing rate.

| run | 0–1M | 1–2M | 2–3M | 3–4M | 4–5M |
|---|---|---|---|---|---|
| no IP (`deep20b_event`) | 0.34·3.7·17.2 | 0.76·5.0·19.1 | 1.09·5.8·19.4 | 1.27·7.1·19.4 | 1.43·8.8·19.5 |
| eta 2e-6, target 0.02 | 0.34·3.8·15.7 | 0.53·4.1·14.1 | 0.63·4.4·11.7 | 0.66·5.0·10.4 | 0.81·5.9·10.0 |
| eta 2e-6, target 0.03 | 0.37·3.7·18.0 | 0.81·5.0·19.3 | 1.25·7.5·17.2 | 1.43·8.8·16.2 | 1.45·9.7·15.4 |
| **eta 2e-6, target 0.045** | 0.37·3.7·21.5 | 0.77·4.5·26.4 | 1.23·7.1·25.4 | **1.67·10.0·24.7** | **1.86·10.9·24.6** |
| eta 1e-5, target 0.03 | 0.37·3.8·16.0 | 0.61·4.0·14.1 | 0.79·4.5·13.8 | 1.06·5.9·13.8 | 1.20·7.4·13.7 |

End of run, per layer, for L1 / L5 / L10 / L15 / L20:

| run | dead E fraction | E rate (Hz) |
|---|---|---|
| no IP | 0.00 / 0.41 / 0.63 / 0.71 / 0.72 | 25.8 / 11.6 / 16.9 / 23.4 / 26.9 |
| IP 0.045 | 0.00 everywhere | 10.8 / 10.2 / 21.9 / 34.9 / 50.0 |

- **All IP runs revive the deep layers:** 0% dead everywhere, and each layer's Psi sits at its target.
- **Target 0.045 is the best.** In the 4–5M bin it gets +30% apples/ep and +24% apples per 100 moves over no IP. It is still climbing, and the overall rate is flat at about 25.
- **Low targets hurt.** Target 0.02 is worse than no IP: it lowers the rates, and the network goes too quiet.
- **eta 1e-5 is worse than 2e-6 at the same target**, as you suspected.
- **Caveat:** these are single seeds.

**Queue change.** I set `intrinsic_plasticity` to `{"eta": 2e-6, "psi_target": 0.045, "decay": 0.999, "max_bias": 1.0}` in every job that hadn't started:
- `lr20_all3e-7`, `lr20_slowhid_fasthead`, `lr20_hid3e-6_last2slow`, `lr20_hid1e-5_last2slow`
- all 12 `*_long` jobs

`lr20_last2slow` was already running (its retry, with IP off), so I left it.

The queue before this change is backed up at
`/tmp/claude-1000/-mnt-c-Users-norde-Projects-ml-genn/143dd2d7-df20-4b31-a459-7983211d0434/scratchpad/deep_queue_backup_0507.json`.

Worth testing next, not queued: a higher target (0.06) at eta 2e-6, since the trend 0.02 < 0.03 < 0.045 hasn't peaked yet. The old 0.07 target failed, but that was at eta 1e-5.

## 07:53: learning-rate runs (20L, ours, 5M steps, one seed each)

Same cells as above: apples/ep · apples per 100 moves · firing rate.

| run | IP | 3–4M | 4–5M | dead E fraction, L5 / L10 / L15 / L20 | E rate (Hz), L5 / L10 / L15 / L20 |
|---|---|---|---|---|---|
| 1e-6 everywhere (`deep20b_event`) | off | 1.27·7.1·19.4 | 1.43·8.8·19.5 | 0.41 / 0.63 / 0.71 / 0.72 | 12 / 17 / 23 / 27 |
| `lr20_last2slow`: hidden 1e-6, L19–20 1e-7 | off | 1.46·9.7·18.5 | 1.58·10.9·18.5 | 0.40 / 0.65 / 0.72 / 0.78 | 11 / 16 / 22 / 25 |
| **1e-6 everywhere (`ip20_eta2e-6_target045`)** | on | 1.67·10.0·24.7 | **1.86·10.9·24.6** | 0 everywhere | 10 / 22 / 35 / 50 |
| `lr20_all3e-7`: 3e-7 everywhere, motor pools included | on | 0.55·4.1·24.0 | 0.68·4.7·23.5 | 0 everywhere | 10 / 21 / 32 / 46 |
| `lr20_slowhid_fasthead`: hidden 3e-7, motor pools and value 1e-6 | on | 1.16·6.4·24.2 | 1.46·7.8·23.4 | 0 everywhere | 10 / 21 / 33 / 47 |
| `lr20_hid3e-6_last2slow`: L1–18 3e-6, L19–20 1e-7 | on | 1.22·8.3·30.7 | 1.17·8.1·31.8 | 0 everywhere | 16 / 29 / 42 / 57 |
| `lr20_hid1e-5_last2slow`: L1–18 1e-5, L19–20 1e-7 (3.7M, running) | on | 0.26·3.4·34.4 | – | 0 everywhere | 23 / 31 / 42 / 45 |

With IP on:
- **1e-6 everywhere remains the best setting.**
- **Upstream learning helps.** With the hidden layers slowed to 3e-7, apples/ep drops from 1.86 to 1.46.
- **The motor pools need about 1e-6.** At 3e-7 everywhere, the run barely learns.
- **Stronger upstream rates hurt.** At 3e-6 the run plateaus and its rate climbs (25 → 32). At 1e-5 it doesn't learn at all.
- **So with all neurons alive, 1e-6 is close to right.** The "under-stepped" reading was mostly the dead deep layers.

With IP off, slowing L19–20 to 1e-7 gives a modest gain (1.43 → 1.58).

IP on, plus L19–20 at 1e-7, is untested. It isn't clearly better on current evidence, so **the long runs were left as they are:** IP eta 2e-6, target 0.045, lr 1e-6, already set at 05:07.

Candidates for the next round:
- IP 0.045 with L19–20 at 1e-7
- IP target 0.06 at eta 2e-6
- e-prop with IP 0.045, for a fair comparison
