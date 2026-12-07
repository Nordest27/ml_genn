"""Monitors: hidden-neuron health (NeuronMonitor), the policy's decisions (PolicyMonitor) and the probe recorder."""
import csv
import os
from collections import deque

import numpy as np
from pygenn import SynapseMatrixConnectivity

def pseudo_derivative(v, a, beta, v_thresh, refrac):
    """psi of the ALIF e-prop rule (zero during the refractory period)."""
    psi = (1.0 / v_thresh) * 0.3 * np.maximum(0.0, 1.0 - np.abs((v - (v_thresh + beta * a)) / v_thresh))
    return np.where(refrac > 0, 0.0, psi)


class NeuronMonitor:
    def __init__(self, compiled_net, populations, labels, log_path, report_every=10000, psi_eps=0.01,
                 silent_hz=0.5, dt_ms=1.0, weights=True, score_factors=False, ip_max_bias=None):
        """populations: hidden ALIF ml_genn Populations; labels: their names in the log.
        weights: also log, per connection group into a hidden population, how far its weights have moved from
        their initial values (||W - W0|| / ||W0||), to see which layers learn when.
        score_factors: also log, per such group, the size of the adaptation part of e-prop's presynaptic factor
        ZFilter - Beta epsA at the report step: RMS(Beta epsA) / RMS(ZFilter) and the fraction of synapses
        (weighted by |ZFilter|) where the factor is negative."""
        self.net, self.pops, self.labels = compiled_net, list(populations), list(labels)
        self.report_every, self.psi_eps, self.silent_hz, self.dt_ms = int(report_every), psi_eps, silent_hz, dt_ms
        self.log_path = log_path
        self.psi_sum = [np.zeros(int(np.prod(p.shape))) for p in self.pops]
        self.spikes = [np.zeros(int(np.prod(p.shape))) for p in self.pops]
        self.vloss = [0.0 for _ in self.pops]
        self.v_sum = [np.zeros(int(np.prod(p.shape))) for p in self.pops]
        self.dead_zone = [0.0 for _ in self.pops]
        self.prev_spike_count = [None] * len(self.pops)
        self.samples, self.moves = 0, 0
        self.prev_dead = [None] * len(self.pops)
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        name_of = {p: l for p, l in zip(self.pops, self.labels)}
        self.weight_groups = []
        self.score_groups = []
        if score_factors:
            for c, sg in compiled_net.connection_populations.items():
                if not c.is_feedback and c.target() in name_of and "epsilonA" in sg.vars:
                    src = name_of.get(c.source(), c.source().name)
                    self.score_groups.append((f"{src}->{name_of[c.target()]}", sg, c.target()))
        if weights:
            for c, sg in compiled_net.connection_populations.items():
                if c.is_feedback or c.target() not in name_of:
                    continue
                sg.vars["g"].pull_from_device()
                w0 = np.asarray(sg.vars["g"].values, dtype=np.float64).copy()
                src = name_of.get(c.source(), c.source().name)
                self.weight_groups.append((f"{src}->{name_of[c.target()]}", sg, w0, np.linalg.norm(w0) + 1e-12,
                                           getattr(c, "exc_inh_sign", None)))
        cols = ["timestep", "moves", "switch"]
        for l in self.labels:
            cols += [f"{l}_dead", f"{l}_dead_silent", f"{l}_dead_firing", f"{l}_mean_psi", f"{l}_hz",
                     f"{l}_recovered", f"{l}_vloss", f"{l}_v_mean", f"{l}_v_p10", f"{l}_v_p90", f"{l}_hyper",
                     f"{l}_deadzone", f"{l}_n"]
        cols += [f"dW|{name}" for name, *_ in self.weight_groups]
        # Dale's law is not enforced during continuous training: fraction of each sign-constrained group's synapses
        # whose weight has crossed to the other sign (E source: g < 0; I source: g > 0)
        cols += [f"flip|{name}" for name, *_, sign in self.weight_groups if sign is not None]
        # net sign of each sign-constrained group, sign * sum(g) / sum|g|: 1 = every synapse keeps its population's
        # sign, 0 = the group's excitation and inhibition cancel, < 0 = the group acts with the opposite sign
        cols += [f"net|{name}" for name, *_, sign in self.weight_groups if sign is not None]
        cols += [f"epsA|{name}" for name, *_ in self.score_groups]
        cols += [f"piNeg|{name}" for name, *_ in self.score_groups]
        # intrinsic plasticity: per population with a bias, its mean and 10th / 90th percentile across neurons and
        # the fractions of neurons at the upper / lower limit (|bias| >= 99 % of max_bias)
        self.ip_max = ip_max_bias
        self.ip_pops = [(l, compiled_net.neuron_populations[p]) for l, p in zip(self.labels, self.pops)
                        if "IPBias" in compiled_net.neuron_populations[p].vars]
        for l, _ in self.ip_pops:
            cols += [f"ip|{l}_mean", f"ip|{l}_p10", f"ip|{l}_p90", f"ip|{l}_at_max", f"ip|{l}_at_min"]
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(cols)

    def _zfilter_group(self, sg):
        """GeNN fuses identical presynaptic updates: only one synapse group per source owns the ZFilter array."""
        for other in [sg] + list(self.net.connection_populations.values()):
            if other.src is sg.src and "ZFilter" in other.pre_vars and other.pre_vars["ZFilter"]._array is not None:
                return other
        raise RuntimeError(f"no synapse group owns ZFilter for {sg.name}")

    def _vars(self, pop, names):
        npop = self.net.neuron_populations[pop]
        out = []
        for n in names:
            npop.vars[n].pull_from_device()
            out.append(np.asarray(npop.vars[n].view).ravel().astype(np.float64))
        return out

    def sample(self, timestep, switch=0):
        """Call once per environment move."""
        for i, p in enumerate(self.pops):
            v, a, refrac = self._vars(p, ("V", "A", "RefracTime"))
            self.psi_sum[i] += pseudo_derivative(v, a, p.neuron.beta, p.neuron.v_thresh, refrac)
            # the voltage-regularisation loss snake.py logs for the first core population, here per population
            thr = p.neuron.v_thresh + p.neuron.beta * a
            self.vloss[i] += float(np.mean(np.maximum(v - thr, 0.0) + np.maximum(-v - thr, 0.0)))
            self.v_sum[i] += v
            # dead zone: below the range where psi > 0 (V < Beta A) but above the voltage regulariser's band
            # (V > -(Vthresh + Beta A)), not refractory: no psi-gated term and no vreg gradient acts there
            ba = p.neuron.beta * a
            self.dead_zone[i] += float(np.mean((v < ba) & (v > -(p.neuron.v_thresh + ba)) & (refrac <= 0)))
            # a neuron fired since the last sample if it is (or was recently) refractory
            self.spikes[i] += refrac > 0
        self.samples += 1
        self.moves += 1
        if self.moves % self.report_every == 0:
            self.report(timestep, switch)

    def report(self, timestep, switch):
        row = [int(timestep), self.moves, switch]
        for i, p in enumerate(self.pops):
            psi = self.psi_sum[i] / max(self.samples, 1)
            active = self.spikes[i] / max(self.samples, 1)        # fraction of samples in refractory
            refrac_ms = float(np.mean(np.atleast_1d(p.neuron.tau_refrac or 1.0)))
            hz = 1000.0 * active / max(refrac_ms, self.dt_ms)       # refractory fraction / refractory time
            dead = psi < self.psi_eps
            silent = dead & (hz < self.silent_hz)
            rec = (float(np.mean(~dead[self.prev_dead[i]])) if self.prev_dead[i] is not None
                   and self.prev_dead[i].any() else float("nan"))
            # per-neuron mean membrane potential: population mean, 10th / 90th percentile across neurons, and the
            # fraction held far below threshold (mean V < -5 thresholds: hyperpolarised by strong inhibition)
            v_mean = self.v_sum[i] / max(self.samples, 1)
            row += [dead.mean(), silent.mean(), (dead & ~silent).mean(), psi.mean(), hz.mean(), rec,
                    self.vloss[i] / max(self.samples, 1), float(v_mean.mean()), float(np.percentile(v_mean, 10)),
                    float(np.percentile(v_mean, 90)), float(np.mean(v_mean < -5.0 * p.neuron.v_thresh)),
                    self.dead_zone[i] / max(self.samples, 1), int(np.prod(p.shape))]
            self.dead_zone[i] = 0.0
            self.vloss[i] = 0.0
            self.v_sum[i][:] = 0
            self.prev_dead[i] = dead
            self.psi_sum[i][:] = 0
            self.spikes[i][:] = 0
        flips, nets = [], []
        for name, sg, w0, n0, sign in self.weight_groups:
            sg.vars["g"].pull_from_device()
            g = np.asarray(sg.vars["g"].values, dtype=np.float64)
            row.append(float(np.linalg.norm(g - w0) / n0))
            if sign is not None:
                flips.append(float(np.mean(sign * g < 0)))
                nets.append(float(sign * g.sum() / (np.abs(g).sum() + 1e-12)))
        row += flips + nets
        ratios, negs = [], []
        for name, sg, tgt in self.score_groups:
            sg.vars["epsilonA"].pull_from_device()
            zsg = self._zfilter_group(sg)
            zsg.pre_vars["ZFilter"].pull_from_device()
            eps = np.asarray(sg.vars["epsilonA"].values, dtype=np.float64)
            if sg.matrix_type & SynapseMatrixConnectivity.SPARSE:
                pre, post = np.asarray(sg.get_sparse_pre_inds()), np.asarray(sg.get_sparse_post_inds())
            else:
                pre = np.repeat(np.arange(sg.src.num_neurons), sg.trg.num_neurons)
                post = np.tile(np.arange(sg.trg.num_neurons), sg.src.num_neurons)
            zf = np.asarray(zsg.pre_vars["ZFilter"].view, dtype=np.float64).ravel()[pre]
            beta = np.broadcast_to(np.asarray(tgt.neuron.beta, dtype=np.float64).ravel(), (sg.trg.num_neurons,))[post]
            adapt = beta * eps
            ratios.append(float(np.sqrt(np.mean(adapt ** 2) / (np.mean(zf ** 2) + 1e-30))))
            negs.append(float(np.sum(np.abs(zf) * (zf - adapt < 0)) / (np.sum(np.abs(zf)) + 1e-30)))
        row += ratios + negs
        self.samples = 0
        for _, npop in self.ip_pops:
            npop.vars["IPBias"].pull_from_device()
            b = np.asarray(npop.vars["IPBias"].view, dtype=np.float64).ravel()
            m = self.ip_max if self.ip_max else max(float(np.abs(b).max()), 1e-12)
            row += [float(b.mean()), float(np.percentile(b, 10)), float(np.percentile(b, 90)),
                    float(np.mean(b >= 0.99 * m)), float(np.mean(b <= -0.99 * m))]
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow([f"{x:.4g}" if isinstance(x, float) else x for x in row])
        return row


class PolicyMonitor:
    """Per-episode log of the policy: mean entropy (nats; uniform over 4 actions = 1.386), mean max probability,
    the effective entropy coefficient, the running |TD error| and the size of the entropy term relative to the
    reward-driven policy-gradient term, ||E|| / (|delta| * ||PG||): ~0.01 = negligible, ~1 = as strong; with a
    headless decoder, the mean decision margin (the winning pool's statistic minus the runner-up's; NaN otherwise)."""
    COLUMNS = ["episode", "timestep", "switch", "decisions", "entropy", "max_prob", "entropy_coeff", "abs_td",
               "entropy_vs_pg", "margin"]

    def __init__(self, log_path):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(self.COLUMNS)
        self._reset()

    def _reset(self):
        self.n, self.h, self.maxp, self.coeff, self.e_norm, self.pg_norm, self.abs_td = 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        self.margin, self.n_margin = 0.0, 0

    def decision(self, probs, pg, coeff=0.0, e=None, abs_td=0.0, margin=None):
        p = np.asarray(probs, dtype=np.float64)
        if margin is not None:
            self.margin += float(margin)
            self.n_margin += 1
        self.n += 1
        self.h += float(-(p * np.log(np.clip(p, 1e-8, 1.0))).sum())
        self.maxp += float(p.max())
        self.coeff += coeff
        self.abs_td += abs_td
        if e is not None:
            self.e_norm += float(np.linalg.norm(e))
        self.pg_norm += abs_td * float(np.linalg.norm(pg))

    def end_episode(self, episode, timestep, switch=0):
        if self.n == 0:
            return None
        ratio = self.e_norm / self.pg_norm if self.pg_norm > 0 else float("nan")
        row = [episode, int(timestep), switch, self.n, self.h / self.n, self.maxp / self.n, self.coeff / self.n,
               self.abs_td / self.n, ratio, self.margin / self.n_margin if self.n_margin else float("nan")]
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow([f"{x:.5g}" if isinstance(x, float) else x for x in row])
        self._reset()
        return row


class ArmProbe:
    """The device arm's hidden activity per move, for state-selectivity analysis (rl/tools/arm_selectivity.py).
    During the recorded segments it stores, at every move, every hidden ALIF neuron's spike count since the previous
    move (uint8, saturating) and the arm state (joint angles Th0, Th1, target Tx, Ty, level). The counts come from
    the compiler's SpkCount counters (count_spikes), read as differences: the counters are never zeroed, so nothing
    else that reads them is disturbed.
    windows: [[start, n], ...] - n consecutive segments from start, a fraction of the run (0 <= start < 1, of
    total_segments) or a segment index (>= 1)."""

    STATE = ("Th0", "Th1", "Tx", "Ty", "Lvl")

    def __init__(self, compiled_net, populations, labels, windows, total_segments):
        self.net, self.pops, self.labels = compiled_net, list(populations), list(labels)
        missing = [l for p, l in zip(self.pops, self.labels) if "SpkCount" not in self.net.neuron_populations[p].vars]
        if missing:
            raise ValueError(f"arm_probe: no SpkCount in {missing} (compile with count_spikes=True)")
        self.sizes = [int(np.prod(p.shape)) for p in self.pops]
        self.segments = set()
        for start, n in windows:
            s0 = int(round(start * total_segments)) if 0 <= start < 1 else int(start)
            s0 = min(max(s0, 0), max(total_segments - int(n), 0))
            self.segments.update(range(s0, s0 + int(n)))
        self.active, self.prev, self.segment = False, None, -1
        self.counts, self.state, self.seg_of = [], [], []

    def _read(self):
        out = []
        for p in self.pops:
            v = self.net.neuron_populations[p].vars["SpkCount"]
            v.pull_from_device()
            out.append(np.asarray(v.view, dtype=np.float64).ravel().copy())
        return np.concatenate(out)

    def start_segment(self, segment):
        """segment: 0-based index of the segment about to run."""
        self.segment = int(segment)
        self.active = self.segment in self.segments
        if self.active:
            self.prev = self._read()

    def move(self, arm):
        if not self.active:
            return
        now = self._read()
        self.counts.append(np.clip(now - self.prev, 0, 255).astype(np.uint8))
        self.prev = now
        st = arm.read(self.STATE)
        self.state.append(np.array([st[k] for k in self.STATE], np.float32))
        self.seg_of.append(self.segment)

    def dump(self, path, **meta):
        if not self.counts:
            return
        np.savez_compressed(path, counts=np.stack(self.counts), state=np.stack(self.state),
                            segment=np.asarray(self.seg_of, np.int32), state_names=np.array(self.STATE),
                            labels=np.array(self.labels), sizes=np.asarray(self.sizes, np.int32),
                            **{k: np.asarray(v) for k, v in meta.items()})


class ProbeRecorder:
    """Records, at every move, the hidden populations' membrane potentials and refractory state together with the
    task variables (apple relative to the head, danger in each direction, heading). Keeps the first `moves` and the
    last `moves` samples of the run, for linear-probe analysis of what the hidden layer represents.

    Timing: a sample is taken one simulation step after the NEXT frame has been presented, so the state mostly
    reflects the frame before. Each sample also stores the frame the network has just been given (`inp`, uint8) and
    extra variables (`extra`: tail relative to the head, snake length, previous heading, episode index), so an
    analysis can pair the state at sample t with the frame and variables of sample t-1 of the same episode
    (layer_probe_tests.py). adapt=True also stores every neuron's adaptation variable A (float16; large for big
    networks), the slow state that carries memory across frames.
    counts=True (needs the compiler's count_spikes, so every hidden ALIF neuron counts its spikes in SpkCount) also
    stores, per sample, every probed neuron's spike count since the previous sample (uint8, saturating; the counters
    are zeroed at each sample, so the counts cover one move: the decision window of the frame before, shifted by the
    one step between the decision and the sample) and the last decision: the pool activity the action was taken on
    (`pools`, float32, one value per action) and the action (`action`, int8; -1 before the first decision of an
    episode). The action is a deterministic function of `pools`, so they are the ceiling for decoding the action."""
    DIRS = {"left": (0, -1), "up": (-1, 0), "right": (0, 1), "down": (1, 0)}
    EXTRA = ["tail_dy", "tail_dx", "length", "prev_heading", "episode"]

    def __init__(self, compiled_net, populations, labels, moves=5000, inputs=True, adapt=False, counts=False,
                 num_actions=4, every=None):
        from collections import deque
        self.net, self.pops, self.labels, self.moves = compiled_net, list(populations), list(labels), int(moves)
        # every: also keep a window of `moves` samples every `every` samples (dumped as w<k>_*, starts in window_starts)
        self.every = int(every) if every else None
        if self.every is not None and self.every < self.moves:
            raise ValueError("probe: every >= moves")
        self.windows, self.window_starts, self.n_samples, self.window_started = [], [], 0, False
        self.inputs, self.adapt, self.counts = bool(inputs), bool(adapt), bool(counts)
        self.num_actions = int(num_actions)
        self._decision = (np.full(self.num_actions, np.nan, np.float32), -1)
        self._decision_episode = None
        if self.counts:
            missing = [l for p, l in zip(self.pops, self.labels)
                       if "SpkCount" not in self.net.neuron_populations[p].vars]
            if missing:
                raise ValueError(f"probe counts: no SpkCount in {missing} (compile with count_spikes=True)")
            for p in self.pops:                            # start the first window clean
                v = self.net.neuron_populations[p].vars["SpkCount"]
                v.view[:] = 0.0
                v.push_to_device()
        self.first, self.last = [], deque(maxlen=self.moves)
        self._prev_heading, self._episode = -1, None
        self.board = 0

    @staticmethod
    def task_variables(env):
        """Board-level variables, read through any wrappers (they delegate attribute access)."""
        hy, hx = env.snake[0]
        ay, ax = env.apples[0] if env.apples else (hy, hx)
        danger = []
        for dy, dx in ProbeRecorder.DIRS.values():
            y, x = hy + dy, hx + dx
            danger.append(float(y < 0 or y >= env.size or x < 0 or x >= env.size or (y, x) in env.snake[:-1]))
        heading = list(ProbeRecorder.DIRS).index(env.direction)
        return np.array([ay - hy, ax - hx, *danger, heading], dtype=np.float32)

    def decision(self, pool_activity, action, episode=None):
        """The decision just taken: the pool activity it was taken on and the action (stored with the next sample of
        the same episode)."""
        a = np.full(self.num_actions, np.nan, np.float32)
        pa = np.asarray(pool_activity, dtype=np.float32).ravel()[:self.num_actions]
        a[:len(pa)] = pa
        self._decision = (a, int(action))
        self._decision_episode = episode

    def sample(self, env, obs=None, episode=None):
        feats, adapt, counts = [], [], []
        if self.counts:
            for p in self.pops:
                v = self.net.neuron_populations[p].vars["SpkCount"]
                v.pull_from_device()
                counts.append(np.clip(np.asarray(v.view).ravel(), 0, 255).astype(np.uint8))
                v.view[:] = 0.0
                v.push_to_device()
        for p in self.pops:
            npop = self.net.neuron_populations[p]
            for v in ("V", "RefracTime") + (("A",) if self.adapt else ()):
                npop.vars[v].pull_from_device()
            feats.append(np.asarray(npop.vars["V"].view, dtype=np.float32).ravel().copy())
            feats.append((np.asarray(npop.vars["RefracTime"].view).ravel() > 0).astype(np.float32))
            if self.adapt:
                adapt.append(np.asarray(npop.vars["A"].view).ravel().astype(np.float16))
        if hasattr(env, "probe_variables"):            # a non-Snake env names its own variables (7 floats)
            return self._sample_generic(env, obs, feats, adapt, counts, episode)
        self.board = env.size
        y = self.task_variables(env)
        if episode != self._episode:                       # a new episode: no previous heading
            self._prev_heading, self._episode = -1, episode
        hy, hx = env.snake[0]
        ty, tx = env.snake[-1]
        extra = np.array([ty - hy, tx - hx, len(env.snake), self._prev_heading,
                          -1 if episode is None else episode], dtype=np.float32)
        self._prev_heading = int(y[6])
        inp = None
        if self.inputs and obs is not None:
            inp = (np.clip(np.asarray(obs, dtype=np.float32), 0.0, 1.0) * 255).astype(np.uint8).ravel()
        # board state (body head-first, padded with -1; apple) for labels computed offline, e.g. snake_strategy safety
        body = np.full((env.size * env.size, 2), -1, np.int8)
        body[:len(env.snake)] = np.asarray(env.snake, np.int8)
        apple = np.asarray(env.apples[0] if env.apples else (-1, -1), np.int8)
        pools, action = self._decision if episode == self._decision_episode else (
            np.full(self.num_actions, np.nan, np.float32), -1)
        row = (np.concatenate(feats), y, extra, inp, np.concatenate(adapt) if adapt else None, body, apple,
               np.concatenate(counts) if counts else None, pools, np.int8(action))
        self._keep(row)

    def _sample_generic(self, env, obs, feats, adapt, counts, episode):
        y = np.zeros(7, np.float32)
        v = np.asarray(env.probe_variables(), np.float32).ravel()[:7]
        y[:len(v)] = v
        self.variable_names = list(getattr(env, "PROBE_VARIABLES", [])) or None
        extra = np.array([0, 0, 0, -1, -1 if episode is None else episode], dtype=np.float32)
        inp = None
        if self.inputs and obs is not None:
            inp = (np.clip(np.asarray(obs, dtype=np.float32), 0.0, 1.0) * 255).astype(np.uint8).ravel()
        pools, action = self._decision if episode == self._decision_episode else (
            np.full(self.num_actions, np.nan, np.float32), -1)
        row = (np.concatenate(feats), y, extra, inp, np.concatenate(adapt) if adapt else None,
               np.zeros(0, np.int8), np.full(2, -1, np.int8), np.concatenate(counts) if counts else None, pools,
               np.int8(action))
        self._keep(row)

    def _keep(self, row):
        if len(self.first) < self.moves:
            self.first.append(row)
        self.last.append(row)
        self.window_started = False
        if self.every is not None:
            k = self.n_samples % self.every
            if k == 0:
                self.windows.append([])
                self.window_starts.append(self.n_samples)
                self.window_started = True
            if k < self.moves:
                self.windows[-1].append(row)
            if k == self.moves - 1 and getattr(self, "dump_path", None):
                # a window has just been completed: it goes to its own file <stem>_w<k>.npz and leaves memory (keeping
                # every window in RAM and rewriting them all grew without bound: OOM after ~2 h on the delayed cue,
                # 2026-12-06); then the main file (first, last, window_starts) is rewritten. Read with probe_io.load.
                # Written to a temporary file first, then renamed, so a reader never sees a half-written file.
                import os
                kw = len(self.windows) - 1
                wpath = f"{self.dump_path[:-4]}_w{kw}.npz"
                np.savez_compressed(wpath[:-4] + ".partial.npz", **self._arrays(f"w{kw}", self.windows[kw]))
                os.replace(wpath[:-4] + ".partial.npz", wpath)
                self.windows[kw] = None
                tmp = self.dump_path[:-4] + ".partial.npz"
                self.dump(tmp)
                os.replace(tmp, self.dump_path)
        self.n_samples += 1

    def _arrays(self, name, rows):
        def stack(rows, i, dtype, width):
            if not rows or rows[0][i] is None:
                return np.zeros((0, width), dtype)
            return np.stack([r[i] for r in rows])
        out = {}
        out[f"{name}_x"] = stack(rows, 0, np.float16, 0)      # float16: half the file, ample for decoding
        out[f"{name}_y"] = stack(rows, 1, np.float32, 7)
        out[f"{name}_extra"] = stack(rows, 2, np.float32, len(self.EXTRA))
        out[f"{name}_inp"] = stack(rows, 3, np.uint8, 0)
        if self.adapt:
            out[f"{name}_a"] = stack(rows, 4, np.float16, 0)
        out[f"{name}_body"] = stack(rows, 5, np.int8, 0)
        out[f"{name}_apple"] = stack(rows, 6, np.int8, 2)
        if self.counts:
            out[f"{name}_counts"] = stack(rows, 7, np.uint8, 0)
        out[f"{name}_pools"] = stack(rows, 8, np.float32, self.num_actions)
        out[f"{name}_action"] = (np.array([r[9] for r in rows], np.int8) if rows else np.zeros(0, np.int8))
        return out

    def dump(self, path):
        """first, last and the windows still in memory (flushed windows are in <stem>_w<k>.npz next to the main
        file; probe_io.load reads both)."""
        out = {}
        for name, rows in [("first", self.first), ("last", list(self.last))] + [
                (f"w{k}", w) for k, w in enumerate(self.windows) if w is not None]:
            out.update(self._arrays(name, rows))
        sizes = [int(np.prod(p.shape)) for p in self.pops]
        shapes = np.array([tuple(p.shape) + (1,) * (3 - len(p.shape)) for p in self.pops], dtype=np.int64)
        if self.every is not None:
            out["window_starts"] = np.array(self.window_starts, np.int64)
        np.savez_compressed(path, **out, sizes=np.array(sizes), shapes=shapes, labels=np.array(self.labels),
                            variables=np.array(getattr(self, "variable_names", None) or
                                               ["apple_dy", "apple_dx", "danger_left", "danger_up", "danger_right",
                                                "danger_down", "heading"]), extra_names=np.array(self.EXTRA),
                            board=np.array(self.board))
