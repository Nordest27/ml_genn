"""The two-link arm simulated on the GPU: ArmEnv's continuous reaching task as a one-neuron GeNN population, so the
training loop never stops the network to step the environment.

    "arm": {..., "device": true}

Each step, on the device:
  1. the motor pools' spikes of the previous step reach the arm through four fixed synapse groups (one per pool,
     weight 1 / pool size), so the arm reads each pool's mean spike count, as the host decoder does;
  2. the arm neuron decodes the joint velocities (ArmEnv's agonist-antagonist decoder with its trace), moves the
     arm, computes the reward, handles reaches, timeouts, new targets (device RNG), the curriculum and the target time
     limit, and the hand camera's coordinates of the shoulder, elbow and target;
  3. one synapse per input pixel draws the hand view from those coordinates (Gaussian bumps, as ArmEnv._hand_view)
     into the input neurons, which spike with probability 1 - exp(-rate dt) (PoissonInput's rule);
  4. one synapse adds the reward to the value head's RewardIn (EPropCompiler value_reward_input).

The host reads the arm once per move (the joints_balance bias, the monitors) and once per segment (the log row, the
recordings). Supported (the arm configs in use): kinematics "arm", view "hand", continuous targets, curriculum,
target_time, reward modes "progress" / "sign" / "reach", noise 0, the "joints" decoder, deterministic or with the Beta
surrogate (joints_dist "beta": sampled on the device, its score sent to the policy head's PGIn, EPropCompiler
policy_pg_input, and from there to the motor pools through the membership feedback).
Differences from the host loop: the arm reads the pools' spikes one step later (they arrive as synaptic input), new
targets come from the device RNG, and segments are only logging windows (no drain steps between them).
"""
import numpy as np
from pygenn import (VarAccess, create_neuron_model, create_weight_update_model, create_var_ref, init_postsynaptic,
                    init_weight_update)

from ml_genn.neurons import PoissonInput
from ml_genn.utils.model import NeuronModel

ARM_VARS = ("Th0", "Th1", "Tx", "Ty", "Lvl", "TSteps", "TLimit", "RewardW", "Tr0", "Tr1", "Tr2", "Tr3", "OmSum0",
            "OmSum1", "SegReward", "SegReaches", "SegTimeouts", "SegStep", "RecOn", "RwOut", "LastReward",
            "Ux0", "Uy0", "Ux1", "Uy1", "Ux2", "Uy2", "ActIdx", "TgtIdx", "Bx0", "Bx1", "PG0", "PG1", "PG2", "PG3", "SegSpeed", "SegPool",
            "TrS0", "TrS1", "TrS2", "TrS3", "Vr0", "Vr1", "Inside", "RadU",
            # the three-link arm's wrist (env.l3 > 0; unused otherwise): its angle, pools 4 / 5, frame point 3
            "Th2", "Tr4", "Tr5", "OmSum2", "Bx2", "PG4", "PG5", "TrS4", "TrS5", "Vr2", "Ux3", "Uy3",
            # joint velocities (env.momentum > 0; unused otherwise)
            "V0", "V1", "V2")
REC_FIELDS = 7           # per recorded step: theta0, theta1, theta2, target x, target y, reward, radius


def _f(x):
    t = f"{float(x):.17g}"
    return t if any(ch in t for ch in ".eEn") else t + ".0"


class DeviceInput(PoissonInput):
    """The input layer of the device arm: each neuron spikes with probability 1 - exp(-|rate| dt), rate = its synaptic
    input (the arm's rendering synapse) this step - or, with trail_decay > 0 (ArmEnv's trail), the larger of that and
    trail_decay x its previous rate; Rate keeps the last rate (for the viewers)."""
    def __init__(self, trail_decay=0.0, **kwargs):
        super().__init__(**kwargs)
        self.trail_decay = float(trail_decay)

    def get_model(self, population, dt, batch_size):
        rate = "Rate = Isyn;" if self.trail_decay == 0.0 else f"Rate = fmax(Isyn, {_f(self.trail_decay)} * Rate);"
        model = {"vars": [("Rate", "scalar")],
                 "sim_code": rate + "\nconst bool spike = gennrand_uniform() >= exp(-fabs(Rate) * dt);",
                 "threshold_condition_code": "Rate > 0.0 && spike"}
        return NeuronModel(model, None, {}, {"Rate": 0.0})


def check_supported(arm_cfg, headless):
    """Raise unless the config is one the device arm implements."""
    a = dict(arm_cfg)
    bad = []
    if a.get("kinematics", "arm") != "arm": bad.append("kinematics 'arm'")
    if a.get("view", "allo") not in ("hand", "hand_image"): bad.append("view 'hand' or 'hand_image'")
    if not a.get("continuous", False): bad.append("continuous targets")
    if a.get("episode_per_target", False): bad.append("no episode_per_target")
    if float(a.get("noise", 0.0)) != 0.0: bad.append("noise 0")
    if a.get("task") is not None: bad.append("no task (coins / shooter / arena)")
    hl = headless or {}
    if hl.get("decoder") != "joints": bad.append("headless decoder 'joints'")
    if hl.get("joints_dist") not in (None, "beta", "network", "beta_net") or hl.get("surrogate_sigma") is not None \
            or hl.get("surrogate_learn"):
        bad.append("no Gaussian surrogate (surrogate_sigma / surrogate_learn; joints_dist 'beta' / 'network' / 'beta_net' are "
                   "supported)")
    if bad:
        raise ValueError("arm device: supported only with " + ", ".join(bad))


def _digamma(out, arg):
    """C code: scalar `out` = digamma(`arg`), arg > 0 (recurrence up to 6, then the asymptotic series)."""
    return f"""
    scalar {out};
    {{
        scalar z = {arg}, acc = 0.0;
        while (z < 6.0) {{ acc -= 1.0 / z; z += 1.0; }}
        const scalar iz = 1.0 / z, iz2 = iz * iz;
        {out} = acc + log(z) - 0.5 * iz
            - iz2 * (1.0 / 12.0 - iz2 * (1.0 / 120.0 - iz2 * (1.0 / 252.0 - iz2 * (1.0 / 240.0 - iz2 / 132.0))));
    }}"""


def _beta_code(j, f, e, scale, bmax):
    """C code for joint j's Beta surrogate (motor.joint_beta): alpha, beta = min(1 + scale max(trace, 0), bmax) of the
    flexor (Tr{f}) and extensor (Tr{e}) traces, x = X / (X + Y) with X ~ Gamma(alpha), Y ~ Gamma(beta), the command
    2 x - 1, and PG = -scale (ln x - psi(alpha) + psi(alpha + beta)) for the flexor, the same with ln(1 - x) and
    psi(beta) for the extensor (0 where the cap binds)."""
    return f"""
    const scalar ra{j} = 1.0 + {_f(scale)} * fmax(Tr{f}, 0.0), rb{j} = 1.0 + {_f(scale)} * fmax(Tr{e}, 0.0);
    const scalar ba{j} = fmin(ra{j}, {_f(bmax)}), bb{j} = fmin(rb{j}, {_f(bmax)});
    const scalar gx{j} = gennrand_gamma(ba{j}), gy{j} = gennrand_gamma(bb{j});
    const scalar bx{j} = fmin(fmax(gx{j} / fmax(gx{j} + gy{j}, 1e-30), 1e-6), 1.0 - 1e-6);
    {_digamma(f"dga{j}", f"ba{j}")}
    {_digamma(f"dgb{j}", f"bb{j}")}
    {_digamma(f"dgs{j}", f"ba{j} + bb{j}")}
    Bx{j} = bx{j};
    PG{f} = (ra{j} > {_f(bmax)}) ? 0.0 : -{_f(scale)} * (log(bx{j}) - dga{j} + dgs{j});
    PG{e} = (rb{j} > {_f(bmax)}) ? 0.0 : -{_f(scale)} * (log(1.0 - bx{j}) - dgb{j} + dgs{j});
    const scalar om{j} = 2.0 * bx{j} - 1.0;"""


def _network_code(j, f, e, gain, ds, dv):
    """C code for joint j's network surrogate (joints_dist "network"): the action is the network's own decoded
    command om = clip(g (Tr_f - Tr_e) / (Tr_f + Tr_e)) (no separate sample); its expectation mu is the same decoder on
    the slowly smoothed traces TrS (running mean, decay ds); the score is a Gaussian surprise with the running residual
    variance V (decay dv): PG = -(om - mu) / V x dmu / dTrS_k (the sign convention of the Beta path: PG = -d log pi /
    d trace), 0 where the decoder clips. Every source of variability that moved the action is credited."""
    g = _f(gain)
    return f"""
    TrS{f} = {_f(ds)} * TrS{f} + {_f(1 - ds)} * Tr{f};
    TrS{e} = {_f(ds)} * TrS{e} + {_f(1 - ds)} * Tr{e};
    const scalar q{j} = Tr{f} + Tr{e};
    const scalar om{j} = (q{j} > 0.0) ? fmin(fmax({g} * (Tr{f} - Tr{e}) / q{j}, -1.0), 1.0) : 0.0;
    const scalar sq{j} = TrS{f} + TrS{e};
    const scalar mraw{j} = (sq{j} > 0.0) ? {g} * (TrS{f} - TrS{e}) / sq{j} : 0.0;
    const scalar mu{j} = fmin(fmax(mraw{j}, -1.0), 1.0);
    const scalar rs{j} = om{j} - mu{j};
    Vr{j} = {_f(dv)} * Vr{j} + {_f(1 - dv)} * rs{j} * rs{j};
    const scalar zs{j} = rs{j} / (Vr{j} + 1e-6);
    const bool fr{j} = (sq{j} > 0.0) && (fabs(mraw{j}) < 1.0);
    PG{f} = fr{j} ? -zs{j} * {g} * 2.0 * TrS{e} / (sq{j} * sq{j}) : 0.0;
    PG{e} = fr{j} ? zs{j} * {g} * 2.0 * TrS{f} / (sq{j} * sq{j}) : 0.0;
    Bx{j} = 0.5 * (om{j} + 1.0);"""


def _beta_net_code(j, f, e, gain, scale, bmax, ds):
    """C code for joint j's Beta surrogate WITHOUT sampling (joints_dist "beta_net"): the realised fraction is the
    network's own x = Tr_f / (Tr_f + Tr_e) (command clip(g (2 x - 1))); alpha, beta = min(1 + scale TrS, bmax) from
    the slowly smoothed traces TrS (running mean, decay ds: the expectation); PG the Beta score of the realised x,
    -scale (ln x - psi(alpha) + psi(alpha + beta)) for the flexor and the same with ln(1 - x) and psi(beta) for the
    extensor (0 where the cap binds), as the sampled Beta surrogate."""
    return f"""
    TrS{f} = {_f(ds)} * TrS{f} + {_f(1 - ds)} * Tr{f};
    TrS{e} = {_f(ds)} * TrS{e} + {_f(1 - ds)} * Tr{e};
    const scalar q{j} = Tr{f} + Tr{e};
    const scalar bx{j} = (q{j} > 0.0) ? fmin(fmax(Tr{f} / q{j}, 1e-6), 1.0 - 1e-6) : 0.5;
    const scalar ra{j} = 1.0 + {_f(scale)} * fmax(TrS{f}, 0.0), rb{j} = 1.0 + {_f(scale)} * fmax(TrS{e}, 0.0);
    const scalar ba{j} = fmin(ra{j}, {_f(bmax)}), bb{j} = fmin(rb{j}, {_f(bmax)});
    {_digamma(f"dga{j}", f"ba{j}")}
    {_digamma(f"dgb{j}", f"bb{j}")}
    {_digamma(f"dgs{j}", f"ba{j} + bb{j}")}
    Bx{j} = bx{j};
    PG{f} = (ra{j} > {_f(bmax)}) ? 0.0 : -{_f(scale)} * (log(bx{j}) - dga{j} + dgs{j});
    PG{e} = (rb{j} > {_f(bmax)}) ? 0.0 : -{_f(scale)} * (log(1.0 - bx{j}) - dgb{j} + dgs{j});
    const scalar om{j} = (q{j} > 0.0) ? fmin(fmax({_f(gain)} * (2.0 * bx{j} - 1.0), -1.0), 1.0) : 0.0;"""


def _arm_model(env, gain, decay, reward_scale, rec_steps, debug, beta=None, net=None, beta_net=None, soft=0.0):
    """The arm neuron's GeNN model, constants from the ArmEnv instance `env` (validated parameters)."""
    PI, TWO_PI = np.pi, 2 * np.pi
    L1, L2, JS, EL = env.l1, env.l2, env.joint_speed, env.elbow_limit
    NJ, L3, WL = env.n_joints, env.l3, env.wrist_limit
    MOM = env.momentum
    lag = f" + {_f(2.0 * MOM / (1.0 - MOM))}" if MOM > 0 else ""     # ArmEnv.ideal_steps: momentum's worst-case room
    cur = env.curriculum
    full = 2.0 * env.reach

    def hand_xy(a0, a1, a2, x, y):
        """C statements: const scalars x, y = the hand at joint angles a0, a1 (, a2)."""
        ex = f"{_f(L1)} * cos({a0}) + {_f(L2)} * cos({a0} + {a1})"
        ey = f"{_f(L1)} * sin({a0}) + {_f(L2)} * sin({a0} + {a1})"
        if NJ == 3:
            ex += f" + {_f(L3)} * cos({a0} + {a1} + {a2})"
            ey += f" + {_f(L3)} * sin({a0} + {a1} + {a2})"
        return f"const scalar {x} = {ex};\n    const scalar {y} = {ey};"
    if cur is None:
        rad = _f(env.radius)
        dmax, dmin = _f(full), f"(2.0 * {rad})"
        lvl_up = lvl_down = ""
    else:
        knee = float(cur.get("knee", 1.0))
        cu = "Lvl" if knee >= 1.0 else f"fmin(Lvl / {_f(knee)}, 1.0)"
        cv = None if knee >= 1.0 else f"(fmax(Lvl - {_f(knee)}, 0.0) / {_f(1.0 - knee)})"
        rad = f"({_f(cur['radius0'])} + {cu} * {_f(env.radius - cur['radius0'])}"
        rad += (f" + {cv} * {_f(cur.get('radius1', env.radius) - env.radius)})" if cv else ")")
        dmax = f"(1.2 * {rad} + {_f(cur['dist0'])} + {cu} * {_f(full - cur['dist0'])})"
        dmin = f"(1.2 * {rad})"
        lvl_up = f"Lvl = fmin(1.0, Lvl + {_f(cur['up'])});"
        lvl_down = f"Lvl = fmax(0.0, Lvl - {_f(cur['down'])});"
    wrap = lambda v: (f"{v} = fmod({v} + {_f(PI)}, {_f(TWO_PI)}); if ({v} < 0.0) {{ {v} += {_f(TWO_PI)}; }} "
                      f"{v} -= {_f(PI)};")
    cur_k = cur or {}
    knee_t = float(cur_k.get("knee", 1.0))
    cu_t = "Lvl" if knee_t >= 1.0 else f"fmin(Lvl / {_f(knee_t)}, 1.0)"
    cv_t = None if knee_t >= 1.0 else f"(fmax(Lvl - {_f(knee_t)}, 0.0) / {_f(1.0 - knee_t)})"
    if env.target_time is not None and cv_t is not None:
        tt0 = env.target_time
        slack_v = f" + {cv_t} * {_f(cur_k.get('slack1', tt0['slack_hard']) - tt0['slack_hard'])}"
        steps_v = f" + {cv_t} * {_f(cur_k.get('min_steps1', tt0['min_steps']) - tt0['min_steps'])}"
    else:
        slack_v = steps_v = ""
    if env.target_time is None:
        limit = f"TLimit = ceil({_f(env.target_steps + env.latency_steps)}) + {_f(env.dwell_steps)};"
    elif NJ == 3:
        tt = env.target_time
        G = int(env.WRIST_GRID)
        limit = f"""
{{
    // ideal_steps, three-link arm (ArmEnv._target_pose3): over the hand link's orientations phi, the two-link
    // solution for the wrist point (both elbow signs), the pose whose slowest joint has the least to turn
    scalar best = 1e30;
    for (int g = 0; g < {G}; g++) {{
        const scalar phi = {_f(-PI)} + {_f(TWO_PI)} * (scalar)g / {_f(G)};
        const scalar wx = Tx - {_f(L3)} * cos(phi), wy = Ty - {_f(L3)} * sin(phi);
        const scalar c2 = (wx * wx + wy * wy - {_f(L1 * L1 + L2 * L2)}) / {_f(2 * L1 * L2)};
        if (fabs(c2) > 1.0) {{ continue; }}
        const scalar eA = acos(c2);
        for (int k = 0; k < 2; k++) {{
            const scalar e = (k == 0) ? eA : -eA;
            if (fabs(e) > {_f(EL + 1e-9)}) {{ continue; }}
            scalar s1 = atan2(wy, wx) - atan2({_f(L2)} * sin(e), {_f(L1)} + {_f(L2)} * cos(e));
            {wrap("s1")}
            scalar w = phi - s1 - e;
            {wrap("w")}
            if (fabs(w) > {_f(WL + 1e-9)}) {{ continue; }}
            scalar dw = s1 - Th0;
            {wrap("dw")}
            const scalar cost = fmax(fmax(fabs(dw), fabs(e - Th1)), fabs(w - Th2));
            if (cost < best) {{ best = cost; }}
        }}
    }}
    const scalar ideal = (best < 1e29 ? best : 0.0) / {_f(JS)}{lag};
    const scalar slack = {_f(tt['slack'])} + {cu_t} * {_f(tt['slack_hard'] - tt['slack'])}{slack_v};
    TLimit = ceil(slack * ideal + {_f(tt['min_steps'] + env.latency_steps)}{steps_v}) + {_f(env.dwell_steps)};
}}"""
    else:
        tt = env.target_time
        limit = f"""
{{
    // ideal_steps: every joint at full speed toward the target pose (elbow solution nearest the current pose)
    const scalar c2 = fmin(fmax((Tx * Tx + Ty * Ty - {_f(L1 * L1 + L2 * L2)}) / {_f(2 * L1 * L2)}, -1.0), 1.0);
    const scalar eA = acos(c2);
    scalar best = 1e30, p0 = Th0, p1 = Th1;
    for (int k = 0; k < 2; k++) {{
        const scalar e = (k == 0) ? eA : -eA;
        if (fabs(e) > {_f(EL + 1e-9)}) {{ continue; }}
        scalar s1 = atan2(Ty, Tx) - atan2({_f(L2)} * sin(e), {_f(L1)} + {_f(L2)} * cos(e));
        {wrap("s1")}
        scalar dw = s1 - Th0;
        {wrap("dw")}
        const scalar cost = fmax(fabs(dw), fabs(e - Th1));
        if (cost < best) {{ best = cost; p0 = s1; p1 = e; }}
    }}
    scalar dj0 = p0 - Th0;
    {wrap("dj0")}
    const scalar ideal = fmax(fabs(dj0), fabs(p1 - Th1)) / {_f(JS)}{lag};
    const scalar slack = {_f(tt['slack'])} + {cu_t} * {_f(tt['slack_hard'] - tt['slack'])}{slack_v};
    TLimit = ceil(slack * ideal + {_f(tt['min_steps'] + env.latency_steps)}{steps_v}) + {_f(env.dwell_steps)};
}}"""
    if debug:      # replay: targets from the host's sequence (TgtSeq), actions from ActSeq
        sample = """
    const int ti = (int)TgtIdx;
    Tx = TgtSeq[2 * ti]; Ty = TgtSeq[2 * ti + 1];
    TgtIdx += 1.0;"""
    else:
        sample = f"""
    for (int k = 0; k < 100000; k++) {{
        const scalar a0 = gennrand_uniform() * {_f(TWO_PI)} - {_f(PI)};
        const scalar a1 = (2.0 * gennrand_uniform() - 1.0) * {_f(EL)};
        {"const scalar a2 = (2.0 * gennrand_uniform() - 1.0) * " + _f(WL) + ";" if NJ == 3 else ""}
        {hand_xy("a0", "a1", "a2", "sx", "sy")}
        Tx = sx; Ty = sy;
        const scalar dd = sqrt((Tx - hx) * (Tx - hx) + (Ty - hy) * (Ty - hy));
        if (sqrt(Tx * Tx + Ty * Ty) >= {_f(env.min_reach)} && dd > {dmin} && dd <= {dmax}) {{ break; }}
    }}"""
    if env.reward_mode == "sign":
        reward = f"scalar reward = {_f(env.sign_reward)} * ((n0 > d1) ? 1.0 : ((n0 < d1) ? -1.0 : 0.0));"
    elif env.reward_mode == "reach":
        reward = "scalar reward = 0.0;"
    else:      # progress, weighted as ArmEnv (reward_w = min(fade, reward_w), starting at 0)
        fade = ("1.0" if env.progress_fade is None or cur is None
                else f"fmax(0.0, 1.0 - Lvl / {_f(env.progress_fade)})")
        reward = f"RewardW = fmin({fade}, RewardW);\nscalar reward = RewardW * {_f(env.progress)} * (n0 - d1);"
    if debug:
        decode = "\n    const int ai = (int)ActIdx;" + "".join(
            f"\n    const scalar om{j} = fmin(fmax(ActSeq[{NJ} * ai + {j}], -1.0), 1.0);" for j in range(NJ)) + \
            "\n    ActIdx += 1.0;"
    else:
        decode = "".join(f"\n    Tr{k} = {_f(decay)} * Tr{k} + {_f(1 - decay)} * P{k};" for k in range(2 * NJ)) + "\n"
        for j in range(NJ):
            f, e = 2 * j, 2 * j + 1
            if beta is not None:
                decode += _beta_code(j, f, e, *beta)
            elif net is not None:
                decode += _network_code(j, f, e, gain, *net)
            elif beta_net is not None:
                decode += _beta_net_code(j, f, e, gain, *beta_net)
            else:
                decode += f"""
    const scalar q{j} = Tr{f} + Tr{e} + {_f(soft)};
    const scalar om{j} = (q{j} > 0.0) ? fmin(fmax({_f(gain)} * (Tr{f} - Tr{e}) / q{j}, -1.0), 1.0) : 0.0;"""
    span = env.hand_span
    view = f"""
{{
    // the hand camera (ArmEnv.hand_frame / _edge): hand at the origin, the shoulder straight below
    const scalar rot = {_f(-PI / 2)} - atan2(-hy, -hx);
    const scalar cr = cos(rot), sr = sin(rot);
    const scalar ex = {_f(L1)} * cos(Th0), ey = {_f(L1)} * sin(Th0);
    {"" if NJ == 2 else f"""{{
        const scalar dx = ex + {_f(L2)} * cos(Th0 + Th1) - hx, dy = ey + {_f(L2)} * sin(Th0 + Th1) - hy;
        scalar u = (cr * dx - sr * dy) / {_f(span)}, v = (sr * dx + cr * dy) / {_f(span)};
        const scalar m = fmax(fabs(u), fabs(v));
        if (m > 0.999) {{ u *= 0.999 / m; v *= 0.999 / m; }}
        Ux3 = u; Uy3 = v;
    }}"""}
    {{
        const scalar dx = 0.0 - hx, dy = 0.0 - hy;
        scalar u = (cr * dx - sr * dy) / {_f(span)}, v = (sr * dx + cr * dy) / {_f(span)};
        const scalar m = fmax(fabs(u), fabs(v));
        if (m > 0.999) {{ u *= 0.999 / m; v *= 0.999 / m; }}
        Ux0 = u; Uy0 = v;
    }}
    {{
        const scalar dx = ex - hx, dy = ey - hy;
        scalar u = (cr * dx - sr * dy) / {_f(span)}, v = (sr * dx + cr * dy) / {_f(span)};
        const scalar m = fmax(fabs(u), fabs(v));
        if (m > 0.999) {{ u *= 0.999 / m; v *= 0.999 / m; }}
        Ux1 = u; Uy1 = v;
    }}
    {{
        const scalar dx = Tx - hx, dy = Ty - hy;
        scalar u = (cr * dx - sr * dy) / {_f(span)}, v = (sr * dx + cr * dy) / {_f(span)};
        const scalar m = fmax(fabs(u), fabs(v));
        if (m > 0.999) {{ u *= 0.999 / m; v *= 0.999 / m; }}
        Ux2 = u; Uy2 = v;
    }}
    RadU = fmax({rad}, {_f(env.IMAGE_SIZES["target_min"])}) / {_f(span)};   // hand_image: the target disc's radius
}}"""
    if MOM > 0:     # ArmEnv.step with momentum: v <- m v + (1 - m) speed om, theta += v, a joint at its limit stops
        move = f"V0 = {_f(MOM)} * V0 + {_f((1 - MOM) * JS)} * om0;\n    Th0 = Th0 + V0;\n    {wrap('Th0')}"
        for j, lim in ((1, EL), (2, WL))[:NJ - 1]:
            move += f"""
    V{j} = {_f(MOM)} * V{j} + {_f((1 - MOM) * JS)} * om{j};
    {{
        const scalar raw = Th{j} + V{j};
        Th{j} = fmin(fmax(raw, {_f(-lim)}), {_f(lim)});
        if (Th{j} != raw) {{ V{j} = 0.0; }}
    }}"""
    else:
        move = f"Th0 = Th0 + {_f(JS)} * om0;\n    {wrap('Th0')}\n    Th1 = fmin(fmax(Th1 + {_f(JS)} * om1, {_f(-EL)}), {_f(EL)});"
        if NJ == 3:
            move += f"\n    Th2 = fmin(fmax(Th2 + {_f(JS)} * om2, {_f(-WL)}), {_f(WL)});"
    sim = f"""
{decode}
    {" ".join(f"OmSum{j} += om{j};" for j in range(NJ))}
    SegSpeed += {_f(1.0 / NJ)} * ({" + ".join(f"fabs(om{j})" for j in range(NJ))});
    SegPool += {" + ".join(f"P{k}" for k in range(2 * NJ))};     // the pools' spikes this step (logged: mean per pool and step)
    {hand_xy("Th0", "Th1", "Th2", "hx0", "hy0")}
    const scalar n0 = sqrt((Tx - hx0) * (Tx - hx0) + (Ty - hy0) * (Ty - hy0));
    {move}
    {hand_xy("Th0", "Th1", "Th2", "hx", "hy")}
    const scalar d1 = sqrt((Tx - hx) * (Tx - hx) + (Ty - hy) * (Ty - hy));
    {reward}
    TSteps += 1.0;
    SegStep += 1.0;
    bool newTarget = false;
    Inside = (d1 < {rad}) ? Inside + 1.0 : 0.0;     // dwell: consecutive steps inside the radius
    if (Inside >= {_f(max(1, env.dwell_steps))}) {{
        reward += {_f(env.reach_reward)};
        SegReaches += 1.0;
        {lvl_up}
        newTarget = true;
    }}
    else if (TSteps >= TLimit) {{
        SegTimeouts += 1.0;
        {lvl_down}
        newTarget = true;
    }}
    if (newTarget) {{
{sample}
        TSteps = 0.0;
        Inside = 0.0;
        {limit}
    }}
    SegReward += reward;
    LastReward = reward;
    RwOut = {_f(reward_scale)} * reward;
    if (RecOn > 0.5 && SegStep <= {_f(rec_steps)}) {{
        const int ri = ((int)SegStep - 1) * {REC_FIELDS};
        Rec[ri] = Th0; Rec[ri + 1] = Th1; Rec[ri + 2] = Th2; Rec[ri + 3] = Tx; Rec[ri + 4] = Ty; Rec[ri + 5] = reward;
        Rec[ri + 6] = {rad};
    }}
{view}
"""
    egps = [("Rec", "scalar*")] + ([("ActSeq", "scalar*"), ("TgtSeq", "scalar*")] if debug else [])
    return create_neuron_model("arm_device", vars=[(v, "scalar") for v in ARM_VARS], sim_code=sim,
                               additional_input_vars=[(f"P{k}", "scalar", 0.0) for k in range(2 * NJ)],
                               extra_global_params=egps)


_POOL_WUM = create_weight_update_model("arm_pool_count", vars=[("g", "scalar", VarAccess.READ_ONLY)],
                                       pre_spike_syn_code="addToPost(g);")
_REWARD_WUM = create_weight_update_model("arm_reward", pre_neuron_var_refs=[("R", "scalar")],
                                         synapse_dynamics_code="addToPost(R);")


def _pg_wum(n):
    """The surrogate's score per pool -> the policy head's PGIn (post neuron k gets G_k)."""
    sel = f"G{n - 1}"
    for k in reversed(range(n - 1)):
        sel = f"((id_post == {k}) ? G{k} : {sel})"
    return create_weight_update_model(f"arm_pg{n}", pre_neuron_var_refs=[(f"G{k}", "scalar") for k in range(n)],
                                      synapse_dynamics_code=f"addToPost({sel});")


def _render_wum(shape, sigma, rate_scale, wrist=False):
    h, w, c = shape
    s2 = 2.0 * sigma * sigma
    wr = f"""
if (ch == 1) {{     // the wrist, in the elbow's channel (ArmEnv._hand_view: the larger bump)
    const scalar dx3 = (scalar)col - ((U3x + 1.0) / 2.0 * {_f(w)} - 0.5);
    const scalar dy3 = (scalar)row - ((1.0 - U3y) / 2.0 * {_f(h)} - 0.5);
    v = fmax(v, exp(-dy3 * dy3 / {_f(s2)}) * exp(-dx3 * dx3 / {_f(s2)}));
}}""" if wrist else ""
    code = f"""
const int ch = id_post % {c};
const int col = (id_post / {c}) % {w};
const int row = id_post / {c * w};
const scalar ux = (ch == 0) ? U0x : ((ch == 1) ? U1x : U2x);
const scalar uy = (ch == 0) ? U0y : ((ch == 1) ? U1y : U2y);
const scalar dx = (scalar)col - ((ux + 1.0) / 2.0 * {_f(w)} - 0.5);
const scalar dy = (scalar)row - ((1.0 - uy) / 2.0 * {_f(h)} - 0.5);
scalar v = exp(-dy * dy / {_f(s2)}) * exp(-dx * dx / {_f(s2)});{wr}
addToPost(fmin(fmax(v, 0.0), 1.0) * {_f(rate_scale)});"""
    refs = [(n, "scalar") for n in ("U0x", "U0y", "U1x", "U1y", "U2x", "U2y") + (("U3x", "U3y") if wrist else ())]
    return create_weight_update_model("arm_render_w" if wrist else "arm_render", pre_neuron_var_refs=refs,
                                      synapse_dynamics_code=code)


def _render_image_wum(env, rate_scale):
    """ArmEnv._hand_image_view on the device: every pixel composites the closed-form blurred shapes (same layers,
    colours, sizes and formulas), from the arm's frame coordinates (U0 shoulder, U1 elbow, U2 target) and RadU."""
    h, w, c = env.inp_shape
    px = 2.0 / w
    sb2 = (env.image_blur * px) ** 2 + px * px / 12.0
    C, S, span = env.IMAGE_COLOURS, env.IMAGE_SIZES, env.hand_span
    wrist = env.n_joints == 3

    def disc_r(r):          # (s2, amplitude) code for a disc of radius r (a code expression)
        return f"({_f(sb2)} + ({r}) * ({r}) / 4.0)", f"fmin(1.0, ({r}) * ({r}) / (2.0 * s2))"

    def layer(name, d2, s2, amp, colour, alpha):
        return f"""
    {{   // {name}
        const scalar s2 = {s2};
        const scalar cov = {_f(alpha)} * {amp} * exp(-({d2}) / (2.0 * s2));
        const scalar hue = (ch == 0) ? {_f(colour[0])} : ((ch == 1) ? {_f(colour[1])} : {_f(colour[2])});
        v = v * (1.0 - cov) + cov * hue;
    }}"""

    def seg_d2(name, ax, ay, bx, by):      # statements: squared distance from (X, Y) to segment a-b into `name`
        return f"""
scalar {name};
{{
    const scalar abx = {bx} - {ax}, aby = {by} - {ay};
    const scalar t = fmin(fmax(((X - {ax}) * abx + (Y - {ay}) * aby) / fmax(abx * abx + aby * aby, 1e-12), 0.0), 1.0);
    const scalar qx = X - {ax} - t * abx, qy = Y - {ay} - t * aby;
    {name} = qx * qx + qy * qy;
}}"""

    ts2, tamp = disc_r("RadU")
    rl, rj, rh = S["link"] / span, S["joint"] / span, S["hand"] / span
    ls2 = _f(sb2 + rl * rl / 3.0)
    lamp = _f(min(1.0, 2.0 * rl / np.sqrt(2.0 * np.pi * (sb2 + rl * rl / 3.0))))
    js2, jamp = _f(sb2 + rj * rj / 4.0), _f(min(1.0, rj * rj / (2.0 * (sb2 + rj * rj / 4.0))))
    hs2, hamp = _f(sb2 + rh * rh / 4.0), _f(min(1.0, rh * rh / (2.0 * (sb2 + rh * rh / 4.0))))
    code = f"""
const int ch = id_post % {c};
const int col = (id_post / {c}) % {w};
const int row = id_post / {c * w};
const scalar X = ((scalar)col + 0.5) / {_f(w)} * 2.0 - 1.0;
const scalar Y = 1.0 - ((scalar)row + 0.5) / {_f(h)} * 2.0;
{seg_d2("dUpper", "U0x", "U0y", "U1x", "U1y")}
{seg_d2("dFore", "U1x", "U1y", "U3x" if wrist else "0.0", "U3y" if wrist else "0.0")}
{seg_d2("dHand", "U3x", "U3y", "0.0", "0.0") if wrist else ""}
scalar v = 0.0;
{layer("target", "(X - U2x) * (X - U2x) + (Y - U2y) * (Y - U2y)", ts2, tamp, C["target"], 1.0)}
{layer("links", "fmin(fmin(dUpper, dFore), dHand)" if wrist else "fmin(dUpper, dFore)", ls2, lamp, C["link"], 1.0)}
{layer("joints", "fmin((X - U0x) * (X - U0x) + (Y - U0y) * (Y - U0y), (X - U1x) * (X - U1x) + (Y - U1y) * (Y - U1y))"
       + (" < (X - U3x) * (X - U3x) + (Y - U3y) * (Y - U3y) ? fmin((X - U0x) * (X - U0x) + (Y - U0y) * (Y - U0y), "
          "(X - U1x) * (X - U1x) + (Y - U1y) * (Y - U1y)) : (X - U3x) * (X - U3x) + (Y - U3y) * (Y - U3y)" if wrist else ""),
       js2, jamp, C["joint"], 1.0)}
{layer("hand", "X * X + Y * Y", hs2, hamp, C["hand"], 0.8)}
addToPost(v * {_f(rate_scale)});"""
    refs = [(n, "scalar") for n in ("U0x", "U0y", "U1x", "U1y", "U2x", "U2y", "RadU") + (("U3x", "U3y") if wrist else ())]
    return create_weight_update_model("arm_render_image_w" if wrist else "arm_render_image", pre_neuron_var_refs=refs,
                                      synapse_dynamics_code=code)


class DeviceArm:
    """Builds the device arm into a GeNN model (EPropCompiler model_extension) and reads it back."""

    def __init__(self, arm_cfg, headless, wait_inc, input_shape, rate_scale, reward_scale, pools=None,
                 motor_pop=None, input_pop=None, value_pop=None, seed=None, debug=False, policy_pop=None):
        from .arm import ArmEnv
        cfg = {k: v for k, v in dict(arm_cfg).items() if k not in ("device", "frame_every")}
        check_supported(cfg, headless if not debug else {"decoder": "joints"})
        if tuple(input_shape)[2:] != (3,):
            raise ValueError("arm device: the hand view needs a 3-channel input")
        self.env = ArmEnv(wait_inc, input_shape, **cfg)     # parameters, the initial pose and target, records
        self.env.reset()
        self.headless = dict(headless or {})
        self.shape, self.rate_scale, self.reward_scale = tuple(input_shape), float(rate_scale), float(reward_scale)
        self.pools, self.motor_pop, self.input_pop, self.value_pop = pools, motor_pop, input_pop, value_pop
        self.debug = debug
        self.policy_pop = policy_pop
        self.rec_steps = int(self.env.segment_steps)
        self.pop = None
        self.nj = int(self.env.n_joints)
        self.hb = np.zeros(2 * self.nj)

    # ---- the initial state (the host ArmEnv's first pose and target)
    def initial_vars(self):
        e = self.env
        v = {k: 0.0 for k in ARM_VARS}
        v.update(Th0=float(e.theta[0]), Th1=float(e.theta[1]), Tx=float(e.target[0]), Ty=float(e.target[1]),
                 Lvl=float(e.level), TLimit=float(e._tlimit), RewardW=float(e.reward_w),
                 Vr0=1e-2, Vr1=1e-2, Vr2=1e-2)       # network surrogate: the residual variance starts at a (0.1)^2
        if self.nj == 3:
            v["Th2"] = float(e.theta[2])
        hd = e.hand()
        for k, p in enumerate((np.zeros(2), e.elbow(), e.target, e.wrist())):
            u = e._edge(e.hand_frame(p))
            v[f"Ux{k}"], v[f"Uy{k}"] = float(u[0]), float(u[1])
        v["RadU"] = max(e.cur_radius, e.IMAGE_SIZES["target_min"]) / e.hand_span
        return v

    # ---- building (called by the compiler with the network's GeNN populations)
    def install(self, genn_model, neuron_populations, connection_populations=None):
        hl = self.headless
        beta = ((float(hl.get("beta_scale", 50.0)), float(hl.get("beta_max", 50.0)))
                if hl.get("joints_dist") == "beta" else None)
        net = ((float(hl.get("network_decay", 0.99)), float(hl.get("network_var_decay", 0.999)))
               if hl.get("joints_dist") == "network" else None)
        beta_net = ((float(hl.get("beta_scale", 50.0)), float(hl.get("beta_max", 50.0)),
                     float(hl.get("network_decay", 0.99))) if hl.get("joints_dist") == "beta_net" else None)
        soft = float(hl.get("joints_soft", 0.0))     # soft normaliser of the plain ratio decoder (statistic units)
        if soft < 0 or (soft > 0 and hl.get("joints_dist") is not None):
            raise ValueError("headless joints_soft: >= 0, plain ratio decoder only (no joints_dist)")
        model = _arm_model(self.env, float(hl.get("gain", 3.0)), float(hl.get("joints_decay", 0.9)),
                           self.reward_scale, self.rec_steps, self.debug, beta, net, beta_net,
                           soft)
        image = self.env.view == "hand_image"
        render_wum = (_render_image_wum(self.env, self.rate_scale) if image
                      else _render_wum(self.shape, self.env.joint_sigma, self.rate_scale, wrist=self.nj == 3))
        pg_wum = _pg_wum(2 * self.nj)
        self._models = [model, render_wum, _POOL_WUM, _REWARD_WUM, pg_wum]   # GeNN keeps pointers: the models must stay alive
        self.pop = genn_model.add_neuron_population("ArmDevice", 1, model, {}, self.initial_vars())
        self.pop.extra_global_params["Rec"].set_init_values(np.zeros(self.rec_steps * REC_FIELDS, np.float32))
        inp = neuron_populations[self.input_pop]
        self.input_genn = inp
        refs = {f"U{k}{a}": create_var_ref(self.pop, f"U{a}{k}") for k in range(3 if self.nj == 2 else 4)
                for a in ("x", "y")}
        if image:
            refs["RadU"] = create_var_ref(self.pop, "RadU")
        render = genn_model.add_synapse_population(
            "ArmRender", "DENSE", self.pop, inp,
            init_weight_update(render_wum, {}, {}, pre_var_refs=refs),
            init_postsynaptic("DeltaCurr"))
        self.render = render
        if self.value_pop is not None:
            vp = neuron_populations[self.value_pop]
            rw = genn_model.add_synapse_population(
                "ArmReward", "DENSE", self.pop, vp,
                init_weight_update(_REWARD_WUM, {}, {}, pre_var_refs={"R": create_var_ref(self.pop, "RwOut")}),
                init_postsynaptic("DeltaCurr"))
            rw.post_target_var = "RewardIn"
        if (beta is not None or net is not None or beta_net is not None) and self.policy_pop is not None:   # score -> PGIn
            pg = genn_model.add_synapse_population(
                "ArmPG", "DENSE", self.pop, neuron_populations[self.policy_pop],
                init_weight_update(pg_wum, {}, {}, pre_var_refs={f"G{k}": create_var_ref(self.pop, f"PG{k}")
                                                                  for k in range(2 * self.nj)}),
                init_postsynaptic("DeltaCurr"))
            pg.post_target_var = "PGIn"
        if self.motor_pop is not None:
            mp = neuron_populations[self.motor_pop]
            pools = np.asarray(self.pools)
            for k in range(2 * self.nj):
                members = np.flatnonzero(pools == k).astype(np.uint32)
                sg = genn_model.add_synapse_population(
                    f"ArmPool{k}", "SPARSE", mp, self.pop,
                    init_weight_update(_POOL_WUM, {}, {"g": 1.0 / max(len(members), 1)}), init_postsynaptic("DeltaCurr"))
                sg.set_sparse_connections(members, np.zeros(len(members), np.uint32))
                sg.post_target_var = f"P{k}"
        return self.pop

    def set_debug_sequences(self, actions, targets):
        self.pop.extra_global_params["ActSeq"].set_init_values(np.asarray(actions, np.float32).ravel())
        self.pop.extra_global_params["TgtSeq"].set_init_values(np.asarray(targets, np.float32).ravel())

    # ---- reading back
    def read(self, names):
        out = {}
        for n in names:
            self.pop.vars[n].pull_from_device()
            out[n] = float(np.asarray(self.pop.vars[n].view).ravel()[0])
        return out

    def write(self, values):
        for n, x in values.items():
            self.pop.vars[n].view[:] = x
            self.pop.vars[n].push_to_device()

    def start_segment(self, episode):
        """A new logging segment: counters to zero, recording on every record_every-th segment."""
        rec = self.env.record_every > 0 and episode % self.env.record_every == 0
        self.write({"SegReward": 0.0, "SegReaches": 0.0, "SegTimeouts": 0.0, "SegStep": 0.0, "SegSpeed": 0.0, "SegPool": 0.0,
                    "RecOn": 1.0 if rec else 0.0})
        self.recording, self.episode = rec, episode
        if rec:
            s = self.read(("Th0", "Th1", "Th2", "Tx", "Ty", "Lvl"))
            self._rec0 = s

    def end_segment(self):
        """The segment's (reward, reaches, timeouts, level, mean |command| per joint and step); saves the recording
        (ArmEnv's format) if one was due."""
        s = self.read(("SegReward", "SegReaches", "SegTimeouts", "Lvl", "SegStep", "SegSpeed", "SegPool"))
        s["speed"] = s["SegSpeed"] / max(s["SegStep"], 1.0)
        s["pool_rate"] = s["SegPool"] / (2.0 * self.nj * max(s["SegStep"], 1.0))     # spikes per pool per step
        if self.recording:
            self._save_record(int(s["SegStep"]), s)
        return s

    def _save_record(self, n, s):
        import os
        e = self.env
        self.pop.extra_global_params["Rec"].pull_from_device()
        r = np.asarray(self.pop.extra_global_params["Rec"].view).reshape(-1, REC_FIELDS)[:n].astype(np.float64)
        r0 = self._rec0
        th = np.vstack([[r0["Th0"], r0["Th1"], r0["Th2"]][:self.nj], r[:, :self.nj]])
        targets = np.vstack([[r0["Tx"], r0["Ty"]], r[:, 3:5]])
        if e.curriculum:                       # the host arm's own formula (knee included)
            e.level = float(r0["Lvl"]); rad0 = e.cur_radius
        else:
            rad0 = e.radius
        el = np.stack([e.elbow(t) for t in th]); hd = np.stack([e.hand(t) for t in th])
        os.makedirs(e.record_dir, exist_ok=True)
        np.savez_compressed(os.path.join(e.record_dir, f"ep{self.episode:06d}.npz"), theta=th, elbow=el, hand=hd,
                            target=targets[-1], reward=np.concatenate([[0.0], r[:, 5]]),
                            reached=s["SegReaches"] > 0, level=s["Lvl"], radius_now=float(r[-1, 6]) if n else rad0,
                            kinematics=e.kinematics, targets=targets, radii=np.concatenate([[rad0], r[:, 6]]),
                            episode=self.episode, l1=e.l1, l2=e.l2, l3=e.l3, radius=e.radius,
                            wrist=np.stack([e.wrist(t) for t in th]))

    def balance_pools(self, rate, motor_genn_pop):
        """joints_balance once per move: each axis' summed decoded velocity since the last call moves its pools'
        bias (ArmEnv's per-step update, applied in one step per move)."""
        names = tuple(f"OmSum{j}" for j in range(self.nj))
        s = self.read(names)
        om = np.array([s[n] for n in names])
        self.hb[0::2] -= rate * om
        self.hb[1::2] += rate * om
        var = motor_genn_pop.vars["PoolBias"]
        var.view[:] = np.reshape(self.hb[np.asarray(self.pools)], var.view.shape)
        var.push_to_device()
        self.write({n: 0.0 for n in names})

    def frame(self, scale=10):
        """An RGB frame for the viewers: the arm from above next to the rendered input."""
        s = self.read(("Th0", "Th1", "Th2", "Tx", "Ty", "Lvl"))
        e = self.env
        e.theta = np.array([s["Th0"], s["Th1"], s["Th2"]][:self.nj]); e.target = np.array([s["Tx"], s["Ty"]]); e.level = s["Lvl"]
        g = self.input_genn
        g.vars["Rate"].pull_from_device()
        e._obs = np.asarray(g.vars["Rate"].view).reshape(self.shape) / max(self.rate_scale, 1e-12)
        return e.img(scale)
