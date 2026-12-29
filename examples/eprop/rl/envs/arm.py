"""ArmEnv: a two-link (or, with l3, three-link: shoulder, elbow, wrist) planar arm reaching for targets, controlled every
step."""
import os

import numpy as np

class ArmEnv:
    """A two-link planar arm reaching for a target, driven by two joint motors, controlled every simulation step.

    The shoulder sits at the centre of the workspace (world coordinates [-1, 1]^2); link lengths `l1`, `l2` (default
    0.45 each, so the hand reaches up to 0.9). Joint angles: theta1 (shoulder, absolute) in [-pi, pi], theta2 (elbow,
    relative to the upper arm) in [-`elbow_limit`, `elbow_limit`]; both clipped at their limits. Every step the action is
    the two joint velocities in [-1, 1] (clipped), times `joint_speed` radians: there is no decision window, and the
    joint speed sets how much time the network has per unit of movement (a slower arm = more thinking time). Targets
    are reachable by construction (the hand position of random joint angles within the limits, at least `min_reach`
    from the shoulder and more than 2 `radius` from the hand). Reward every step: `progress` x (hand-target distance
    before - after), plus `reach_reward` when the hand is within `radius` (the episode ends; `snake` grows by one); the
    episode ends without a bonus after `max_steps` steps. `wait_inc` only sets the cadence of the training loop's
    per-move bookkeeping (logs, frames, monitors): `wait_count` cycles but never holds the arm.
    View (top-down, allocentric, the workspace fills the frame): channel 0 the arm (both links, `width` cells either
    side of the line), channel 1 the target (a square blob of half-size `blob`), channel 2 the hand (half-size
    `hand_blob`). The defaults light up ~80 input pixels on a 20 x 20 frame (a thin arm and small blobs gave ~20, too
    little drive for networks tuned on denser inputs). `noise`: pixel flip probability.
    Move log (once per bookkeeping window): `ctype` = 8 direction sectors (hand -> target) x 2 distance bins (near:
    < `near`); `good` = over the last window the hand moved within 45 degrees of the target direction; move_info: cosine
    and length of the hand's displacement over that window, distance.
    `curriculum`: None or {"start": 0.0, "step": 0.1, "threshold": 0.5, "window": 100, "dist0": 0.2,
    "radius0": 0.25, "knee": 1.0, "radius1": radius, "slack1": target_time slack_hard, "min_steps1": target_time
    min_steps}: a difficulty level in [0, 1] sets the reach radius (radius0 + level * (radius - radius0)) and
    how far beyond it new targets may start (hand-target distance in (1.2 r, 1.2 r + dist0 + level * (full reach -
    dist0)], r the current radius); the level
    rises by `step` whenever the reach rate over the last `window` episodes reaches `threshold` (then the window
    restarts). Every learner sees the same rule; `level` is logged in move_info and in recorded episodes.
    `continuous`: the arm is never reset (Gym Reacher style): a reached target is replaced by a new one from wherever
    the hand is, and so is a target not reached within `target_steps`; `done` comes only every `segment_steps` steps,
    for logging (reset() then keeps the pose and the target), so one "episode" is a segment, len(snake) - 1 its
    number of reaches. With `curriculum`, the level then follows a staircase per target: + `up` after a reach within
    the time limit, - `down` after a timeout (the curriculum's window / threshold are not used).
    `reward_mode`: "progress" (`progress` x distance decrease) or "sign" (`sign_reward` x sign of the distance
    decrease: every step that brings the hand closer earns the same, as in Chadderdon et al. 2012), plus
    `reach_reward` on a reach; "reach": only `reach_reward` on a reach (the critic then has to learn proximity).
    `kinematics`: "arm" (the two-link arm above) or "point" (a point hand on an open plane: the action is its
    velocity, +x/-x and +y/-y read from the same four pools, `joint_speed` world units per step; no inverse
    kinematics); "polar" (a telescoping arm from the shoulder: joint 0 turns it, `joint_speed` radians per step, joint
    1 extends or retracts it, `joint_speed` x (`l1` + `l2`) / 2 world units per step, so both move the hand alike at
    mid-reach; length clipped to [`min_reach` / 2, `l1` + `l2`]; the inverse kinematics is two independent 1-D
    problems: turn toward the target's angle, extend toward its distance). `view`: "allo" (the workspace, shoulder at the centre) or "ego" (point only: the hand at the centre
    of the frame, the target at its offset, so the target's place in the image is the direction to move; targets
    start within the visible range, `point_reach` at the hardest level).
    `view` "joint" (no image): population codes on a joint-space map, joint 0 along the columns (an angle: periodic),
    joint 1 along the rows (polar: the length over [`min_reach` / 2, `l1` + `l2`]; arm: the elbow over its limits),
    each a Gaussian bump of `joint_sigma` cells: channel 0 the current pose, channel 1 the target's pose (arm: the
    elbow solution nearer the current pose), channel 2 the error (target pose - current pose, angle wrapped, the
    map's centre = no error), so a bump's place in channel 2 says directly which way each motor should turn.
    `view` "body": proprioception plus the workspace, all as Gaussian bumps of `joint_sigma` cells: channel 0 the
    current pose on the joint-space map (as "joint"), channel 1 the arm's moving joints in the workspace (the hand;
    for the two-link arm also the elbow, at `elbow_amp`), channel 2 the target in the workspace (shoulder at the
    centre, the frame spans [-1, 1]^2): reaching is the hand bump meeting the target bump, at the same cells.
    `view` "hand": a camera on the hand, turned with the arm so the shoulder always lies straight below the hand
    (a rotation of the whole scene about the shoulder leaves the image unchanged), the frame spanning +-`hand_span`
    world units (default l1 + l2; farther points sit at the edge, in their direction), Gaussian bumps of
    `joint_sigma` cells: channel 0 the shoulder, channel 1 the elbow (two-link arm) or, for the polar arm (no
    elbow), the hand itself at the centre, channel 2 the target. For the polar arm the motor map is then fixed:
    extending moves everything down the frame (the target appears lower), turning moves the target sideways.
    `target_time`: None (the fixed `target_steps` limit) or {"slack": 4.0, "slack_hard": 2.0, "min_steps": 20}:
    continuous mode, each target's time limit is slack x the fewest steps that can reach it (all motors at full speed
    toward the target's pose, see `ideal_steps`) + `min_steps`, the slack going from `slack` at level 0 to
    `slack_hard` at level 1, so the limit tracks the movement each target actually needs.
    `latency_steps`: a constant number of steps added to every target's time limit at every level (the curriculum
    does not scale it): room for the network's reaction time, e.g. proportional to the number of layers a signal
    crosses (run.py: arm "latency_per_layer" x hidden layers), so deeper networks are not penalised for latency.
    `progress_fade`: None, or the curriculum level at which the progress reward has faded out (it is weighted by
    max(0, 1 - level / progress_fade)): dense guidance while the learner is weak, the clean reach-only reward once it
    reaches the harder levels.
    `episode_per_target` (continuous mode): every reach or timeout ends an episode for the learning signals (done,
    a terminal state), but reset() keeps the arm's pose and only draws the next target: the body never resets,
    credit is per target.
    `record_every`: every that many episodes (0: never) the episode's trajectory (joint angles, elbow and hand positions,
    target, reward per step) is saved to `record_dir`/ep<index>.npz for replays (arm_replay.py).
    Exposes the Snake interface the training loop uses (wait_count / wait_inc, snake, img)."""

    def __init__(self, wait_inc, inp_shape, l1=0.45, l2=0.45, joint_speed=0.005, elbow_limit=2.6, radius=0.1,
                 progress=10.0, reach_reward=1.0, max_steps=1200, near=0.3, min_reach=0.2, noise=0.0, blob=2, width=1,
                 hand_blob=1, seed=None, record_every=0, record_dir="outputs/arm_episodes", curriculum=None,
                 continuous=False, target_steps=300, segment_steps=3000, reward_mode="progress", sign_reward=0.05,
                 episode_per_target=False, progress_fade=None, kinematics="arm", view="allo", point_reach=0.85,
                 target_time=None, joint_sigma=2.0, elbow_amp=0.5,
                 hand_span=None, latency_steps=0.0, dwell_steps=0, trail_decay=0.0,
                 image_blur=1.0, l3=0.0, wrist_limit=None, momentum=0.0):
        self.wait_inc, self.wait_count = int(wait_inc), int(wait_inc)
        # dwell_steps: a reach needs the hand inside the radius for this many consecutive steps (0 / 1: on entry);
        # each target's time limit grows by the same number of steps. trail_decay: every input pixel shows
        # max(the current image, trail_decay x its previous value) - a fading comet tail behind each moving bump
        # (its length tells the speed; the bumps move ~0.1 cell per step, so ~0.99 for a visible tail); 0 = plain
        self.dwell_steps, self.trail_decay = int(dwell_steps), float(trail_decay)
        if self.dwell_steps < 0 or not 0.0 <= self.trail_decay < 1.0:
            raise ValueError("arm: dwell_steps >= 0, 0 <= trail_decay < 1")
        self._inside, self._trail_img = 0, None
        self.image_blur = float(image_blur)     # view "hand_image": Gaussian blur s.d. in cells (0: none)
        self.latency_steps = float(latency_steps)
        self.inp_shape = tuple(inp_shape)
        self.l1, self.l2, self.joint_speed = float(l1), float(l2), float(joint_speed)
        # l3 > 0: a three-link arm, a hand link of length l3 after a wrist joint (theta[2], relative to the forearm,
        # in [-wrist_limit, wrist_limit], default the elbow's range: the same rotation capacity); three motors, six
        # pools. l3 = 0: the two-link arm
        self.l3 = float(l3)
        self.wrist_limit = float(elbow_limit) if wrist_limit is None else float(wrist_limit)
        # momentum m in [0, 1): each joint has a velocity the command accelerates, v <- m v + (1 - m) joint_speed a
        # (a damped mass: the same top speed, time constant 1 / (1 - m) steps), the angle moves by v; a joint at
        # its limit stops (v = 0). 0: the command is the velocity (no momentum)
        self.momentum = float(momentum)
        if not 0.0 <= self.momentum < 1.0 or (self.momentum > 0 and kinematics != "arm"):
            raise ValueError("arm momentum: in [0, 1), kinematics 'arm'")
        self.n_joints = 3 if self.l3 > 0 else 2
        if self.l3 < 0 or (self.l3 > 0 and (kinematics != "arm" or not 0 < self.wrist_limit <= np.pi)):
            raise ValueError("arm l3: >= 0; l3 > 0 needs kinematics 'arm' and 0 < wrist_limit <= pi")
        self.elbow_limit, self.radius, self.progress = float(elbow_limit), float(radius), float(progress)
        self.reach_reward, self.max_steps, self.near = float(reach_reward), int(max_steps), float(near)
        self.min_reach, self.noise, self.blob = float(min_reach), float(noise), int(blob)
        self.width, self.hand_blob = int(width), int(hand_blob)
        self.record_every, self.record_dir = int(record_every), str(record_dir)
        self.curriculum = None if curriculum is None else {"start": 0.0, "step": 0.1, "threshold": 0.5, "window": 100,
                                                           "dist0": 0.2, "radius0": 0.25, **dict(curriculum)}
        if self.curriculum is not None:     # an extended top (knee < 1): beyond the knee only precision and speed tighten
            self.curriculum = {"knee": 1.0, "radius1": float(radius), **self.curriculum}
            k = float(self.curriculum["knee"])
            if not 0.0 < k <= 1.0 or self.curriculum["radius1"] <= 0:
                raise ValueError("arm curriculum: knee in (0, 1], radius1 > 0")
        self.level = 1.0 if self.curriculum is None else float(self.curriculum["start"])
        self._hits = []
        if reward_mode not in ("progress", "sign", "reach"):
            raise ValueError("arm reward_mode must be 'progress', 'sign' or 'reach'")
        self.episode_per_target = bool(episode_per_target)
        if view == "hand_image" and (kinematics != "arm" or tuple(inp_shape)[2:] != (3,)
                                     or inp_shape[0] != inp_shape[1]):
            raise ValueError("arm view 'hand_image': kinematics 'arm' and a square 3-channel (RGB) input")
        if kinematics not in ("arm", "point", "polar") or view not in ("allo", "ego", "joint", "body", "hand",
                                                                       "hand_image") or \
                (view == "ego" and kinematics != "point") or (view in ("joint", "body", "hand") and kinematics == "point"):
            raise ValueError("arm: kinematics 'arm', 'point' or 'polar', view 'allo', 'ego' (point only), 'joint' or "
                             "'body' / 'hand' (arm / polar)")
        self.kinematics, self.view, self.point_reach = kinematics, view, float(point_reach)
        self.joint_sigma, self.elbow_amp = float(joint_sigma), float(elbow_amp)
        self.hand_span = float(l1) + float(l2) + self.l3 if hand_span is None else float(hand_span)
        
        self.reward_w = 0.0
        self.progress_fade = None if progress_fade is None else float(progress_fade)
        if self.progress_fade is not None and (self.progress_fade <= 0 or curriculum is None or reward_mode != "progress"):
            raise ValueError("arm progress_fade: > 0, with a curriculum and reward_mode 'progress'")
        if self.episode_per_target and not continuous:
            raise ValueError("arm episode_per_target needs continuous")
        self.continuous, self.target_steps, self.segment_steps = bool(continuous), int(target_steps), int(segment_steps)
        self.reward_mode, self.sign_reward = reward_mode, float(sign_reward)
        if self.curriculum is not None:
            self.curriculum = {"up": 0.001, "down": 0.001, **self.curriculum}
        self._started, self._tsteps, self.reaches, self.timeouts = False, 0, 0, 0
        self.target_time = None if target_time is None else {"slack": 4.0, "slack_hard": 2.0, "min_steps": 20,
                                                             **dict(target_time)}
        if self.target_time is not None and (not continuous or min(self.target_time["slack"],
                                                                   self.target_time["slack_hard"]) < 1.0):
            raise ValueError("arm target_time: continuous mode, slacks >= 1")
        self._tlimit = self.target_steps
        self.episode, self._rec = -1, None
        if not (0 < self.elbow_limit <= np.pi and self.l1 > 0 and self.l2 > 0 and self.reach <= 1.0):
            raise ValueError("arm: links > 0 with l1 + l2 + l3 <= 1 (the frame), 0 < elbow_limit <= pi")
        if not self.min_reach < self.reach - 2 * self.radius:
            raise ValueError("arm: min_reach leaves no room for targets")
        self.rng = np.random.default_rng(seed)
        self.switches = 0
        self.snake, self.done, self.steps = [None], False, 0
        self.theta = np.zeros(self.n_joints)
        self.vel = np.zeros(self.n_joints)
        self._win = None
        self.target = None
        self.last_cos, self.last_speed = float("nan"), 0.0
        self._obs = None

    # ---- kinematics
    @property
    def reach(self):
        return self.l1 + self.l2 + self.l3

    def wrist(self, theta=None):
        """The wrist (three-link arm; the two-link arm: the hand)."""
        t = self.theta if theta is None else theta
        if self.n_joints == 2:
            return self.hand(t)
        return self.elbow(t) + self.l2 * np.array([np.cos(t[0] + t[1]), np.sin(t[0] + t[1])])

    def joints_xy(self, theta=None):
        """The arm's points from the shoulder to the hand: shoulder, elbow, (wrist,) hand."""
        t = self.theta if theta is None else theta
        pts = [np.zeros(2), self.elbow(t)] + ([self.wrist(t)] if self.n_joints == 3 else [])
        return pts + [self.hand(t)]

    def elbow(self, theta=None):
        t = self.theta if theta is None else theta
        if self.kinematics == "point":                  # point mode: theta holds the hand's position
            return np.array(t, dtype=np.float64)
        if self.kinematics == "polar":                  # one telescoping link: the "elbow" is the hand
            return self.hand(t)
        return self.l1 * np.array([np.cos(t[0]), np.sin(t[0])])

    def hand(self, theta=None):
        t = self.theta if theta is None else theta
        if self.kinematics == "point":
            return np.array(t, dtype=np.float64)
        if self.kinematics == "polar":                  # theta = (angle, length)
            return t[1] * np.array([np.cos(t[0]), np.sin(t[0])])
        hd = self.elbow(t) + self.l2 * np.array([np.cos(t[0] + t[1]), np.sin(t[0] + t[1])])
        if self.n_joints == 3:
            a = t[0] + t[1] + t[2]
            hd = hd + self.l3 * np.array([np.cos(a), np.sin(a)])
        return hd

    def _uv(self):
        """Progress below the curriculum's knee (u, 0..1) and beyond it (v, 0..1); knee 1: u = level, v = 0."""
        k = float(self.curriculum["knee"])
        return min(self.level / k, 1.0), (max(self.level - k, 0.0) / (1.0 - k) if k < 1.0 else 0.0)

    @property
    def cur_radius(self):
        if self.curriculum is None:
            return self.radius
        u, v = self._uv()
        c = self.curriculum
        return c["radius0"] + u * (self.radius - c["radius0"]) + v * (c["radius1"] - self.radius)

    @property
    def cur_max_dist(self):
        full = self.point_reach if self.kinematics == "point" else 2.0 * self.reach
        if self.curriculum is None:
            return full
        u, _ = self._uv()
        return 1.2 * self.cur_radius + self.curriculum["dist0"] + u * (full - self.curriculum["dist0"])

    def _new_target(self):
        rad, dmax = self.cur_radius, self.cur_max_dist
        dmin = 2 * rad if self.curriculum is None else 1.2 * rad
        if self.kinematics == "point":                  # an offset from the hand: any direction, distance in the band
            dmax = max(dmax, dmin + 1e-3) if self.curriculum is not None else self.point_reach
            ang = self.rng.uniform(0, 2 * np.pi); dist = self.rng.uniform(dmin, dmax)
            self.target = self.hand() + dist * np.array([np.cos(ang), np.sin(ang)])
            self._tsteps, self._inside = 0, 0
            self._set_limit()
            return
        for tries in range(100000):
            self.target = self.hand(self._random_theta())
            d = np.linalg.norm(self.offset)
            if np.linalg.norm(self.target) >= self.min_reach and dmin < d <= dmax:
                break
        self._tsteps, self._inside = 0, 0
        self._set_limit()

    def ideal_steps(self, target=None):
        """The fewest steps that bring the hand to `target` (default: the current one): every motor at full speed
        toward the target's pose (the motors move at once, so the slowest one sets the time; for the two-link arm the
        nearer of the two elbow solutions within the elbow limit)."""
        t = self.target if target is None else np.asarray(target, dtype=np.float64)
        v = self.joint_speed
        if self.kinematics == "point":
            return float(np.max(np.abs(t - self.hand())) / v)
        d = self.pose_error(t)
        if self.kinematics == "polar":
            return float(max(abs(d[0]) / v, abs(d[1]) / (v * (self.l1 + self.l2) / 2)))
        if self.momentum > 0:
            # the slowest joint at full speed covers at least v n - 2 v m / (1 - m) in n steps from any velocity
            # (a full reversal); every other joint, with the same room, can brake or reverse its momentum and land on
            # its angle at the same step: max |d| / v + 2 m / (1 - m)
            m = self.momentum
            return float(np.max(np.abs(d)) / v + 2.0 * m / (1.0 - m))
        return float(np.max(np.abs(d)) / v)

    def target_pose(self, target=None):
        """The joint angles that put the hand on `target` (default: the current one): polar (angle, length); arm the
        elbow solution within the limits nearest the current pose (the slowest joint's distance)."""
        t = self.target if target is None else np.asarray(target, dtype=np.float64)
        wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
        if self.kinematics == "polar":
            return np.array([np.arctan2(t[1], t[0]), np.clip(np.linalg.norm(t), self.min_reach / 2, self.l1 + self.l2)])
        if self.n_joints == 3:
            return self._target_pose3(t)
        c2 = np.clip((float(t @ t) - self.l1 ** 2 - self.l2 ** 2) / (2 * self.l1 * self.l2), -1.0, 1.0)
        best, pose = np.inf, None
        for e in (np.arccos(c2), -np.arccos(c2)):
            if abs(e) > self.elbow_limit + 1e-9:
                continue
            s1 = wrap(np.arctan2(t[1], t[0]) - np.arctan2(self.l2 * np.sin(e), self.l1 + self.l2 * np.cos(e)))
            cost = max(abs(wrap(s1 - self.theta[0])), abs(e - self.theta[1]))
            if cost < best:
                best, pose = cost, np.array([s1, e])
        return pose

    WRIST_GRID = 180         # three-link inverse kinematics: hand-link orientations tried (2 degrees apart)

    def _target_pose3(self, t):
        """Three-link arm: over a grid of the hand link's absolute orientation phi, the wrist goes to t - l3 (cos phi,
        sin phi), the shoulder and elbow from the two-link solution (both elbow signs, within the limits), the wrist
        angle phi - shoulder - elbow (within its limit); the pose whose slowest joint has the least to turn. The same
        grid and order on the device (rl/envs/arm_gpu.py), so both pick the same pose."""
        wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
        best, pose = np.inf, None
        l1, l2, l3 = self.l1, self.l2, self.l3
        for k in range(self.WRIST_GRID):
            phi = -np.pi + 2 * np.pi * k / self.WRIST_GRID
            wx, wy = t[0] - l3 * np.cos(phi), t[1] - l3 * np.sin(phi)
            c2 = (wx * wx + wy * wy - l1 * l1 - l2 * l2) / (2 * l1 * l2)
            if abs(c2) > 1.0:
                continue
            for e in (np.arccos(c2), -np.arccos(c2)):
                if abs(e) > self.elbow_limit + 1e-9:
                    continue
                s1 = wrap(np.arctan2(wy, wx) - np.arctan2(l2 * np.sin(e), l1 + l2 * np.cos(e)))
                w = wrap(phi - s1 - e)
                if abs(w) > self.wrist_limit + 1e-9:
                    continue
                cost = max(abs(wrap(s1 - self.theta[0])), abs(e - self.theta[1]), abs(w - self.theta[2]))
                if cost < best:
                    best, pose = cost, np.array([s1, e, w])
        return self.theta.copy() if pose is None else pose

    def pose_error(self, target=None):
        """target_pose - the current pose, joint 0 wrapped to [-pi, pi]."""
        d = self.target_pose(target) - self.theta
        d[0] = (d[0] + np.pi) % (2 * np.pi) - np.pi
        return d

    def _set_limit(self):
        if self.target_time is None:
            self._tlimit = int(np.ceil(self.target_steps + self.latency_steps)) + self.dwell_steps
            return
        c = self.target_time
        if self.curriculum is None:
            u, v, cur = self.level, 0.0, {}
        else:
            (u, v), cur = self._uv(), self.curriculum
        slack = (c["slack"] + u * (c["slack_hard"] - c["slack"])
                 + v * (cur.get("slack1", c["slack_hard"]) - c["slack_hard"]))
        min_steps = c["min_steps"] + v * (cur.get("min_steps1", c["min_steps"]) - c["min_steps"])
        self._tlimit = int(np.ceil(slack * self.ideal_steps() + min_steps + self.latency_steps)) + self.dwell_steps

    def _random_theta(self):
        if self.kinematics == "point":
            return np.zeros(2)
        if self.kinematics == "polar":                  # uniform over the reachable annulus
            lo, hi = self.min_reach, self.l1 + self.l2
            return np.array([self.rng.uniform(-np.pi, np.pi), np.sqrt(self.rng.uniform(lo * lo, hi * hi))])
        th = [self.rng.uniform(-np.pi, np.pi), self.rng.uniform(-self.elbow_limit, self.elbow_limit)]
        if self.n_joints == 3:
            th.append(self.rng.uniform(-self.wrist_limit, self.wrist_limit))
        return np.array(th)

    def _clip(self, theta):
        if self.kinematics == "point":                  # an open plane: nothing to clip
            return np.array(theta, dtype=np.float64)
        if self.kinematics == "polar":
            return np.array([(theta[0] + np.pi) % (2 * np.pi) - np.pi,
                             np.clip(theta[1], self.min_reach / 2, self.l1 + self.l2)])
        th = [(theta[0] + np.pi) % (2 * np.pi) - np.pi,           # the shoulder turns freely (wraps)
              np.clip(theta[1], -self.elbow_limit, self.elbow_limit)]
        if self.n_joints == 3:
            th.append(np.clip(theta[2], -self.wrist_limit, self.wrist_limit))
        return np.array(th)

    # ---- state
    @property
    def offset(self):
        return self.target - self.hand()

    @property
    def ctype(self):
        d = self.offset
        sector = int(np.floor((np.arctan2(d[1], d[0]) + np.pi) / (2 * np.pi) * 8)) % 8
        return sector + 8 * int(np.linalg.norm(d) >= self.near)

    @property
    def good(self):
        return bool(self.last_cos > np.cos(np.pi / 4))

    def move_info(self):
        dist = float("nan") if self.target is None else float(np.linalg.norm(self.offset))
        return {"cos": self.last_cos, "speed": self.last_speed, "dist": dist, "level": self.level}

    # ---- view
    def _cell(self, p):
        h, w, _ = self.inp_shape
        return (int(np.clip(np.floor((1.0 - p[1]) / 2.0 * h), 0, h - 1)),
                int(np.clip(np.floor((p[0] + 1.0) / 2.0 * w), 0, w - 1)))

    def _render(self):
        h, w, c = self.inp_shape
        if self.view in ("joint", "body", "hand", "hand_image"):
            self._obs = {"joint": self._joint_view, "body": self._body_view, "hand": self._hand_view,
                         "hand_image": self._hand_image_view}[self.view]()
            if self.trail_decay > 0:
                if self._trail_img is not None:
                    self._obs = np.maximum(self._obs, self.trail_decay * self._trail_img)
                self._trail_img = self._obs
            if self.noise > 0:
                self._obs = np.where(self.rng.random(self._obs.shape) < self.noise, 1.0 - self._obs, self._obs)
            return
        if self.view == "ego":                          # the hand at the centre, the target at its offset
            img = np.zeros((h, w, c))
            hb, bl = self.hand_blob, self.blob
            y, x = self._cell(np.zeros(2))
            img[max(0, y - hb):y + hb + 1, max(0, x - hb):x + hb + 1, 0] = 1.0
            ty, tx = self._cell(np.clip(self.offset, -0.999, 0.999))
            img[max(0, ty - bl):ty + bl + 1, max(0, tx - bl):tx + bl + 1, 1] = 1.0
            if self.noise > 0:
                img = np.where(self.rng.random(img.shape) < self.noise, 1.0 - img, img)
            self._obs = img
            return
        img = np.zeros((h, w, c))
        e, hd = self.elbow(), self.hand()
        n = 4 * max(h, w)
        wd = self.width
        for a, b in ((np.zeros(2), e), (e, hd)):
            for s in np.linspace(0.0, 1.0, n):
                y, x = self._cell(a + s * (b - a))
                img[max(0, y - wd):y + wd + 1, max(0, x - wd):x + wd + 1, 0] = 1.0
        if c > 2:
            y, x = self._cell(hd); hb = self.hand_blob
            img[max(0, y - hb):y + hb + 1, max(0, x - hb):x + hb + 1, 2] = 1.0
        ty, tx = self._cell(self.target)
        bl = self.blob
        img[max(0, ty - bl):ty + bl + 1, max(0, tx - bl):tx + bl + 1, 1] = 1.0
        if self.noise > 0:
            flips = self.rng.random(img.shape) < self.noise
            img = np.where(flips, 1.0 - img, img)
        self._obs = img

    def _joint_unit(self, pose):
        """A pose in map units: joint 0 / pi in [-1, 1) (periodic), joint 1 scaled to [-1, 1]."""
        if self.kinematics == "polar":
            lo, hi = self.min_reach / 2, self.l1 + self.l2
        else:
            lo, hi = -self.elbow_limit, self.elbow_limit
        return np.array([pose[0] / np.pi, 2 * (pose[1] - lo) / (hi - lo) - 1])

    def _bump(self, u, periodic=True):
        """A Gaussian bump at map units u (columns: u[0], periodic; rows: u[1], +1 at the top)."""
        h, w, _ = self.inp_shape
        cx, cy = (u[0] + 1) / 2 * w - 0.5, (1 - u[1]) / 2 * h - 0.5
        dx = np.arange(w) - cx
        if periodic:
            dx = (dx + w / 2) % w - w / 2
        dy = np.arange(h) - cy
        s2 = 2 * self.joint_sigma ** 2
        return np.exp(-dy[:, None] ** 2 / s2) * np.exp(-dx[None, :] ** 2 / s2)

    def _joint_view(self):
        h, w, c = self.inp_shape
        img = np.zeros((h, w, c))
        pose, tpose = self.theta, self.target_pose()
        img[..., 0] = self._bump(self._joint_unit(pose))
        if c > 1:
            img[..., 1] = self._bump(self._joint_unit(tpose))
        if c > 2:
            e = self._joint_unit(tpose) - self._joint_unit(pose)
            e[0] = (e[0] + 1) % 2 - 1                    # wrapped angle error, in [-1, 1)
            img[..., 2] = self._bump(np.array([e[0], np.clip(e[1] / 2, -1, 1)]))
        return img

    def hand_frame(self, p):
        """World point(s) p in the hand camera's frame, in units of hand_span: the hand at the origin, the shoulder
        straight below (on the -y axis)."""
        hd = self.hand()
        v = -hd                                          # hand -> shoulder
        rot = -np.pi / 2 - np.arctan2(v[1], v[0])        # turn it to point down
        c, s = np.cos(rot), np.sin(rot)
        d = np.asarray(p, dtype=np.float64) - hd
        return np.stack([c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1]], -1) / self.hand_span

    def _edge(self, u):
        m = np.max(np.abs(u))
        return u if m <= 0.999 else u * 0.999 / m       # beyond the frame: at the edge, in its direction

    # view "hand_image": the hand camera's scene as an RGB picture. Every object's colour mixes all three channels,
    # so no channel stands for one object: the network has to tell them apart by hue, shape and place
    IMAGE_COLOURS = {"target": (1.0, 0.5, 0.15), "link": (0.6, 0.65, 0.9), "joint": (0.75, 0.8, 1.0),
                     "hand": (1.0, 0.85, 0.6)}
    IMAGE_SIZES = {"link": 0.055, "joint": 0.075, "hand": 0.09, "target_min": 0.08}   # world units (radii)

    def image_layers(self):
        """The hand_image scene in frame units (hand_span = 1): [(kind, points, radius, colour, alpha)], painted in
        order. Shared by the host renderer and the device one (rl/envs/arm_gpu.py)."""
        C, S, span = self.IMAGE_COLOURS, self.IMAGE_SIZES, self.hand_span
        sh, el, hd = self.hand_frame(np.zeros(2)), self.hand_frame(self.elbow()), np.zeros(2)
        mid = [el] + ([self.hand_frame(self.wrist())] if self.n_joints == 3 else [])
        tg = self._edge(self.hand_frame(self.target))
        return [("disc", [tg], max(self.cur_radius, S["target_min"]) / span, C["target"], 1.0),
                ("seg", [sh] + mid + [hd], S["link"] / span, C["link"], 1.0),
                ("disc", [sh] + mid, S["joint"] / span, C["joint"], 1.0),
                ("disc", [hd], S["hand"] / span, C["hand"], 0.8)]

    def _hand_image_view(self):
        """The hand camera (as view 'hand': hand at the centre, shoulder straight below, +-hand_span) as a picture.
        Every object is drawn already blurred, in closed form: a Gaussian whose variance is the blur's
        ((image_blur cells)^2 + a pixel's box 1/12) plus the shape's own (a disc of radius r: r^2/4 per axis; a link
        of half-width r across it: r^2/3, along it the distance to the segment), with the shape's mass (amplitude
        capped at 1): small objects come out dimmer and wider, large ones saturated. Painted in order with alpha
        compositing: target disc (current reach radius, at least IMAGE_SIZES['target_min']; beyond the frame at the
        edge), links, shoulder and elbow joints, hand (alpha 0.8)."""
        h, w, _ = self.inp_shape
        px = 2.0 / w
        xs = (np.arange(w) + 0.5) / w * 2 - 1
        ys = 1 - (np.arange(h) + 0.5) / h * 2
        X, Y = np.meshgrid(xs, ys)
        sb2 = (self.image_blur * px) ** 2 + px * px / 12.0
        img = np.zeros((h, w, 3))
        for kind, pts, r, colour, alpha in self.image_layers():
            if kind == "disc":
                s2 = sb2 + r * r / 4.0
                amp = min(1.0, r * r / (2.0 * s2))
                d2 = np.min([(X - p[0]) ** 2 + (Y - p[1]) ** 2 for p in pts], axis=0)
            else:
                s2 = sb2 + r * r / 3.0
                amp = min(1.0, 2.0 * r / np.sqrt(2.0 * np.pi * s2))
                d2s = []
                for a, b in zip(pts[:-1], pts[1:]):
                    ab = b - a
                    t = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1]) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
                    d2s.append((X - a[0] - t * ab[0]) ** 2 + (Y - a[1] - t * ab[1]) ** 2)
                d2 = np.min(d2s, axis=0)
            cov = alpha * amp * np.exp(-d2 / (2.0 * s2))
            img = img * (1.0 - cov[..., None]) + cov[..., None] * np.asarray(colour)
        return img

    def _hand_view(self):
        h, w, c = self.inp_shape
        img = np.zeros((h, w, c))
        img[..., 0] = self._bump(self._edge(self.hand_frame(np.zeros(2))), periodic=False)
        if c > 1:
            p = self.elbow() if self.kinematics == "arm" else self.hand()
            img[..., 1] = self._bump(self._edge(self.hand_frame(p)), periodic=False)
            if self.n_joints == 3:                       # the wrist in the same channel as the elbow
                img[..., 1] = np.maximum(img[..., 1], self._bump(self._edge(self.hand_frame(self.wrist())),
                                                                 periodic=False))
        if c > 2:
            img[..., 2] = self._bump(self._edge(self.hand_frame(self.target)), periodic=False)
        return img

    def _body_view(self):
        h, w, c = self.inp_shape
        img = np.zeros((h, w, c))
        img[..., 0] = self._bump(self._joint_unit(self.theta))
        if c > 1:
            img[..., 1] = self._bump(self.hand(), periodic=False)
            if self.kinematics == "arm":
                img[..., 1] = np.maximum(img[..., 1], self.elbow_amp * self._bump(self.elbow(), periodic=False))
        if c > 2:
            img[..., 2] = self._bump(self.target, periodic=False)
        return img

    def reset(self):
        if self.curriculum is not None and self.episode >= 0 and not self.continuous:   # the episode that ended
            self._hits.append(len(self.snake) > 1)
            c = self.curriculum
            if len(self._hits) >= c["window"] and np.mean(self._hits[-c["window"]:]) >= c["threshold"]:
                self.level = min(1.0, self.level + c["step"]); self._hits = []
        self.snake, self.done, self.steps = [None], False, 0
        self.wait_count = self.wait_inc
        self.episode += 1
        if self.continuous and self._started:        # a new logging segment: the arm and its target carry on
            if self.episode_per_target:              # ... or a new target episode: the pose carries on
                self._new_target()
            self.last_cos, self.last_speed = float("nan"), 0.0
            self._win = (self.hand(), self.offset)
            self._rec = ({"theta": [self.theta.copy()], "reward": [0.0], "target": [self.target.copy()],
                          "rad": [self.cur_radius]}
                         if self.record_every > 0 and self.episode % self.record_every == 0 else None)
            self._render()
            return self._obs
        self._started = True
        self.theta = self._random_theta()
        self.vel = np.zeros(self.n_joints)
        self._new_target()
        self.last_cos, self.last_speed = float("nan"), 0.0
        self._win = (self.hand(), self.offset)
        self._rec = ({"theta": [self.theta.copy()], "reward": [0.0], "target": [self.target.copy()],
                          "rad": [self.cur_radius]}
                     if self.record_every > 0 and self.episode % self.record_every == 0 else None)
        self._render()
        return self._obs

    def _save_record(self):
        import os
        th = np.array(self._rec["theta"])
        el = np.stack([self.elbow(t) for t in th]); hd = np.stack([self.hand(t) for t in th])
        os.makedirs(self.record_dir, exist_ok=True)
        np.savez_compressed(os.path.join(self.record_dir, f"ep{self.episode:06d}.npz"), theta=th, elbow=el, hand=hd,
                            target=self.target, reward=np.array(self._rec["reward"]), reached=len(self.snake) > 1,
                            level=self.level, radius_now=self.cur_radius, kinematics=self.kinematics,
                            targets=np.array(self._rec["target"]), radii=np.array(self._rec["rad"]),
                            episode=self.episode, l1=self.l1, l2=self.l2, l3=self.l3, radius=self.radius,
                            wrist=np.stack([self.wrist(t) for t in th]))
        self._rec = None

    def get_local_img_observation(self):
        return self._obs

    def step(self, action):
        if self.done:
            raise Exception("Environment needs reset. Call env.reset().")
        boundary = self.wait_count == 0               # the training loop's per-move bookkeeping point
        self.wait_count = self.wait_inc if boundary else self.wait_count - 1
        a = np.clip(np.asarray(action, dtype=np.float64).ravel()[:self.n_joints], -1.0, 1.0)
        n0 = np.linalg.norm(self.offset)
        if self.kinematics == "polar":                # the extension joint moves in world units
            a = a * np.array([1.0, (self.l1 + self.l2) / 2])
        if self.momentum > 0:
            m = self.momentum
            self.vel = m * self.vel + (1.0 - m) * self.joint_speed * a
            raw = self.theta + self.vel
            self.theta = self._clip(raw)
            stop = np.abs(raw - self.theta) > 1e-12
            stop[0] = False                             # the shoulder wraps: never at a limit
            self.vel[stop] = 0.0
        else:
            self.theta = self._clip(self.theta + self.joint_speed * a)
        self.steps += 1
        from collections import deque
        if not hasattr(self, "_trail"):
            self._trail = deque(maxlen=150)
        self._trail.append(self.hand().copy())
        self._flash = max(0, getattr(self, "_flash", 0) - 1)
        d1 = np.linalg.norm(self.offset)
        if boundary:                                  # the move log's measures: the hand's displacement over the window
            h0, o0 = self._win
            dh = self.hand() - h0
            nd, no = np.linalg.norm(dh), np.linalg.norm(o0)
            self.last_cos = float(dh @ o0 / (nd * no)) if nd > 1e-12 and no > 1e-12 else 0.0
            self.last_speed = float(nd)
            self._win = (self.hand(), self.offset)
        if self.reward_mode == "sign":
            reward = self.sign_reward * float(np.sign(n0 - d1))
        elif self.reward_mode == "reach":
            reward = 0.0
        else:
            self.reward_w = min(
                1.0 if self.progress_fade is None else max(0.0, 1.0 - self.level / self.progress_fade),
                 self.reward_w
            )
            reward = self.reward_w  * self.progress * (n0 - d1)
        self._tsteps += 1
        self._inside = self._inside + 1 if d1 < self.cur_radius else 0
        if self._inside >= max(1, self.dwell_steps):
            self._flash = 15
            self.snake.append(None)
            reward += self.reach_reward
            self.reaches += 1
            if self.continuous:
                if self.curriculum is not None:
                    self.level = min(1.0, self.level + self.curriculum["up"])
                if self.episode_per_target:
                    self.done = True                 # the next target is drawn by reset(), from this pose
                else:
                    self._new_target()
            else:
                self.done = True
        elif self.continuous and self._tsteps >= self._tlimit:
            self.timeouts += 1
            if self.curriculum is not None:
                self.level = max(0.0, self.level - self.curriculum["down"])
            if self.episode_per_target:
                self.done = True
            else:
                self._new_target()
        elif not self.continuous and self.steps >= self.max_steps:
            self.done = True
        if self.continuous and self.steps >= self.segment_steps:
            self.done = True
        if self._rec is not None:
            self._rec["theta"].append(self.theta.copy()); self._rec["reward"].append(float(reward))
            self._rec["target"].append(self.target.copy()); self._rec["rad"].append(self.cur_radius)
            if self.done:
                self._save_record()
        self._render()
        return self._obs, reward, self.done

    def world_img(self, size=200):
        """The arm from above, RGB uint8 (size x size): the reachable disc, the links, the hand and its recent trail,
        the target (red; green for a few steps after a reach). Point kinematics: a frame of +-1 around the hand.
        Drawn at <= 120 px with each disc painted only inside its bounding box, then scaled up (cheap enough for the
        training loop's per-move frames)."""
        k = int(np.ceil(size / 120))
        n = size // k                                          # rendered at n px, scaled by k (n k <= size)
        c0 = self.hand() if self.kinematics == "point" else np.zeros(2)
        half, px = 1.0, 2.0 / n
        img = np.full((n, n, 3), 30, np.uint8)
        def disc(p, r, col):
            p = np.asarray(p, dtype=np.float64)
            cx, cy = (p[0] - c0[0] + half) / px, (half - (p[1] - c0[1])) / px      # pixel coordinates
            rr = max(r / px, 0.5)
            x0, x1 = int(max(0, np.floor(cx - rr))), int(min(n, np.ceil(cx + rr) + 1))
            y0, y1 = int(max(0, np.floor(cy - rr))), int(min(n, np.ceil(cy + rr) + 1))
            if x0 >= x1 or y0 >= y1:
                return
            yy, xx = np.mgrid[y0:y1, x0:x1]
            m = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= rr * rr
            img[y0:y1, x0:x1][m] = col
        if self.kinematics != "point":
            disc(np.zeros(2), self.reach, (70, 70, 70))
        if self.target is not None:
            disc(self.target, self.cur_radius, (60, 200, 90) if getattr(self, "_flash", 0) > 0 else (220, 70, 70))
        for p in list(getattr(self, "_trail", []))[::3]:
            disc(p, 1.2 * px, (90, 140, 220))
        if self.kinematics != "point":
            pts = self.joints_xy()
            for a, b in zip(pts[:-1], pts[1:]):
                for t in np.linspace(0, 1, max(8, int(np.linalg.norm(b - a) / px))):
                    disc(a + t * (b - a), 1.0 * px, (235, 235, 235))
            for p in pts[:-1]:
                disc(p, 2 * px, (200, 200, 200))
        disc(self.hand(), 2.5 * px, (60, 120, 255))
        if k == 1 and n == size:
            return img
        big = np.kron(img, np.ones((k, k, 1), np.uint8))
        pad = size - big.shape[0]
        return np.pad(big, ((pad // 2, pad - pad // 2), (pad // 2, pad - pad // 2), (0, 0)), constant_values=30)

    def img(self, scale=10):
        """The arm from above (left) next to the network's input (right), for the training loop's frames."""
        view = np.kron((np.clip(self._obs, 0, 1) * 255).astype(np.uint8), np.ones((scale, scale, 1), dtype=np.uint8))
        h = view.shape[0]
        return np.concatenate([self.world_img(h), np.full((h, 4, 3), 255, np.uint8), view], axis=1)
