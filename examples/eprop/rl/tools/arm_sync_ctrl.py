import numpy as np
def sync_command(env, margin=1.0):
    """Deadline-synchronised command: every joint aims to land on its target-pose angle `margin` steps before the
    target's time limit; per joint the constant setpoint s that covers d in R steps from velocity v0 under
    v <- m v + (1 - m) s: x_R = s R + (v0 - s) g, g = m (1 - m^R) / (1 - m)."""
    d, js, m = env.pose_error(), env.joint_speed, env.momentum
    if m == 0:
        return np.clip(50 * d, -1, 1)
    R = max(env._tlimit - env._tsteps - margin, 1.0)
    g = m * (1 - m ** R) / (1 - m)
    s = (d - env.vel * g) / max(R - g, 1e-6)
    return np.clip(s / js, -1, 1)
