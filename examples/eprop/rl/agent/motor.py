"""Motor decoding helpers: entropy error, joint velocities and Beta / surrogate policies for continuous actions."""
import numpy as np

def entropy_error(probs, coeff):
    """Error signal E for the policy readout that raises the policy's entropy.

    The readout descends along ZFilter * E (E plays the role of dLoss/dlogit), so E is the gradient of -coeff * H
    with respect to the logits: d(-H)/dz_k = p_k (log p_k + H), with H = -sum p log p."""
    p = np.asarray(probs, dtype=np.float64)
    logp = np.log(np.clip(p, 1e-8, 1.0))
    h = -(p * logp).sum()
    return (coeff * p * (logp + h)).astype(np.float32)


def joint_velocities(stats, gain, soft=0.0):
    """Agonist-antagonist decoder for the arm: pools (2j, 2j+1) are joint j's flexor and extensor; each joint's velocity
    is gain * (flexor - extensor) / (flexor + extensor + soft) of the pools' statistics (0 when the denominator is 0),
    clipped to [-1, 1]. soft = 0 is the plain ratio (scale-free: sparse pools give large, noisy commands); soft > 0
    (in the statistic's units, e.g. spikes per neuron per step) shrinks the command when the pools are quiet, so only
    a real excess of one side over the other moves the joint."""
    s = np.asarray(stats, dtype=np.float64).reshape(-1, 2)
    tot = s.sum(1) + float(soft)
    w = np.where(tot > 0, (s[:, 0] - s[:, 1]) / np.where(tot > 0, tot, 1.0), 0.0)
    return np.clip(float(gain) * w, -1.0, 1.0)


def beta_policy(readout, rng, scale=1.0, max_conc=50.0):
    """A Beta policy over bounded actions from antagonist readout pairs: for axis j, alpha = 1 + softplus(scale r_2j)
    and beta = 1 + softplus(scale r_2j+1) (both capped at max_conc, so the policy keeps some exploration), x ~
    Beta(alpha, beta), action = 2 x - 1 in [-1, 1] (no clipping). The mean is alpha / (alpha + beta), the probabilistic
    form of the flexor / extensor ratio decoder; alpha + beta (the pair's total drive) sets the concentration.
    Returns (action, PG, mean action); PG = -d log pi / d readout per unit (the convention of softmax - onehot):
    d log p / d alpha = ln x - psi(alpha) + psi(alpha + beta), d log p / d beta = ln(1 - x) - psi(beta) +
    psi(alpha + beta), times d alpha / d r = scale sigmoid(scale r) (0 where the cap binds)."""
    from scipy.special import digamma
    r = np.asarray(readout, dtype=np.float64).reshape(-1, 2) * float(scale)
    sp = np.logaddexp(0.0, r)                                  # softplus
    capped = 1.0 + sp > max_conc
    ab = np.minimum(1.0 + sp, max_conc)
    a, b = ab[:, 0], ab[:, 1]
    x = np.clip(rng.beta(a, b), 1e-6, 1 - 1e-6)
    common = digamma(a + b)
    dl = np.stack([np.log(x) - digamma(a) + common, np.log1p(-x) - digamma(b) + common], 1)
    dab = float(scale) / (1.0 + np.exp(-r)) * (~capped)
    pg = -(dl * dab).ravel()
    return 2 * x - 1, pg, 2 * a / (a + b) - 1


def joint_beta(traces, scale, rng, max_conc=50.0):
    """The Beta surrogate for the motor pools ("joints" decoder): for joint j, alpha = 1 + scale x the flexor pool's
    trace and beta = 1 + scale x the extensor pool's, x ~ Beta(alpha, beta), action = 2 x - 1 (bounded, no clipping;
    alpha, beta capped at max_conc). The mean alpha / (alpha + beta) is the ratio decoder's command in probabilistic
    form, and alpha + beta (co-activation of the antagonists) sets the precision. The score is exact with respect to
    each pool's trace: PG = -scale (ln x - psi(alpha) + psi(alpha + beta)) for the flexor, the same with ln(1 - x)
    and psi(beta) for the extensor (0 where the cap binds). Returns (action, PG, mean action)."""
    from scipy.special import digamma
    t = np.maximum(np.asarray(traces, dtype=np.float64).reshape(-1, 2), 0.0)
    raw = 1.0 + float(scale) * t
    capped = raw > max_conc
    ab = np.minimum(raw, max_conc)
    a, b = ab[:, 0], ab[:, 1]
    x = np.clip(rng.beta(a, b), 1e-6, 1 - 1e-6)
    common = digamma(a + b)
    dl = np.stack([np.log(x) - digamma(a) + common, np.log1p(-x) - digamma(b) + common], 1)
    pg = -(float(scale) * dl * (~capped)).ravel()
    return 2 * x - 1, pg, 2 * a / (a + b) - 1


class SurrogateGain:
    """A learned correction of the joint surrogate's credit: per joint j, an online estimate of the local Jacobian
    [d omega_j / d flexor_j, d omega_j / d extensor_j] of the decoded command with respect to the pools' traces,
    by normalised LMS on step-to-step changes, J += rate (d omega - J . d s) d s / (|d s|^2 + eps), d s the change of
    the two traces and d omega the change of the command the pools see (the efference copy of the decoded command, or
    proprioception: the executed movement, then with the exploration noise in it). It starts at the fixed
    surrogate's [1, -1] (scale `init`), so the early credit is unchanged, and learns from the body only what the
    surrogate assumes: the decoder's normalisation, asymmetry between the antagonists, saturation (a clipped joint's
    gain decays toward 0). `gains()` is J divided by the running mean of |J| (decay `norm_decay`), so the credit's
    overall scale (and e-prop's effective learning rate) stays that of the fixed surrogate and only the shape is
    learned. Two parameters per joint: the dimensionality is that of the action."""

    def __init__(self, joints, rate=0.05, eps=1e-6, init=1.0, norm_decay=0.999):
        self.J = np.tile(np.array([init, -init], dtype=np.float64), (int(joints), 1))
        self.rate, self.eps, self.nd = float(rate), float(eps), float(norm_decay)
        self.scale = float(init)
        self.prev = None

    def update(self, traces, command):
        s = np.asarray(traces, dtype=np.float64).reshape(-1, 2)
        w = np.asarray(command, dtype=np.float64).ravel()
        if self.prev is not None:
            ds, dw = s - self.prev[0], w - self.prev[1]
            err = dw - (self.J * ds).sum(1)
            self.J += self.rate * err[:, None] * ds / ((ds * ds).sum(1, keepdims=True) + self.eps)
            self.scale = self.nd * self.scale + (1 - self.nd) * float(np.abs(self.J).mean())
        self.prev = (s.copy(), w.copy())
        return self.gains()

    def gains(self):
        return self.J / max(self.scale, 1e-12)


def joint_surrogate(omega, sigma, rng, rho=0.0, state=None, gains=None):
    """Gaussian surrogate policy over the joint velocities: the action is a = omega + sigma * n (executed clipped to
    [-1, 1]); the policy error per pool is the score sent back through the pool membership, to joint j's flexor pool
    and its negative to the extensor pool (PG = -d log pi / d logit, as softmax - onehot is for the discrete
    surrogate; the derivative of the normalisation by the pools' total is left out).
    rho = 0: n is white, n = xi, and the error is (omega - a) / sigma = -xi.
    rho > 0: n is an Ornstein-Uhlenbeck process with per-step correlation rho and unit variance,
    n_t = rho n_{t-1} + sqrt(1 - rho^2) xi_t, so exploration is a committed movement held over ~1 / (1 - rho) steps.
    Given n_{t-1}, a_t is Gaussian with mean omega + sigma rho n_{t-1} and s.d. sigma sqrt(1 - rho^2), so the exact
    score is the innovation's: the error is -xi_t (unit scale, as for white noise).
    gains: None (the fixed surrogate: +1 to the flexor, -1 to the extensor) or (joints, 2) per-pool gains (a learned
    Jacobian, SurrogateGain.gains()): pool k of joint j gets -xi_j * gains[j, k].
    Returns (action, PG, new state); state is n (None: zeros)."""
    omega = np.asarray(omega, dtype=np.float64)
    xi = rng.standard_normal(omega.shape)
    rho = float(rho)
    if rho > 0.0:
        prev = np.zeros(omega.shape) if state is None else np.asarray(state, dtype=np.float64)
        n = rho * prev + np.sqrt(1.0 - rho * rho) * xi
    else:
        n = xi
    raw = omega + float(sigma) * n
    g = -xi                                   # the score of the sample drawn (the environment clips what it executes)
    if gains is not None:
        return np.clip(raw, -1.0, 1.0), (g[:, None] * np.asarray(gains, dtype=np.float64)).ravel(), n
    return np.clip(raw, -1.0, 1.0), np.stack([g, -g], axis=1).ravel(), n
