"""A bound on the input projection into chosen layers (config "input_bound").

Every `every` environment moves, each postsynaptic neuron's incoming input weights are (1) scaled down if their L2
norm exceeds `l2` times its initial value, then (2) if `sum` is set, shifted by a common amount so that their sum is back
at its initial value (subtractive normalisation). With a uniform background in the input, (2) holds the neuron's
cue-independent drive fixed while letting the weights reorganise between pixels; (1) stops the spread (the drive from
fluctuations) from growing without limit. Local: a neuron only uses its own incoming synapses. Runs on the host,
because it needs postsynaptic sums (as InhibitionNormaliser)."""
import numpy as np


def bound_columns(g, post, l2_target, sum_target):
    """g with each postsynaptic column's L2 norm capped at l2_target[post] (None: no cap) and its sum shifted back to
    sum_target[post] (None: no shift)."""
    g = g.copy()
    n = np.bincount(post, minlength=len(l2_target if l2_target is not None else sum_target)).astype(np.float64)
    if l2_target is not None:
        norm = np.sqrt(np.bincount(post, weights=g * g, minlength=len(n)))
        scale = np.where(norm > l2_target, l2_target / np.maximum(norm, 1e-12), 1.0)
        g *= scale[post]
    if sum_target is not None:
        s = np.bincount(post, weights=g, minlength=len(n))
        g -= ((s - sum_target) / np.maximum(n, 1.0))[post]
    return g


class InputBound:
    def __init__(self, compiled_net, connections, every=50, l2=1.5, sum=True):
        """connections: the ml_genn input Connections to bound; l2: cap on each neuron's incoming L2 norm as a multiple
        of its initial value (None: no cap); sum: hold each neuron's summed incoming weight at its initial value."""
        self.every, self.moves, self.groups = int(every), 0, []
        for c in connections:
            sg = compiled_net.connection_populations[c]
            sg.pull_connectivity_from_device()
            post = np.asarray(sg.get_sparse_post_inds(), dtype=np.int64)
            sg.vars["g"].pull_from_device()
            g = np.asarray(sg.vars["g"].values, dtype=np.float64)
            n_post = int(np.prod(c.target().shape))
            l2_t = None if l2 is None else float(l2) * np.sqrt(np.bincount(post, weights=g * g, minlength=n_post))
            sum_t = np.bincount(post, weights=g, minlength=n_post) if sum else None
            self.groups.append((sg, post, l2_t, sum_t))

    def move(self):
        """Call once per environment move."""
        self.moves += 1
        if self.moves % self.every:
            return
        for sg, post, l2_t, sum_t in self.groups:
            sg.vars["g"].pull_from_device()
            g = np.asarray(sg.vars["g"].values, dtype=np.float64)
            sg.vars["g"].values = bound_columns(g, post, l2_t, sum_t).astype(sg.vars["g"].values.dtype)
            sg.vars["g"].push_to_device()
