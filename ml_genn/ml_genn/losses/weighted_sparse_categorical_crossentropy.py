import numpy as np

from .sparse_categorical_crossentropy import SparseCategoricalCrossentropy


class WeightedSparseCategoricalCrossentropy(SparseCategoricalCrossentropy):
    """Sparse categorical crossentropy with a per-example weight on the gradient (EventProp compiler only).
    Targets are a structured array with fields "label" (int) and "weight" (float); with weight = the advantage
    of the action taken this is the offline policy-gradient (actor) loss. A plain integer array means weight 1."""
    DTYPE = np.dtype([("label", np.uint8), ("weight", np.float32)])

    def set_target(self, genn_pop, y_true, shape, batch_size: int, example_timesteps: int):
        y_true = np.asarray(y_true)
        if y_true.dtype.names:
            labels, weights = y_true["label"], y_true["weight"]
        else:
            labels, weights = y_true, np.ones(len(y_true), np.float32)
        super().set_target(genn_pop, labels, shape, batch_size, example_timesteps)
        view = genn_pop.vars["SampleWeight"].view
        if batch_size == 1:
            view[:] = weights[:]
        else:
            view[:] = 0.0                 # a short last batch: the unused slots carry no gradient
            view[:len(weights), 0] = weights
        genn_pop.vars["SampleWeight"].push_to_device()
