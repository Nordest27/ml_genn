"""headless pool_score: the policy error of the motor pools' own exploration noise, for e-prop.

With pool_credit and the motor rule's pool_noise_inject, every member of motor pool k receives the same noise sample
each step, xi_k = the pool's mean of its members' N(0, 1) samples (PoolNoise, variance 1 / n_k), on every synapse
that transmits (SynSig xi_k per spike). This is the exploration our rule uses. For e-prop the network's own noise is
then the policy: each transmitted spike adds SynSig xi_k to the drive, xi_k ~ N(0, 1 / n_k), so the exact score with
respect to the pool's per-spike drive is n_k xi_k / SynSig, and the policy error PG_k = -scale n_k xi_k / SynSig (the
softmax - onehot convention; independent of the noise level in expectation, so changing SynSig changes only the
variance of e-prop's gradient, not its scale) goes to the policy head's PGIn (EPropCompiler
policy_pg_input), and from there to the motor pools through the membership feedback, as a surrogate's error does.
No action-space noise is added: the command is the deterministic decoder's, so both rules explore identically.

Built on the device: one SPARSE synapse group motor neuron -> its pool's policy neuron, weight -scale / SynSig,
reading the member's PoolNoise every step (sum over the n_k members = -scale n_k xi_k / SynSig). The score reaches the
policy head in the step whose neuron update the noise enters, as the injected noise does.
"""
import numpy as np
from pygenn import VarAccess, create_var_ref, create_weight_update_model, init_postsynaptic, init_weight_update

_SCORE_WUM = create_weight_update_model(
    "pool_score", vars=[("g", "scalar", VarAccess.READ_ONLY)], pre_neuron_var_refs=[("Xi", "scalar")],
    synapse_dynamics_code="addToPost(g * Xi);")


class PoolScore:
    def __init__(self, motor_pop, pools, policy_pop, scale=1.0, syn_sigma=1.0):
        self.motor_pop, self.policy_pop, self.scale = motor_pop, policy_pop, float(scale)
        self.syn_sigma = float(syn_sigma)
        self.pools = np.asarray(pools).astype(np.uint32)

    def install(self, genn_model, neuron_populations, connection_populations=None):
        mp = neuron_populations[self.motor_pop]
        if "PoolNoise" not in mp.vars:
            raise ValueError("headless pool_score: the motor pools have no PoolNoise (set pool_credit)")
        self._models = [_SCORE_WUM]
        sg = genn_model.add_synapse_population(
            "PoolScore", "SPARSE", mp, neuron_populations[self.policy_pop],
            init_weight_update(_SCORE_WUM, {}, {"g": -self.scale / self.syn_sigma}, pre_var_refs={"Xi": create_var_ref(mp, "PoolNoise")}),
            init_postsynaptic("DeltaCurr"))
        sg.set_sparse_connections(np.arange(len(self.pools), dtype=np.uint32), self.pools)
        sg.post_target_var = "PGIn"
        self.group = sg
        return sg
