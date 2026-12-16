"""freeze_check: the comparison flags moved frozen weights and changed connectivity, and passes a clean run.
(The GPU check itself: python rl/tools/freeze_check.py CONFIG.json ...)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import freeze_check as FC  # noqa: E402


class Dump(dict):
    @property
    def files(self):
        return list(self.keys())


def dump(w_top, w_bot, post_top=(0, 1)):
    meta = np.array([("Conn_Pop1_Pop2", "L1_E", "L2_E", 0), ("Conn_Pop0_Pop1", "in", "L1_E", 0),
                     ("JacFb_Pop2_Pop1", "L2_E", "L1_E", 0)], dtype=object)
    return Dump(meta=meta,
                Conn_Pop1_Pop2=np.array(w_top, np.float32), Conn_Pop1_Pop2__pre=np.array([0, 0], np.int32),
                Conn_Pop1_Pop2__post=np.array(post_top, np.int32),
                Conn_Pop0_Pop1=np.array(w_bot, np.float32), JacFb_Pop2_Pop1=np.array([0.0, 0.0], np.float32))


CFG = {"network": {"layers": [{}, {"optimiser": {"lr": 0.0}}]}, "headless": {"motor_optimiser": {"lr": 0.0}}}


def test_claimed_targets():
    frozen, plastic = FC.frozen_targets(CFG)
    assert frozen == ["L2_", "policy_field"] and plastic == ["L1_"]


def test_clean_run_passes():
    ok, _ = FC.compare(dump([1, 2], [3, 4]), dump([1, 2], [3.5, 4]), *FC.frozen_targets(CFG))
    assert ok


def test_moved_frozen_weight_fails():
    ok, lines = FC.compare(dump([1, 2], [3, 4]), dump([1, 2.001], [3.5, 4]), *FC.frozen_targets(CFG))
    assert not ok and any("frozen weights moved" in l for l in lines)


def test_changed_connectivity_fails():
    ok, lines = FC.compare(dump([1, 2], [3, 4]), dump([1, 2], [3.5, 4], post_top=(0, 2)), *FC.frozen_targets(CFG))
    assert not ok and any("connectivity changed" in l for l in lines)


def test_no_plastic_change_fails():
    ok, lines = FC.compare(dump([1, 2], [3, 4]), dump([1, 2], [3, 4]), *FC.frozen_targets(CFG))
    assert not ok and any("no plastic" in l for l in lines)


def test_learned_feedback_links_may_move():
    end = dump([1, 2], [3.5, 4])
    end["JacFb_Pop2_Pop1"] = np.array([0.3, -0.1], np.float32)     # learned credit links are not claimed frozen
    ok, _ = FC.compare(dump([1, 2], [3, 4]), end, *FC.frozen_targets(CFG))
    assert ok
