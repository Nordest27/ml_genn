"""Config transforms for the scale search (hpo/scale_search_plan.md): one Snake config -> the four task/depth runs of a
candidate, plus the controls.

    python hpo/scale_base.py SNAKE.json OUT_DIR NAME [--arm] [--eprop] [--pools-frozen] [--hidden-frozen]
                             [--calibrate HZ] [--steps N]

to_arm: the arm task parts of ARM_SRC (arm block, discount/trace lambdas, joints decoder with the network surrogate,
gain/decay/balance, fields shape 15, arm input scale) on top of the Snake config's rules and layers; the discrete-
decoder-only keys (pool_homeo, surrogate_tau) are dropped. to_eprop: the hidden rule without the flip-effect links
(jacobian 0, jacobian_* removed), motor and field rules not used as link sources, no teacher. freeze_pools: motor
optimiser lr 0. freeze_hidden: every hidden layer's lr 0 (the floor: only the readout/value parts learn).
Every output gets its own csv_prefix (= NAME) so no run overwrites another's CSV.
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

EPROP = Path(__file__).resolve().parent.parent
ARM_SRC = EPROP / "configs" / "arm_jac_2026-12-10" / "jac.json"
ARM_TOP = ("arm", "move_log", "gamma_env", "td_lambda_env", "episodic_traces", "entropy_bonus", "selection",
           "visualize")
ARM_HEADLESS = ("decoder", "joints_dist", "gain", "joints_decay", "joints_balance")


WRIST = {"l1": 0.3, "l2": 0.3, "l3": 0.3}     # three-link arm: equal links (reach 0.9, as the two-link arm), wrist range = elbow range


def to_arm(cfg, arm_src=ARM_SRC, steps=10e6, wrist=False, momentum=0.0):
    cfg, src = copy.deepcopy(cfg), json.load(open(arm_src))
    for k in ARM_TOP:
        if k in src:
            cfg[k] = copy.deepcopy(src[k])
    for k in ARM_HEADLESS:
        if k in src.get("headless", {}):
            cfg.setdefault("headless", {})[k] = src["headless"][k]
    for k in ("pool_homeo", "surrogate_tau"):
        cfg.get("headless", {}).pop(k, None)
    # one step of extra time per hidden layer on every target's limit (run.py: latency_steps = latency_per_layer x
    # depth): the minimum that lets a perfect network of any depth do a perfect job (user 2026-12-28)
    cfg["arm"]["latency_per_layer"] = 1.0
    if wrist:       # shoulder, elbow, wrist: six motor pools (user 2026-12-29: a harder arm)
        cfg["arm"].update(WRIST)
    if momentum:    # joint momentum (user 2026-12-29): the command accelerates each joint, the arm must brake ahead
        cfg["arm"]["momentum"] = float(momentum)
    cfg["network"]["fields"]["shape"] = src["network"]["fields"].get("shape", 15)
    cfg["network"]["input"] = copy.deepcopy(src["network"]["input"])
    cfg["max_timesteps"] = steps
    return cfg


def to_eprop(cfg):
    cfg = copy.deepcopy(cfg)
    hr = cfg["hidden_rule"]
    hr["jacobian"] = 0
    for k in [k for k in hr if k.startswith("jacobian_")]:
        del hr[k]
    cfg.get("headless", {}).get("motor_rule", {})["jacobian_source"] = False
    fr = cfg["network"]["fields"].get("rule")
    if isinstance(fr, dict):
        fr["jacobian_source"] = False
    cfg.pop("teacher", None)
    return cfg


def freeze_pools(cfg):
    cfg = copy.deepcopy(cfg)
    mo = cfg.setdefault("headless", {}).setdefault("motor_optimiser", {"type": cfg.get("optimiser", "adabelief")})
    mo["lr"] = 0.0
    return cfg


def freeze_hidden(cfg):
    cfg = copy.deepcopy(cfg)
    for l in cfg["network"]["layers"]:
        l.setdefault("optimiser", {})["lr"] = 0.0
    return cfg


def name_it(cfg, name):
    cfg["csv_prefix"] = name
    if "arm" in cfg and cfg["arm"].get("record_dir"):
        cfg["arm"]["record_dir"] = f"outputs/arm_episodes_{name}"
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("snake")
    p.add_argument("out_dir")
    p.add_argument("name")
    p.add_argument("--arm", action="store_true")
    p.add_argument("--wrist", action="store_true", help="arm: the three-link arm (shoulder, elbow, wrist)")
    p.add_argument("--momentum", type=float, default=0.0, help="arm: joint momentum m in [0, 1)")
    p.add_argument("--eprop", action="store_true")
    p.add_argument("--pools-frozen", action="store_true")
    p.add_argument("--hidden-frozen", action="store_true")
    p.add_argument("--calibrate", type=float, default=0.0, help="target Hz (0: no calibration)")
    p.add_argument("--steps", type=float, default=0.0)
    p.add_argument("--note", default="")
    a = p.parse_args()
    cfg = json.load(open(a.snake))
    if a.arm:
        cfg = to_arm(cfg, wrist=a.wrist, momentum=a.momentum)
    if a.eprop:
        cfg = to_eprop(cfg)
    if a.calibrate > 0:
        sys.path.insert(0, str(EPROP / "calib_narrow"))
        from calibrate_config import calibrate_config
        cfg, _ = calibrate_config(cfg, a.calibrate, str(EPROP / "calib_narrow" / "work"), evaluate=False, backend="single_threaded_cpu")
    if a.pools_frozen:
        cfg = freeze_pools(cfg)
    if a.hidden_frozen:
        cfg = freeze_hidden(cfg)
    if a.steps > 0:
        cfg["max_timesteps"] = a.steps
    cfg = name_it(cfg, a.name)
    meta = cfg.setdefault("_meta", {})
    meta["local_config"] = False
    meta["derived"] = {"from": str(a.snake), "arm": a.arm, "eprop": a.eprop, "pools_frozen": a.pools_frozen,
                       "hidden_frozen": a.hidden_frozen, "calibrate_hz": a.calibrate}
    if a.note:
        meta["note"] = a.note
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, a.name + ".json")
    json.dump(cfg, open(out, "w"), indent=2)
    print(out)


if __name__ == "__main__":
    main()
