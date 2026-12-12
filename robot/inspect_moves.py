"""Exploratory: what the H1's recoveries do to its body, and whether they would be safe on hardware.

On Stage P's test pushes (already read, so descriptive only) and on quiet walks: torque against the URDF's effort limits, how fast
torque changes, joint speed against the velocity limits, true ground reaction force against body weight, and the body's strategy
(crouch, stance width, steps taken) for doing nothing, the knob response, and the knob response with the learned joint moves.
The MuJoCo model itself has no torque limits.

    python -m robot.inspect_moves --workers 3
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import mujoco
import numpy as np

from robot.checkpoint import read_json, write_json
from robot.levers import steps
from robot.new_moves import ACT_S, TEST_SEED, alarm, network, unpack
from robot.new_moves import OUT as STAGE_P
from robot.paths import RESULTS
from robot.realistic_search import TEST_STRENGTH, realistic_walker
from robot.selector import menu
from robot.validation import HORIZON, build_episode
from robot.walker import CTRL_HZ, Walker, fallen

OUT = RESULTS / "inspect-moves.json"
EFFORT = np.array([200, 200, 200, 300, 40] * 2, float)  # unitree_rl_gym h1.urdf, N·m
SPEED = np.array([23, 23, 23, 14, 9] * 2, float)  # rad/s
PUSHES, QUIET = 128, range(836_700, 836_720)
WATCH = 3 * CTRL_HZ
ARMS = ("carry_on", "knob", "learned")


def ground(walker: Walker) -> float:
    """Total normal force of the floor on both feet (N), from the simulator's contacts."""
    total, wrench = 0.0, np.zeros(6)
    for i, c in enumerate(walker.data.contact):
        if walker.model.geom_bodyid[c.geom].min() == 0:
            mujoco.mj_contactForce(walker.model, walker.data, i, wrench)  # type: ignore[attr-defined]
            total += wrench[0]
    return total


def measure(walker: Walker, rows: Any, offsets: Any = None) -> dict[str, Any]:
    """Peaks over the watched rows, and the body's posture over the first ACT_S."""
    d, m = walker.data, walker.model
    feet = [m.body(n).id for n in ("left_ankle_link", "right_ankle_link")]
    weight = float(m.body_subtreemass[1] * 9.81)
    torque, rate, speed, force, height, width, down, moved = [], [], [], [], [], [], [], []
    last, contact, fell = d.ctrl.copy(), None, None
    for k, row in enumerate(rows):
        if fallen(row["height"], row["tilt"], walker.fall_height):
            fell = k + 1
            break
        if offsets is not None and k < ACT_S * CTRL_HZ:
            delta = offsets(row, k + 1).astype(np.float32)
            walker.target = walker.target + delta
            moved.append(delta)
        torque.append(np.abs(d.ctrl) / EFFORT)
        rate.append(np.abs(d.ctrl - last) / EFFORT)
        last = d.ctrl.copy()
        speed.append(np.abs(d.qvel[6:]) / SPEED)
        force.append(ground(walker) / weight)
        if k < ACT_S * CTRL_HZ:
            frame = d.xmat[1].reshape(3, 3)
            height.append(float(d.qpos[2]))
            width.append(float(abs((frame.T @ (d.xpos[feet[0]] - d.xpos[feet[1]]))[1])))
            touching = {int(m.geom_bodyid[c.geom].max()) for c in d.contact if m.geom_bodyid[c.geom].min() == 0}
            now = tuple(f in touching for f in feet)
            down.append(contact is not None and any(n and not c for n, c in zip(now, contact, strict=True)))
            contact = now
    torque_, rate_, speed_ = np.array(torque), np.array(rate), np.array(speed)
    return {
        "fell_s": None if fell is None else fell / CTRL_HZ,
        "peak_torque": float(torque_.max()),
        "share_over_limit": float((torque_ > 1).any(1).mean()),
        "peak_torque_step": float(rate_[1:].max()) if len(rate_) > 1 else 0.0,
        "peak_speed": float(speed_.max()),
        "peak_ground": float(max(force)),
        "height_m": float(np.mean(height)) if height else None,
        "stance_width_m": float(np.mean(width)) if width else None,
        "touchdowns": int(sum(down)),
        "offset_rad": np.mean(moved, 0).tolist() if moved else None,
    }


def push(task: tuple[int, list[float]]) -> dict[str, Any] | None:
    seed, theta = task
    walker, gyro = realistic_walker("h1")
    options = menu("h1")
    case = alarm(walker, gyro, seed, TEST_STRENGTH["h1"])
    if case is None:
        return None
    out: dict[str, Any] = {"seed": seed}
    for arm in ARMS:
        run = case["run"]
        run.load(case["state"])
        lever = options["carry_on" if arm == "carry_on" else "realistic_0"]
        moves = network(unpack(np.array(theta), "h1"), walker) if arm == "learned" else None
        out[arm] = measure(walker, steps(run, lever, case["felt"], case["command"], min(WATCH, HORIZON - run.row)), moves)
    return out


def quiet(seed: int) -> dict[str, Any]:
    walker, _ = realistic_walker("h1")
    run = build_episode(walker, seed, None, True)
    return measure(walker, (run.step() for _ in range(HORIZON)))


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("peak_torque", "share_over_limit", "peak_torque_step", "peak_speed", "peak_ground", "height_m", "stance_width_m", "touchdowns"):
        values = np.array([r[key] for r in rows if r[key] is not None], float)
        out[key] = {"median": float(np.median(values)), "p90": float(np.percentile(values, 90)), "max": float(values.max())}
    out["fell"] = sum(r["fell_s"] is not None for r in rows)
    return out


def run(workers: int) -> None:
    theta = read_json(STAGE_P)["h1"]["theta"]
    with ProcessPoolExecutor(workers) as pool:
        pushes = [r for r in pool.map(push, [(s, theta) for s in range(TEST_SEED["h1"], TEST_SEED["h1"] + PUSHES)]) if r is not None]
        walks = list(pool.map(quiet, QUIET))
    learned = [r["learned"]["offset_rad"] for r in pushes if r["learned"]["offset_rad"] is not None]
    result = {
        "pushes": len(pushes),
        "quiet_walks": summary(walks),
        **{arm: summary([r[arm] for r in pushes]) for arm in ARMS},
        "learned_mean_offset_rad": np.mean(learned, 0).round(4).tolist(),
        "rows": pushes,
    }
    write_json(OUT, result)
    for k in ("quiet_walks", *ARMS):
        print(k, {m: round(v["median"], 3) for m, v in result[k].items() if isinstance(v, dict)}, {m: round(v["max"], 3) for m, v in result[k].items() if isinstance(v, dict)})
    print("mean offset", result["learned_mean_offset_rad"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args().workers)
