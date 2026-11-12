"""Does our FR3 model explain the joint torques REASSEMBLE recorded? Writes experiments/step6_real_robot/results/model_check_<folder>.json.

Free rows: the wrist sensor reads under FREE_N for half a second around the row. There the momentum
observer should find no outside torque, so what it does find is the error of model and torque sensors.
Touch rows: the wrist sensor reads over TOUCH_N. There the observer's hand force should match it.
The unpublished mass on the flange is fitted on every second recording and judged on the others.

    .venv/Scripts/python.exe -m experiments.step6_real_robot.validate .        the original recordings in data/reassemble
    .venv/Scripts/python.exe -m experiments.step6_real_robot.validate port     the 30 Hz port in data/reassemble/port
"""
import json
import sys
from pathlib import Path

import numpy as np

from catch.sense.observer import hand_wrench, momentum_observer
from catch.world import OBSERVER_GAIN, SIM_DT, SIM_HZ
from experiments.step6_real_robot.fetch import DATA
from experiments.step6_real_robot.fr3 import fr3
from experiments.step6_real_robot.reassemble import free_rows, load

FREE_N, TOUCH_N = 2.0, 5.0
MARGIN = SIM_HZ // 4
RESULTS = Path(__file__).with_name("results")


def outside_torque(model, r):
    return momentum_observer(model, r["q"], r["qd"], r["joint_torque"], SIM_DT, OBSERVER_GAIN)


def fit_tool(paths):
    """Mass (kg) and centre of mass (m, flange frame) of the point mass that best removes the free-row error."""
    bare, unit = fr3(), fr3(1.0)
    gram, moment = np.zeros((4, 4)), np.zeros(4)
    for r in map(load, paths):
        free = free_rows(r["wrist_force"], FREE_N, MARGIN)
        q = r["q"][free]
        weight = unit.gravity_torque(q)
        columns = np.stack([weight - bare.gravity_torque(q)]
                           + [fr3(1.0, axis).gravity_torque(q) - weight for axis in np.eye(3)], axis=2).reshape(-1, 4)
        gram += columns.T @ columns
        moment += columns.T @ -outside_torque(bare, r)[free].ravel()
    mass, *first_moment = np.linalg.solve(gram, moment)
    return float(mass), (np.array(first_moment) / mass).tolist()


def check(model, paths) -> dict:
    """Free-row torque error per joint (Nm) and touch-row agreement of the hand force with the wrist sensor (N)."""
    torque, ours, sensor = [], [], []
    for r in map(load, paths):
        est = outside_torque(model, r)
        touch = np.linalg.norm(r["wrist_force"], axis=1) > TOUCH_N
        torque.append(est[free_rows(r["wrist_force"], FREE_N, MARGIN)])
        ours.append(hand_wrench(model, r["q"][touch], est[touch])[:, :3])
        sensor.append(r["wrist_force"][touch])
    torque, ours, sensor = (np.concatenate(x) for x in (torque, ours, sensor))
    return {
        "free_rows": len(torque), "touch_rows": len(ours),
        "free_torque_rms_nm": np.sqrt((torque ** 2).mean(axis=0)).round(3).tolist(),
        "free_torque_mean_nm": torque.mean(axis=0).round(3).tolist(),
        "touch_force_correlation_xyz": [round(float(np.corrcoef(ours[:, k], sensor[:, k])[0, 1]), 3) for k in range(3)],
        "touch_force_correlation_xyz_sensor_below_and_above_zero": [[round(float(np.corrcoef(ours[side, k], sensor[side, k])[0, 1]), 3)
                                                                    for side in (sensor[:, k] < 0, sensor[:, k] > 0)] for k in range(3)],
        "touch_force_rms_error_n_xyz": np.sqrt(((ours - sensor) ** 2).mean(axis=0)).round(2).tolist(),
        "touch_sensor_rms_n_xyz": np.sqrt((sensor ** 2).mean(axis=0)).round(2).tolist(),
    }


def main(folder):
    paths = sorted((DATA / folder).glob("*.h5"))
    mass, com = fit_tool(paths[::2])
    out = {
        "fitted_on": [p.stem for p in paths[::2]], "judged_on": [p.stem for p in paths[1::2]],
        "tool_mass_kg": mass, "tool_com_m": com,
        "published_model": check(fr3(), paths[1::2]),
        "with_fitted_tool": check(fr3(mass, com), paths[1::2]),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"model_check_{(DATA / folder).resolve().name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
