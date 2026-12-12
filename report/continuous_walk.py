"""Uninterrupted walking check alongside the paired continuous push study."""

import mujoco
import numpy as np

from robot.checkpoint import read_json, write_json
from robot.continuous import CONDITIONS, METHODS, STREAMS
from robot.paths import RESULTS
from robot.payload import FIXED, Experiment, update
from robot.speed_transfer import TARGET
from robot.validation import build_episode, tracking_error
from robot.walker import CTRL_HZ, fallen


def walk(sim, seed, adaptive, normal, reference):
    w = sim.walker
    gain = 1.0 if adaptive else FIXED
    sim.configure(0, gain)
    w.friction = normal
    run = build_episode(w, seed, None, True, forward_speed=TARGET)
    rng = np.random.default_rng([seed, 88])
    lengths = rng.integers(7 * CTRL_HZ, 9 * CTRL_HZ, len(CONDITIONS))
    changes = np.cumsum([0, *lengths[:-1]]).tolist()
    samples, errors, windows = [], [], []
    fall = None
    for i in range(int(sum(lengths))):
        if i in changes:
            kg, friction = CONDITIONS[changes.index(i)]
            w.friction = normal if friction is None else friction
            w.model.body_mass[sim.pelvis] = sim.base + kg
            # Recompute model constants on scratch data to preserve the live trajectory.
            mujoco.mj_setConst(w.model, w.scratch)  # type: ignore[attr-defined]
            if not np.isclose(w.model.body_subtreemass[0], sim.total + kg):
                raise ValueError("Incorrect payload")
        row = run.step()
        if fallen(row["height"], row["tilt"]):
            fall = {"tick": i, "tilt": float(row["tilt"]), "height": float(row["height"])}
            break
        if i < CTRL_HZ:
            continue
        samples.append(row["q"][sim.knees])
        errors.append(tracking_error(w, w.cmd))
        if len(samples) == CTRL_HZ:
            angle = float(np.mean(samples))
            windows.append({"end": i + 1, "gain": gain, "knee": angle, "tracking": float(np.mean(errors))})
            if adaptive:
                gain = update(gain, angle, reference)
                w.kp, w.kd = sim.kp * gain, sim.kd * gain
            samples.clear()
            errors.clear()
    return {"changes": changes, "windows": windows, "fall": fall}


def main():
    sim = Experiment()
    normal = float(sim.walker.friction)
    reference = float(np.mean(read_json(RESULTS / "payload.json")["training"]["reference"]))
    records = []
    for seed in range(679000, 679000 + STREAMS):
        record: dict = {"seed": seed}
        for method in METHODS:
            result = walk(sim, seed, method == "adaptive", normal, reference)
            if result["fall"] and result != walk(sim, seed, method == "adaptive", normal, reference):
                raise ValueError(f"Unreproduced fall at {seed}")
            record[method] = result
        records.append(record)
        print(seed, [record[m]["fall"] for m in METHODS], flush=True)
    write_json(RESULTS / "continuous-walk.json", {"reference": reference, "normal_friction": normal, "records": records})


if __name__ == "__main__":
    main()
