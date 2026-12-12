"""Blind payload compensation on simulated G1. Run with python -m robot.payload."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from scipy.stats import binomtest

from robot.checkpoint import Checkpoint, write_json
from robot.levers import steps
from robot.locks import job_lock
from robot.realistic_search import realistic_walker
from robot.sensor_factorial import freeze_plan
from robot.sensors import TriggerWatch
from robot.speed_transfer import ARCHIVE, MENU, TARGET
from robot.validation import HORIZON, RAW, build_episode, runtime_signature, tracking_error
from robot.walker import CTRL_HZ, fallen

ROOT = RAW / "blind-payload"
LOADS = (6, 14)
N, QUIET = 104, 16
FIXED = 1.25
IMPULSE = 1.25


def update(gain: float, observed: float, reference: float) -> float:
    """Correct excess knee flexion from the last walk. No load label enters this rule."""
    if not np.isfinite([gain, observed, reference]).all():
        raise ValueError("Invalid gain or knee measurement")
    error = observed - reference
    if abs(error) <= 0.035:
        return gain
    return round(float(np.clip(gain + 0.9 * error, 1.0, 1.5)), 3)


class Experiment:
    def __init__(self):
        self.walker, self.gyro = realistic_walker("g1")
        w = self.walker
        self.kp, self.kd = w.kp.copy(), w.kd.copy()
        self.pelvis = w.model.body("pelvis").id
        self.base = float(w.model.body_mass[self.pelvis])
        self.total = float(w.model.body_subtreemass[0])
        self.knees = [i for i in range(w.model.nu) if "knee" in w.model.joint(i + 1).name]
        if len(self.knees) != 2:
            raise ValueError("Expected two G1 knees")

    def configure(self, kg, gain):
        """Point mass at the pelvis inertial centre, with unchanged rotational inertia."""
        w = self.walker
        if w.model.body_mass[self.pelvis] != self.base + kg:
            w.model.body_mass[self.pelvis] = self.base + kg
            mujoco.mj_setConst(w.model, w.data)  # type: ignore[attr-defined]
        if not np.isclose(w.model.body_subtreemass[0], self.total + kg):
            raise ValueError("Stale model mass")
        w.kp, w.kd = self.kp * gain, self.kd * gain

    def measure(self, seed, kg, gain):
        self.configure(kg, gain)
        run = build_episode(self.walker, seed, None, True, forward_speed=TARGET)
        angles = []
        for i in range(2 * CTRL_HZ):
            row = run.step()
            if fallen(row["height"], row["tilt"]):
                raise ValueError(f"Calibration walk fell at seed {seed}")
            if i >= CTRL_HZ:
                angles.append(row["q"][self.knees])
        return float(np.mean(angles))

    def trial(self, seed, kg, gain, quiet):
        self.configure(kg, gain)
        w = self.walker
        run = build_episode(w, seed, None if quiet else IMPULSE, True, forward_speed=TARGET)
        self.walk_onset, self.angle = run.at, float(run.angle)
        cmd = w.cmd.copy()
        watch = TriggerWatch(np.inf, self.gyro, None)
        recovery = None
        errors = []
        alarm = fall = None
        for i in range(HORIZON):
            row = run.step() if recovery is None else next(recovery)
            if quiet and i >= 2 * CTRL_HZ:
                errors.append(tracking_error(w, cmd))
            if fallen(row["height"], row["tilt"]):
                fall = i
                break
            if recovery is None and "gyro" in watch.see(row):
                alarm = i
                recovery = steps(run, MENU["quicker"], row["felt_v"], cmd, HORIZON - run.row, observe=False)
        return {"alarm": alarm, "fall": fall, "tracking": float(np.mean(errors)) if quiet and fall is None else None}

    def case(self, case):
        kg, seed, quiet, gains = case
        results = {gain: self.trial(seed, kg, gain, quiet) for gain in set(gains.values())}
        return {
            "kg": kg,
            "seed": seed,
            "quiet": quiet,
            "onset": None if quiet else self.walk_onset,
            "angle": None if quiet else self.angle,
            "outcomes": {key: results[g] for key, g in gains.items()},
        }


def practice(sim):
    reference = [sim.measure(seed, 0, 1.0) for seed in range(650100, 650105)]
    target = float(np.mean(reference))
    blocks = {}
    for i, kg in enumerate(LOADS):
        gain = 1.0
        history = []
        for seed in range(651000 + 100 * i, 651005 + 100 * i):
            angle = sim.measure(seed, kg, gain)
            new = update(gain, angle, target)
            history.append({"seed": seed, "gain": gain, "knee_rad": angle, "next": new})
            gain = new
        blocks[str(kg)] = {"history": history, "gains": {"original": 1.0, "fixed": FIXED, "learned": gain}}
    return {"reference": reference, "blocks": blocks}


def cases(training):
    for i, kg in enumerate(LOADS):
        gains = training["blocks"][str(kg)]["gains"]
        for j in range(N + QUIET):
            yield kg, 652000 + 1000 * i + j, j >= N, gains


def summarize(rows, training):
    expected = [(kg, seed, quiet) for kg, seed, quiet, _ in cases(training)]
    if [(r["kg"], r["seed"], r["quiet"]) for r in rows] != expected:
        raise ValueError("Missing or mismatched evaluation cases")
    result = {}
    for kg in LOADS:
        pushed = [r["outcomes"] for r in rows if r["kg"] == kg and not r["quiet"]]
        quiet = [r["outcomes"] for r in rows if r["kg"] == kg and r["quiet"]]
        out = {}
        for name in ("original", "fixed", "learned"):
            saved = sum(r[name]["fall"] is not None and r["learned"]["fall"] is None for r in pushed)
            harmed = sum(r[name]["fall"] is None and r["learned"]["fall"] is not None for r in pushed)
            costs = [r[name]["tracking"] for r in quiet if r[name]["tracking"] is not None]
            out[name] = dict(
                falls=sum(r[name]["fall"] is not None for r in pushed),
                saved=saved,
                harmed=harmed,
                p=float(binomtest(saved, saved + harmed).pvalue) if saved + harmed else 1.0,
                quiet_falls=sum(r[name]["fall"] is not None for r in quiet),
                alarms=sum(r[name]["alarm"] is not None for r in quiet),
                tracking=float(np.mean(costs)) if costs else None,
            )
        old, new = out["original"], out["learned"]
        out["passed"] = bool(
            old["falls"] - new["falls"] >= 0.05 * N
            and new["quiet_falls"] == 0
            and new["tracking"] is not None
            and old["tracking"] is not None
            and new["tracking"] <= old["tracking"] + 0.05
        )
        result[str(kg)] = out
    return result


def initialize():
    global simulation
    simulation = Experiment()


def evaluate(case):
    return simulation.case(case)


def run(root: Path, workers: int):
    plan = {
        "runtime": runtime_signature("g1", *sorted(Path(__file__).parent.rglob("*.py")), ARCHIVE),
        "loads": LOADS,
        "pushes_each": N,
        "quiet_each": QUIET,
        "impulse": IMPULSE,
        "speed": TARGET,
        "rule": "Per load: >=5 fewer falls per 100 vs original, zero quiet falls, tracking increase <=0.05 m/s. Compare fixed separately.",
    }
    freeze_plan(root / "protocol.json", plan)
    training = practice(Experiment())
    freeze_plan(root / "training.json", training)
    print(training, flush=True)
    progress = Checkpoint(root / "trials.json", {**plan, "training": training})
    todo = list(cases(training))
    done = len(progress.rows.get("evaluation", []))
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        results = pool.map(evaluate, todo[done:])
        rows = progress.collect("evaluation", todo, lambda _: next(results))
    summary = summarize(rows, training)
    write_json(root / "result.json", {"plan": plan, "training": training, "rows": rows, "summary": summary})
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    with job_lock(ROOT, "study", "g1"):
        run(ROOT, args.workers)
