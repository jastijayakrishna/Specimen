"""Repeat blind calibration and audit the archived paired trial records."""

import argparse
from math import degrees

import numpy as np

from robot.checkpoint import read_json, write_json
from robot.paths import RESULTS
from robot.payload import FIXED, IMPULSE, LOADS, QUIET, Experiment, N, summarize, update
from robot.speed_transfer import MENU, TARGET, push
from robot.validation import HORIZON

REPEATS = RESULTS / "payload-repeat.json"


def repeat():
    sim = Experiment()
    reference = float(np.mean([sim.measure(654000 + i, 0, 1) for i in range(5)]))
    rows = []
    for block in range(8):
        for index, kg in enumerate((0, *LOADS)):
            first = 655000 + 100 * block + 10 * index
            gain = 1.0
            angles = []
            for i in range(5):
                angle = sim.measure(first + i, kg, gain)
                angles.append(angle)
                gain = update(gain, angle, reference)
            # Same unseen walk with and without adaptation, excluded from feedback.
            before = sim.measure(first + 5, kg, 1.0)
            after = sim.measure(first + 5, kg, gain)
            rows.append(dict(kg=kg, first=first, angles=angles, gain=gain, before=before, after=after))
    return {"reference": reference, "rows": rows}


def check_repeats(data):
    target = data["reference"]
    if len(data["rows"]) != 24 or len({r["first"] for r in data["rows"]}) != 24:
        raise ValueError("Invalid repeat coverage")
    for kg in (0, *LOADS):
        rows = [r for r in data["rows"] if r["kg"] == kg]
        if len(rows) != 8:
            raise ValueError("Incomplete repeats")
        for r in rows:
            gain = 1.0
            for angle in r["angles"]:
                gain = update(gain, angle, target)
            if gain != r["gain"] or len(r["angles"]) != 5:
                raise ValueError("Invalid gain history")
        before, after = (np.abs([r[k] - target for r in rows]) for k in ("before", "after"))
        print(kg, [r["gain"] for r in rows], "knee MAE", before.mean(), after.mean(), "better", sum(after < before))


def audit(data):
    rows = data["rows"]
    training = data["training"]
    if len(training["reference"]) != 5:
        raise ValueError("Invalid reference")
    target = float(np.mean(training["reference"]))
    for kg in LOADS:
        block = training["blocks"][str(kg)]
        first = 651000 + 100 * LOADS.index(kg)
        if [r["seed"] for r in block["history"]] != list(range(first, first + 5)):
            raise ValueError("Invalid practice seeds")
        if block["gains"]["original"] != 1 or block["gains"]["fixed"] != FIXED:
            raise ValueError("Changed baseline")
        gain = 1.0
        for step in block["history"]:
            if step["gain"] != gain:
                raise ValueError("Broken gain history")
            gain = update(gain, step["knee_rad"], target)
            if step["next"] != gain:
                raise ValueError("Incorrect learner update")
        if len(block["history"]) != 5 or block["gains"]["learned"] != gain:
            raise ValueError("Unfrozen learner")
    for r in rows:
        if r["quiet"]:
            if r["onset"] is not None or r["angle"] is not None:
                raise ValueError("Disturbance in quiet record")
        elif type(r["onset"]) is not int or not 0 <= r["onset"] < HORIZON or not 0 <= r["angle"] < 2 * np.pi:
            raise ValueError("Invalid disturbance")
        if set(r["outcomes"]) != {"original", "fixed", "learned"}:
            raise ValueError("Missing method")
        for outcome in r["outcomes"].values():
            alarm, fall = outcome["alarm"], outcome["fall"]
            for t in (alarm, fall):
                if t is not None and (type(t) is not int or not 0 <= t < HORIZON):
                    raise ValueError("Invalid event time")
            if alarm is not None and fall is not None and alarm >= fall:
                raise ValueError("Alarm after fall")
            tracking = outcome["tracking"]
            if r["quiet"] and fall is None:
                if tracking is None or not np.isfinite(tracking) or tracking < 0:
                    raise ValueError("Invalid quiet tracking")
            elif tracking is not None:
                raise ValueError("Unexpected tracking value")
    if len(rows) != len(LOADS) * (N + QUIET) or summarize(rows, training) != data["summary"]:
        raise ValueError("Summary mismatch")


def diagnose(data):
    audit(data)
    for kg in LOADS:
        rows = [r for r in data["rows"] if r["kg"] == kg and not r["quiet"]]
        print(kg, data["summary"][str(kg)])
        for name in ("original", "fixed", "learned"):
            failed = [r for r in rows if r["outcomes"][name]["fall"] is not None]
            missed = sum(r["outcomes"][name]["alarm"] is None for r in failed)
            early = sum(r["outcomes"][name]["alarm"] is not None and r["outcomes"][name]["alarm"] < r["onset"] for r in rows)
            print(name, "missed falls", missed, "pre-push alarms", early)
        for i, sector in enumerate(("+X", "+Y", "-X", "-Y")):
            subset = [r for r in rows if int((degrees(r["angle"]) + 45) % 360 // 90) == i]
            print(sector, len(subset), [sum(r["outcomes"][m]["fall"] is not None for r in subset) for m in ("original", "fixed", "learned")])
        print("all fell", sum(all(o["fall"] is not None for o in r["outcomes"].values()) for r in rows))


def alternatives(gain):
    command, tempo, stiffness, *rest = MENU["quicker"]
    return {
        "learned": MENU["quicker"],
        "carry_on": MENU["carry_on"],
        "cap": (command, tempo, stiffness / gain, *rest),
        "stiff": MENU["stiff"],
    }


def confirm(data):
    """Score the two candidate fixes on separate pushes, including any new harms."""
    audit(data)
    sim = Experiment()
    rows = []
    for i, kg in enumerate(LOADS):
        gain = data["training"]["blocks"][str(kg)]["gains"]["learned"]
        sim.configure(kg, gain)
        menu = alternatives(gain)
        for seed in range(657000 + i * 100, 657032 + i * 100):
            row = push(sim.walker, seed, TARGET, IMPULSE, sim.gyro, menu, menu=menu)
            rows.append({"kg": kg, "seed": seed, "falls": row["falls"], "alarm": row["alarm"], "onset": row["onset"]})
    return rows


def replay_failures(data):
    """Explore alternatives on already-seen failures. Never feed them to the learner."""
    audit(data)
    sim = Experiment()
    failures = []
    for row in data["rows"]:
        original = row["outcomes"]["learned"]
        if row["quiet"] or original["fall"] is None:
            continue
        kg = row["kg"]
        gain = data["training"]["blocks"][str(kg)]["gains"]["learned"]
        sim.configure(kg, gain)
        menu = alternatives(gain)
        trial = push(sim.walker, row["seed"], TARGET, IMPULSE, sim.gyro, menu, menu=menu)
        if trial["alarm"] != original["alarm"] or trial["terminal"]["learned"]["row"] != original["fall"]:
            raise ValueError(f"Replay mismatch on {row['seed']}")
        failures.append({"seed": row["seed"], "kg": kg, "falls": trial["falls"]})
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--replay-failures", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.repeat:
        write_json(REPEATS, repeat())
    else:
        data = read_json(RESULTS / "payload.json")
        diagnose(data)
        if args.confirm:
            write_json(RESULTS / "payload-confirm.json", confirm(data))
        if args.replay_failures:
            failures = replay_failures(data)
            write_json(RESULTS / "payload-failures.json", failures)
            print("Replayed", len(failures), "failures")
    check_repeats(read_json(REPEATS))
