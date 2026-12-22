"""Stage A of acting on an alarm: does a change of command at the alarm change whether the humanoid falls? See report/notes.md.

Each run goes to its first contact-mismatch alarm. From the state saved there every correction is tried: a command held
for 1 s, then the original command again, 5 s in all. The corrections were fixed before any outcome was seen.

Run from the repo root, after robot/recovery/run.py: .venv/Scripts/python.exe -I robot/recovery/branch.py
Writes the alarm states to data/humanoid/branches/ (a set already there is not recorded again) and results/branching.json, and prints it.
"""

import json
import time
from typing import Any

import numpy as np

from robot.checkpoint import load_npz, save_npz_atomic
from robot.paths import DATA, RESULTS
from robot.recovery.alarm import first_alarm
from robot.recovery.run import clock, scores, stage2_alarm
from robot.stats import share
from robot.walker import CONTACT_N, CTRL_HZ, SECONDS, Episode, Walker, config, fallen

STATES, OUT = DATA / "branches", RESULTS / "branching.json"
HOLD, HORIZON = 1 * CTRL_HZ, 5 * CTRL_HZ                # rows a correction is held, rows until the outcome is read
# The command held, from the original command and the pelvis velocity in the body frame. Training drew each command from -1 to 1.
CORRECTIONS = {
    "carry_on": lambda cmd, v: cmd,
    "stop": lambda cmd, v: 0 * cmd,
    "go_with_it": lambda cmd, v: np.array([*np.clip(v[:2], -1, 1), 0.0], dtype=np.float32),
    "turn_into_it": lambda cmd, v: np.array([cmd[0], cmd[1], np.clip(np.arctan2(v[1], v[0]) * CTRL_HZ / HOLD, -1, 1)], dtype=np.float32),
}
SETS = {"push": (1.5, 2.0, 2.5), "slip": (0.1, 0.05, 0.02), "weak": (0.1, 0.0)}        # the strengths where falls and recoveries mixed
RUNS = {"push": 70, "slip": 70, "weak": 150}            # per strength
FIRST_SEED = 2000
LOGGED = ("phase", "foot_force", "gyro", "tilt", "felt_v")      # what the alarm scores read


def known(
    last: dict[str, Any],
    cmd: np.ndarray,
    mismatch: float,
    expected: np.ndarray,
    default: np.ndarray | None = None,
) -> np.ndarray:
    """The 51 numbers the robot knows at a row: its last log row, its command, its mismatch score and the contacts its clock leads it to expect."""
    if default is None:
        default = np.array(config("g1")["default_angles"], dtype=np.float32)
    foot_down = expected[clock(last["phase"])]
    return np.concatenate([
        last["gravity"][:2],
        last["gyro"],
        last["q"] - default,
        last["qd"],
        last["torque"],
        cmd,
        [np.sin(2 * np.pi * last["phase"]), np.cos(2 * np.pi * last["phase"]), mismatch, foot_down[[1, 3]].sum(), foot_down[[2, 3]].sum()],
        last["foot_force"] > CONTACT_N,
    ])


def alarm_state(
    walker: Walker,
    seed: int,
    mishap: str | None,
    strength: float | None,
    expected: np.ndarray,
    threshold: dict[str, float],
) -> dict[str, Any] | None:
    """A run up to its first contact-mismatch alarm, then every correction from the state saved there. None if no alarm comes.

    x: what the robot knows at the alarm. fall_s: per correction, seconds from the alarm to the fall, nan without one."""
    run, rows, alarm = Episode(walker, seed, mishap, strength), [], {"mismatch": None}
    score: dict[str, np.ndarray] = {}
    while alarm["mismatch"] is None and len(rows) < SECONDS * CTRL_HZ:
        rows.append(run.step())
        score = scores({k: np.array([[r[k] for r in rows]]) for k in LOGGED}, expected)
        alarm = {k: first_alarm(s[0], threshold[k]) for k, s in score.items()}
    if alarm["mismatch"] is None:
        return None
    saved, cmd, last = run.save(), walker.cmd, rows[-1]
    velocity = walker.data.xmat[1].reshape(3, 3).T @ walker.data.qvel[:3]       # body 1 is the pelvis
    fall_s = np.full(len(CORRECTIONS), np.nan)
    for i, correct in enumerate(CORRECTIONS.values()):
        run.load(saved)
        for row in range(HORIZON):
            walker.cmd = correct(cmd, velocity) if row < HOLD else cmd
            now = run.step()
            if fallen(now["height"], now["tilt"]):
                fall_s[i] = (row + 1) / CTRL_HZ
                break
    return {
        "x": known(last, cmd, float(score["mismatch"][0, -1]), expected),
        "fall_s": fall_s,
        "seed": seed,
        "strength": strength,
        "alarm_row": alarm["mismatch"],
        "mishap_row": run.at,
        "tilt": last["tilt"],
        "tilt_rate_alarmed": alarm["tilt_rate"] is not None,
    }


def record(name: str, mishap: str | None, strengths: np.ndarray | list[float], seed: int) -> dict[str, np.ndarray]:
    """The alarm states of one run per strength, with seeds counting up from `seed`: recorded once, then read from data/humanoid/branches/<name>.npz."""
    target = STATES / f"{name}.npz"
    if not target.exists():
        walker, (expected, threshold) = Walker(), stage2_alarm()
        states = [alarm_state(walker, seed + i, mishap, float(strength), expected, threshold) for i, strength in enumerate(strengths)]
        kept = [s for s in states if s]
        save_npz_atomic(target, {"runs": len(strengths), **{k: np.array([s[k] for s in kept]) for k in kept[0]}})
    return load_npz(target)


def test_sets() -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """{mishap: {strength: alarm states}}, with seeds counting up from 2000 through the sets."""
    out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    seed = FIRST_SEED
    for mishap, strengths in SETS.items():
        out[mishap] = {}
        for strength in strengths:
            out[mishap][str(strength)] = record(f"{mishap}_{strength}", mishap, np.full(RUNS[mishap], strength), seed)
            seed += RUNS[mishap]
    return out


def matrix(fell: np.ndarray) -> dict[str, Any]:
    """fell: [alarm state, correction], carry on first. Help: a fall under carry on that the correction avoids. Harm: the reverse."""
    carry, others = fell[:, 0], list(CORRECTIONS)[1:]
    return {
        "falls": {name: share(fell[:, i]) for i, name in enumerate(CORRECTIONS)},
        "helps": {name: share(carry & ~fell[:, i + 1]) for i, name in enumerate(others)},
        "harms": {name: share(~carry & fell[:, i + 1]) for i, name in enumerate(others)},
        "best_is_not_carry_on": share(carry & ~fell.all(axis=1)),
        "oracle_falls": share(fell.all(axis=1)),
        "a_correction_changes_the_outcome": share((fell != carry[:, None]).any(axis=1)),
    }


if __name__ == "__main__":
    began, out = time.perf_counter(), {}
    for mishap, cells in test_sets().items():
        every = {k: np.concatenate([cell[k] for cell in cells.values()]) for k in ("fall_s", "alarm_row", "mishap_row", "tilt_rate_alarmed")}
        out[mishap] = {name: {"runs": int(cell["runs"]), "alarm_states": len(cell["fall_s"])} | matrix(~np.isnan(cell["fall_s"])) for name, cell in cells.items()}
        out[mishap]["all"] = matrix(~np.isnan(every["fall_s"])) | {
            "alarm_before_the_mishap": share(every["alarm_row"] < every["mishap_row"]),
            "tilt_rate_alarm_had_fired_too": share(every["tilt_rate_alarmed"]),
        }
    out["wall_s"] = round(time.perf_counter() - began)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
