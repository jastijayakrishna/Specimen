"""Stage GB: does reading friction joint by joint find a gearbox that really failed? Protocol in report/notes.md.

ME-AD (Zenodo 20817531, CC BY-SA 4.0) holds a robot arm that repeats its work until the gearbox of joint 3, which was made to lose its
lubricant, fails. Each joint's torque is explained by the arm's motion in its first cycles; what later cycles need beyond that is friction.
Operation 1050 was practice; the other fifteen, all recorded on the same arm over the same life, are the test.

    python -m robot.gearbox --data path/to/ME-AD --workers 4
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

from robot.checkpoint import write_json, write_trials
from robot.paths import RESULTS

OUT, TRIALS = RESULTS / "gearbox.json", RESULTS / "gearbox-trials.json.gz"
PRACTICE: str = "1050"
TEST: tuple[str, ...] = ("1051", "1052", "1053", "1100", "1101", "1102", "1103", "2000", "2100", "2200", "2300", "2400", "2500", "3000", "3100")
JOINTS, BAD = 6, 2                                # the joint whose gearbox failed, counted from 0
FIRST, CHECK = 70, 8                              # cycles its makers call healthy; cycles read together
SMOOTH, EDGE, SHORT = 3, 25, 100                  # samples (281 a second): smoothing, cut from each end, fewest in a cycle that is read
SLOW = 0.02                                       # rad/s below which friction's direction is blurred
BACK = (40, 10)                                   # a check is compared with the same joint's median from 40 to 10 checks before
LINE, END = 0.35, 13                              # alarm: two checks in a row this far above, in healthy frictions; checks at the end that may be the failure


def rows(cycle: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray]:
    """What joint j's torque is explained by (gravity, every joint's acceleration, its own speed, its direction last), and that torque."""
    a = gaussian_filter1d(cycle, SMOOTH, axis=0)[EDGE:-EDGE]
    q, dq = a[:, :6], a[:, 6:12]
    lean = np.cumsum(q[:, [1, 2, 4]], 1)
    return np.c_[np.ones(len(a)), np.sin(lean), np.cos(lean), a[:, 12:18], dq[:, j], np.tanh(dq[:, j] / SLOW)], a[:, 18 + j]


def friction(cycles: list[np.ndarray]) -> np.ndarray:
    """Friction added since the first cycles, cycles x joints, in each joint's friction when healthy."""
    out = np.zeros((len(cycles), JOINTS))
    for j in range(JOINTS):
        first = [rows(c, j) for c in cycles[:FIRST]]
        model = np.linalg.lstsq(np.concatenate([x for x, _ in first]), np.concatenate([y for _, y in first]), rcond=1e-8)[0]
        for i, c in enumerate(cycles):
            x, y = rows(c, j)
            gain, added, _ = np.linalg.lstsq(np.c_[x @ model, x[:, -1], np.ones(len(x))], y, rcond=None)[0]
            out[i, j] = added / gain / model[-1]
    return out


def read(task: tuple[Path, str]) -> dict[str, Any]:
    """An operation's checks: added friction by joint, and the samples a cycle takes."""
    folder, operation = task
    files = sorted((folder / "CSV" / f"{operation}_CSV").glob("*.csv"), key=lambda f: int(f.name.split("(")[1].split("-")[0]))
    cycles = [c for f in files if len(c := np.loadtxt(f, delimiter=",", ndmin=2)[:, :24]) >= SHORT and np.isfinite(c).all()]
    n = len(cycles) // CHECK

    def checks(x: np.ndarray) -> np.ndarray:
        return np.median(x[: n * CHECK].reshape(n, CHECK, -1), 1)

    return {"friction": checks(friction(cycles)).round(5).tolist(), "samples": checks(np.array([len(c) for c in cycles], float))[:, 0].tolist(), "files": len(files), "read": len(cycles)}


def risen(checks: Any) -> np.ndarray:
    """Each joint's friction above its own a while before, less what the other joints share, such as the arm warming up."""
    f = np.array(checks)
    own = f - np.array([[np.median(np.delete(row, j)) for j in range(JOINTS)] for row in f])
    return np.array([own[t] - np.median(own[t - BACK[0] : t - BACK[1]], 0) for t in range(BACK[0], len(own))])


def alarms(above: np.ndarray) -> np.ndarray:
    """Where two checks in a row are above their line."""
    return above & np.r_[np.zeros((1, *above.shape[1:]), bool), above[:-1]]


def judged(t: dict[str, Any]) -> dict[str, Any]:
    """The joint that rose most over the last checks, false alarms before the failure, and how many checks before the end the alarms came."""
    up = risen(t["friction"])
    alarm, ending = alarms(up > LINE), up[-END:]
    samples = np.array(t["samples"])
    slower = alarms(samples > samples[: FIRST // CHECK].max())[-END:]
    late = alarm[-END:, BAD]
    return {"checks": len(t["friction"]), "named": int(np.argmax(ending[-5:].mean(0))) + 1, "false_alarm": bool(alarm[:-END].any()), "found": bool(late.any()),
            "checks_before_the_end": int(END - np.argmax(late)) if late.any() else None, "highest_before": round(float(up[:-END].max()), 3), "highest_joint_3": round(float(ending[:, BAD].max()), 3),
            "slower_checks_before_the_end": int(END - np.argmax(slower)) if slower.any() else None}


def analysed(trials: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {op: judged(t) for op, t in trials.items()}
    test = [out[op] for op in TEST]
    counts = {"named": sum(r["named"] == BAD + 1 for r in test), "false_alarm": sum(r["false_alarm"] for r in test), "found": sum(r["found"] for r in test)}
    return out | {"counts": counts, "verdicts": {"gb1": counts["named"] >= 12, "gb2": counts["false_alarm"] <= 3, "gb3": counts["found"] >= 12}}


def run(folder: Path, workers: int) -> None:
    with ProcessPoolExecutor(workers) as pool:
        trials = dict(zip((PRACTICE, *TEST), pool.map(read, [(folder, op) for op in (PRACTICE, *TEST)]), strict=True))
    write_trials(TRIALS, trials)
    write_json(OUT, analysed(trials))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.data, args.workers)
