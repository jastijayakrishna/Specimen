"""Can a walking humanoid notice from expected versus felt foot contact that it is about to fall? A first look; see experiments/step7_humanoid/NOTES.md.

Records mishap-free runs and runs with one mishap each on the walker of experiments/step7_humanoid/walker.py, then scores three alarms, each
with its threshold from mishap-free runs only: the mismatch between the foot contacts the gait clock leads to expect and
those felt, and two that expect nothing, the gyro's tilt rate and the tilt angle.

Run from the repo root: .venv/Scripts/python.exe -I experiments/step7_humanoid/run.py
Writes the logs to data/humanoid/runs/ (a cell already there is not recorded again) and experiments/step7_humanoid/results/results.json, and prints it.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).parent))          # -I leaves this folder off the path
from catch.calibrate import conformal_threshold
from catch.score import first_alarm, held_maxima
from walker import CFG, CONTACT_N, CTRL_HZ, MISHAP_S, PERIOD, Walker, episode, fallen

RUNS, OUT = Path("data/humanoid/runs"), Path("experiments/step7_humanoid/results/results.json")
# Runs per mishap and strength. Seeds count up through the cells in this order, so no two runs share one.
CELLS = ([(None, None, 350)] + [("push", v, 30) for v in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)]
         + [("slip", mu, 30) for mu in (0.2, 0.1, 0.05, 0.02)] + [("weak", scale, 30) for scale in (0.3, 0.2, 0.1, 0.0)])
FIT, CALIBRATE = 50, 150            # of the mishap-free runs: the first 50 give the expected contacts, the next 150 the thresholds, the rest the false alarms
ALPHA = 0.05                        # false alarms aimed for, per 10 s run
BINS = round(PERIOD * CTRL_HZ)      # the gait clock takes 40 values
WINDOW = 10                         # rows: every score is a mean over 0.2 s
START = MISHAP_S[0] * CTRL_HZ       # no score before 2 s, while the robot settles from its start in the air


def walk(seconds=20, robot="g1") -> dict:
    """The deploy script's own command, 0.5 m/s forward: is this the walker its authors show?"""
    walker = Walker(robot)
    walker.reset(np.array(CFG["cmd_init"], dtype=np.float32))
    began = time.perf_counter()
    rows = [walker.step() for _ in range(seconds * CTRL_HZ)]
    wall = time.perf_counter() - began
    height, tilt = (np.array([r[k] for r in rows[START:]]) for k in ("height", "tilt"))
    return {"forward_m_per_s": walker.data.qpos[0] / seconds, "height_m_min_mean_max": [height.min(), height.mean(), height.max()],
            "tilt_rad_max": float(tilt.max()), "fell": bool(fallen(height, tilt, walker.fall_height).any()), "simulated_s_per_wall_s": seconds / wall}


def path(mishap, strength) -> Path:
    return RUNS / (f"{mishap}_{strength}.npz" if mishap else "normal.npz")


def record():
    walker, seed = Walker(), 0
    RUNS.mkdir(parents=True, exist_ok=True)
    for mishap, strength, n in CELLS:
        if not path(mishap, strength).exists():
            runs = [episode(walker, s, mishap, strength) for s in range(seed, seed + n)]
            np.savez(path(mishap, strength), **{k: np.array([r[k] for r in runs]) for k in runs[0]})
        seed += n


def clock(phase):
    return np.rint(phase * BINS).astype(int) % BINS


def contact_state(foot_force):
    """0: no foot down, 1: left only, 2: right only, 3: both."""
    return (foot_force > CONTACT_N) @ np.array([1, 2])


def expected_contacts(log):
    """How often mishap-free walking is in each contact state at each value of the gait clock: [clock, state], rows summing to 1."""
    counts = np.zeros((BINS, 4))
    np.add.at(counts, (clock(log["phase"][:, START:]), contact_state(log["foot_force"][:, START:])), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def windowed(x, rows=WINDOW, start=START):
    """[run, row]: the mean of the last `rows` rows, and -inf before `start`."""
    total = np.cumsum(np.pad(x, ((0, 0), (rows, 0))), axis=1)
    out = (total[:, rows:] - total[:, :-rows]) / rows
    out[:, :start] = -np.inf
    return out


def surprise(felt_v):
    """[run, row]: how far the velocity the legs feel (forward, sideways) is from what they felt one gait cycle before, a mean over 3 rows."""
    gap = np.linalg.norm(felt_v[:, BINS:, :2] - felt_v[:, :-BINS, :2], axis=-1)
    return windowed(np.pad(gap, ((0, 0), (BINS, 0))), 3)


def scores(log, expected) -> dict:
    """Mismatch: how unusual the felt contact state is for the clock, 1 minus its share of mishap-free walking. Velocity: surprise().
    The other two expect nothing."""
    return {"mismatch": windowed(1 - expected[clock(log["phase"]), contact_state(log["foot_force"])]),
            "velocity": surprise(log["felt_v"]),
            "tilt_rate": windowed(np.linalg.norm(log["gyro"][..., :2], axis=-1)),
            "tilt": windowed(log["tilt"])}


def share(hits) -> dict:
    """With the exact (Clopper-Pearson) 95% interval."""
    k, n = int(np.sum(hits)), len(hits)
    return {"count": k, "of": n, "ci95": np.round(binomtest(k, n).proportion_ci(), 3).tolist() if n else None}


def quartiles(seconds):
    return np.quantile(seconds, [0, 0.25, 0.5, 0.75, 1]).round(2).tolist() if len(seconds) else None


def calibration(normal=None) -> tuple:
    """From the mishap-free runs alone (stage 2's unless given): the expected contacts and each score's threshold. Also those runs and their scores."""
    normal = normal or dict(np.load(path(None, None)))
    expected = expected_contacts({k: v[:FIT] for k, v in normal.items()})
    score = scores(normal, expected)
    return expected, {k: conformal_threshold(held_maxima(s[FIT:FIT + CALIBRATE]), ALPHA) for k, s in score.items()}, normal, score


def tables() -> dict:
    expected, threshold, normal, score = calibration()
    out = {"foot_down_share_by_clock": {"left": expected[:, [1, 3]].sum(axis=1).round(2).tolist(), "right": expected[:, [2, 3]].sum(axis=1).round(2).tolist()},
           "threshold": threshold, "mishap_free_runs_that_fell": int(fallen(normal["height"], normal["tilt"]).any(axis=1).sum()),
           "false_alarms_fresh_mishap_free": {k: share(held_maxima(s[FIT + CALIBRATE:]) > threshold[k]) for k, s in score.items()},
           "falls": {}, "still_down_at_10_s": [], "alarms": {}}
    for mishap in ("push", "slip", "weak"):
        cells = {strength: dict(np.load(path(mishap, strength))) for m, strength, _ in CELLS if m == mishap}
        out["falls"][mishap] = {str(strength): share(fallen(log["height"], log["tilt"]).any(axis=1)) for strength, log in cells.items()}
        log = {k: np.concatenate([cell[k] for cell in cells.values()]) for k in normal}
        fall, at = fallen(log["height"], log["tilt"]), log["mishap_row"]
        fell, fall_row = fall.any(axis=1), fall.argmax(axis=1)
        out["still_down_at_10_s"] += fall[fell, -1].tolist()
        out["alarms"][mishap] = {"mishap_to_fall_s": quartiles((fall_row - at)[fell] / CTRL_HZ)}
        for k, s in scores(log, expected).items():
            alarm = np.array([first_alarm(run[a:], threshold[k]) for run, a in zip(s, at)], dtype=float) + at      # nan: no alarm after the mishap
            before = alarm[fell] < fall_row[fell]
            out["alarms"][mishap][k] = {"delay_s": quartiles((alarm - at + 1)[~np.isnan(alarm)] / CTRL_HZ), "falls_with_alarm_before": share(before),
                                        "lead_s": quartiles((fall_row[fell] - alarm[fell])[before] / CTRL_HZ),
                                        "recoveries_with_alarm": share(~np.isnan(alarm[~fell]))}
    out["still_down_at_10_s"] = share(out["still_down_at_10_s"])
    return out


if __name__ == "__main__":
    began = time.perf_counter()
    out = {"walk": walk()}
    record()
    out |= tables() | {"wall_s": round(time.perf_counter() - began)}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
