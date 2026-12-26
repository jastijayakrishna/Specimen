"""Stage SC, two more arms: is a robot's own reading worth more than the calendar? The stronger and the present correction, told not what
the robot reads but the average of what all 24 read at that age, joint by joint, on Stage SC's robots and pushes. And the load on the motors
of the arms that never walked for a reading. Protocol in report/notes.md.

    python -m robot.ageing_calendar --workers 16
"""

import argparse
from typing import Any

import numpy as np

from robot import ageing as ag
from robot import ageing_everyday as el
from robot import ageing_stronger as sc
from robot import simulated
from robot.checkpoint import Checkpoint, read_trials, write_json, write_trials
from robot.paths import RESULTS

NAME = "ageing-calendar"
OUT, TRIALS = RESULTS / f"{NAME}.json", RESULTS / f"{NAME}-trials.json.gz"
ARMS = ("stronger", "everyday")                    # each told the average of the readings its own robots made
HEATED = ("reflex", "stiffer", *ARMS)


def average(lives: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """What all robots read at each check, on average."""
    return [{"age": now[0]["age"]} | {k: np.mean([x[k] for x in now], 0).tolist() for k in ("loss", "friction")} for now in zip(*lives, strict=True)]


def heat(task: tuple[str, int, int, dict[str, Any], list[float], Any]) -> list[float]:
    """The motors' mean squared torque in the check walks at the design life, as `lived` keeps it."""
    robot, base, c, body, torque, z = task
    k = sc.LIFE + 1
    return el.walked(robot, base, c, el.day(robot, base, c, body, torque, k, 1.0), torque, k, ag.EACH, z)["heat"].round(3).tolist()


def analysed(t: dict[str, Any], s: dict[str, Any]) -> dict[str, Any]:
    """`t`: this run's trials of one walker; `s`: Stage SC's."""
    interval = ag.intervals({arm: s["falls"][arm] for arm in ARMS} | {f"average {arm}": f for arm, f in t["falls"].items()})
    gap = {arm: interval(lambda r, p, arm=arm: (r[arm][p][:, 1:] - r[f"average {arm}"][p][:, 1:]).mean()) for arm in ARMS}
    return {"fall_rate": {arm: np.array(f, float).mean((0, 2)).round(4).tolist() for arm, f in t["falls"].items()}, "own_minus_average": gap,
            "hottest_motor": {arm: round(float(np.median((np.array(h) / np.array(s["torque"]) ** 2).max(1))), 4) for arm, h in t["heat"].items()},
            "verdicts": {goal: gap[arm]["ci95_with_pushes"][1] < 0 for goal, arm in (("sc7", "stronger"), ("sc8", "everyday"))}}


def run(workers: int, base: dict[str, int], source: Any, out: Any) -> None:
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    for robot, s in read_trials(source / f"{sc.NAME}-trials.json.gz").items():
        torque, bodies, share, fleet = s["torque"], s["bodies"], s["share"], {arm: average(s["lives"][arm]) for arm in ARMS}
        kept = Checkpoint(simulated.ROOT / f"{NAME}-{robot}.json", {"robot": robot, "bodies": bodies, "torque": torque, "fleet": fleet, "pushes": ag.PUSHES})

        def corrections(arm: str, age: float, bodies: Any = bodies, fleet: Any = fleet, share: float = share, torque: Any = torque) -> list[Any]:
            return [None if arm == "reflex" else el.told(arm, b, fleet.get(arm, []), age, share, torque) for b in bodies]

        plan = {(arm, k): corrections(arm, age) for arm in ARMS for k, age in enumerate(el.PUSHED)}
        tasks = [(robot, base[robot], el.day(robot, base[robot], c, b, torque, 100 + k, age), plan[arm, k][c]) for arm in ARMS for c, b in enumerate(bodies) for k, age in enumerate(el.PUSHED)]
        falls = np.array(kept.collect_in("pushes", tasks, el.tried, workers)).reshape(len(ARMS), len(bodies), len(el.PUSHED), ag.PUSHES)
        walks = [(robot, base[robot], c, b, torque, z) for arm in HEATED for c, (b, z) in enumerate(zip(bodies, corrections(arm, 1.0), strict=True))]
        rows = kept.collect_in("heat", walks, heat, workers)
        trials[robot] = {"falls": dict(zip(ARMS, falls.tolist(), strict=True)), "heat": {arm: rows[i * len(bodies) : (i + 1) * len(bodies)] for i, arm in enumerate(HEATED)}}
        result[robot] = analysed(trials[robot], s)
        write_json(out / f"{NAME}.json", result)
        write_trials(out / f"{NAME}-trials.json.gz", trials)
        print(robot, "done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    run(parser.parse_args().workers, sc.BASE, RESULTS, RESULTS)
