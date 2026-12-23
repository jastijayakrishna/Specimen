"""Stage AR: does a robot need to read its wear at all? Protocol in report/notes.md.

Stage AG's worn robots are pushed again with what a control engineer would try first, neither of which reads anything: every joint made
stiffer, and an integral term that builds up torque for as long as a joint misses its target. As a control, each robot is also given the
correction that another robot read.

    python -m robot.ageing_rivals --workers 17
"""

import argparse
from dataclasses import dataclass
from typing import Any

import numpy as np

from robot import ageing as ag
from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_trials, write_json, write_trials
from robot.paths import RESULTS

OUT, TRIALS = RESULTS / "ageing-rivals.json", RESULTS / "ageing-rivals-trials.json.gz"


@dataclass(frozen=True)
class Stiffer:
    """Every motor asked for `times` its torque, within its limit."""

    times: float = 1.5

    def __call__(self, w: Any) -> None:
        u, limit = w.data.ctrl[: w.legs], w.torque_limit[1 : w.legs + 1]
        u[:] = np.clip(u * self.times, limit[:, 0], limit[:, 1])


@dataclass
class Integral:
    """Adds `gain` (1/s) × kp × the integral of each joint's gap to its target, forgotten over `memory` s and held while the motor is at its limit."""

    gain: float = 1.5
    memory: float = 0.5
    total: Any = None

    def __call__(self, w: Any) -> None:
        d, n, dt = w.data, w.legs, w.model.opt.timestep
        if d.time < dt / 2 or self.total is None:
            self.total = np.zeros(n)
        u, limit = d.ctrl[:n], w.torque_limit[1 : n + 1]
        asked = u + self.gain * w.kp * self.total
        room = (asked > limit[:, 0]) & (asked < limit[:, 1])
        self.total = self.total + dt * (np.where(room, w.target - d.qpos[7 : 7 + n], 0) - self.total / self.memory)
        u[:] = np.clip(u + self.gain * w.kp * self.total, limit[:, 0], limit[:, 1])


def analysed(t: dict[str, Any], aged: dict[str, Any]) -> dict[str, Any]:
    """The rivals' falls beside Stage AG's on the same robots, ages and pushes."""
    falls = {arm: aged["falls"][arm] for arm in ("reflex", "self", "fleet")} | t["falls"]
    interval = ag.intervals(falls)

    def gap(a: str, b: str, ages: slice) -> dict[str, Any]:
        return interval(lambda r, p: (r[a][p][:, ages] - r[b][p][:, ages]).mean())

    worn, new = slice(1, None), slice(0, 1)
    out: dict[str, Any] = {"fall_rate": {arm: np.mean(np.array(f, float), (0, 2)).round(4).tolist() for arm, f in falls.items()},
                           "removed": {arm: interval(ag.removed(arm)) for arm in t["falls"]},
                           "self_minus": {arm: gap("self", arm, worn) for arm in t["falls"]}, "harm_when_new": {arm: gap(arm, "reflex", new) for arm in ("stiffer", "integral")},
                           "other_minus_fleet": gap("other", "fleet", worn)}
    return out | {"verdicts": {f"ar{i + 1}": out["self_minus"][arm]["ci95_with_pushes"][1] < 0 for i, arm in enumerate(("stiffer", "integral", "other"))}}


def run(workers: int) -> None:
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    for robot, t in read_trials(ag.TRIALS).items():
        torque, ages, bodies, lives = t["torque"], (0.0, *ag.PUSHED), t["bodies"], t["lives"]
        tasks = []
        for c, body in enumerate(bodies):
            for k, age in enumerate(ages):
                worn = ag.aged(body, age, torque, np.random.default_rng([ag.BASE[robot], c, 100 + k]))
                tasks += [(robot, c, worn, age, "stiffer", Stiffer()), (robot, c, worn, age, "integral", Integral())]
                if age:
                    tasks.append((robot, c, worn, age, "other", ag.correction("self", body, age, torque, lives[(c + 1) % len(lives)])))
        kept = Checkpoint(st.ROOT / f"ageing-rivals-{robot}.json", {"robot": robot, "bodies": bodies, "stiffer": repr(Stiffer()), "integral": repr(Integral())})
        falls: dict[str, Any] = {arm: [[] for _ in bodies] for arm in ("stiffer", "integral", "other")}
        for c, f in enumerate(t["falls"]["reflex"]):
            falls["other"][c].append(f[0])                              # when new there is nothing to correct
        for task, row in zip(tasks, kept.collect_in("pushes", tasks, ag.tried, workers), strict=True):
            falls[task[4]][task[1]].append(row[task[4]])
        trials[robot] = {"falls": falls}
        result[robot] = analysed(trials[robot], t)
        write_trials(TRIALS, trials)
        write_json(OUT, result)
        print(robot, "done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=17)
    run(parser.parse_args().workers)
