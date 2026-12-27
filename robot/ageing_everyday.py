"""Stage EL: everyday life. Realistic motors, something else to carry at every check and every push, readings a quarter of a life old when a
push comes, and pushes from weak to strong. Protocol in report/notes.md.

The reader finds every joint's wear and one load on the trunk together. It learns only from joints that really move: a joint stuck by its own
friction looks like one with a weak motor, so all it says is how much friction it has at least.

    python -m robot.ageing_everyday --workers 14
"""

import argparse
from collections.abc import Callable
from typing import Any

import numpy as np

from robot import ageing as ag
from robot import ageing_motors as am
from robot import simulated
from robot.ageing_rivals import Stiffer
from robot.checkpoint import Checkpoint, write_json, write_trials
from robot.paths import RESULTS
from robot.stats import at_least

OUT, TRIALS = RESULTS / "ageing-everyday.json", RESULTS / "ageing-everyday-trials.json.gz"
BASE = {"h1": 520_000_000, "g1": 530_000_000}       # robots +0; pushes +10,000; quiet walks from +100,000
ARMS = ("reflex", "repaired", "everyday", "perfect")        # uncorrected; Stage RM's reader; this one; told the true wear. The last three correct alike
CARRIED = {"h1": 8.0, "g1": 3.0}                    # kg at most: more in front, and the walker falls by itself
PLACE = ((-0.2, -0.15, 0.0), (0.35, 0.15, 0.4))     # the corners of the box around the trunk where the load may be (m)
PUSH = (0.75, 1.5)                                  # m/s of impulse per kg
CHECKS, PUSHED, OLD = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25), (0.0, 0.5, 1.0, 1.5), 0.25     # ages; how old a reading is when the push comes
POINTS = np.array([[0.0, 0.0, 0.2], [0.3, 0.0, 0.2], [0.0, 0.3, 0.2], [0.0, 0.0, 0.6]])      # shares of a load at these make one anywhere: exactly at rest, nearly in motion
MOVES, ENOUGH = 0.8, 30                             # mean direction above which a joint really moves; samples of that which make a reading
TRUST, LIGHT, STUCK, ROUNDS = (100.0, 4.0), 0.1, 0.1, 15      # hold on the last loss and friction, and on no load, in samples; weight of a stuck sample; rounds of the fit
WRONG = (0.2, 0.75)                                 # a joint reading is badly wrong if its loss or its friction (quiet torques) is off by more


def read(x: dict[str, Any], new: dict[str, Any], last: dict[str, Any], share: float) -> dict[str, Any]:
    """Each joint's loss and friction, from missing = −loss × asked − friction × way − load + offset where it moves. A stuck joint's friction
    holds whatever it is given, so such a sample counts only once it shows more friction than was read. unread: joints that hardly moved."""
    n, m = x["way"].shape[1], len(x["load"])
    before, prior = np.r_[last["loss"], last["friction"], np.zeros(m)], np.repeat([*TRUST, LIGHT], [n, n, m])
    grows, y, moves = ag.grown(x["asked"], share), x["missing"] - new["offset"], np.abs(x["way"]) >= MOVES
    z = before
    for _ in range(ROUNDS):
        h, g = np.diag(prior), prior * before
        for j in range(n):
            i, load = [j, n + j, *range(2 * n, 2 * n + m)], x["load"][:, :, j].T
            left = y[:, j] + z[j] * x["asked"][:, j] + load @ z[2 * n :]
            beyond = ~moves[:, j] & (np.abs(left) > max(z[n + j], 0) * grows[:, j])
            way = np.where(moves[:, j], x["way"][:, j], -np.sign(left)) * grows[:, j]
            a, weight = -np.c_[x["asked"][:, j], way, load], x["free"][:, j] * (moves[:, j] + STUCK * beyond)
            h[np.ix_(i, i)] += (a * weight[:, None]).T @ a
            g[i] += a.T @ (weight * y[:, j])
        z = np.linalg.solve(h, g)
    out = {"loss": z[:n], "friction": z[n : 2 * n], "offset": np.array(new["offset"]), "load": z[2 * n :]}
    return {k: v.round(5).tolist() for k, v in out.items()} | {"unread": ((moves & x["free"]).sum(0) < ENOUGH).tolist()}


def day(robot: str, base: int, c: int, body: dict[str, Any], torque: list[float], k: int, age: float) -> dict[str, Any]:
    """Robot c on its day number k: its wear at that age, that day's temperature, and what it carries."""
    rng = np.random.default_rng([base, c, k, 7])
    return am.aged(body, age, torque, [base, c, k]) | {"carried": [float(rng.uniform(0, CARRIED[robot])), rng.uniform(*PLACE).tolist()]}


def walked(robot: str, base: int, c: int, condition: dict[str, Any], torque: list[float], k: int, walks: int, correction: Any) -> dict[str, Any]:
    return ag.felt(robot, condition, correction, [base + 100_000 + 1000 * c + 20 * k + i for i in range(walks)], torque, POINTS)


def newborn(robot: str, base: int, c: int, body: dict[str, Any], torque: list[float]) -> dict[str, Any]:
    """Its first walks, when new and carrying nothing."""
    return walked(robot, base, c, am.aged(body, 0.0, torque, [base, c, 0]), torque, 0, ag.FIRST, None)


def first(task: tuple[str, int, int, dict[str, Any], list[float]]) -> list[float]:
    return am.misfit(newborn(*task))


def lived(task: tuple[str, int, int, dict[str, Any], list[float], str, float], correct: Callable[..., Any] = am.correction) -> list[dict[str, Any]]:
    """What a robot reads of its wear at each check, correcting itself in between, and its motors' mean squared torque: their heat."""
    robot, base, c, body, torque, arm, share = task
    new = now = ag.read(newborn(robot, base, c, body, torque), None, None, share)
    out: list[dict[str, Any]] = []
    for k, age in enumerate(CHECKS, 1):
        z = correct(arm, out[-1]["loss"], out[-1]["friction"], share, torque) if out else None
        x = walked(robot, base, c, day(robot, base, c, body, torque, k, age), torque, k, ag.EACH, z)
        now = (ag.read if arm == "repaired" else read)(x, new, now, share)
        worn = ag.corrected(new, now, torque)
        out.append({"age": age, "loss": worn.loss, "friction": worn.friction, "fell": x["fell"], "heat": x["heat"].round(3).tolist()} | {k: now[k] for k in ("load", "unread") if k in now})
    return out


def told(arm: str, body: dict[str, Any], life: list[dict[str, Any]], age: float, share: float, torque: list[float]) -> Any:
    """The correction a robot has at `age`: its last reading is OLD."""
    then = max(age - OLD, 0.0)
    if arm == "stiffer":
        return Stiffer()
    if arm == "perfect":
        return am.correction(arm, [then * x for x in body["wear"]["strength"]], [then * x * t for x, t in zip(body["wear"]["friction"], torque, strict=True)], share, torque)
    now = next((x for x in life if x["age"] == then), {"loss": (), "friction": ()})
    return am.correction(arm, now["loss"], now["friction"], share, torque)


def tried(task: tuple[str, int, dict[str, Any], Any]) -> list[int]:
    robot, base, condition, z = task
    hard = np.random.default_rng([base, 99]).uniform(*PUSH, ag.PUSHES)
    return [ag.pushed((robot, condition | {"push": float(p)}, z, True, base + 10_000 + i))[0] for i, p in enumerate(hard)]


def analysed(t: dict[str, Any]) -> dict[str, Any]:
    """Fall rates by arm and age, the falls the corrections take away, how often a joint is read badly wrong, and the verdicts."""
    interval, worn, new = ag.intervals(t["falls"]), slice(1, None), slice(0, 1)

    def gap(a: str, b: str, ages: slice) -> dict[str, Any]:
        return interval(lambda r, p: (r[a][p][:, ages] - r[b][p][:, ages]).mean())

    out: dict[str, Any] = {"fall_rate": {arm: np.array(f, float).mean((0, 2)).round(4).tolist() for arm, f in t["falls"].items()}, "share": t["share"],
                           "removed": {arm: interval(ag.removed(arm)) for arm in ARMS[1:]}}
    out |= {f"{a}_minus_{b}": gap(a, b, worn) for a, b in (("everyday", "reflex"), ("everyday", "repaired"), ("everyday", "perfect"), ("repaired", "reflex"))}
    out |= {f"{arm}_minus_reflex_new": gap(arm, "reflex", new) for arm in ARMS[1:]}
    ages = np.array(CHECKS)[:, None]
    for arm, lives in t["lives"].items():
        off = {k: np.array([[x[k] for x in life] for life in lives]) / size - ages * np.array([b["wear"][w] for b in t["bodies"]])[:, None]
               for k, w, size in (("loss", "strength", 1.0), ("friction", "friction", np.array(t["torque"])))}
        wrong = (np.abs(off["loss"]) > WRONG[0]) | (np.abs(off["friction"]) > WRONG[1])
        out[f"checks_{arm}"] = {f"{k}_rmse": np.sqrt((e**2).mean((0, 2))).round(4).tolist() for k, e in off.items()} | {
            "walks_fell": np.sum([[x["fell"] for x in life] for life in lives], 0).tolist(), "badly_wrong": round(float(wrong.mean()), 4)}
    silent = np.array([[x["unread"] for x in life] for life in t["lives"]["everyday"]])
    out["unread"] = {"joints": int(silent.sum()), "whole_checks": int(silent.all(2).sum()), "of_joints": silent.size}
    out["verdicts"] = {"el1": out["everyday_minus_reflex"]["ci95_with_pushes"][1] < 0, "el2": bool(at_least(out["removed"]["everyday"]["value"], 0.5)),
                       "el3": bool(at_least(0.05, out["everyday_minus_reflex_new"]["value"])), "el4": out["everyday_minus_repaired"]["ci95_with_pushes"][1] < 0,
                       "el5": out["everyday_minus_perfect"]["ci95_with_pushes"][1] <= 0.05, "el6": out["checks_everyday"]["badly_wrong"] <= 0.03}
    return out


def run(workers: int, name: str, base: dict[str, int], arms: tuple[str, ...], judged: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    reading = [arm for arm in arms if arm not in ("reflex", "perfect", "stiffer")]
    for robot in ("g1", "h1"):
        torque, rng = simulated.quiet_torques(robot), np.random.default_rng([base[robot], 1])
        bodies = [ag.life(rng, robot, torque, base[robot] + c) for c in range(ag.ROBOTS)]
        kept = Checkpoint(simulated.ROOT / f"{name}-{robot}.json", {"robot": robot, "bodies": bodies, "torque": torque, "checks": CHECKS, "pushed": PUSHED, "pushes": ag.PUSHES})
        who = [(robot, base[robot], c, b, torque) for c, b in enumerate(bodies)]
        share = round(float(am.SHARES[np.sum(kept.collect_in("first", who, first, workers), 0).argmin()]), 2)
        rows = kept.collect_in("lives", [(*w, arm, share) for arm in reading for w in who], lived, workers)
        lives = {arm: rows[i * len(who) : (i + 1) * len(who)] for i, arm in enumerate(reading)}
        print(robot, "load carries", share, "of friction; checks done", flush=True)
        tasks = [(robot, base[robot], day(robot, base[robot], c, b, torque, 100 + k, age), told(arm, b, lives.get(arm, [()] * len(bodies))[c], age, share, torque))
                 for arm in arms for c, b in enumerate(bodies) for k, age in enumerate(PUSHED)]
        falls = np.array(kept.collect_in("pushes", tasks, tried, workers)).reshape(len(arms), len(bodies), len(PUSHED), ag.PUSHES)
        trials[robot] = {"torque": torque, "bodies": bodies, "share": share, "lives": lives, "falls": dict(zip(arms, falls.tolist(), strict=True))}
        result[robot] = judged(trials[robot])
        write_json(RESULTS / f"{name}.json", result)
        write_trials(RESULTS / f"{name}-trials.json.gz", trials)
        print(robot, "done", flush=True)
    write_json(RESULTS / f"{name}.json", result | {"verdicts": {v: all(r["verdicts"][v] for r in result.values() if v in r["verdicts"]) for v in {**result["g1"]["verdicts"], **result["h1"]["verdicts"]}}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=14)
    run(parser.parse_args().workers, "ageing-everyday", BASE, ARMS, analysed)
