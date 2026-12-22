"""Stage AH: does the result of Stage AG depend on how joints are assumed to wear? Protocol in report/notes.md.

Nobody has published how fast the joints of legged robots wear, so Stage AG's rates are a choice. Here fresh robots wear in six different
ways, one of them feeding on its own heat, and each time a robot that corrects its own wear is set against one that does not and one that
is given its fleet's average correction. Where heat speeds up wear a correction can feed on itself, so Stage AH2 caps it on fresh robots.

    python -m robot.ageing_worlds --workers 17
    python -m robot.ageing_worlds --capped --workers 17
"""

import argparse
from typing import Any

import numpy as np

from robot import ageing as ag
from robot import stethoscope as st
from robot.checkpoint import Checkpoint, read_json, write_json, write_trials
from robot.paths import RESULTS
from robot.stats import at_least

OUT, TRIALS = RESULTS / "ageing-worlds.json", RESULTS / "ageing-worlds-trials.json.gz"
OUT2, TRIALS2 = RESULTS / "ageing-capped.json", RESULTS / "ageing-capped-trials.json.gz"
BASE = {"h1": 60_000_000, "g1": 70_000_000}      # world w: + 1,000,000 w; in it, robots + 0, pushes + 10,000 + 100 per robot, quiet walks from + 100,000
ROBOTS, PUSHES = 16, 48
ROBOTS2, CAPPED = 32, 0.5                         # Stage AH2, seeds as a seventh world: robots per walker; the most lost strength that is corrected
CHECKS = (0.25, 0.5, 0.75, 1.0)                   # ages of the checks; the pushes come when new and at the design life
NONE = (1.0, 0.0)
HISTORIES: dict[str, float | None] = {"self": 1.0, "capped": CAPPED, "never": None}       # Stage AH2
WORLDS: dict[str, dict[str, tuple[float, float]]] = {       # by the design life, per joint: mean and most of Stage AG's exponential
    "mixed": ag.WEAR,
    "weak motors": {"strength": (0.2, 0.5), "friction": NONE, "play": NONE},
    "stiff joints": {"strength": NONE, "friction": (1.0, 2.0), "play": NONE},
    "loose gears": ag.WEAR | {"play": (0.02, 0.06)},
    "one bad joint": {"strength": (0.5, 0.5), "friction": (2.0, 2.0), "play": NONE},
    "heat": ag.WEAR,                              # as mixed, but each joint wears faster the hotter it runs
}


def life(rng: np.random.Generator, robot: str, torque: list[float], seed: int, world: str) -> dict[str, Any]:
    body, n = ag.life(rng, robot, torque, seed), len(torque)
    if world == "one bad joint":
        hit = np.arange(n) == rng.integers(n)
        wear = {k: hit * most for k, (_, most) in WORLDS[world].items()}
    else:
        wear = {k: np.minimum(rng.exponential(mean, n), most) for k, (mean, most) in WORLDS[world].items()}
    return body | {"wear": {k: np.round(v, 5).tolist() for k, v in wear.items()}}


def asked(z: ag.Correction, most: float | None) -> ag.Correction | None:
    """The correction for at most `most` of lost strength; with None, no correction."""
    return None if most is None else ag.Correction(tuple(min(x, most) for x in z.loss), z.friction)


def lived(task: tuple[str, int, dict[str, Any], list[float], str, int, dict[str, float | None]]) -> dict[str, Any]:
    """A robot's checks as in Stage AG, once for each history: the most lost strength it corrects, None for no correction. `dose`: the wear each joint has had by each age, in design
    lives. In the heat world a joint wears in proportion to its motor's heat over its heat when new, measured in two walks that stayed up
    with the correction in force; elsewhere the dose is the age."""
    robot, c, body, torque, world, base, histories = task

    def walks(k: int, count: int, dose: np.ndarray, correction: ag.Correction | None) -> dict[str, Any]:
        worn = body | {"wear": {key: (dose * np.array(v)).tolist() for key, v in body["wear"].items()}}
        return ag.felt(robot, ag.aged(worn, 1.0, torque, np.random.default_rng([base, c, k])), correction, [base + 100_000 + 1000 * c + 20 * k + i for i in range(count)], torque)

    n = len(torque)
    x = walks(0, ag.FIRST, np.zeros(n), None)
    new, cool = ag.read(x, None, None), x["heat"]
    out: dict[str, Any] = {"robot": c}
    for history, most in histories.items():
        dose, now, rate, out[history] = np.zeros(n), new, np.ones(n), []
        for k, age in enumerate(CHECKS):
            dose = dose + (age - (0.0, *CHECKS)[k]) * rate
            x = walks(1 + k, ag.EACH, dose, asked(ag.corrected(new, now, torque), most))
            now = ag.read(x, new, now)
            z = ag.corrected(new, now, torque)
            if world == "heat":
                hot = walks(11 + k, 2, dose, asked(z, most))
                rate = np.asarray(hot["heat"]) / cool if hot["fell"] == 0 else rate          # a fall's struggle is not the heat of walking
            out[history].append({"age": age, "loss": z.loss, "friction": z.friction, "fell": x["fell"], "dose": dose.round(5).tolist()})
        if world != "heat":                       # without heat the other history is never used
            out["never"] = out["self"]
            break
    return out


def pushed(task: tuple[str, dict[str, Any], ag.Correction | None, int]) -> list[int]:
    """One robot's pushes, the same in every arm and at every age, and no other robot's: so an interval over robots covers the luck of the pushes."""
    robot, condition, correction, seed = task
    return [ag.pushed((robot, condition, correction, True, seed + i))[0] for i in range(PUSHES)]


def analysed(t: dict[str, Any]) -> dict[str, Any]:
    """One world: fall rates, the share of wear's falls removed, and the differences, with 95% bootstrap intervals over robots."""
    rate = {arm: np.array(f, float).mean(1) for arm, f in t["falls"].items()}
    picks = np.random.default_rng(0).integers(0, len(rate["new"]), (ag.BOOT, len(rate["new"])))

    def interval(value: Any) -> dict[str, Any]:
        return {"value": round(float(value(np.arange(len(rate["new"])))), 4), "ci95": np.quantile([value(p) for p in picks], [0.025, 0.975]).round(4).tolist()}

    doses = {k: np.array([x[k][-1]["dose"] for x in t["lives"]]) for k in ("self", "never")}
    return {"fall_rate": {arm: round(float(r.mean()), 4) for arm, r in rate.items()},
            "removed": {arm: interval(lambda p, arm=arm: 1 - (rate[arm][p] - rate["new"][p]).mean() / (rate["none"][p] - rate["new"][p]).mean()) for arm in ("fleet", "self")},
            "self_minus_none": interval(lambda p: (rate["self"][p] - rate["none"][p]).mean()), "self_minus_fleet": interval(lambda p: (rate["self"][p] - rate["fleet"][p]).mean()),
            "dose": {k: {"mean": round(float(d.mean()), 4), "most": round(float(d.max()), 4)} for k, d in doses.items()}, "dose_self_minus_never": interval(lambda p: (doses["self"][p] - doses["never"][p]).mean()),
            "walks_fell": {k: sum(x[k][-1]["fell"] for x in t["lives"]) for k in ("self", "never")}}


def verdicts(result: dict[str, Any]) -> dict[str, bool]:
    def every(worlds: list[str], holds: Any) -> bool:
        return all(bool(holds(result[robot][w])) for robot in result for w in worlds)

    modelled = [w for w in WORLDS if w != "loose gears"]
    return {"ah1": every(modelled, lambda r: r["self_minus_none"]["ci95"][1] < 0 and at_least(r["removed"]["self"]["value"], 0.5)),
            "ah2": every(modelled, lambda r: r["self_minus_fleet"]["ci95"][1] < 0),
            "ah3": every(["loose gears"], lambda r: r["self_minus_none"]["ci95"][1] < 0),
            "ah4": every(["heat"], lambda r: r["dose_self_minus_never"]["ci95"][1] <= 0.1)}


def run(workers: int) -> None:
    result: dict[str, Any] = {robot: {} for robot in BASE}
    trials: dict[str, Any] = {robot: {} for robot in BASE}
    for w, world in enumerate(WORLDS):
        for robot in BASE:
            torque, base = read_json(st.ROOT / f"{robot}.json")["plan"]["torque"], BASE[robot] + 1_000_000 * w
            rng = np.random.default_rng([base, 1])
            bodies = [life(rng, robot, torque, base + c, world) for c in range(ROBOTS)]
            kept = Checkpoint(st.ROOT / f"ageing-worlds-{robot}-{w}.json", {"robot": robot, "world": world, "bodies": bodies, "checks": CHECKS, "pushes": PUSHES})
            lives = kept.collect_in("lives", [(robot, c, b, torque, world, base, {"self": 1.0, "never": None}) for c, b in enumerate(bodies)], lived, workers)
            fleet, tasks = ag.fleet_reading(lives, 1.0), []
            for c, (b, x) in enumerate(zip(bodies, lives, strict=True)):
                worn = {k: ag.aged(b | {"wear": {key: (np.array(x[k][-1]["dose"]) * np.array(v)).tolist() for key, v in b["wear"].items()}}, 1.0, torque, np.random.default_rng([base, c, 101])) for k in ("self", "never")}
                own = ag.Correction(tuple(x["self"][-1]["loss"]), tuple(x["self"][-1]["friction"]))
                fresh, seed = ag.aged(b, 0.0, torque, np.random.default_rng([base, c, 100])), base + 10_000 + 100 * c
                tasks += [(robot, fresh, None, seed), (robot, worn["never"], None, seed), (robot, worn["self"], fleet, seed), (robot, worn["self"], own, seed)]
            rows = kept.collect_in("pushes", tasks, pushed, workers)
            trials[robot][world] = {"bodies": bodies, "lives": lives, "falls": {arm: rows[i::4] for i, arm in enumerate(("new", "none", "fleet", "self"))}}
            result[robot][world] = analysed(trials[robot][world])
            write_trials(TRIALS, trials)
            print(world, robot, "done", flush=True)
    write_json(OUT, result | {"verdicts": verdicts(result)})


def analysed_capped(t: dict[str, Any]) -> dict[str, Any]:
    """Stage AH2: fall rates and wear by history, and the verdicts, with 95% bootstrap intervals over robots."""
    falls = {arm: np.array(f, float).mean(1) for arm, f in t["falls"].items()}
    dose = {h: np.array([x[h][-1]["dose"] for x in t["lives"]]) for h in HISTORIES}
    picks = np.random.default_rng(0).integers(0, len(t["bodies"]), (ag.BOOT, len(t["bodies"])))

    def interval(value: Any) -> dict[str, Any]:
        return {"value": round(float(value(np.arange(len(t["bodies"])))), 4), "ci95": np.quantile([value(p) for p in picks], [0.025, 0.975]).round(4).tolist()}

    out: dict[str, Any] = {"fall_rate": {arm: round(float(f.mean()), 4) for arm, f in falls.items()},
                           "dose": {h: {"mean": round(float(d.mean()), 4), "most": round(float(d.max()), 4)} for h, d in dose.items()}}
    for h in ("self", "capped"):
        out[h] = {"removed": interval(lambda p, h=h: 1 - (falls[h][p].mean() - falls["new"][p].mean()) / (falls["never"][p].mean() - falls["new"][p].mean())),
                  "worst_joint_minus_never": interval(lambda p, h=h: (dose[h][p].max(1) - dose["never"][p].max(1)).mean()), "dose_minus_never": interval(lambda p, h=h: (dose[h][p] - dose["never"][p]).mean())}
    out["capped_minus_self"] = interval(lambda p: (falls["capped"][p] - falls["self"][p]).mean())
    c = out["capped"]
    return out | {"verdicts": {"hc1": c["worst_joint_minus_never"]["ci95"][1] <= 0.5, "hc2": out["capped_minus_self"]["ci95"][1] <= 0.05,
                               "hc3": bool(at_least(c["removed"]["value"], 0.5)), "hc4": c["dose_minus_never"]["ci95"][1] <= 0.1}}


def run_capped(workers: int) -> None:
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    for robot in BASE:
        torque, base = read_json(st.ROOT / f"{robot}.json")["plan"]["torque"], BASE[robot] + 1_000_000 * len(WORLDS)
        rng = np.random.default_rng([base, 1])
        bodies = [life(rng, robot, torque, base + c, "heat") for c in range(ROBOTS2)]
        kept = Checkpoint(st.ROOT / f"ageing-capped-{robot}.json", {"robot": robot, "bodies": bodies, "checks": CHECKS, "pushes": PUSHES, "capped": CAPPED})
        lives = kept.collect_in("lives", [(robot, c, b, torque, "heat", base, HISTORIES) for c, b in enumerate(bodies)], lived, workers)
        tasks = []
        for c, (b, x) in enumerate(zip(bodies, lives, strict=True)):
            tasks.append((robot, ag.aged(b, 0.0, torque, np.random.default_rng([base, c, 100])), None, base + 10_000 + 100 * c))
            for h, most in HISTORIES.items():
                worn = b | {"wear": {key: (np.array(x[h][-1]["dose"]) * np.array(v)).tolist() for key, v in b["wear"].items()}}
                z = ag.Correction(tuple(x[h][-1]["loss"]), tuple(x[h][-1]["friction"]))
                tasks.append((robot, ag.aged(worn, 1.0, torque, np.random.default_rng([base, c, 101])), asked(z, most), base + 10_000 + 100 * c))
        rows, arms = kept.collect_in("pushes", tasks, pushed, workers), ("new", *HISTORIES)
        trials[robot] = {"bodies": bodies, "lives": lives, "falls": {arm: rows[i :: len(arms)] for i, arm in enumerate(arms)}}
        result[robot] = analysed_capped(trials[robot])
        write_trials(TRIALS2, trials)
        write_json(OUT2, result)
        print(robot, "done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=17)
    parser.add_argument("--capped", action="store_true", help="Stage AH2")
    args = parser.parse_args()
    (run_capped if args.capped else run)(args.workers)
