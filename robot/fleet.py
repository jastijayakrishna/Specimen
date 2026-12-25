"""Stage XF: a fleet of PhysX robots judged by twins built in MuJoCo. Every robot, healthy ones included, is its own unit: its masses,
motor strengths, joint friction, encoder zeros and floor differ from the maker's model. Damage is of the twin's three kinds or of four
it cannot represent (encoder offset, gear play, delay, a bent link). The twin may answer "I don't know": when the robot's walk does not
look like its twin's, by a limit set on healthy units alone. Protocol in report/notes.md.

    python -m robot.fleet --workers 17
"""

import argparse
from typing import Any

import numpy as np

from robot import identify_sensed as sn
from robot import identify_sensed2 as sn2
from robot import stethoscope as st
from robot import twin as tw
from robot import twin_baselines as tb
from robot.checkpoint import Checkpoint, read_trials, write_json, write_trials
from robot.core import HORIZON, build_episode
from robot.paths import RESULTS
from robot.stages import healthy_baseline as hb
from robot.stats import above
from robot.walker import fallen

OUT, TRIALS = RESULTS / "fleet.json", RESULTS / "fleet-trials.json.gz"
BASE = {"h1": 20_000_000, "g1": 20_300_000}       # units +0; pushes +10,000; quiet walks from +100,000
CALIBRATION, HEALTHY = 40, 24                     # healthy units that calibrate, and that are tested
KNOWN = {"strength": 32, "friction": 32, "double": 32}              # damaged units: kinds the twin can represent
FOREIGN = {"offset": 36, "bend": 36, "play": 12, "delay": 12}       # and kinds it cannot
WALKS, FITTED, SCREEN = 12, 4, 3      # quiet walks; those the fit reads; extra noise streams a walk must survive to be used
UNIT = {"strength": 0.05, "friction": 0.1, "offset": 0.01, "floor": 0.2}    # a unit's own spread: ± share, share of quiet torque, ± rad, ± share
RANGE = {"offset": (0.03, 0.2), "play": (0.01, 0.06), "delay": (2, 10), "bend": (0.05, 0.25)}      # rad, rad, physics steps, rad
MISS = 0.05                                       # share of healthy units each of the two limits may turn away


def unit(rng: np.random.Generator, robot: str, torque: np.ndarray, kind: str, seed: int) -> dict[str, Any]:
    """One robot of the fleet: its own body, then its damage."""
    n = len(torque)
    level, extra = rng.uniform(1 - UNIT["strength"], 1 + UNIT["strength"], n), rng.uniform(0, UNIT["friction"], n) * torque
    zero, faults = rng.uniform(-UNIT["offset"], UNIT["offset"], n), []
    joints = rng.choice(n, 2, replace=False)[: 2 if kind == "double" else 1]
    for j in joints:
        fault = str(rng.choice(["strength", "friction"])) if kind == "double" else kind
        if fault == "strength":
            level[j] *= rng.uniform(0.3, 1.0)
        elif fault == "friction":
            extra[j] += rng.uniform(0, 2) * torque[j]
        elif fault == "offset":
            zero[j] += rng.choice([-1, 1]) * rng.uniform(*RANGE["offset"])
        elif fault == "play":
            faults.append({"joint": int(j), "kind": "play", "level": round(float(rng.uniform(*RANGE["play"])), 4)})
        elif fault == "delay":
            faults.append({"joint": None, "kind": "delay", "level": int(rng.integers(RANGE["delay"][0], RANGE["delay"][1] + 1))})
        elif fault == "bend":
            below = [3, 4, 8, 9] if robot == "h1" else [3, 4, 9, 10]         # the knees and ankles: a thigh or a shank bent
            faults.append({"joint": int(rng.choice(below)), "kind": "bend", "level": round(float(rng.uniform(*RANGE["bend"])), 4),
                           "direction": round(float(rng.uniform(0, 2 * np.pi)), 4)})
    for j in range(n):
        faults += [{"joint": j, "kind": "strength", "level": round(float(level[j]), 5)}, {"joint": j, "kind": "friction", "friction_nm": round(float(extra[j]), 5)},
                   {"joint": j, "kind": "offset", "level": round(float(zero[j]), 5)}]
    return {"kind": kind, "joint": None if kind in ("healthy", "delay") else [int(j) for j in joints], "engine": "physx", "faults": faults,
            "benign": {"masses": seed, "floor": round(float(rng.uniform(1 - UNIT["floor"], 1 + UNIT["floor"])), 4)}}


def fleet(robot: str, torque: list[float], base: int, counts: dict[str, int]) -> list[dict[str, Any]]:
    rng = np.random.default_rng([base, 1])
    return [unit(rng, robot, np.array(torque), kind, base + i) for i, kind in enumerate(k for k, n in counts.items() for _ in range(n))]


def survives(task: tuple[str, int]) -> bool:
    """Whether the maker's PhysX robot completes the walk of `seed` on its own noise and on SCREEN other streams."""
    robot, seed = task
    walker = st.damaged(robot, {"kind": "healthy", "joint": None, "engine": "physx"})
    for k in range(SCREEN + 1):
        run = build_episode(walker, seed, None, True)
        if k:
            walker.rng = np.random.default_rng([seed, 4, k])
        for _ in range(HORIZON):
            now = run.step(observe=False)
            if fallen(now["height"], now["tilt"], walker.fall_height):
                return False
    return True


def gait(walks: list[dict[str, Any]]) -> list[float] | None:
    """The mean per-second reading of the upright seconds: felt-velocity error, each joint's mean |gap| and gap between target and angle."""
    seconds = [x for w in walks for x in w["seconds"]]
    return np.mean(seconds, 0).round(6).tolist() if seconds else None


def identified(task: tuple[str, int, dict[str, Any], list[float], list[int], int]) -> dict[str, Any]:
    """A robot's quiet walks and its fit: Stage SN2's quiet, real-noise identification with the maker's MuJoCo model, from what the
    PhysX robot senses, its wrong encoder zeros included. `left`: each joint's missing torque beyond the fitted friction, over its quiet torque."""
    robot, c, condition, torque, seeds, base = task
    walker, walks, rows, rng = st.damaged(robot, condition), [], [], np.random.default_rng([base, c, 2])
    sn2.prepared(robot, walker)
    n, zeros = walker.legs, st.worker["default"] - walker.default
    for i, seed in enumerate(seeds):
        log: list[Any] = []
        walker.observer = (lambda w, log=log: log.append((w.data.qpos.copy(), w.data.qvel.copy(), w.data.ctrl.copy()))) if i < FITTED else None
        walks.append(st.walk((robot, condition, seed)))
        walker.observer = None
        if log:
            rec = {k: np.array([x[j] for x in log]) for j, k in enumerate(("qpos", "qvel", "ctrl"))}
            step = np.diff(rec["qvel"], axis=0) / walker.model.opt.timestep          # PhysX's own acceleration
            rec["qacc"] = np.r_[step, step[-1:]]
            rec["qpos"][:, 7:] += zeros
            rows += [row for _, row in sn.rows_of(sn2.sensed(rec, sn2.NOISE["real"], rng, n, walker.feet), n)]
    out = {"fell": sum(w["fell"] for w in walks), "gait": gait(walks), "lambda": [None] * n, "friction": [None] * n, "payload": None, "left": None}
    fit = sn.fitted(np.array(rows), n, np.array(torque)) if rows else out
    if fit["payload"] is not None:
        missing, command, per_kg, free = (np.array(rows)[:, k * n : (k + 1) * n] for k in range(4))
        beyond = np.abs(missing + np.array(fit["lambda"]) * command - fit["payload"] * per_kg) - np.array(fit["friction"]) - st.worker["friction"]
        used = (free > 0).sum(0)                                                          # a joint never below its limit cannot be read: no evidence
        fit["left"] = (np.where(free > 0, np.maximum(beyond, 0), 0).sum(0) / used / torque).round(6).tolist() if used.all() else None
    return out | fit


def twinned(task: tuple[str, dict[str, Any] | None, list[int]]) -> dict[str, Any] | None:
    """A MuJoCo twin's quiet walks on the robot's commands, and its 160 pushes on Stage TW's twin seeds."""
    robot, twin, seeds = task
    if twin is None:
        return None
    return {"gait": gait([st.walk((robot, twin, s)) for s in seeds]), "falls": [st.pushed((robot, twin, tw.BASE[robot] + 20_000 + i)) for i in range(st.PUSHES)]}


def pushed(task: tuple[str, dict[str, Any] | None, int]) -> list[int] | None:
    robot, condition, base = task
    return None if condition is None else [st.pushed((robot, condition, base + 10_000 + i)) for i in range(st.PUSHES)]


def limit(healthy: np.ndarray) -> float:
    """The healthy value that turns away a MISS share of new healthy units, as split-conformal
    prediction does. Not its guarantee: the same units also centre the fits, and two limits are used together."""
    return float(np.sort(healthy)[min(int(np.ceil((len(healthy) + 1) * (1 - MISS))), len(healthy)) - 1])


def strangeness(fits: list[dict[str, Any]], twins: list[dict[str, Any] | None], cal: np.ndarray) -> tuple[np.ndarray, float]:
    """How unlike its twin each robot is: the largest standardised difference from the healthy calibration units `cal` over the torque its
    fit leaves unexplained and its walk's readings less its twin's; infinite without a fit, a walk or a reading of every joint. And its limit, each calibration
    unit scored against the others."""
    x = [np.r_[f["left"], np.array(f["gait"]) - np.array(t["gait"])] if t is not None and None not in (t["gait"], f["gait"], f["left"]) else None
         for f, t in zip(fits, twins, strict=True)]
    healthy = np.array([x[i] for i in cal])

    def score(row: np.ndarray, to: np.ndarray) -> float:
        return float(np.max(np.abs(row - to.mean(0)) / to.std(0, ddof=1)))
    return np.array([np.inf if r is None else score(r, healthy) for r in x]), limit(np.array([score(h, np.delete(healthy, i, 0)) for i, h in enumerate(healthy)]))


def rivals(fits: list[dict[str, Any]], torque: np.ndarray, library: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The total size of each robot's changes, and the linear model's danger; infinite without a fit, as for the twin: that is no evidence of safety."""
    size, danger = np.sum(tb.losses(fits, torque), 0).sum(1), tb.linear(*library, tb.features(fits, torque))
    return np.where(np.isnan(size), np.inf, size), np.where(np.isnan(danger), np.inf, danger)


def analysed(t: dict[str, Any], library: tuple[np.ndarray, np.ndarray]) -> dict[str, Any]:
    """`library`: the features and dangers of Stage TW2's scored MuJoCo robots, on which the linear baseline is trained."""
    fits, twins, torque = t["fits"], t["twins"], np.array(t["torque"])
    kind, silent = np.array(t["kind"]), np.array([f["fell"] == 0 for f in fits])
    test = np.arange(len(kind)) >= CALIBRATION
    fine = np.flatnonzero(test & (kind == "healthy") & silent).tolist()
    falls = {i: np.array(f, float) for i, f in enumerate(t["falls"]) if f is not None}
    pool = np.array([falls[i] for i in fine])                                       # a healthy unit is compared with the other healthy units
    signs = np.random.default_rng(0).choice([-1.0, 1.0], (hb.FLIPS, st.PUSHES))
    truth = {i: tw.danger(t["falls"][i], pool[[j != i for j in fine]].mean(0), signs) for i in falls}
    ids = np.array([i for i in truth if kind[i] != "healthy"])
    delta, dangerous = (np.array([truth[i][k] if i in truth else 0 for i in range(len(kind))]) for k in (0, 1))
    dangerous = dangerous.astype(bool)

    cal = np.array([i for i in range(CALIBRATION) if silent[i] and twins[i] is not None and twins[i]["gait"] is not None and fits[i]["left"] is not None])
    twin = tw.predicted([None if x is None else x["falls"] for x in twins], t["twin_chance"], np.inf)
    line = limit(twin[cal])
    strange, far = strangeness(fits, twins, cal)
    flag, unsure = above(twin, line), above(strange, far)
    size, ridge = rivals(fits, torque, library)

    def group(m: np.ndarray) -> dict[str, Any]:
        """Over the robots `m`: how each ranks danger, and how the dangerous and the rest are answered."""
        m = np.array([i for i in ids if m[i]])
        bad = dangerous[m]
        answers = {name: {"flagged": int(flag[k].sum()), "unsure": int((unsure[k] & ~flag[k]).sum()), "cleared": int((~unsure[k] & ~flag[k]).sum())}
                   for name, k in (("dangerous", m[bad]), ("other", m[~bad]))}
        ranks = {name: [tw.rho(p[b], delta[b]) for b in [m, *(np.random.default_rng(r).choice(m, len(m)) for r in range(tw.BOOT))]]
                 for name, p in (("twin", twin), ("total_size", size), ("linear_from_mujoco_robots", ridge), ("strangeness", strange))} if len(m) > 2 else {}
        return {"n": len(m), "answers": answers, "dangerous_not_cleared": held(answers["dangerous"]), "other_cleared": None if not (~bad).any() else round(1 - held(answers["other"]), 4),
                "twin_alone_found": round(float(flag[m[bad]].mean()), 4) if bad.any() else None,
                "spearman": {k: {"rho": round(v[0], 4), "ci95": np.nanquantile(v[1:], [0.025, 0.975]).round(4).tolist()} for k, v in ranks.items()}}

    def held(a: dict[str, int]) -> Any:
        return round(1 - a["cleared"] / sum(a.values()), 4) if sum(a.values()) else None
    known, foreign = group(np.isin(kind, list(KNOWN))), group(np.isin(kind, list(FOREIGN)))
    ok = ~(flag | unsure)[fine]
    out = {"passed_walk_test": {k: f"{int((silent & test & (kind == k)).sum())} of {int((test & (kind == k)).sum())}" for k in dict.fromkeys(kind)},
           "healthy_fall_rate": round(float(pool.mean()), 4), "healthy_unit_delta_sd": round(float(delta[fine].std(ddof=1)), 4), "healthy_called_dangerous_by_the_label": int(dangerous[fine].sum()),
           "calibration_units": len(cal), "twin_line": round(line, 4), "strangeness_limit": round(far, 4),
           "healthy": {"n": len(fine), "cleared": int(ok.sum()), "flagged": int(flag[fine].sum()), "unsure": int((unsure & ~flag)[fine].sum())},
           "known": known, "foreign": foreign, "by_kind": {k: group(kind == k) for k in (*KNOWN, *FOREIGN)}}
    return out | {"verdicts": {"xf1": known["spearman"]["twin"]["rho"] >= 0.6, "xf2": (known["dangerous_not_cleared"] or 0) >= 0.8, "xf3": (foreign["dangerous_not_cleared"] or 0) >= 0.8,
                               "xf4": bool(ok.mean() >= 0.8), "xf5": min(known["other_cleared"] or 0, foreign["other_cleared"] or 0) >= 1 / 3}}


def library(robot: str) -> tuple[np.ndarray, np.ndarray]:
    t = read_trials(tw.TRIALS2)[robot]
    s = tw.sample(t)
    return tb.features(t["fits"], np.array(read_trials(sn2.TRIALS)[robot]["torque"]))[s["ids"]], s["delta"][s["ids"]]


def run(workers: int) -> None:
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    counts = {"healthy": CALIBRATION + HEALTHY} | KNOWN | FOREIGN
    for robot in ("h1", "g1"):
        base, torque = BASE[robot], st.quiet_torques(robot)
        units = fleet(robot, torque, base, counts)
        plan = {"robot": robot, "units": units}
        screen = [base + 100_000 + i for i in range(4 * WALKS)]
        ok = Checkpoint(st.ROOT / f"fleet-screen-{robot}.json", {"robot": robot, "seeds": screen}).collect_in("rows", [(robot, s) for s in screen], survives, workers)
        seeds = [s for s, good in zip(screen, ok, strict=True) if good][:WALKS]
        raw = Checkpoint(st.ROOT / f"fleet-fits-{robot}.json", plan | {"seeds": seeds}).collect_in(
            "rows", [(robot, i, u, torque, seeds, base) for i, u in enumerate(units)], identified, workers)
        passed = [f["fell"] == 0 for f in raw]
        fits = sn2.corrected(raw, [f for f, good in zip(raw[:CALIBRATION], passed, strict=False) if good])
        twins = [tw.twin(f) if good and f["payload"] is not None else None for f, good in zip(fits, passed, strict=True)]
        judged = Checkpoint(st.ROOT / f"fleet-twins-{robot}.json", {"robot": robot, "twins": twins, "seeds": seeds}).collect_in("rows", [(robot, x, seeds) for x in twins], twinned, workers)
        falls = Checkpoint(st.ROOT / f"fleet-pushes-{robot}.json", plan).collect_in(
            "rows", [(robot, u if good and i >= CALIBRATION else None, base) for i, (u, good) in enumerate(zip(units, passed, strict=True))], pushed, workers)
        trials[robot] = {"kind": [u["kind"] for u in units], "units": units, "seeds": seeds, "torque": torque, "fits": fits, "twins": judged, "falls": falls,
                         "twin_chance": read_trials(tw.TRIALS2)[robot]["twin_chance"]}
        result[robot] = analysed(trials[robot], library(robot))
        write_json(OUT, result)
        write_trials(TRIALS, trials)
        print(robot, result[robot]["verdicts"], flush=True)
    write_json(OUT, result | {"verdicts": {v: all(result[r]["verdicts"][v] for r in ("h1", "g1")) for v in result["h1"]["verdicts"]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=17)
    run(parser.parse_args().workers)
