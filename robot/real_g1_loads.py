"""Stage RL: the everyday reader of Stage EL, which also reads a load, on the real G1 recordings. Protocol in report/notes.md.

Wear and a load on the torso are added to the recorded signals by calculation, as wear is in Stage RG. Nothing is simulated.

    python -m robot.real_g1_loads --workers 14        (recordings and robot model: report/reproduce.md)
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any

import mujoco
import numpy as np

from robot import ageing as ag
from robot import ageing_everyday as ev
from robot import real_g1 as rg
from robot import simulated
from robot.checkpoint import read_trials, start_worker, write_json, write_trials
from robot.paths import RESULTS
from robot.stats import at_least

OUT, TRIALS = RESULTS / "real-g1-loads.json", RESULTS / "real-g1-loads-trials.json.gz"
READERS = ("first", "everyday", "repaired")         # Stage AG's; Stage EL's; the same with the load fitted in the first reading too
CASES = ("nothing", "load", "wear", "wear and load")
PASSES = ("registered", "possible only")             # as fixed before the test; and, found afterwards, without samples that no motor could have made
KNOWN = len(ev.POINTS)                              # the reader's own load columns come first, then the places where a load is really put
PLACES = np.random.default_rng(5).uniform(*ev.PLACE, (8, 3))


def points() -> list[tuple[str, np.ndarray]]:
    """The reader takes a load to be fixed to the pelvis; the load added sits on the torso, which the waist moves."""
    m, d, _, _ = rg.body()
    mujoco.mj_resetData(m, d)        # type: ignore[attr-defined]
    mujoco.mj_kinematics(m, d)        # type: ignore[attr-defined]
    above = d.xpos[m.body("torso_link").id] - d.xpos[m.body("pelvis").id]
    return [("pelvis", p) for p in ev.POINTS] + [("torso_link", p - above) for p in PLACES]


def felt(clip: dict[str, np.ndarray], start: float, torque: np.ndarray, loss: Any = 0.0, friction: Any = 0.0, mass: float = 0.0, place: int = 0) -> dict[str, np.ndarray]:
    """`real_g1.felt` with `mass` kg at one of PLACES: the motors were asked for that too, the same motion being made."""
    x, seconds = rg.felt(clip, start, torque, loss, friction, rg.ANKLES), clip["time"][clip["at"]]
    load = clip["load"][:, (seconds >= start) & (seconds < start + rg.CHECK)] / torque
    more = mass * load[KNOWN + place] / (1 - np.asarray(loss))
    return x | {"missing": x["missing"] - more, "asked": x["asked"] + np.where(np.isin(np.arange(rg.N), rg.ANKLES), 0, more), "load": load[:KNOWN]}


def first(reader: str, clips: list[dict[str, np.ndarray]], torque: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the reader fitted when new, and the reading that later ones are compared with."""
    parts = [felt(clips[i], a, torque) for i, a in rg.checks(clips)[: rg.FIRST]]
    x = {k: np.concatenate([p[k] for p in parts], axis=int(k == "load")) for k in parts[0]}
    new = ag.read(x, None, None)
    return new, ev.read(x, new, new, 0.0) if reader == "repaired" else new


def change(reader: str, x: dict[str, Any], new: dict[str, Any], base: dict[str, Any]) -> list[Any]:
    """Loss and friction of each joint, and the load (kg), since `base`."""
    now = ag.read(x, new, new) if reader == "first" else ev.read(x, new, base, 0.0)
    return [*(np.subtract(now[k], base[k]).round(5).tolist() for k in ("loss", "friction")), round(sum(now.get("load", [0])) - sum(base.get("load", [0])), 4)]


def tried(clips: list[dict[str, np.ndarray]], torque: np.ndarray, bodies: list[dict[str, Any]]) -> dict[str, Any]:
    """Every later check as recorded; and each of Stage AG's G1s at each age, on a check drawn for it."""
    later, new, out = rg.checks(clips)[rg.FIRST :], {r: first(r, clips, torque) for r in READERS}, {}
    for case in CASES:
        rng, rows = np.random.default_rng(0), []
        for body, age in [(None, 0.0)] * len(later) if case == "nothing" else [(b, age) for b in bodies for age in ag.PUSHED]:
            i, a = later[len(rows) if body is None else rng.integers(len(later))]
            loss, friction = ([age * w for w in body["wear"][k]] if body and "wear" in case else [0.0] * rg.N for k in ("strength", "friction"))
            mass, place = float(rng.uniform(0, ev.CARRIED["g1"])) if "load" in case else 0.0, int(rng.integers(len(PLACES)))
            x = felt(clips[i], a, torque, np.array(loss), np.array(friction), mass, place)
            rows.append({"true": [loss, friction, mass]} | {r: change(r, x, *new[r]) for r in READERS})
        out[case] = rows
    return out


def analysed(t: dict[str, Any]) -> dict[str, Any]:
    """Errors at hips and knees, how well what was added is read back, and the load read; for each case and reader."""
    out: dict[str, Any] = {}
    for case, rows in t.items():
        true = np.array([r["true"][:2] for r in rows])[:, :, rg.FIRM]
        out[case] = {"readings": len(rows)}
        for reader in READERS:
            got = np.array([r[reader][:2] for r in rows])[:, :, rg.FIRM]
            off, load = got - true, np.array([[r["true"][2], r[reader][2]] for r in rows])
            wrong = (np.abs(off[:, 0]) > ev.WRONG[0]) | (np.abs(off[:, 1]) > ev.WRONG[1])
            out[case][reader] = {"rmse": np.sqrt((off**2).mean((0, 2))).round(6).tolist(), "badly_wrong": round(float(wrong.mean()), 6), "load_read": round(float(load[:, 1].mean()), 6), "load_true": round(float(load[:, 0].mean()), 6)} | (
                {"corr": [round(float(np.corrcoef(true[:, k].ravel(), got[:, k].ravel())[0, 1]), 6) for k in (0, 1)]} if "wear" in case else {})
    quiet, both = out["nothing"]["repaired"]["rmse"], out["wear and load"]
    out["verdicts"] = {"rl1": bool(at_least(0.1, quiet[0]) and at_least(0.15, quiet[1])), "rl2": bool(at_least(both["repaired"]["corr"][0], 0.5) and at_least(both["repaired"]["corr"][1], 0.8)),
                       "rl3": both["repaired"]["badly_wrong"] < both["first"]["badly_wrong"]}
    return out


def possible(clip: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The recording without the samples whose motion needed more torque than some motor can give: there a sensor or the model was wrong. Added after the test."""
    fine = np.all(np.abs(clip["needed"]) <= rg.body()[0].jnt_actfrcrange[1 : rg.N + 1, 1], axis=1)
    return clip | {k: clip[k][fine] for k in ("at", "needed", "stance")} | {"load": clip["load"][:, fine]}


def main(workers: int) -> None:
    torque, bodies = np.array(simulated.quiet_torques("g1")), read_trials(ag.TRIALS)["g1"]["bodies"]
    with ProcessPoolExecutor(workers, initializer=start_worker) as pool:
        of = {robot: pool.map(partial(rg.recorded, points=points()), sorted(p for p in rg.LOGS.glob(f"{start}*") if p.is_dir())) for robot, start in rg.WALKING.items()}
        in_step = {robot: [x for x in clips if rg.lag(x) <= rg.LATE] for robot, clips in of.items()}
        runs = {(pas, robot): pool.submit(tried, clips if pas == "registered" else [possible(x) for x in clips], torque, bodies) for robot, clips in in_step.items() for pas in PASSES}
        trials = {pas: {robot: runs[pas, robot].result() for robot in in_step} for pas in PASSES}
    write_trials(TRIALS, trials)
    write_json(OUT, {pas: {robot: analysed(t) for robot, t in of_robot.items()} for pas, of_robot in trials.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=14)
    main(parser.parse_args().workers)
