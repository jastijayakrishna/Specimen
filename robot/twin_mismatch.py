"""Stage TM: Stage TW's twins made on a wrong model of the robot (every body's mass and inertia off by up to 10%, the floor's grip taken
as 0.8 of its true value). The same quiet walks are identified with the wrong model, the twins are built on it, and their danger is read
against the wrong model's own healthy robot, as a maker who holds only the model would. Does Stage TW's ranking survive? Stage TP
(`--physics`) makes the model's physics wrong as well. Protocols in report/notes.md.

    python -m robot.twin_mismatch --workers 18 [--physics]
"""

import argparse
from typing import Any

import numpy as np

from robot import healthy_baseline as hb
from robot import identify as idf
from robot import identify_sensed as sn
from robot import identify_sensed2 as sn2
from robot import stethoscope as st
from robot import twin as tw
from robot.checkpoint import Checkpoint, read_json, read_trials, write_json, write_trials
from robot.core import HORIZON, build_episode
from robot.paths import RESULTS
from robot.walker import fallen

OUT, TRIALS = RESULTS / "twin-mismatch.json", RESULTS / "twin-mismatch-trials.json.gz"
P_OUT, P_TRIALS = RESULTS / "twin-physics.json", RESULTS / "twin-physics-trials.json.gz"
MODEL = {"h1": 14_000_000, "g1": 14_300_000}   # the wrong model's mass draw, as Stage BV's masses change draws it
FLOOR = 0.8                                     # the wrong model's floor grip, as a share of the true one (Stage BV's floors: 0.7-1.3)
PHYSICS = {"armature": 3.0, "damping": 1.0, "contact": 0.005}   # Stage TP's wrong physics, the harshest screened level the healthy walker walks under


def wrong(robot: str, physics: bool = False) -> dict[str, Any]:
    return {"masses": MODEL[robot], "floor": FLOOR} | ({"physics": PHYSICS} if physics else {})


def modelled(robot: str, walker: Any, physics: bool) -> None:
    """Stage SN2's identification models, every body's mass and inertia scaled as the wrong model's (the +1 kg probe model after), and
    with `physics` the wrong physics as well."""
    if sn.nominal.get("wrong") not in (None, (robot, physics)):
        sn.nominal["robot"] = None                      # another model's changes are in place: reload the true model first
    sn2.prepared(robot, walker)
    if sn.nominal.get("wrong") != (robot, physics):
        plain, heavy = sn.nominal["plain"], sn.nominal["heavy"]
        scale = np.random.default_rng(MODEL[robot]).uniform(0.9, 1.1, plain.nbody)
        plain.body_mass[:] *= scale
        plain.body_inertia[:] *= scale[:, None]
        heavy.body_mass[:], heavy.body_inertia[:] = plain.body_mass, plain.body_inertia
        heavy.body_mass[heavy.body("pelvis").id] += 1.0
        for m in (plain, heavy) if physics else ():
            st.physics(m, walker.legs, PHYSICS)
        sn.nominal["wrong"] = (robot, physics)


def fitted(task: tuple[str, int, dict[str, Any], list[float], bool]) -> dict[str, Any]:
    """Stage SN2's quiet, real-noise fit of robot c, from the same walks and noise, with the wrong model."""
    robot, c, condition, torque, physics = task
    walker = st.damaged(robot, condition)
    modelled(robot, walker, physics)
    n, base = walker.legs, sn2.BASE[robot]
    records = [sn.walked(walker, base + 100_000 + 100 * c + i, False) for i in range(idf.WALKS)]
    rng = np.random.default_rng([base, c, sn2.NOISES.index("real"), 0])
    rows = [row for rec in records for _, row in sn.rows_of(sn2.sensed(rec, sn2.NOISE["real"], rng, n, walker.feet), n)]
    return sn.fitted(np.array(rows), n, np.array(torque)) if rows else {"lambda": [None] * n, "friction": [None] * n, "payload": None}


def built(robot: str, fit: dict[str, Any], pelvis: float, physics: bool) -> dict[str, Any]:
    """Stage TW's twin on the wrong model; the payload is divided by the pelvis's mass scale, which the model applies after it."""
    twin = tw.twin(fit)
    return twin | {"benign": {"payload": twin["benign"]["payload"] / pelvis} | wrong(robot, physics)}


def pushed(task: tuple[str, dict[str, Any] | None]) -> list[int] | None:
    """The twin's 160 pushes, on Stage TW's twin seeds."""
    robot, twin = task
    return None if twin is None else [st.pushed((robot, twin, tw.BASE[robot] + 20_000 + i)) for i in range(st.PUSHES)]


def healthy(task: tuple[str, int, int, bool]) -> int:
    """The wrong model's healthy robot on the push of `seed`, noise stream k (0: the push's own; else Stage HB's replay stream)."""
    robot, seed, k, physics = task
    condition = {"kind": "healthy", "joint": None, "benign": wrong(robot, physics)}
    if k == 0:
        return st.pushed((robot, condition, seed))
    walker = st.damaged(robot, condition)
    run = build_episode(walker, seed, st.STRENGTH, True)
    walker.rng = np.random.default_rng([seed, 4, k])
    for _ in range(HORIZON):
        now = run.step(observe=False)
        if fallen(now["height"], now["tilt"], walker.fall_height):
            return 1
    return 0


def analysed(t_tw: dict[str, Any], t: dict[str, Any], stage: str = "tm") -> dict[str, Any]:
    """Scored on Stage TW's robots; a robot the wrong model gives no fit is predicted 0 (not flagged)."""
    s = tw.sample(t_tw)
    pred = np.nan_to_num(tw.predicted(t["twin_falls"], t["chance"]), nan=0.0)
    exact, unseen = tw.predicted(t_tw["twin_falls"], t_tw["twin_chance"]), np.array(t_tw["lookup"]["unseen"], float)
    ids = s["ids"]
    drift = {k: round(float(np.nanmean(np.abs(np.array([f[k] for f in t["fits"]], float) - np.array([f[k] for f in t["exact_fits"]], float))[ids])), 4)
             for k in ("lambda", "friction", "payload")}
    out: dict[str, Any] = {"n": len(ids), "no_fit": int(sum(f["payload"] is None for f in np.array(t["fits"], dtype=object)[ids])),
                           "healthy_fall_chance": {"true": round(float(np.mean(t_tw["twin_chance"])), 4), "wrong_model": round(float(np.mean(t["chance"])), 4)},
                           "mean_fit_change": drift, "twin": tw.rates(pred, s), "exact_twin": tw.rates(exact, s),
                           "minus_unseen_lookup": tw.compared(pred, unseen, s), "minus_exact_twin": tw.compared(pred, exact, s),
                           "conditions": [None if not s["test"][i] else round(float(pred[i]), 4) for i in range(len(pred))]}
    out["verdicts"] = {f"{stage}1": out["minus_unseen_lookup"]["ci95"][0] > 0, f"{stage}2": out["minus_exact_twin"]["ci95"][0] > -0.10,
                       f"{stage}3": tw.met(out["twin"])}
    return out


def run(workers: int, physics: bool) -> None:
    stage, name, (out_path, trials_path) = ("tp", "twin-physics", (P_OUT, P_TRIALS)) if physics else ("tm", "twin-mismatch", (OUT, TRIALS))
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    t_tw = read_trials(tw.TRIALS)
    for robot in ("h1", "g1"):
        saved = read_json(st.ROOT / f"identify-sensed2-{robot}.json")
        everyone, torque = saved["plan"]["conditions"], read_json(st.ROOT / f"{robot}.json")["plan"]["torque"]
        plan = {"robot": robot, "model": wrong(robot, physics), "conditions": everyone}
        fits = Checkpoint(st.ROOT / f"{name}-{robot}.json", plan).collect_in(
            "fits", [(robot, c, cond, torque, physics) for c, cond in enumerate(everyone)], fitted, workers)
        fits = sn2.corrected(fits, fits[tw.TEST :])[: tw.TEST]
        m = st.damaged(robot, {"kind": "healthy", "joint": None}).model
        pelvis = float(np.random.default_rng(MODEL[robot]).uniform(0.9, 1.1, m.nbody)[m.body("pelvis").id])
        twins = [None if f["payload"] is None else built(robot, f, pelvis, physics) for f in fits]
        falls = Checkpoint(st.ROOT / f"{name}-pushes-{robot}.json", plan | {"twins": twins}).collect_in(
            "rows", [(robot, x) for x in twins], pushed, workers)
        seeds = [tw.BASE[robot] + 20_000 + i for i in range(st.PUSHES)]
        reps = Checkpoint(st.ROOT / f"{name}-healthy-{robot}.json", {"robot": robot, "model": wrong(robot, physics), "replays": hb.REPLAYS}).collect_in(
            "rows", [(robot, s, k, physics) for s in seeds for k in range(hb.REPLAYS + 1)], healthy, workers)
        exact = sn2.corrected([r[tw.CONFIG] for r in saved["rows"]["rows"]], [r[tw.CONFIG] for r in saved["rows"]["rows"][tw.TEST :]])[: tw.TEST]
        trials[robot] = {"fits": fits, "exact_fits": exact, "twin_falls": falls, "chance": np.array(reps).reshape(st.PUSHES, hb.REPLAYS + 1).mean(1).tolist()}
        result[robot] = analysed(t_tw[robot], trials[robot], stage)
        write_json(out_path, result)
        write_trials(trials_path, trials)
        print(robot, {k: result[robot][k] for k in ("n", "no_fit", "healthy_fall_chance", "verdicts")}, flush=True)
    write_json(out_path, result | {"verdicts": {v: all(result[r]["verdicts"][v] for r in result) for v in (f"{stage}1", f"{stage}2", f"{stage}3")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--physics", action="store_true", help="Stage TP: the model's physics wrong as well")
    args = parser.parse_args()
    run(args.workers, args.physics)
