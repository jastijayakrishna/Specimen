"""Twins identified with one model of the robot and pushed in another. Models: `exact`; `wrong` (every body's mass and inertia off by up
to 10%, the floor's grip taken as 0.8 of its true value); `physics` (`wrong`, and the leg joints' armature and damping, the contact
stiffness and the solver as well). The robot's own walks and pushes stay in the true physics. A twin's danger is read against its own
simulation model's healthy robot, as a maker who holds only that model would.

Stages TM (wrong, wrong) and TP (physics, physics) ran before the corrections of 2026-12-21 and rebuild from their saved trials. Their
corrected reruns, TM2 and TP2, are scored against Stage TW2; TX-FIT (physics, exact) and TX-SIM (exact, physics) split TP2's error into
its identification and its simulation parts. Protocols in report/notes.md.

    python -m robot.twin_mismatch --stage tm2 --workers 18
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from robot import identify_sensed as sn
from robot import identify_sensed2 as sn2
from robot import stethoscope as st
from robot import twin as tw
from robot.checkpoint import Checkpoint, read_json, read_trials, write_json, write_trials
from robot.core import HORIZON, build_episode
from robot.paths import RESULTS
from robot.stages import healthy_baseline as hb
from robot.stages import identify as idf
from robot.walker import fallen

MODEL = {"h1": 14_000_000, "g1": 14_300_000}   # the wrong model's mass draw, as Stage BV's masses change draws it
FLOOR = 0.8                                     # the wrong model's floor grip, as a share of the true one (Stage BV's floors: 0.7-1.3)
PHYSICS = {"armature": 3.0, "damping": 1.0, "contact": 0.005}   # the harshest screened level the healthy walker walks under
STAGES = {"tm": ("wrong", "wrong"), "tp": ("physics", "physics"),                    # stage: (identification model, simulation model)
          "tm2": ("wrong", "wrong"), "tp2": ("physics", "physics"), "tx-fit": ("physics", "exact"), "tx-sim": ("exact", "physics")}
NAMES = {"tm": "twin-mismatch", "tp": "twin-physics", "tm2": "twin-mismatch2", "tp2": "twin-physics2", "tx-fit": "twin-physics-fit",
         "tx-sim": "twin-physics-sim"}


def files(stage: str) -> tuple[Path, Path]:
    return RESULTS / f"{NAMES[stage]}.json", RESULTS / f"{NAMES[stage]}-trials.json.gz"


OUT, TRIALS = files("tm")
P_OUT, P_TRIALS = files("tp")


def wrong(robot: str, model: str) -> dict[str, Any]:
    """The `benign` changes that make the healthy robot into `model`."""
    if model == "exact":
        return {}
    return {"masses": MODEL[robot], "floor": FLOOR} | ({"physics": PHYSICS} if model == "physics" else {})


def variant(robot: str, legs: int, model: str) -> tuple[str, Any] | None:
    """The identification models' change for `model`: every body's mass and inertia scaled as the wrong model's, the probe model's
    pelvis 1 kg above the plain one's after it, and with `physics` the wrong physics as well."""
    if model == "exact":
        return None

    def change(plain: Any, heavy: Any) -> None:
        scale = np.random.default_rng(MODEL[robot]).uniform(0.9, 1.1, plain.nbody)
        for m in (plain, heavy):
            m.body_mass[:] *= scale
            m.body_inertia[:] *= scale[:, None]
            if model == "physics":
                st.physics(m, legs, PHYSICS)
        pelvis = plain.body("pelvis").id
        heavy.body_mass[pelvis] = plain.body_mass[pelvis] + 1.0
    return model, change


def fitted(task: tuple[str, int, dict[str, Any], list[float], str]) -> dict[str, Any]:
    """Stage SN2's quiet, real-noise fit of robot c from its own walks (true physics) with `model` in the inverse dynamics, and how
    many physics steps each of its 4 walks ran (a walk that fell ends early)."""
    robot, c, condition, torque, model = task
    walker = st.damaged(robot, condition)
    sn2.prepared(robot, walker, variant(robot, walker.legs, model))
    n, base = walker.legs, sn2.BASE[robot]
    records = [sn.walked(walker, base + 100_000 + 100 * c + i, False) for i in range(idf.WALKS)]
    rng = np.random.default_rng([base, c, sn2.NOISES.index("real"), 0])
    rows = [row for rec in records for _, row in sn.rows_of(sn2.sensed(rec, sn2.NOISE["real"], rng, n, walker.feet), n)]
    fit = sn.fitted(np.array(rows), n, np.array(torque)) if rows else {"lambda": [None] * n, "friction": [None] * n, "payload": None}
    return fit | {"walked": [len(rec["qpos"]) for rec in records]}


def fits(robot: str, model: str, workers: int) -> list[dict[str, Any]]:
    """Every Stage SN2 robot's raw fit with `model` (the 240 test robots, then the 6 calibration ones), checkpointed per model."""
    saved = read_json(st.ROOT / f"identify-sensed2-{robot}.json")
    everyone, torque = saved["plan"]["conditions"], read_json(st.ROOT / f"{robot}.json")["plan"]["torque"]
    return Checkpoint(st.ROOT / f"twin2-fits-{model}-{robot}.json", {"robot": robot, "model": wrong(robot, model), "conditions": everyone}).collect_in(
        "fits", [(robot, c, cond, torque, model) for c, cond in enumerate(everyone)], fitted, workers)


def built(robot: str, fit: dict[str, Any], pelvis: float, model: str) -> dict[str, Any]:
    """Stage TW's twin in `model`; the payload is divided by the pelvis's mass scale, which the model applies after it."""
    twin = tw.twin(fit)
    return twin | {"benign": {"payload": twin["benign"]["payload"] / pelvis} | wrong(robot, model)}


def pushed(task: tuple[str, dict[str, Any] | None]) -> list[int] | None:
    """The twin's 160 pushes, on Stage TW's twin seeds."""
    robot, twin = task
    return None if twin is None else [st.pushed((robot, twin, tw.BASE[robot] + 20_000 + i)) for i in range(st.PUSHES)]


def healthy(task: tuple[str, int, int, str]) -> int:
    """`model`'s healthy robot on the push of `seed`, noise stream k (0: the push's own; else Stage HB's replay stream)."""
    robot, seed, k, model = task
    condition = {"kind": "healthy", "joint": None, "benign": wrong(robot, model)}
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
    """Scored on the exact stage's robots (Stage TW for TM and TP, Stage TW2 after). A robot this model gives no fit is predicted 0,
    not flagged, in TM and TP (as they were fixed), and 1.0, flagged, from TM2 on."""
    s = tw.sample(t_tw)
    no_fit = 0.0 if stage in ("tm", "tp") else 1.0
    pred = tw.predicted(t["twin_falls"], t["chance"], no_fit)
    exact, unseen = tw.predicted(t_tw["twin_falls"], t_tw["twin_chance"], t_tw.get("no_fit", np.nan)), np.array(t_tw["lookup"]["unseen"], float)
    ids = s["ids"]
    drift = {k: round(float(np.nanmean(np.abs(np.array([f[k] for f in t["fits"]], float) - np.array([f[k] for f in t["exact_fits"]], float))[ids])), 4)
             for k in ("lambda", "friction", "payload")}
    out: dict[str, Any] = {"n": len(ids), "no_fit": int(sum(f["payload"] is None for f in np.array(t["fits"], dtype=object)[ids])),
                           "healthy_fall_chance": {"true": round(float(np.mean(t_tw["twin_chance"])), 4), "wrong_model": round(float(np.mean(t["chance"])), 4)},
                           "mean_fit_change": drift, "twin": tw.rates(pred, s), "exact_twin": tw.rates(exact, s),
                           "decisions": tw.decided(t["twin_falls"], t["chance"], s, no_fit),
                           "minus_unseen_lookup": tw.compared(pred, unseen, s), "minus_exact_twin": tw.compared(pred, exact, s),
                           "conditions": [None if not s["test"][i] else round(float(pred[i]), 4) for i in range(len(pred))]}
    out["verdicts"] = {f"{stage}1": out["minus_unseen_lookup"]["ci95"][0] > 0, f"{stage}2": out["minus_exact_twin"]["ci95"][0] > -0.10,
                       f"{stage}3": tw.met(out["twin"])}
    return out


def run(workers: int, stage: str) -> None:
    ident, sim = STAGES[stage]
    out_path, trials_path = files(stage)
    t_tw = read_trials(tw.TRIALS2)
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    for robot in ("h1", "g1"):
        raw, exact = fits(robot, ident, workers), fits(robot, "exact", workers)
        fit = sn2.corrected(raw, raw[tw.TEST :])[: tw.TEST]
        m = st.damaged(robot, {"kind": "healthy", "joint": None}).model
        pelvis = 1.0 if sim == "exact" else float(np.random.default_rng(MODEL[robot]).uniform(0.9, 1.1, m.nbody)[m.body("pelvis").id])
        twins = [None if f["payload"] is None else built(robot, f, pelvis, sim) for f in fit]
        plan = {"robot": robot, "identification": wrong(robot, ident), "simulation": wrong(robot, sim), "twins": twins}
        falls = Checkpoint(st.ROOT / f"twin2-{stage}-pushes-{robot}.json", plan).collect_in("rows", [(robot, x) for x in twins], pushed, workers)
        if sim == "exact":
            chance = t_tw[robot]["twin_chance"]
        else:
            seeds = [tw.BASE[robot] + 20_000 + i for i in range(st.PUSHES)]
            reps = Checkpoint(st.ROOT / f"twin2-healthy-{sim}-{robot}.json", {"robot": robot, "model": wrong(robot, sim), "replays": hb.REPLAYS}).collect_in(
                "rows", [(robot, s, k, sim) for s in seeds for k in range(hb.REPLAYS + 1)], healthy, workers)
            chance = np.array(reps).reshape(st.PUSHES, hb.REPLAYS + 1).mean(1).tolist()
        trials[robot] = {"fits": fit, "exact_fits": sn2.corrected(exact, exact[tw.TEST :])[: tw.TEST], "twin_falls": falls, "chance": chance}
        result[robot] = analysed(t_tw[robot], trials[robot], stage)
        write_json(out_path, result)
        write_trials(trials_path, trials)
        print(stage, robot, {k: result[robot][k] for k in ("n", "no_fit", "healthy_fall_chance", "verdicts")}, flush=True)
    write_json(out_path, result | {"verdicts": {v: all(result[r]["verdicts"][v] for r in result) for v in (f"{stage}1", f"{stage}2", f"{stage}3")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--stage", choices=["tm2", "tp2", "tx-fit", "tx-sim"], required=True)
    args = parser.parse_args()
    run(args.workers, args.stage)
