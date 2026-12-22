"""Stage TC: the twin's Δ calibrated against twins of 24 known-healthy robots, identified and pushed exactly as a robot's twin is, in
the exact configuration (Stage TW2) and with wrong physics in both identification and simulation (Stage TP2). Protocol in
report/notes.md.

    python -m robot.stages.twin_calibrate --workers 18
"""

import argparse
from typing import Any

import numpy as np

from robot import identify_sensed2 as sn2
from robot import stethoscope as st
from robot import twin as tw
from robot import twin_mismatch as tm
from robot.checkpoint import Checkpoint, read_json, read_trials, write_json, write_trials
from robot.paths import RESULTS

OUT, TRIALS = RESULTS / "twin-calibrate.json", RESULTS / "twin-calibrate-trials.json.gz"
CAL, N = 2000, 24                                  # condition indices of the calibration robots' walks: fresh seeds
CONFIGS = {"tw2": "exact", "tp2": "physics"}       # the configuration and its identification and simulation model


def shifted(t_tw: dict[str, Any], falls: list[Any], chance: list[float], cal: list[list[int] | None]) -> dict[str, Any]:
    c = np.array(chance)
    d = np.array([np.mean(np.array(f) - c) for f in cal if f is not None])
    shift = float(d.mean())
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    s, p = tw.sample(t_tw), tw.predicted(falls, chance, 1.0)
    rates = tw.rates(np.where([f is None for f in falls], p, p - shift), s)
    return {"shift": round(shift, 4), "shift_ci95": [round(float(shift - half), 4), round(float(shift + half), 4)], "calibration_fits": len(d),
            "twin": {k: rates[k] for k in ("dangerous_found", "healthy_flagged", "safe_changed_flagged")},
            "precision": rates["confusion"]["precision"], "decisions": tw.decided(falls, (c + shift).tolist(), s, 1.0), "met": tw.met(rates)}


def analysed(t_tw: dict[str, Any], t_tp: dict[str, Any], t: dict[str, Any]) -> dict[str, Any]:
    out = {"tw2": shifted(t_tw, t_tw["twin_falls"], t_tw["twin_chance"], t["tw2"]), "tp2": shifted(t_tw, t_tp["twin_falls"], t_tp["chance"], t["tp2"])}
    return out | {"verdicts": {"tc1": out["tp2"]["met"], "tc2": out["tw2"]["met"]}}


def run(workers: int) -> None:
    t_tw, t_tp = read_trials(tw.TRIALS2), read_trials(tm.files("tp2")[1])
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    for robot in ("h1", "g1"):
        torque = read_json(st.ROOT / f"{robot}.json")["plan"]["torque"]
        healthy = {"kind": "healthy", "joint": None, "level": 1.0}   # as Stage SN2's calibration robots
        m = st.damaged(robot, healthy).model
        trials[robot] = {}
        for config, model in CONFIGS.items():
            raw = Checkpoint(st.ROOT / f"twincal-fits-{model}-{robot}.json", {"robot": robot, "model": tm.wrong(robot, model), "first": CAL, "n": N}).collect_in(
                "fits", [(robot, CAL + i, healthy, torque, model) for i in range(N)], tm.fitted, workers)
            fits = sn2.corrected(raw, tm.fits(robot, model, workers)[tw.TEST :])
            pelvis = 1.0 if model == "exact" else float(np.random.default_rng(tm.MODEL[robot]).uniform(0.9, 1.1, m.nbody)[m.body("pelvis").id])
            twins = [None if f["payload"] is None else tm.built(robot, f, pelvis, model) for f in fits]
            trials[robot][config] = Checkpoint(st.ROOT / f"twincal-pushes-{model}-{robot}.json", {"robot": robot, "twins": twins}).collect_in(
                "rows", [(robot, x) for x in twins], tm.pushed, workers)
        result[robot] = analysed(t_tw[robot], t_tp[robot], trials[robot])
        write_json(OUT, result)
        write_trials(TRIALS, trials)
        print(robot, {k: result[robot][k] for k in ("verdicts",)}, {c: result[robot][c]["shift"] for c in CONFIGS}, flush=True)
    write_json(OUT, result | {"verdicts": {v: all(result[r]["verdicts"][v] for r in ("h1", "g1")) for v in ("tc1", "tc2")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=18)
    run(parser.parse_args().workers)
