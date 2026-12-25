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
from robot.stages import healthy_baseline as hb
from robot.stats import above

OUT, TRIALS = RESULTS / "twin-calibrate.json", RESULTS / "twin-calibrate-trials.json.gz"
CAL, N = 2000, 24                                  # condition indices of the calibration robots' walks: fresh seeds
HEALTHY = {"tw2": "", "tm2": "wrong-", "tp2": "physics-"}            # the healthy robot's replays on the twins' pushes, by simulation model
SIMULATED = {"tw2": "tw2", "tm2": "tm2", "tp2": "tp2", "tx-fit": "tw2", "tx-sim": "tp2"}       # each stage's twins and whose simulation model pushed them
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


def same_noise(t_tw: dict[str, Any], falls: list[Any], chance: list[float], healthy: list[int], cal: list[list[int] | None] | None) -> dict[str, Any]:
    """Every twin is pushed on one noise stream, the healthy fall chance is a mean of nine. `healthy`: the healthy robot's falls on the twins' own
    stream. Its luck there; the calibration twins less it, with a 95% interval over twins and pushes; the flags with that luck taken off; the mean
    danger of healthy and of floor and slope robots, and how many are flagged, with a 95% interval over the pushes."""
    luck, p, rng = float(np.mean(healthy) - np.mean(chance)), tw.predicted(falls, chance, 1.0), np.random.default_rng(0)
    draws = rng.integers(0, len(healthy), (tw.BOOT, len(healthy)))
    rates = tw.rates(np.where([f is None for f in falls], p, p - luck), tw.sample(t_tw))
    out = {"luck": round(luck, 6), "confusion": rates["confusion"], "healthy_flagged": rates["healthy_flagged"], "safe_changed_flagged": rates["safe_changed_flagged"]}
    for name, kinds in (("healthy", ["healthy"]), ("floor_and_slope", ["floor", "slope"])):
        d = np.array([f for f, k in zip(falls, t_tw["kind"], strict=True) if k in kinds], float) - np.array(healthy)
        shares = [float(above(d[:, i].mean(1), tw.LINE).mean()) for i in draws]
        out[name] = {"n": len(d), "danger": round(float(d.mean()), 6), "flagged": int(above(d.mean(1), tw.LINE).sum()),
                     "flagged_ci95": np.quantile(shares, [0.025, 0.975]).round(4).tolist()}
    if cal is None:
        return out
    d, rng = np.array([f for f in cal if f is not None], float) - np.array(healthy), np.random.default_rng(0)
    boots = [d[rng.integers(0, len(d), len(d))][:, rng.integers(0, d.shape[1], d.shape[1])].mean() for _ in range(tw.BOOT)]
    return out | {"shift": round(float(d.mean()), 6), "shift_ci95": np.quantile(boots, [0.025, 0.975]).round(6).tolist()}


def replays(robot: str) -> dict[str, list[int]]:
    """The healthy robot's falls on the twins' pushes and noise stream, in each simulation model."""
    rows = {k: read_json(st.ROOT / f"twin2-healthy-{name}{robot}.json")["rows"]["rows"] for k, name in HEALTHY.items()}
    return {k: np.array(x, int).reshape(-1, st.PUSHES, hb.REPLAYS + 1)[-1, :, 0].tolist() for k, x in rows.items()}


def analysed(t_tw: dict[str, Any], wrong: dict[str, dict[str, Any]], t: dict[str, Any]) -> dict[str, Any]:
    falls = {"tw2": (t_tw["twin_falls"], t_tw["twin_chance"])} | {k: (x["twin_falls"], x["chance"]) for k, x in wrong.items()}
    out: dict[str, Any] = {k: shifted(t_tw, *falls[k], t[k]) for k in CONFIGS}
    out["same_noise"] = {k: same_noise(t_tw, *x, t["healthy"][SIMULATED[k]], t.get(k)) for k, x in falls.items()}
    return out | {"verdicts": {"tc1": out["tp2"]["met"], "tc2": out["tw2"]["met"]}}


def run(workers: int) -> None:
    t_tw, wrong = read_trials(tw.TRIALS2), {k: read_trials(tm.files(k)[1]) for k in SIMULATED if k != "tw2"}
    result: dict[str, Any] = {}
    trials: dict[str, Any] = {}
    for robot in ("h1", "g1"):
        torque = st.quiet_torques(robot)
        healthy = {"kind": "healthy", "joint": None, "level": 1.0}   # as Stage SN2's calibration robots
        m = st.damaged(robot, healthy).model
        trials[robot] = {"healthy": replays(robot)}
        for config, model in CONFIGS.items():
            raw = Checkpoint(st.ROOT / f"twincal-fits-{model}-{robot}.json", {"robot": robot, "model": tm.wrong(robot, model), "first": CAL, "n": N}).collect_in(
                "fits", [(robot, CAL + i, healthy, torque, model) for i in range(N)], tm.fitted, workers)
            fits = sn2.corrected(raw, tm.fits(robot, model, workers)[tw.TEST :])
            pelvis = 1.0 if model == "exact" else float(np.random.default_rng(tm.MODEL[robot]).uniform(0.9, 1.1, m.nbody)[m.body("pelvis").id])
            twins = [None if f["payload"] is None else tm.built(robot, f, pelvis, model) for f in fits]
            trials[robot][config] = Checkpoint(st.ROOT / f"twincal-pushes-{model}-{robot}.json", {"robot": robot, "twins": twins}).collect_in(
                "rows", [(robot, x) for x in twins], tm.pushed, workers)
        result[robot] = analysed(t_tw[robot], {k: x[robot] for k, x in wrong.items()}, trials[robot])
        write_json(OUT, result)
        write_trials(TRIALS, trials)
        print(robot, {k: result[robot][k] for k in ("verdicts",)}, {c: result[robot][c]["shift"] for c in CONFIGS}, flush=True)
    write_json(OUT, result | {"verdicts": {v: all(result[r]["verdicts"][v] for r in ("h1", "g1")) for v in ("tc1", "tc2")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=18)
    run(parser.parse_args().workers)
