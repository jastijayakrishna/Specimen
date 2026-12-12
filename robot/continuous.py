"""Continuous gain memory across unannounced load and floor changes: the exploratory pilot and Stage M."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.levers import branch
from robot.locks import job_lock
from robot.paths import RESULTS
from robot.payload import FIXED, IMPULSE, Experiment, update
from robot.sensor_factorial import freeze_plan
from robot.sensors import TriggerWatch, threshold_matching
from robot.speed_transfer import ARCHIVE, MENU, TARGET, push
from robot.support.score import held_score
from robot.validation import HORIZON, RAW, build_episode, runtime_signature, walk_baseline
from robot.walker import CTRL_HZ, fallen

CONDITIONS = ((0, None), (6, None), (14, None), (0, None), (0, 0.35), (14, 0.35), (0, None))
PILOT = {"root": RAW / "continuous", "streams": 6, "key": 670000, "first": 671000, "arms": {"adaptive": 1.0, "fixed": FIXED}}
STAGE_M = {"root": RAW / "continuous-m", "streams": 12, "key": 760000, "first": 762000, "arms": {"adaptive": 1.0, "fixed_1.0": 1.0, "fixed_1.25": FIXED}}
STUDIES = {"pilot": PILOT, "m": STAGE_M}
CALIBRATION = range(761000, 761060)
ALPHA = 0.025
STREAMS = PILOT["streams"]
METHODS = tuple(PILOT["arms"])
SOURCE = RESULTS / "payload.json"


def schedule(stream, study=PILOT):
    rng = np.random.default_rng([study["key"], stream])
    seed = study["first"] + stream * 1000
    for phase, (kg, friction) in enumerate(CONDITIONS):
        for attempt in range(1, int(rng.integers(6, 9)) + 1):
            yield dict(seed=seed, phase=phase, attempt=attempt, kg=kg, friction=friction)
            seed += 1


def episode(sim, seed, gyro):
    w = sim.walker
    run = build_episode(w, seed, IMPULSE, True, forward_speed=TARGET)
    watch = TriggerWatch(np.inf, gyro, None)
    samples = []
    alarm = fall = None
    for i in range(HORIZON):
        row = run.step()
        if CTRL_HZ <= i < 2 * CTRL_HZ:
            samples.append(row["q"][sim.knees])
        if fallen(row["height"], row["tilt"]):
            fall = i
            break
        if "gyro" in watch.see(row):
            alarm = i
            delay = branch(run, [MENU["quicker"]], row["felt_v"], HORIZON - run.row)[0]
            if np.isfinite(delay):
                fall = i + round(float(delay) * CTRL_HZ)
            break
    return {"knee": float(np.mean(samples)) if len(samples) == CTRL_HZ else None, "alarm": alarm, "fall": fall, "angle": float(np.degrees(run.angle)), "onset": run.at}


def investigate(sim, seed, gain, gyro, original):
    command, tempo, stiffness, *rest = MENU["quicker"]
    menu = {"replay": MENU["quicker"], "carry": MENU["carry_on"], "normal_clock": MENU["stiff"], "cap": (command, tempo, stiffness / gain, *rest)}
    result = push(sim.walker, seed, TARGET, IMPULSE, gyro, menu, menu=menu)
    if result["alarm"] != original["alarm"] or result["terminal"]["replay"]["row"] != original["fall"]:
        raise ValueError(f"Failure replay mismatch at {seed}")
    return {"terminal": result["terminal"]["replay"], "rescues": [k for k, v in result["falls"].items() if not v]}


def calibrated(gain):
    """Stage M: the sensor study's gyro rule (3 of 60 quiet walks over the threshold) at this gain, in the study's walking."""
    sim = Experiment()
    sim.configure(0, gain)
    peaks = []
    for seed in CALIBRATION:
        watch, _, fall, _ = walk_baseline(build_episode(sim.walker, seed, None, True, forward_speed=TARGET), np.inf, np.inf)
        if fall is not None:
            raise ValueError(f"Calibration walk fell at seed {seed}")
        peaks.append(float(held_score(watch.tilt).max(initial=-np.inf)))
    threshold, hits = threshold_matching(peaks, len(peaks) // 20)
    return {"gyro": threshold, "hits": hits, "peaks": peaks}


def stream_run(task):
    name, stream, plan = task
    study = STUDIES[name]
    sim = Experiment()
    normal = float(sim.walker.friction)
    if normal <= 0.35:
        raise ValueError("Expected a lower friction test floor")
    gyro = plan.get("gyro") or dict.fromkeys(study["arms"], sim.gyro)
    progress = Checkpoint(study["root"] / f"stream-{stream}.json", plan)
    history = progress.rows.setdefault("pushes", [])

    def record(case):
        gain = history[-1]["next"] if history else 1.0
        sim.walker.friction = normal if case["friction"] is None else case["friction"]
        row = {**case, "gain": gain}
        for arm, start in study["arms"].items():
            value = gain if arm == "adaptive" else start
            sim.configure(case["kg"], value)
            outcome = episode(sim, case["seed"], gyro[arm])
            if outcome["fall"] is not None:
                outcome["audit"] = investigate(sim, case["seed"], value, gyro[arm], outcome)
            row[arm] = outcome
        angle = row["adaptive"]["knee"]
        row["next"] = gain if angle is None else update(gain, angle, plan["reference"])
        return row

    return progress.collect("pushes", schedule(stream, study), record)


def validate(streams, reference, study):
    if len(streams) != study["streams"]:
        raise ValueError("Missing stream")
    for i, history in enumerate(streams):
        gain = 1.0
        for case, row in zip(schedule(i, study), history, strict=True):
            if any(row[k] != v for k, v in case.items()) or row["gain"] != gain:
                raise ValueError("Invalid case order or discarded memory")
            for arm in study["arms"]:
                outcome = row[arm]
                if (outcome["angle"], outcome["onset"]) != (row["adaptive"]["angle"], row["adaptive"]["onset"]):
                    raise ValueError("Unpaired disturbance")
                if outcome["fall"] is not None and outcome["audit"]["terminal"]["row"] != outcome["fall"]:
                    raise ValueError("Failure not reproduced")
            angle = row["adaptive"]["knee"]
            gain = gain if angle is None else update(gain, angle, reference)
            if row["next"] != gain:
                raise ValueError("Unexpected gain update")


def paired(rows, other="fixed"):
    a = np.array([r["adaptive"]["fall"] is not None for r in rows])
    f = np.array([r[other]["fall"] is not None for r in rows])
    return dict(n=len(rows), adaptive=int(a.sum()), fixed=int(f.sum()), saved=int((f & ~a).sum()), caused=int((a & ~f).sum()))


def summarize(streams, reference, study=PILOT, other="fixed"):
    validate(streams, reference, study)
    rows = [r for stream in streams for r in stream]
    changes = [r for r in rows if r["phase"] > 0]
    sixth = [r for r in changes if r["attempt"] == 6]
    aligned = sum(r["adaptive"]["knee"] is not None and abs(r["adaptive"]["knee"] - reference) <= 0.035 for r in sixth)
    return {
        "all": paired(rows, other),
        "first_five": paired([r for r in changes if r["attempt"] <= 5], other),
        "sixth": paired(sixth, other),
        "aligned": aligned,
        "phases": [paired([r for r in rows if r["phase"] == i], other) for i in range(len(CONDITIONS))],
        "streams": [paired(s, other) for s in streams],
    }


def early(outcome):
    return outcome["alarm"] is not None and outcome["alarm"] < outcome["onset"]


def stage_m(streams, reference):
    """Win against a fixed gain: fewer falls, exact McNemar p < ALPHA and a stream sign test p < ALPHA."""
    rows = [r for stream in streams for r in stream]
    clean = [r for r in rows if not any(early(r[arm]) for arm in STAGE_M["arms"])]
    out = {}
    for other in ("fixed_1.0", "fixed_1.25"):
        s = summarize(streams, reference, STAGE_M, other)
        total, wins, losses = s["all"], sum(x["adaptive"] < x["fixed"] for x in s["streams"]), sum(x["adaptive"] > x["fixed"] for x in s["streams"])
        discordant = total["saved"] + total["caused"]
        mcnemar = float(binomtest(total["saved"], discordant).pvalue) if discordant else 1.0
        sign = float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0
        won = total["adaptive"] < total["fixed"] and wins > losses and mcnemar < ALPHA and sign < ALPHA
        out[other] = {**s, "mcnemar_p": mcnemar, "stream_wins": wins, "stream_losses": losses, "sign_p": sign, "won": won, "no_early_alarm": paired(clean, other)}
    out["early_alarms"] = {arm: sum(early(r[arm]) for r in rows) for arm in STAGE_M["arms"]}
    out["claim"] = out["fixed_1.0"]["won"] and out["fixed_1.25"]["won"]
    return out


def run(name, workers):
    study = STUDIES[name]
    plan = {
        "runtime": runtime_signature("g1", *sorted(Path(__file__).parent.rglob("*.py")), ARCHIVE, SOURCE),
        "reference": float(np.mean(read_json(SOURCE)["training"]["reference"])),
        "conditions": CONDITIONS,
        "streams": study["streams"],
        "fixed": FIXED,
        "speed": TARGET,
        "impulse": IMPULSE,
        "rule": "On the sixth push following each change, check knee error <=0.035 rad and compare falls. Require fewer adaptive falls both overall and on sixth pushes to claim a win.",
    }
    if name == "m":
        plan |= {"arms": study["arms"], "calibration": [CALIBRATION.start, len(CALIBRATION)], "rule": "report/notes.md, Stage M"}
    freeze_plan(study["root"] / "protocol.json", plan)
    calibration = None
    with ProcessPoolExecutor(workers) as pool:
        if name == "m":
            calibration = freeze_plan(study["root"] / "calibration.json", dict(zip(("1.0", "1.25"), pool.map(calibrated, (1.0, FIXED)), strict=True)))
            print({k: (v["gyro"], v["hits"]) for k, v in calibration.items()}, flush=True)
            plan = {**plan, "gyro": {arm: calibration["1.0" if gain == 1.0 else "1.25"]["gyro"] for arm, gain in study["arms"].items()}}
        streams = list(pool.map(stream_run, [(name, i, plan) for i in range(study["streams"])]))
    summary = summarize(streams, plan["reference"]) if name == "pilot" else stage_m(streams, plan["reference"])
    write_json(study["root"] / "result.json", {"plan": plan, "streams": streams, "summary": summary})
    if name == "m":
        write_json(RESULTS / "continuous-m.json", {"plan": plan, "calibration": calibration, "streams": streams, "summary": summary})
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=tuple(STUDIES), default="m")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    args = parser.parse_args()
    with job_lock(STUDIES[args.stage]["root"], "study", "continuous"):
        run(args.stage, args.workers)
