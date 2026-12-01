"""Stage J: the trigger, the knobs, and a residual with the same budget. The protocol is Stage J in report/notes.md, written before these runs.

Several recordings may run together, up to CLAIM_SLOTS (1 unless set). Each walker is about 1 GB and the policy stays on the CPU: the network is one small step and MuJoCo does not use the GPU. Eight at once exhausted memory. A second copy of the same cell stops immediately.

    .venv/Scripts/python.exe -I robot/claim.py g1 triggers 1.5
    .venv/Scripts/python.exe -I robot/claim.py g1 knobs 1.5
    .venv/Scripts/python.exe -I robot/claim.py g1 quiet
    .venv/Scripts/python.exe -I robot/claim.py g1 residual 0
    .venv/Scripts/python.exe -I robot/claim.py g1 contact-quiet
    .venv/Scripts/python.exe -I robot/claim.py g1 contact 1.5
Then:  .venv/Scripts/python.exe -I robot/claim.py
"""

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from robot import h1
from robot.checkpoint import append_csv_row, keep, load_npz, read_json
from robot.decide import INPUTS, alarm_state, feature_dim
from robot.learn import compare
from robot.levers import branch, lever
from robot.locks import job_lock as _job_lock
from robot.locks import one_walker as _one_walker
from robot.paths import DATA as DATA_ROOT
from robot.paths import REPORT, RESULTS
from robot.practice import ROBOTS as PRACTICE_ROBOTS
from robot.residual import DIM, Residual, adopted_mean, fisher_fewer, replay, residual_rows
from robot.run import CALIBRATE, FIT, calibration
from robot.self_found import KNOBS, ROBOTS, found, response
from robot.sensors import (
    TriggerWatch,
    actuated_index,
    balanced,
    blind_row,
    fit_contact,
    fit_threshold,
    forward,
    matched,
    threshold_matching,
)
from robot.walker import CTRL_HZ, Walker, episode

__all__ = [
    "DIM",
    "INPUTS",
    "OFF",
    "Residual",
    "TriggerWatch",
    "ablate",
    "actuated_index",
    "adopted_mean",
    "alarm_dim",
    "balanced",
    "blind_row",
    "episode_falls",
    "fisher_fewer",
    "fit_contact",
    "fit_threshold",
    "forward",
    "job_lock",
    "keep",
    "matched",
    "one_walker",
    "replay",
    "residual_rows",
    "threshold_matching",
    "trigger_work",
]

OUT = RESULTS / "claim.json"
DATA = DATA_ROOT / "claim"
TRIGGERS = ("velocity", "gyro", "blind")
OFF = {"forward": 0.0, "sideways": 0.0, "clock": 1.0, "torques": 1.0, "hold_s": 0.0, "ease_s": 0.0}
WATCH = 10 * CTRL_HZ
QUIET_SEED, QUIET_RUNS = 170_000, 150
RESIDUAL_SEED = {"g1": 200_000, "h1": 220_000}
RESIDUAL_GAP = 2_000
CONTACT_QUIET_SEED, CONTACT_QUIET_RUNS = 190_000, 350
SEARCH, CONFIRM = 1500, 500


def one_walker(directory: Path | None = None) -> _one_walker:
    """Limit concurrent walkers in `directory` (defaulting to Stage J `DATA`)."""
    return _one_walker(DATA if directory is None else directory)


def job_lock(robot: str, part: str, arg: Any) -> _job_lock:
    """Acquire the Stage J per-cell job lock."""
    return _job_lock(directory(robot), part, arg)


def ablate(knobs: np.ndarray | list[float], name: str) -> np.ndarray:
    """The response with one knob put back to off. The other five stay."""
    out = np.array(knobs, dtype=float)
    out[KNOBS.index(name)] = OFF[name]
    return out


def frozen(robot: str) -> np.ndarray:
    """The six numbers of the robot's first Stage I practice."""
    return np.array([found(robot, 0)["knobs"][name] for name in KNOBS])


def tests_of(robot: str) -> dict[float, tuple[np.ndarray, int]]:
    """Return the Stage I test cohorts for `robot`."""
    return ROBOTS[robot][3]


def pushes_of(robot: str) -> tuple[float, float]:
    """Return the Stage G/I practice push strength interval for `robot`."""
    return PRACTICE_ROBOTS[robot][2]


def sensors(robot: str, normal: dict[str, np.ndarray] | None = None) -> tuple[Any, ...]:
    """Return calibration outputs for `robot`."""
    return calibration(normal if normal is not None else h1.quiet(None) if robot == "h1" else None)


def directory(robot: str) -> Path:
    """Return and ensure the Stage J artifact directory for `robot`."""
    path = DATA / robot
    path.mkdir(parents=True, exist_ok=True)
    return path


def one_trigger_run(
    walker: Walker,
    seed: int,
    strength: float | None,
    expected: np.ndarray,
    velocity_threshold: float,
    match: dict[str, Any],
    response_lever: tuple[Any, ...],
) -> dict[str, Any]:
    """Evaluate velocity, gyro, and blind triggers on the same episode."""
    plan = blind_row(seed, match["blind_rate"], match["blind_rows"])
    run, caught, fell = forward(walker, seed, strength, expected, velocity_threshold, match["gyro_threshold"], plan)
    carry, response_fall, alarms = lever(), {}, {}
    for name in TRIGGERS:
        if name not in caught:
            response_fall[name], alarms[name] = np.nan, -1
            alarms[f"{name}_carry"] = np.nan
            continue
        saved, felt, alarm = caught[name]
        run.load(saved)
        response_fall[name] = float(branch(run, [response_lever], felt, WATCH)[0])
        run.load(saved)
        alarms[f"{name}_carry"] = float(branch(run, [carry], felt, WATCH)[0])
        alarms[name] = alarm
    return {
        "seed": seed,
        "strength": strength if strength is not None else np.nan,
        "fell_unintervened": fell,
        **{f"alarm_{name}": alarms[name] for name in TRIGGERS},
        **{f"fall_{name}": response_fall[name] for name in TRIGGERS},
        **{f"carry_{name}": alarms[f"{name}_carry"] for name in TRIGGERS},
    }


def record_triggers(robot: str, strength: str | float) -> None:
    """Record Stage J trigger comparisons for one push strength."""
    strengths, seed = tests_of(robot)[float(strength)]
    expected, threshold, _, score = sensors(robot)
    match = matched(score, threshold["velocity"], FIT, CALIBRATE)
    path = directory(robot) / f"triggers_{strengths[0]}.npz"
    if path.exists():
        return
    walker, knobs = Walker(robot), frozen(robot)
    response_lever = response(knobs)
    keep(path, len(strengths), lambda i: one_trigger_run(walker, int(seed) + i, float(strengths[i]), expected, threshold["velocity"], match, response_lever))


def record_quiet(robot: str) -> None:
    """Record Stage J mishap-free trigger false-alarm episodes."""
    expected, threshold, _, score = sensors(robot)
    match = matched(score, threshold["velocity"], FIT, CALIBRATE)
    path = directory(robot) / "quiet.npz"
    if path.exists():
        return
    walker, knobs = Walker(robot), frozen(robot)
    response_lever = response(knobs)
    keep(path, QUIET_RUNS, lambda i: one_trigger_run(walker, QUIET_SEED + i, None, expected, threshold["velocity"], match, response_lever))


def record_knobs(robot: str, strength: str | float) -> None:
    """Record Stage J leave-one-knob-out ablations for one push strength."""
    strengths, seed = tests_of(robot)[float(strength)]
    expected, threshold = sensors(robot)[:2]
    knobs = frozen(robot)
    levers = {"carry_on": lever(), "intact": response(knobs)}
    levers |= {name: lever() if name == "hold_s" else response(ablate(knobs, name)) for name in KNOBS}
    path = directory(robot) / f"knobs_{strengths[0]}.npz"
    if path.exists():
        return
    walker = Walker(robot)
    keep(path, len(strengths), lambda i: alarm_state(walker, int(seed) + i, "push", float(strengths[i]), expected, threshold, levers, WATCH))


def alarm_dim(actuated: int) -> int:
    """How many numbers `alarm_state` puts in `x` for a robot with this many actuated joints."""
    return feature_dim(actuated)


def record_residual(robot: str, practice: str | int) -> None:
    """Record one Stage J contextual residual search, confirmation, and test cohort."""
    practice_idx = int(practice)
    test_path = directory(robot) / f"residual_{practice_idx}_test.npz"
    if test_path.exists():
        return
    seed0 = RESIDUAL_SEED[robot] + practice_idx * RESIDUAL_GAP
    low, high = pushes_of(robot)
    strengths = np.random.default_rng([seed0, 3]).uniform(low, high, SEARCH + CONFIRM)
    expected, threshold = sensors(robot)[:2]
    walker, path = Walker(robot), directory(robot) / f"residual_{practice_idx}.csv"
    dim = alarm_dim(walker.model.nu)
    rows = residual_rows(path, repair=True)
    if len(rows) and (rows.shape[1] != 18 + dim or len(rows) > SEARCH + CONFIRM or not np.array_equal(rows[:, 0], seed0 + np.arange(len(rows)))):
        raise ValueError(f"Unexpected residual trials in {path}")
    policy = replay(rows) if len(rows) else Residual(dim=dim)
    if len(rows) >= SEARCH:                         # resuming during confirmation: the search policy is already the one to play
        policy.freeze()
    for i in range(len(rows), SEARCH + CONFIRM):
        seed = seed0 + i
        phase = 0 if i < SEARCH else 1
        if phase == 0:
            drawn: dict[str, np.ndarray] = {}

            def choose_search(x: np.ndarray, drawn: dict[str, np.ndarray] = drawn, seed: int = seed) -> tuple[Any, ...]:
                knobs, sample_draw, z_draw = policy.sample(x, np.random.default_rng([seed, 9]))
                drawn.update(knobs=knobs, sample=sample_draw, z=z_draw, x=np.tanh(x))
                return response(knobs)

            state = alarm_state(walker, seed, "push", float(strengths[i]), expected, threshold, {"residual": choose_search})
            alarmed = state["alarm_row"] >= 0
            reward = float(np.isnan(state["fall_s"][0])) if alarmed else np.nan
            if alarmed:
                policy.update(state["x"], drawn["sample"], drawn["z"], reward)
                sample, z, features = drawn["sample"], drawn["z"], state["x"]
            else:
                sample, z, features = np.zeros(6), np.zeros(6), np.zeros(policy.w.shape[1])
        else:
            if not policy.frozen:
                policy.freeze()                     # the mean action confirmed from here is the one the test plays
            use_mean = i % 2 == 0

            def choose_confirm(x: np.ndarray, use_mean: bool = use_mean) -> tuple[Any, ...]:
                return response(policy.mean_knobs(x)) if use_mean else lever()

            state = alarm_state(walker, seed, "push", float(strengths[i]), expected, threshold, {"choice": choose_confirm})
            alarmed = state["alarm_row"] >= 0
            reward = float(np.isnan(state["fall_s"][0])) if alarmed else np.nan
            sample, z, features = np.zeros(6), np.zeros(6), state["x"]
        row = np.concatenate([[seed, strengths[i], phase, state["alarm_row"], state["fall_s"][0], 0 if np.isnan(reward) else reward], sample, z, features])
        append_csv_row(path, row)
        if i % 25 == 0:
            print(robot, practice_idx, i, "up" if reward == 1 else "down" if reward == 0 else "no-alarm", flush=True)
    if test_path.exists():
        return
    if not policy.frozen:
        policy.freeze()                                    # the practice as it stood when confirmation began
    adopted = adopted_mean(residual_rows(path))
    plan = [(float(value), int(seed) + i) for _, (values, seed) in tests_of(robot).items() for i, value in enumerate(values)]

    def one_test(i: int, plan: list[tuple[float, int]] = plan, policy: Residual = policy, adopted: bool = adopted) -> dict[str, Any]:
        value, seed = plan[i]

        def choose(x: np.ndarray, policy: Residual = policy, adopted: bool = adopted) -> tuple[Any, ...]:
            return response(policy.mean_knobs(x)) if adopted else lever()

        return alarm_state(walker, seed, "push", value, expected, threshold, {"reported": choose, "mean": lambda x, policy=policy: response(policy.mean_knobs(x))}, WATCH)

    keep(test_path, len(plan), one_test)


def quiet_log(robot: str) -> dict[str, np.ndarray]:
    """Load quiet baseline logs for `robot`."""
    return sensors(robot)[2]


def record_contact_quiet(robot: str) -> dict[str, Any]:
    """Fit torque-based contact estimator and record noisy quiet runs for threshold calibration."""
    spec = fit_contact(Walker(robot).model, quiet_log(robot), FIT)
    path, meta = directory(robot) / "contact_quiet.npz", directory(robot) / "contact.json"
    meta.write_text(json.dumps(spec), encoding="utf-8")
    if path.exists():
        return spec
    walker = Walker(robot, noise=1.0)
    walker.estimate_contact(spec["indices"], spec["thresholds"])
    seeds = range(CONTACT_QUIET_SEED, CONTACT_QUIET_SEED + CONTACT_QUIET_RUNS)
    keep(path, CONTACT_QUIET_RUNS, lambda i: episode(walker, seeds[i]))
    return spec


def record_contact(robot: str, strength: str | float) -> None:
    """Record Stage J estimated-contact + full-noise push evaluations."""
    meta_path = directory(robot) / "contact.json"
    spec = read_json(meta_path) if meta_path.exists() else record_contact_quiet(robot)
    if not (directory(robot) / "contact_quiet.npz").exists():
        record_contact_quiet(robot)
        spec = read_json(meta_path)
    normal = load_npz(directory(robot) / "contact_quiet.npz")
    expected, threshold = sensors(robot, normal)[:2]
    strengths, seed = tests_of(robot)[float(strength)]
    knobs = frozen(robot)
    path = directory(robot) / f"contact_{strengths[0]}.npz"
    if path.exists():
        return
    walker = Walker(robot, noise=1.0)
    walker.estimate_contact(spec["indices"], spec["thresholds"])
    levers = {"carry_on": lever(), "response": response(knobs)}
    keep(path, len(strengths), lambda i: alarm_state(walker, int(seed) + i, "push", float(strengths[i]), expected, threshold, levers, WATCH))


def _fell(times: np.ndarray) -> np.ndarray:
    return ~np.isnan(np.asarray(times, float))


def trigger_work(triggers: Mapping[str, Any]) -> dict[str, Any]:
    """Stage J's rule, written before these runs: the velocity trigger is doing work only if it prevents more falls than the gyro trigger and more than the blind trigger."""
    prevented = {name: triggers[name].get("where_it_fired", {}).get("falls_prevented") for name in TRIGGERS}
    if any(value is None for value in prevented.values()):
        return {"prevented": prevented, "doing_work": None}
    return {"prevented": prevented, "doing_work": prevented["velocity"] > prevented["gyro"] and prevented["velocity"] > prevented["blind"]}


def episode_falls(times: np.ndarray | list[float], alarms: np.ndarray | list[int], untreated: np.ndarray | list[bool], horizon: int = WATCH) -> np.ndarray:
    """Read a branch on the common episode clock, preserving untreated falls on misses."""
    times_arr, alarms_arr = np.asarray(times, float), np.asarray(alarms, int)
    return np.where(alarms_arr >= 0, alarms_arr + np.rint(times_arr * CTRL_HZ) < horizon, untreated)


def _paired(
    response_falls: np.ndarray | list[float],
    carry_falls: np.ndarray | list[float],
    alarms: np.ndarray | list[int],
    rng: np.random.Generator,
    untreated: np.ndarray | list[bool] | None = None,
) -> dict[str, Any]:
    """Paired falls where `alarms` says the trigger fired. A missing fall time means the robot stayed up."""
    resp_arr, carry_arr = np.asarray(response_falls, float), np.asarray(carry_falls, float)
    fired = np.asarray(alarms) >= 0
    out: dict[str, Any] = {"alarms": int(fired.sum()), "runs": int(len(resp_arr))}
    if untreated is not None:
        treated = episode_falls(resp_arr, alarms, untreated)
        out["all_episodes"] = compare(treated, np.asarray(untreated, bool), rng)
        out["falls_all_episodes"] = {"response": int(treated.sum()), "carry_on": int(np.sum(untreated))}
        out["falls_on_misses"] = int(np.sum(np.asarray(untreated, bool) & ~fired))
    if fired.any():
        out["where_it_fired"] = compare(_fell(resp_arr[fired]), _fell(carry_arr[fired]), rng)
        out["falls_where_it_fired"] = {"response": int(_fell(resp_arr[fired]).sum()), "carry_on": int(_fell(carry_arr[fired]).sum())}
    return out


def completed_cells(robot: str, kind: str) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    """Load completed NPZ cells for `(robot, kind)` and validate exact seed/strength coverage."""
    cells, total = [], 0
    for strengths, seed in tests_of(robot).values():
        total += len(strengths)
        path = directory(robot) / f"{kind}_{strengths[0]}.npz"
        if path.is_file():
            data = load_npz(path)
            if not np.array_equal(data["seed"], np.arange(seed, seed + len(strengths))) or not np.array_equal(data["strength"], strengths):
                raise ValueError(f"Unexpected trial coverage in {path}")
            cells.append(data)
    count = sum(len(cell["seed"]) for cell in cells)
    return cells, {"recorded": count, "expected": total, "complete": count == total}


def tables() -> dict[str, Any]:
    """Aggregate Stage J results across triggers, knob ablations, residual RL, and estimated contact."""
    rng = np.random.default_rng(0)
    out: dict[str, Any] = {}
    for robot in ("g1", "h1"):
        _, threshold, _, score = sensors(robot)
        part: dict[str, Any] = {
            "match": {key: value for key, value in matched(score, threshold["velocity"], FIT, CALIBRATE).items() if key != "blind_rows"},
            "frozen_knobs": dict(zip(KNOBS, frozen(robot).tolist(), strict=True)),
            "coverage": {},
        }
        triggers, part["coverage"]["triggers"] = completed_cells(robot, "triggers")
        if part["coverage"]["triggers"]["complete"]:
            pooled = {key: np.concatenate([cell[key] for cell in triggers]) for key in triggers[0]}
            part["triggers"] = {
                name: _paired(pooled[f"fall_{name}"], pooled[f"carry_{name}"], pooled[f"alarm_{name}"], rng, pooled["fell_unintervened"])
                for name in TRIGGERS
            }
            part["trigger_rule"] = trigger_work(part["triggers"])
        knobs, part["coverage"]["knobs"] = completed_cells(robot, "knobs")
        if part["coverage"]["knobs"]["complete"]:
            times, alarms, missed = (np.concatenate([cell[key] for cell in knobs]) for key in ("fall_s", "alarm_row", "fell_unwarned"))
            fall = episode_falls(times, alarms[:, None], missed[:, None])
            names = ("carry_on", "intact", *KNOBS)
            part["knobs"] = {
                "falls": {name: int(fall[:, i].sum()) for i, name in enumerate(names)},
                "against_intact": {name: compare(fall[:, i], fall[:, 1], rng) for i, name in enumerate(names) if i != 1},
                "against_carry_on": {name: compare(fall[:, i], fall[:, 0], rng) for i, name in enumerate(names) if i},
            }
        quiet = directory(robot) / "quiet.npz"
        if quiet.exists():
            logged = load_npz(quiet)
            if not np.array_equal(logged["seed"], np.arange(QUIET_SEED, QUIET_SEED + QUIET_RUNS)):
                raise ValueError(f"Unexpected quiet trial coverage in {quiet}")
            part["quiet"] = {
                name: _paired(logged[f"fall_{name}"], logged[f"carry_{name}"], logged[f"alarm_{name}"], rng, logged["fell_unintervened"])
                for name in TRIGGERS
            }
        practices = []
        for n in range(3):
            rows_path = directory(robot) / f"residual_{n}.csv"
            test_path = directory(robot) / f"residual_{n}_test.npz"
            if rows_path.exists() and len(residual_rows(rows_path)) == SEARCH + CONFIRM and test_path.exists():
                rows, test = residual_rows(rows_path), load_npz(test_path)
                expected_seeds = [int(seed) + i for strengths, seed in tests_of(robot).values() for i in range(len(strengths))]
                if not np.array_equal(test["seed"], expected_seeds):
                    raise ValueError(f"Unexpected residual test coverage in {test_path}")
                fell = episode_falls(test["fall_s"], test["alarm_row"][:, None], test["fell_unwarned"][:, None])
                practices.append({"adopted": adopted_mean(rows), "falls_reported": int(fell[:, 0].sum()), "falls_mean_action": int(fell[:, 1].sum()), "runs": int(len(fell))})
        if practices:
            part["residual"] = practices
        contact, part["coverage"]["estimated_contact"] = completed_cells(robot, "contact")
        if part["coverage"]["estimated_contact"]["complete"]:
            fall_times, alarms, missed_falls = (np.concatenate([cell[key] for cell in contact]) for key in ("fall_s", "alarm_row", "fell_unwarned"))
            fall = episode_falls(fall_times, alarms[:, None], missed_falls[:, None])
            part["contact"] = {
                "spec": read_json(directory(robot) / "contact.json"),
                "falls": {"carry_on": int(fall[:, 0].sum()), "response": int(fall[:, 1].sum())},
                "against_carry_on": compare(fall[:, 1], fall[:, 0], rng),
            }
        out[robot] = part
    return out


def write_note(result: Mapping[str, Any]) -> None:
    """The four-page note. Numbers come only from results/claim.json."""
    lines = [
        "# Specimen · What the push-recovery result depends on",
        "",
        "Jaya Krishna J · Independent robotics research · November 2026",
        "",
        "This note asks three questions about the humanoid result in `report/README.md`. The protocol was written in `report/notes.md` (Stage J) before these seeds were run. The response is each robot's first search, not the search with the fewest falls.",
        "",
    ]
    for robot, part in result.items():
        lines.append(f"## {robot.upper()}")
        lines.append("")
        for name, coverage in part["coverage"].items():
            if not coverage["complete"]:
                lines.append(f"{name.replace('_', ' ').capitalize()} is incomplete ({coverage['recorded']} of {coverage['expected']} planned pushes).")
                lines.append("")
        match = part.get("match", {})
        if match:
            lines.append(f"On the quiet runs held out from the velocity threshold, the velocity alarm fired on {match.get('velocity_false_alarms')} of {match.get('of')} runs. The gyro threshold matched to that count fired on {match.get('gyro_false_alarms')}.")
            lines.append("")
        triggers = part.get("triggers")
        if triggers:
            lines.append("All outcomes below use the first 10 seconds of the episode. A miss follows the original policy.")
            lines.append("")
            lines.append("| Trigger | Alarms / runs | Falls, response | Falls, carry on | Prevented | Caused | Falls on misses |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for name, said in triggers.items():
                paired = said["all_episodes"]
                falls = said["falls_all_episodes"]
                lines.append(f"| {name} | {said['alarms']} / {said['runs']} | {falls['response']} | {falls['carry_on']} | {paired['falls_prevented']} | {paired['falls_caused']} | {said['falls_on_misses']} |")
            lines.append("")
            rule = part.get("trigger_rule", {})
            prevented = rule.get("prevented", {})
            if rule.get("doing_work") is True:
                lines.append(f"The original alarm-conditioned analysis also favored the velocity trigger, with {prevented['velocity']} falls prevented compared with {prevented['gyro']} for gyro and {prevented['blind']} for blind on their respective alarmed runs.")
            elif rule.get("doing_work") is False:
                lines.append(f"By the rule fixed before these runs, the velocity trigger is not doing work: it prevented {prevented.get('velocity')} falls, the gyro trigger {prevented.get('gyro')}, and the blind trigger {prevented.get('blind')}.")
            lines.append("")
        knobs = part.get("knobs")
        if knobs:
            lines.append("Falls on the paired pushes, one knob put back to off:")
            lines.append("")
            lines.append("| | " + " | ".join(knobs["falls"]) + " |")
            lines.append("|---|" + "|".join("---:" for _ in knobs["falls"]) + "|")
            lines.append("| Falls | " + " | ".join(str(v) for v in knobs["falls"].values()) + " |")
            lines.append("")
        if "residual" in part:
            lines.append("Residual practices (reported falls use the adopted rule; the mean action is the unfiltered policy):")
            lines.append("")
            for n, practice in enumerate(part["residual"]):
                lines.append(f"- Practice {n}: adopted {practice['adopted']}, reported falls {practice['falls_reported']} of {practice['runs']}, mean-action falls {practice['falls_mean_action']}.")
            lines.append("")
        if "contact" in part:
            spec, contact = part["contact"]["spec"], part["contact"]
            lines.append(f"Estimated contact used the {spec['joint']} torque (balanced accuracy {spec['balanced_accuracy']:.2f} on the fit runs). With full training noise, carry on fell {contact['falls']['carry_on']} times and the frozen response {contact['falls']['response']} times.")
            lines.append("")
        if "quiet" in part:
            lines.append("Mishap-free runs, cost of acting when the trigger fires:")
            lines.append("")
            for name, said in part["quiet"].items():
                fired = said.get("all_episodes", {})
                lines.append(f"- {name}: {said.get('alarms')} alarms in {said.get('runs')} runs, falls caused {fired.get('falls_caused', 0)}.")
            lines.append("")
    lines += [
        "## What would change the claim",
        "",
        "The velocity trigger is doing work only if it prevents more falls than the gyro trigger and the blind trigger at the same false-alarm rate. The six-number search is a serious baseline only if its test falls are in the same range as the residual that had the same 2,000 pushes and the same adoption rule. The published fall counts use exact simulator foot forces; the contact section is the count under an estimate and the policy's training noise.",
        "",
        "Rebuild: `python -m robot.claim` writes `results/claim.json` from the saved trials. It does not resimulate.",
        "",
    ]
    (REPORT / "claim.md").write_text("\n".join(lines), encoding="utf-8")


def record(robot: str, part: str, arg: str | None = None) -> None:
    """Record one Stage J cell under concurrency and per-cell locks."""
    with one_walker(), job_lock(robot, part, arg):
        if part == "triggers":
            assert arg is not None
            record_triggers(robot, arg)
        elif part == "knobs":
            assert arg is not None
            record_knobs(robot, arg)
        elif part == "quiet":
            record_quiet(robot)
        elif part == "residual":
            assert arg is not None
            record_residual(robot, arg)
        elif part == "contact-quiet":
            record_contact_quiet(robot)
        elif part == "contact":
            assert arg is not None
            record_contact(robot, arg)
        else:
            raise SystemExit(f"unknown part {part}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        record(*sys.argv[1:])
    else:
        result = tables()
        OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
        write_note(result)
        print(OUT.read_text(encoding="utf-8"))
