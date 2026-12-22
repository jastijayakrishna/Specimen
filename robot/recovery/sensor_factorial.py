"""Paired two-factor sensor study. Protocol in report/recovery/sensor-factorial.md."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binom

from robot.checkpoint import Checkpoint, atomic_output, read_json, write_json
from robot.core import SENSOR_STUDY
from robot.recovery.locks import one_walker
from robot.recovery.validation import MODES, RAW, calibrate, runtime_signature, stage_i_response, summary, trial
from robot.walker import Walker

FEASIBILITY = {"g1": (1.15, 1.25, 1.35), "h1": (0.80, 1.15, 1.50)}
FEAS_N, FACTOR_N, QUIET_N, MIN_N, MAX_N = 16, 64, 40, 96, 256
MIN_EFFECT = 0.05
ROOT = RAW / "sensor-factorial"


def paired_power(n: int, discordance: float, effect: float) -> float:
    """Exact power under iid pairs and symmetric conditional McNemar tails."""
    d = np.arange(n + 1)
    k = binom.isf(0.025, d, 0.5).astype(int)
    positive = 0.5 * (1 + effect / discordance)
    reject = binom.sf(k, d, positive) + binom.cdf(d - k - 1, d, positive)
    return float(binom.pmf(d, n, discordance) @ reject)


def plan_count(discordant: int) -> dict[str, Any]:
    """Compute sample size (capped at `MAX_N`), planned power, and 80%-power detectable effect."""
    discordance = max(MIN_EFFECT, (discordant + 1) / (FEAS_N + 2))
    required = next(n for n in range(MIN_N, 4097, 16) if paired_power(n, discordance, MIN_EFFECT) >= 0.8)
    count = min(required, MAX_N)
    low, high = 0.0, discordance
    for _ in range(24):
        middle = (low + high) / 2
        if paired_power(count, discordance, middle) < 0.8:
            low = middle
        else:
            high = middle
    return {
        "discordance": discordance,
        "n_for_five_points": required,
        "n": count,
        "power_for_five_points": paired_power(count, discordance, MIN_EFFECT),
        "effect_for_80pct_power": high,
        "capped": required > MAX_N,
    }


def choose_severity(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the qualifying severity closest to 50% carry-on falls and size its holdout."""
    def qualifies(cell: dict[str, Any]) -> bool:
        carry, gyro = (cell[key]["falls"] for key in ("carry_on", "gyro"))
        return FEAS_N // 4 <= carry <= 3 * FEAS_N // 4 and carry - gyro >= 2

    eligible = [cell for cell in cells if qualifies(cell)]
    selected = min(eligible or cells, key=lambda cell: (abs(cell["carry_on"]["falls"] - FEAS_N / 2), cell["strength"]))
    paired = selected["velocity_against_gyro"]
    return {
        "strength": selected["strength"],
        "qualified": bool(eligible),
        **plan_count(paired["falls_prevented"] + paired["falls_caused"]),
    }


def feasibility(robot: str, root: Path) -> dict[str, Any]:
    """Run the 16-episode feasibility screen across candidate severities for `robot`."""
    spec = read_json(SENSOR_STUDY)[robot]["both"]
    contact, thresholds = spec["contact_fit"], spec["calibration"]
    walker = Walker(robot, noise=1)
    walker.estimate_contact(contact["indices"], contact["thresholds"])
    recovery = stage_i_response(robot)
    first = 360000 + 1000 * list(FEASIBILITY).index(robot)
    strengths = FEASIBILITY[robot]
    cases = [(first + i * FEAS_N + j, strength) for i, strength in enumerate(strengths) for j in range(FEAS_N)]
    signature = runtime_signature(robot, Path(__file__), SENSOR_STUDY)
    progress = Checkpoint(root / f"feasibility-{robot}.json", {"cases": cases, "runtime": signature})
    rows = progress.collect("disturbed", cases, lambda case: trial(walker, case[0], case[1], True, thresholds, recovery))
    cells = [summary([row for row in rows if row["strength"] == strength]) | {"strength": strength} for strength in strengths]
    return {"runtime": signature, "feasibility": cells, "contact_fit": contact, **choose_severity(cells)}


def factorial_contrasts(cells: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Compute matched-64 paired bootstrap contrasts for contact estimation, noise, and interaction."""
    def benefit(name: str) -> np.ndarray:
        return np.asarray([int(row["gyro"]["fall"]) - int(row["velocity"]["fall"]) for row in cells[name][:FACTOR_N]], dtype=float)

    exact, contact, noise, both = (benefit(name) for name, _, _ in MODES)
    indices = np.random.default_rng(765).integers(0, FACTOR_N, (10000, FACTOR_N))
    out: dict[str, dict[str, Any]] = {}
    for name, values in {
        "estimated_minus_exact": (contact + both - exact - noise) / 2,
        "noise_on_minus_off": (noise + both - exact - contact) / 2,
        "interaction": both - noise - contact + exact,
    }.items():
        out[name] = {
            "effect": float(values.mean()),
            "ci95": np.quantile(values[indices].mean(axis=1), [0.025, 0.975]).tolist(),
        }
    return out


def evaluate(plan: dict[str, Any], records: dict[str, tuple[dict[str, Any], dict[str, Any]]], first_seed: int) -> dict[str, Any]:
    """Validate seed coverage and compute holdout summaries, rule pass status, and contrasts."""
    trials, results = {}, {}
    for name, _, _ in MODES:
        data, calibration = records[name]
        rows, quiet = data["disturbed"], data["quiet"]
        count = plan["n"] if name == "both" else FACTOR_N
        if (
            [(row["seed"], row["strength"]) for row in rows] != [(seed, plan["strength"]) for seed in range(first_seed, first_seed + count)]
            or [(row["seed"], row["strength"]) for row in quiet] != [(seed, None) for seed in range(first_seed + 500, first_seed + 500 + QUIET_N)]
        ):
            raise ValueError(f"Unexpected {name} trial coverage for seed block {first_seed}")
        trials[name] = rows
        results[name] = {
            "disturbed": summary(rows),
            "matched_64": summary(rows[:FACTOR_N]),
            "quiet": summary(quiet, quiet=True),
            "calibration": calibration,
        }
    primary = results["both"]
    gain = primary["disturbed"]["velocity_against_gyro"]
    quiet = primary["quiet"]["velocity"]
    passed = (
        plan["qualified"]
        and -gain["difference_in_fall_rate"] >= MIN_EFFECT - 1e-12
        and gain["ci95"][1] < 0
        and quiet["against_carry_on"]["falls_caused"] == 0
        and quiet["tracking_cost_m_s"] is not None
        and quiet["tracking_cost_m_s"] <= 0.05
    )
    return {"cells": results, "meets_rule": bool(passed), "factorial_contrasts": factorial_contrasts(trials)}


def freeze_plan(path: Path, plan: Any) -> Any:
    """Persist `plan` atomically, raising if an existing frozen plan differs."""
    normalized = json.loads(json.dumps(plan, allow_nan=False))
    if path.exists() and read_json(path) != normalized:
        raise ValueError("Frozen plan has changed. Start a new --run-dir.")
    write_json(path, normalized)
    return normalized


def verify_completed(root: Path) -> None:
    """Re-derive `results.json` from raw episode JSONs and assert exact agreement."""
    plans = read_json(root / "frozen-plan.json")
    results = {}
    for index, robot in enumerate(FEASIBILITY):
        records = {
            name: (read_json(root / f"holdout-{robot}-{name}.json"), read_json(root / f"holdout-{robot}-{name}.thresholds.json"))
            for name, _, _ in MODES
        }
        results[robot] = evaluate(plans[robot], records, 370000 + 1000 * index)
    if json.loads(json.dumps(results, allow_nan=False)) != read_json(root / "results.json"):
        raise ValueError("Saved summary disagrees with the recorded holdout")
    print("Completed study verified against the raw records.", flush=True)


def export_trials(root: Path, destination: Path) -> None:
    """Export per-episode feasibility, disturbed, and quiet outcomes to CSV."""
    arms = ("carry_on", "gyro", "velocity")
    columns = ["robot", "sensor_mode", "cohort", "seed", "force_m_s", "onset"]
    columns += [f"{arm}_{key}" for arm in arms for key in ("fall", "fall_row", "alarm", "tracking_cost_m_s")]
    if destination.suffix.lower() != ".csv":
        raise ValueError("The trial export destination must be a CSV file")
    with atomic_output(destination) as temporary, temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()

        def emit(robot: str, mode: str, cohort: str, rows: list[dict[str, Any]]) -> None:
            for record in rows:
                row: dict[str, Any] = {
                    "robot": robot,
                    "sensor_mode": mode,
                    "cohort": cohort,
                    "seed": record["seed"],
                    "force_m_s": record["strength"],
                    "onset": record["onset"],
                }
                for arm in arms:
                    row[f"{arm}_fall"] = int(record[arm]["fall"])
                    for key in ("fall_row", "alarm", "tracking_cost_m_s"):
                        row[f"{arm}_{key}"] = record[arm].get(key)
                writer.writerow(row)

        for robot in FEASIBILITY:
            emit(robot, "both", "feasibility", read_json(root / f"feasibility-{robot}.json")["rows"]["disturbed"])
            for mode, _, _ in MODES:
                for cohort, rows in read_json(root / f"holdout-{robot}-{mode}.json").items():
                    emit(robot, mode, cohort, rows)


def holdout(robot: str, root: Path, plan: dict[str, Any]) -> dict[str, Any]:
    """Run all four crossed sensor-mode holdout cells and quiet checks for `robot`."""
    spec = read_json(SENSOR_STUDY)[robot]["both"]
    start = 370000 + 1000 * list(FEASIBILITY).index(robot)
    recovery = stage_i_response(robot)
    records: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for name, estimated, noise in MODES:
        contact = plan["contact_fit"] if estimated else None
        walker = Walker(robot, noise=noise)
        if contact:
            walker.estimate_contact(contact["indices"], contact["thresholds"])
        path = root / f"holdout-{robot}-{name}"
        count = plan["n"] if name == "both" else FACTOR_N
        progress = Checkpoint(path.with_suffix(".checkpoint.json"), {"plan": plan, "mode": name, "first_seed": start, "count": count})
        calibration = spec["calibration"]
        if name != "both":
            calibration = calibrate(walker, calibration["first_seed"], calibration["runs"], progress)
        write_json(path.with_suffix(".thresholds.json"), calibration)
        rows = progress.collect(
            "disturbed",
            range(start, start + count),
            lambda seed, walker=walker, calibration=calibration: trial(walker, seed, plan["strength"], True, calibration, recovery),
        )
        quiet = progress.collect(
            "quiet",
            range(start + 500, start + 500 + QUIET_N),
            lambda seed, walker=walker, calibration=calibration: trial(walker, seed, None, True, calibration, recovery),
        )
        data = {"disturbed": rows, "quiet": quiet}
        records[name] = (data, calibration)
        write_json(path.with_suffix(".json"), data)
        print(robot, name, count, {arm: sum(r[arm]["fall"] for r in rows) for arm in ("carry_on", "gyro", "velocity")}, flush=True)
    return evaluate(plan, records, start)


def run(root: Path, workers: int) -> None:
    """Execute the full sensor-factorial study or verify an already completed `--run-dir`."""
    with one_walker(root):
        if (root / "results.json").exists():
            verify_completed(root)
            return
        collect_study(root, workers)


def collect_study(root: Path, workers: int) -> None:
    """Run feasibility planning followed by holdout collection across robots."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {robot: pool.submit(feasibility, robot, root) for robot in FEASIBILITY}
        plan = freeze_plan(root / "frozen-plan.json", {robot: job.result() for robot, job in jobs.items()})
        for robot, values in plan.items():
            print(robot, "frozen strength", values["strength"], "qualified", values["qualified"], "holdout", values["n"], "required", values["n_for_five_points"], flush=True)
        jobs = {robot: pool.submit(holdout, robot, root, values) for robot, values in plan.items()}
        results = {robot: job.result() for robot, job in jobs.items()}
        write_json(root / "results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--export-trials", type=Path)
    args = parser.parse_args()
    if args.export_trials:
        with one_walker(args.run_dir):
            verify_completed(args.run_dir)
            export_trials(args.run_dir, args.export_trials)
    else:
        run(args.run_dir, args.workers)
