"""Replay failed practice attempts and test two fixed changes on new G1 cases."""

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import betaincinv
from scipy.stats import binomtest

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.levers import branch
from robot.locks import one_walker
from robot.paths import RESULTS
from robot.sensor_factorial import freeze_plan
from robot.speed_transfer import MENU, NAMES, SOURCE, TARGET, best, counts, practice, push, quiet_case
from robot.validation import HORIZON, build_episode, runtime_signature, stage_i_response
from robot.walker import CTRL_HZ, FALL_HEIGHT, FALL_TILT, Walker

PILOT = RESULTS / "speed-transfer.json"


def early(walker: Walker, seed: int, force: float) -> dict[str, Any]:
    """Branch all menu actions immediately on the first force-onset step."""
    run = build_episode(walker, seed, force, True, forward_speed=TARGET)
    row: dict[str, Any] = {}
    for _ in range(run.at + 1):
        row = run.step()
    times = branch(run, MENU.values(), row["felt_v"], HORIZON - run.row)
    return {"seed": seed, "start_row": run.at, "falls": dict(zip(NAMES, np.isfinite(times).tolist(), strict=True))}


def phase_speed(phase: str) -> float:
    """Return commanded forward speed (m/s) for a speed-transfer cohort name."""
    return SOURCE if phase.startswith("source-") else TARGET


def study(root: Path) -> dict[str, Any]:
    """Run failed-practice counterfactual replays, onset diagnostics, and fresh follow-up tests."""
    old = read_json(PILOT)
    plan, rows = old["plan"], old["trials"]
    force, gyro = plan["force"], plan["gyro"]
    menu = MENU | {"stage_i": stage_i_response("g1")}
    walker = Walker("g1", noise=1)
    walker.estimate_contact(plan["contact"]["indices"], plan["contact"]["thresholds"])
    robot_dir = Path(__file__).resolve().parents[1] / "robot"
    signature = runtime_signature("g1", PILOT, Path(__file__), *sorted(robot_dir.rglob("*.py")))
    progress = Checkpoint(root / "audit.json", signature)
    failed = sorted({
        (phase_speed(phase), r["seed"])
        for phase, cohort in rows.items()
        if phase.startswith(("memory-", "fresh-", "source-"))
        for r in cohort
        if any(r["falls"].values())
    })
    progress.collect("practice_alternatives", failed, lambda case: push(walker, case[1], case[0], force, gyro, NAMES))
    hard = [r["seed"] for r in rows["holdout"] if all(r["falls"].values())]
    progress.collect("early", hard, lambda seed: early(walker, seed, force))
    policies = []
    for block in range(4):
        train = practice(
            progress,
            f"new-practice-{block}",
            422000 + block * 1000,
            20,
            [],
            lambda seed, name: push(walker, seed, TARGET, force, gyro, [name]),
        )
        choices = []
        for n in (5, 10, 20):
            tries, up = counts(train[:n])
            lower = betaincinv(1 + up, 1 + tries - up, 0.1)
            choices.append({"mean": best(train[:n]), "lower": NAMES[int(np.argmax(lower))]})
        policies.append(choices)
    freeze_plan(root / "choices.json", {"runtime": signature, "policies": policies})
    test = progress.collect("test", range(420000, 420096), lambda seed: push(walker, seed, TARGET, force, gyro, menu, menu=menu))
    quiet = progress.collect("quiet", range(421000, 421032), lambda seed: quiet_case(walker, seed, gyro, menu))

    def comparison(a: str, b: str) -> dict[str, Any]:
        prev = sum(r["falls"][b] and not r["falls"][a] for r in test)
        harm = sum(r["falls"][a] and not r["falls"][b] for r in test)
        return {"prevented": prev, "caused": harm, "net": prev - harm, "paired_p": binomtest(harm, harm + prev).pvalue if harm + prev else 1.0}

    physical = comparison("stage_i", "quicker")
    costs = [r["stage_i"]["tracking_cost_m_s"] for r in quiet if not r["carry_on"]["fall"] and not r["stage_i"]["fall"]]
    quiet_harm = {name: sum(r[name]["fall"] and not r["carry_on"]["fall"] for r in quiet) for name in menu}
    contrasts = [[comparison(pair["lower"], pair["mean"]) for pair in block] for block in policies]
    gains = [block[-1]["net"] for block in contrasts]
    result = {
        "test_falls": {name: sum(r["falls"][name] for r in test) for name in menu},
        "physical": physical,
        "quiet_harm": quiet_harm,
        "quiet_tracking_cost": float(np.mean(costs)) if costs else None,
        "recommend_response": bool(
            physical["net"] / len(test) >= 0.05
            and physical["paired_p"] < 0.05
            and quiet_harm["stage_i"] == 0
            and costs
            and np.mean(costs) <= 0.05
        ),
        "selectors": contrasts,
        "policies": policies,
        "recommend_selector": bool(
            np.mean(gains) / len(test) >= 0.05
            and sum(g > 0 for g in gains) >= 3
            and all(quiet_harm[b[-1]["lower"]] == 0 for b in policies)
        ),
    }
    write_json(root / "decision.json", result)
    return result


def export(root: Path, rerun: Path, destination: Path) -> None:
    """Verify rerun parity against `speed-transfer.json` and export the 194-row failure ledger."""
    old = read_json(PILOT)["trials"]
    runs = read_json(rerun / "trials.json")["rows"]
    extra = read_json(root / "audit.json")["rows"]
    alts = {r["seed"]: r for r in extra["practice_alternatives"]}
    onset = {r["seed"]: r for r in extra["early"]}
    header = (
        "phase",
        "seed",
        "action",
        "force_deg_world",
        "onset_row",
        "alarm_row",
        "fall_row",
        "gait_phase_at_alarm",
        "height_m",
        "tilt_rad",
        "fall_criterion",
        "seconds_after_alarm",
        "surviving_actions",
        "same_action_survived_at_force_onset",
    )
    entries = []
    if old.keys() != runs.keys():
        raise ValueError("Unexpected run phases")
    for phase, records in old.items():
        for previous, r in zip(records, runs[phase], strict=True):
            for key in previous.keys() - {"cpu_s"}:
                if previous[key] != r[key]:
                    raise ValueError(f"Pilot replay mismatch at {phase}/{previous['seed']}/{key}")
            if phase == "quiet":
                if any(r[k]["fall"] for k in NAMES):
                    raise ValueError("Published quiet cohort has changed")
                continue
            for name, fell in r["falls"].items():
                if not fell:
                    continue
                alt = r if len(r["falls"]) == len(NAMES) else alts[r["seed"]]
                if alt["alarm"] != r["alarm"] or alt["terminal"][name] != r["terminal"][name]:
                    raise ValueError(f"Failed to reproduce the same fall in {phase}: {r['seed']} {name}")
                terminal = r["terminal"][name]
                criterion = "+".join(
                    k
                    for k, crossed in (("height", terminal["height_m"] < FALL_HEIGHT), ("tilt", terminal["tilt_rad"] > FALL_TILT))
                    if crossed
                )
                if not criterion:
                    raise ValueError("Fall without a threshold crossing")
                earlier = onset.get(r["seed"]) if phase == "holdout" else None
                entries.append((
                    phase,
                    r["seed"],
                    name,
                    r["force_angle_deg"],
                    r["onset"],
                    r["alarm"],
                    terminal["row"],
                    r["gait_phase_at_alarm"],
                    terminal["height_m"],
                    terminal["tilt_rad"],
                    criterion,
                    (terminal["row"] - r["alarm"]) / CTRL_HZ if r["alarm"] is not None else None,
                    " ".join(k for k, v in alt["falls"].items() if not v) or "none",
                    None if earlier is None else not earlier["falls"][name],
                ))
    with destination.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(entries)
    print("Verified all original outcomes;", len(entries), "failed attempts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--export-from-rerun", type=Path)
    args = parser.parse_args()
    with one_walker(args.run_dir):
        if args.export_from_rerun:
            export(args.run_dir, args.export_from_rerun, RESULTS / "speed-transfer-failures.csv")
        else:
            print(study(args.run_dir))
