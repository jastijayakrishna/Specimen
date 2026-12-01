"""G1 pilot: does recovery practice at one speed buy fewer tries at another?"""

import argparse
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from time import process_time
from typing import Any

import numpy as np

from robot.checkpoint import Checkpoint, read_json, write_json
from robot.decide import LEVERS
from robot.levers import branch
from robot.locks import one_walker
from robot.paths import RESULTS
from robot.practice import pick
from robot.sensor_factorial import freeze_plan
from robot.sensors import TriggerWatch, rollout_baseline
from robot.sideways import CANDIDATES
from robot.validation import HORIZON, RAW, build_episode, recovery_outcome, require_run_directory, runtime_signature, walk_baseline
from robot.walker import Walker

SOURCE, TARGET = 0.4, 0.8
MENU = {
    "carry_on": LEVERS["carry_on"],
    "quick": LEVERS["with_it_quick"],
    "stiff": LEVERS["with_it_half_stiff"],
    "quicker": CANDIDATES["quicker"],
}
NAMES = tuple(MENU)
CHECKS = (0, 5, 10, 20)
BLOCKS, SOURCE_N, TEST_N, QUIET_N = 4, 32, 96, 32
ARCHIVE = RESULTS / "validation-fresh.json"


def push(
    walker: Walker,
    seed: int,
    speed: float,
    strength: float,
    threshold: float,
    choices: Iterable[str],
    *,
    menu: Mapping[str, Any] = MENU,
) -> dict[str, Any]:
    """Only requested actions are tried. Paired evaluation branches share the alarm and noise."""
    start = process_time()
    run = build_episode(walker, seed, strength, True, forward_speed=speed)
    watch = TriggerWatch(np.inf, threshold, None)
    choice_tuple = tuple(choices)
    caught, fall_index, fall_row, _, last_row = rollout_baseline(run, watch, HORIZON, stop_on_triggers=1)
    did_fall = fall_index is not None
    terminal: dict[str, dict[str, Any]] = {}
    alarm: int | None = None
    gait_phase: float | None = None

    if did_fall:
        assert fall_index is not None and fall_row is not None
        for name in choice_tuple:
            terminal[name] = {"row": fall_index, "height_m": float(fall_row["height"]), "tilt_rad": float(fall_row["tilt"])}
        falls = dict.fromkeys(choice_tuple, True)
    elif "gyro" in caught:
        _, felt, alarm = caught["gyro"]
        assert last_row is not None
        gait_phase = float(last_row["phase"])

        def crossing(i: int, reading: dict[str, Any]) -> None:
            terminal[choice_tuple[i]] = {"row": run.row - 1, "height_m": float(reading["height"]), "tilt_rad": float(reading["tilt"])}

        times = branch(run, [menu[name] for name in choice_tuple], felt, HORIZON - run.row, on_fall=crossing)
        falls = dict(zip(choice_tuple, np.isfinite(times).tolist(), strict=True))
    else:
        falls = dict.fromkeys(choice_tuple, False)

    return {
        "seed": seed,
        "onset": run.at,
        "alarm": alarm,
        "falls": falls,
        "force_angle_deg": float(np.degrees(run.angle)),
        "terminal": terminal,
        "gait_phase_at_alarm": gait_phase,
        "cpu_s": process_time() - start,
    }


def choose_force(walker: Walker, threshold: float, progress: Checkpoint) -> float:
    """Pick the first candidate impulse producing 3–9 carry-on falls with >=1 recoverable fall at both speeds."""
    for strength in (1.25, 1.35, 1.15, 1.45, 1.05, 1.55):
        qualifies = []
        for speed in (SOURCE, TARGET):
            rows = progress.collect(
                f"screen-{speed}-{strength}",
                range(400000, 400012),
                lambda seed, speed=speed, strength=strength: push(walker, seed, speed, strength, threshold, NAMES),
            )
            carry = sum(row["falls"]["carry_on"] for row in rows)
            saved = sum(row["falls"]["carry_on"] and not all(row["falls"].values()) for row in rows)
            qualifies.append(3 <= carry <= 9 and saved >= 1)
        if all(qualifies):
            return strength
    raise ValueError("No common force qualified at both speeds. Holdout was not opened.")


def counts(history: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Count alarmed tries and upright outcomes per menu action in `history`."""
    tries = np.zeros(len(NAMES), dtype=int)
    upright = tries.copy()
    for row in history:
        if row["alarm"] is not None:
            (name, fall), = row["falls"].items()
            arm = NAMES.index(name)
            tries[arm] += 1
            upright[arm] += int(not fall)
    return tries, upright


def best(history: list[dict[str, Any]]) -> str:
    """Return the action with highest Beta(1 + upright, 1 + falls) posterior mean."""
    tries, upright = counts(history)
    return NAMES[int(np.argmax((1 + upright) / (2 + tries)))]


def practice(
    progress: Checkpoint,
    label: str,
    first: int,
    n: int,
    prior: list[dict[str, Any]],
    simulate: Callable[[int, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run Thompson-sampled practice from `prior`, resuming cleanly from `progress`."""
    # The saved trials are the learner's memory, including exactly which action it tried.
    history = list(prior) + progress.rows.get(label, [])

    def record(seed: int) -> dict[str, Any]:
        tries, upright = counts(history)
        arm = pick(seed - first, tries, upright, np.random.default_rng([seed, 2]))
        row = simulate(seed, NAMES[arm])
        history.append(row)
        return row

    return progress.collect(label, range(first, first + n), record)


def train(walker: Walker | None, threshold: float, strength: float, progress: Checkpoint) -> list[dict[str, list[str]]]:
    """Train four matched blocks of reuse, memory, and fresh learners across speed transfer."""
    policies = []
    for block in range(BLOCKS):
        first = 401000 + 1000 * block

        def source_case(seed: int, name: str) -> dict[str, Any]:
            return push(walker, seed, SOURCE, strength, threshold, [name])  # type: ignore[arg-type]

        prior_cases: dict[int, dict[str, Any]] = {}

        def target_case(seed: int, name: str, prior_cases: dict[int, dict[str, Any]] = prior_cases) -> dict[str, Any]:
            previous = prior_cases.get(seed)
            if previous is not None and name in previous["falls"]:
                return previous | {"cpu_s": 0.0, "shared_cpu_s": previous["cpu_s"]}
            return push(walker, seed, TARGET, strength, threshold, [name])  # type: ignore[arg-type]

        source = practice(progress, f"source-{block}", first, SOURCE_N, [], source_case)
        by_method: dict[str, list[str]] = {"reuse": [best(source)] * len(CHECKS)}
        for method, prior in (("memory", source), ("fresh", [])):
            target = practice(progress, f"{method}-{block}", first + 100, max(CHECKS), prior, target_case)
            if method == "memory":
                prior_cases.clear()
                prior_cases.update({row["seed"]: row for row in target})
            by_method[method] = [best(prior + target[:n]) for n in CHECKS]
        policies.append(by_method)
    return policies


def summarize(
    policies: list[dict[str, list[str]]],
    rows: list[dict[str, Any]],
    quiet: list[dict[str, Any]],
    history: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Summarize checkpoint fall counts, practice costs, quiet harms, and pilot pass rule."""
    blocks = []
    for i, methods in enumerate(policies):
        result = {}
        for method, choices in methods.items():
            practice_rows = [] if method == "reuse" else history[f"{method}-{i}"]
            curve = []
            for n, name in zip(CHECKS, choices, strict=True):
                outcomes = [row["falls"][name] for row in rows]
                baseline = [row["falls"]["carry_on"] for row in rows]
                quiet_rows = [row[name] for row in quiet]
                costs = [
                    r["tracking_cost_m_s"]
                    for r, q in zip(quiet_rows, quiet, strict=True)
                    if not q["carry_on"]["fall"] and not r["fall"] and r["tracking_cost_m_s"] is not None
                ]
                curve.append({
                    "tries": n,
                    "response": name,
                    "test_falls": sum(outcomes),
                    "prevented": sum(b and not a for a, b in zip(outcomes, baseline, strict=True)),
                    "caused": sum(a and not b for a, b in zip(outcomes, baseline, strict=True)),
                    "practice_falls": sum(next(iter(r["falls"].values())) for r in practice_rows[:n]),
                    "practice_cpu_s": sum(r["cpu_s"] for r in practice_rows[:n]),
                    "quiet_caused": sum(r["fall"] and not q["carry_on"]["fall"] for r, q in zip(quiet_rows, quiet, strict=True)),
                    "quiet_tracking_cost_m_s": float(np.mean(costs)) if costs else None,
                })
            result[method] = curve
        blocks.append(result)
    gains = [b["fresh"][1]["test_falls"] - b["memory"][1]["test_falls"] for b in blocks]
    return {
        "blocks": blocks,
        "gain_at_five_per_100": 100 * float(np.mean(gains)) / len(rows),
        "passes_pilot_rule": bool(
            np.mean(gains) / len(rows) >= 0.05
            and sum(g > 0 for g in gains) >= 3
            and all(b["memory"][1]["quiet_caused"] == 0 for b in blocks)
        ),
    }


def quiet_case(walker: Walker, seed: int, threshold: float, menu: Mapping[str, Any] = MENU) -> dict[str, Any]:
    """Evaluate all menu actions on one quiet episode sharing a single baseline rollout."""
    start = process_time()
    run = build_episode(walker, seed, None, True, forward_speed=TARGET)
    command = walker.cmd.copy()
    _, saved, fall, error = walk_baseline(run, np.inf, threshold, track=True)
    entry: dict[str, Any] = {
        "seed": seed,
        "carry_on": {"fall": fall is not None, "fall_row": fall, "alarm": None, "tracking_cost_m_s": None if fall is not None else 0.0},
    }
    for name, move in menu.items():
        if name != "carry_on":
            entry[name] = recovery_outcome(run, saved.get("gyro"), move, command, fall, error)
    return entry | {"cpu_s": process_time() - start}


def run(root: Path) -> None:
    """Execute the full G1 speed-transfer study under `root`."""
    spec = read_json(ARCHIVE)["g1"]["both"]
    threshold = spec["calibration"]["gyro"]
    here = Path(__file__).parent
    signature = runtime_signature("g1", *sorted(here.rglob("*.py")), ARCHIVE)
    plan = {
        "runtime": signature,
        "speeds": [SOURCE, TARGET],
        "gyro": threshold,
        "contact": spec["contact_fit"],
        "menu": NAMES,
        "checkpoints": CHECKS,
        "blocks": BLOCKS,
        "source_n": SOURCE_N,
        "test_n": TEST_N,
        "quiet_n": QUIET_N,
    }
    progress = Checkpoint(root / "trials.json", plan)
    walker = Walker("g1", noise=1)
    walker.estimate_contact(plan["contact"]["indices"], plan["contact"]["thresholds"])
    strength = choose_force(walker, threshold, progress)
    print("Qualified force", strength, flush=True)
    policies = train(walker, threshold, strength, progress)
    freeze_plan(root / "frozen.json", plan | {"force": strength, "policies": policies})
    print("All policies frozen. Starting paired evaluation.", flush=True)
    rows = progress.collect("holdout", range(410000, 410000 + TEST_N), lambda seed: push(walker, seed, TARGET, strength, threshold, NAMES))
    quiet = progress.collect("quiet", range(411000, 411000 + QUIET_N), lambda seed: quiet_case(walker, seed, threshold))
    result = summarize(policies, rows, quiet, progress.rows)
    write_json(root / "result.json", result)
    print("Gain per 100 at five tries:", result["gain_at_five_per_100"], "passed:", result["passes_pilot_rule"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RAW / "speed-transfer-audited")
    root = parser.parse_args().run_dir
    require_run_directory(root)
    with one_walker(root):
        run(root)
