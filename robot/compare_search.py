"""A small, matched-budget G1 search comparison on the fresh validation setup."""

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import betaincinv

from robot.branch import known
from robot.checkpoint import Checkpoint, read_json, write_json
from robot.levers import lever, steps
from robot.locks import one_walker
from robot.practice import pick, tally
from robot.residual import Residual, fisher_fewer
from robot.run import BINS, clock, contact_state, expected_contacts
from robot.self_found import CONTROL, RESPONSES, population, response
from robot.sensors import TriggerWatch
from robot.validation import FRESH_N, HORIZON, QUIET_N, RUN_DIR, ForceEpisode, contact_fit_log, require_run_directory, runtime_signature
from robot.walker import Walker, fallen

SEARCH, CONFIRM, TEST = 96, 48, 36
GENERATION = 32
PRACTICE_SEEDS = (340000, 341000)
TEST_SEED = 342000
METHODS = ("thompson", "static", "contextual")


def roll(
    walker: Walker,
    seed: int,
    strength: float,
    threshold: float,
    expected: np.ndarray,
    select: Callable[[np.ndarray], np.ndarray] | None,
    learned: Callable[[np.ndarray, float], None] | None = None,
) -> tuple[bool, bool]:
    """Run one forced episode until velocity alarm, execute `select`, and report `(fell, alarmed)`."""
    episode = ForceEpisode(walker, seed, strength)
    watch = TriggerWatch(threshold, np.inf, None)
    for index in range(HORIZON):
        row = episode.step()
        if fallen(row["height"], row["tilt"], walker.fall_height):
            return True, False
        if "velocity" not in watch.see(row):
            continue
        felt = row["felt_v"]
        phase = clock(row["phase"])
        mismatch = 1 - expected[int(phase), int(contact_state(row["foot_force"]))]
        x = np.concatenate([
            known(row, walker.cmd, float(mismatch), expected, walker.default),
            felt,
            felt[:2] - watch.felt[index - BINS],
            [watch.velocity[index]],
        ])
        knobs = select(x) if select else None
        recovery = response(knobs) if knobs is not None else lever()
        broke = any(
            fallen(after["height"], after["tilt"], walker.fall_height)
            for after in steps(episode, recovery, felt, walker.cmd, HORIZON - episode.row, observe=False)
        )
        if learned is not None:
            learned(x, float(not broke))
        return bool(broke), True
    return False, False


def practice(
    walker: Walker | None,
    method: str,
    seed: int,
    threshold: float,
    expected: np.ndarray,
    controls: dict[int, tuple[bool, bool]],
    root: Path,
    signature: dict[str, Any],
) -> dict[str, Any]:
    """Run search, confirmation, and holdout evaluation for one `(method, seed)` block."""
    def run(
        trial_seed: int,
        strength: float,
        select: Callable[[np.ndarray], np.ndarray] | None = None,
        learn: Callable[[np.ndarray, float], None] | None = None,
    ) -> tuple[bool, bool]:
        if select is not None:
            assert walker is not None or roll is not None  # walker may be None in unit mocks
            return roll(walker, trial_seed, strength, threshold, expected, select, learn)  # type: ignore[arg-type]
        if trial_seed not in controls:
            controls[trial_seed] = roll(walker, trial_seed, strength, threshold, expected, None)  # type: ignore[arg-type]
        return controls[trial_seed]

    strengths = np.random.default_rng([seed, 3]).uniform(1.5, 2.5, SEARCH + CONFIRM)
    rows = np.empty((SEARCH, 6))
    policy = Residual()
    static, _ = population(rows[:0], seed)
    path = root / f"search-{method}-{seed}"
    plan = {
        "runtime": signature,
        "method": method,
        "seed": seed,
        "threshold": threshold,
        "expected_contact": expected.tolist(),
        "search": SEARCH,
        "confirmation": CONFIRM,
        "test": TEST,
        "test_seed": TEST_SEED,
    }
    checkpoint = Checkpoint(path.with_suffix(".checkpoint.json"), plan)
    static_index = 0

    def ingest(i: int, item: dict[str, Any]) -> None:
        rows[i] = [item["seed"], strengths[i], item["choice"], 0 if item["alarm"] else -1, 0, 0 if item["fell"] else np.nan]

    for i, item in enumerate(checkpoint.rows.get("search", [])):
        ingest(i, item)
        if item["control"]:
            controls[item["seed"]] = (item["fell"], item["alarm"])
        if method == "static" and item["choice"]:
            static_index += 1
        if update := item.get("update"):
            x, sample, mean, reward = update
            policy.update(np.asarray(x), np.asarray(sample), np.asarray(mean), reward)

    def search_episode(i: int) -> dict[str, Any]:
        nonlocal static_index
        trial_seed = seed + i
        rng = np.random.default_rng([trial_seed, 2])
        chosen = 0
        select: Callable[[np.ndarray], np.ndarray] | None = None
        learn: Callable[[np.ndarray, float], None] | None = None
        update: list[Any] | None = None
        if method == "thompson":
            knobs, alive = population(rows[:i], seed, GENERATION, SEARCH)
            arms = np.concatenate([[0], alive])
            tries, up = tally(rows[:i], len(knobs))
            chosen = int(arms[pick(i, tries[arms], up[arms], rng, CONTROL)])
            if chosen:
                def select_thompson(x: np.ndarray, chosen: int = chosen, knobs: np.ndarray = knobs) -> np.ndarray:
                    return knobs[chosen]

                select = select_thompson
        elif i % CONTROL != CONTROL - 1:
            if method == "static":
                chosen = 1 + static_index % RESPONSES
                static_index += 1

                def select_static(x: np.ndarray, chosen: int = chosen) -> np.ndarray:
                    return static[chosen]

                select = select_static
            else:
                drawn: dict[str, np.ndarray] = {}

                def select_contextual(x: np.ndarray, drawn: dict[str, np.ndarray] = drawn, rng: np.random.Generator = rng) -> np.ndarray:
                    knobs, drawn["sample"], drawn["mean"] = policy.sample(x, rng)
                    return knobs

                def learn_contextual(x: np.ndarray, reward: float, drawn: dict[str, np.ndarray] = drawn) -> None:
                    nonlocal update
                    policy.update(x, drawn["sample"], drawn["mean"], reward)
                    update = [x.tolist(), drawn["sample"].tolist(), drawn["mean"].tolist(), reward]

                select, learn = select_contextual, learn_contextual

        fell, alarmed = run(trial_seed, float(strengths[i]), select, learn)
        item: dict[str, Any] = {"seed": trial_seed, "fell": fell, "alarm": alarmed, "control": select is None, "choice": chosen}
        if update is not None:
            item["update"] = update
        ingest(i, item)
        return item

    log = checkpoint.collect("search", range(SEARCH), search_episode)
    finalist: Callable[[np.ndarray], np.ndarray] | None
    if method == "contextual":
        policy.freeze()
        finalist = policy.mean_knobs
    else:
        knobs = population(rows, seed, GENERATION, SEARCH)[0] if method == "thompson" else static
        tries, up = tally(rows, len(knobs))
        confidence = np.where(tries >= 3, betaincinv(1 + up, 1 + tries - up, 0.05), 0)
        confidence[0] = 0
        best = int(np.argmax(confidence))
        finalist = (lambda x, best=best, knobs=knobs: knobs[best]) if best else None
    confirmation = checkpoint.collect(
        "confirmation",
        range(SEARCH, SEARCH + CONFIRM),
        lambda i: list(run(seed + i, float(strengths[i]), finalist if i % 2 == 0 else None)),
    )
    for i, outcome in enumerate(confirmation, SEARCH):
        if i % 2 or finalist is None:
            controls[seed + i] = (bool(outcome[0]), bool(outcome[1]))
    outcomes = [outcome[0] for outcome in confirmation]
    finalist_falls, control_falls = sum(outcomes[::2]), sum(outcomes[1::2])
    n = CONFIRM // 2
    p = fisher_fewer(n - finalist_falls, n, n - control_falls, n)
    adopt = finalist is not None and p < 0.05

    def test_episode(i: int, select: Callable[[np.ndarray], np.ndarray] | None = None) -> list[bool]:
        return list(run(TEST_SEED + i, (1.5, 2.0, 2.5)[i % 3], select))

    control_test = checkpoint.collect("holdout_control", range(TEST), test_episode)
    controls.update((TEST_SEED + i, (bool(outcome[0]), bool(outcome[1]))) for i, outcome in enumerate(control_test))
    candidate_test = (
        checkpoint.collect("holdout_finalist", range(TEST), lambda i: test_episode(i, finalist))
        if finalist is not None
        else None
    )
    holdout = [outcome[0] for outcome in (candidate_test if adopt and candidate_test is not None else control_test)]
    diagnostic_falls = [outcome[0] for outcome in candidate_test] if candidate_test is not None else None
    result = {
        "method": method,
        "first_seed": seed,
        "search_episodes": SEARCH,
        "confirmation_episodes": CONFIRM,
        "test_episodes": TEST,
        "search_falls": sum(row["fell"] for row in log),
        "confirmation_falls": sum(outcomes),
        "total_practice_falls": sum(row["fell"] for row in log) + sum(outcomes),
        "finalist_confirmation_falls": finalist_falls,
        "carry_on_confirmation_falls": control_falls,
        "confirmation_p": p,
        "adopted": adopt,
        "held_out_falls": sum(holdout),
        "finalist_held_out_falls": sum(diagnostic_falls) if diagnostic_falls is not None else None,
    }
    write_json(
        path.with_suffix(".json"),
        {
            "search": log,
            "confirmation_falls_in_order": outcomes,
            "test_falls_in_seed_order": holdout,
            "finalist_test_falls_in_seed_order": diagnostic_falls,
        },
    )
    return result


def practice_block(
    seed: int,
    threshold: float,
    contact: dict[str, Any],
    expected: np.ndarray,
    root: Path,
    signature: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run all three search methods sequentially on one paired seed block."""
    walker = Walker("g1", noise=1)
    walker.estimate_contact(contact["indices"], contact["thresholds"])
    controls: dict[int, tuple[bool, bool]] = {}
    results = []
    for method in METHODS:
        result = practice(walker, method, seed, threshold, expected, controls, root, signature)
        results.append(result)
        print(result, flush=True)
    return results


def main(workers: int, root: Path, validation_path: Path) -> None:
    """Validate upstream fresh study outputs and execute matched-budget search comparison."""
    fresh = read_json(validation_path)
    for robot in ("g1", "h1"):
        both = fresh.get(robot, {}).get("both", {})
        if both.get("disturbed", {}).get("runs") != FRESH_N or both.get("quiet", {}).get("runs") != QUIET_N:
            raise ValueError(f"Complete the {robot.upper()} intervention study before comparing search methods")
    spec = fresh["g1"]["both"]
    threshold = spec["calibration"]["velocity"]
    contact = spec["contact_fit"]
    log = contact_fit_log("g1")
    torque = np.abs(log["torque"][..., contact["indices"]])
    log["foot_force"] = np.where(torque >= contact["thresholds"], torque, 0)
    expected = expected_contacts(log)
    signature = runtime_signature("g1", Path(__file__), validation_path) | {"contact_fit": contact}
    output: list[dict[str, Any]] = []

    def save(block: list[dict[str, Any]]) -> None:
        output.extend(block)
        if len(output) == len(PRACTICE_SEEDS) * len(METHODS):
            write_json(root / "search-comparison.json", output)

    if workers == 1:
        for seed in PRACTICE_SEEDS:
            save(practice_block(seed, threshold, contact, expected, root, signature))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(practice_block, seed, threshold, contact, expected, root, signature) for seed in PRACTICE_SEEDS]
            for future in futures:
                save(future.result())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--validation", type=Path)
    args = parser.parse_args()
    require_run_directory(args.run_dir)
    with one_walker(args.run_dir):
        main(args.workers, args.run_dir, args.validation or args.run_dir / "validation-fresh.json")
