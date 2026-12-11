"""Fixed-response intervention study. Run from the checkout root with -I or -m robot.validation."""

import argparse
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from robot import h1
from robot.checkpoint import Checkpoint, digest, read_json, write_json
from robot.learn import compare
from robot.levers import steps
from robot.locks import one_walker
from robot.paths import DATA, GYM, RESULTS
from robot.run import FIT
from robot.run import path as stage_i_log_path
from robot.self_found import KNOBS, response
from robot.self_found import OUT as STAGE_I
from robot.sensors import TriggerWatch, fit_contact, rollout_baseline, threshold_matching
from robot.support.score import held_score
from robot.walker import CTRL_HZ, SECONDS, Episode, Walker, config, episode, fallen

RAW = DATA / "validation"
RUN_DIR = RAW / "current"
HORIZON = SECONDS * CTRL_HZ
FORCE_ROWS = CTRL_HZ // 5
ARMS = ("carry_on", "gyro", "velocity")
MODES = (("exact", False, 0), ("contact", True, 0), ("noise", False, 1), ("both", True, 1))
SEVERITIES = {"g1": (1.5, 2, 2.5), "h1": (1, 1.5, 2)}
MIN_GAIN, MAX_TRACKING_COST = 5, 0.05
PILOT_N, FRESH_N, QUIET_N = 12, 60, 40
SCREEN_STRENGTHS = (0.5, 0.75, 1, 1.25, 1.5, 1.75)
SCREEN_N = 8


class ForceEpisode(Episode):
    """Apply a 200 ms horizontal pelvis force with the prescribed impulse per kg."""

    def __init__(self, walker: Walker, seed: int, strength: float) -> None:
        super().__init__(walker, seed, "force", strength)
        total_mass = walker.model.body_subtreemass[0]
        self.force = total_mass * strength * CTRL_HZ / FORCE_ROWS * np.array([np.cos(self.angle), np.sin(self.angle)])

    def step(self, *, observe: bool = True) -> dict[str, Any]:
        """Advance one control step while applying the 200 ms horizontal impulse."""
        active = 0 <= self.row - self.at < FORCE_ROWS
        force = self.walker.data.xfrc_applied[1, :2]
        force[:] = self.force if active else 0
        try:
            return super().step(observe=observe)
        finally:
            force[:] = 0


def build_episode(
    walker: Walker,
    seed: int,
    strength: float | None,
    use_force: bool,
    *,
    forward_speed: float | None = None,
) -> Episode:
    """Create a push, force, or quiet Episode, optionally overriding forward walking speed."""
    if strength is not None and use_force:
        run: Episode = ForceEpisode(walker, seed, strength)
    else:
        run = Episode(walker, seed, "push" if strength is not None else None, strength)
    if forward_speed is not None:
        walker.cmd = np.array([forward_speed, 0, 0], dtype=np.float32)
    return run


def tracking_error(walker: Walker, command: np.ndarray) -> float:
    """Compute instantaneous horizontal body-frame velocity tracking error (m/s)."""
    base_velocity = walker.data.xmat[1].reshape(3, 3).T @ walker.data.qvel[:3]
    return float(np.linalg.norm(base_velocity[:2] - command[:2]))


def walk_baseline(
    run: Episode,
    velocity: float,
    gyro: float,
    *,
    track: bool = False,
) -> tuple[TriggerWatch, dict[str, tuple[tuple[Any, ...], np.ndarray, int]], int | None, list[float]]:
    """Roll out an episode with `TriggerWatch`, saving snapshots at first velocity and gyro alarms."""
    watch = TriggerWatch(velocity, gyro, None)
    command = run.walker.cmd.copy()
    track_fn = (lambda: tracking_error(run.walker, command)) if track else None
    saved, fall, _, error, _ = rollout_baseline(run, watch, HORIZON, track_fn=track_fn, observe_until=2)
    return watch, saved, fall, error


def calibration_scores(walker: Walker, seed: int) -> list[float]:
    """Return per-episode peak held velocity and gyro scores for a quiet calibration seed."""
    watch, _, _, _ = walk_baseline(Episode(walker, seed), np.inf, np.inf)
    peaks = [float(held_score(values).max(initial=-np.inf)) for values in (watch.velocity, watch.tilt)]
    if not all(np.isfinite(peaks)):
        raise ValueError(f"Quiet calibration seed {seed} did not produce finite alarm scores")
    return peaks


def calibrate(walker: Walker, first_seed: int, count: int, checkpoint: Checkpoint | None = None) -> dict[str, Any]:
    """Calibrate velocity and gyro thresholds on `count` quiet episodes targeting 5% false alarms."""
    seeds = range(first_seed, first_seed + count)

    def score_seed(seed: int) -> list[float]:
        return calibration_scores(walker, seed)

    rows = checkpoint.collect("calibration", seeds, score_seed) if checkpoint else [score_seed(seed) for seed in seeds]
    selected = [threshold_matching(list(column), count // 20) for column in zip(*rows, strict=True)]
    return {
        "velocity": selected[0][0],
        "gyro": selected[1][0],
        "velocity_hits": selected[0][1],
        "gyro_hits": selected[1][1],
        "runs": count,
        "first_seed": first_seed,
    }


def recovery_outcome(
    run: Episode,
    snapshot: tuple[tuple[Any, ...], np.ndarray, int] | None,
    recovery: tuple[Any, ...],
    command: np.ndarray,
    fall: int | None,
    base_error: list[float],
) -> dict[str, Any]:
    """A response on the original episode clock; a missed alarm follows the baseline."""
    if snapshot is None:
        return {"fall": fall is not None, "fall_row": fall, "alarm": None, "tracking_cost_m_s": 0.0}
    state, felt, alarm = snapshot
    run.load(state)
    error = base_error[:alarm + 1]
    branch_fall = None
    for index, row in enumerate(steps(run, recovery, felt, command, HORIZON - run.row, observe=False), start=run.row):
        if base_error:
            error.append(tracking_error(run.walker, command))
        if fallen(row["height"], row["tilt"], run.walker.fall_height):
            branch_fall = index
            break
    cost = None
    if base_error and branch_fall is None and fall is None:
        cost = float(np.mean(np.asarray(error[CTRL_HZ * 2:]) - base_error[CTRL_HZ * 2:]))
    return {"fall": branch_fall is not None, "fall_row": branch_fall, "alarm": alarm, "tracking_cost_m_s": cost}


def trial(
    walker: Walker,
    seed: int,
    strength: float | None,
    use_force: bool,
    thresholds: dict[str, float],
    recovery: tuple[Any, ...],
    *,
    forward_speed: float | None = None,
) -> dict[str, Any]:
    """Run one paired episode comparing carry_on, gyro-triggered, and velocity-triggered recovery."""
    run = build_episode(walker, seed, strength, use_force, forward_speed=forward_speed)
    command = walker.cmd.copy()
    quiet = strength is None
    _, saved, fall, base_error = walk_baseline(run, thresholds["velocity"], thresholds["gyro"], track=quiet)
    carry_fall = fall is not None
    result: dict[str, Any] = {
        "seed": seed,
        "strength": strength,
        "onset": run.at if strength is not None else None,
        "carry_on": {"fall": carry_fall, "fall_row": fall},
    }
    outcomes_at_alarm: dict[int | None, dict[str, Any]] = {}
    for arm in ARMS[1:]:
        snapshot = saved.get(arm)
        alarm = None if snapshot is None else snapshot[2]
        if alarm not in outcomes_at_alarm:
            outcomes_at_alarm[alarm] = recovery_outcome(run, snapshot, recovery, command, fall, base_error)
        result[arm] = outcomes_at_alarm[alarm].copy()
    return result


def summary(rows: list[dict[str, Any]], quiet: bool = False) -> dict[str, Any]:
    """Aggregate fall counts, miss rates, paired comparisons, and quiet tracking costs."""
    if not rows or len({row["seed"] for row in rows}) != len(rows):
        raise ValueError("Trial summary requires a nonempty cohort of distinct seeds")
    for row in rows:
        for arm in ARMS:
            outcome = row[arm]
            fall = outcome["fall"]
            if not isinstance(fall, (bool, np.bool_)) or fall != (outcome["fall_row"] is not None):
                raise ValueError(f"Invalid {arm} fall record for seed {row['seed']}")
    rng = np.random.default_rng(993)
    falls = {arm: np.array([row[arm]["fall"] for row in rows], dtype=bool) for arm in ARMS}
    out: dict[str, Any] = {"runs": len(rows)}
    for arm in ARMS:
        hit = falls[arm]
        cell: dict[str, Any] = {"falls": int(hit.sum()), "falls_per_100": 100 * float(hit.mean())}
        if arm != "carry_on":
            alarms = [row[arm]["alarm"] for row in rows]
            cell.update(
                alarms=sum(value is not None for value in alarms),
                misses=sum(value is None for value in alarms),
                falls_on_misses=sum(value is None and bool(fell) for value, fell in zip(alarms, hit, strict=True)),
                against_carry_on=compare(hit, falls["carry_on"], rng),
            )
            if quiet:
                costs = [
                    row[arm]["tracking_cost_m_s"]
                    for row in rows
                    if not row["carry_on"]["fall"] and row[arm]["tracking_cost_m_s"] is not None
                ]
                fired_costs = [
                    row[arm]["tracking_cost_m_s"]
                    for row in rows
                    if row[arm]["alarm"] is not None and row[arm]["tracking_cost_m_s"] is not None
                ]
                cell["tracking_cost_m_s"] = float(np.mean(costs)) if costs else None
                cell["tracking_cost_pairs"] = len(costs)
                cell["tracking_cost_when_fired_m_s"] = float(np.mean(fired_costs)) if fired_costs else None
            else:
                cell["pre_disturbance_alarms"] = sum(value is not None and value < row["onset"] for value, row in zip(alarms, rows, strict=True))
                cell["without_post_onset_alarm"] = cell["misses"] + cell["pre_disturbance_alarms"]
        out[arm] = cell
    out["velocity_against_gyro"] = compare(falls["velocity"], falls["gyro"], rng)
    return out


def stage_i_response(robot: str) -> tuple[Any, ...]:
    """Return the frozen `self_found_0` recovery lever for `robot`."""
    knobs = read_json(STAGE_I)[robot]["practices"]["self_found_0"]["knobs"]
    return response([knobs[name] for name in KNOBS])


def contact_fit_log(robot: str) -> dict[str, np.ndarray]:
    """Use the first 50 Stage I quiet episodes or rebuild them from their seeds."""
    source = stage_i_log_path(None, None) if robot == "g1" else h1.DATA / "normal.npz"
    keys = ("foot_force", "torque", "phase")
    if source.is_file():
        with np.load(source) as log:
            return {key: log[key][:FIT].copy() for key in keys}
    walker = Walker(robot)
    rows = [episode(walker, seed) for seed in range(FIT)]
    return {key: np.array([row[key] for row in rows]) for key in keys}


def runtime_signature(robot: str, *sources: Path) -> dict[str, Any]:
    """Hash source files, assets, and package versions for deterministic checkpoint provenance."""
    here = Path(__file__).parent
    files = [here / name for name in ("walker.py", "levers.py", "claim.py", "sensors.py", "locks.py", "run.py", "validation.py")]
    files.extend((
        STAGE_I,
        GYM / f"deploy/pre_train/{robot}/motion.pt",
        GYM / f"deploy/deploy_mujoco/configs/{robot}.yaml",
        Path(config(robot)["xml_path"].format(LEGGED_GYM_ROOT_DIR=GYM)),
        *sources,
    ))
    return {
        "inputs_sha256": digest(files),
        "versions": {name: version(name) for name in ("mujoco", "torch", "numpy", "scipy")},
    }


def require_run_directory(root: Path) -> None:
    """Guard archived `data/humanoid/validation/` and `results/` against overwriting."""
    if root.resolve() in (RAW.resolve(), RESULTS.resolve()):
        raise ValueError("Choose a run subdirectory so the archived results stay intact.")


def run_study(phase: str, root: Path) -> None:
    """Run either the 4-cell pilot or the fresh finite-duration validation study."""
    pilot = phase == "pilot"
    outputs: dict[str, Any] = {}
    for robot_index, (robot, severities) in enumerate(SEVERITIES.items()):
        outputs[robot] = {}
        contact_log = None
        signature = runtime_signature(robot)
        for name, estimated, noise in MODES if pilot else MODES[-1:]:
            walker = Walker(robot, noise=noise)
            if estimated and contact_log is None:
                contact_log = contact_fit_log(robot)
            contact = fit_contact(walker.model, contact_log, FIT) if estimated and contact_log is not None else None
            if contact:
                walker.estimate_contact(contact["indices"], contact["thresholds"])
            base = (310_000 if pilot else 330_000) + 1000 * robot_index
            n_calibration = 20 if pilot else 60
            first = (90_000 if robot == "g1" else 130_000) if pilot else base + 200
            seeds = [
                (first + (200 if pilot else FRESH_N // 3) * i + j, strength)
                for i, strength in enumerate(severities)
                for j in range((PILOT_N if pilot else FRESH_N) // 3)
            ]
            recovery = stage_i_response(robot)
            quiet_seeds = [] if pilot else list(range(base + 100, base + 100 + QUIET_N))
            plan = {
                "runtime": signature,
                "phase": phase,
                "contact_fit": contact,
                "noise": noise,
                "response": "Stage I self_found_0",
                "episodes": seeds,
                "quiet_seeds": quiet_seeds,
                "calibration_first_seed": base,
                "calibration_runs": n_calibration,
            }
            path = root / f"{phase}-{robot}-{name}"
            checkpoint = Checkpoint(path.with_suffix(".checkpoint.json"), plan)
            threshold = calibrate(walker, base, n_calibration, checkpoint)
            write_json(path.with_suffix(".plan.json"), plan | {"thresholds": threshold})
            rows = checkpoint.collect(
                "disturbed",
                seeds,
                lambda case, walker=walker, threshold=threshold, recovery=recovery: trial(walker, case[0], case[1], not pilot, threshold, recovery),
            )
            part: dict[str, Any] = {"contact_fit": contact, "noise": noise, "calibration": threshold, "disturbed": summary(rows)}
            raw: dict[str, Any] = {"disturbed": rows}
            if not pilot:
                quiet_rows = checkpoint.collect(
                    "quiet",
                    quiet_seeds,
                    lambda seed, walker=walker, threshold=threshold, recovery=recovery: trial(walker, seed, None, True, threshold, recovery),
                )
                part["quiet"] = summary(quiet_rows, quiet=True)
                raw["quiet"] = quiet_rows
                gain = part["disturbed"]["velocity_against_gyro"]
                cost = part["quiet"]["velocity"]["tracking_cost_m_s"]
                part["meets_rule"] = bool(
                    -100 * gain["difference_in_fall_rate"] >= MIN_GAIN
                    and gain["ci95"][1] < 0
                    and part["quiet"]["velocity"]["against_carry_on"]["falls_caused"] == 0
                    and cost is not None
                    and cost <= MAX_TRACKING_COST
                )
            outputs[robot][name] = part
            write_json(path.with_suffix(".json"), raw)
            print(phase, robot, name, {arm: part["disturbed"][arm]["falls"] for arm in ARMS}, flush=True)
    write_json(root / f"validation-{phase}.json", outputs)


def screen(root: Path) -> None:
    """Find non-saturated disturbance levels on independent pilot seeds."""
    output: dict[str, Any] = {}
    for robot_index, robot in enumerate(SEVERITIES):
        walker = Walker(robot, noise=1)
        cases = [(350000 + 1000 * robot_index + i * SCREEN_N + j, strength) for i, strength in enumerate(SCREEN_STRENGTHS) for j in range(SCREEN_N)]
        plan = {"runtime": runtime_signature(robot), "seeded_cases": cases, "noise": 1, "arm": "carry_on"}
        checkpoint = Checkpoint(root / f"screen-{robot}.checkpoint.json", plan)

        def record(case: tuple[int, float], walker: Walker = walker) -> dict[str, Any]:
            seed, strength = case
            run = ForceEpisode(walker, seed, strength)
            fell = False
            for _ in range(HORIZON):
                row = run.step(observe=False)
                if fallen(row["height"], row["tilt"], walker.fall_height):
                    fell = True
                    break
            return {"seed": seed, "strength": strength, "fall": fell}

        rows = checkpoint.collect("screen", cases, record)
        cells = []
        for strength in SCREEN_STRENGTHS:
            falls = sum(row["fall"] for row in rows if row["strength"] == strength)
            cells.append({"strength": strength, "falls": falls, "runs": SCREEN_N, "candidate": SCREEN_N // 4 <= falls <= 3 * SCREEN_N // 4})
        output[robot] = cells
        print(robot, [(cell["strength"], cell["falls"]) for cell in cells], flush=True)
    write_json(root / "severity-screen.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "fresh", "screen"))
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    args = parser.parse_args()
    require_run_directory(args.run_dir)
    with one_walker(args.run_dir):
        if args.phase == "screen":
            screen(args.run_dir)
        else:
            run_study(args.phase, args.run_dir)
