"""Counterfactual uplift gate ("act vs carry on") trained on disjoint paired branches and evaluated on the 256-episode holdout."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from robot.branch import known
from robot.checkpoint import Checkpoint, read_json, write_json
from robot.learn import compare
from robot.levers import branch, lever
from robot.locks import one_walker
from robot.paths import REPORT, RESULTS
from robot.run import BINS, clock, contact_state, expected_contacts
from robot.sensors import TriggerWatch
from robot.validation import (
    HORIZON,
    RAW,
    ForceEpisode,
    contact_fit_log,
    require_run_directory,
    runtime_signature,
    stage_i_response,
)
from robot.walker import Episode, Walker, fallen

ARCHIVE_SUMMARY = RESULTS / "sensor-factorial.json"
ARCHIVE_RAW = RAW / "sensor-factorial"
ROOT = RAW / "uplift-gate"
OUT_JSON = RESULTS / "uplift-gate.json"
OUT_MD = REPORT / "uplift-gate.md"
TRAIN_N = 160
TRAIN_SEEDS = {"g1": 380000, "h1": 381000}
L2_ALPHA = 100.0
TAU_GRID = (-0.10, -0.05, 0.0, 0.05, 0.10)


def _expected_estimated_contact(robot: str, contact: dict[str, Any]) -> np.ndarray:
    log = contact_fit_log(robot)
    torque = np.abs(log["torque"][..., contact["indices"]])
    log["foot_force"] = np.where(torque >= contact["thresholds"], torque, 0.0)
    return expected_contacts(log)


def _alarm_features(row: dict[str, Any], cmd: np.ndarray, expected: np.ndarray, default: np.ndarray, prev_felt: np.ndarray, vel_score: float) -> np.ndarray:
    phase = int(clock(row["phase"]))
    mismatch = float(1.0 - expected[phase, int(contact_state(row["foot_force"]))])
    felt = row["felt_v"]
    return np.concatenate([
        known(row, cmd, mismatch, expected, default),
        felt,
        (felt - prev_felt)[:2],
        [vel_score],
    ])


def _collect_chunk(args: tuple[str, float | None, dict[str, Any], dict[str, Any], np.ndarray, list[int], bool]) -> list[dict[str, Any]]:
    robot, strength, contact, cal, expected, seeds, do_branch = args
    walker = Walker(robot, noise=1)
    walker.estimate_contact(contact["indices"], contact["thresholds"])
    recovery = stage_i_response(robot)
    quiet = strength is None
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        run = Episode(walker, seed) if quiet else ForceEpisode(walker, seed, float(strength))
        watch = TriggerWatch(cal["velocity"], cal["gyro"], None)
        snap = None
        alarm_row: int | None = None
        alarm_x: list[float] | None = None
        alarm_felt: np.ndarray | None = None
        fall_row: int | None = None
        for index in range(HORIZON):
            row = run.step()
            if fallen(row["height"], row["tilt"], walker.fall_height):
                fall_row = index
                break
            fired = watch.see(row)
            if "gyro" in fired:
                alarm_row = index
                alarm_felt = row["felt_v"].copy()
                prev_felt = np.zeros(3) if index < BINS else np.append(watch.felt[index - BINS], 0.0)
                alarm_x = _alarm_features(row, walker.cmd, expected, walker.default, prev_felt, float(watch.velocity[index])).tolist()
                if not do_branch:
                    break
                snap = run.save()
                break
        carry_fall = fall_row is not None
        act_fall = carry_fall
        if do_branch and snap is not None and alarm_felt is not None:
            run.load(snap)
            times = branch(run, [lever(), recovery], alarm_felt, HORIZON - run.row)
            carry_fall = bool(np.isfinite(times[0]))
            act_fall = bool(np.isfinite(times[1]))
        rows.append({
            "seed": seed,
            "alarm": alarm_row,
            "x": alarm_x,
            "carry_fall": carry_fall,
            "act_fall": act_fall,
        })
    return rows


def fit_ridge_uplift(x: np.ndarray, u: np.ndarray, alpha: float = L2_ALPHA) -> dict[str, Any]:
    """Fit closed-form L2-regularized Ridge uplift model on standardized features."""
    mean = x.mean(axis=0)
    std = np.where(x.std(axis=0) > 1e-6, x.std(axis=0), 1.0)
    z = (x - mean) / std
    z_aug = np.column_stack([np.ones(len(z)), z])
    reg = np.eye(z_aug.shape[1]) * alpha
    reg[0, 0] = 0.0
    coef = np.linalg.solve(z_aug.T @ z_aug + reg, z_aug.T @ u)
    return {"mean": mean, "std": std, "coef": coef}


def predict_uplift(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    """Predict expected survival uplift `P(upright|act) - P(upright|carry_on)`."""
    z = (x - model["mean"]) / model["std"]
    z_aug = np.column_stack([np.ones(len(z)), z])
    return z_aug @ model["coef"]


def select_threshold_cv(x: np.ndarray, carry_fall: np.ndarray, act_fall: np.ndarray, folds: int = 5) -> tuple[float, dict[str, Any]]:
    """Select uplift threshold via 5-fold CV maximizing net falls prevented on alarmed training states."""
    u = (~act_fall).astype(float) - (~carry_fall).astype(float)
    oof = np.zeros(len(x))
    for fold in range(folds):
        val_mask = np.arange(len(x)) % folds == fold
        model = fit_ridge_uplift(x[~val_mask], u[~val_mask])
        oof[val_mask] = predict_uplift(model, x[val_mask])
    always_falls = int(act_fall.sum())
    candidates: list[tuple[int, int, float]] = []
    for tau in TAU_GRID:
        gated = np.where(oof > tau, act_fall, carry_fall)
        gated_falls = int(gated.sum())
        harmed_vs_carry = int((gated & ~carry_fall).sum())
        candidates.append((gated_falls, harmed_vs_carry, float(tau)))
    best_falls, _, best_tau = min(candidates)
    if best_falls >= always_falls:
        return -np.inf, {"cv_always_falls": always_falls, "cv_selected_falls": always_falls, "fallback_always_act": True}
    return best_tau, {"cv_always_falls": always_falls, "cv_selected_falls": best_falls, "fallback_always_act": False}


def run(root: Path, workers: int) -> dict[str, Any]:
    """Train uplift gates on disjoint seeds and evaluate once on the 256-episode holdout."""
    sf = read_json(ARCHIVE_SUMMARY)
    out: dict[str, Any] = {}
    rng = np.random.default_rng(2026)
    for robot in ("g1", "h1"):
        plan = sf["plan"][robot]
        cell = sf["results"][robot]["cells"]["both"]
        cal = cell["calibration"]
        contact = plan["contact_fit"]
        expected = _expected_estimated_contact(robot, contact)
        archived = read_json(ARCHIVE_RAW / f"holdout-{robot}-both.json")
        sig = runtime_signature(robot, Path(__file__), ARCHIVE_SUMMARY)
        cp = Checkpoint(root / f"uplift-{robot}.checkpoint.json", {"runtime": sig, "train_n": TRAIN_N, "strength": plan["strength"]})

        if "train" not in cp.rows:
            train_seeds = list(range(TRAIN_SEEDS[robot], TRAIN_SEEDS[robot] + TRAIN_N))
            chunks = [train_seeds[i::workers] for i in range(workers)]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                parts = list(pool.map(_collect_chunk, [(robot, plan["strength"], contact, cal, expected, c, True) for c in chunks]))
            cp.rows["train"] = sorted((r for p in parts for r in p), key=lambda r: r["seed"])
            cp.save()

        if "holdout_x" not in cp.rows:
            hold_seeds = [r["seed"] for r in archived["disturbed"]]
            chunks = [hold_seeds[i::workers] for i in range(workers)]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                parts = list(pool.map(_collect_chunk, [(robot, plan["strength"], contact, cal, expected, c, False) for c in chunks]))
            cp.rows["holdout_x"] = sorted((r for p in parts for r in p), key=lambda r: r["seed"])
            cp.save()

        if "quiet_x" not in cp.rows:
            quiet_seeds = [r["seed"] for r in archived["quiet"]]
            cp.rows["quiet_x"] = _collect_chunk((robot, None, contact, cal, expected, quiet_seeds, False))
            cp.save()

        train_alarmed = [r for r in cp.rows["train"] if r["alarm"] is not None]
        x_train = np.asarray([r["x"] for r in train_alarmed], dtype=float)
        c_train = np.asarray([r["carry_fall"] for r in train_alarmed], dtype=bool)
        a_train = np.asarray([r["act_fall"] for r in train_alarmed], dtype=bool)
        tau, cv_info = select_threshold_cv(x_train, c_train, a_train)
        model = fit_ridge_uplift(x_train, (~a_train).astype(float) - (~c_train).astype(float))

        # Untouched 256-episode holdout evaluation
        carry_hold = np.asarray([r["carry_on"]["fall"] for r in archived["disturbed"]], dtype=bool)
        act_hold = np.asarray([r["gyro"]["fall"] for r in archived["disturbed"]], dtype=bool)
        gated_hold = carry_hold.copy()
        acted_mask = np.zeros(len(archived["disturbed"]), dtype=bool)
        for i, (arch, hx) in enumerate(zip(archived["disturbed"], cp.rows["holdout_x"], strict=True)):
            if arch["gyro"]["alarm"] != hx["alarm"]:
                raise ValueError(f"Alarm parity mismatch on {robot} seed {arch['seed']}")
            if hx["alarm"] is not None:
                pred = float(predict_uplift(model, np.asarray(hx["x"], dtype=float)[None])[0])
                if pred > tau:
                    gated_hold[i] = act_hold[i]
                    acted_mask[i] = True
        oracle_hold = carry_hold & act_hold

        # Untouched 40 quiet episodes
        quiet_acted = 0
        quiet_falls = 0
        quiet_costs: list[float] = []
        for arch, qx in zip(archived["quiet"], cp.rows["quiet_x"], strict=True):
            if arch["gyro"]["alarm"] != qx["alarm"]:
                raise ValueError(f"Quiet alarm parity mismatch on {robot} seed {arch['seed']}")
            if qx["alarm"] is not None:
                pred = float(predict_uplift(model, np.asarray(qx["x"], dtype=float)[None])[0])
                if pred > tau:
                    quiet_acted += 1
                    quiet_falls += int(arch["gyro"]["fall"] and not arch["carry_on"]["fall"])
                    if arch["gyro"]["tracking_cost_m_s"] is not None:
                        quiet_costs.append(float(arch["gyro"]["tracking_cost_m_s"]))

        out[robot] = {
            "strength": plan["strength"],
            "train_alarmed": len(train_alarmed),
            "train_carry_falls": int(c_train.sum()),
            "train_act_falls": int(a_train.sum()),
            "selected_tau": None if np.isneginf(tau) else float(tau),
            "cv": cv_info,
            "holdout_runs": len(carry_hold),
            "falls": {
                "carry_on": int(carry_hold.sum()),
                "always_act_gyro": int(act_hold.sum()),
                "uplift_gate": int(gated_hold.sum()),
                "hindsight_oracle": int(oracle_hold.sum()),
            },
            "acted_episodes": int(acted_mask.sum()),
            "against_carry_on": compare(gated_hold, carry_hold, rng),
            "against_always_act": compare(gated_hold, act_hold, rng),
            "quiet": {
                "runs": len(archived["quiet"]),
                "acted": quiet_acted,
                "falls_caused": quiet_falls,
                "mean_tracking_cost_m_s": float(np.mean(quiet_costs)) if quiet_costs else 0.0,
            },
        }
        print(robot, out[robot]["falls"], "tau=", out[robot]["selected_tau"], flush=True)
    write_json(OUT_JSON, out)
    write_report(out)
    return out


def write_report(result: dict[str, Any]) -> None:
    """Write `report/uplift-gate.md` from `results/uplift-gate.json`."""
    lines = [
        "# Counterfactual uplift gating around the frozen recovery response",
        "",
        "Each robot trains a Ridge uplift model $\\hat{u}(x) = \\hat{P}(\\text{upright}|x, \\text{act}) - \\hat{P}(\\text{upright}|x, \\text{carry\\_on})$ on 160 disjoint paired episodes (`380000` / `381000`), selects its decision threshold via 5-fold cross-validation, and evaluates once on the untouched 256-episode [sensor-factorial](sensor-factorial.md) `both` holdout under the calibrated `gyro` alarm.",
        "",
        "| Robot | Carry on | Always act (gyro) | Uplift gate | Hindsight oracle | Gate acted / 256 | Gate vs always act (rescued / harmed, p) | Selected $\\tau$ |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for robot in ("g1", "h1"):
        r = result[robot]
        f = r["falls"]
        comp = r["against_always_act"]
        tau_str = "always" if r["selected_tau"] is None else f"{r['selected_tau']:.2f}"
        lines.append(
            f"| {robot.upper()} | {f['carry_on']}/{r['holdout_runs']} | {f['always_act_gyro']}/{r['holdout_runs']} | "
            f"{f['uplift_gate']}/{r['holdout_runs']} | {f['hindsight_oracle']}/{r['holdout_runs']} | {r['acted_episodes']} | "
            f"{comp['falls_prevented']} / {comp['falls_caused']} (p={comp['mcnemar_p']:.4g}) | {tau_str} |"
        )
    lines += [
        "",
        "## Quiet walks (40 untouched episodes per robot)",
        "",
        "| Robot | Interventions fired | Quiet falls caused | Mean tracking cost when acting (m/s) |",
        "|---|---:|---:|---:|",
    ]
    for robot in ("g1", "h1"):
        q = result[robot]["quiet"]
        lines.append(f"| {robot.upper()} | {q['acted']} / {q['runs']} | {q['falls_caused']} | {q['mean_tracking_cost_m_s']:.4f} |")
    lines += ["", "Reproduce: `python -m robot.uplift_gate`.", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    require_run_directory(args.run_dir)
    with one_walker(args.run_dir):
        run(args.run_dir, args.workers)
