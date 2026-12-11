"""Calibrated counterfactual uplift gating and choice models across sensor-factorial and speed-transfer cohorts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata

from robot.branch import known
from robot.checkpoint import Checkpoint, read_json, write_json
from robot.decide import LEVERS
from robot.learn import compare
from robot.locks import one_walker
from robot.paths import REPORT, RESULTS
from robot.run import BINS, clock, contact_state, expected_contacts
from robot.sensors import TriggerWatch
from robot.sideways import CANDIDATES
from robot.validation import (
    HORIZON,
    RAW,
    ForceEpisode,
    build_episode,
    contact_fit_log,
    require_run_directory,
    runtime_signature,
    stage_i_response,
)
from robot.walker import Episode, Walker, fallen

ARCHIVE_SUMMARY = RESULTS / "sensor-factorial.json"
ARCHIVE_RAW = RAW / "sensor-factorial"
ARCHIVE_VF = RESULTS / "validation-fresh.json"
ARCHIVE_ST = RESULTS / "speed-transfer.json"
ROOT = RAW / "uplift-gate-v2"
OUT_JSON = RESULTS / "uplift-gate.json"
OUT_MD = REPORT / "uplift-gate.md"
TRAIN_N = 160
TRAIN_SEEDS = {"g1": 380000, "h1": 381000}
ST_DEV_SEEDS = list(range(400000, 400012)) + list(range(401000, 401032)) + list(range(402000, 402032)) + list(range(403000, 403032))
ST_ACTIONS = ("carry_on", "quick", "stiff", "quicker")
ST_MENU = {
    "carry_on": LEVERS["carry_on"],
    "quick": LEVERS["with_it_quick"],
    "stiff": LEVERS["with_it_half_stiff"],
    "quicker": CANDIDATES["quicker"],
}
L2_ALPHA = 100.0
LOGISTIC_L2 = 15.0
TAU_GRID = (-0.10, -0.05, 0.0, 0.05, 0.10)
NOMINAL_HEIGHT = {"g1": 0.75, "h1": 1.0}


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


def capture_point_index(x: np.ndarray, robot: str) -> np.ndarray:
    """Compute physical capture-point stability index `||v_felt_xy|| + sqrt(g * h0) * ||g_xy||` (m/s)."""
    g_xy = np.linalg.norm(x[:, :2], axis=1)
    v_xy = np.linalg.norm(x[:, -6:-4], axis=1)
    return v_xy + float(np.sqrt(9.81 * NOMINAL_HEIGHT[robot])) * g_xy


def _auroc(y_true: np.ndarray, score: np.ndarray) -> float | None:
    pos = int(np.sum(y_true))
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return None
    ranks = rankdata(score)
    return float((ranks[y_true].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def _brier(y_true: np.ndarray, prob: np.ndarray) -> float:
    return float(np.mean((y_true.astype(float) - prob) ** 2))


def fit_logistic_outcome(x: np.ndarray, y: np.ndarray, l2: float = LOGISTIC_L2) -> dict[str, Any]:
    """Fit L2-regularized binary logistic regression with standardized features."""
    mean = x.mean(axis=0)
    std = np.where(x.std(axis=0) > 1e-6, x.std(axis=0), 1.0)
    z = (x - mean) / std
    z_aug = np.column_stack([np.ones(len(z)), z])
    y_f = y.astype(float)

    def obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        logits = np.clip(z_aug @ w, -30.0, 30.0)
        p = expit(logits)
        nll = -np.sum(y_f * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y_f) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        loss = float(nll + 0.5 * l2 * np.sum(w[1:] ** 2))
        grad = z_aug.T @ (p - y_f)
        grad[1:] += l2 * w[1:]
        return loss, grad

    init = np.zeros(z_aug.shape[1])
    init[0] = float(logit(np.clip(y_f.mean(), 1e-3, 1.0 - 1e-3)))
    res = minimize(obj_grad, init, jac=True, method="L-BFGS-B")
    return {"mean": mean, "std": std, "coef": res.x, "temp": 1.0, "bias": 0.0}


def raw_logistic_logits(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    """Return uncalibrated linear logits from a fitted logistic model."""
    z = (x - model["mean"]) / model["std"]
    return np.column_stack([np.ones(len(z)), z]) @ model["coef"]


def predict_logistic_proba(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    """Predict calibrated fall probability `P(fall | x)`."""
    scaled = model["temp"] * raw_logistic_logits(model, x) + model["bias"]
    return np.asarray(expit(np.clip(scaled, -30.0, 30.0)), dtype=float)


def fit_calibrated_logistic(x: np.ndarray, y: np.ndarray, l2: float = LOGISTIC_L2, folds: int = 5) -> tuple[dict[str, Any], np.ndarray]:
    """Fit L2 logistic regression with 5-fold out-of-fold Platt temperature calibration."""
    oof_logits = np.zeros(len(x))
    for fold in range(folds):
        val_mask = np.arange(len(x)) % folds == fold
        if val_mask.any() and (~val_mask).any():
            m_fold = fit_logistic_outcome(x[~val_mask], y[~val_mask], l2=l2)
            oof_logits[val_mask] = raw_logistic_logits(m_fold, x[val_mask])
    y_f = y.astype(float)

    def cal_obj(params: np.ndarray) -> float:
        a, b = float(np.exp(params[0])), float(params[1])
        p = expit(np.clip(a * oof_logits + b, -30.0, 30.0))
        nll = -np.sum(y_f * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y_f) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        return float(nll + 0.05 * (params[0] ** 2 + params[1] ** 2))

    cal_res = minimize(cal_obj, np.array([0.0, 0.0]), method="BFGS")
    model = fit_logistic_outcome(x, y, l2=l2)
    model["temp"] = float(np.exp(cal_res.x[0]))
    model["bias"] = float(cal_res.x[1])
    oof_probs = np.asarray(expit(np.clip(model["temp"] * oof_logits + model["bias"], -30.0, 30.0)), dtype=float)
    return model, oof_probs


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
    """Select Ridge uplift threshold via 5-fold CV maximizing net falls prevented on alarmed states."""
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
        candidates.append((int(gated.sum()), int((gated & ~carry_fall).sum()), float(tau)))
    best_falls, _, best_tau = min(candidates)
    if best_falls >= always_falls:
        return -np.inf, {"cv_always_falls": always_falls, "cv_selected_falls": always_falls, "fallback_always_act": True}
    return best_tau, {"cv_always_falls": always_falls, "cv_selected_falls": best_falls, "fallback_always_act": False}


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
            from robot.levers import branch, lever

            times = branch(run, [lever(), recovery], alarm_felt, HORIZON - run.row)
            carry_fall = bool(np.isfinite(times[0]))
            act_fall = bool(np.isfinite(times[1]))
        rows.append({"seed": seed, "alarm": alarm_row, "x": alarm_x, "carry_fall": carry_fall, "act_fall": act_fall})
    return rows


def _collect_speed_transfer_chunk(args: tuple[float | None, dict[str, Any], float, np.ndarray, list[int], bool]) -> list[dict[str, Any]]:
    from robot.levers import branch

    strength, contact, gyro_thresh, expected, seeds, do_branch = args
    walker = Walker("g1", noise=1)
    walker.estimate_contact(contact["indices"], contact["thresholds"])
    menu = [ST_MENU[name] for name in ST_ACTIONS]
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        run = build_episode(walker, seed, strength, True, forward_speed=0.8)
        watch = TriggerWatch(np.inf, gyro_thresh, None)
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
        if fall_row is not None:
            falls: dict[str, bool] | None = dict.fromkeys(ST_ACTIONS, True)
        elif do_branch and snap is not None and alarm_felt is not None:
            run.load(snap)
            times = branch(run, menu, alarm_felt, HORIZON - run.row)
            falls = dict(zip(ST_ACTIONS, np.isfinite(times).tolist(), strict=True))
        elif alarm_row is None:
            falls = dict.fromkeys(ST_ACTIONS, False)
        else:
            falls = None
        rows.append({"seed": seed, "alarm": alarm_row, "x": alarm_x, "falls": falls})
    return rows


def _run_sensor_factorial_study(sf: dict[str, Any], root: Path, workers: int) -> dict[str, Any]:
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

        # 1. Calibrated L2 Logistic T-learner: P_hat(fall | x, act) - P_hat(fall | x, carry_on)
        m_carry, oof_p_carry = fit_calibrated_logistic(x_train, c_train)
        m_act, oof_p_act = fit_calibrated_logistic(x_train, a_train)
        oof_risk_diff = oof_p_act - oof_p_carry  # negative => acting reduces fall probability
        # Select calibrated risk threshold via CV on out-of-fold P(fall|act) - P(fall|carry)
        t_always = int(a_train.sum())
        t_candidates = []
        for tau in TAU_GRID:
            act_if = oof_risk_diff < -tau  # i.e. P(fall|carry) - P(fall|act) > tau
            gated_cv = np.where(act_if, a_train, c_train)
            t_candidates.append((int(gated_cv.sum()), int((gated_cv & ~c_train).sum()), float(tau)))
        t_best_falls, _, t_best_tau = min(t_candidates)
        t_fallback = t_best_falls >= t_always

        # 2. Capture-point stability index 1D logistic T-learner
        cp_train = capture_point_index(x_train, robot)[:, None]
        m_cp_c, _ = fit_calibrated_logistic(cp_train, c_train, l2=1.0)
        m_cp_a, _ = fit_calibrated_logistic(cp_train, a_train, l2=1.0)

        # 3. Direct Ridge uplift baseline (kept for backward compatibility)
        tau_ridge, cv_info = select_threshold_cv(x_train, c_train, a_train)

        # Untouched 256-episode holdout evaluation
        carry_hold = np.asarray([r["carry_on"]["fall"] for r in archived["disturbed"]], dtype=bool)
        act_hold = np.asarray([r["gyro"]["fall"] for r in archived["disturbed"]], dtype=bool)
        vel_hold = np.asarray([r["velocity"]["fall"] for r in archived["disturbed"]], dtype=bool)

        alarmed_idx = [i for i, hx in enumerate(cp.rows["holdout_x"]) if hx["alarm"] is not None]
        x_hold = np.asarray([cp.rows["holdout_x"][i]["x"] for i in alarmed_idx], dtype=float)
        p_carry_hold = predict_logistic_proba(m_carry, x_hold)
        p_act_hold = predict_logistic_proba(m_act, x_hold)
        risk_reduction_hold = p_carry_hold - p_act_hold
        cp_hold = capture_point_index(x_hold, robot)[:, None]
        cp_reduction_hold = predict_logistic_proba(m_cp_c, cp_hold) - predict_logistic_proba(m_cp_a, cp_hold)

        gated_hold = carry_hold.copy()
        tlearner_raw_hold = carry_hold.copy()
        cp_gate_hold = carry_hold.copy()
        acted_mask = np.zeros(len(carry_hold), dtype=bool)
        for pos, i in enumerate(alarmed_idx):
            arch = archived["disturbed"][i]
            hx = cp.rows["holdout_x"][i]
            if arch["gyro"]["alarm"] != hx["alarm"]:
                raise ValueError(f"Alarm parity mismatch on {robot} seed {arch['seed']}")
            if t_fallback or risk_reduction_hold[pos] > t_best_tau:
                gated_hold[i] = act_hold[i]
                acted_mask[i] = True
            if risk_reduction_hold[pos] > 0.0:
                tlearner_raw_hold[i] = act_hold[i]
            if cp_reduction_hold[pos] > 0.0:
                cp_gate_hold[i] = act_hold[i]

        oracle_binary = carry_hold & act_hold
        oracle_three = carry_hold & act_hold & vel_hold
        c_alarmed = carry_hold[alarmed_idx]
        a_alarmed = act_hold[alarmed_idx]
        harm_mask = (~c_alarmed) & a_alarmed

        # Quiet episodes
        quiet_acted = 0
        quiet_falls = 0
        quiet_costs: list[float] = []
        for arch, qx in zip(archived["quiet"], cp.rows["quiet_x"], strict=True):
            if arch["gyro"]["alarm"] != qx["alarm"]:
                raise ValueError(f"Quiet alarm parity mismatch on {robot} seed {arch['seed']}")
            if qx["alarm"] is not None:
                pred_red = float((predict_logistic_proba(m_carry, np.asarray(qx["x"], dtype=float)[None]) - predict_logistic_proba(m_act, np.asarray(qx["x"], dtype=float)[None]))[0])
                if t_fallback or pred_red > t_best_tau:
                    quiet_acted += 1
                    quiet_falls += int(arch["gyro"]["fall"] and not arch["carry_on"]["fall"])
                    if arch["gyro"]["tracking_cost_m_s"] is not None:
                        quiet_costs.append(float(arch["gyro"]["tracking_cost_m_s"]))

        out[robot] = {
            "strength": plan["strength"],
            "train_alarmed": len(train_alarmed),
            "train_carry_falls": int(c_train.sum()),
            "train_act_falls": int(a_train.sum()),
            "selected_tau": None if t_fallback else float(t_best_tau),
            "ridge_selected_tau": None if np.isneginf(tau_ridge) else float(tau_ridge),
            "cv": {**cv_info, "tlearner_cv_falls": t_best_falls, "tlearner_fallback": t_fallback},
            "calibration": {
                "oof_brier_carry": _brier(c_train, oof_p_carry),
                "oof_brier_act": _brier(a_train, oof_p_act),
                "holdout_brier_carry": _brier(c_alarmed, p_carry_hold),
                "holdout_brier_act": _brier(a_alarmed, p_act_hold),
                "harm_auroc_holdout": _auroc(harm_mask, -risk_reduction_hold),
            },
            "holdout_runs": len(carry_hold),
            "falls": {
                "carry_on": int(carry_hold.sum()),
                "always_act_gyro": int(act_hold.sum()),
                "capture_point_gate": int(cp_gate_hold.sum()),
                "tlearner_tau0": int(tlearner_raw_hold.sum()),
                "uplift_gate": int(gated_hold.sum()),
                "oracle_carry_gyro": int(oracle_binary.sum()),
                "oracle_three_options": int(oracle_three.sum()),
                "hindsight_oracle": int(oracle_binary.sum()),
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
        print(robot, out[robot]["falls"], "brier_act=", round(out[robot]["calibration"]["holdout_brier_act"], 4), flush=True)
    return out


def _run_speed_transfer_study(root: Path, workers: int) -> dict[str, Any]:
    """Train 4-action calibrated risk models on 108 dev pushes and benchmark against the 6/96 hindsight oracle."""
    vf = read_json(ARCHIVE_VF)["g1"]["both"]
    contact, gyro_thresh = vf["contact_fit"], vf["calibration"]["gyro"]
    expected = _expected_estimated_contact("g1", contact)
    st = read_json(ARCHIVE_ST)["trials"]["holdout"]
    sig = runtime_signature("g1", Path(__file__), ARCHIVE_VF, ARCHIVE_ST)
    cp = Checkpoint(root / "uplift-speed-transfer.checkpoint.json", {"runtime": sig, "dev_n": len(ST_DEV_SEEDS), "strength": 1.25})

    def ensure_set(label: str, seeds: list[int], strength: float | None, do_branch: bool) -> list[dict[str, Any]]:
        if label not in cp.rows:
            chunks = [seeds[i::workers] for i in range(workers)]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                parts = list(pool.map(_collect_speed_transfer_chunk, [(strength, contact, gyro_thresh, expected, c, do_branch) for c in chunks]))
            cp.rows[label] = sorted((r for p in parts for r in p), key=lambda r: r["seed"])
            cp.save()
        return cp.rows[label]

    dev_rows = ensure_set("dev_108", ST_DEV_SEEDS, 1.25, True)
    holdout_x_410 = ensure_set("holdout_410_x", [int(r["seed"]) for r in st], 1.25, False)
    holdout_420 = ensure_set("holdout_420", list(range(420000, 420096)), 1.25, True)
    quiet_64 = ensure_set("quiet_64", list(range(411000, 411032)) + list(range(421000, 421032)), None, True)

    dev_alarmed = [r for r in dev_rows if r["alarm"] is not None]
    x_dev = np.asarray([r["x"] for r in dev_alarmed], dtype=float)
    y_dev = {a: np.asarray([r["falls"][a] for r in dev_alarmed], dtype=bool) for a in ST_ACTIONS}

    models: dict[str, dict[str, Any]] = {}
    oof_probs: dict[str, np.ndarray] = {}
    for a in ST_ACTIONS:
        models[a], oof_probs[a] = fit_calibrated_logistic(x_dev, y_dev[a], l2=15.0)
    oof_mat = np.column_stack([oof_probs[a] for a in ST_ACTIONS])
    cv_argmin_idx = np.argmin(oof_mat, axis=1)
    cv_argmin_falls = int(sum(y_dev[ST_ACTIONS[int(j)]][i] for i, j in enumerate(cv_argmin_idx)))
    cv_quicker_falls = int(y_dev["quicker"].sum())
    cv_fallback_quicker = cv_argmin_falls >= cv_quicker_falls

    rng = np.random.default_rng(777)

    def eval_cohort(rows_x: list[dict[str, Any]], falls_truth: list[dict[str, bool]]) -> dict[str, Any]:
        choice_sensitive = sum(len(set(f.values())) > 1 for f in falls_truth)
        oracle_all = sum(all(f.values()) for f in falls_truth)
        quicker_vec = np.asarray([f["quicker"] for f in falls_truth], dtype=bool)
        carry_vec = np.asarray([f["carry_on"] for f in falls_truth], dtype=bool)
        argmin_vec = np.zeros(len(falls_truth), dtype=bool)
        binary_vec = np.zeros(len(falls_truth), dtype=bool)
        selected_counts = dict.fromkeys(ST_ACTIONS, 0)
        for i, (rx, fdict) in enumerate(zip(rows_x, falls_truth, strict=True)):
            if rx["alarm"] is None:
                argmin_vec[i] = fdict["quicker"]
                binary_vec[i] = fdict["carry_on"]
            else:
                xi = np.asarray(rx["x"], dtype=float)[None]
                probs = {a: float(predict_logistic_proba(models[a], xi)[0]) for a in ST_ACTIONS}
                best_a = min(ST_ACTIONS, key=lambda a, probs=probs: probs[a])
                selected_counts[best_a] += 1
                argmin_vec[i] = fdict[best_a]
                binary_vec[i] = fdict["quicker"] if probs["quicker"] < probs["carry_on"] else fdict["carry_on"]
        gated_vec = quicker_vec.copy() if cv_fallback_quicker else argmin_vec
        return {
            "runs": len(falls_truth),
            "choice_sensitive_cases": choice_sensitive,
            "falls": {
                "carry_on": int(carry_vec.sum()),
                "quicker": int(quicker_vec.sum()),
                "binary_uplift_raw": int(binary_vec.sum()),
                "multi_action_argmin_raw": int(argmin_vec.sum()),
                "cv_gated_selector": int(gated_vec.sum()),
                "oracle_4_action": oracle_all,
            },
            "raw_argmin_choices": selected_counts,
            "argmin_vs_quicker": compare(argmin_vec, quicker_vec, rng),
        }

    for arch, rx in zip(st, holdout_x_410, strict=True):
        if arch["alarm"] != rx["alarm"]:
            raise ValueError(f"Speed-transfer alarm parity mismatch at {arch['seed']}: {arch['alarm']} vs {rx['alarm']}")

    return {
        "dev_alarmed": len(dev_alarmed),
        "dev_falls": {a: int(y_dev[a].sum()) for a in ST_ACTIONS},
        "cv_quicker_falls": cv_quicker_falls,
        "cv_argmin_falls": cv_argmin_falls,
        "cv_fallback_quicker": cv_fallback_quicker,
        "cohort_410": eval_cohort(holdout_x_410, [r["falls"] for r in st]),
        "cohort_420": eval_cohort(holdout_420, [r["falls"] for r in holdout_420]),
        "quiet_64": {"runs": len(quiet_64), "alarms": sum(r["alarm"] is not None for r in quiet_64)},
    }


def run(root: Path, workers: int) -> dict[str, Any]:
    """Run calibrated counterfactual uplift gating on sensor-factorial and speed-transfer holdouts."""
    sf = read_json(ARCHIVE_SUMMARY)
    out = _run_sensor_factorial_study(sf, root, workers)
    out["speed_transfer"] = _run_speed_transfer_study(root, workers)
    write_json(OUT_JSON, out)
    write_report(out)
    return out


def write_report(result: dict[str, Any]) -> None:
    """Write `report/uplift-gate.md` from `results/uplift-gate.json`."""
    lines = [
        "# Counterfactual uplift gating around the frozen recovery response (exploratory)",
        "",
        "Each robot trains calibrated L2-logistic counterfactual outcome models $\\hat{P}(\\text{fall}|x, \\text{act})$ and $\\hat{P}(\\text{fall}|x, \\text{carry\\_on})$ (5-fold out-of-fold Platt scaling) on 160 paired episodes (`380000` / `381000`), benchmarks against a capture-point-inspired stability index $\\|v_{xy}\\| + \\sqrt{gh_0}\\|g_{xy}\\|$ and Ridge uplift, and evaluates on the 256-episode [sensor-factorial](sensor-factorial.md) `both` episodes under the calibrated `gyro` alarm.",
        "Those episodes are not untouched: the sensor study and the [fused-monitor](fused-monitor.md) study had already reported on them. The gate's training seeds are disjoint from them.",
        "",
        "Result: null. Cross-validation chose to always act on both robots, so no gate improved on plain gyro-triggered recovery, and ranking the episodes the response hurts was weak on G1 and worse than chance on H1 "
        f"(holdout harm AUROC {', '.join(f'{robot.upper()} ' + ('n/a' if result[robot]['calibration']['harm_auroc_holdout'] is None else format(result[robot]['calibration']['harm_auroc_holdout'], '.2f')) for robot in ('g1', 'h1'))}; 0.5 is chance).",
        "",
        "| Robot | Carry on | Always act (gyro) | Capture-point gate | T-learner ($\\tau=0$) | CV uplift gate | Oracle (carry/gyro) | Oracle (3-option) | Gate acted / 256 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for robot in ("g1", "h1"):
        r = result[robot]
        f = r["falls"]
        lines.append(
            f"| {robot.upper()} | {f['carry_on']}/{r['holdout_runs']} | {f['always_act_gyro']}/{r['holdout_runs']} | "
            f"{f['capture_point_gate']}/{r['holdout_runs']} | {f['tlearner_tau0']}/{r['holdout_runs']} | "
            f"{f['uplift_gate']}/{r['holdout_runs']} | {f['oracle_carry_gyro']}/{r['holdout_runs']} | "
            f"{f['oracle_three_options']}/{r['holdout_runs']} | {r['acted_episodes']} |"
        )
    lines += [
        "",
        "## Probability calibration & harm discrimination",
        "",
        "| Robot | OOF Brier (carry / act) | Holdout Brier (carry / act) | Harm AUROC (holdout) | Selected $\\tau$ | Quiet false interventions / falls |",
        "|---|---|---|---|---:|---|",
    ]
    for robot in ("g1", "h1"):
        r = result[robot]
        c = r["calibration"]
        q = r["quiet"]
        auroc_str = "n/a" if c["harm_auroc_holdout"] is None else f"{c['harm_auroc_holdout']:.3f}"
        tau_str = "always" if r["selected_tau"] is None else f"{r['selected_tau']:.2f}"
        lines.append(
            f"| {robot.upper()} | {c['oof_brier_carry']:.3f} / {c['oof_brier_act']:.3f} | "
            f"{c['holdout_brier_carry']:.3f} / {c['holdout_brier_act']:.3f} | {auroc_str} | {tau_str} | "
            f"{q['acted']}/{q['runs']} / {q['falls_caused']} |"
        )

    st = result["speed_transfer"]
    lines += [
        "",
        "## Speed-transfer choice-sensitive benchmark (`0.8 m/s` G1, 108 dev pushes)",
        "",
        f"Calibrated 4-action outcome models (`carry_on`, `quick`, `stiff`, `quicker`) trained on {st['dev_alarmed']} alarmed dev pushes (`400000`–`403031`; CV falls: `quicker` {st['cv_quicker_falls']}, raw argmin {st['cv_argmin_falls']}, fallback to `quicker`: {st['cv_fallback_quicker']}). Quiet walks (`{st['quiet_64']['runs']}` runs): `{st['quiet_64']['alarms']}` alarms.",
        "",
        "| Cohort | Runs (choice-sensitive) | Carry on | `quicker` | Binary uplift | Raw 4-action argmin | CV-gated selector | 4-action oracle |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (("cohort_410", "Pilot holdout (`410000`)"), ("cohort_420", "Audit holdout (`420000`)")):
        c = st[key]
        f = c["falls"]
        lines.append(
            f"| {label} | {c['runs']} ({c['choice_sensitive_cases']}) | {f['carry_on']} | {f['quicker']} | "
            f"{f['binary_uplift_raw']} | {f['multi_action_argmin_raw']} | {f['cv_gated_selector']} | {f['oracle_4_action']} |"
        )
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
