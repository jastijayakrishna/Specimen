"""Unit tests for Tier 2 fused monitoring, counterfactual uplift gating, and lateral capture."""

import numpy as np

from robot.fused_monitor import FusedWatch
from robot.lateral_recovery import _sector
from robot.uplift_gate import (
    capture_point_index,
    fit_calibrated_logistic,
    fit_ridge_uplift,
    predict_logistic_proba,
    predict_uplift,
    select_threshold_cv,
)


def test_fused_watch_smooths_cycle_noise_and_fires_jointly() -> None:
    watch = FusedWatch(vel_threshold=10.0, gyro_threshold=1.0, imu_threshold=0.8, fused_threshold=1.2, v_scale=0.5, g_scale=0.5)
    rng = np.random.default_rng(7)
    for step in range(120):
        jump = np.array([0.0, 1.5, 0.0]) if step >= 100 else np.zeros(3)
        row = {
            "felt_v": jump + 0.05 * rng.normal(size=3),
            "gyro": np.array([0.0, 0.0, 0.0]),
            "foot_force": np.array([200.0, 0.0]),
            "phase": (step % 40) / 40.0,
            "tilt": 0.05,
        }
        watch.see(row)
    assert "imu_kinematics" in watch.rows
    assert "fused" in watch.rows
    assert watch.rows["imu_kinematics"] >= 102
    assert watch.rows["fused"] >= 102


def test_ridge_uplift_learns_positive_vs_negative_treatment_effect() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(120, 8))
    carry_fall = np.ones(120, dtype=bool)
    # Acting rescues when x[:, 0] > 0 and causes harm when x[:, 0] < -0.5
    act_fall = x[:, 0] <= 0
    carry_fall[x[:, 0] < -0.5] = False
    tau, info = select_threshold_cv(x, carry_fall, act_fall, folds=4)
    assert not info["fallback_always_act"]
    assert info["cv_selected_falls"] < info["cv_always_falls"]
    u = (~act_fall).astype(float) - (~carry_fall).astype(float)
    model = fit_ridge_uplift(x, u)
    preds = predict_uplift(model, np.array([[2.0] + [0.0] * 7, [-2.0] + [0.0] * 7]))
    assert preds[0] > tau and preds[1] < tau


def test_calibrated_logistic_tlearner_and_capture_point_index() -> None:
    rng = np.random.default_rng(19)
    x = rng.normal(size=(160, 10))
    y = (x[:, 0] + 0.3 * rng.normal(size=160) > 0.0)
    model, oof = fit_calibrated_logistic(x, y, l2=5.0, folds=4)
    preds = predict_logistic_proba(model, np.array([[2.5] + [0.0] * 9, [-2.5] + [0.0] * 9]))
    assert preds[0] > 0.8 and preds[1] < 0.2
    assert float(np.mean((y - oof) ** 2)) < 0.15
    x_cp = np.zeros((2, 10))
    x_cp[0, :2] = [0.3, 0.4]      # ||g_xy|| = 0.5
    x_cp[0, -6:-4] = [0.6, 0.8]   # ||v_xy|| = 1.0
    cp = capture_point_index(x_cp, "g1")
    assert np.isclose(cp[0], 1.0 + 0.5 * np.sqrt(9.81 * 0.75))
    assert cp[1] == 0.0


def test_sector_maps_world_angles_to_four_90_degree_quadrants() -> None:
    assert _sector(0.0) == "+X"
    assert _sector(359.0) == "+X"
    assert _sector(90.0) == "+Y"
    assert _sector(180.0) == "-X"
    assert _sector(270.0) == "-Y"


def test_fused_velocity_recovers_after_one_missing_sample():
    watch = FusedWatch(1.0, 1.0, 1.0, 1.0)
    for i in range(170):
        raw = np.array([np.nan if i == 112 else 0.0, 0.0])
        watch.see({"felt_v": raw, "gyro": np.zeros(3), "foot_force": [20.0, 0.0]})
    assert watch.rows["fused"] == 114
    assert watch.imu_score[-1] == watch.fused_score[-1] == 0.0
