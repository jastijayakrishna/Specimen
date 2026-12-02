"""Interactive live 3D MuJoCo viewer for watching Specimen disturbances, triggers, and recovery controllers.

Run from the checkout root:
    uv run --no-sync python -m robot.watch
    uv run --no-sync python -m robot.watch --robot g1 --mishap force --speed 0.8 --trigger fused --action lateral_capture_ema
    uv run --no-sync python -m robot.watch --mishap quiet    # manual Ctrl+Right-Click+Drag sandbox
"""

import argparse
import time
from collections.abc import Iterator
from typing import Any

import mujoco
import mujoco.viewer
import numpy as np

from robot.checkpoint import read_json
from robot.decide import LEVERS
from robot.fused_monitor import FusedWatch
from robot.levers import lever, steps
from robot.paths import RESULTS
from robot.self_found import KNOBS, response
from robot.self_found import OUT as STAGE_I
from robot.sensors import TriggerWatch
from robot.sideways import CANDIDATES
from robot.validation import ForceEpisode, build_episode
from robot.walker import CTRL_HZ, DECIMATION, SIM_DT, Walker, fallen

DEFAULT_STRENGTH = {"push": 1.5, "force": 1.25, "slip": 0.05, "weak": 0.1}
DEFAULT_SEED = {"g1": 90000, "h1": 130000}
ACTIONS = ("self_found_0", "settled_brake", "quicker", "stiff", "quick", "lateral_capture_ema", "carry_on")
TRIGGERS = ("velocity", "gyro", "fused", "imu_kinematics", "none")
MISHAPS = ("push", "force", "slip", "weak", "quiet")


def _load_calibration(robot: str, estimated_contact: bool, noise: float) -> dict[str, Any]:
    if (estimated_contact or noise > 0.0) and (RESULTS / "fused-monitor.json").exists():
        return read_json(RESULTS / "fused-monitor.json")[robot]["calibration"]
    alarms = read_json(RESULTS / "alarms.json")["threshold"]
    vel = float(read_json(RESULTS / "h1.json")["threshold_m_per_s"]) if robot == "h1" else float(alarms["velocity"])
    return {
        "velocity": vel,
        "gyro": float(alarms["tilt_rate"]),
        "imu_kinematics": vel,
        "fused": 1.35,
        "v_scale": 1.0,
        "g_scale": 0.5,
    }


def _resolve_action(robot: str, name: str) -> tuple[Any, ...] | None:
    if name == "carry_on":
        return lever()
    if name == "self_found_0":
        knobs = read_json(STAGE_I)[robot]["practices"]["self_found_0"]["knobs"]
        return response([knobs[k] for k in KNOBS])
    if name == "quicker":
        return CANDIDATES["quicker"]
    if name == "stiff":
        return LEVERS["with_it_half_stiff"]
    if name == "quick":
        return LEVERS["with_it_quick"]
    if name in ("lateral_capture_ema", "settled_brake"):
        return None
    raise ValueError(f"Unknown action: {name}")


def _settled_brake_steps(
    walker: Walker,
    run: Any,
    felt0: np.ndarray,
    cmd0: np.ndarray,
    horizon: int,
) -> Iterator[dict[str, Any]]:
    """Yield 50 Hz steps for short 2–4 step recovery with active braking and early tilt/gyro exit."""
    settled = 0
    for idx in range(horizon):
        walker.cmd = np.array([*np.clip(0.5 * felt0[:2], -1.0, 1.0), 0.0], dtype=np.float32) if idx < 25 else np.zeros(3, dtype=np.float32)
        walker.tempo, walker.stiffness, walker.crouch = round(2.0 * DECIMATION), 1.5, 0.0
        row = run.step()
        yield row
        if idx >= 15 and row["tilt"] < np.radians(6.5) and np.linalg.norm(row["gyro"][:2]) < 0.55:
            settled += 1
        else:
            settled = 0
        if settled >= 6 or idx >= 49:
            break
    walker.cmd, walker.tempo, walker.stiffness, walker.crouch = cmd0, DECIMATION, 1.0, 0.0


def _capture_ema_steps(
    walker: Walker,
    run: Any,
    felt0: np.ndarray,
    grav0: np.ndarray,
    cmd0: np.ndarray,
    horizon: int,
) -> Iterator[dict[str, Any]]:
    """Yield 50 Hz steps running the closed-loop EMA lateral capture controller."""
    v_lp = felt0[:2].copy()
    g_lp = float(grav0[1])
    ease_rows = CTRL_HZ // 2
    for idx in range(horizon):
        if idx < CTRL_HZ:
            vx = float(np.clip(0.5 * felt0[0], -1.0, 1.0))
            vy = float(np.clip(0.8 * v_lp[1] - 0.6 * g_lp, -1.0, 1.0))
            walker.cmd = np.array([vx, vy, 0.0], dtype=np.float32)
            walker.tempo, walker.stiffness, walker.crouch = round(2.0 * DECIMATION), 1.5, 0.0
        elif idx < CTRL_HZ + ease_rows:
            on = 1.0 - (idx - CTRL_HZ + 1) / ease_rows
            vx = float(np.clip(0.5 * felt0[0], -1.0, 1.0))
            vy = float(np.clip(0.8 * v_lp[1] - 0.6 * g_lp, -1.0, 1.0))
            target_cmd = np.array([vx, vy, 0.0], dtype=np.float32)
            walker.cmd = (cmd0 + on * (target_cmd - cmd0)).astype(np.float32)
            walker.tempo = round(DECIMATION + on * DECIMATION)
            walker.stiffness = 1.0 + 0.5 * on
            walker.crouch = 0.0
        else:
            walker.cmd, walker.tempo, walker.stiffness, walker.crouch = cmd0, DECIMATION, 1.0, 0.0
        row = run.step()
        v_lp = 0.25 * row["felt_v"][:2] + 0.75 * v_lp
        g_lp = 0.25 * float(row["gravity"][1]) + 0.75 * g_lp
        yield row


def _draw_scene_markers(viewer: Any, walker: Walker, run: Any, status: str, step_idx: int) -> None:
    """Render an optional force arrow near mishap onset and a color-coded status indicator."""
    scn = viewer.user_scn
    scn.ngeom = 0
    color = np.array([0.2, 0.85, 0.3, 0.9], dtype=np.float32)
    if status == "RECOVERING":
        color = np.array([1.0, 0.65, 0.1, 0.95], dtype=np.float32)
    elif status == "FELL":
        color = np.array([0.95, 0.2, 0.2, 0.95], dtype=np.float32)

    head = walker.data.qpos[:3] + np.array([0.0, 0.0, 0.85])
    mujoco.mjv_initGeom(  # type: ignore[attr-defined]
        scn.geoms[0],
        mujoco.mjtGeom.mjGEOM_SPHERE,  # type: ignore[attr-defined]
        np.array([0.06, 0.0, 0.0], dtype=np.float64),
        head.astype(np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        color,
    )
    scn.ngeom = 1

    if getattr(run, "mishap", None) in ("push", "force") and 0 <= step_idx - run.at <= CTRL_HZ // 2:
        pelvis = walker.data.qpos[:3].astype(np.float64)
        direction = np.array([np.cos(run.angle), np.sin(run.angle), 0.0], dtype=np.float64)
        mujoco.mjv_initGeom(  # type: ignore[attr-defined]
            scn.geoms[1],
            mujoco.mjtGeom.mjGEOM_ARROW,  # type: ignore[attr-defined]
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.eye(3, dtype=np.float64).ravel(),
            np.array([1.0, 0.25, 0.1, 0.95], dtype=np.float32),
        )
        mujoco.mjv_connector(  # type: ignore[attr-defined]
            scn.geoms[1],
            mujoco.mjtGeom.mjGEOM_ARROW,  # type: ignore[attr-defined]
            0.025,
            pelvis - 0.85 * direction,
            pelvis - 0.12 * direction,
        )
        scn.ngeom = 2


def watch_episode(
    *,
    robot: str = "g1",
    seed: int | None = None,
    mishap: str = "push",
    strength: float | None = None,
    speed: float | None = None,
    noise: float = 0.0,
    estimated_contact: bool = False,
    trigger: str = "velocity",
    action: str = "self_found_0",
    playback_speed: float = 1.0,
    pre_speed: float = 5.0,
    seconds: float = 10.0,
    loop: bool = False,
    headless: bool = False,
) -> dict[str, Any]:
    """Run an episode interactively in MuJoCo (or headlessly) with live trigger and recovery overlays."""
    ep_seed = DEFAULT_SEED[robot] if seed is None else seed
    eff_strength = None if mishap == "quiet" else (DEFAULT_STRENGTH[mishap] if strength is None else strength)
    walker = Walker(robot, noise=noise)
    if estimated_contact:
        fit = read_json(RESULTS / "sensor-factorial.json")["plan"][robot]["contact_fit"]
        walker.estimate_contact(fit["indices"], fit["thresholds"])

    cal = _load_calibration(robot, estimated_contact, noise)
    lever_choice = _resolve_action(robot, action)
    horizon = max(1, round(seconds * CTRL_HZ))

    def new_episode() -> tuple[Any, TriggerWatch]:
        if mishap == "force":
            ep = ForceEpisode(walker, ep_seed, float(eff_strength or 1.25))
            if speed is not None:
                walker.cmd = np.array([speed, 0.0, 0.0], dtype=np.float32)
        elif mishap == "quiet":
            ep = build_episode(walker, ep_seed, None, False, forward_speed=speed)
        else:
            ep = build_episode(walker, ep_seed, eff_strength, False, forward_speed=speed)
            if mishap in ("slip", "weak"):
                ep.mishap = mishap
        w: TriggerWatch = (
            FusedWatch(cal["velocity"], cal["gyro"], cal["imu_kinematics"], cal["fused"], v_scale=cal["v_scale"], g_scale=cal["g_scale"])
            if trigger in ("fused", "imu_kinematics")
            else TriggerWatch(cal["velocity"], cal["gyro"], None)
        )
        return ep, w

    def step_loop(viewer: Any | None) -> dict[str, Any]:
        while True:
            run, watcher = new_episode()
            cmd0 = walker.cmd.copy()
            recovery_iter: Iterator[dict[str, Any]] | None = None
            alarm_step: int | None = None
            fall_step: int | None = None
            alarm_pos: np.ndarray | None = None
            rec_cycles = 0
            rec_dist = 0.0
            prev_phase = 0.0
            last_row: dict[str, Any] = {}
            status = "WALKING"
            for step_idx in range(horizon):
                if viewer is not None and not viewer.is_running():
                    break
                t0 = time.perf_counter()
                row = next(recovery_iter, None) if recovery_iter is not None else None
                if row is None:
                    if recovery_iter is not None:
                        walker.cmd, walker.tempo, walker.stiffness, walker.crouch = cmd0, DECIMATION, 1.0, 0.0
                    recovery_iter = None
                    if fall_step is None and status == "RECOVERING":
                        status = "WALKING"
                    row = run.step()
                    if trigger != "none" and alarm_step is None:
                        fired = watcher.see(row)
                        if trigger in fired:
                            alarm_step = step_idx
                            alarm_pos = walker.data.qpos[:2].copy()
                            prev_phase = float(row["phase"])
                            status = "RECOVERING"
                            print(f"[{robot.upper()} seed={ep_seed}] trigger '{trigger}' fired at step {step_idx} ({step_idx * SIM_DT * DECIMATION:.2f}s) -> {action}", flush=True)
                            if action == "settled_brake":
                                recovery_iter = _settled_brake_steps(walker, run, row["felt_v"], cmd0, horizon - step_idx - 1)
                            elif action == "lateral_capture_ema":
                                recovery_iter = _capture_ema_steps(walker, run, row["felt_v"], row["gravity"], cmd0, horizon - step_idx - 1)
                            elif lever_choice is not None:
                                recovery_iter = steps(run, lever_choice, row["felt_v"], cmd0, horizon - step_idx - 1)
                if status == "RECOVERING" and walker.tempo > DECIMATION:
                    if float(row["phase"]) < prev_phase:
                        rec_cycles += 1
                    if alarm_pos is not None:
                        rec_dist = max(rec_dist, float(np.linalg.norm(walker.data.qpos[:2] - alarm_pos)))
                prev_phase = float(row["phase"])
                last_row = row
                if fall_step is None and fallen(row["height"], row["tilt"], walker.fall_height):
                    fall_step = step_idx
                    status = "FELL"
                    print(f"[{robot.upper()} seed={ep_seed}] FELL at step {step_idx} ({step_idx * SIM_DT * DECIMATION:.2f}s)", flush=True)
                if viewer is not None:
                    pre_push = mishap != "quiet" and step_idx < getattr(run, "at", 0) - 20 and pre_speed > playback_speed
                    if not pre_push or step_idx % 3 == 0:
                        with viewer.lock():
                            viewer.cam.lookat[:2] = walker.data.qpos[:2]
                            _draw_scene_markers(viewer, walker, run, status, step_idx)
                            angle_str = f"{np.degrees(run.angle) % 360:.0f} deg" if mishap in ("push", "force") else "-"
                            mishap_line = f"{mishap} ({eff_strength}, {angle_str})" if eff_strength is not None else "quiet sandbox (Ctrl+RightClick+Drag to push)"
                            viewer.set_texts([
                                (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, "Specimen", f"{robot.upper()}  seed={ep_seed}  speed={cmd0[0]:.2f} m/s  noise={noise:g}"),  # type: ignore[attr-defined]
                                (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT, "Mishap", mishap_line),  # type: ignore[attr-defined]
                                (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT, "Monitor / Action", f"{trigger} -> {action} (steps={rec_cycles * 2}, dist={rec_dist:.2f}m)"),  # type: ignore[attr-defined]
                                (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, "Status", f"{status}  t={step_idx * DECIMATION * SIM_DT:.2f}s  h={float(row['height']):.2f}m  tilt={np.degrees(float(row['tilt'])):.1f} deg"),  # type: ignore[attr-defined]
                            ])
                        viewer.sync()
                    cur_speed = pre_speed if pre_push else playback_speed
                    if cur_speed > 0:
                        time.sleep(max(0.0, (DECIMATION * SIM_DT) / cur_speed - (time.perf_counter() - t0)))
            summary = {
                "robot": robot,
                "seed": ep_seed,
                "mishap": mishap,
                "strength": eff_strength,
                "trigger": trigger,
                "action": action,
                "alarm_step": alarm_step,
                "fall_step": fall_step,
                "recovery_steps": rec_cycles * 2,
                "recovery_dist_m": round(rec_dist, 3),
                "final_height_m": float(last_row.get("height", np.nan)),
            }
            if viewer is None or not loop or not viewer.is_running():
                if viewer is not None and viewer.is_running():
                    while viewer.is_running():
                        viewer.sync()
                        time.sleep(0.05)
                return summary

    if headless:
        return step_loop(None)

    with mujoco.viewer.launch_passive(walker.model, walker.data) as viewer:
        viewer.cam.lookat[:] = [walker.data.qpos[0], walker.data.qpos[1], 0.8]
        viewer.cam.distance = 3.0
        viewer.cam.elevation = -18.0
        return step_loop(viewer)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for live interactive MuJoCo replay and experimentation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("g1", "h1"), default="g1")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--mishap", choices=MISHAPS, default="push")
    parser.add_argument("--strength", type=float, default=None)
    parser.add_argument("--speed", type=float, default=None, help="Override commanded forward speed (m/s), e.g. 0.8")
    parser.add_argument("--noise", type=float, default=0.0, help="Sensor noise level (0.0 or 1.0)")
    parser.add_argument("--estimated-contact", action="store_true", help="Use torque-estimated foot contacts")
    parser.add_argument("--trigger", choices=TRIGGERS, default="velocity")
    parser.add_argument("--action", choices=ACTIONS, default="self_found_0")
    parser.add_argument("--playback-speed", type=float, default=1.0, help="1.0=real-time, 0.5=slow motion, 0=as fast as possible")
    parser.add_argument("--pre-speed", type=float, default=5.0, help="Playback multiplier before push onset (default 5.0x)")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--loop", action="store_true", help="Restart the episode automatically until the window is closed")
    parser.add_argument("--headless", action="store_true", help="Run without opening a GUI window (prints outcome JSON)")
    args = parser.parse_args(argv)
    result = watch_episode(**vars(args))
    print(result)


if __name__ == "__main__":
    main()
