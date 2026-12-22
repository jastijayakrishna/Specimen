"""Live 3D MuJoCo viewer: watch a push, the alarm and the response as the stages ran them.

Run from the checkout root:
    python -m robot.recovery.watch                                                          # G1, push, velocity alarm, Stage I response
    python -m robot.recovery.watch --robot h1 --mishap force --strength 1.5 --noise 1 --estimated-contact --trigger gyro --action learned
    python -m robot.recovery.watch --mishap quiet                                           # a sandbox: Ctrl+right-drag to push
"""

import argparse
import time
from collections.abc import Callable, Iterator
from typing import Any

import mujoco
import mujoco.viewer
import numpy as np

from robot.checkpoint import read_json
from robot.core import KNOBS, MOVE_ROWS, SENSOR_STUDY, build_episode, lever, network, response, steps
from robot.paths import RESULTS
from robot.recovery.decide import LEVERS
from robot.recovery.new_moves import OUT as STAGE_P
from robot.recovery.new_moves import unpack
from robot.recovery.selector import menu
from robot.recovery.self_found import OUT as STAGE_I
from robot.recovery.sensors import TriggerWatch
from robot.recovery.sideways import CANDIDATES
from robot.walker import CTRL_HZ, DECIMATION, SIM_DT, Episode, Walker, fallen

DEFAULT_STRENGTH = {"push": 1.5, "force": 1.25, "slip": 0.05, "weak": 0.1}
DEFAULT_SEED = {"g1": 90000, "h1": 130000}
ACTIONS = ("self_found_0", "realistic_0", "learned", "quicker", "stiff", "quick", "carry_on")
TRIGGERS = ("velocity", "gyro", "none")
MISHAPS = ("push", "force", "slip", "weak", "quiet")
GREEN, ORANGE, RED = ([0.2, 0.85, 0.3, 0.9], [1.0, 0.65, 0.1, 0.95], [0.95, 0.2, 0.2, 0.95])


def calibration(robot: str, estimated_contact: bool, noise: float) -> dict[str, float]:
    """Velocity and gyro thresholds: the sensor study's with noise or estimated contact, else the exact-sensing stages'."""
    if estimated_contact or noise > 0.0:
        return read_json(SENSOR_STUDY)[robot]["both"]["calibration"]
    alarms = read_json(RESULTS / "alarms.json")["threshold"]
    velocity = float(read_json(RESULTS / "h1.json")["threshold_m_per_s"]) if robot == "h1" else float(alarms["velocity"])
    return {"velocity": velocity, "gyro": float(alarms["tilt_rate"])}


def response_of(walker: Walker, robot: str, name: str) -> tuple[tuple[Any, ...], Callable[[dict[str, Any], int], np.ndarray] | None]:
    """The response held from the alarm, and the learned joint moves added to it (the H1's Stage P network) or None."""
    if name == "learned":
        if robot != "h1":
            raise ValueError("The learned joint moves were trained on the H1 only")
        return menu(robot)["realistic_0"], network(unpack(np.array(read_json(STAGE_P)["h1"]["theta"]), robot), walker)
    if name == "self_found_0":
        knobs = read_json(STAGE_I)[robot]["practices"]["self_found_0"]["knobs"]
        return response([knobs[k] for k in KNOBS]), None
    named = {"carry_on": lever(), "realistic_0": menu(robot)["realistic_0"], "quicker": CANDIDATES["quicker"], "stiff": LEVERS["with_it_half_stiff"], "quick": LEVERS["with_it_quick"]}
    return named[name], None


class Live:
    """One episode as the viewer shows it: the run, its alarm and the response from it, and what the overlay reports."""

    def __init__(self, walker: Walker, run: Episode, watch: TriggerWatch, trigger: str, choice: tuple[Any, ...], move: Any) -> None:
        self.walker, self.run, self.watch, self.trigger, self.choice, self.move = walker, run, watch, trigger, choice, move
        self.cmd = walker.cmd.copy()
        self.recovery: Iterator[dict[str, Any]] | None = None
        self.alarm: int | None = None
        self.fall: int | None = None
        self.alarm_at: np.ndarray | None = None
        self.moved, self.cycles, self.dist, self.phase = 0, 0, 0.0, 0.0
        self.status, self.row = "WALKING", {}

    def step(self, i: int, horizon: int) -> dict[str, Any]:
        """Control step i: the response's next row while it is held, else the run's own; the alarm starts the response."""
        w = self.walker
        row = next(self.recovery, None) if self.recovery is not None else None
        if row is None:
            if self.recovery is not None:
                w.cmd, w.tempo, w.stiffness, w.crouch = self.cmd, DECIMATION, 1.0, 0.0
            self.recovery = None
            if self.fall is None and self.status == "RECOVERING":
                self.status = "WALKING"
            row = self.run.step()
            if self.trigger != "none" and self.alarm is None and self.trigger in self.watch.see(row):
                self.alarm, self.alarm_at, self.phase, self.status = i, w.data.qpos[:2].copy(), float(row["phase"]), "RECOVERING"
                self.recovery = steps(self.run, self.choice, row["felt_v"], self.cmd, horizon - i - 1)
        elif self.move is not None and self.moved < MOVE_ROWS:
            self.moved += 1
            w.target = w.target + self.move(row, self.moved).astype(np.float32)
        if self.status == "RECOVERING" and w.tempo > DECIMATION:
            self.cycles += float(row["phase"]) < self.phase
            if self.alarm_at is not None:
                self.dist = max(self.dist, float(np.linalg.norm(w.data.qpos[:2] - self.alarm_at)))
        self.phase, self.row = float(row["phase"]), row
        if self.fall is None and fallen(row["height"], row["tilt"], w.fall_height):
            self.fall, self.status = i, "FELL"
        return row


def draw(viewer: Any, live: Live, i: int, lines: list[tuple[str, str]]) -> None:
    """A status ball above the head, an arrow while a push or force acts, and the text overlay."""
    scn, w, run = viewer.user_scn, live.walker, live.run
    color = np.array({"RECOVERING": ORANGE, "FELL": RED}.get(live.status, GREEN), dtype=np.float32)
    mujoco.mjv_initGeom(scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.06, 0, 0.0]), w.data.qpos[:3] + [0, 0, 0.85], np.eye(3).ravel(), color)  # type: ignore[attr-defined]
    scn.ngeom = 1
    if run.mishap in ("push", "force") and 0 <= i - run.at <= CTRL_HZ // 2:
        pelvis, direction = w.data.qpos[:3].astype(np.float64), np.array([np.cos(run.angle), np.sin(run.angle), 0.0])
        mujoco.mjv_initGeom(scn.geoms[1], mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([1.0, 0.25, 0.1, 0.95], dtype=np.float32))  # type: ignore[attr-defined]
        mujoco.mjv_connector(scn.geoms[1], mujoco.mjtGeom.mjGEOM_ARROW, 0.025, pelvis - 0.85 * direction, pelvis - 0.12 * direction)  # type: ignore[attr-defined]
        scn.ngeom = 2
    large, small, where = mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT  # type: ignore[attr-defined]
    viewer.set_texts([(large if n in (0, 3) else small, where, title, text) for n, (title, text) in enumerate(lines)])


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
    """Run an episode in the live viewer (or headless) and return what happened: the alarm's and the fall's control step, and more."""
    ep_seed = DEFAULT_SEED[robot] if seed is None else seed
    eff_strength = None if mishap == "quiet" else (DEFAULT_STRENGTH[mishap] if strength is None else strength)
    walker = Walker(robot, noise=noise)
    if estimated_contact:
        fit = read_json(SENSOR_STUDY)[robot]["both"]["contact_fit"]
        walker.estimate_contact(fit["indices"], fit["thresholds"])
    cal, horizon = calibration(robot, estimated_contact, noise), max(1, round(seconds * CTRL_HZ))
    choice, move = response_of(walker, robot, action)

    def episode(viewer: Any | None) -> dict[str, Any]:
        run = build_episode(walker, ep_seed, eff_strength, mishap == "force", forward_speed=speed)
        if mishap in ("slip", "weak"):
            run.mishap = mishap
        live = Live(walker, run, TriggerWatch(cal["velocity"], cal["gyro"], None), trigger, choice, move)
        for i in range(horizon):
            if viewer is not None and not viewer.is_running():
                break
            began = time.perf_counter()
            alarm, fall = live.alarm, live.fall
            row = live.step(i, horizon)
            if live.alarm != alarm:
                print(f"[{robot.upper()} seed={ep_seed}] {trigger} alarm at step {i} ({i * SIM_DT * DECIMATION:.2f} s) -> {action}", flush=True)
            if live.fall != fall:
                print(f"[{robot.upper()} seed={ep_seed}] FELL at step {i} ({i * SIM_DT * DECIMATION:.2f} s)", flush=True)
            if viewer is None:
                continue
            fast = mishap != "quiet" and i < run.at - 20 and pre_speed > playback_speed
            if not fast or i % 3 == 0:
                angle = f"{np.degrees(run.angle) % 360:.0f} deg" if mishap in ("push", "force") else "-"
                with viewer.lock():
                    viewer.cam.lookat[:2] = walker.data.qpos[:2]
                    draw(viewer, live, i, [
                        ("Specimen", f"{robot.upper()}  seed={ep_seed}  speed={live.cmd[0]:.2f} m/s  noise={noise:g}"),
                        ("Mishap", f"{mishap} ({eff_strength}, {angle})" if eff_strength is not None else "quiet sandbox (Ctrl+RightClick+Drag to push)"),
                        ("Monitor / Action", f"{trigger} -> {action} (steps={live.cycles * 2}, dist={live.dist:.2f}m)"),
                        ("Status", f"{live.status}  t={i * DECIMATION * SIM_DT:.2f}s  h={float(row['height']):.2f}m  tilt={np.degrees(float(row['tilt'])):.1f} deg"),
                    ])
                viewer.sync()
            pace = pre_speed if fast else playback_speed
            if pace > 0:
                time.sleep(max(0.0, DECIMATION * SIM_DT / pace - (time.perf_counter() - began)))
        return {
            "robot": robot, "seed": ep_seed, "mishap": mishap, "strength": eff_strength, "trigger": trigger, "action": action,
            "alarm_step": live.alarm, "fall_step": live.fall, "recovery_steps": live.cycles * 2,
            "recovery_dist_m": round(live.dist, 3), "final_height_m": float(live.row.get("height", np.nan)),
        }

    if headless:
        return episode(None)
    with mujoco.viewer.launch_passive(walker.model, walker.data) as viewer:
        viewer.cam.lookat[:] = [walker.data.qpos[0], walker.data.qpos[1], 0.8]
        viewer.cam.distance, viewer.cam.elevation = 3.0, -18.0
        while True:
            summary = episode(viewer)
            if not (loop and viewer.is_running()):
                break
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)
        return summary


def main(argv: list[str] | None = None) -> None:
    """Command line: the viewer's options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("g1", "h1"), default="g1")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--mishap", choices=MISHAPS, default="push")
    parser.add_argument("--strength", type=float, default=None)
    parser.add_argument("--speed", type=float, default=None, help="Override commanded forward speed (m/s), e.g. 0.8")
    parser.add_argument("--noise", type=float, default=0.0, help="Sensor noise level (0.0 or 1.0)")
    parser.add_argument("--estimated-contact", action="store_true", help="Use torque-estimated foot contacts")
    parser.add_argument("--trigger", choices=TRIGGERS, default="velocity")
    parser.add_argument("--action", choices=ACTIONS, default="self_found_0", help="learned: the H1's knob response with its learned joint moves")
    parser.add_argument("--playback-speed", type=float, default=1.0, help="1.0=real-time, 0.5=slow motion, 0=as fast as possible")
    parser.add_argument("--pre-speed", type=float, default=5.0, help="Playback multiplier before push onset (default 5.0x)")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--loop", action="store_true", help="Restart the episode automatically until the window is closed")
    parser.add_argument("--headless", action="store_true", help="Run without opening a GUI window (prints outcome JSON)")
    print(watch_episode(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
