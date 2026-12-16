"""Stage T1: a walker trained by other people with other tools. Protocol in report/notes.md.

The Booster T1 joystick policy of MuJoCo Playground (google-deepmind/mujoco_playground, trained with Brax PPO in MJX; an MLP with
no memory), run as its own sim2sim script play_t1_joystick.py runs it (read, not run): 500 Hz physics, a new action at 50 Hz,
a 1.5 Hz gait phase, the robot's own position actuators. `T1Walker` behaves as `Walker` does to every stage tool: the same rows,
knobs, mishaps, save and load.

    python -m robot.t1 calibrate | screen | practise | test
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import mujoco
import numpy as np
import onnxruntime as rt

from robot.checkpoint import Checkpoint, append_csv_row, read_json, write_json
from robot.core import HORIZON, KNOBS, build_episode, lever, respond, response, to_alarm
from robot.paths import DATA, MENAGERIE, PLAYGROUND, RESULTS
from robot.practice import saved
from robot.self_found import CONFIRM, PRACTICES, SEARCH, practise, verdict
from robot.sensors import fit_threshold
from robot.stats import compare
from robot.validation import calibrate
from robot.walker import CONTACT_N, CTRL_HZ, DECIMATION, PHYSICS, SIM_DT, Episode, Walker, fallen

XMLS = PLAYGROUND / "_src/locomotion/t1/xmls"
POLICY = PLAYGROUND / "experimental/sim2sim/onnx/t1_policy.onnx"
GAIT_HZ = 1.5
# Uniform sensor noise of its training (joystick.py): joint angle, joint speed, gyro, gravity direction, body velocity.
NOISE = {"q": 0.03, "qd": 1.5, "gyro": 0.2, "gravity": 0.05, "linvel": 0.1}
FALL_HEIGHT = 0.43              # it walks at 0.666 m: the same 65% of walking height as the G1 and H1
HEAD = 2                        # its first two joints, the head's, which the policy reads as zero


def assets() -> dict[str, bytes]:
    """The files the T1 scene names, as play_t1_joystick.py gathers them."""
    out = {}
    for folder, pattern in ((XMLS, "*.xml"), (XMLS / "assets", "*"), (MENAGERIE / "booster_t1", "*.xml"), (MENAGERIE / "booster_t1/assets", "*")):
        out |= {f.name: f.read_bytes() for f in folder.glob(pattern)}
    return out


class T1Walker(Walker):
    """The frozen T1 walker, headless. Its position actuators are driven as torque motors with the same law, kp (clip(target) − q),
    so the stiffness knob can scale it; the joints' own damping, which MuJoCo integrates implicitly, is scaled with it."""

    def __init__(self, noise: float = 0.0) -> None:  # Walker.__init__ loads Unitree files, so it is not called
        self.model = mujoco.MjModel.from_xml_path(str(XMLS / "scene_mjx_feetonly_flat_terrain.xml"), assets())  # type: ignore[attr-defined]
        m = self.model
        m.opt.timestep = SIM_DT
        self.kp, self.range = m.actuator_gainprm[:, 0].copy(), m.actuator_ctrlrange.copy()
        m.actuator_gainprm[:, 0], m.actuator_biasprm[:, :3], m.actuator_ctrllimited[:] = 1, 0, 0
        self.damping = m.dof_damping[6:].copy()
        self.default = m.keyframe("home").qpos[7:].astype(np.float32)
        self.legs = len(self.default)                                   # every joint is the walker's
        self.noise, self.fall_height, self.crouch_pose, self.action_scale = noise, FALL_HEIGHT, 0 * self.default, 1.0
        self.data, self.scratch = mujoco.MjData(m), mujoco.MjData(m)  # type: ignore[attr-defined]
        options = rt.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.policy = rt.InferenceSession(str(POLICY), options, providers=["CPUExecutionProvider"])
        self.floor = m.geom("floor").id
        self.feet = [m.body("left_foot_link").id, m.body("right_foot_link").id]
        m.geom_priority[self.floor] = 1
        self.friction, self.torque_limit = m.geom_friction[self.floor, 0], m.jnt_actfrcrange.copy()
        self.lag, self.motor = 0, None
        self.contact_estimate: tuple[tuple[int, ...], np.ndarray] | None = None

    def reset(self, cmd: np.ndarray) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)  # type: ignore[attr-defined]
        self.model.jnt_actfrcrange[:] = self.torque_limit
        self.cmd, self.action, self.target, self.held, self.clock = cmd, np.zeros(self.legs, np.float32), self.default, self.default, 0
        self.tempo, self.stiffness, self.crouch, self.felt_v = DECIMATION, 1.0, 0.0, np.zeros(3)
        self.rng = np.random.default_rng(0)

    def step(self, *, observe: bool = True) -> dict[str, Any]:
        """One control step: ten physics steps toward the last joint targets, then a new action. Returns the row to log."""
        m, d = self.model, self.data
        m.dof_damping[6:] = self.damping * self.stiffness
        for i in range(DECIMATION):
            target = self.held if i < self.lag else self.target
            d.ctrl[:] = self.kp * (np.clip(target, *self.range.T) - d.qpos[7:]) * self.stiffness
            mujoco.mj_step(m, d)  # type: ignore[attr-defined]
        self.held = self.target
        up = d.xmat[1].reshape(3, 3)[2]
        tilt = float(np.arccos(np.clip(up[2], -1, 1)))                  # the truth, for the fall rule
        u = (lambda key, n: self.noise * NOISE[key] * self.rng.uniform(-1, 1, n)) if self.noise else (lambda key, n: 0)
        q, qd = d.qpos[7:] + u("q", self.legs), d.qvel[6:] + u("qd", self.legs)
        gyro, gravity = d.sensor("gyro").data + u("gyro", 3), -up + u("gravity", 3)
        linvel = d.sensor("local_linvel").data + u("linvel", 3)
        phase = np.array([0.0, np.pi]) + 2 * np.pi * GAIT_HZ * self.clock * SIM_DT
        if np.linalg.norm(self.cmd) < 0.01:                             # standing, as in the sim2sim script
            phase = np.full(2, np.pi)
        seen_q, seen_qd = q - self.default, qd.copy()
        seen_q[:HEAD] = seen_qd[:HEAD] = 0
        obs = np.hstack([linvel, gyro, gravity, self.cmd, seen_q, seen_qd, self.action, np.cos(phase), np.sin(phase)]).astype(np.float32)
        self.action = np.asarray(self.policy.run(["continuous_actions"], {"obs": obs[None]})[0])[0]
        self.target = self.action * self.action_scale + self.default + self.crouch * self.crouch_pose
        self.clock += self.tempo
        if not observe:
            return {"height": d.qpos[2], "tilt": tilt}
        row = {"phase": GAIT_HZ * self.clock * SIM_DT % 1, "foot_force": self.foot_forces(), "q": q, "qd": qd,
               "torque": d.qfrc_actuator[6:].copy(), "gyro": gyro, "gravity": gravity, "height": d.qpos[2], "tilt": tilt}
        felt = self.felt_velocity(q, qd, gyro, row["foot_force"])
        self.felt_v = self.felt_v if felt is None else felt
        return row | {"felt_v": self.felt_v}

    def save(self) -> tuple[Any, ...]:
        physics = np.empty(mujoco.mj_stateSize(self.model, PHYSICS))  # type: ignore[attr-defined]
        mujoco.mj_getState(self.model, self.data, physics, PHYSICS)  # type: ignore[attr-defined]
        return physics, self.cmd, self.action, self.target, self.held, self.clock, self.tempo, self.stiffness, self.crouch, self.felt_v, self.rng.bit_generator.state

    def load(self, saved: tuple[Any, ...]) -> None:
        physics, self.cmd, self.action, self.target, self.held, self.clock, self.tempo, self.stiffness, self.crouch, self.felt_v, self.rng.bit_generator.state = saved
        mujoco.mj_setState(self.model, self.data, physics, PHYSICS)  # type: ignore[attr-defined]



ROOT = DATA / "t1"
OUT = RESULTS / "t1.json"
FIT_SEED, CALIBRATION_SEED, SCREEN_SEED, PRACTICE_SEED, TEST_SEED = 1_000_000, 1_000_100, 1_001_000, 1_010_000, 1_020_000
FIT_N, CALIBRATION_N, SCREEN_N, TEST_N = 50, 60, 64, 600
SCREEN = (0.8, 1.0, 1.2, 1.4, 1.6)
PRACTICE_SPAN = 0.2             # practice pushes are drawn evenly within this of the test strength
CONTACT_JOINTS = {"knee": "Knee_Pitch", "ankle_pitch": "Ankle_Pitch", "ankle_roll": "Ankle_Roll"}


def fit_contact() -> dict[str, Any]:
    """Foot contact from joint torque: the joint kind and per-foot thresholds that best match the simulator's contact on 50 quiet
    walks with exact sensing, as the sensor study chose them for the G1 and H1."""
    walker = T1Walker()
    rows = []
    for seed in range(FIT_SEED, FIT_SEED + FIT_N):
        run = Episode(walker, seed)
        rows.append([run.step() for _ in range(HORIZON)])
    force, torque = (np.array([[r[k] for r in run_rows] for run_rows in rows]) for k in ("foot_force", "torque"))
    best: dict[str, Any] = {"balanced_accuracy": -1.0}
    for kind, name in CONTACT_JOINTS.items():
        picked = [(int(walker.model.jnt_dofadr[walker.model.joint(f"{side}_{name}").id]) - 6, foot) for foot, side in enumerate(("Left", "Right"))]
        fits = [fit_threshold(torque[:, :, i], force[:, :, foot] >= CONTACT_N) for i, foot in picked]
        if np.mean([a for _, a in fits]) > best["balanced_accuracy"]:
            best = {"kind": kind, "indices": [i for i, _ in picked], "thresholds": [t for t, _ in fits], "balanced_accuracy": float(np.mean([a for _, a in fits]))}
    return best


def realistic() -> tuple[T1Walker, float]:
    """The T1 with its full training noise, estimated contact and the gyro threshold calibrated on its quiet walks."""
    spec = read_json(OUT)["calibration"]
    walker = T1Walker(noise=1)
    walker.estimate_contact(spec["contact"]["indices"], spec["contact"]["thresholds"])
    return walker, float(spec["gyro"])


state: dict[str, Any] = {}


def unaided(task: tuple[int, float]) -> bool:
    """Whether a pushed run falls with nothing done."""
    if "walker" not in state:
        state["walker"] = realistic()[0]
    run = build_episode(state["walker"], *task, True)
    return any(fallen(r["height"], r["tilt"], FALL_HEIGHT) for r in (run.step(observe=False) for _ in range(HORIZON)))


def practice(n: int) -> None:
    """Stage K's practice on the T1: Stage I's search and confirmation, each try appended to its CSV as it ends."""
    walker, gyro = realistic()
    strength = read_json(OUT)["screen"]["test_strength"]
    path = ROOT / f"practice-{n}.csv"

    def outcome(seed: int, push: float, _: int, knobs: np.ndarray) -> tuple[int, int, float]:
        run = build_episode(walker, seed, push, True)
        alarm, fall = to_alarm(run, gyro)
        if alarm is None:
            return -1, run.at, np.nan if fall is None else 0.0
        fell = respond(alarm, response(knobs))
        return alarm.row, run.at, np.nan if fell is None else (fell - alarm.row) / CTRL_HZ

    for row in practise(outcome, PRACTICE_SEED + n * (SEARCH + CONFIRM), (strength - PRACTICE_SPAN, strength + PRACTICE_SPAN), saved(path, repair=True)):
        append_csv_row(path, row)


def test_case(task: tuple[int, float, list[list[float]]]) -> dict[str, Any]:
    """One fresh push: the row of the fall (None: upright) with nothing done and with each adopted recovery, from the same alarm."""
    seed, strength, adopted = task
    if "walker" not in state:
        state["walker"], state["gyro"] = realistic()
    run = build_episode(state["walker"], seed, strength, True)
    alarm, fall = to_alarm(run, state["gyro"])
    if alarm is None:
        return {"seed": seed, "alarm": None, "falls": [fall] * (1 + len(adopted))}
    return {"seed": seed, "alarm": alarm.row, "falls": [respond(alarm, choice) for choice in [lever()] + [response(k) for k in adopted]]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "screen", "practise", "test"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    result = read_json(OUT) if OUT.exists() else {}
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.phase == "calibrate":
        contact = fit_contact()
        walker = T1Walker(noise=1)
        walker.estimate_contact(contact["indices"], contact["thresholds"])
        result["calibration"] = {"contact": contact} | calibrate(walker, CALIBRATION_SEED, CALIBRATION_N)
    elif args.phase == "screen":
        with ProcessPoolExecutor(args.workers) as pool:
            falls = {s: sum(pool.map(unaided, [(SCREEN_SEED + i, s) for i in range(SCREEN_N)])) for s in SCREEN}
        result["screen"] = {"falls_of_64": {str(s): int(f) for s, f in falls.items()}, "test_strength": min(SCREEN, key=lambda s: abs(falls[s] - SCREEN_N / 2))}
    elif args.phase == "practise":
        with ProcessPoolExecutor(PRACTICES) as pool:
            list(pool.map(practice, range(PRACTICES)))
        result["practices"] = {f"t1_{n}": verdict(saved(ROOT / f"practice-{n}.csv"), PRACTICE_SEED + n * (SEARCH + CONFIRM)) for n in range(PRACTICES)}
    else:
        strength = result["screen"]["test_strength"]
        names = [name for name, p in result["practices"].items() if p["adopted"]]
        adopted = [[result["practices"][name]["knobs"][k] for k in KNOBS] for name in names]
        seeds = range(TEST_SEED, TEST_SEED + TEST_N)
        progress = Checkpoint(ROOT / "test.json", {"strength": strength, "adopted": adopted, "seeds": [seeds[0], seeds[-1]]})
        done = len(progress.rows.get("rows", []))
        with ProcessPoolExecutor(args.workers) as pool:
            results = iter(pool.map(test_case, [(s, strength, adopted) for s in seeds[done:]]))
            rows = progress.collect("rows", list(seeds), lambda _: next(results))
        fell = np.array([[f is not None for f in r["falls"]] for r in rows])
        comparisons = {name: compare(fell[:, 1 + i], fell[:, 0], np.random.default_rng(0)) for i, name in enumerate(names)}
        alpha = 0.05 / max(1, len(names))
        result["test"] = {
            "pushes": TEST_N, "strength": strength, "alarmed": sum(r["alarm"] is not None for r in rows),
            "falls": {"do_nothing": int(fell[:, 0].sum())} | {name: int(fell[:, 1 + i].sum()) for i, name in enumerate(names)},
            "against_do_nothing": comparisons, "alpha": alpha,
            "success": bool(names) and all(c["difference_in_fall_rate"] < 0 and c["mcnemar_p"] < alpha for c in comparisons.values()),
        }
    write_json(OUT, result)
    print({k: v for k, v in result.items() if k != "practices"} | {"practices": {k: (v["adopted"], v["fisher_p"]) for k, v in result.get("practices", {}).items()}})


if __name__ == "__main__":
    main()
