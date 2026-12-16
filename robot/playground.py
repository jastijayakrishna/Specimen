"""Stages T1, T2, T3: walkers trained by other people with other tools. Protocols in report/notes.md.

MuJoCo Playground's joystick policies (google-deepmind/mujoco_playground, trained with Brax PPO in MJX; MLPs with no memory) for the
Booster T1 (t1), the Unitree G1 (pg_g1, a different walker from unitree_rl_gym's) and the Berkeley Humanoid (bh), each run as its own
sim2sim script runs it (read, not run): 500 Hz physics, a new action at 50 Hz, a 1.5 Hz gait phase, the robot's own position
actuators. `PlaygroundWalker` behaves as `Walker` does to every stage tool: the same rows, knobs, mishaps, save and load.

    python -m robot.playground t1 calibrate | screen | practise | test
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

GAIT_HZ = 1.5
NOISE = {"qd": 1.5, "gyro": 0.2, "gravity": 0.05, "linvel": 0.1}  # uniform sensor noise of their training (joystick.py); joint angles per robot
# Per robot, from its sim2sim script and joystick.py: folder, Menagerie model, policy, reset keyframe, default-pose keyframe, action
# scale, its velocity and gyro sensors and IMU site, how many leading joints it reads as zero, whether it stands still on a zero
# command, joint-angle noise, walking height (m, median of 20 quiet walks), feet, and the joints foot contact may be read from.
SPECS: dict[str, dict[str, Any]] = {
    "t1": {"folder": "t1", "menagerie": "booster_t1", "policy": "t1_policy.onnx", "reset": 0, "default": "home", "scale": 1.0,
           "linvel": "local_linvel", "gyro": "gyro", "imu": "imu", "zeroed": 2, "stands": True, "q_noise": 0.03, "height": 0.666,
           "feet": ("left_foot_link", "right_foot_link"), "contact": {"knee": "{}_Knee_Pitch", "ankle_pitch": "{}_Ankle_Pitch", "ankle_roll": "{}_Ankle_Roll"},
           "sides": ("Left", "Right"), "seed": 1_000_000, "screen": (0.8, 1.0, 1.2, 1.4, 1.6)},
    "pg_g1": {"folder": "g1", "menagerie": "unitree_g1", "policy": "g1_policy.onnx", "reset": 1, "default": "knees_bent", "scale": 0.5,
              "linvel": "local_linvel_pelvis", "gyro": "gyro_pelvis", "imu": "imu_in_pelvis", "zeroed": 0, "stands": False, "q_noise": 0.03, "height": 0.737,
              "feet": ("left_ankle_roll_link", "right_ankle_roll_link"), "contact": {"knee": "{}_knee_joint", "ankle_pitch": "{}_ankle_pitch_joint", "ankle_roll": "{}_ankle_roll_joint"},
              "sides": ("left", "right"), "seed": 1_100_000, "screen": (0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2)},
    "bh": {"folder": "berkeley_humanoid", "menagerie": "berkeley_humanoid", "policy": "bh_policy.onnx", "reset": 0, "default": "home", "scale": 0.5,
           "linvel": "local_linvel", "gyro": "gyro", "imu": "imu", "zeroed": 0, "stands": False, "q_noise": [0.03, 0.03, 0.03, 0.05, 0.08, 0.03] * 2, "height": 0.53,
           "feet": ("ll_faa", "lr_faa"), "contact": {"knee": "{}_KFE", "ankle_pitch": "{}_FFE", "ankle_roll": "{}_FAA"},
           "sides": ("LL", "LR"), "seed": 1_200_000, "screen": (0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2)},
}
SPECS["bh2"] = SPECS["bh"] | {"seed": 1_300_000, "screen": (0.8, 0.9, 1.0, 1.1, 1.2)}  # Stage T3b: the BH on a finer screen
FALL_SHARE = 0.65               # fallen below this share of walking height, as for the G1 and H1


def assets(robot: str) -> dict[str, bytes]:
    """The files a robot's scene names, as its sim2sim script gathers them."""
    spec, out = SPECS[robot], {}
    xmls, model = PLAYGROUND / f"_src/locomotion/{spec['folder']}/xmls", MENAGERIE / spec["menagerie"]
    for folder, pattern in ((xmls, "*.xml"), (xmls / "assets", "*"), (model, "*.xml"), (model / "assets", "*")):
        out |= {f.name: f.read_bytes() for f in folder.glob(pattern)}
    return out


def scene(robot: str) -> str:
    return str(PLAYGROUND / f"_src/locomotion/{SPECS[robot]['folder']}/xmls/scene_mjx_feetonly_flat_terrain.xml")


class PlaygroundWalker(Walker):
    """A frozen Playground walker, headless. Its position actuators are driven as torque motors with the same law, kp (clip(target) − q),
    so the stiffness knob can scale it; the joints' own damping, which MuJoCo integrates implicitly, is scaled with it."""

    def __init__(self, robot: str = "t1", noise: float = 0.0) -> None:  # Walker.__init__ loads Unitree files, so it is not called
        self.robot, spec = robot, SPECS[robot]
        self.model = mujoco.MjModel.from_xml_path(scene(robot), assets(robot))  # type: ignore[attr-defined]
        m = self.model
        m.opt.timestep = SIM_DT
        self.kp, self.range = m.actuator_gainprm[:, 0].copy(), m.actuator_ctrlrange.copy()
        m.actuator_gainprm[:, 0], m.actuator_biasprm[:, :3], m.actuator_ctrllimited[:] = 1, 0, 0
        self.damping = m.dof_damping[6:].copy()
        self.default = m.keyframe(spec["default"]).qpos[7:].astype(np.float32)
        self.legs = len(self.default)                                   # every joint is the walker's
        self.noise, self.fall_height, self.crouch_pose, self.action_scale = noise, FALL_SHARE * spec["height"], 0 * self.default, spec["scale"]
        self.q_noise = np.broadcast_to(np.asarray(spec["q_noise"], float), self.legs)
        self.data, self.scratch = mujoco.MjData(m), mujoco.MjData(m)  # type: ignore[attr-defined]
        options = rt.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.policy = rt.InferenceSession(str(PLAYGROUND / "experimental/sim2sim/onnx" / spec["policy"]), options, providers=["CPUExecutionProvider"])
        self.floor, self.imu = m.geom("floor").id, m.site(spec["imu"]).id
        self.feet = [m.body(name).id for name in spec["feet"]]
        m.geom_priority[self.floor] = 1
        self.friction, self.torque_limit = m.geom_friction[self.floor, 0], m.jnt_actfrcrange.copy()
        self.lag, self.motor = 0, None
        self.contact_estimate: tuple[tuple[int, ...], np.ndarray] | None = None

    def reset(self, cmd: np.ndarray) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, SPECS[self.robot]["reset"])  # type: ignore[attr-defined]
        self.model.jnt_actfrcrange[:] = self.torque_limit
        self.cmd, self.action, self.target, self.held, self.clock = cmd, np.zeros(self.legs, np.float32), self.default, self.default, 0
        self.tempo, self.stiffness, self.crouch, self.felt_v = DECIMATION, 1.0, 0.0, np.zeros(3)
        self.rng = np.random.default_rng(0)

    def step(self, *, observe: bool = True) -> dict[str, Any]:
        """One control step: ten physics steps toward the last joint targets, then a new action. Returns the row to log."""
        m, d, spec = self.model, self.data, SPECS[self.robot]
        m.dof_damping[6:] = self.damping * self.stiffness
        for i in range(DECIMATION):
            target = self.held if i < self.lag else self.target
            d.ctrl[:] = self.kp * (np.clip(target, *self.range.T) - d.qpos[7:]) * self.stiffness
            mujoco.mj_step(m, d)  # type: ignore[attr-defined]
        self.held = self.target
        tilt = float(np.arccos(np.clip(d.xmat[1][8], -1, 1)))           # the truth, for the fall rule
        noisy = self.noise > 0

        def u(scale: Any, n: int) -> Any:
            return self.noise * scale * self.rng.uniform(-1, 1, n) if noisy else 0

        q, qd = d.qpos[7:] + u(self.q_noise, self.legs), d.qvel[6:] + u(NOISE["qd"], self.legs)
        gyro = d.sensor(spec["gyro"]).data + u(NOISE["gyro"], 3)
        gravity = d.site_xmat[self.imu].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0]) + u(NOISE["gravity"], 3)
        linvel = d.sensor(spec["linvel"]).data + u(NOISE["linvel"], 3)
        phase = np.array([0.0, np.pi]) + 2 * np.pi * GAIT_HZ * self.clock * SIM_DT
        if spec["stands"] and np.linalg.norm(self.cmd) < 0.01:          # standing, as in the T1's sim2sim script
            phase = np.full(2, np.pi)
        seen_q, seen_qd = q - self.default, qd.copy()
        seen_q[: spec["zeroed"]] = seen_qd[: spec["zeroed"]] = 0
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


# Seeds of a robot's stage, from its SPECS seed: contact fit +0, calibration +100, screen +1,000, practice +10,000 (+2,000 n), test +20,000.
FIT_N, CALIBRATION_N, SCREEN_N, TEST_N = 50, 60, 64, 600
PRACTICE_SPAN = 0.2             # practice pushes are drawn evenly within this of the test strength


def out(robot: str) -> Any:
    return RESULTS / f"{robot}.json"


def fit_contact(robot: str) -> dict[str, Any]:
    """Foot contact from joint torque: the joint kind and per-foot thresholds that best match the simulator's contact on 50 quiet
    walks with exact sensing, as the sensor study chose them for the G1 and H1."""
    walker, spec = PlaygroundWalker(robot), SPECS[robot]
    rows = []
    for seed in range(spec["seed"], spec["seed"] + FIT_N):
        run = Episode(walker, seed)
        rows.append([run.step() for _ in range(HORIZON)])
    force, torque = (np.array([[r[k] for r in run_rows] for run_rows in rows]) for k in ("foot_force", "torque"))
    best: dict[str, Any] = {"balanced_accuracy": -1.0}
    for kind, name in spec["contact"].items():
        picked = [(int(walker.model.jnt_dofadr[walker.model.joint(name.format(side)).id]) - 6, foot) for foot, side in enumerate(spec["sides"])]
        fits = [fit_threshold(torque[:, :, i], force[:, :, foot] >= CONTACT_N) for i, foot in picked]
        if np.mean([a for _, a in fits]) > best["balanced_accuracy"]:
            best = {"kind": kind, "indices": [i for i, _ in picked], "thresholds": [t for t, _ in fits], "balanced_accuracy": float(np.mean([a for _, a in fits]))}
    return best


def realistic(robot: str) -> tuple[PlaygroundWalker, float]:
    """The walker with its full training noise, estimated contact and the gyro threshold calibrated on its quiet walks."""
    spec = read_json(out(robot))["calibration"]
    walker = PlaygroundWalker(robot, noise=1)
    walker.estimate_contact(spec["contact"]["indices"], spec["contact"]["thresholds"])
    return walker, float(spec["gyro"])


state: dict[str, Any] = {}


def ready(robot: str) -> None:
    if state.get("robot") != robot:
        state["walker"], state["gyro"] = realistic(robot)
        state["robot"] = robot


def unaided(task: tuple[str, int, float]) -> bool:
    """Whether a pushed run falls with nothing done."""
    robot, seed, strength = task
    ready(robot)
    run = build_episode(state["walker"], seed, strength, True)
    return any(fallen(r["height"], r["tilt"], state["walker"].fall_height) for r in (run.step(observe=False) for _ in range(HORIZON)))


def practice(task: tuple[str, int]) -> None:
    """Stage K's practice: Stage I's search and confirmation, each try appended to its CSV as it ends."""
    robot, n = task
    walker, gyro = realistic(robot)
    strength = read_json(out(robot))["screen"]["test_strength"]
    path = DATA / robot / f"practice-{n}.csv"

    def outcome(seed: int, push: float, _: int, knobs: np.ndarray) -> tuple[int, int, float]:
        run = build_episode(walker, seed, push, True)
        alarm, fall = to_alarm(run, gyro)
        if alarm is None:
            return -1, run.at, np.nan if fall is None else 0.0
        fell = respond(alarm, response(knobs))
        return alarm.row, run.at, np.nan if fell is None else (fell - alarm.row) / CTRL_HZ

    first = SPECS[robot]["seed"] + 10_000 + n * (SEARCH + CONFIRM)
    for row in practise(outcome, first, (strength - PRACTICE_SPAN, strength + PRACTICE_SPAN), saved(path, repair=True)):
        append_csv_row(path, row)


def test_case(task: tuple[str, int, float, list[list[float]]]) -> dict[str, Any]:
    """One fresh push: the row of the fall (None: upright) with nothing done and with each adopted recovery, from the same alarm."""
    robot, seed, strength, adopted = task
    ready(robot)
    run = build_episode(state["walker"], seed, strength, True)
    alarm, fall = to_alarm(run, state["gyro"])
    if alarm is None:
        return {"seed": seed, "alarm": None, "falls": [fall] * (1 + len(adopted))}
    return {"seed": seed, "alarm": alarm.row, "falls": [respond(alarm, choice) for choice in [lever()] + [response(k) for k in adopted]]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=tuple(SPECS))
    parser.add_argument("phase", choices=("calibrate", "screen", "practise", "test"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    robot, first = args.robot, SPECS[args.robot]["seed"]
    result = read_json(out(robot)) if out(robot).exists() else {}
    (DATA / robot).mkdir(parents=True, exist_ok=True)
    if args.phase == "calibrate":
        contact = fit_contact(robot)
        walker = PlaygroundWalker(robot, noise=1)
        walker.estimate_contact(contact["indices"], contact["thresholds"])
        result["calibration"] = {"contact": contact} | calibrate(walker, first + 100, CALIBRATION_N)
    elif args.phase == "screen":
        levels = SPECS[robot]["screen"]
        with ProcessPoolExecutor(args.workers) as pool:
            falls = {s: sum(pool.map(unaided, [(robot, first + 1_000 + i, s) for i in range(SCREEN_N)])) for s in levels}
        result["screen"] = {f"falls_of_{SCREEN_N}": {str(s): int(f) for s, f in falls.items()}, "test_strength": min(levels, key=lambda s: abs(falls[s] - SCREEN_N / 2))}
    elif args.phase == "practise":
        with ProcessPoolExecutor(PRACTICES) as pool:
            list(pool.map(practice, [(robot, n) for n in range(PRACTICES)]))
        result["practices"] = {f"{robot}_{n}": verdict(saved(DATA / robot / f"practice-{n}.csv"), first + 10_000 + n * (SEARCH + CONFIRM)) for n in range(PRACTICES)}
    else:
        strength = result["screen"]["test_strength"]
        names = [name for name, p in result["practices"].items() if p["adopted"]]
        adopted = [[result["practices"][name]["knobs"][k] for k in KNOBS] for name in names]
        seeds = range(first + 20_000, first + 20_000 + TEST_N)
        progress = Checkpoint(DATA / robot / "test.json", {"strength": strength, "adopted": adopted, "seeds": [seeds[0], seeds[-1]]})
        done = len(progress.rows.get("rows", []))
        with ProcessPoolExecutor(args.workers) as pool:
            results = iter(pool.map(test_case, [(robot, s, strength, adopted) for s in seeds[done:]]))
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
    write_json(out(robot), result)
    print({k: v for k, v in result.items() if k != "practices"} | {"practices": {k: (v["adopted"], v["fisher_p"]) for k, v in result.get("practices", {}).items()}})


if __name__ == "__main__":
    main()
