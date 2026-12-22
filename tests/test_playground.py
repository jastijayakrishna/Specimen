"""Tests of the MuJoCo Playground walkers (Stages T1, T2, T3)."""

import mujoco
import numpy as np
import pytest

from robot.recovery.playground import GAIT_HZ, PLAYGROUND, SPECS, PlaygroundWalker, assets, scene
from robot.walker import Episode

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("robot", list(SPECS))
def test_driven_as_torque_motors_each_walker_walks_as_its_sim2sim_script_runs_it(robot: str) -> None:
    import onnxruntime as rt

    spec, walker = SPECS[robot], PlaygroundWalker(robot)
    run = Episode(walker, 7)
    ours = np.array([[*walker.data.qpos[:3]] for _ in range(100) if run.step()])
    model = mujoco.MjModel.from_xml_path(scene(robot), assets(robot))  # type: ignore[attr-defined]
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)  # type: ignore[attr-defined]
    mujoco.mj_resetDataKeyframe(model, data, spec["reset"])  # type: ignore[attr-defined]
    policy = rt.InferenceSession(str(PLAYGROUND / "experimental/sim2sim/onnx" / spec["policy"]), providers=["CPUExecutionProvider"])
    default, last, phase, theirs = model.keyframe(spec["default"]).qpos[7:].copy(), np.zeros(model.nu, np.float32), np.array([0, np.pi]), []
    data.ctrl[:] = default
    for _ in range(100):
        for _ in range(10):
            mujoco.mj_step(model, data)  # type: ignore[attr-defined]
        q, qd = data.qpos[7:] - default, data.qvel[6:].copy()
        q[: spec["zeroed"]] = qd[: spec["zeroed"]] = 0
        gravity = data.site_xmat[model.site(spec["imu"]).id].reshape(3, 3).T @ np.array([0, 0, -1])
        obs = np.hstack([data.sensor(spec["linvel"]).data, data.sensor(spec["gyro"]).data, gravity, walker.cmd, q, qd, last, np.cos(phase), np.sin(phase)])
        last = np.asarray(policy.run(["continuous_actions"], {"obs": obs.astype(np.float32)[None]})[0])[0]
        data.ctrl[:] = last * spec["scale"] + default
        phase = phase + 2 * np.pi * GAIT_HZ * 0.02
        theirs.append([*data.qpos[:3]])
    assert np.abs(ours - np.array(theirs)).max() < 1e-6        # metres: the same walk up to float rounding


@pytest.mark.parametrize("robot", list(SPECS))
def test_a_saved_state_replays_identically_with_noise_and_knobs(robot: str) -> None:
    walker = PlaygroundWalker(robot, noise=1)
    run = Episode(walker, 3, "push", 1.0)
    for _ in range(150):
        run.step()
    saved = run.save()

    def play() -> list[float]:
        run.load(saved)
        walker.stiffness, walker.tempo = 1.3, 15
        return [float(run.step()["felt_v"][0]) for _ in range(60)]

    assert play() == play()
