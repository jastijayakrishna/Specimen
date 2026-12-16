"""Tests of the MuJoCo Playground T1 walker (Stage T1)."""

import mujoco
import numpy as np
import pytest

from robot.t1 import GAIT_HZ, POLICY, XMLS, T1Walker, assets
from robot.walker import Episode

pytestmark = pytest.mark.sim


def test_driven_as_torque_motors_the_t1_walks_exactly_as_with_its_own_position_actuators() -> None:
    import onnxruntime as rt

    walker = T1Walker()
    run = Episode(walker, 7)
    ours = np.array([[*walker.data.qpos[:3]] for _ in range(100) if run.step()])
    model = mujoco.MjModel.from_xml_path(str(XMLS / "scene_mjx_feetonly_flat_terrain.xml"), assets())  # type: ignore[attr-defined]
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)  # type: ignore[attr-defined]
    mujoco.mj_resetDataKeyframe(model, data, 0)  # type: ignore[attr-defined]
    policy = rt.InferenceSession(str(POLICY), providers=["CPUExecutionProvider"])
    default, last, phase, theirs = model.keyframe("home").qpos[7:].copy(), np.zeros(model.nu, np.float32), np.array([0, np.pi]), []
    data.ctrl[:] = default
    for _ in range(100):
        for _ in range(10):
            mujoco.mj_step(model, data)  # type: ignore[attr-defined]
        q, qd = data.qpos[7:] - default, data.qvel[6:].copy()
        q[:2] = qd[:2] = 0
        up = data.xmat[1].reshape(3, 3)[2]
        obs = np.hstack([data.sensor("local_linvel").data, data.sensor("gyro").data, -up, walker.cmd, q, qd, last, np.cos(phase), np.sin(phase)])
        last = np.asarray(policy.run(["continuous_actions"], {"obs": obs.astype(np.float32)[None]})[0])[0]
        data.ctrl[:] = last + default
        phase = phase + 2 * np.pi * GAIT_HZ * 0.02
        theirs.append([*data.qpos[:3]])
    assert np.abs(ours - np.array(theirs)).max() < 1e-6        # metres: the same walk up to float rounding


def test_a_saved_t1_state_replays_identically_with_noise_and_knobs() -> None:
    walker = T1Walker(noise=1)
    run = Episode(walker, 3, "push", 1.0)
    for _ in range(150):
        run.step()
    saved = run.save()
    walker.stiffness, walker.tempo = 1.3, 15

    def play() -> list[float]:
        run.load(saved)
        walker.stiffness, walker.tempo = 1.3, 15
        return [float(run.step()["felt_v"][0]) for _ in range(60)]

    assert play() == play()
