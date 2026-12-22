"""Tests of the humanoid walker. Run from the repo root with python -m pytest -q."""

import mujoco
import numpy as np
import pytest

from robot.recovery.run import BINS, START, expected_contacts, scores, surprise
from robot.walker import (
    ARM_JOINTS,
    CTRL_HZ,
    DECIMATION,
    FALL_HEIGHT,
    FALL_TILT,
    H1_FALL_HEIGHT,
    NOISE,
    Episode,
    Walker,
    body_inertia,
    config,
    episode,
    fallen,
    observation,
)


@pytest.fixture(scope="module")
def walker() -> Walker:
    return Walker()


@pytest.fixture(scope="module", params=["g1", "h1"])
def either(request: pytest.FixtureRequest) -> Walker:
    return Walker(request.param)


def test_the_h1_s_config_differs_from_the_g1_s_only_in_its_files_gains_default_angles_and_sizes() -> None:
    g1, h1 = config("g1"), config("h1")
    assert {k for k in g1 if g1[k] != h1[k]} == {"policy_path", "xml_path", "kps", "kds", "default_angles", "num_actions", "num_obs"}
    assert (h1["num_actions"], h1["num_obs"]) == (10, 41) and Walker("h1").model.nu == 10


def test_the_observation_vector_matches_a_hand_built_case() -> None:
    qpos, qvel, action = np.zeros(19), np.zeros(18), np.arange(12, dtype=np.float32)
    qpos[3:7] = np.sqrt(0.5), np.sqrt(0.5), 0, 0            # rolled 90 degrees onto its left side: gravity points along the body's -y
    default = np.array(config("g1")["default_angles"], dtype=np.float32)
    qpos[7:] = default
    qpos[10] += 0.1                                         # left knee 0.1 rad past its default angle
    qvel[3:6] = 0.4, 0, -0.8                                # body turn rates, scaled by 0.25
    qvel[6] = 2.0                                           # left hip pitch speed, scaled by 0.05
    obs = observation(qpos, qvel, np.array([0.5, 0, 0], dtype=np.float32), action, t=0.2, default=default)       # a quarter of the 0.8 s gait period
    expected = np.zeros(47)
    expected[0:3] = 0.1, 0, -0.2
    expected[3:6] = 0, -1, 0
    expected[6:9] = 1, 0, 0                                 # the command, forward speed scaled by 2
    expected[9 + 3] = 0.1
    expected[21] = 0.1
    expected[33:45] = action
    expected[45:47] = 1, 0                                  # sine and cosine of a quarter turn
    assert obs.dtype == np.float32 and obs.shape == (47,)
    np.testing.assert_allclose(obs, expected, atol=1e-6)


@pytest.mark.sim
def test_the_robot_walks_forward_for_20_s_at_the_default_command_without_falling(either: Walker) -> None:
    walker_inst = either
    walker_inst.reset(np.array([0.5, 0, 0], dtype=np.float32))
    rows = [walker_inst.step() for _ in range(20 * CTRL_HZ)]
    height, tilt = (np.array([r[k] for r in rows]) for k in ("height", "tilt"))
    assert not fallen(height, tilt, walker_inst.fall_height).any()
    assert 0.3 < walker_inst.data.qpos[0] / 20 < 0.7             # forward speed near the 0.5 m/s it was told


def test_the_fall_rule_fires_on_a_low_pelvis_or_a_large_tilt_and_not_on_normal_walking() -> None:
    assert not fallen(0.75, 0.1)
    assert fallen(FALL_HEIGHT - 0.01, 0.1) and fallen(0.75, FALL_TILT + 0.01)
    assert not fallen(FALL_HEIGHT + 0.01, FALL_TILT - 0.01)
    assert fallen(H1_FALL_HEIGHT - 0.01, 0.1, H1_FALL_HEIGHT) and not fallen(H1_FALL_HEIGHT + 0.01, 0.1, H1_FALL_HEIGHT)      # the taller H1 walks at 1.03 m


@pytest.mark.sim
def test_the_push_changes_the_pelvis_velocity_by_the_stated_amount(walker: Walker) -> None:
    walker.reset(np.array([0.5, 0, 0], dtype=np.float32))
    for _ in range(CTRL_HZ):
        walker.step()
    before, after = np.zeros(6), np.zeros(6)
    pelvis = walker.model.body("pelvis").id
    mujoco.mj_forward(walker.model, walker.data)  # type: ignore[attr-defined]
    mujoco.mj_objectVelocity(walker.model, walker.data, mujoco.mjtObj.mjOBJ_BODY, pelvis, before, 0)  # type: ignore[attr-defined]
    walker.push(1.5, np.pi / 2)
    mujoco.mj_forward(walker.model, walker.data)  # type: ignore[attr-defined]
    mujoco.mj_objectVelocity(walker.model, walker.data, mujoco.mjtObj.mjOBJ_BODY, pelvis, after, 0)  # type: ignore[attr-defined]
    np.testing.assert_allclose(after - before, [0, 0, 0, 0, 1.5, 0], atol=1e-9)        # turn rates, then velocity, in the world frame


@pytest.mark.sim
def test_the_same_seed_gives_the_same_run_and_another_seed_a_different_one(walker: Walker) -> None:
    a, b, c = episode(walker, 7, "push", 1.0), episode(walker, 7, "push", 1.0), episode(walker, 8, "push", 1.0)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["q"], c["q"])


@pytest.mark.sim
def test_a_mishap_free_run_and_a_mishap_run_of_one_seed_are_the_same_until_the_mishap(walker: Walker) -> None:
    clean, slip, weak = episode(walker, 3), episode(walker, 3, "slip", 0.05), episode(walker, 3, "weak", 0.1)
    at = slip["mishap_row"]
    assert at == weak["mishap_row"] and 2 * CTRL_HZ <= at < 6 * CTRL_HZ
    for run in (slip, weak):
        assert np.array_equal(run["q"][:at], clean["q"][:at]) and not np.array_equal(run["q"], clean["q"])

    def share(run: dict) -> np.ndarray:
        return (np.abs(run["torque"][at + 1:]) / walker.torque_limit[1:, 1]).max(axis=0)       # each joint's largest torque, as a share of its limit

    assert share(clean).min() > 0.1 and np.isclose(share(weak).min(), 0.1)
    assert np.array_equal(episode(walker, 3)["q"], clean["q"])      # the slippery floor and the weak joint are put right for the next run


def test_the_mismatch_score_is_0_while_the_feet_follow_the_clock_and_climbs_to_1_when_no_foot_comes_down() -> None:
    phase = np.tile(np.arange(BINS) / BINS, 6)[None]                    # one run of six gait cycles
    force = 300.0 * np.stack([phase < 0.5, phase >= 0.5], axis=-1)      # left foot down for the first half of each cycle, right for the second
    log = {"phase": phase, "foot_force": force, "gyro": np.zeros((1, 240, 3)), "tilt": np.zeros((1, 240)), "felt_v": np.zeros((1, 240, 3))}
    expected = expected_contacts(log)
    assert scores(log, expected)["mismatch"][0, START:].max() == 0
    force[0, 200:] = 0
    mismatch = scores(log, expected)["mismatch"][0]
    assert mismatch[199] == 0 and mismatch[200] == 0.1 and mismatch[209:].min() == 1       # a mean over 10 rows


@pytest.mark.sim
def test_the_tempo_sets_how_fast_the_gait_clock_runs_and_the_feet_follow_it(walker: Walker) -> None:
    def left_foot_landings(tempo: int) -> int:
        walker.reset(np.array([0.5, 0, 0], dtype=np.float32))
        walker.tempo = tempo
        rows = [walker.step() for _ in range(6 * CTRL_HZ)]
        np.testing.assert_allclose([r["phase"] for r in rows[:3]], np.arange(1, 4) * tempo * 0.002 / 0.8)
        down = np.array([r["foot_force"][0] > 1 for r in rows[2 * CTRL_HZ:]])
        return int(np.sum(down[1:] & ~down[:-1]))

    assert left_foot_landings(10) == 5 and left_foot_landings(15) in (7, 8)         # 4 s of a 0.8 s cycle, then of a 0.53 s cycle


@pytest.mark.sim
def test_stiffness_scales_the_joint_torques_and_crouch_lowers_the_pelvis(walker: Walker) -> None:
    def height_after_2_s(**levers: float) -> float:
        walker.reset(np.zeros(3, dtype=np.float32))
        for k, v in levers.items():
            setattr(walker, k, v)
        for _ in range(2 * CTRL_HZ):
            walker.step()
        return float(walker.data.qpos[2])

    assert height_after_2_s(crouch=1.0) < height_after_2_s() - 0.02
    walker.reset(np.zeros(3, dtype=np.float32))
    walker.stiffness = 0.0
    walker.step()
    assert not walker.data.ctrl.any()


@pytest.mark.sim
def test_the_legs_feel_the_pelvis_velocity_while_walking_and_a_push_in_its_own_step(either: Walker) -> None:
    walker_inst = either

    def true() -> np.ndarray:
        return walker_inst.data.xmat[1].reshape(3, 3).T @ walker_inst.data.qvel[:3]

    def felt(row: dict) -> np.ndarray | None:
        return walker_inst.felt_velocity(row["q"], row["qd"], row["gyro"], row["foot_force"])

    run, errors = Episode(walker_inst, 1, "push", 2.0), []                   # this push comes at 5.8 s
    before = np.zeros(3)
    for n in range(run.at + 1):
        before = true()
        row = run.step()
        if n >= START:
            f = felt(row)
            assert f is not None
            errors.append(f - true())
            assert np.array_equal(row["felt_v"], f)
    assert np.median(np.abs(errors[:-1]), axis=0).max() < 0.02          # m/s, before the push
    assert np.linalg.norm(true() - before) > 1.9 and np.abs(errors[-1]).max() < 0.3     # the 2 m/s push is felt in the control step it lands in
    walker_inst.reset(np.zeros(3, dtype=np.float32))
    walker_inst.data.qpos[2] += 1                                            # dropped from a metre up: no foot down
    row = walker_inst.step()
    assert felt(row) is None and not row["felt_v"].any()                # in the air the row keeps the last velocity felt: none yet


def test_the_velocity_score_is_0_while_each_stride_repeats_the_last_and_rises_when_the_velocity_jumps() -> None:
    felt = np.zeros((1, 400, 3))
    felt[0, :, 0] = 0.5 + 0.1 * np.sin(2 * np.pi * np.arange(400) / BINS)       # a steady walk: the same every gait cycle of 40 rows
    score = surprise(felt)[0]
    assert np.isneginf(score[:START]).all() and np.abs(score[START:]).max() < 1e-12
    felt[0, 300:, 1] += 0.9                                                     # shoved sideways at row 300
    score = surprise(felt)[0]
    np.testing.assert_allclose(score[[299, 300, 302, 339, 340, 342]], [0, 0.3, 0.9, 0.9, 0.6, 0], atol=1e-12)      # a mean over 3 rows; a cycle later the new velocity is the expected one


@pytest.mark.sim
@pytest.mark.parametrize("mishap, strength", [("weak", 0.1), ("slip", 0.05), ("push", 2.0)])
def test_restoring_a_saved_state_and_carrying_on_reproduces_the_rest_of_the_original_run_exactly(either: Walker, mishap: str, strength: float) -> None:
    walker_inst = either
    original = episode(walker_inst, 3, mishap, strength)
    for saved_at in (original["mishap_row"] - 20, original["mishap_row"] + 5):      # before the mishap strikes and after
        run = Episode(walker_inst, 3, mishap, strength)
        for _ in range(saved_at):
            run.step()
        saved = run.save()
        walker_inst.cmd, walker_inst.tempo, walker_inst.stiffness, walker_inst.crouch = np.array([-1, 1, 1], dtype=np.float32), 20, 1.5, 1.0     # another future from the same state
        strayed = [run.step() for _ in range(100)]
        assert not np.array_equal([r["q"] for r in strayed], original["q"][saved_at:saved_at + 100])
        run.load(saved)
        again = [run.step() for _ in range(saved_at, len(original["q"]))]
        assert all(np.array_equal([r[k] for r in again], original[k][saved_at:]) for k in again[0])


@pytest.mark.sim
def test_an_actuation_delay_changes_the_run_and_is_restored_with_the_state(walker: Walker) -> None:
    undelayed = episode(walker, 3, "push", 2.0)
    walker.lag = DECIMATION
    try:
        delayed = episode(walker, 3, "push", 2.0)
        run = Episode(walker, 3, "push", 2.0)
        for _ in range(100):
            run.step()
        saved = run.save()
        walker.target = walker.target + 0.3      # a target the delay would still hold after the restore if it were not saved
        for _ in range(20):
            run.step()
        run.load(saved)
        again = [run.step()["q"] for _ in range(100, len(delayed["q"]))]
    finally:
        walker.lag = 0
    assert not np.array_equal(delayed["q"][:100], undelayed["q"][:100])
    assert np.array_equal(again, delayed["q"][100:])


def test_the_freed_arms_leave_the_g1_body_the_walker_was_trained_on() -> None:
    freed, welded = Walker("g1", arms=True), Walker("g1")
    fd, wd = mujoco.MjData(freed.model), mujoco.MjData(welded.model)  # type: ignore[attr-defined]
    mujoco.mj_forward(freed.model, fd)  # type: ignore[attr-defined]
    mujoco.mj_forward(welded.model, wd)  # type: ignore[attr-defined]
    arms = [b for b in range(freed.model.nbody) if any(k in freed.model.body(b).name for k in ARM_JOINTS)]
    (m1, c1, i1), (m2, c2, i2) = body_inertia(freed.model, fd, [1, *arms]), body_inertia(welded.model, wd, [1])
    assert freed.model.nu - freed.legs == 8 and len(arms) == 10
    assert abs(m1 - m2) < 1e-9 and np.abs(c1 - c2).max() < 1e-9 and np.abs(i1 - i2).max() < 1e-9


@pytest.mark.sim
def test_a_freed_arm_walker_restores_its_arm_targets_exactly() -> None:
    walker = Walker("g1", arms=True)
    run = Episode(walker, 3, "push", 1.0)
    for _ in range(150):
        run.step()
    walker.arm_target[:] = 0.5
    saved = run.save()
    first = [run.step()["q"] for _ in range(50)]
    walker.arm_target[:] = -0.5
    run.load(saved)
    assert np.array_equal([run.step()["q"] for _ in range(50)], first)


@pytest.mark.sim
def test_sensor_noise_is_in_what_the_robot_reads_and_never_in_the_truth_it_is_judged_by() -> None:
    noisy = Walker(noise=1.0)
    run = Episode(noisy, 3)
    gaps: dict[str, list[float]] = {k: [] for k in ("q", "qd", "gyro")}
    row: dict = {}
    for _ in range(10 * CTRL_HZ):
        row, d = run.step(), noisy.data
        for k, true in (("q", d.qpos[7:]), ("qd", d.qvel[6:]), ("gyro", d.qvel[3:6])):
            gaps[k].append(float(np.abs(row[k] - true).max()))
        qw, _, _, qz = d.qpos[3:7]
        assert row["height"] == d.qpos[2] and np.isclose(row["tilt"], np.arccos(2 * (qw * qw + qz * qz) - 1), atol=1e-4)       # single precision; the noise is 0.05
    for k, limit in (("q", NOISE[0]), ("qd", NOISE[1]), ("gyro", NOISE[2])):       # uniform within the trained range, and using most of it
        assert 0.8 * limit < max(gaps[k]) <= limit
    assert not fallen(row["height"], row["tilt"])                       # the policy was trained with this much noise: it still walks


@pytest.mark.sim
def test_a_restored_state_meets_the_same_sensor_noise_again() -> None:
    noisy = Walker(noise=1.0)
    original = episode(noisy, 3, "push", 2.0)
    run, saved_at = Episode(noisy, 3, "push", 2.0), original["mishap_row"] + 5
    for _ in range(saved_at):
        run.step()
    saved = run.save()
    strayed = [run.step() for _ in range(40)]
    assert np.array_equal([r["q"] for r in strayed], original["q"][saved_at:saved_at + 40])
    run.load(saved)
    again = [run.step() for _ in range(saved_at, len(original["q"]))]
    assert all(np.array_equal([r[k] for r in again], original[k][saved_at:]) for k in again[0])
    assert not np.array_equal(episode(Walker(), 3, "push", 2.0)["q"], original["q"])        # and without noise it is another run
