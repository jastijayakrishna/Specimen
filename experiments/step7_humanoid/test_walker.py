"""Tests of the humanoid walker. Run from the repo root: .venv/Scripts/python.exe -I -m pytest experiments/step7_humanoid -q"""
import mujoco
import numpy as np
import pytest

from run import BINS, START, expected_contacts, scores, surprise
from walker import CFG, CTRL_HZ, DEFAULT, FALL_HEIGHT, FALL_TILT, H1_FALL_HEIGHT, NOISE, Episode, Walker, config, episode, fallen, observation


@pytest.fixture(scope="module")
def walker():
    return Walker()


@pytest.fixture(scope="module", params=["g1", "h1"])
def either(request):
    return Walker(request.param)


def test_the_h1_s_config_differs_from_the_g1_s_only_in_its_files_gains_default_angles_and_sizes():
    h1 = config("h1")
    assert {k for k in CFG if CFG[k] != h1[k]} == {"policy_path", "xml_path", "kps", "kds", "default_angles", "num_actions", "num_obs"}
    assert (h1["num_actions"], h1["num_obs"]) == (10, 41) and Walker("h1").model.nu == 10


def test_the_observation_vector_matches_a_hand_built_case():
    qpos, qvel, action = np.zeros(19), np.zeros(18), np.arange(12, dtype=np.float32)
    qpos[3:7] = np.sqrt(0.5), np.sqrt(0.5), 0, 0            # rolled 90 degrees onto its left side: gravity points along the body's -y
    qpos[7:] = DEFAULT
    qpos[10] += 0.1                                         # left knee 0.1 rad past its default angle
    qvel[3:6] = 0.4, 0, -0.8                                # body turn rates, scaled by 0.25
    qvel[6] = 2.0                                           # left hip pitch speed, scaled by 0.05
    obs = observation(qpos, qvel, np.array([0.5, 0, 0], dtype=np.float32), action, t=0.2)       # a quarter of the 0.8 s gait period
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


def test_the_robot_walks_forward_for_20_s_at_the_default_command_without_falling(either):
    walker = either
    walker.reset(np.array([0.5, 0, 0], dtype=np.float32))
    rows = [walker.step() for _ in range(20 * CTRL_HZ)]
    height, tilt = (np.array([r[k] for r in rows]) for k in ("height", "tilt"))
    assert not fallen(height, tilt, walker.fall_height).any()
    assert 0.3 < walker.data.qpos[0] / 20 < 0.7             # forward speed near the 0.5 m/s it was told


def test_the_fall_rule_fires_on_a_low_pelvis_or_a_large_tilt_and_not_on_normal_walking():
    assert not fallen(0.75, 0.1)
    assert fallen(FALL_HEIGHT - 0.01, 0.1) and fallen(0.75, FALL_TILT + 0.01)
    assert not fallen(FALL_HEIGHT + 0.01, FALL_TILT - 0.01)
    assert fallen(H1_FALL_HEIGHT - 0.01, 0.1, H1_FALL_HEIGHT) and not fallen(H1_FALL_HEIGHT + 0.01, 0.1, H1_FALL_HEIGHT)      # the taller H1 walks at 1.03 m


def test_the_push_changes_the_pelvis_velocity_by_the_stated_amount(walker):
    walker.reset(np.array([0.5, 0, 0], dtype=np.float32))
    for _ in range(CTRL_HZ):
        walker.step()
    before, after = np.zeros(6), np.zeros(6)
    pelvis = walker.model.body("pelvis").id
    mujoco.mj_forward(walker.model, walker.data)
    mujoco.mj_objectVelocity(walker.model, walker.data, mujoco.mjtObj.mjOBJ_BODY, pelvis, before, 0)
    walker.push(1.5, np.pi / 2)
    mujoco.mj_forward(walker.model, walker.data)
    mujoco.mj_objectVelocity(walker.model, walker.data, mujoco.mjtObj.mjOBJ_BODY, pelvis, after, 0)
    np.testing.assert_allclose(after - before, [0, 0, 0, 0, 1.5, 0], atol=1e-9)        # turn rates, then velocity, in the world frame


def test_the_same_seed_gives_the_same_run_and_another_seed_a_different_one(walker):
    a, b, c = episode(walker, 7, "push", 1.0), episode(walker, 7, "push", 1.0), episode(walker, 8, "push", 1.0)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["q"], c["q"])


def test_a_mishap_free_run_and_a_mishap_run_of_one_seed_are_the_same_until_the_mishap(walker):
    clean, slip, weak = episode(walker, 3), episode(walker, 3, "slip", 0.05), episode(walker, 3, "weak", 0.1)
    at = slip["mishap_row"]
    assert at == weak["mishap_row"] and 2 * CTRL_HZ <= at < 6 * CTRL_HZ
    for run in (slip, weak):
        assert np.array_equal(run["q"][:at], clean["q"][:at]) and not np.array_equal(run["q"], clean["q"])
    share = lambda run: (np.abs(run["torque"][at + 1:]) / walker.torque_limit[1:, 1]).max(axis=0)       # each joint's largest torque, as a share of its limit
    assert share(clean).min() > 0.1 and np.isclose(share(weak).min(), 0.1)
    assert np.array_equal(episode(walker, 3)["q"], clean["q"])      # the slippery floor and the weak joint are put right for the next run


def test_the_mismatch_score_is_0_while_the_feet_follow_the_clock_and_climbs_to_1_when_no_foot_comes_down():
    phase = np.tile(np.arange(BINS) / BINS, 6)[None]                    # one run of six gait cycles
    force = 300.0 * np.stack([phase < 0.5, phase >= 0.5], axis=-1)      # left foot down for the first half of each cycle, right for the second
    log = {"phase": phase, "foot_force": force, "gyro": np.zeros((1, 240, 3)), "tilt": np.zeros((1, 240)), "felt_v": np.zeros((1, 240, 3))}
    expected = expected_contacts(log)
    assert scores(log, expected)["mismatch"][0, START:].max() == 0
    force[0, 200:] = 0
    mismatch = scores(log, expected)["mismatch"][0]
    assert mismatch[199] == 0 and mismatch[200] == 0.1 and mismatch[209:].min() == 1       # a mean over 10 rows


def test_the_tempo_sets_how_fast_the_gait_clock_runs_and_the_feet_follow_it(walker):
    def left_foot_landings(tempo):
        walker.reset(np.array([0.5, 0, 0], dtype=np.float32))
        walker.tempo = tempo
        rows = [walker.step() for _ in range(6 * CTRL_HZ)]
        np.testing.assert_allclose([r["phase"] for r in rows[:3]], np.arange(1, 4) * tempo * 0.002 / 0.8)
        down = np.array([r["foot_force"][0] > 1 for r in rows[2 * CTRL_HZ:]])
        return int(np.sum(down[1:] & ~down[:-1]))
    assert left_foot_landings(10) == 5 and left_foot_landings(15) in (7, 8)         # 4 s of a 0.8 s cycle, then of a 0.53 s cycle


def test_stiffness_scales_the_joint_torques_and_crouch_lowers_the_pelvis(walker):
    def height_after_2_s(**levers):
        walker.reset(np.zeros(3, dtype=np.float32))
        for k, v in levers.items():
            setattr(walker, k, v)
        for _ in range(2 * CTRL_HZ):
            walker.step()
        return walker.data.qpos[2]
    assert height_after_2_s(crouch=1.0) < height_after_2_s() - 0.02
    walker.reset(np.zeros(3, dtype=np.float32))
    walker.stiffness = 0.0
    walker.step()
    assert not walker.data.ctrl.any()


def test_the_legs_feel_the_pelvis_velocity_while_walking_and_a_push_in_its_own_step(either):
    walker = either
    true = lambda: walker.data.xmat[1].reshape(3, 3).T @ walker.data.qvel[:3]
    felt = lambda row: walker.felt_velocity(row["q"], row["qd"], row["gyro"], row["foot_force"])
    run, errors = Episode(walker, 1, "push", 2.0), []                   # this push comes at 5.8 s
    for n in range(run.at + 1):
        before = true()
        row = run.step()
        if n >= START:
            errors.append(felt(row) - true())
            assert np.array_equal(row["felt_v"], felt(row))
    assert np.median(np.abs(errors[:-1]), axis=0).max() < 0.02          # m/s, before the push
    assert np.linalg.norm(true() - before) > 1.9 and np.abs(errors[-1]).max() < 0.3     # the 2 m/s push is felt in the control step it lands in
    walker.reset(np.zeros(3, dtype=np.float32))
    walker.data.qpos[2] += 1                                            # dropped from a metre up: no foot down
    row = walker.step()
    assert felt(row) is None and not row["felt_v"].any()                # in the air the row keeps the last velocity felt: none yet


def test_the_velocity_score_is_0_while_each_stride_repeats_the_last_and_rises_when_the_velocity_jumps():
    felt = np.zeros((1, 400, 3))
    felt[0, :, 0] = 0.5 + 0.1 * np.sin(2 * np.pi * np.arange(400) / BINS)       # a steady walk: the same every gait cycle of 40 rows
    score = surprise(felt)[0]
    assert np.isneginf(score[:START]).all() and np.abs(score[START:]).max() < 1e-12
    felt[0, 300:, 1] += 0.9                                                     # shoved sideways at row 300
    score = surprise(felt)[0]
    np.testing.assert_allclose(score[[299, 300, 302, 339, 340, 342]], [0, 0.3, 0.9, 0.9, 0.6, 0], atol=1e-12)      # a mean over 3 rows; a cycle later the new velocity is the expected one


@pytest.mark.parametrize("mishap, strength", [("weak", 0.1), ("slip", 0.05), ("push", 2.0)])
def test_restoring_a_saved_state_and_carrying_on_reproduces_the_rest_of_the_original_run_exactly(either, mishap, strength):
    walker = either
    original = episode(walker, 3, mishap, strength)
    for saved_at in (original["mishap_row"] - 20, original["mishap_row"] + 5):      # before the mishap strikes and after
        run = Episode(walker, 3, mishap, strength)
        for _ in range(saved_at):
            run.step()
        saved = run.save()
        walker.cmd, walker.tempo, walker.stiffness, walker.crouch = np.array([-1, 1, 1], dtype=np.float32), 20, 1.5, 1.0     # another future from the same state
        strayed = [run.step() for _ in range(100)]
        assert not np.array_equal([r["q"] for r in strayed], original["q"][saved_at:saved_at + 100])
        run.load(saved)
        again = [run.step() for _ in range(saved_at, len(original["q"]))]
        assert all(np.array_equal([r[k] for r in again], original[k][saved_at:]) for k in again[0])


def test_sensor_noise_is_in_what_the_robot_reads_and_never_in_the_truth_it_is_judged_by():
    noisy, run = Walker(noise=1.0), None
    run = Episode(noisy, 3)
    gaps = {k: [] for k in ("q", "qd", "gyro")}
    for _ in range(10 * CTRL_HZ):
        row, d = run.step(), noisy.data
        for k, true in (("q", d.qpos[7:]), ("qd", d.qvel[6:]), ("gyro", d.qvel[3:6])):
            gaps[k].append(np.abs(row[k] - true).max())
        qw, qx, qy, qz = d.qpos[3:7]
        assert row["height"] == d.qpos[2] and np.isclose(row["tilt"], np.arccos(2 * (qw * qw + qz * qz) - 1), atol=1e-4)       # single precision; the noise is 0.05
    for k, limit in (("q", NOISE[0]), ("qd", NOISE[1]), ("gyro", NOISE[2])):       # uniform within the trained range, and using most of it
        assert 0.8 * limit < max(gaps[k]) <= limit
    assert not fallen(row["height"], row["tilt"])                       # the policy was trained with this much noise: it still walks


def test_a_restored_state_meets_the_same_sensor_noise_again():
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
