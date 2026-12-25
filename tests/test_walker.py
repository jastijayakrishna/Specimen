"""Tests of the humanoid walker. Run from the repo root with python -m pytest -q."""

from pathlib import Path

import numpy as np
import pytest

from robot.core import START
from robot.paths import GYM
from robot.walker import (
    CTRL_HZ,
    FALL_HEIGHT,
    FALL_TILT,
    FORCE_ROWS,
    H1_FALL_HEIGHT,
    NOISE,
    PINNED,
    Episode,
    NoWalkers,
    Walker,
    config,
    fallen,
    observation,
    verify,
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
def test_the_legs_feel_the_pelvis_velocity_while_walking_and_nothing_new_in_the_air(either: Walker) -> None:
    walker_inst = either

    def true() -> np.ndarray:
        return walker_inst.data.xmat[1].reshape(3, 3).T @ walker_inst.data.qvel[:3]

    def felt(row: dict) -> np.ndarray | None:
        return walker_inst.felt_velocity(row["q"], row["qd"], row["gyro"], row["foot_force"])

    run, errors = Episode(walker_inst, 1), []
    for n in range(5 * CTRL_HZ):
        row = run.step()
        if n >= START:
            f = felt(row)
            assert f is not None and np.array_equal(row["felt_v"], f)
            errors.append(f - true())
    assert np.median(np.abs(errors), axis=0).max() < 0.02               # m/s
    walker_inst.reset(np.zeros(3, dtype=np.float32))
    walker_inst.data.qpos[2] += 1                                            # dropped from a metre up: no foot down
    row = walker_inst.step()
    assert felt(row) is None and not row["felt_v"].any()                # in the air the row keeps the last velocity felt: none yet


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


def test_another_version_of_unitree_s_files_or_none_is_refused(tmp_path: Path) -> None:
    with pytest.raises(NoWalkers, match="README"):
        verify(tmp_path)
    verify()
    for name in PINNED:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes((GYM / name).read_bytes())
    verify(tmp_path)
    changed = tmp_path / "deploy/pre_train/h1/motion.pt"
    changed.write_bytes(changed.read_bytes()[:-1])
    with pytest.raises(ValueError, match="not the version"):
        verify(tmp_path)


def ran(walker: Walker, seed: int, strength: float | None = None) -> tuple[Episode, np.ndarray]:
    run = Episode(walker, seed, strength)
    return run, np.array([run.step()["q"] for _ in range(320)])


@pytest.mark.sim
def test_the_same_seed_gives_the_same_run_and_a_push_changes_nothing_before_it_comes(walker: Walker) -> None:
    (run, pushed), quiet = ran(walker, 7, 1.0), ran(walker, 7)[1]
    assert np.array_equal(ran(walker, 7, 1.0)[1], pushed) and not np.array_equal(ran(walker, 8, 1.0)[1], pushed)
    assert 2 * CTRL_HZ <= run.at < 6 * CTRL_HZ
    assert np.array_equal(pushed[: run.at], quiet[: run.at]) and not np.array_equal(pushed, quiet)


@pytest.mark.sim
def test_a_push_is_a_force_of_the_stated_impulse_in_the_seed_s_direction(walker: Walker) -> None:
    run, given = Episode(walker, 7, 1.5), np.zeros(2)

    def add(w: Walker) -> None:
        given[:] += w.data.xfrc_applied[1, :2] * w.model.opt.timestep

    walker.observer = add
    try:
        for _ in range(run.at + FORCE_ROWS + 5):
            run.step(observe=False)
    finally:
        walker.observer = None
    assert np.allclose(given, 1.5 * walker.push_mass * np.array([np.cos(run.angle), np.sin(run.angle)]))


@pytest.mark.sim
def test_stiffness_scales_the_joint_torques(walker: Walker) -> None:
    walker.reset(np.zeros(3, dtype=np.float32))
    walker.stiffness = 0.0
    walker.step()
    assert not walker.data.ctrl.any()
