import h5py
import numpy as np

from catch.sense.observer import momentum_observer
from experiments.step6_real_robot.detect import gripper_state
from experiments.step6_real_robot.fr3 import GRAVITY, GravityArmModel, fr3
from experiments.step6_real_robot.reassemble import free_rows, load

POSE = np.array([[-0.04, -0.77, -0.08, -2.38, -0.05, 1.57, 0.69]])


def test_a_level_two_kilogram_rod_held_half_a_metre_out_needs_9_81_nm_and_none_when_it_hangs():
    eye, zero = np.eye(3).tolist(), [0.0, 0.0, 0.0]
    rod = GravityArmModel({
        "names": ["base", "rod"], "parent": [-1, 0], "jtype": ["fixed", "revolute"], "qidx": [-1, 0],
        "p_pj": [zero, zero], "R_pj": [eye, eye], "p_cj": [zero, zero], "R_cj": [eye, eye],     # turns about x
        "mass": [0.0, 2.0], "com": [zero, [0.0, 0.5, 0.0]], "inertia": [np.zeros((3, 3)).tolist()] * 2})
    tau = rod.gravity_torque(np.array([[0.0], [-np.pi / 2]]))
    assert np.allclose(tau[:, 0], [2.0 * 9.81 * 0.5, 0.0])
    assert np.allclose(tau[:, 1:], 0.0)


def test_the_fr3_gravity_torque_is_the_slope_of_its_potential_energy():
    model = fr3()

    def energy(q):
        fk = model.fk(q)
        return sum(m * GRAVITY * (fk["pos"][i] + fk["rot"][i] @ model.com[i])[0, 2] for i, m in enumerate(model.mass))

    slope = [(energy(POSE + 1e-6 * np.eye(7)[j]) - energy(POSE - 1e-6 * np.eye(7)[j])) / 2e-6 for j in range(7)]
    assert np.allclose(model.gravity_torque(POSE)[0], slope, atol=1e-6)


def test_at_the_zero_pose_the_fr3_hand_point_is_88_mm_forward_and_752_mm_up():
    # up 0.333 + 0.316 + 0.384 to joint 6, then down 0.107 to the flange and 0.174 to the hand point
    assert np.allclose(fr3().fk(np.zeros((1, 7)))["tcp_pos"][0], [0.088, 0.0, 0.752])


def test_a_kilogram_50_mm_out_from_the_fr3_flange_adds_its_weight_times_its_reach_to_the_gravity_torque():
    bent = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, np.pi / 2, 0.0]])      # joint 6 turns the flange to face forward
    added = fr3(tool_mass=1.0, tool_com=(0.0, 0.0, 0.05)).gravity_torque(bent) - fr3().gravity_torque(bent)
    # the mass is then 0.107 + 0.05 m forward of joints 2 and 6 and 0.0825 m less of joint 4; all three turn about y
    assert np.allclose(added[0], [0.0, -0.157 * GRAVITY, 0.0, 0.0745 * GRAVITY, 0.0, 0.157 * GRAVITY, 0.0])


def test_an_fr3_held_still_against_gravity_feels_only_the_torque_added_from_outside():
    model = fr3()
    q, qd = np.repeat(POSE, 100, axis=0), np.zeros((100, 7))
    outside = np.array([0.0, 1.0, 0.0, -2.0, 0.0, 0.0, 0.5])
    est = momentum_observer(model, q, qd, model.gravity_torque(q) - outside, dt=0.01, gain=50.0)
    assert np.allclose(est[-1], outside, atol=1e-3)
    assert np.allclose(model.mass_times(q, qd), 0.0)


def write_recording(path):
    """One second at about 1 kHz with uneven stamps: joint 1 at angle t, torque 2t, fingers 0.01 and 0.02."""
    rng = np.random.default_rng(0)
    t = 100.0 + np.sort(rng.uniform(0.0, 1.0, 1000))
    t[[0, -1]] = 100.0, 101.0
    ramp = np.zeros((1000, 7))
    ramp[:, 0] = t - 100.0
    with h5py.File(path, "w") as f:
        for name, x in (("joint_positions", ramp), ("joint_velocities", np.ones((1000, 7))), ("joint_efforts", 2 * ramp),
                        ("gripper_positions", np.tile([0.01, 0.02], (1000, 1))),
                        ("compensated_base_force", np.tile([0.0, 0.0, 3.0], (1000, 1)))):
            f[f"robot_state/{name}"] = x
            f[f"timestamps/{name}"] = t
        for i, (start, end, success, text) in enumerate([(100.0, 100.5, True, "No action."), (100.5, 101.0, False, "Pick USB.")]):
            f[f"segments_info/{i}/start"], f[f"segments_info/{i}/end"] = start, end
            f[f"segments_info/{i}/success"], f[f"segments_info/{i}/text"] = success, text


def test_a_recording_loads_on_a_100_hz_grid_with_torque_averaged_over_each_step(tmp_path):
    write_recording(tmp_path / "r.h5")
    r = load(tmp_path / "r.h5")
    assert r["q"].shape == r["qd"].shape == r["joint_torque"].shape == (100, 7)
    steps_end = 0.01 * np.arange(1, 101)
    assert np.allclose(r["q"][:, 0], steps_end, atol=1e-9)
    assert np.allclose(r["joint_torque"][:, 0], 2 * (steps_end - 0.005), atol=1e-9)      # the mean of 2t over the step
    assert np.allclose(r["width"], 0.03)
    assert np.allclose(r["wrist_force"], [0.0, 0.0, 3.0])


def test_a_recording_lists_its_segments_as_row_ranges_with_action_and_outcome(tmp_path):
    write_recording(tmp_path / "r.h5")
    assert load(tmp_path / "r.h5")["segments"] == [(0, 50, "No action.", True), (50, 100, "Pick USB.", False)]


def test_free_rows_are_those_with_no_wrist_force_for_a_margin_on_both_sides():
    force = np.zeros((100, 3))
    force[50] = [0.0, 3.0, 4.0]
    free = free_rows(force, limit=2.0, margin=10)
    assert not free[40:61].any()
    assert free[:40].all() and free[61:].all()


def test_the_gripper_counts_as_closing_once_under_fully_open_and_as_holding_after_half_a_second_still_on_something():
    width = np.concatenate([np.full(100, 0.08), np.full(20, 0.066), np.full(150, 0.03), np.full(30, 0.08)])
    closing, holding = gripper_state(width)
    assert closing.tolist() == [False] * 100 + [True] * 170 + [False] * 30
    assert holding.tolist() == [False] * 170 + [True] * 100 + [False] * 30
    assert not gripper_state(np.concatenate([np.full(100, 0.08), np.zeros(200)]))[1].any()
