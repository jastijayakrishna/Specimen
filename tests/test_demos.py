from catch.demos import MODES, pick_control_mode, time_limit


def test_modes_are_in_the_specs_order_of_preference():
    assert MODES == ("pd_ee_delta_pos", "pd_ee_delta_pose", "pd_joint_delta_pos")


def test_first_mode_that_replays_well_enough_is_chosen():
    rates = {"pd_ee_delta_pos": 0.62, "pd_ee_delta_pose": 0.95, "pd_joint_delta_pos": 1.0}
    assert pick_control_mode(rates) == "pd_ee_delta_pose"


def test_exactly_ninety_percent_is_enough():
    assert pick_control_mode({"pd_ee_delta_pos": 0.9}) == "pd_ee_delta_pos"


def test_no_mode_is_chosen_when_none_replays_well_enough():
    assert pick_control_mode({"pd_ee_delta_pos": 0.5, "pd_ee_delta_pose": 0.89}) is None


def test_mode_that_was_not_tried_is_skipped():
    assert pick_control_mode({"pd_joint_delta_pos": 0.93}) == "pd_joint_delta_pos"


def test_time_limit_is_twice_the_mean_demo_length_rounded_up():
    assert time_limit([78, 79]) == 157
    assert time_limit([50, 50]) == 100


def test_too_few_demos_cannot_fill_one_training_batch():
    # The recipe drops incomplete batches, so with fewer samples than one batch it waits forever (seen 2026-11-10).
    from catch.demos import fills_a_batch
    assert not fills_a_batch([75, 75])
    assert fills_a_batch([75] * 5)
    assert fills_a_batch([257]) and not fills_a_batch([256])      # each demo of length L gives L - 1 samples
