import numpy as np

from catch.truth import FREE, HOLDING, HOLDING_TOUCHING, TOUCHING, contact_state


def state(robot_n, grasp, obj_n):
    return contact_state(np.array([robot_n]), np.array([grasp]), np.array([obj_n]))[0]


def test_free_when_nothing_is_touched():
    assert state(0.0, [False], [0.0]) == FREE


def test_contact_below_half_a_newton_does_not_count():
    assert state(0.49, [False], [3.0]) == FREE


def test_touching_when_contact_without_grasp():
    assert state(0.5, [False], [3.0]) == TOUCHING


def test_holding_when_grasped_object_touches_nothing_else():
    assert state(20.0, [True], [0.2]) == HOLDING


def test_holding_and_touching_when_grasped_object_rests_on_something():
    assert state(20.0, [True], [0.6]) == HOLDING_TOUCHING


def test_only_the_grasped_object_decides_between_the_two_holding_states():
    assert state(20.0, [True, False], [0.0, 5.0]) == HOLDING
