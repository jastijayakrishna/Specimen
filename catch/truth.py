"""Facts only the simulator knows. Used for training labels and grading, never as detector input."""
import numpy as np

from catch.world import CONTACT_N

FREE, TOUCHING, HOLDING, HOLDING_TOUCHING = 0, 1, 2, 3
STATE_NAMES = ["free", "touching", "holding", "holding-and-touching"]


def contact_state(robot_contact_n, grasp, obj_contact_n, threshold=CONTACT_N):
    """The four contact states of spec 6.4, one per time step.

    robot_contact_n: (T,) contact force between the robot and anything else.
    grasp: (T, n_objects) is each task object grasped?
    obj_contact_n: (T, n_objects) contact force between each object and non-robot bodies.
    """
    robot_contact_n, grasp, obj_contact_n = map(np.asarray, (robot_contact_n, grasp, obj_contact_n))
    holding = grasp.any(axis=1)
    held_touches = (grasp & (obj_contact_n >= threshold)).any(axis=1)
    state = np.where(robot_contact_n >= threshold, TOUCHING, FREE)
    state = np.where(holding, HOLDING, state)
    return np.where(holding & held_touches, HOLDING_TOUCHING, state).astype(np.int8)
