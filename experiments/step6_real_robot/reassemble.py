"""REASSEMBLE recordings (TU Wien, RSS 2025) the way Catch reads a robot: rows at 100 Hz.

Row k holds the joint state at the end of step k and the mean joint torque during that step,
which is how catch/sense/observer.py defines the simulator's readout.
"""
import h5py
import numpy as np

from catch.world import SIM_HZ


def at(grid, t, x):
    """Each column of x, linear between its samples, read at the grid times."""
    return np.stack([np.interp(grid, t, column) for column in x.T], axis=1)


def step_means(grid, t, x):
    """Mean of each column of x, linear between its samples, over each step between grid times."""
    area = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(0.5 * (x[1:] + x[:-1]) * np.diff(t)[:, None], axis=0)])
    i = np.searchsorted(t, grid, side="right") - 1
    area_at_grid = area[i] + 0.5 * (x[i] + at(grid, t, x)) * (grid - t[i])[:, None]
    return np.diff(area_at_grid, axis=0) * SIM_HZ


def load(path) -> dict:
    """One recording: joint state, joint torque, gripper width, wrist force (base frame) and its segments.

    Each segment is (first row, row after the last, the action as spoken, whether it succeeded).
    """
    with h5py.File(path) as f:
        state, stamps = f["robot_state"], f["timestamps"]
        t, t_force = stamps["joint_positions"][:], stamps["compensated_base_force"][:]
        start, end = max(t[0], t_force[0]), min(t[-1], t_force[-1])
        grid = start + np.arange(int((end - start) * SIM_HZ) + 1) / SIM_HZ
        groups = [f["segments_info"][k] for k in sorted(f["segments_info"], key=int)]
        return {
            "q": at(grid[1:], t, state["joint_positions"][:]),
            "qd": at(grid[1:], t, state["joint_velocities"][:]),
            "joint_torque": step_means(grid, t, state["joint_efforts"][:]),
            "width": at(grid[1:], t, state["gripper_positions"][:]).sum(axis=1),
            "wrist_force": step_means(grid, t_force, state["compensated_base_force"][:]),
            "segments": [(*np.searchsorted(grid[1:], [g["start"][()], g["end"][()]], side="right").tolist(),
                          g["text"][()].decode(), bool(g["success"][()])) for g in groups],
        }


def free_rows(wrist_force, limit, margin):
    """Rows where the arm moves freely: wrist force under `limit` N from `margin` rows before to `margin` after."""
    touching = np.linalg.norm(wrist_force, axis=1) >= limit
    return np.convolve(touching, np.ones(2 * margin + 1), "same") == 0
