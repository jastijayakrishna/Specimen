"""Lay out the 30 Hz port of REASSEMBLE like the original recordings, so experiments.step6_real_robot.reassemble.load reads both.

The port (huggingface.co/datasets/robot-lev/reassemble, revision 37d242d3532fb17b6f749a26dad6d7aaacf810cd) is a
third party's copy with every recording's robot signals in 450 MB; the original needs 55 GiB at 0.2 MB/s.
Each of its frames is one original sample, the one nearest a tick of an even 30 Hz clock (checked in NOTES.md).

Reads data/reassemble/hf_port/{splits.json, tasks.parquet, file-00*.parquet}, writes data/reassemble/port/.
Needs pyarrow, which the project environment lacks:

    <python with pyarrow and h5py> -m experiments.step6_real_robot.port
"""
import json

import h5py
import numpy as np
import pyarrow.parquet as pq

from experiments.step6_real_robot.fetch import DATA

SOURCE = DATA / "hf_port"
FPS = 30


def column(table, name, width):
    return table[name].combine_chunks().flatten().to_numpy().reshape(-1, width)


def convert():
    names = {int(k): v["recording"] for k, v in json.loads((SOURCE / "splits.json").read_text()).items()}
    tasks = {row["task_index"]: row["task"] for row in pq.read_table(SOURCE / "tasks.parquet").to_pylist()}
    (DATA / "port").mkdir(exist_ok=True)
    for file in sorted(SOURCE.glob("file-*.parquet")):
        table = pq.read_table(file)
        state = column(table, "observation.state", 36)
        signals = {"joint_positions": state[:, :7], "joint_velocities": state[:, 7:14], "joint_efforts": state[:, 14:21],
                   "gripper_positions": column(table, "observation.state.gripper_position", 2),
                   "compensated_base_force": column(table, "observation.force.base", 3)}
        episode, segment, task = (table[k].to_numpy() for k in ("episode_index", "segment.index", "task_index"))
        success = table["segment.success"].to_numpy(zero_copy_only=False)
        t = table["frame_index"].to_numpy() / FPS
        for e in np.unique(episode):
            rows = np.flatnonzero(episode == e)
            with h5py.File(DATA / "port" / f"{names[e]}.h5", "w") as f:
                for name, x in signals.items():
                    f[f"robot_state/{name}"] = x[rows]
                    f[f"timestamps/{name}"] = t[rows]
                for i in np.unique(segment[rows]):
                    first, last = rows[segment[rows] == i][[0, -1]]
                    group = f.create_group(f"segments_info/{i}")
                    group["start"], group["end"] = t[first], t[last] + 1 / FPS
                    group["success"], group["text"] = success[first], tasks[task[first]]


if __name__ == "__main__":
    convert()
