"""The README's clip: one H1 push under realistic sensing, played three ways from the same state at the gyro alarm.

The push is chosen by a rule fixed before any picture was seen: the first of Stage P's test seeds, in seed order, on which doing
nothing and the knob response both fall and the learned joint moves stay up. The caption gives how often each outcome happened.

    python -m robot.recovery.hero
"""

from typing import Any

import numpy as np

from robot.checkpoint import read_json
from robot.core import HORIZON, MOVE_ROWS, TEST_STRENGTH, Alarm, alarm, network, realistic_walker, steps
from robot.recovery.new_moves import OUT as STAGE_P
from robot.recovery.new_moves import unpack
from robot.recovery.selector import menu
from robot.recovery.video import FPS, Camera, gif
from robot.walker import CTRL_HZ, fallen

SHOWN_S = 4.0
ARMS = (("does nothing", "carry_on", False), ("knob response", "realistic_0", False), ("knob + learned joint moves", "realistic_0", True))


def frames_of(walker: Any, camera: Camera, case: Alarm, theta: list[float]) -> tuple[list[list[np.ndarray]], list[float | None]]:
    options, shown, fell = menu("h1"), [], []
    moves = network(unpack(np.array(theta), "h1"), walker)
    for _, lever, learned in ARMS:
        run = case.run
        run.load(case.state)
        camera.face()
        pictures, fall = [], None
        for k, row in enumerate(steps(run, options[lever], case.felt, case.command, min(int(SHOWN_S * CTRL_HZ), HORIZON - run.row))):
            if fall is None and fallen(row["height"], row["tilt"], walker.fall_height):
                fall = (k + 1) / CTRL_HZ
            if learned and k < MOVE_ROWS:
                walker.target = walker.target + moves(row, k + 1).astype(np.float32)
            if k % (CTRL_HZ // FPS) == 0:
                pictures.append(camera.picture())
        shown.append(pictures)
        fell.append(fall)
    return shown, fell


def main() -> None:
    stage_p = read_json(STAGE_P)["h1"]
    rows = stage_p["test"]["rows"]
    seed = next(r["seed"] for r in rows if r["knob"] and not r["learned"] and r["alarm"] is not None)
    saved, caused = sum(r["knob"] and not r["learned"] for r in rows), sum(r["learned"] and not r["knob"] for r in rows)
    walker, gyro = realistic_walker("h1")
    case = alarm(walker, gyro, seed, TEST_STRENGTH["h1"])
    assert case is not None
    camera = Camera(walker)
    shown, fell = frames_of(walker, camera, case, stage_p["theta"])
    assert fell[0] is not None and fell[1] is not None and fell[2] is None, (seed, fell)
    header = (f"Unitree H1, push of {TEST_STRENGTH['h1']} m/s, estimated contact and sensor noise: the same state at the gyro alarm, three ways",
              f"Of 512 test pushes, the learned moves saved {saved} the knob response lost and lost {caused} it saved")
    camera.renderer.close()
    frames = gif("h1_moves", [title for title, _, _ in ARMS], shown, fell, header, 72)
    print("seed", seed, "falls (s after alarm)", fell, "frames", frames)


if __name__ == "__main__":
    main()
