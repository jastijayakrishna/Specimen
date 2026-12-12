"""The README's clip: one H1 push under realistic sensing, played three ways from the same state at the gyro alarm.

The push is chosen by a rule fixed before any picture was seen: the first of Stage P's test seeds, in seed order, on which doing
nothing and the knob response both fall and the learned joint moves stay up. The caption gives how often each outcome happened.

    python -m robot.hero
"""

from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from robot.checkpoint import read_json
from robot.levers import steps
from robot.new_moves import ACT_S, alarm, network, unpack
from robot.new_moves import OUT as STAGE_P
from robot.paths import REPORT
from robot.realistic_search import TEST_STRENGTH, realistic_walker
from robot.selector import menu
from robot.validation import HORIZON
from robot.video import FPS, HEADER, HEIGHT, PAPER, RED, WIDTH, Camera, text
from robot.walker import CTRL_HZ, fallen

SHOWN_S = 4.0
ARMS = (("does nothing", "carry_on", False), ("knob response", "realistic_0", False), ("knob + learned joint moves", "realistic_0", True))


def frames_of(walker: Any, camera: Camera, case: dict[str, Any], theta: list[float]) -> tuple[list[list[np.ndarray]], list[float | None]]:
    options, shown, fell = menu("h1"), [], []
    moves = network(unpack(np.array(theta), "h1"), walker)
    for _, lever, learned in ARMS:
        run = case["run"]
        run.load(case["state"])
        camera.face()
        pictures, fall = [], None
        for k, row in enumerate(steps(run, options[lever], case["felt"], case["command"], min(int(SHOWN_S * CTRL_HZ), HORIZON - run.row))):
            if fall is None and fallen(row["height"], row["tilt"], walker.fall_height):
                fall = (k + 1) / CTRL_HZ
            if learned and k < ACT_S * CTRL_HZ:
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
    out = []
    for i in range(max(map(len, shown))):
        image = Image.new("RGB", (3 * WIDTH, HEADER + HEIGHT), PAPER)
        draw = ImageDraw.Draw(image)
        for side, ((title, _, _), pictures, fall) in enumerate(zip(ARMS, shown, fell, strict=True)):
            image.paste(Image.fromarray(pictures[min(i, len(pictures) - 1)]), (side * WIDTH, HEADER))
            text(draw, (side * WIDTH + WIDTH / 2, HEADER + 30), title, 30)
            if fall is not None and i / FPS >= fall:
                text(draw, (side * WIDTH + WIDTH / 2, HEADER + 110), "FELL", 64, RED)
        text(draw, (20, 28), header[0], 22, anchor="lm")
        text(draw, (20, 72), header[1], 22, anchor="lm")
        text(draw, (3 * WIDTH - 20, 72), f"t = {i / FPS:.2f} s after the alarm", 22, anchor="rm")
        out.append(image.resize((3 * WIDTH // 2, (HEADER + HEIGHT) // 2)).quantize(64, Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))
    camera.renderer.close()
    out = out[::2]
    out[0].save(REPORT / "h1_moves.gif", save_all=True, append_images=out[1:], duration=2000 // FPS, loop=0, optimize=True)
    print("seed", seed, "falls (s after alarm)", fell, "frames", len(out))


if __name__ == "__main__":
    main()
