"""Clips of the fixes: one fresh test push per fix, played from the same state at the alarm without the fix and with it.

Each push is chosen by a rule fixed before any picture was seen: the first test seed, in seed order, on which only the fix stays up.
Every panel's outcome over the whole run must match the one recorded in the stage's trials, or the program stops.

    python -m robot.clips
"""

import gzip
import json
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from robot.arm_moves import OUT as STAGE_W
from robot.arm_moves import TRIALS as W_TRIALS
from robot.arm_moves import arm_targets, armed
from robot.arm_moves import unpack as arm_unpack
from robot.checkpoint import read_json
from robot.core import HORIZON, MOVE_ROWS, Alarm, limited, realistic_walker, steps
from robot.delay_moves import OUT as STAGE_U
from robot.delay_moves import TESTS as U_TESTS
from robot.delay_moves import TRIALS as U_TRIALS
from robot.gate import DEFAULT, gated, practice
from robot.gate import OUT as STAGE_V
from robot.gate import TRIALS as V_TRIALS
from robot.handback import handback
from robot.new_moves import OUT as STAGE_P
from robot.new_moves import alarm, network, unpack
from robot.paths import REPORT
from robot.realistic_search import TEST_STRENGTH
from robot.second_recovery import OUT as STAGE_Z
from robot.second_recovery import TRIALS as Z_TRIALS
from robot.second_recovery import lean
from robot.selector import ensemble, menu
from robot.video import FPS, HEADER, HEIGHT, PAPER, RED, WIDTH, Camera, text
from robot.walker import CTRL_HZ, Walker, fallen

Play = Callable[[Alarm], Iterator[dict[str, Any]]]


def moves(base: tuple[Any, ...], move: Any = None) -> Play:
    """The recovery from the alarm, with joint-target offsets for MOVE_ROWS rows (as core.respond)."""

    def play(case: Alarm) -> Iterator[dict[str, Any]]:
        run = case.run
        for k, row in enumerate(steps(run, base, case.felt, case.command, HORIZON - run.row)):
            yield row
            if move is not None and k < MOVE_ROWS:
                run.walker.target = run.walker.target + move(row, k + 1).astype(np.float32)

    return play


def second(choice: tuple[Any, ...], default: tuple[Any, ...], level: float | None) -> Play:
    """As second_recovery.recover."""

    def play(case: Alarm) -> Iterator[dict[str, Any]]:
        run, back = case.run, handback(choice)
        for k, row in enumerate(steps(run, choice, case.felt, case.command, HORIZON - run.row)):
            yield row
            if level is not None and k >= back and lean(row) > level:
                yield from steps(run, default, row["felt_v"].copy(), case.command, HORIZON - run.row)
                return

    return play


def arms(base: tuple[Any, ...], layers: list[np.ndarray] | None) -> Play:
    """As arm_moves.recover."""

    def play(case: Alarm) -> Iterator[dict[str, Any]]:
        walker = case.run.walker
        for k, row in enumerate(steps(case.run, base, case.felt, case.command, HORIZON - case.run.row)):
            yield row
            if layers is not None and k <= MOVE_ROWS:
                walker.arm_target = arm_targets(layers, row, walker, k + 1) if k < MOVE_ROWS else np.zeros_like(walker.arm_target)

    return play


def film(walker: Walker, camera: Camera, case: Alarm, play: Play, shown_s: float) -> tuple[list[np.ndarray], float | None]:
    """Pictures of the first shown_s seconds, and the fall's time after the alarm over the whole run (None: upright)."""
    case.run.load(case.state)
    camera.face()
    pictures, fall = [], None
    for k, row in enumerate(play(case)):
        if k < shown_s * CTRL_HZ and k % (CTRL_HZ // FPS) == 0:
            pictures.append(camera.picture())
        if fallen(row["height"], row["tilt"], walker.fall_height):
            fall = (k + 1) / CTRL_HZ
            break
    return pictures, fall


def clip(name: str, walker: Walker, case: Alarm, panels: list[tuple[str, Play, bool]], header: tuple[str, str]) -> None:
    """A GIF of the panels side by side. Each panel: its title, how it plays, and whether the trials recorded a fall."""
    camera = Camera(walker)
    falls = [film(walker, camera, case, play, 0)[1] for _, play, _ in panels]
    assert [f is not None for f in falls] == [fell for *_, fell in panels], (name, falls)
    shown_s = min(max(f for f in falls if f is not None) + 1.0, (HORIZON - case.row - 1) / CTRL_HZ)
    shown = [film(walker, camera, case, play, shown_s)[0] for _, play, _ in panels]
    camera.renderer.close()
    out = []
    for i in range(max(map(len, shown))):
        image = Image.new("RGB", (len(panels) * WIDTH, HEADER + HEIGHT), PAPER)
        draw = ImageDraw.Draw(image)
        for side, ((title, *_), pictures, fall) in enumerate(zip(panels, shown, falls, strict=True)):
            image.paste(Image.fromarray(pictures[min(i, len(pictures) - 1)]), (side * WIDTH, HEADER))
            text(draw, (side * WIDTH + WIDTH / 2, HEADER + 30), title, 30)
            if fall is not None and i / FPS >= fall:
                text(draw, (side * WIDTH + WIDTH / 2, HEADER + 110), "FELL", 64, RED)
        text(draw, (20, 28), header[0], 22, anchor="lm")
        text(draw, (20, 72), header[1], 22, anchor="lm")
        text(draw, (len(panels) * WIDTH - 20, HEADER + HEIGHT - 30), f"t = {i / FPS:.2f} s after the alarm", 22, anchor="rm")
        out.append(image.resize((len(panels) * WIDTH // 2, (HEADER + HEIGHT) // 2)).quantize(64, Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))
    out = out[::2]
    out[0].save(REPORT / f"{name}.gif", save_all=True, append_images=out[1:], duration=2000 // FPS, loop=0, optimize=True)
    print(name, "falls (s after the alarm)", falls, "frames", len(out))


def trials(path: Any) -> Any:
    return json.loads(gzip.decompress(path.read_bytes()))


def delay() -> None:
    rows = trials(U_TRIALS)["delay"]
    seed = next(r["seed"] for r in rows if r["alarm"] is not None and r["stage_p"] and not r["stage_u"])
    stage = U_TESTS["delay"][0]
    walker = limited(stage.lag)
    case = alarm(walker, read_json(stage.out)["calibration"]["gyro"], seed, TEST_STRENGTH["h1"])
    assert case is not None
    base, result = menu("h1")["realistic_0"], read_json(STAGE_U)["delay"]["stage_u_vs_stage_p"]
    panels = [("moves learned without delay", moves(base, network(unpack(np.array(read_json(STAGE_P)["h1"]["theta"]), "h1"), walker)), True),
              ("moves learned with the delay", moves(base, network(unpack(np.array(read_json(STAGE_U)["theta"]), "h1"), walker)), False)]
    clip("fix_delay", walker, case, panels, (f"Unitree H1, push of {TEST_STRENGTH['h1']} m/s, torque limits and a 20 ms motor delay: the same state at the alarm, two ways",
                                             f"Of 2,048 test pushes under the delay, the moves learned with it saved {result['falls_prevented']} that the old moves lost and lost {result['falls_caused']} they saved"))


def gate() -> None:
    rows, names, levers = trials(V_TRIALS)["rows"], list(menu("h1")), menu("h1")
    x, y, model = practice()
    predict, margin = ensemble(x, y, model), read_json(STAGE_V)["margin"]["margin"]
    seed, picks = None, None
    for r in rows:
        if r["alarm"] is None:
            continue
        p = predict(np.array([r["x"]], np.float32))
        ungated, kept = names[int(p.argmin(1)[0])], names[int(gated(p, margin)[0])]
        if r["falls"][ungated] is not None and r["falls"][kept] is None:
            seed, picks = r["seed"], (ungated, kept)
            break
    assert seed is not None and picks is not None
    walker, gyro = realistic_walker("h1")
    case = alarm(walker, gyro, seed, TEST_STRENGTH["h1"])
    assert case is not None
    result = read_json(STAGE_V)
    panels = [(f"choice on thin evidence: {picks[0]}", moves(levers[picks[0]]), True), (f"choice on clear evidence: {picks[1]}", moves(levers[picks[1]]), False)]
    clip("fix_gate", walker, case, panels, (f"Unitree H1, push of {TEST_STRENGTH['h1']} m/s, sensor noise: the same state at the alarm, two choices",
                                            f"Of 2,048 test pushes, switching only on clear evidence cut the falls the choice caused from {result['caused']['ungated']} to {result['caused']['gated']}"))


def second_recovery() -> None:
    rows, levers = trials(Z_TRIALS), menu("h1")
    row = next(r for r in rows if r["alarm"] is not None and r["choice"] is not None and r["choice_second"] is None)
    walker, gyro = realistic_walker("h1")
    case = alarm(walker, gyro, row["seed"], TEST_STRENGTH["h1"])
    assert case is not None
    result = read_json(STAGE_Z)
    level, choice = result["calibration"]["lean"], levers[row["pick"]]
    panels = [("first recovery only", second(choice, levers[DEFAULT], None), True), ("+ second recovery when it still leans", second(choice, levers[DEFAULT], level), False)]
    test = result["second_vs_without"]["choice"]
    clip("fix_second_recovery", walker, case, panels, (f"Unitree H1, push of {TEST_STRENGTH['h1']} m/s, sensor noise: the same state at the alarm, two ways",
                                                       f"Of 2,048 test pushes, the second recovery saved {test['falls_prevented']} falls after hand-back and caused {test['falls_caused']}"))


def arm_moves() -> None:
    rows = trials(W_TRIALS)
    seed = next(r["seed"] for r in rows if r["alarm"] is not None and r["knob"] and not r["arms"])
    result, walker = read_json(STAGE_W), armed()
    case = alarm(walker, result["calibration"]["gyro"], seed, TEST_STRENGTH["g1"])
    assert case is not None
    base, layers = menu("g1")["realistic_0"], arm_unpack(np.array(result["theta"]), walker)
    panels = [("arms held still", arms(base, None), True), ("+ learned arm moves", arms(base, layers), False)]
    test = result["arms_vs_knob"]
    clip("arms", walker, case, panels, (f"Unitree G1 with its arms freed, push of {TEST_STRENGTH['g1']} m/s, sensor noise: the same state at the alarm, two ways",
                                        f"Of 1,021 test pushes, the arm moves saved {test['falls_prevented']} falls and caused {test['falls_caused']}"))


def main() -> None:
    for make in (delay, gate, second_recovery, arm_moves):
        make()


if __name__ == "__main__":
    main()
