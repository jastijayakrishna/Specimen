"""A video of pushes played twice: the same push at the same instant, left with no response, right with the robot's own proven response.

Stage G's test runs are run again to their alarm. The state there is saved and each choice is played from it, so the two panels
of a clip differ only by the response. Every choice shown must fall at the instant stage G recorded for it, or the program stops.

Which runs are shown was fixed by this rule before any picture was seen:
- Per robot the test sets are searched at the middle strength first, then the weaker, then the stronger, each in seed order.
- A run is left out if its alarm came before the push, or if either choice falls later than 3.5 s after the alarm (a clip ends 4 s after it).
- Shown are the first runs of each kind: (a) falls when it does nothing, stays up with its own response: 2; (b) stays up either way: 1;
  (c) falls either way: 1; (d) stays up when it does nothing, falls with its own response: 1; and for the H1 (e) stays up when it
  does nothing, falls with the G1's response: 1.

Run from the repo root, after practice.py:  .venv/Scripts/python.exe -I robot/recovery/video.py
Writes report/push_pairs.mp4 and report/push_pair.gif, and prints the runs shown.
"""

from collections.abc import Iterable
from typing import Any

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from robot.checkpoint import load_npz, read_json
from robot.core import steps
from robot.paths import REPORT, RESULTS
from robot.recovery.alarm import first_alarm
from robot.recovery.branch import LOGGED
from robot.recovery.decide import LEVERS, NAMES
from robot.recovery.practice import PRACTICE_RUNS, ROBOTS, alarm_of
from robot.recovery.run import scores
from robot.walker import CTRL_HZ, Episode, Walker, fallen

FPS, BEFORE_S, SHOWN_S, LATE_S = 25, 0.5, 4.0, 3.5        # frames a second; shown before the push and after the alarm; the latest fall that is still shown
WIDTH, HEIGHT, HEADER = 640, 620, 100                   # of one panel, and of the text band above both
# Kind of run: does it fall when it does nothing, does it fall with the response, how many are shown, and its words.
KINDS = {
    "a": (True, False, 2, "falls when it does nothing, stays up with its own response"),
    "b": (False, False, 1, "stays up either way"),
    "c": (True, True, 1, "falls either way"),
    "d": (False, True, 1, "stays up when it does nothing, falls with its own response"),
}
OTHERS = "stays up when it does nothing, falls with the G1's response"
RESPONSE = {
    "with_it_half_stiff": "for 1 s: 1.5 times the joint torques, and a walking command of half the velocity the push gave it",
    "with_it_quick": "for 1 s: steps 1.5 times as quick, and a walking command of the velocity the push gave it",
}
INK, DIM, PAPER, ORANGE, RED = (240, 240, 240), (170, 170, 170), (24, 26, 30), (255, 165, 0), (255, 70, 60)


def kind_of(fall_s: np.ndarray, response: int) -> np.ndarray:
    """[run]: (falls when it does nothing, falls with the response)."""
    return ~np.isnan(fall_s[..., [0, response]])


def chosen(sets: Iterable[dict[str, np.ndarray]], response: int) -> dict[str, list[dict[str, Any]]]:
    """{kind: its first runs}, searching the sets in the order given. response: the column of fall_s that the right panel shows."""
    out: dict[str, list[dict[str, Any]]] = {kind: [] for kind in KINDS}
    for s in sets:
        for i, falls in enumerate(kind_of(s["fall_s"], response)):
            kind = next(k for k, (nothing, acted, _, _) in KINDS.items() if (nothing, acted) == tuple(falls))
            seen = s["alarm_row"][i] >= s["mishap_row"][i] and not (s["fall_s"][i, [0, response]] > LATE_S).any()
            if seen and len(out[kind]) < KINDS[kind][2]:
                out[kind].append({k: v[i] for k, v in s.items()})
    return out


def text(draw: ImageDraw.ImageDraw, where: tuple[float, float], words: str, size: int, colour: tuple[int, int, int] = INK, anchor: str = "mm") -> None:
    """Draw outlined centered/anchored label text."""
    draw.text(where, words, font=ImageFont.load_default(size), fill=colour, anchor=anchor, stroke_width=2, stroke_fill=PAPER)


def card(*lines: tuple[str, int]) -> np.ndarray:
    """A still of centred lines: (words, size) each."""
    image = Image.new("RGB", (2 * WIDTH, HEADER + HEIGHT), PAPER)
    draw, y = ImageDraw.Draw(image), (HEADER + HEIGHT - sum(2.2 * size for _, size in lines)) / 2
    for words, size in lines:
        text(draw, (WIDTH, y + 1.1 * size), words, size)
        y += 2.2 * size
    return np.asarray(image)


class Camera:
    """Pictures of a walker from its front and side, at a fixed angle, following its pelvis over the floor."""

    def __init__(self, walker: Walker) -> None:
        walker.model.vis.global_.offwidth, walker.model.vis.global_.offheight = WIDTH, HEIGHT
        self.walker = walker
        self.shown = mujoco.MjData(walker.model)  # type: ignore[attr-defined]
        self.renderer = mujoco.Renderer(walker.model, HEIGHT, WIDTH)
        self.camera = mujoco.MjvCamera()  # type: ignore[attr-defined]
        height = walker.model.qpos0[2]
        self.camera.distance, self.camera.elevation, self.camera.lookat[2] = 3.6 * height, -25, 0.65 * height       # from above, so the robot stands against the floor

    def face(self) -> None:
        """Turn to where the walker now heads."""
        qw, qx, qy, qz = self.walker.data.qpos[3:7]
        self.camera.azimuth = np.degrees(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))) + 180 + 55

    def picture(self, push: float | None = None) -> np.ndarray:
        """The walker as it stands, drawn from a copy of its pose so that its run is not touched. push: the direction (rad) of an arrow at the pelvis."""
        self.shown.qpos[:] = self.walker.data.qpos
        mujoco.mj_forward(self.walker.model, self.shown)  # type: ignore[attr-defined]
        self.camera.lookat[:2] = self.shown.qpos[:2]
        self.renderer.update_scene(self.shown, self.camera)
        if push is not None:
            scene, along = self.renderer.scene, np.array([np.cos(push), np.sin(push), 0])
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), np.array([1.0, 0.65, 0.0, 1.0], dtype=np.float32))  # type: ignore[attr-defined]
            mujoco.mjv_connector(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, 0.035, self.shown.qpos[:3] - 0.9 * along, self.shown.qpos[:3] - 0.2 * along)  # type: ignore[attr-defined]
            scene.ngeom += 1
        image = self.renderer.render()
        assert image.any()                  # a renderer that lost its drawing surface gives black pictures
        return image


def clip(
    walker: Walker,
    camera: Camera,
    expected: np.ndarray,
    threshold: dict[str, float],
    run_of: dict[str, Any],
    names: tuple[str, str],
    header: tuple[str, str],
    titles: tuple[str, str],
) -> list[np.ndarray]:
    """The frames of one test run: one run to its alarm, then each of the two choices from the state there.

    Stops if the alarm or a fall does not come at the instant stage G recorded."""
    at, alarm = int(run_of["mishap_row"]), int(run_of["alarm_row"])
    run, rows, first = Episode(walker, int(run_of["seed"]), "push", float(run_of["strength"])), [], at - round(BEFORE_S * CTRL_HZ)

    def is_shown(row: int) -> bool:
        return row >= first and (row - first) % (CTRL_HZ // FPS) == 0 and row <= alarm + SHOWN_S * CTRL_HZ

    def arrow_angle(row: int) -> float | None:
        return run.angle if at <= row < at + 0.5 * CTRL_HZ else None

    before: dict[int, np.ndarray] = {}
    for row in range(alarm + 1):
        rows.append(run.step())
        if row == first:
            camera.face()
        if is_shown(row):
            before[row] = camera.picture(arrow_angle(row))
    assert first_alarm(scores({k: np.array([[r[k] for r in rows]]) for k in LOGGED}, expected)["velocity"][0], threshold["velocity"]) == alarm
    saved, cmd, v, after, fell = run.save(), walker.cmd, rows[-1]["felt_v"], [], []
    for name in names:
        run.load(saved)
        after.append({})
        fell.append(np.nan)
        for n, now in enumerate(steps(run, LEVERS[name], v, cmd)):
            if np.isnan(fell[-1]) and fallen(now["height"], now["tilt"], walker.fall_height):
                fell[-1] = (n + 1) / CTRL_HZ
            if is_shown(alarm + 1 + n):
                after[-1][alarm + 1 + n] = camera.picture(arrow_angle(alarm + 1 + n))
    assert np.array_equal(fell, run_of["fall_s"][[NAMES.index(name) for name in names]], equal_nan=True), (run_of["seed"], fell)
    frames = []
    for row in sorted(before | after[0]):
        image = Image.new("RGB", (2 * WIDTH, HEADER + HEIGHT), PAPER)
        draw, since = ImageDraw.Draw(image), (row - at + 1) / CTRL_HZ
        for side, (title, pictures, fall) in enumerate(zip(titles, after, fell, strict=True)):
            image.paste(Image.fromarray(before[row] if row <= alarm else pictures[row]), (side * WIDTH, HEADER))
            text(draw, (side * WIDTH + WIDTH / 2, HEADER + 30), title, 30)
            if (row - alarm) / CTRL_HZ >= fall:
                text(draw, (side * WIDTH + WIDTH / 2, HEADER + 110), "FELL", 64, RED)
        draw.line([(WIDTH, HEADER), (WIDTH, HEADER + HEIGHT)], PAPER, 4)
        text(draw, (20, 28), header[0], 24, anchor="lm")
        text(draw, (20, 72), header[1], 20, DIM, "lm")
        text(draw, (2 * WIDTH - 20, 72), f"t = {since:+.2f} s after the push", 24, anchor="rm")
        if 0 < since <= 0.8:
            text(draw, (WIDTH - 90, 72), "PUSH", 34, ORANGE)
        if 0 <= row - alarm < 0.8 * CTRL_HZ:
            text(draw, (WIDTH + 60, 72), "ALARM", 34, RED)
        text(draw, (WIDTH, HEADER + HEIGHT - 28), "same run until the alarm" if row <= alarm else "the same state at the alarm, two choices from it", 24)
        frames.append(np.asarray(image))
    return frames


def gif(name: str, titles: list[str], shown: list[list[np.ndarray]], falls: list[float | None], header: tuple[str, str], clock_y: int) -> int:
    """Panels side by side from the alarm on, each marked FELL from its fall, saved as report/{name}.gif at half size and every other
    frame. Returns the frame count."""
    out = []
    for i in range(max(map(len, shown))):
        image = Image.new("RGB", (len(titles) * WIDTH, HEADER + HEIGHT), PAPER)
        draw = ImageDraw.Draw(image)
        for side, (title, pictures, fall) in enumerate(zip(titles, shown, falls, strict=True)):
            image.paste(Image.fromarray(pictures[min(i, len(pictures) - 1)]), (side * WIDTH, HEADER))
            text(draw, (side * WIDTH + WIDTH / 2, HEADER + 30), title, 30)
            if fall is not None and i / FPS >= fall:
                text(draw, (side * WIDTH + WIDTH / 2, HEADER + 110), "FELL", 64, RED)
        text(draw, (20, 28), header[0], 22, anchor="lm")
        text(draw, (20, 72), header[1], 22, anchor="lm")
        text(draw, (len(titles) * WIDTH - 20, clock_y), f"t = {i / FPS:.2f} s after the alarm", 22, anchor="rm")
        out.append(image.resize((len(titles) * WIDTH // 2, (HEADER + HEIGHT) // 2)).quantize(64, Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))
    out = out[::2]
    out[0].save(REPORT / f"{name}.gif", save_all=True, append_images=out[1:], duration=2000 // FPS, loop=0, optimize=True)
    return len(out)


def main() -> None:
    """Render side-by-side Stage G push-recovery MP4 and preview GIF."""
    results = read_json(RESULTS / "practice.json")
    gif: list[np.ndarray] | None = None
    REPORT.mkdir(exist_ok=True)
    with imageio.get_writer(REPORT / "push_pairs.mp4", fps=FPS, codec="libx264", pixelformat="yuv420p", quality=None, output_params=["-crf", "27"]) as video:
        def still(seconds: float, *lines: tuple[str, int]) -> None:
            for _ in range(round(seconds * FPS)):
                video.append_data(card(*lines))  # type: ignore[attr-defined]

        still(
            4,
            ("The same push at the same instant, played twice.", 40),
            ("Left: the robot does nothing. Right: it uses the response its own practice proved.", 26),
            ("Both panels start from the identical state at the alarm, so they differ only by the response.", 26),
        )
        for robot, (data, _, _, _, strengths) in ROBOTS.items():
            pooled, own = results[robot]["pooled"], results[robot]["with_control"]["proven_lever"]
            walker, (expected, threshold) = Walker(robot), alarm_of(robot)
            camera = Camera(walker)
            sets = [load_npz(data / f"test_{strengths[n]}.npz") for n in (1, 0, 2)]
            still(
                4,
                (f"Unitree {robot.upper()}", 44),
                (f"{pooled['alarm_states']} test pushes of {', '.join(map(str, strengths))} m/s", 28),
                (f"{pooled['falls']['carry_on']} falls when it does nothing", 32),
                (f"{pooled['falls'][own]} falls with its own response", 32),
                (RESPONSE[own], 22),
                (f"found by its own practice: {PRACTICE_RUNS:,} pushes, one response tried at each alarm", 22),
            )
            shows = [(kind, words, run_of, own, "its own response") for kind, (_, _, _, words) in KINDS.items() for run_of in chosen(sets, NAMES.index(own))[kind]]
            if robot == "h1":
                other = results["g1"]["with_control"]["proven_lever"]
                shows += [("e", OTHERS, run_of, other, "another robot's response") for run_of in chosen(sets, NAMES.index(other))["d"]]
            for kind, words, run_of, lever_name, title in shows:
                falls = np.concatenate([kind_of(s["fall_s"], NAMES.index(lever_name)) for s in sets])
                alike = int((falls == kind_of(run_of["fall_s"], NAMES.index(lever_name))).all(axis=1).sum())
                header = (f"Unitree {robot.upper()}, push of {run_of['strength']} m/s: {words}", f"{alike} of {len(falls)} test pushes ended like this")
                frames = clip(walker, camera, expected, threshold, run_of, ("carry_on", lever_name), header, ("does nothing", title))
                print(robot, kind, "push", run_of["strength"], "seed", run_of["seed"], "fall s after the alarm:", run_of["fall_s"][[0, NAMES.index(lever_name)]], "as recorded", flush=True)
                for frame in frames:
                    video.append_data(frame)  # type: ignore[attr-defined]
                gif = gif or frames
            camera.renderer.close()         # before the next robot's renderer is made: closing it afterwards blacks out the new one
        still(4, ("Simulation only; pushes only; each practice was run once.", 34), ("The numbers and how they were made:", 26), ("report/notes.md", 26))
    assert gif is not None
    small = [Image.fromarray(frame).resize((WIDTH, (HEADER + HEIGHT) // 2)).quantize(128, Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE) for frame in gif[::3]]
    small[0].save(REPORT / "push_pair.gif", save_all=True, append_images=small[1:], duration=3000 // FPS, loop=0, optimize=True)


if __name__ == "__main__":
    main()
