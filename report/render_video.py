"""Render the README's video: one G1 and one push, three times: new, worn without the correction, worn with it.
Saved robots and outcomes of Stage SC: everyday life, and the stronger correction.

The clip is chosen by a rule: at the design life, the robot whose fall rates are nearest the fleet's, and the first push it stands when new,
falls when worn and stands when it corrects itself. Every outcome shown must be the archived one, or the program stops.

    python report/render_video.py        (needs the physx group)
"""

from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from robot import ageing as ag
from robot import ageing_everyday as el
from robot import ageing_stronger as sc
from robot import simulated
from robot.checkpoint import read_trials
from robot.walker import CTRL_HZ, DECIMATION, Episode, fallen

OUT = Path(__file__).resolve().parent / "ageing.gif"
ROBOT, AGE = "g1", 1.0
WIDE, HIGH, HEAD, FPS = 300, 380, 62, 20
BEFORE, AFTER, HOLD = 0.6, 3.4, 1.2               # seconds shown before the push, after it, and of the last picture
INK, PAPER, ARROW, FELL, STOOD = "#191919", "#ffffff", "#f47230", "#c62828", "#257de0"


def chosen(t: dict[str, Any]) -> tuple[int, int]:
    k = el.PUSHED.index(AGE)
    worn, own, new = (np.array(t["falls"][a])[:, i] for a, i in (("reflex", k), ("stronger", k), ("reflex", 0)))
    rates = np.c_[worn.mean(1), own.mean(1)]
    c = int(np.argmin(np.abs(rates - rates.mean(0)).sum(1)))
    return c, int(np.flatnonzero((new[c] == 0) & (worn[c] == 1) & (own[c] == 0))[0])


def played(t: dict[str, Any]) -> tuple[int, int, float, list[dict[str, Any]]]:
    """The robot, the push, its strength, and the robot's condition when new and when worn, as Stage SC had them."""
    (c, i), base = chosen(t), sc.BASE[ROBOT]
    push = float(np.random.default_rng([base, 99]).uniform(*el.PUSH, ag.PUSHES)[i])
    return c, i, push, [el.day(ROBOT, base, c, t["bodies"][c], t["torque"], 100 + el.PUSHED.index(a), a) | {"push": push} for a in (0.0, AGE)]


def filmed(condition: dict[str, Any], correction: Any, seed: int) -> tuple[np.ndarray, int | None]:
    """Every pose of a push run, one per control step, carried on past the fall; and the step it fell at."""
    poses: list[np.ndarray] = []
    fell: list[int] = []
    count = [0]

    def watch(w: Any) -> None:
        if correction is not None:
            correction(w)
        if count[0] % DECIMATION == 0:
            poses.append(w.data.qpos.copy())
        count[0] += 1

    def noted(*state: Any) -> bool:
        if fallen(*state):
            fell.append(len(poses))
        return False

    ag.fallen = noted                        # the run goes on to the floor
    try:
        ag.pushed((ROBOT, condition, watch, True, seed))         # type: ignore[arg-type]
    finally:
        ag.fallen = fallen
    return np.array(poses), fell[0] if fell else None


def light(model: Any) -> None:
    """A white sky and a pale, dull floor: easier to read on a page, and a smaller file."""
    model.mat_reflectance[:] = 0
    for k in range(model.ntex):
        start, size = model.tex_adr[k], model.tex_height[k] * model.tex_width[k] * model.tex_nchannel[k]
        pixels = model.tex_data[start : start + size]
        if model.tex_type[k] == mujoco.mjtTexture.mjTEXTURE_SKYBOX:         # type: ignore[attr-defined]
            pixels[:] = 255
        else:
            bright = pixels.reshape(-1, model.tex_nchannel[k]).mean(1)
            pixels[:] = np.repeat(np.where(bright > np.median(bright), 226, 240), model.tex_nchannel[k])


def main() -> None:
    t = read_trials(sc.TRIALS)[ROBOT]
    c, i, push, (new, worn) = played(t)
    seed, torque, body = sc.BASE[ROBOT] + 10_000 + i, t["torque"], t["bodies"][c]
    runs = [filmed(new, None, seed), filmed(worn, None, seed), filmed(worn, el.told("stronger", body, t["lives"]["stronger"][c], AGE, t["share"], torque), seed)]
    assert [f is not None for _, f in runs] == [False, True, False], "not the archived outcomes"
    episode = Episode(simulated.damaged(ROBOT, new), seed, push)
    at, along = episode.at, np.array([np.cos(episode.angle), np.sin(episode.angle), 0.0])

    model = simulated.damaged(ROBOT, {}).model
    model.vis.global_.offwidth, model.vis.global_.offheight = 2 * WIDE, 2 * HIGH
    light(model)
    data, view, renderer = mujoco.MjData(model), mujoco.MjvCamera(), mujoco.Renderer(model, 2 * HIGH, 2 * WIDE)        # type: ignore[attr-defined]
    view.distance, view.elevation, view.azimuth = 2.6, -12, np.degrees(episode.angle) + 90
    big, small = ImageFont.load_default(19), ImageFont.load_default(18)
    frames = []
    for step in range(at - round(BEFORE * CTRL_HZ), at + round(AFTER * CTRL_HZ)):
        if (step - at) * FPS % CTRL_HZ >= FPS:
            continue
        sheet = Image.new("RGB", (3 * WIDE, HEAD + HIGH), PAPER)
        draw = ImageDraw.Draw(sheet)
        for n, ((poses, fell), name) in enumerate(zip(runs, ("New robot", "Worn, no correction", "Worn, corrects itself"), strict=True)):
            data.qpos[:] = poses[min(step, len(poses) - 1)]
            mujoco.mj_forward(model, data)        # type: ignore[attr-defined]
            view.lookat[:] = [data.qpos[0], data.qpos[1], 0.6]
            renderer.update_scene(data, view)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = 0         # type: ignore[attr-defined]
            if 0 <= step - at < 0.35 * CTRL_HZ:
                scene, tip = renderer.scene, data.qpos[:3] - 0.12 * along
                arrow = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(arrow, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), np.array([*(x / 255 for x in ImageColor.getrgb(ARROW)), 1], np.float32))       # type: ignore[attr-defined]
                mujoco.mjv_connector(arrow, mujoco.mjtGeom.mjGEOM_ARROW, 0.03, tip - 0.6 * along, tip)          # type: ignore[attr-defined]
                scene.ngeom += 1
            sheet.paste(Image.fromarray(renderer.render()).resize((WIDE, HIGH), Image.Resampling.LANCZOS), (n * WIDE, HEAD))
            draw.text((n * WIDE + WIDE / 2, 20), name, INK, big, "mm")
            said, colour = ("falls", FELL) if fell is not None and step >= fell else ("stays up", STOOD) if step > at + 2.4 * CTRL_HZ else ("pushed" if 0 <= step - at < 0.5 * CTRL_HZ else "", INK)
            draw.text((n * WIDE + WIDE / 2, 45), said, colour, small, "mm")
        frames.append(sheet)
    palette = Image.fromarray(np.vstack([np.asarray(frames[k]) for k in (0, len(frames) // 5, -1)] + [np.asarray(Image.new("RGB", (3 * WIDE, 40), x)) for x in (FELL, STOOD, ARROW)])).quantize(96)          # one palette for all, so still parts stay still
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=[1000 // FPS] * (len(frames) - 1) + [round(1000 * HOLD)], loop=0, optimize=True)
    print(f"robot {c}, push {i} of {push:.2f} m/s, carrying {new['carried'][0]:.1f} kg when new and {worn['carried'][0]:.1f} kg when worn: {len(frames)} pictures, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
