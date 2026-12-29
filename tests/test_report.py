"""The figures rebuild from the saved results, and every link in the documents resolves."""

import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from report import rebuild_ageing_figures
from robot import real_g1 as rg
from robot.checkpoint import start_worker
from robot.simulated import quiet_torques

ROOT = Path(__file__).parents[1]


def test_the_figures_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["prog", "--output", str(tmp_path)])
    rebuild_ageing_figures.main()
    assert all(x.stat().st_size > 1000 for x in tmp_path.iterdir()) and any(tmp_path.iterdir())


def anchors(path: Path) -> set[str]:
    """GitHub's heading anchors: lower case, punctuation dropped, spaces to hyphens, repeats numbered."""
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
    seen: dict[str, int] = {}
    out = set()
    for heading in re.findall(r"^#{1,6} (.+)$", text, flags=re.M):
        slug = re.sub(r"[^\w\- ]", "", heading.replace("`", "").replace("*", "").strip().lower()).replace(" ", "-")
        n = seen[slug] = seen.get(slug, -1) + 1
        out.add(f"{slug}-{n}" if n else slug)
    return out


@pytest.mark.parametrize("doc", [ROOT / "README.md", *sorted((ROOT / "report").rglob("*.md"))], ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_relative_link_and_anchor_resolves(doc: Path) -> None:
    text = re.sub(r"```.*?```", "", doc.read_text(encoding="utf-8"), flags=re.S)
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        path, _, anchor = target.partition("#")
        linked = (doc.parent / path).resolve() if path else doc
        assert linked.exists(), f"{doc.name}: {target}"
        if anchor and linked.suffix == ".md":
            assert anchor in anchors(linked), f"{doc.name}: {target}"


def guide(**given: Any) -> dict[str, Any]:
    code = re.findall(r"```python\n(.*?)```", (ROOT / "report" / "your-robot.md").read_text(encoding="utf-8"), flags=re.S)
    assert len(code) == 1
    exec(code[0], given)
    return given


def test_the_guides_code_reads_known_wear_leaves_the_ankles_alone_and_corrects_as_the_robots_do() -> None:
    n, rng = 5, np.random.default_rng(0)
    quiet, limit, loss, friction = np.array([5.0, 10, 20, 8, 8]), np.full(n, 120.0), np.array([0, 0.1, 0.3, 0.2, 0]), np.array([4.0, 0, 6, 2, 0])
    phase = np.linspace(0, 200, 4000)[:, None] * np.linspace(0.6, 1.4, n)
    speed, needed = 3 * np.sin(phase), quiet * np.cos(0.7 * phase)

    def walk(loss: Any, friction: Any, off: float) -> tuple[np.ndarray, ...]:
        rows = speed.copy(), (needed + friction * np.tanh(speed / 0.1)) / (1 - loss), needed.copy()
        rows[2][7] = 1000                                      # a sensor was wrong
        rows[2][:, 4] *= off                                   # the ankle's contact point is not where the model has it
        rows[2][:] += (off != 1) * quiet * (np.abs(np.tanh(speed / 0.1)) < 0.45) * rng.choice([-1, 1], speed.shape)        # nearly still joints read badly
        return rows

    space = guide(quiet=quiet, limit=limit, ankles=[4], first_walks=walk(0.0, 0.0, 1.0), todays_walk=walk(loss, friction, 0.2))
    assert np.allclose(space["wear"].loss, loss, atol=0.02) and np.allclose(space["wear"].friction, friction, atol=0.3)
    u, now = rng.uniform(-100, 100, n), rng.uniform(-2, 2, n)
    robot = SimpleNamespace(legs=n, data=SimpleNamespace(ctrl=u.copy()), torque_limit=np.array([[0, 0], *[[-x, x] for x in limit]]))
    space["wear"].act(robot, now)
    assert np.allclose(space["command"](u, now), robot.data.ctrl) and np.isclose(space["command"](u, now)[4], u[4])
    with pytest.raises(ValueError, match="Not believable"):
        guide(quiet=quiet, limit=limit, ankles=[4], first_walks=walk(0.0, 0.0, 1.0), todays_walk=walk(np.array([0, 0, 0.6, 0, 0]), friction, 1.0))


@pytest.mark.slow
def test_the_guides_code_sees_little_wear_on_a_real_robot_that_has_none() -> None:
    paths = sorted(rg.LOGS.glob(f"{rg.WALKING['10871']}*"))
    if not paths or not rg.MODEL.exists():
        pytest.skip("needs the real G1 recordings: report/reproduce.md")
    with ProcessPoolExecutor(4, initializer=start_worker) as pool:
        clips = [x for x in pool.map(rg.recorded, paths) if rg.lag(x) <= rg.LATE]

    def rows(i: int, start: float) -> list[np.ndarray]:
        x = clips[i]
        now = x["at"][(x["time"][x["at"]] >= start) & (x["time"][x["at"]] < start + rg.CHECK)]
        return [*(gaussian_filter1d(x[k], float(x["width"]), axis=0, mode="nearest")[now] for k in ("speed", "torque")), x["needed"][np.isin(x["at"], now)]]

    checks = rg.checks(clips)
    given = {"quiet": np.array(quiet_torques("g1")), "limit": rg.body()[0].jnt_actfrcrange[1 : rg.N + 1, 1], "ankles": rg.ANKLES,
             "first_walks": [np.concatenate(x) for x in zip(*(rows(*c) for c in checks[: rg.FIRST]), strict=True)]}
    wear = [guide(**given, todays_walk=rows(*c))["wear"] for c in checks[rg.FIRST :]]
    loss, friction = (np.array([getattr(w, k) for w in wear]) for k in ("loss", "friction"))
    assert np.all(loss[:, rg.ANKLES] == 0) and np.all(friction[:, rg.ANKLES] == 0)
    assert np.sqrt((loss[:, rg.FIRM] ** 2).mean()) < 0.1 and np.sqrt(((friction / given["quiet"])[:, rg.FIRM] ** 2).mean()) < 0.1
