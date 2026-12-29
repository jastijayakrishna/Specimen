"""The figures rebuild from the saved results, and every link in the documents resolves."""

import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from report import rebuild_ageing_figures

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


def test_the_guides_code_reads_known_wear_and_corrects_as_the_robots_do() -> None:
    code = re.findall(r"```python\n(.*?)```", (ROOT / "report" / "your-robot.md").read_text(encoding="utf-8"), flags=re.S)
    n, rng = 4, np.random.default_rng(0)
    quiet, limit, loss, friction = np.array([5.0, 10, 20, 8]), np.full(n, 120.0), np.array([0, 0.1, 0.3, 0.2]), np.array([4.0, 0, 6, 2])
    phase = np.linspace(0, 200, 4000)[:, None] * np.linspace(0.6, 1.4, n)
    speed, needed = 3 * np.sin(phase), quiet * np.cos(0.7 * phase)

    def walk(loss: Any, friction: Any) -> tuple[np.ndarray, ...]:
        rows = speed.copy(), (needed + friction * np.tanh(speed / 0.1)) / (1 - loss), needed.copy()
        rows[2][7] = 1000                                      # a sensor was wrong
        return rows

    space: dict[str, Any] = {"quiet": quiet, "limit": limit, "first_walks": walk(0.0, 0.0), "todays_walk": walk(loss, friction)}
    assert len(code) == 1
    exec(code[0], space)
    assert np.allclose(space["wear"].loss, loss, atol=0.02) and np.allclose(space["wear"].friction, friction, atol=0.3)
    u, now = rng.uniform(-100, 100, n), rng.uniform(-2, 2, n)
    robot = SimpleNamespace(legs=n, data=SimpleNamespace(ctrl=u.copy()), torque_limit=np.array([[0, 0], *[[-x, x] for x in limit]]))
    space["wear"].act(robot, now)
    assert np.allclose(space["command"](u, now), robot.data.ctrl)
