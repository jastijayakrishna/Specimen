"""The figures rebuild from the saved results, and every link in the documents resolves."""

import re
import sys
from pathlib import Path
from typing import Any

import pytest

from report import rebuild_ageing_figures, rebuild_safety_figure

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("figure", [rebuild_safety_figure, rebuild_ageing_figures])
def test_the_figures_rebuild(figure: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "figure.png" if figure is rebuild_safety_figure else tmp_path
    monkeypatch.setattr(sys, "argv", ["prog", "--output", str(out)])
    figure.main()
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
