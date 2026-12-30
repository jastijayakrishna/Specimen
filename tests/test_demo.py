"""The demonstration in the README prints what the README says."""

import sys

import pytest

from robot import demo
from robot.paths import ROOT


@pytest.mark.slow
@pytest.mark.skipif(sys.platform != "win32", reason="the README shows Windows; on Linux some last digits differ")
def test_the_demonstration_prints_what_the_readme_shows(capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("sapien")
    demo.run("g1", 1, 24, 6)
    printed = [line.rstrip() for line in capsys.readouterr().out.splitlines()]
    shown = (ROOT / "README.md").read_text(encoding="utf-8").split("```text\n")[1].split("\n```")[0].splitlines()
    assert len(shown) > 15 and "\n".join(shown) in "\n".join(printed)
