"""The Colab notebook builds its own Python environment from notebooks/colab_requirements.txt."""
import re
from pathlib import Path

from catch.world import PINS

REQUIREMENTS = Path(__file__).parent.parent / "notebooks" / "colab_requirements.txt"


def pinned():
    lines = [line.strip() for line in REQUIREMENTS.read_text().splitlines()]
    return [line for line in lines if line and not line.startswith("#")]


def test_every_package_has_one_exact_version():
    assert len(pinned()) > 50
    for line in pinned():
        assert re.fullmatch(r"[a-z0-9][a-z0-9-]*==[0-9][0-9a-z.+]*", line), line


def test_versions_agree_with_the_project_pins():
    version = dict(line.split("==") for line in pinned())
    assert version["mani-skill"] == PINS["mani_skill"]
    assert version["sapien"] == PINS["sapien"]
    assert version["diffusers"] == PINS["diffusers"]
