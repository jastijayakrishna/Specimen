import platform

import pytest

from catch.laptop import software_vulkan


@pytest.mark.parametrize("name", ["lvp_icd.json", f"lvp_icd.{platform.machine()}.json"])
def test_finds_the_software_driver_under_either_name_mesa_gives_it(tmp_path, name):
    (tmp_path / name).write_text("{}")
    (tmp_path / "lvp_icd.i686.json").write_text("{}")          # a 32-bit driver must not be picked
    (tmp_path / "intel_icd.json").write_text("{}")
    assert software_vulkan(tmp_path) == str(tmp_path / name)


def test_says_what_to_install_when_the_software_driver_is_missing(tmp_path):
    (tmp_path / "nvidia_icd.json").write_text("{}")
    with pytest.raises(RuntimeError, match="mesa-vulkan-drivers"):
        software_vulkan(tmp_path)
