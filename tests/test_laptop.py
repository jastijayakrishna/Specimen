import json
import platform

import pytest

from catch.laptop import find_gpu_vulkan, software_vulkan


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


def test_gpu_vulkan_search_returns_the_first_driver_file_that_renders(tmp_path):
    tried = []

    def works(path):
        tried.append(json.loads(open(path).read())["ICD"]["library_path"])
        return tried[-1] == "libEGL_nvidia.so.0"

    found = find_gpu_vulkan(tmp_path, works, libraries=("libGLX_nvidia.so.0", "libEGL_nvidia.so.0", "never_reached.so"))
    assert tried == ["libGLX_nvidia.so.0", "libEGL_nvidia.so.0"]
    assert json.loads(open(found).read())["ICD"]["library_path"] == "libEGL_nvidia.so.0"


def test_gpu_vulkan_search_returns_nothing_when_no_driver_file_renders(tmp_path):
    assert find_gpu_vulkan(tmp_path, lambda path: False, libraries=("a.so", "b.so")) is None
