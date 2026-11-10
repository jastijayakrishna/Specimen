"""Rendering without a GPU Vulkan driver: ManiSkill renders with the CPU while PyTorch keeps the GPU.

The laptop's WSL has no GPU Vulkan, so camera images come from Mesa's software renderer (lavapipe).
ManiSkill's default is to render on the GPU whenever PyTorch sees one, which fails there; this makes the
default the CPU instead. The same switch is the fallback on Colab if its GPU rendering does not start.
"""
import json
import os
import platform
from pathlib import Path

VULKAN_DRIVERS = "/usr/share/vulkan/icd.d"
# NVIDIA libraries that can serve as the Vulkan driver, in the order to try them. The first is what
# ManiSkill's own Colab instructions install; on newer drivers in a container only the EGL one may load.
NVIDIA_LIBRARIES = ("libGLX_nvidia.so.0", "libEGL_nvidia.so.0", "/usr/lib64-nvidia/libEGL_nvidia.so.0")


def find_gpu_vulkan(folder, works, libraries=NVIDIA_LIBRARIES):
    """Write a Vulkan driver file for each candidate library into `folder`, in order, and return the path
    of the first one for which works(path) is true. None when none does.

    works(path) should try real rendering with VK_ICD_FILENAMES set to that path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for n, library in enumerate(libraries):
        path = folder / f"nvidia_icd_{n}.json"
        path.write_text(json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": library, "api_version": "1.2.155"}}))
        if works(str(path)):
            return str(path)
    return None


def software_vulkan(folder=VULKAN_DRIVERS) -> str:
    """Path of the software renderer's Vulkan driver file, from the Ubuntu package mesa-vulkan-drivers.
    Mesa 25 names it lvp_icd.json; older Mesa names it after the processor, lvp_icd.x86_64.json."""
    for name in ("lvp_icd.json", f"lvp_icd.{platform.machine()}.json"):
        if (Path(folder) / name).exists():
            return str(Path(folder) / name)
    raise RuntimeError(f"no software Vulkan driver (lvp_icd) in {folder}: install the Ubuntu package mesa-vulkan-drivers")


def use_software_rendering(threads: int = 2):
    """Call before any ManiSkill env is made. `threads` caps the renderer's CPU use, to keep a laptop cool."""
    if "VK_ICD_FILENAMES" not in os.environ:
        os.environ["VK_ICD_FILENAMES"] = software_vulkan()
    os.environ.setdefault("LP_NUM_THREADS", str(threads))
    import mani_skill.envs.utils.system.backend as backend
    backend.render_backend_name_mapping["gpu"] = "sapien_cpu"


def setup_rendering():
    """Software rendering when CATCH_SOFTWARE_RENDERING=1, ManiSkill's default otherwise."""
    if os.environ.get("CATCH_SOFTWARE_RENDERING") == "1":
        use_software_rendering()
