"""Rendering without a GPU Vulkan driver: ManiSkill renders with the CPU while PyTorch keeps the GPU.

The laptop's WSL has no GPU Vulkan, so camera images come from Mesa's software renderer (lavapipe).
ManiSkill's default is to render on the GPU whenever PyTorch sees one, which fails there; this makes the
default the CPU instead. The same switch is the fallback on Colab if its GPU rendering does not start.
"""
import os
from pathlib import Path

SOFTWARE_VULKAN = "/usr/share/vulkan/icd.d/lvp_icd.json"     # from the Ubuntu package mesa-vulkan-drivers


def use_software_rendering(threads: int = 2):
    """Call before any ManiSkill env is made. `threads` caps the renderer's CPU use, to keep a laptop cool."""
    if not Path(SOFTWARE_VULKAN).exists():
        raise RuntimeError(f"{SOFTWARE_VULKAN} not found: install the Ubuntu package mesa-vulkan-drivers")
    os.environ.setdefault("VK_ICD_FILENAMES", SOFTWARE_VULKAN)
    os.environ.setdefault("LP_NUM_THREADS", str(threads))
    import mani_skill.envs.utils.system.backend as backend
    backend.render_backend_name_mapping["gpu"] = "sapien_cpu"


def setup_rendering():
    """Software rendering when CATCH_SOFTWARE_RENDERING=1, ManiSkill's default otherwise."""
    if os.environ.get("CATCH_SOFTWARE_RENDERING") == "1":
        use_software_rendering()
