"""Laptop-only setup (WSL): ManiSkill renders with the CPU while PyTorch keeps the GPU.

WSL has no GPU Vulkan, so camera images come from Mesa's software renderer. ManiSkill's default is to
render on the GPU whenever PyTorch sees one, which fails here; this makes the default the CPU instead.
"""
import os
from pathlib import Path

SOFTWARE_VULKAN = "/usr/share/vulkan/icd.d/lvp_icd.json"


def use_software_rendering(threads: int = 2):
    """Call before any ManiSkill env is made. `threads` caps the renderer's CPU use, to keep the laptop cool."""
    if not Path(SOFTWARE_VULKAN).exists():
        raise RuntimeError(f"{SOFTWARE_VULKAN} not found: this setup is for the laptop's WSL Ubuntu only")
    os.environ.setdefault("VK_ICD_FILENAMES", SOFTWARE_VULKAN)
    os.environ.setdefault("LP_NUM_THREADS", str(threads))
    import mani_skill.envs.utils.system.backend as backend
    backend.render_backend_name_mapping["gpu"] = "sapien_cpu"
