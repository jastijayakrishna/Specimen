"""Find a Vulkan driver file with which ManiSkill renders on this machine's NVIDIA GPU.

ManiSkill's Colab instructions install one driver file (libGLX_nvidia). Whether it loads depends on the
NVIDIA driver and the container, so this tries the candidates in catch/laptop.py one by one with the
real render check (scripts/step0_colab.py render, CPU simulator, one robot) and reports the first that works.

  python scripts/colab_vulkan.py --folder /content/vulkan --out OUT_DIR

Writes OUT_DIR/vulkan.json: {"driver_file": path or null, "library": ..., "tried": [...]}.
The caller then sets VK_ICD_FILENAMES to driver_file. Never fails: with no working file, rendering
falls back to the CPU where a script supports that (scripts/camera_pilot.py).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from catch.laptop import NVIDIA_LIBRARIES, find_gpu_vulkan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="/content/vulkan", help="where the candidate driver files are written")
    ap.add_argument("--out", default="results/step0_colab")
    ap.add_argument("--libraries", nargs="+", default=list(NVIDIA_LIBRARIES))
    args = ap.parse_args()
    tried = []

    def works(path):
        env = {k: v for k, v in os.environ.items() if k != "CATCH_SOFTWARE_RENDERING"}
        env["VK_ICD_FILENAMES"] = path
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "scripts/step0_colab.py", "render", "--backend", "physx_cpu", "--num-envs", "1",
                            "--steps", "2", "--out", tmp], env=env, capture_output=True, text=True)
            result = Path(tmp) / "render.json"
            res = json.loads(result.read_text()) if result.exists() else {"error": "the render check wrote no result"}
        library = json.loads(Path(path).read_text())["ICD"]["library_path"]
        tried.append({"library": library, "renders": "error" not in res, "error": res.get("error", "")[-500:]})
        print(f"{library}: {'renders' if 'error' not in res else 'does not render'}", flush=True)
        return "error" not in res

    found = find_gpu_vulkan(args.folder, works, args.libraries)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vulkan.json").write_text(json.dumps({"driver_file": found, "library": tried[-1]["library"] if found else None,
                                                 "tried": tried}, indent=1))


if __name__ == "__main__":
    main()
