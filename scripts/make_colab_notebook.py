"""Write notebooks/catch_colab.ipynb. Edit the cells here, then run this script after committing.

The notebook carries the code itself: a snapshot of the last commit's `catch/`, `scripts/` and step-0
results, packed into one cell. So there is nothing to upload besides the notebook. Its cells only call
scripts from this repo; those were run on the laptop's CPU simulator first.
"""
import base64
import json
import subprocess
from pathlib import Path

PATHS = ["catch", "scripts", "results/step0_demos.json", "pyproject.toml"]

INTRO = """# Catch on Colab: camera-policy pilot and GPU-simulator checks

**How to run**
1. Runtime → Change runtime type → **T4 GPU**.
2. Runtime → **Run all**. Allow Google Drive when asked (results are saved there).
3. Keep this tab open. If the session is cut off, run all again: finished stages are skipped.

Results go to `MyDrive/catch/` in Drive: `camera_pilot/` and `step0/`. Copy both folders into the repo as `results/colab/` when it is done.

**What it does**
1. Unpacks the code (commit `{commit}`) and installs ManiSkill.
2. Three quick checks of the GPU simulator.
3. The camera pilot: trains the camera Diffusion Policy on PickCube (ManiSkill's recipe, 30,000 iterations, 50 demos), applies the 60% success gate, then records about 1,200 runs with and without mishaps. This is the long part and its duration has not been measured yet.
4. A check that the demos of all ten jobs replay on the GPU simulator.

None of this has run on Colab before. The scripts were tested on a laptop's CPU simulator, with CPU rendering."""

SETUP = """from google.colab import drive
drive.mount('/content/drive')
import base64, io, os, tarfile
CODE = "{payload}"
os.makedirs('/content/catch', exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode='r:gz').extractall('/content/catch')
%cd /content/catch
%env PYTHONPATH=/content/catch
# Vulkan setup for ManiSkill rendering on Colab (from ManiSkill's own Colab notebook).
# mesa-vulkan-drivers is the CPU-rendering fallback, used only if GPU rendering does not start.
!mkdir -p /usr/share/vulkan/icd.d /usr/share/glvnd/egl_vendor.d
!wget -q -O /usr/share/vulkan/icd.d/nvidia_icd.json https://raw.githubusercontent.com/haosulab/ManiSkill/main/docker/nvidia_icd.json
!wget -q -O /usr/share/glvnd/egl_vendor.d/10_nvidia.json https://raw.githubusercontent.com/haosulab/ManiSkill/main/docker/10_nvidia.json
!apt-get -qq install -y --no-install-recommends libvulkan-dev mesa-vulkan-drivers > /dev/null
!pip -q install mani_skill==3.0.1 sapien==3.0.3 h5py diffusers=={diffusers} tensorboard wandb
DRIVE = '/content/drive/MyDrive/catch'
!mkdir -p "$DRIVE/step0"
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python -c "import sys, torch, mani_skill, gymnasium, numpy; print('python', sys.version.split()[0], 'torch', torch.__version__, 'mani_skill', mani_skill.__version__, 'gymnasium', gymnasium.__version__, 'numpy', numpy.__version__, 'code {commit}')" | tee "$DRIVE/versions.txt\""""

CELLS = [
    ("markdown", INTRO),
    ("code", SETUP),
    ("markdown", "## 1. Quick checks of the GPU simulator\n\n"
                 "- **Torque readout (amendment A7):** the arm swings in free space; element 3 of each link's incoming "
                 "joint force must explain the arm's change of momentum to within 0.1 Nm (0.04 Nm on the CPU simulator).\n"
                 "- **Repeatability:** the same seeded episode, with contact, is run twice and compared.\n"
                 "- **Rendering:** camera images from 64 robots at once, and how fast.\n\n"
                 "A check that fails writes its error to its result file and does not stop the notebook. "
                 "Each is cut off after 15 minutes."),
    ("code", '!timeout 900 python scripts/step0_colab.py torque --num-envs 16 --out "$DRIVE/step0"\n'
             '!timeout 900 python scripts/step0_colab.py determinism --num-envs 16 --out "$DRIVE/step0"\n'
             '!timeout 900 python scripts/step0_colab.py render --num-envs 64 --out "$DRIVE/step0"'),
    ("markdown", "## 2. The camera pilot (long)\n\nTrains the policy, applies the gate and records the runs. "
                 "Uses the CPU simulator throughout; the GPU trains the policy, runs it and renders the camera. "
                 "Progress is copied to Drive after every stage."),
    ("code", '!python scripts/camera_pilot.py --out /content/pilot --mirror "$DRIVE/camera_pilot"'),
    ("markdown", "## 3. Do the demos replay on the GPU simulator?\n\nFor each of the ten jobs, 60 demos are converted "
                 "to the policy's control mode on the CPU simulator and then replayed on the GPU simulator. A control "
                 "mode is usable when at least 90% succeed at both stages. Saves after every job."),
    ("code", '!python scripts/step0_demos.py --gpu --count 60 --out "$DRIVE/step0/demos.json"'),
    ("markdown", "Done. Results are in Drive under `catch/`."),
]


def main():
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *PATHS], capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit("commit the code first: the notebook packs the last commit, and these files differ from it:\n" + dirty)
    tar = subprocess.run(["git", "archive", "--format=tar.gz", "HEAD", *PATHS], capture_output=True, check=True).stdout
    payload = base64.b64encode(tar).decode()
    diffusers = json.loads(subprocess.run(["git", "show", "HEAD:catch/world.py"], capture_output=True, text=True).stdout
                           .split('"diffusers": ')[1].split(",")[0])
    cells = []
    for kind, text in CELLS:
        text = text.replace("{payload}", payload).replace("{commit}", commit).replace("{diffusers}", diffusers)
        cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 0,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"}}}
    out = Path("notebooks/catch_colab.ipynb")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out}: {len(cells)} cells, code from commit {commit}, {len(payload) // 1024} KB packed")


if __name__ == "__main__":
    main()
