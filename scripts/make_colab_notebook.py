"""Write notebooks/step0_colab.ipynb. Edit the cells here, then run this script.

The cells only call scripts from this repo. Those scripts were run on the laptop's CPU simulator first,
so the notebook itself holds no logic that could not be tested before Colab.
"""
import json
from pathlib import Path

INTRO = """# Catch step 0 on Colab (GPU simulator)

Every cell calls a script that was already run on the laptop's CPU simulator. What Colab adds is the GPU simulator, camera rendering and policy training, none of which the laptop can do.

**Before running**
1. On the laptop, in the repo folder: `git bundle create catch.bundle main`
2. Upload `catch.bundle` to Google Drive, in a folder named `catch`.
3. Here: Runtime → Change runtime type → T4 GPU. Then Runtime → Run all.

Each check writes its own file to `MyDrive/catch/step0/`, so a check that fails does not lose the others. The run time has not been measured yet; the last cell (demos) is the long one."""

SETUP = """from google.colab import drive
drive.mount('/content/drive')
!rm -rf /content/catch && git clone -q -b main /content/drive/MyDrive/catch/catch.bundle /content/catch
%cd /content/catch
# Vulkan setup for ManiSkill rendering on Colab (from ManiSkill's own Colab notebook)
!mkdir -p /usr/share/vulkan/icd.d /usr/share/glvnd/egl_vendor.d
!wget -q -O /usr/share/vulkan/icd.d/nvidia_icd.json https://raw.githubusercontent.com/haosulab/ManiSkill/main/docker/nvidia_icd.json
!wget -q -O /usr/share/glvnd/egl_vendor.d/10_nvidia.json https://raw.githubusercontent.com/haosulab/ManiSkill/main/docker/10_nvidia.json
!apt-get -qq install -y --no-install-recommends libvulkan-dev > /dev/null
!pip -q install mani_skill==3.0.1 sapien==3.0.3 h5py
!pip -q install -e . --no-deps
OUT = '/content/drive/MyDrive/catch/step0'
!mkdir -p "$OUT"
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python -c "import sys, torch, mani_skill; print(sys.version.split()[0], torch.__version__, mani_skill.__version__)" | tee "$OUT/versions.txt"
!git log --oneline -1 | tee -a "$OUT/versions.txt\""""

CELLS = [
    ("markdown", INTRO),
    ("code", SETUP),
    ("markdown", "## 1. Is the joint-torque readout the same on the GPU simulator? (amendment A7)\n\n"
                 "The arm swings gently in free space. Element 3 of each link's incoming joint force must explain the "
                 "arm's change of momentum to within 0.1 Nm on every joint; on the laptop it does so to 0.04 Nm. The "
                 "check also tries the other elements and signs, so a different layout would be identified here."),
    ("code", '!python scripts/step0_colab.py torque --num-envs 16 --out "$OUT"'),
    ("markdown", "## 2. Is the GPU simulator repeatable?\n\nThe same seeded episode, with contact, is run twice and "
                 "every state number is compared."),
    ("code", '!python scripts/step0_colab.py determinism --num-envs 16 --out "$OUT"'),
    ("markdown", "## 3. Does the GPU simulator render camera images, and how fast?"),
    ("code", '!python scripts/step0_colab.py render --num-envs 64 --out "$OUT"'),
    ("markdown", "## 4. How long does one policy take to train?\n\nTrains the camera Diffusion Policy on PickCube for "
                 "1,000 of the planned 30,000 iterations and times it, with ManiSkill's own script at tag v3.0.1."),
    ("code", '!python scripts/step0_colab.py train --out "$OUT"'),
    ("markdown", "## 5. Do the demos replay on the GPU simulator?\n\nFor each of the ten jobs, 60 demos are converted "
                 "to the policy's control mode on the CPU simulator (the only place ManiSkill can convert them) and "
                 "then replayed on the GPU simulator. A control mode is usable when at least 90% succeed at both "
                 "stages. This is the long cell; it saves after every job."),
    ("code", '!python scripts/step0_demos.py --gpu --count 60 --out "$OUT/demos.json"'),
    ("markdown", "Done. The results are in Drive, in `catch/step0/`. Download that folder into the repo as "
                 "`results/step0_colab/`."),
]


def main():
    cells = []
    for kind, text in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 0,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"}}}
    out = Path("notebooks/step0_colab.ipynb")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out, "with", len(cells), "cells")


if __name__ == "__main__":
    main()
