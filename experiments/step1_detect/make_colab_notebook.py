"""Write notebooks/catch_colab.ipynb. Edit the cells here, then run this script after committing.

The notebook carries the code itself: a snapshot of the last commit's `catch/`, `experiments/step1_detect/` and step-0
results, packed into one cell. So there is nothing to upload besides the notebook. Its cells only call
scripts from this repo; those were run on the laptop's CPU simulator first.

It also brings its own Python: the first cell builds a Python 3.12 environment from
notebooks/colab_requirements.txt and stops the run if that environment is not complete. Colab's own
Python (3.13) cannot install ManiSkill 3.0.1, which is how the first Colab run failed.
"""
import base64
import json
import subprocess
from pathlib import Path

PATHS = ["catch", "experiments/__init__.py", "experiments/step1_detect/*.py", "experiments/step1_detect/results/check_demos.json",
         "pyproject.toml", "notebooks/colab_requirements.txt"]
PYTHON = "3.12"          # the newest Python that ManiSkill 3.0.1's motion planner (mplib 0.1.1) is built for
UV = "0.13.7"            # the installer's version the environment was checked with
PY = "/content/venv/bin/python"

INTRO = """# Catch on Colab: camera-policy pilot and GPU-simulator checks

**How to run**
1. Runtime → Change runtime type → **T4 GPU**.
2. Runtime → **Run all**. Allow Google Drive when asked (results are saved there).
3. Keep this tab open. If the session is cut off, run all again: finished stages are skipped.

Results go to `MyDrive/catch/` in Drive: `camera_pilot/` and `step0/`. Copy both folders into the repo as `experiments/step1_detect/results/colab/` when it is done.

**What it does**
1. Unpacks the code (commit `{commit}`) and builds its own Python {python} environment with ManiSkill (a few minutes). If that fails, the notebook stops there with a message. It then finds out which NVIDIA library renders camera images on this machine.
2. Three quick checks of the GPU simulator.
3. The camera pilot: trains the camera Diffusion Policy on PickCube (ManiSkill's recipe, 30,000 iterations, 50 demos), applies the 60% success gate, then records about 1,200 runs with and without mishaps. This is the long part and its duration has not been measured yet.
4. A check that the demos of all ten jobs replay on the GPU simulator.

A first Colab run stopped at installation: Colab's Python 3.13 cannot install ManiSkill 3.0.1. This notebook no longer uses Colab's Python packages. Nothing after installation has run on Colab yet. The scripts were tested on a laptop's CPU simulator, with CPU rendering, in the same Python environment this notebook builds."""

SETUP = """from google.colab import drive
drive.mount('/content/drive')
import base64, io, json, os, subprocess, tarfile
CODE = "{payload}"
os.makedirs('/content/catch', exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode='r:gz').extractall('/content/catch')
%cd /content/catch
%env PYTHONPATH=/content/catch
DRIVE = '/content/drive/MyDrive/catch'
!mkdir -p "$DRIVE/step0"

# The notebook's own Python {python} environment, with exactly the package versions the scripts were tested with.
# Colab's own Python cannot be used: ManiSkill needs mplib 0.1.1, which has no build for Python 3.13.
# Colab presets installer settings (a constraints file with its own versions, its own choice of torch build).
# They must not reach this environment: the installer is a private copy, run without those settings.
preset = dict((n, os.environ[n]) for n in os.environ if n.startswith(('UV_', 'PIP_')))
for name in [n for n in preset if n.startswith('UV_')]:
    del os.environ[name]
if not os.path.exists('/content/uvtool/bin/uv'):
    !pip -q --isolated install --target /content/uvtool uv=={uv}
if not os.path.exists('{py}'):
    !/content/uvtool/bin/uv venv -q --no-config --managed-python --python {python} /content/venv
!/content/uvtool/bin/uv pip install --no-config --python {py} -r notebooks/colab_requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match
os.environ['PATH'] = '/content/venv/bin:' + os.environ['PATH']

# System packages for rendering. mesa-vulkan-drivers is the CPU-rendering fallback.
!apt-get -qq update > /dev/null
!apt-get -qq install -y --no-install-recommends libvulkan-dev mesa-vulkan-drivers > /dev/null
%env MPLBACKEND=Agg

# Stop here unless the environment is complete: nothing below can run without it.
found = subprocess.run(['{py}', '-c', "import sys, torch, mani_skill, sapien, gymnasium, numpy, diffusers, h5py; print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| mani_skill', mani_skill.__version__, '| sapien', sapien.__version__, '| gymnasium', gymnasium.__version__, '| numpy', numpy.__version__, '| diffusers', diffusers.__version__, '| code {commit}')"], capture_output=True, text=True)
print(found.stdout + found.stderr[-3000:])
assert found.returncode == 0, 'The Python environment did not install, so nothing below can run. Send the output of this cell back.'
assert '| cuda True' in found.stdout, 'No GPU here. Runtime > Change runtime type > T4 GPU, then Run all again.'

# Which NVIDIA library renders camera images here? ManiSkill's Colab instructions name libGLX; newer drivers may need libEGL.
for library in ['libGLX_nvidia.so.0', 'libEGL_nvidia.so.0']:
    with open('/content/nvidia_icd.json', 'w') as f:
        json.dump(dict(file_format_version='1.0.0', ICD=dict(library_path=library, api_version='1.2.155')), f)
    os.environ['VK_ICD_FILENAMES'] = '/content/nvidia_icd.json'
    !rm -f /content/render_try/render.json
    !{py} -m experiments.step1_detect.check_colab render --backend physx_cpu --num-envs 1 --steps 2 --out /content/render_try > /dev/null 2>&1
    renders = os.path.exists('/content/render_try/render.json') and 'error' not in json.load(open('/content/render_try/render.json'))
    print(library, 'renders' if renders else 'does not render')
    if renders:
        break
else:
    del os.environ['VK_ICD_FILENAMES']
    print('GPU RENDERING DID NOT START. The pilot will render on the CPU, which is slower; sections 1 and 3 will report errors.')

# Kept with the results, to explain any failure afterwards.
facts = subprocess.run('nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; head -2 /etc/os-release; env | grep -E "^(LD_LIBRARY|PYTHONPATH|MPLBACKEND|VK_)"; ls /usr/lib64-nvidia 2>/dev/null | grep -E "GLX|EGL|glcore|cuda" | head -20', shell=True, capture_output=True, text=True).stdout
facts = found.stdout + facts + 'installer settings Colab had preset: ' + json.dumps(preset) + chr(10)
open(DRIVE + '/versions.txt', 'w').write(facts)
print(facts)
print('The environment is ready.')"""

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
    ("code", '!timeout 900 {py} -m experiments.step1_detect.check_colab torque --num-envs 16 --out "$DRIVE/step0"\n'
             '!timeout 900 {py} -m experiments.step1_detect.check_colab determinism --num-envs 16 --out "$DRIVE/step0"\n'
             '!timeout 900 {py} -m experiments.step1_detect.check_colab render --num-envs 64 --out "$DRIVE/step0"'),
    ("markdown", "## 2. The camera pilot (long)\n\nTrains the policy, applies the gate and records the runs. "
                 "Uses the CPU simulator throughout; the GPU trains the policy, runs it and renders the camera. "
                 "Progress is copied to Drive after every stage."),
    ("code", '!{py} -m experiments.step1_detect.camera_pilot --out /content/pilot --mirror "$DRIVE/camera_pilot"'),
    ("markdown", "## 3. Do the demos replay on the GPU simulator?\n\nFor each of the ten jobs, 60 demos are converted "
                 "to the policy's control mode on the CPU simulator and then replayed on the GPU simulator. A control "
                 "mode is usable when at least 90% succeed at both stages. Saves after every job."),
    ("code", '!{py} -m experiments.step1_detect.check_demos --gpu --count 60 --out "$DRIVE/step0/demos.json"'),
    ("markdown", "## 4. Finish\n\nMakes sure everything is written to Drive. Results are in Drive under `catch/`."),
    ("code", "from google.colab import drive\ndrive.flush_and_unmount()\nprint('All results are saved to Drive.')"),
]


def main():
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *PATHS], capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit("commit the code first: the notebook packs the last commit, and these files differ from it:\n" + dirty)
    tar = subprocess.run(["git", "archive", "--format=tar.gz", "HEAD", *PATHS], capture_output=True, check=True).stdout
    payload = base64.b64encode(tar).decode()
    cells = []
    for kind, text in CELLS:
        for key, value in {"payload": payload, "commit": commit, "python": PYTHON, "uv": UV, "py": PY}.items():
            text = text.replace("{" + key + "}", value)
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
