# Reproducing the results

[Research overview](../README.md)

## Set up

Run these commands from the checkout root with Python 3.11 and uv. The lockfile selects CPU PyTorch on Linux and Windows. The walking policies are Unitree's, pinned to one commit.

```bash
uv sync --locked --group physx
git clone https://github.com/unitreerobotics/unitree_rl_gym.git data/humanoid/unitree_rl_gym
git -C data/humanoid/unitree_rl_gym checkout --detach 276801e46c5d433564f24658bac64f254b7d2d4b
```

| Unitree asset | SHA-256 |
|---|---|
| `deploy/pre_train/g1/motion.pt` | `cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d` |
| `deploy/pre_train/h1/motion.pt` | `44a0fbceb81f3877833ae9a398d039bea1759cb0d3c8188181013885f70589eb` |

## Run the test suite

```bash
uv run --no-sync python -m pytest                        # unit tests, and the saved results rebuilt from their trials
uv run --no-sync python -m pytest -m "not slow" -n 8     # with the simulation tests, as CI runs them: half a minute in 8 processes
uv run --no-sync python -m pytest -m slow -n 8           # robots of every headline stage walked, read and pushed again: each must give its archived outcome exactly (about 5 minutes)
```

If Windows denies atomic renames in the default temp directory, add `--basetemp .pytest_cache/research-smoke`.

The charts and the video rebuild from the same saved trials: `python report/rebuild_ageing_figures.py` and `python report/render_video.py` (the video simulates its three runs again and needs the `physx` group). The paper is typeset with typst 0.15 and reads its tables from `results/`: `typst compile --root . report/paper.typ`.

## Run the experiments again

All of them run from a clean clone with the `physx` group. Each saves as it goes in `data/humanoid/stethoscope/` and resumes from there. The first makes the robots that most others use.

| Command | Stage | Time on a laptop, 17 workers |
|---|---|---|
| `python -m robot.ageing` | AG: robots that wear out and correct for it | a few hours |
| `python -m robot.real_g1` | RG, RG2, RG3: the reader on recordings of real G1s, and simulated robots that correct from it (needs the data below) | under an hour |
| `python -m robot.real_g1_loads` | RL: the everyday reader on the same recordings, with a load added; nothing is simulated | about a minute |
| `python -m robot.ageing_worlds` | AH: six ways of wearing; with `--capped`, AH2: a limit on the correction | a few hours |
| `python -m robot.ageing_motors` | RM: the same with realistic motors | about 3 hours |
| `python -m robot.ageing_everyday` | EL: everyday life: loads, old readings, weak and strong pushes | about 3 hours |
| `python -m robot.ageing_stronger`, then `python -m robot.ageing_calendar` | SC: a stronger correction, and the same told the average reading of all robots | about 5 hours |
| `python -m robot.ageing_rivals` | AR: stiffer joints, an integral term and another robot's reading | about 75 minutes |
| `python -m robot.retrained --robot g1` | WR: Unitree's walker trained further on worn robots. Training repeats only to rounding, so the trained weights are kept in `results/retrained-trials.json.gz` | about 7.5 hours |
| `python -m robot.informed` | TL: a controller that is told its wear, and one that is not. The trained weights are kept in `results/informed-trials.json.gz` | about 17 hours |
| `python -m robot.repeated` | TR: the untold controller of TL trained once more, from another random start (needs TL's trials, which are in the repository) | about 7 hours |
| `python -m robot.gearbox --data path/to/ME-AD` | GB: a real robot arm whose gearbox failed (needs the CSV files of [ME-AD](https://zenodo.org/records/20817531), CC BY-SA 4.0) | a few minutes |

`robot.real_g1` and `robot.real_g1_loads` read the recordings of three real G1s (843 MB, CC BY 4.0, Qiu et al., arXiv 2610.25988) and MuJoCo Menagerie's G1, each pinned to one commit:

```bash
uvx --from huggingface_hub hf download Open-IO/humanoid-g1-odometry --repo-type dataset --revision db621c57833e08a812b2ec8491aa0ca81f0ecb33 --local-dir data/real-g1
git clone https://github.com/google-deepmind/mujoco_menagerie.git data/humanoid/menagerie
git -C data/humanoid/menagerie checkout --detach 1b86ece576591213e2b666ebf59508454200ca97
```

`robot.layer` (Stage UL, about 3 hours 30 minutes with 15 workers) runs other projects' controllers, each pinned to one commit, and one more package:

```bash
get() { git clone "https://github.com/$1.git" "data/src-$2" && git -C "data/src-$2" checkout --detach "$3"; }
get amazon-far/holosoma holosoma 7ae6a21133f7572ee9bb3aa2033f4dd9df9be711
get unitreerobotics/unitree_rl_lab unitree_rl_lab 4960b84732b0c2ec593dccbfe963fda1bcd7b1e3
get google-deepmind/mujoco_playground mujoco_playground dbea7383c6cf4518c49dd8ae5292a771c790eece
get LeCAR-Lab/FALCON FALCON a967a6d8494f57777cf8d266a644ac8e45833301
get GalaxyGeneralRobotics/OpenTrack OpenTrack cb9b751993a2483e5d1805a2565ddbfe950c04c9
uv pip install onnxruntime==1.32.0
python -m robot.layer
```

`python -m robot.stop` (Stage FH, about 6 hours with 15 workers) uses the same downloads and the `physx` packages. Stage SS ran with the same command at commit `0d3be7e`.

The first test (`results/layer-first*`) ran at commit `a785878`.

`python -m robot.gmt data/gmt 15 24 even` (or `two`) repeats the practice under [GMT](https://github.com/zixuan417/humanoid-general-motion-tracking), cloned to `data/gmt` at commit `2a590de25a1eb08e47491977a738549c22f16e1f`. The practice tables, in the README of commit `a785878`, came from the code at commit `af27d02`. `onnxruntime` is not in the lock file, so a later `uv sync` removes it. The `get` above needs bash.

## The earlier studies

The code, results and instructions of the two earlier studies are on the branches [`safety-study`](https://github.com/jastijayakrishna/Specimen/blob/safety-study/report/reproduce.md) and [`recovery-study`](https://github.com/jastijayakrishna/Specimen/blob/recovery-study/report/reproduce.md). `results/walker-settings.json` holds the few numbers this study takes from them, unchanged: the push-recovery reflex, the contact estimate, the alarm's threshold, and each joint's mean torque in quiet walking.
