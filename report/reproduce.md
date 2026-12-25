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
uv run --no-sync python -m pytest                      # unit tests, and the saved results rebuilt from their trials
uv run --no-sync python -m pytest -m "not slow"        # with the simulation tests, as CI runs it
uv run --no-sync python -m pytest -m slow              # robots of every headline stage walked, read and pushed again: each must give its archived outcome exactly (about 10 minutes)
```

If Windows denies atomic renames in the default temp directory, add `--basetemp .pytest_cache/research-smoke`.

The README's charts and video rebuild from the same saved trials: `python report/rebuild_safety_figure.py`, `python report/rebuild_ageing_figures.py` and `python report/render_video.py` (the video simulates its three runs again and needs the `physx` group). The paper is typeset with typst 0.15 and reads its tables from `results/`: `typst compile --root . report/paper.typ`.

## Rerun the safety study

The safety results are rebuilt from saved trials by `pytest tests/test_rebuild.py`. **The ageing study (steps 9 and 11 to 14) runs from a clean clone.** Steps 2 to 8 need the earlier stages' runs in `data/humanoid/stethoscope/`, which are not in the repository (each stage checkpoints there and resumes). In order, each reading the ones before it:

| Step | Command | Stages |
|---|---|---|
| 1 | `python -m robot.stethoscope` | ST: faults, quiet walks, pushes, the healthy reference |
| 2 | `python -m robot.stages.fault_library`, `fresh_faults`, `calibration`, `mixed_faults`, `fault_pairs`, `benign`, `benign_masses`, `benign_library` | ST-L, ST-F, CO, MX, MP, BV, BM, BL: the look-up library and its tests |
| 3 | `python -m robot.stages.healthy_baseline` | HB: the healthy fall chance averaged over 9 noise streams |
| 4 | `python -m robot.stages.margin` | MG: the look-up baselines over every stage's robots |
| 5 | `python -m robot.identify_sensed`, then `identify_sensed2` | SN, SN2: the test robots, their quiet walks and fits |
| 6 | `python -m robot.twin` | TW2: the twin |
| 7 | `python -m robot.twin_mismatch --stage tm2` (then `tp2`, `tx-fit`, `tx-sim`) | the twin on a wrong model and wrong physics |
| 8 | `python -m robot.fleet` | XF: a fleet of differing robots in PhysX (needs `uv sync --group physx`) |
| 9 | `python -m robot.ageing` | AG: PhysX robots that wear out and correct for it (needs only the `physx` group) |
| 10 | `python -m robot.real_g1` | RG, RG2, RG3: the reader on recordings of real G1s, and simulated robots that correct from it (needs step 9 and the data below) |
| 11 | `python -m robot.ageing_worlds` | AH: six ways of wearing; with `--capped`, AH2: a limit on the correction (needs only the `physx` group) |
| 12 | `python -m robot.ageing_rivals` | AR: stiffer joints, an integral term and another robot's reading on step 9's robots (needs only the `physx` group) |
| 13 | `python -m robot.arms` | AM: G1s with their arms freed, legs corrected or not (needs only the `physx` group) |
| 14 | `python -m robot.retrained --robot g1` | WR: Unitree's walker trained further on worn robots, on step 9's robots (needs only the `physx` group) |
| 15 | `python -m robot.gearbox --data path/to/ME-AD` | GB: a real robot arm whose gearbox failed (needs the CSV files of [ME-AD](https://zenodo.org/records/20817531), CC BY-SA 4.0; a few minutes) |

Add `--workers N` to each. Steps 1–5 take days on a laptop CPU; steps 6, 7, 9 and 11 a few hours each, step 10 under an hour, step 12 about 75 minutes, step 13 about 6 hours, step 14 about 7.5 hours (its training is only repeatable to rounding, so the trained weights are kept in `results/retrained-trials.json.gz`).

Step 10 reads the recordings of three real G1s (843 MB, CC BY 4.0, Qiu et al., arXiv 2610.25988) and MuJoCo Menagerie's G1, each pinned to one commit:

```bash
uvx --from huggingface_hub hf download Open-IO/humanoid-g1-odometry --repo-type dataset --revision db621c57833e08a812b2ec8491aa0ca81f0ecb33 --local-dir data/real-g1
git clone https://github.com/google-deepmind/mujoco_menagerie.git data/humanoid/menagerie
git -C data/humanoid/menagerie checkout --detach 1b86ece576591213e2b666ebf59508454200ca97
```

## The earlier push-recovery study

Its code, results, tests and instructions are on the [`recovery-study` branch](https://github.com/jastijayakrishna/Specimen/blob/recovery-study/report/reproduce.md). Three of its results are read here: `results/realistic-search.json` and `results/new-moves.json` hold the recovery responses that Stages CF and DV replay, and `results/validation-fresh.json` the sensor settings of every simulated robot.
