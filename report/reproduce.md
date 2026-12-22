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
uv run --no-sync python -m pytest -m slow              # saved pushes simulated again: each must give its archived outcome exactly
```

If Windows denies atomic renames in the default temp directory, add `--basetemp .pytest_cache/research-smoke`.

The README's charts and video rebuild from the same saved trials: `python report/rebuild_safety_figure.py`, `python report/rebuild_ageing_figure.py` and `python report/render_video.py` (the video simulates its three runs again and needs the `physx` group).

## Rerun the safety study

The safety results are rebuilt from saved trials by `pytest tests/test_rebuild.py`. Rerunning the simulations needs every earlier stage's runs in `data/humanoid/stethoscope/`, which are not in the repository (each stage checkpoints there and resumes). In order, each reading the ones before it:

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
| 9 | `python -m robot.ageing` | AG: PhysX robots that wear out and correct for it (needs step 1 and the `physx` group) |

Add `--workers N` to each. Steps 1–5 take days on a laptop CPU; steps 6, 7 and 9 a few hours each.

## The earlier push-recovery study

Its code, results, tests and instructions are on the [`recovery-study` branch](https://github.com/jastijayakrishna/Specimen/blob/recovery-study/report/reproduce.md). Three of its results are read here: `results/realistic-search.json` and `results/new-moves.json` hold the recovery responses that Stages CF and DV replay, and `results/validation-fresh.json` the sensor settings of every simulated robot.
