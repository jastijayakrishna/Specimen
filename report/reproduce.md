# Reproducing Specimen's experiments

[Research overview](../README.md)

## Rebuild the Stage I figure from saved results

`python report/recovery/rebuild_recovery_figure.py` recomputes the fall counts from the [1,200 bundled test outcomes](../results/humanoid_recovery_trials.csv), checks them against `results/self_found.json` and redraws [the figure](recovery/humanoid_recovery.png). No simulator is needed. [Column definitions](recovery/humanoid_recovery_data.md)

## Replay one published pair on a CPU

Run these commands from the checkout root with Python 3.11 and uv. The replay uses the pinned Unitree assets and bundled trial outcomes. The lockfile selects CPU PyTorch on Linux and Windows.

```bash
uv sync --locked
git clone https://github.com/unitreerobotics/unitree_rl_gym.git data/humanoid/unitree_rl_gym
git -C data/humanoid/unitree_rl_gym checkout --detach 276801e46c5d433564f24658bac64f254b7d2d4b
uv run --no-sync python report/recovery/rebuild_recovery_figure.py
uv run --no-sync python replay.py
uv run --no-sync python replay.py h1
```

Replay checks the push and alarm rows, both fall times, and the relevant checkpoint's SHA-256. G1 uses seed 90000 and H1 uses seed 130000.

| Unitree asset | SHA-256 |
|---|---|
| `deploy/pre_train/g1/motion.pt` | `cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d` |
| `deploy/pre_train/h1/motion.pt` | `44a0fbceb81f3877833ae9a398d039bea1759cb0d3c8188181013885f70589eb` |

The [intervention validation protocol](recovery/validation.md) gives the CPU commands for the later sensor pilot, fresh force tests, and matched-budget search comparison.

## Run the test suite

From the repository root after installing the pinned assets, run the unit and report checks (`<10 s`) or the full CI suite (unit + MuJoCo simulation tests):

```bash
uv run --no-sync python -m pytest -q
uv run --no-sync python -m pytest -m "not slow" -q
uv run --no-sync python report/recovery/check_sensor_factorial.py
```

To include the long Monte Carlo calibration checks as well, run `uv run --no-sync python -m pytest -m "" -q`. Note that `test_branch` and `test_levers` simulation tests retain or regenerate `data/humanoid/runs/normal.npz` via `run.py`.

If Windows denies atomic renames in the default temp directory, add `--basetemp .pytest_cache/research-smoke` to the pytest command.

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

Add `--workers N` to each. Steps 1–5 take days on a laptop CPU; steps 6 and 7 a few hours each.

## Run the experiments

Use `uv run --no-sync python -I robot/recovery/<script>.py` from the repository root. The [experiment log](notes.md) gives the inputs, run order, and seed ranges. Run `run.py` to collect walking and disturbance data. The early recovery stages use `branch.py`, `learn.py`, `levers.py`, and `decide.py`. The earlier demo uses `video.py` after recording the `h1.py` and `practice.py` test runs. For Stage I practice, testing, and the ten-second follow-up, use the commands in [self_found.py](../robot/recovery/self_found.py).

Stage J asks whether that result depends on the velocity trigger, on the six knobs, or on learning a residual with the same budget. The protocol is fixed in the log. One piece per process, then the note is written only from the saved trials:

```bash
uv run --no-sync python -I robot/recovery/claim.py g1 triggers 1.5
uv run --no-sync python -I robot/recovery/claim.py
```

The same entry point takes `h1`, the other test strengths, and the parts `knobs`, `quiet`, `residual`, `contact-quiet` and `contact`. With no arguments it writes `results/claim.json` and `report/recovery/claim.md`. It does not resimulate.

Local simulator recordings and Unitree assets live in `data/humanoid/`. The bundled trial exports and experiment summaries live in `results/`.

To resume an interrupted validation or search run, use the exact source version that created its checkpoint. Relocating the code changed its source fingerprint. Use a fresh run directory when starting a study from this layout.
