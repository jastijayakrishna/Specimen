# Catch

A simulated one-arm robot that notices its own mistakes by comparing what it expects to feel with what it feels.

- **Design:** [docs/superpowers/specs/2026-11-10-catch-phase1-design.md](docs/superpowers/specs/2026-11-10-catch-phase1-design.md). Amendments are in §16.
- **Current plan:** [docs/superpowers/plans/2026-11-10-catch-step0-laptop.md](docs/superpowers/plans/2026-11-10-catch-step0-laptop.md).
- **Earlier project (Specimen):** branch `phase1` (local only). Catch is on `main`.

## Status (2026-11-10)

The laptop stage is done. It ran on ManiSkill's CPU simulator with no camera and no trained policy.

| Piece | State |
|---|---|
| Sensing pipeline: joint torques → outside torque → force at the hand | built and checked against the simulator ([results/step0_laptop.json](results/step0_laptop.json)) |
| Grip margin and the heavy/slippery levels | measured, preliminary |
| Feasibility pilot on demo replays | done ([results/pilot/REPORT.md](results/pilot/REPORT.md)) |
| Step 0, demo check on the CPU simulator | done for all ten jobs ([results/step0_demos.json](results/step0_demos.json)) |
| Closed-loop pilot with a reacting policy (PickCube) | done ([results/policy/REPORT.md](results/policy/REPORT.md)) |
| Step 0 on the GPU simulator (Colab) | notebook written, not yet run |
| Policies, cameras, labeler, camera-based detectors | not started |

Neither pilot is a Phase 1 result. Both use the CPU simulator; the first replays demos, and the second uses a ready-made policy that reads the simulator's state instead of a camera.

## Layout

| Path | What it holds |
|---|---|
| `catch/world.py` | jobs, seed ranges, pinned versions, constants |
| `catch/sense/` | the arm's body model per robot, the momentum observer, the sensor error model |
| `catch/record.py`, `catch/truth.py` | 100 Hz recorder; contact-state truth |
| `catch/replay.py`, `catch/stress/` | demo replay; bump and drop mishaps |
| `catch/detectors/` | Catch (felt vs expected contact state) and the physics checks |
| `catch/calibrate.py`, `catch/score.py` | thresholds from successful runs; scoring |
| `scripts/` | step-0 checks, pilot recording, evaluation and tables |
| `notebooks/step0_colab.ipynb` | step 0 on the GPU simulator |
| `data/` | recordings (not in git) |

## Run it

```bash
uv sync
uv run pytest -q                                   # about 2 minutes; includes simulator tests
uv run python -m mani_skill.utils.download_demo PickCube-v1    # also PushCube-v1, StackCube-v1
uv run python scripts/step0_laptop.py              # sensing checks and grip margin
uv run python scripts/pilot_record.py PickCube-v1  # then PushCube-v1 and StackCube-v1
uv run python scripts/pilot_eval.py                # trains and scores the detectors
uv run python scripts/pilot_tables.py              # prints the result tables
```

Everything here runs on the CPU. On Windows the installed torch is CPU-only, so nothing uses the laptop's GPU.

## Next step: step 0 on Colab

1. In this folder: `git bundle create catch.bundle main`
2. Upload `catch.bundle` to Google Drive, in a folder named `catch`.
3. Open `notebooks/step0_colab.ipynb` in Colab, choose a T4 GPU, and run all cells.
4. The notebook writes one file per check to `catch/step0/` in Drive: the joint-torque readout, repeatability, camera rendering speed, policy training time, and the demo replays. Download that folder into the repo as `results/step0_colab/`.

Every cell calls a script that already ran on the CPU simulator (`scripts/step0_colab.py`, `scripts/step0_demos.py`). The GPU simulator does not start on this laptop, under Windows or WSL, so those parts are still untested.
