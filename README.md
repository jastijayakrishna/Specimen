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
| Camera policy in closed loop, and step 0 on the GPU simulator (Colab) | first Colab run failed at installation; notebook fixed (A21), second run pending |
| Three checks after a review: perfect sensors, false alarms, is the alarm in time to act | done ([results/policy/REPORT.md](results/policy/REPORT.md)) |
| Labeler, camera-based detectors, the other jobs' policies | not started |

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
| `catch/policy.py`, `catch/camera_policy.py` | closed-loop runs of a policy with the recorder: ManiSkill's shipped PPO policies, and the camera Diffusion Policy |
| `notebooks/catch_colab.ipynb`, `notebooks/colab_requirements.txt` | the camera pilot and the GPU-simulator checks, for Colab, and the Python packages it installs |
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

The closed-loop pilot with the shipped PPO policy:

```bash
uv run python scripts/policy_record.py PickCube-v1   # about 15 minutes
uv run python scripts/policy_eval.py PickCube-v1     # about 20 minutes
uv run python scripts/policy_tables.py PickCube-v1
```

## Next step: the camera pilot on Colab

The laptop cannot train the camera policy: its GPU reaches 86–88 °C within seconds of training, and the GPU simulator does not start under Windows or WSL. One Colab run does it instead.

1. Go to [colab.research.google.com](https://colab.research.google.com), choose **Upload**, and pick `notebooks/catch_colab.ipynb` from this folder. The notebook carries the code, so nothing else needs uploading.
2. Runtime → Change runtime type → **T4 GPU**.
3. Runtime → **Run all**, and allow Google Drive when asked.
4. Keep the tab open. If the session is cut off, run all again; finished stages are skipped.

Results land in Drive under `catch/`. Copy `catch/camera_pilot` and `catch/step0` into this folder as `results/colab/`, then score the detectors on the laptop:

```bash
uv run python scripts/policy_eval.py PickCube-v1 --data results/colab/camera_pilot/episodes/PickCube-v1-d50 --out results/camera
uv run python scripts/policy_tables.py PickCube-v1 results/camera
```

The first Colab run (2026-11-10) failed in its first cell: Colab's Python 3.13 cannot install ManiSkill 3.0.1. The notebook now builds its own Python 3.12 environment and stops with a message if that fails (A21). Its first cell and its scripts were run on the laptop at a tiny scale, under installer settings like Colab's. Still untested, because only Colab can exercise them: the real package download, GPU rendering, the GPU-simulator checks, and how long training takes. A training run that is cut off starts again from zero.
