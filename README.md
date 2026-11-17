# Catch

Can a robot notice trouble from its own body signals and learn a recovery response while keeping its original controller frozen? Catch is an independent research project by Jaya Krishna J. I started with grasp failures on a simulated Franka arm, then used two simulated humanoids to ask what transfers between bodies and what needs to be learned again.

**Main result.** Three separate searches per humanoid found responses that reduced falls over 10 seconds after an alarm. On 600 paired test pushes per robot in MuJoCo, falls went from **275 to 92–115 on Unitree G1** and from **253 to 98–120 on Unitree H1**. The same alarm rule worked on both robots after per-robot threshold calibration. The recovery results are from simulation.

[Read the research report](docs/report.md) · [See the same push with and without recovery](docs/report.md#the-same-push-with-and-without-recovery) · [Rebuild the main figure](docs/report.md#reproduce-the-main-result) · [Download the 1,200 paired test outcomes](docs/humanoid_recovery_trials.csv)

![Fall counts for the unchanged policy, the hand-written response, and three practice runs on each humanoid](docs/humanoid_recovery.png)

## The eight steps

Each step is a folder in `experiments/`. Each keeps its results in its own `results/` folder, next to its code. The paths in the last column are inside the step's folder.

| Step | Folder | The question it asks | Results and write-up |
|---|---|---|---|
| 1 | `experiments/step1_detect/` | Does the mismatch between expected and sensed contact notice a failure in time? | `results/pilot/REPORT.md` (replayed demos), `results/policy/REPORT.md` (a policy that reacts), with the JSON files beside them |
| 2 | `experiments/step2_recover/` | Does acting on the alarm turn failures into successes? | `results/PickCube-v1.json`, `results/PickCube-v1_placebo.json` |
| 3 | `experiments/step3_learn/` | Can the robot learn by practice which fix suits which failure? | `results/gate_check.json`, `results/variants_check.json` |
| 4 | `experiments/step4_second_engine/` | Does the detector still work when MuJoCo replaces PhysX? | `results/PickCube-v1.json` |
| 5 | `experiments/step5_baseline/` | Does expected-versus-sensed contact beat a generic anomaly score on the same signals? | `results/anomaly_baseline.json` |
| 6 | `experiments/step6_real_robot/` | Do the arm model and the physics checks hold on recorded data from a real Franka arm (REASSEMBLE)? | `NOTES.md`, `results/` |
| 7 | `experiments/step7_humanoid/` | Can a walking humanoid detect a disturbance and find a recovery response through practice? | [Experiment log](experiments/step7_humanoid/NOTES.md), [main results](experiments/step7_humanoid/results/self_found.json) |
| 8 | `experiments/step8_pick/` | Can the arm discover motions for new simulated objects, and does memory make search faster? | [Experiment log](experiments/step8_pick/NOTES.md), [fifth-run replication](experiments/step8_pick/results/live5.json) |

Two more documents:

- [docs/design.md](docs/design.md): the design of step 1. Changes made later are in section 16.
- [docs/research-review.md](docs/research-review.md): related work, and what Catch can and cannot claim.

## Install and test

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.11.

```bash
uv sync
uv run python -m pytest -q                              # the library's tests, in tests/
uv run python -m pytest experiments/step2_recover -q    # one step's tests; the same for steps 1 to 6
```

Tests marked `sim` start the ManiSkill CPU simulator and are slower. Add `-m "not sim"` to skip them.

Steps 4 and 7 also need MuJoCo. Its version is in `experiments/step4_second_engine/requirements.txt`.

Step 7 has its own way to run tests, because it loads downloaded code from `data/`:

```bash
.venv/Scripts/python.exe -I -m pytest experiments/step7_humanoid -q
```

On Linux or macOS the interpreter is `.venv/bin/python`.

## Run each step

Run every command from the repo root. Every command below runs on the CPU. Most programs skip work that is already saved, so they can be stopped and started again.

**Step 1: detect.** First on replayed demos, then with a policy that reacts.

```bash
uv run python -m mani_skill.utils.download_demo PickCube-v1    # also PushCube-v1 and StackCube-v1
uv run python -m experiments.step1_detect.check_laptop         # checks the sensing on the CPU simulator
uv run python -m experiments.step1_detect.pilot_record PickCube-v1    # then PushCube-v1 and StackCube-v1
uv run python -m experiments.step1_detect.pilot_eval           # trains and scores the detectors
uv run python -m experiments.step1_detect.pilot_tables         # prints the tables
```

```bash
uv run python -m experiments.step1_detect.policy_record PickCube-v1
uv run python -m experiments.step1_detect.policy_eval PickCube-v1
uv run python -m experiments.step1_detect.policy_tables PickCube-v1
```

The three later checks of this step are listed under "Reproduce" in `experiments/step1_detect/results/policy/REPORT.md`.

A camera policy needs a GPU, so it has a notebook for Google Colab: `notebooks/catch_colab.ipynb`. Upload it to Colab, choose a T4 GPU, and run all cells. The notebook carries the code. Its results land in Google Drive under `catch/`. Copy them into `experiments/step1_detect/results/colab/`. After a change to the code, make the notebook again with `uv run python -m experiments.step1_detect.make_colab_notebook`.

**Step 2: recover.** Needs the recordings of step 1 (`pilot_record` and `policy_record`).

```bash
uv run python -m experiments.step2_recover.run PickCube-v1 --arm lift    # also --arm none, timer, home
uv run python -m experiments.step2_recover.report PickCube-v1
```

**Step 3: learn.** Needs the recordings of steps 1 and 2.

```bash
uv run python -m experiments.step3_learn.run PickCube-v1 --practice 5000
uv run python -m experiments.step3_learn.run PickCube-v1 --practice 5000 --test
```

**Step 4: a second simulator.** Needs the recordings of step 1's `pilot_record`, and MuJoCo.

```bash
uv run python -m experiments.step4_second_engine.run
```

**Step 5: a generic anomaly detector.** Needs the recordings and results of step 1.

```bash
uv run python -m experiments.step5_baseline.anomaly_baseline
```

**Step 6: a real robot.** Needs REASSEMBLE recordings in `data/reassemble/`. `fetch.py` and `port.py` in the step's folder say how to get them.

```bash
uv run python -m experiments.step6_real_robot.validate port
uv run python -m experiments.step6_real_robot.detect
```

**Step 7: a humanoid.** Needs a copy of `unitree_rl_gym` in `data/humanoid/unitree_rl_gym`. The step's `NOTES.md` names the exact version.

```bash
.venv/Scripts/python.exe -I experiments/step7_humanoid/run.py
.venv/Scripts/python.exe -I experiments/step7_humanoid/branch.py    # then learn.py, levers.py and decide.py
```

The video `docs/push_pairs.mp4` and the picture above are made from the test runs of `h1.py` and `practice.py`, once those have been recorded:

```bash
.venv/Scripts/python.exe -I experiments/step7_humanoid/video.py
```

**Step 8: new things to pick.** Needs the ready-made policy of step 1.

```bash
uv run python -m experiments.step8_pick.things 0 4    # records the bank of tries; run parts 0 to 3, each in its own process
uv run python -m experiments.step8_pick.learn         # the learner on the bank
```

The later experiment searches in live simulator trials. See the [fifth-run protocol](experiments/step8_pick/NOTES.md#fifth-run-replication-of-the-fourth-version-fixed-before-any-outcome) and the entry points in [live.py](experiments/step8_pick/live.py).

Each program's first lines say what it does, what it needs and what it writes.

## What is in `catch/`

`catch/` is the library that the steps share.

| Path | What it holds |
|---|---|
| `world.py` | the jobs, the seed ranges, the pinned versions and the constants |
| `sim.py`, `record.py`, `truth.py` | helpers for the simulator; the recorder (100 rows per second); the true contact state, used for training labels and grading only |
| `sense/` | the arm's body model, the estimate of outside torque and of force at the hand, the model of sensor errors, and checks of the torque readout |
| `detectors/` | the Catch detector (expected against sensed contact state) and the physics checks it is compared with |
| `calibrate.py`, `score.py` | alarm thresholds from successful runs; scoring of alarms |
| `replay.py`, `demos.py`, `stress/` | replay of recorded demos; rules for a job's control mode and time limit; the two mishaps, bump and drop |
| `policy.py`, `camera_policy.py` | runs of a policy with the recorder attached: the ready-made policies that come with ManiSkill, and a camera policy |
| `laptop.py`, `thermal.py` | rendering without a GPU; a guard that keeps the laptop's GPU cool |

## Where data lives

Recordings are large, so they are in `data/`, which is not in git. The programs create it.

| Folder | Step |
|---|---|
| `data/pilot/`, `data/policy/` | step 1 |
| `data/phase2/`, `data/placebo/` | step 2 |
| `data/phase3/` | step 3 |
| `data/phase4/` | step 4 |
| `data/reassemble/` | step 6 |
| `data/humanoid/` | step 7 |
| `data/pick/` | step 8 |

Some of these folders keep the steps' earlier working names (`phase2` is step 2, and so on). ManiSkill keeps its demos outside the repo, in `~/.maniskill/demos`.
