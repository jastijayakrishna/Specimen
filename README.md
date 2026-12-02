# Specimen

**Jaya Krishna J** · Independent robotics research

Specimen learns a temporary recovery move from simulated pushes while keeping the Unitree G1 and H1 walking policies frozen. The search uses no human demonstrations or pre-collected recovery dataset.

[One-page research brief](report/stage-i.md) · [Full report](report/README.md) · [Video](report/push_pairs.mp4) · [Trial data](results/humanoid_recovery_trials.csv)

## Run one replay

Run this from the repository root with the project’s Python environment active. [Setup instructions](report/reproduce.md#replay-one-published-pair-on-a-cpu)

```bash
python replay.py
python replay.py --watch       # open the live 3D MuJoCo viewer
```

To inspect any disturbance (`push`, `force`, `slip`, `weak`, `quiet`), monitor (`velocity`, `gyro`, `fused`), or controller (`self_found_0`, `quicker`, `lateral_capture_ema`, `carry_on`) live:

```bash
python -m robot.watch --robot g1 --mishap force --speed 0.8 --trigger fused --action lateral_capture_ema
```

Add `h1` to replay the H1 trial. Each run checks the alarm timing and both outcomes against the published trial.

## Folder map

| Path | What’s there |
|---|---|
| [`robot/`](robot/) | Simulator, alarm, recovery, and learning code |
| [`results/`](results/) | Saved outcomes and trial data |
| [`report/`](report/) | Research write-up, figures, video, and experiment notes |
| [`tests/`](tests/) | All tests |
| `data/` | Local Unitree assets and simulator recordings |
| `application/` | Private application drafts, when present |

[![The same simulated push, shown twice. The Unitree G1 falls with its original walking policy and stays upright with a temporary recovery response.](report/push_pair.gif)](report/push_pairs.mp4)

*Same simulated G1 push and same state at the alarm. The left runs the original walking policy. The right runs a response selected from hand-written candidates in an earlier practice experiment. The full video also shows cases where intervening caused a fall.*

## What I built

I built a system that detects disturbances from body signals, briefly intervenes, and hands control back to the original policy. The question is **which parts of recovery transfer to a different body?**

On the Unitree G1 and H1, I estimated pelvis velocity from joint encoders, a gyro, and simulator foot forces. A sudden change relative to the previous gait cycle triggers the alarm. The same rule worked on both robots after calibrating each robot’s threshold, but a recovery that helped the G1 made the H1 fall more often. That was the reason to give each robot its own search.

I specified six adjustable parameters, including gait-clock speed, joint torque scaling, and how long the intervention lasts. Specimen used Thompson sampling to choose what to try and updated its choices from a binary outcome: did the robot stay upright for five seconds? Each run used 1,500 simulated pushes to search and 500 fresh pushes to confirm its finalist against the original policy. In the paired tests, the selected settings stayed fixed and the original policy resumed control after each intervention. [Search and evaluation code](robot/self_found.py)

## How this fits with prior work

Researchers have demonstrated fall-safety behaviors on a physical G1 using a few human demonstrations, and trained robust humanoid walking controllers end to end from simulated experience. Specimen investigates a smaller question: can a robot keep its existing walking policy and learn a short, body-specific intervention from push trials alone? [Hardware fall-safety study](https://arxiv.org/abs/2511.07407) · [End-to-end humanoid locomotion study](https://arxiv.org/abs/2512.01996) · [Comparison in the report](report/README.md#how-this-fits-with-prior-work)

## What the experiments showed

| Falls within 10 seconds of the alarm | Unitree G1 | Unitree H1 |
|---|---:|---:|
| Original walking policy | 275 | 253 |
| Best hand-written response on these test cases | 125 | 182 |
| Responses from three independent searches | **102 / 115 / 92** | **102 / 120 / 98** |

Each robot had **600 paired test pushes** in MuJoCo. Each column compares responses on the same saved alarm states. The longer evaluation caught late falls on the H1, and all six responses still improved on the original policy. [Result figure and paired comparisons](report/README.md) · [Experiment log](report/notes.md#stage-i-results-resultsself_foundjson-fresh-seeds-read-once)

**Where the evidence stops.** The headline experiments use exact simulated foot forces, one walking policy per robot, and scripted velocity kicks. In a fresh simulation study with estimated contact, sensor noise, and finite-duration forces, Specimen’s trigger missed the predeclared improvement over a calibrated gyro threshold on both robots. [Validation results](report/validation.md#results)

**Same force, four sensor conditions.** In a larger paired follow-up at independently selected force levels, gyro had fewer falls than Specimen with estimated contact and full noise. G1 recorded 32 versus 71 falls and H1 recorded 78 versus 120, out of 256 disturbances per robot. [Protocol, results, and trial export](report/sensor-factorial.md)

**Learning at a new walking speed.** After 32 recovery-practice pushes at 0.4 m/s, the G1 could reuse its chosen response at 0.8 m/s. It averaged 12.5 falls on 96 fresh pushes across four practice runs. Starting from scratch averaged 39 falls after five new tries. Continuing to learn selected the same actions as frozen reuse at every checkpoint. [Transfer experiment and trial data](report/speed-transfer.md)

**Closing the noisy-monitor latency gap.** Replacing raw `felt_v` with a complementary IMU-kinematics filter and standardized gyro fusion on the exact 256-episode `both` holdout cut falls from 71 to 37 on G1 (`p = 5.38e-6`) and from 120 to 84 on H1 (`p = 2.57e-5`), reducing median post-onset alarm delay from 380–400 ms to 140–200 ms with zero quiet falls caused. [Fused monitor study](report/fused-monitor.md) · [Counterfactual uplift gate](report/uplift-gate.md) · [Lateral capture study](report/lateral-recovery.md)

## Rebuild the main figure

From the repository root, with Python 3.11 and Matplotlib:

```bash
python report/rebuild_recovery_figure.py
```

The script checks the fall counts and paired outcomes against the saved experiment summary, then rebuilds the figure from the [1,200 bundled test cases](results/humanoid_recovery_trials.csv). This check requires no simulator or robot checkpoints. [Data provenance](report/humanoid_recovery_data.md) · [Full setup and run commands](report/reproduce.md)

## Follow a push through the code

To study the code, follow one push through the [walker](robot/walker.py), [alarm](robot/run.py), and [recovery response](robot/levers.py). Then see how Specimen [learns the response](robot/self_found.py) and [compares alarm rules](robot/sensor_factorial.py).
