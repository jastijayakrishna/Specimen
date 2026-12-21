# Is this robot still safe?

**Predicting a humanoid's hidden fall risk from its own quiet walking.** A simulation study on the Unitree H1 and G1.

**Jaya Krishna J** · Independent robotics research

[![Research artifact](https://github.com/jastijayakrishna/Specimen/actions/workflows/research-artifact.yml/badge.svg?branch=main)](https://github.com/jastijayakrishna/Specimen/actions/workflows/research-artifact.yml)

A humanoid with a worn or damaged leg joint can walk perfectly normally and still fall far more often when someone bumps into it. This project measures how common that is, and tests a way to catch it without ever pushing the real robot: **build a simulated twin of the robot from 40 seconds of its own quiet walking, and push the twin instead.**

![How well each method ranks the danger of robots that walk normally](report/safety.png)

*Each dot is how well a method orders robots from most to least dangerous (Spearman, with 95% intervals), on robots that never fell while walking. The dashed line is how reliable the danger labels themselves are: two independent halves of each robot's 160 pushes, stepped up to 160, agree at about this level. A method near the line ranks about as well as the labels allow.*

## The findings in one minute

1. **Damage that raises fall risk usually cannot be seen in normal walking.** Of the single-joint faults that made a robot significantly more likely to fall when pushed, 59% (H1, 39 of 66) and 86% (G1, 80 of 93) never caused a fall in 24 quiet walks. A walk test passes most dangerous robots.
2. **Comparing with known failures only works for failures you already know.** Matching a robot's walking against a library of 1,632 simulated robots ranks its danger well (Spearman 0.86 H1, 0.80 G1), but only when the library holds that kind of damage. Without it, the ranking drops to 0.38 and 0.24.
3. **A twin identified from quiet walking needs no library of failures.** It ranks danger at **0.84 (H1) and 0.87 (G1)**, close to the labels' own reliability of about 0.92. It finds 85% and 100% of the dangerous robots and flags no healthy one. About half the robots it flags are dangerous by the strict rule; nearly all the rest are damaged robots whose risk rose by less (median +7 and +6 points). Built on a deliberately wrong model of the robot (every mass off by up to 10%, the floor's grip wrong), it still ranks danger at 0.83 and 0.87. With the physics wrong as well, it still finds 91% (H1) and 98% (G1) of the dangerous robots and ranks at 0.81 and 0.78, but it misjudges some safe robots: see the limits below.

## How it works

Bridge engineers cannot load a bridge until it breaks to learn its safe load. They update a computer model from the bridge's everyday vibration and load-test the model instead. This project does the same for a walking robot.

```mermaid
flowchart LR
    A[Robot walks quietly<br>4 × 10 s] --> B[Estimate what changed:<br>motor strength, joint friction, payload]
    B --> C[Build a simulated twin<br>with those changes]
    C --> D[Push the twin<br>160 times]
    D --> E[Danger = twin's falls minus<br>a healthy robot's falls]
```

1. **Walk.** The robot walks quietly for 40 s and records what it already senses: joint angles and speeds, its IMU, and its own motor commands, with realistic encoder and IMU noise.
2. **Estimate.** Inverse dynamics with the robot's nominal model gives the torque each joint should have needed. A linear program explains the difference as three physical changes: each joint's loss of motor strength, each joint's extra friction, and a payload. Six known-healthy robots calibrate the estimate, as a maker would on new units.
3. **Twin.** A simulated copy of the robot with exactly those changes. Nothing is fitted to danger.
4. **Push.** The twin takes 160 random pushes in simulation: 200 ms on the pelvis in a random direction, with the same force for every robot of a model (enough to change the unloaded robot's speed by 1.25 m/s), so a loaded robot is pushed as hard as an unloaded one. If it falls more than 5 points more often than a healthy robot, the real robot is flagged for a check.

## Results

Robots that never fell while walking quietly: 194 (H1) and 202 (G1), of which 33 and 40 are genuinely dangerous.

| | H1 | G1 |
|---|---|---|
| **Twin**, ranks danger (Spearman) | **0.84** | **0.87** |
| Twin built on a wrong model (masses off by up to 10%, floor grip 0.8) | 0.83 | 0.87 |
| Twin with wrong physics as well (joint inertia ×3, damping, stiffer contact, another solver) | 0.81 | 0.78 |
| Library look-up, damage kind in the library | 0.85 | 0.80 |
| Library look-up, damage kind not in the library | 0.39 | 0.24 |
| Reliability of the danger labels (split halves of the 160 pushes) | 0.92 (0.90–0.94) | 0.92 (0.89–0.94) |
| Dangerous robots found by the twin | 85% (28 of 33) | 100% (40 of 40) |
| Healthy robots flagged by the twin | 0% | 0% |
| Flagged robots that are dangerous (precision) | 55% (28 of 51) | 52% (40 of 77) |
| Ranking robots with two changes at once (two faults, or a fault and a payload) | 0.93 | 0.90 |

All verdicts were fixed before the tests ran. The full write-up, with method details, every number by kind of damage and the diagnosis of each miss: **[Is this robot still safe? (write-up)](report/is-this-robot-still-safe.md)**.

## What it cannot do

- **Simulation only.** No real robot was used. To test robustness, the twin's model and physics settings were deliberately made wrong, but it runs in the same physics engine (MuJoCo) as the "real" robot.
- **Wrong physics misjudges safe robots.** With wrong joint dynamics and contact, the G1 twin no longer sees that a payload makes the robot steadier, so it orders safe robots poorly (0.78 overall, 0.09 below the exact twin, with an interval reaching 0.15, beyond the 0.10 set in advance). On the H1 it reads robots on a different floor or slope about 3.5 points too dangerous and flags 7 of 48 safe changed robots (15%, against 10% allowed). Runs with only one model wrong show the G1's loss is the simulator's and most of the H1's bias the identification's. Dangerous robots are still found (91% and 98%).
- **Very stiff knees and ankles are missed.** All five dangerous H1 robots the twin missed have heavy knee or ankle friction (four knees at 48–55 N m, one ankle at 19 N m). Quiet walking barely changes as that friction grows from 30 to 60 N m, while the danger climbs from 0 to +15 points. This is a limit of what quiet walking reveals with realistic sensors, not a bug.
- **Three code errors were found and fixed.** An outside audit found stale mass constants after a load was added, one simulator-only input in the identification, and a rounding error at the danger line. Every number here is from the corrected reruns; what changed is listed in the [erratum](ERRATUM.md).
- **Three kinds of change only:** weaker motors, joint friction and payload. Backlash, encoder offsets, heat and sensor faults are outside the twin.
- **Luck makes danger a rate.** With no response, 34% (H1) and 23% (G1) of pushes are coin flips: replayed 20 times from the moment the fall alarm fires, changing only the sensor noise, the robot falls on 10–90% of the replays. So danger is a fall rate over many pushes, and measuring it from 160 pushes limits any ranking to about 0.92.
- **Not every flag is a dangerous robot.** Half the flagged robots fall short of the strict danger rule (at least +10 points, p < 0.05), and a twin's own 160 pushes leave many robots too close to the line to call either way. A flag means "push-test this robot".

## How the results were produced

- **Pre-registered.** Each test's protocol, success rule and expected outcome were committed to the [lab notebook](report/notes.md) before its new simulations ran. The twin tests reuse robots, quiet walks and fits from an earlier stage (SN2) whose results had been read; what was fixed beforehand is the twin, its pushes and the verdicts. Results were read once.
- **Failures kept.** Failed tests stay in the record with a diagnosis of the cause, and a fix tested on fresh data when one was possible.
- **Rebuilt automatically.** Every number in the results table is rebuilt from saved trials by the test suite, which CI runs on every push.

## Reproduce

Python 3.11, [uv](https://docs.astral.sh/uv/) and the Unitree walking policies ([setup](report/reproduce.md)).

```bash
uv sync --locked
uv run python -m pytest                         # unit tests, and the saved results rebuilt from their trials
uv run python report/rebuild_safety_figure.py   # the figure above
uv run python -m robot.twin                     # rerun an experiment: needs earlier stages' runs in data/ (not in the repository; order in report/reproduce.md)
```

| Path | Contents |
|---|---|
| [`robot/walker.py`](robot/walker.py) | The frozen Unitree walker in MuJoCo: sensing, noise, pushes, the fall rule |
| [`robot/stethoscope.py`](robot/stethoscope.py) | Faults, quiet walks, pushes and the danger measure |
| [`robot/identify_sensed2.py`](robot/identify_sensed2.py) | Estimating a robot's changes from its sensed quiet walking |
| [`robot/twin.py`](robot/twin.py), [`robot/twin_mismatch.py`](robot/twin_mismatch.py) | The twin test and its robustness test |
| `robot/<stage>.py` | One file per experiment, each fixed beforehand in [`report/notes.md`](report/notes.md) |
| [`results/`](results/) | Every result and the saved trials it is rebuilt from |
| [`report/`](report/) | The write-up, the lab notebook and earlier reports |
| [`tests/`](tests/) | Unit tests and rebuild tests |

## Earlier work in this repository

Before this question, the project taught the same frozen walkers to recover from pushes without retraining them. Learned joint moves, added on top of the walker only after a fall alarm, cut H1 falls from 29% to 14% of 512 fresh pushes under noisy sensing. They held under motor torque and speed limits, needed relearning under a 20 ms motor delay, and carried to three walkers from other teams. Against retraining the walker with PPO the add-on was not better (169 against 140 falls of 1,024 pushes, no significant difference), and the two combined did best (108). [Full report](report/recovery/README.md) · [every failure and its fix](report/recovery/failures-and-fixes.md) · [the earlier hidden-fragility report](report/hidden-fragility.md).

## Citation

See [`CITATION.cff`](CITATION.cff). MIT licence.
