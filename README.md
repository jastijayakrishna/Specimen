# Is this robot still safe?

**Predicting a humanoid's hidden fall risk from its own quiet walking.** A simulation study on the Unitree H1 and G1.

**Jaya Krishna J** · Independent robotics research

[![Research artifact](https://github.com/jastijayakrishna/Specimen/actions/workflows/research-artifact.yml/badge.svg?branch=main)](https://github.com/jastijayakrishna/Specimen/actions/workflows/research-artifact.yml)

A humanoid with a worn or damaged leg joint can walk perfectly normally and still fall far more often when someone bumps into it. This project measures how common that is, and tests a way to catch it without ever pushing the real robot: **build a simulated twin of the robot from 40 seconds of its own quiet walking, and push the twin instead.**

![How well each method ranks the danger of robots that walk normally](report/safety.png)

*Each dot is how well a method orders robots from most to least dangerous (Spearman, with 95% intervals), on robots that never fell while walking. The dashed line is how reliable the danger labels themselves are: two independent halves of each robot's 160 pushes, stepped up to 160, agree at about this level. A perfect twin, which also takes 160 pushes, would score about there; a method with no push noise of its own could reach about 0.96.*

## The findings in one minute

1. **Damage that raises fall risk usually passes a walk test.** Of the single-joint faults that made a robot significantly more likely to fall when pushed, 59% (H1, 39 of 66) and 86% (G1, 80 of 93) never caused a fall in 24 quiet walks. A robot can walk without falling and still be dangerous.
2. **Comparing with known failures only works for failures you already know.** Matching a robot's walking against a library of 1,632 simulated robots ranks its danger well (Spearman 0.85 H1, 0.80 G1), but only when the library holds that kind of damage. Without it, the ranking drops to 0.39 and 0.24.
3. **A twin identified from quiet walking needs no library of failures.** It ranks danger at **0.84 (H1) and 0.87 (G1)**, against a label reliability of about 0.92. It finds 85% and 100% of the dangerous robots and flags none of the 24 healthy ones. About half the robots it flags are dangerous by the strict rule; nearly all the rest are damaged robots whose risk rose by less (median +7 and +6 points). Built on a deliberately wrong model of the robot (every mass off by up to 10%, the floor's grip wrong), it still ranks danger at 0.83 and 0.87. With the physics wrong as well, it still finds 91% (H1) and 98% (G1) of the dangerous robots and ranks at 0.81 and 0.78, but it misjudges some safe robots: see the limits below.
4. **The ranking survives a different physics engine and a fleet of differing robots; the yes/no answer survives only in part.** With the "real" robots in PhysX, each with its own masses, motors, encoder zeros and floor, a MuJoCo twin still ranks danger at **0.81 (H1) and 0.73 (G1)**. Given a third answer, "I don't know", it clears 24 of 24 and 21 of 23 healthy robots and holds back 88% and 92% of the dangerous robots whose damage it cannot represent. But it clears 10 of the 28 dangerous H1s with damage it can represent, and on the G1 it holds back most harmless robots with unfamiliar damage.
5. **The twin is not the best ranker when push-tested damaged robots exist.** A linear model of danger on the same estimated changes, trained on other damaged robots' pushes, ranks at 0.91 (H1) and 0.86 (G1): better than the twin on the H1, level on the G1. Without training robots that share the kind of damage it collapses to 0.16 and −0.09. The twin's advantage is that it needs no damaged robot at all.
6. **A robot that reads its own wear can correct for it, and stay safer for longer.** Simulated robots whose every leg joint weakens, stiffens and loosens over a working life read the lost strength and added friction from 40 s of ordinary walking and ask their motors for what it takes away. At the end of the design life they fall on **26% (G1) and 24% (H1)** of hard pushes instead of 61% and 61%; new robots fall on 14% and 22%. Giving every robot the fleet's average correction does clearly worse, so each robot needs its own reading. How fast real joints wear is not known; the rates here are chosen.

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
| Linear model on the same estimates, trained on other damaged robots' pushes | 0.91 | 0.86 |
| ...trained without the robot's kind of damage | 0.16 | −0.09 |
| ...trained only on twins (no damaged robot needed) | 0.81 | 0.87 |
| Total size of the estimated changes, no model of danger | 0.55 | 0.35 |
| Twin of a PhysX robot, every robot its own unit (Stage XF: another 81 and 91 robots, damage it can represent) | 0.81 | 0.73 |
| Reliability of the danger labels (split halves of the 160 pushes) | 0.92 (0.90–0.94) | 0.92 (0.89–0.94) |
| Dangerous robots found by the twin | 85% (28 of 33) | 100% (40 of 40) |
| Healthy robots flagged by the twin | 0 of 24 | 0 of 24 |
| Flagged robots that are dangerous (precision) | 55% (28 of 51) | 52% (40 of 77) |
| Ranking robots with two changes at once (two faults, or a fault and a payload) | 0.93 | 0.90 |

### Robots that wear out (Stage AG)

24 robots per walker, each its own PhysX unit, pushed 48 times at each age. Every row but the first includes the [push-recovery reflex](#earlier-work). Falls per 100 pushes, by share of the design life:

| | G1: new | 0.5 | 1 | 1.5 | H1: new | 0.5 | 1 | 1.5 |
|---|---|---|---|---|---|---|---|---|
| The maker's robot, no reflex | 50 | 63 | 84 | 96 | 46 | 52 | 78 | 92 |
| No correction | 14 | 30 | 61 | 88 | 22 | 21 | 61 | 82 |
| The fleet's average reading, the same for every robot | 14 | 22 | 37 | 55 | 22 | 24 | 34 | 59 |
| **Its own reading** | 14 | **18** | **26** | **37** | 22 | **20** | **24** | **33** |
| Its true wear (motor strength and friction) | 14 | 20 | 32 | 43 | 22 | 19 | 21 | 30 |

Correcting for its own reading removes 71% (G1, 95% interval 64–77%) and 89% (H1, 83–97%) of the falls that wear adds. All seven verdicts were met; the seventh, against the fleet's average reading, was added and fixed after the first six were read, because the first "same for everyone" rival corrected less strongly. On the G1 the robot's own reading beats its true wear because it over-reads weakness and so corrects harder.

### How the verdicts were fixed

All verdicts were fixed before the tests ran, except that the linear and total-size rows were added afterwards and are exploratory. A healthy robot falls on 47% (H1) and 46% (G1) of these pushes, so the push is a hard one and danger is what damage adds to that. The full write-up, with method details, every number by kind of damage and the diagnosis of each miss: **[Is this robot still safe? (write-up)](report/is-this-robot-still-safe.md)**.

## What it cannot do

- **Simulation only.** No real robot was used. The hardest test puts the "real" robots in another physics engine (PhysX) than the twin's (MuJoCo), but it is still a simulator, and its spread between robots is chosen, not measured.
- **A fixed danger line does not fit a varied fleet.** Healthy H1s that differ only as built already differ in fall risk, so the line that clears 95% of them sits at +12 points, above the +10 that counts as dangerous. The twin also reads dangerous H1s about 7 points too low. Together these let 10 of 28 dangerous H1s through, although the ranking is good; a line at +10 would still let 7 through.
- **Wrong physics misjudges safe robots.** With wrong joint dynamics and contact, the G1 twin no longer sees that a payload makes the robot steadier, so it orders safe robots poorly (0.78 overall, 0.09 below the exact twin, with an interval reaching 0.15, beyond the 0.10 set in advance). On the H1 it reads robots on a different floor or slope about 3.5 points too dangerous and flags 7 of 48 safe changed robots (15%, against 10% allowed). Runs with only one model wrong show the G1's loss is the simulator's and most of the H1's bias the identification's. Dangerous robots are still found (91% and 98%). Calibrating on twins of 24 new healthy robots removes the H1's false flags (15% → 4%) at the cost of two dangerous robots.
- **Very stiff knees and ankles are missed.** All five dangerous H1 robots the twin missed have heavy knee or ankle friction (four knees at 48–55 N m, one ankle at 19 N m). Quiet walking barely changes as that friction grows from 30 to 60 N m, while the danger climbs from 0 to +15 points. A rule that says "this stiffness cannot be ruled out" catches 97% of the dangerous robots in the original test but only 64% (18 of 28) of a fresh set of H1 robots with stiff knees and ankles, so it is not a fix.
- **Three code errors were found and fixed.** An outside audit found stale mass constants after a load was added, one simulator-only input in the identification, and a rounding error at the danger line. Every number here is from the corrected reruns; what changed is listed in the [erratum](ERRATUM.md).
- **Three kinds of change only:** weaker motors, joint friction and payload. Encoder offsets, bent links, gear play and delay are outside the twin: it ranks robots with them poorly (0.55 and 0.35) and relies on "I don't know" for them. Heat and sensor faults are untested.
- **The wear is chosen, not measured.** No published wear rates of legged robots' joints were found, so an age is a share of life, not a number of years. Wear grows in a straight line and nothing breaks suddenly. Worn motors run hotter (1.6–1.8 times the heat of a new robot at the design life, corrected; more without the correction), and heat does not speed up the wear here.
- **The retirement check lets some worn G1s through.** After each reading, a twin decides whether the robot may stay in service. Robots that correct themselves serve 3.4 (G1) and 2.4 (H1) times as many ages as robots that stop when worn, but 13 of the 37 times it keeps a G1 in service, that robot falls at least 10 points more often than a new one (H1: 3 of 43).
- **Luck makes danger a rate.** With no response, 34% (H1) and 23% (G1) of pushes are coin flips: replayed 20 times from the moment the fall alarm fires, changing only the sensor noise, the robot falls on 10–90% of the replays. So danger is a fall rate over many pushes, and 160 pushes measure it with a reliability of about 0.92.
- **In the main test the healthy robots are one robot.** All 24 are the same model on different walks, so "0 of 24 flagged" (95% interval 0–14%) covers sensor and walk noise, not the spread of a real fleet. With wrong physics in the identification alone, 17% (H1) and 13% (G1) of them are flagged.
- **Not every flag is a dangerous robot.** Half the flagged robots fall short of the strict danger rule (at least +10 points, p < 0.05), and a twin's own 160 pushes leave many robots too close to the line to call either way. A flag means "push-test this robot".

## How the results were produced

- **Pre-registered.** Each test's protocol, success rule and expected outcome were committed to the [lab notebook](report/notes.md) before its new simulations ran. The twin tests reuse robots, quiet walks and fits from an earlier stage (SN2) whose results had been read; what was fixed beforehand is the twin, its pushes and the verdicts. Results were read once.
- **Failures kept.** Failed tests stay in the record with a diagnosis of the cause, and a fix tested on fresh data when one was possible.
- **Rebuilt automatically.** Every number in the results table is rebuilt from saved trials by the test suite, which CI runs on every push.

## Reproduce

Python 3.11, [uv](https://docs.astral.sh/uv/) and the Unitree walking policies ([setup](report/reproduce.md)).

```bash
uv sync --locked --group physx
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
| [`robot/twin_baselines.py`](robot/twin_baselines.py) | The twin against rankings made from the same estimates without pushing a twin |
| [`robot/fleet.py`](robot/fleet.py), [`robot/physx.py`](robot/physx.py) | The fleet of differing robots in PhysX, with damage the twin cannot represent and the "I don't know" answer |
| [`robot/ageing.py`](robot/ageing.py) | Robots that wear out, read their own wear and correct for it |
| [`robot/stages/`](robot/stages/) | Supporting and superseded safety stages: the library look-up, the first identifications, the twin's repairs |
| [`results/`](results/) | Every result and the saved trials it is rebuilt from |
| [`report/`](report/) | The write-up, the lab notebook and the earlier hidden-fragility report |
| [`tests/`](tests/) | Unit tests and rebuild tests |

## Earlier work

The push-recovery study that came before this question is kept whole, with its code, results and tests, on the [`recovery-study` branch](https://github.com/jastijayakrishna/Specimen/tree/recovery-study). It taught the same frozen walkers to recover from pushes without retraining them. Learned joint moves, added on top of the walker only after a fall alarm, cut H1 falls from 29% to 14% of 512 fresh pushes under noisy sensing. They held under motor torque and speed limits, needed relearning under a 20 ms motor delay, and carried to three walkers from other teams. Against retraining the walker with PPO the add-on was not better (169 against 140 falls of 1,024 pushes, no significant difference), and the two combined did best (108). [Full report](https://github.com/jastijayakrishna/Specimen/blob/recovery-study/report/recovery/README.md) · [every failure and its fix](https://github.com/jastijayakrishna/Specimen/blob/recovery-study/report/recovery/failures-and-fixes.md) · [the earlier hidden-fragility report](report/hidden-fragility.md).

## Citation

See [`CITATION.cff`](CITATION.cff). MIT licence.
