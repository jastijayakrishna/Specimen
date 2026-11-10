# Closed-loop pilot on PickCube (2026-11-10)

The replay pilot ([../pilot/REPORT.md](../pilot/REPORT.md)) replayed recorded demos, so the robot never reacted to a mishap. This pilot repeats it with a policy that does react. It ran on the laptop's CPU simulator and used no GPU.

It is still not a Phase 1 result: one job, a policy that reads the simulator's state, and the CPU simulator.

## Setup

- **Policy.** The PPO policy that ManiSkill ships with PickCube's demos. It reads the simulator's state, including the cube's pose and an "is grasped" flag. It was not trained here.
- **Episodes.** 1,100 runs: 100 for the expectation network, 100 for thresholds, and 300 each of clean, drop and bump. The clean, drop and bump runs start from the same 300 seeds.
- **Success.** The task's check holds for 1 s within 5 s (100 control steps).
- **Detectors.** Built as in the replay pilot. The feel network and the physics checks come from demo replays of the other two jobs (PushCube, StackCube). From PickCube they get only successful runs of this policy.
- **Scoring.** As in the replay pilot: an alarm needs 30 ms above the threshold, "in time" is within 0.5 s of the start of trouble, and alarms before a mishap count against the detector.

## What the policy does

| Runs | Counted | Succeeded | Mean length |
|---|---|---|---|
| nothing goes wrong | 300 of 300 | 293 (98%) | 2.1 s |
| drop landed | 250 of 300 | 245 (98%) | 2.8 s |
| bump landed | 162 of 300 | 101 (62%) | 3.3 s |

- **Drops cost it nothing.** It commands the gripper open 0.05 s after every drop and holds the cube again after a median of 0.33 s. It can do that because the simulator's "is grasped" flag is one of its inputs.
- **Bumps cost it 36 points.** Of 61 failures after a bump, 53 are missed grasps and 8 are unexpected contacts.
- **A bump lands in only 54% of runs.** This policy reaches the cube fast, and a bump is skipped once the hand has touched something.

## Detectors at the nominal error level (range over three training seeds)

| Detector | False alarms | Bump failures caught in time (61) | Reaction | Drops noticed within 0.5 s (250) |
|---|---|---|---|---|
| Physics checks | 5% | 67% | 0.17 s | 13% |
| Catch, as specified | 0% | 0% | – | 0% |
| Catch, job's own expectation | 2–3% | 67–87% | 0.27 s | 38–68% |
| same, gripper signals only | 3–4% | 79–84% | 0.17 s | 19–22% |
| gripper-only Catch + physics checks (fused) | 3–4% | 85–92% | 0.17 s | 15–22% |

## By sensor-error level (training seed 0)

| Detector | Measure | level 0 | level 1 | level 2 | level 4 |
|---|---|---|---|---|---|
| Physics checks | false alarms | 2% | 5% | 3% | 7% |
| Physics checks | bump failures caught | 66% | 67% | 61% | 67% |
| Catch, as specified | bump failures caught | 0% | 0% | 0% | 0% |
| Catch, job's own expectation | false alarms | 4% | 2% | 3% | 3% |
| Catch, job's own expectation | bump failures caught | 20% | 67% | 59% | 52% |
| Catch, gripper signals only | false alarms | 3% | 3% | 3% | 4% |
| Catch, gripper signals only | bump failures caught | 38% | 84% | 85% | 79% |
| Fused | false alarms | 3% | 4% | 3% | 1% |
| Fused | bump failures caught | 72% | 92% | 85% | 87% |

## What it shows

1. **The fused detector carries over to a reacting policy.** It catches 85–92% of this policy's bump failures at 3–4% false alarms. The policy moves very differently from the demos the feel network was trained on.
2. **False alarms are now on target.** With 100 calibration runs instead of 40, every detector stays between 0% and 7% at every error level, against a 5% target. The replay pilot ranged from 0% to 16%.
3. **Catch as specified catches nothing here.** An expectation learned on other jobs does not fit this policy at all. This confirms amendment A11.
4. **A policy that feels its grasp does not need a drop alarm.** The drop numbers are low because the policy has already reacted within 0.05 s, so there is almost nothing left to notice. Only 5 drops ended in failure. The fused detector caught none of those 5 in time, on any seed; five runs are too few to give a rate.
5. **The per-job expectation is the weaker half of the fused detector on its own.** With all signals it swings from 67% to 87% between seeds.

## What it does not show

- **Camera policies.** A policy that sees only images has no "is grasped" flag. Whether it recovers from drops, and whether Catch notices in time, is still open. That needs a trained camera policy, which needs a cloud GPU.
- **Perfect sensors look worse than noisy ones.** At error level 0 the Catch variants catch 20–38% of bump failures, against 67–84% at level 1 (one training seed).
  - **Diagnosis** (`scripts/policy_level0_check.py`, gripper-only Catch): without sensor noise the networks become overconfident, so a brief disagreement in a normal run scores very high. The top 5% of normal runs score above 7.4 at level 0 and above 3.6 at level 1, which puts the threshold at 8.4 instead of 3.7. Failures score higher at level 0 too (median 8.1 against 4.9), but not by enough.
  - **Not fixed.** Candidates are a cap on the score or a little noise in training at every level. That is a design choice for the practice phase, not one to make on these test runs.
- **Other jobs.** By the held-for-1-s rule the shipped policies succeed in only 6 of 20 runs on PushCube and 5 of 20 on StackCube. Not investigated.
- **Selection.** The detector variants were chosen on the replay pilot, which used different episodes. No design choice was made on these runs.

## Reproduce

```bash
uv run python -m mani_skill.utils.download_demo PickCube-v1
uv run python scripts/policy_record.py PickCube-v1     # about 15 minutes, CPU only
uv run python scripts/policy_eval.py PickCube-v1       # about 20 minutes
uv run python scripts/policy_tables.py PickCube-v1
```
