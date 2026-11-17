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
- **Bumps cost it 35 points.** From the same 162 starts it succeeds 157 times without a bump and 101 times with one. Of 61 failures after a bump, 53 are missed grasps and 8 are unexpected contacts.
- **A bump lands in only 54% of runs.** This policy reaches the cube fast, and a bump is skipped once the hand has touched something.

## Detectors at the nominal error level (range over three training seeds)

| Detector | False alarms | Bump failures caught in time (61) | Reaction | Drops noticed within 0.5 s (250) |
|---|---|---|---|---|
| Physics checks | 5% | 67% | 0.17 s | 13% |
| Catch, as specified | 0% | 0% | – | 0% |
| Catch, job's own expectation | 1–3% | 70–80% | 0.29 s | 24–33% |
| same, gripper signals only | 3–4% | 89–90% | 0.17 s | 29–38% |
| gripper-only Catch + physics checks (fused) | 4% | 87–92% | 0.17 s | 25–33% |

## By sensor-error level (training seed 0)

| Detector | Measure | level 0 | level 1 | level 2 | level 4 |
|---|---|---|---|---|---|
| Physics checks | false alarms | 2% | 5% | 3% | 7% |
| Physics checks | bump failures caught | 66% | 67% | 61% | 67% |
| Catch, as specified | bump failures caught | 0% | 0% | 0% | 0% |
| Catch, job's own expectation | false alarms | 4% | 1% | 7% | 3% |
| Catch, job's own expectation | bump failures caught | 84% | 70% | 61% | 75% |
| Catch, gripper signals only | false alarms | 3% | 4% | 4% | 4% |
| Catch, gripper signals only | bump failures caught | 33% | 89% | 93% | 90% |
| Fused | false alarms | 2% | 4% | 2% | 2% |
| Fused | bump failures caught | 70% | 89% | 89% | 87% |

All numbers in this report were re-run on 2026-11-10 after a fix that makes a training seed give the same detector every time (amendment A22). Before it, the same seed gave 38% to 48% on one cell from run to run.

## What it shows

1. **The fused detector carries over to a reacting policy.** It catches 87–92% of this policy's bump failures at 4% false alarms. The policy moves very differently from the demos the feel network was trained on.
2. **False alarms are near the target, not guaranteed below it.** With 100 calibration runs every detector stays between 0% and 7% at every error level, against a 5% target. See the second check below for what 100 runs can and cannot promise.
3. **Catch as specified catches nothing here.** An expectation learned on other jobs does not fit this policy at all. This confirms amendment A11.
4. **A policy that feels its grasp does not need a drop alarm.** The drop numbers are low because the policy has already reacted within 0.05 s, so there is almost nothing left to notice. Only 5 drops ended in failure. The fused detector caught 0 or 1 of those 5 in time at the nominal level; five runs are too few to give a rate.
5. **The per-job expectation is the weaker half of the fused detector on its own.** With all signals it swings from 70% to 80% between seeds.

## Three checks after a review

### 1. Why perfect sensors look worse than noisy ones

Gripper-only Catch, five training seeds (`experiments/step1_detect/policy_level0_check.py`, `level0_check.json`).

| Trained on | Tested on | Bump failures caught | At exactly 5% false alarms on the test runs |
|---|---|---|---|
| perfect signals (level 0) | perfect signals | 30–57%, mean 43% | 36–64%, mean 56% |
| nominal noise (level 1) | nominal noise | 85–90%, mean 88% | 93–97%, mean 95% |
| nominal noise | perfect signals | 87–89%, mean 88% | 93–97%, mean 95% |
| perfect signals, expectation from all 96 runs instead of 50 | perfect signals | 64–93%, mean 81% | 66–95%, mean 84% |

- **Not chance.** The five seeds do not overlap between level 0 and level 1.
- **Not the threshold alone.** The gap stays when each detector gets the threshold that gives exactly 5% on the test runs.
- **The cause is the expectation network overfitting noise-free runs.** On perfect signals it fits its own 50 training runs far better than new normal runs: the 95th percentile of the top score is 2.0 on its training runs and 8.2 on calibration runs (1.4 and 3.2 with noise). In 28 of the 29 highest-scoring normal runs it expects "holding" while the gripper feels free, a median 0.13 s from a true change of contact. That pushes the threshold from about 3.5 to 7–10.
- **Sensor noise was acting as a regulariser.** Training on noisy signals removes the effect completely, also when the test signals are perfect. More expectation runs remove most of it.
- **Not changed yet.** The candidate rule is to train with nominal noise whatever the sensor. It is a design choice, pending a decision.

### 2. How firmly the 5% false-alarm target is met

2,000 more normal runs of the same policy, used by no detector for fitting or thresholds; 1,970 succeeded (`experiments/step1_detect/policy_false_alarms.py`, `false_alarms.json`).

| Detector, nominal error level | False alarms on the 1,970 runs, three seeds | 95% interval, widest |
|---|---|---|
| Physics checks | 4.0% | 3.2–5.0% |
| Catch, job's own expectation | 1.9–4.5% | 1.4–5.5% |
| Catch, gripper signals only | 3.2–4.0% | 2.5–4.9% |
| Fused | 3.4–3.7% | 2.6–4.6% |

- **With the thresholds the pilot used, the fused detector is below 5%** at every error level (2.2–3.7%). Two single detectors are above it at one level each: 6.0% and 6.2%.
- **That depends on which 100 runs set the threshold.** Drawing the 100 calibration runs again 2,000 times from all 2,362 normal runs gives a mean of 4.9%, as designed, but one threshold's own rate ranges from about 1.6% to 10%, and is above 5% for about 43% of draws. Theory says the same (1.6–9.9%, 44%). For the fused detector it is above 5% for 17–24% of draws.
- **So 100 runs keep the target on average, not every time.** A threshold that keeps to 5% with 95% confidence is the 99th of 100 scores instead of the 96th (`catch.calibrate.confident_threshold`). It stays below 5% in 96% of draws. For gripper-only Catch it measures 1.0–1.2% and costs about 10 points: 88–90% of bump failures caught becomes 77–80%.
- **Limits.** One job, one policy, one simulator. The fused detector has no confident version yet, because its two parts are calibrated separately.

### 3. Is the alarm in time to act?

Detection is not recovery, and nothing here recovers. This is an offline look at the 61 failed bump runs (`experiments/step1_detect/policy_actionable.py`, `actionable.json`). "Retry possible" is a geometric stand-in: the cube rests at its starting height, is not held, and lies within 0.15 m of the origin.

| Of 61 failures, three seeds | Physics checks | Gripper-only Catch | Fused |
|---|---|---|---|
| Caught in time (the pilot's rule) | 41 | 54–55 | 53–56 |
| Alarm while a retry is possible | 34 | 35–37 | 41–44 |
| Alarm too late for a retry | 22 | 20–22 | 14–16 |
| No alarm after the bump | 5 | 3–4 | 3–4 |

- **The window closes fast.** A retry is possible in all 61 runs when the trouble starts and in none at the end. The cube is a median 4 cm from its start then, 9 cm after 0.2 s, 29 cm after 1 s and 41 cm at the end.
- **The policy makes it worse by itself.** In 54 of 61 runs it reopens and closes again, and pushes the cube away.
- **Time is not the limit.** A median 4.5 s is left after the alarm; a clean run takes 1.9 s.
- **Drops show that an early signal can be acted on here.** The policy reads the simulator's "is grasped" flag, reopens 0.05 s after a drop and recovers 245 of 250. The detectors' alarms almost never come before that reaction (0–3 runs).
- **What would demonstrate it:** the same 300 bump seeds, paired, with and without "on alarm: open, lift, hand back to the policy", plus clean runs to price false alarms. It needs the detector running inside the control loop. That is Phase 2 work.

## What it does not show

- **Camera policies.** A policy that sees only images has no "is grasped" flag. Whether it recovers from drops, and whether Catch notices in time, is still open. That needs a trained camera policy, which needs a cloud GPU.
- **Other jobs.** By the held-for-1-s rule the shipped policies succeed in only 6 of 20 runs on PushCube and 5 of 20 on StackCube. Not investigated.
- **Selection.** The detector variants were chosen on the replay pilot, which used different episodes. No design choice was made on these runs.

## Reproduce

```bash
uv run python -m mani_skill.utils.download_demo PickCube-v1
uv run python -m experiments.step1_detect.policy_record PickCube-v1     # about 15 minutes, CPU only
uv run python -m experiments.step1_detect.policy_eval PickCube-v1       # about 20 minutes
uv run python -m experiments.step1_detect.policy_tables PickCube-v1
uv run python -m experiments.step1_detect.policy_level0_check PickCube-v1               # check 1, about 40 minutes
uv run python -m experiments.step1_detect.policy_record PickCube-v1 --sets holdout     # check 2, about 40 minutes
uv run python -m experiments.step1_detect.policy_false_alarms PickCube-v1              # about 30 minutes
uv run python -m experiments.step1_detect.policy_actionable PickCube-v1                # check 3, about 5 minutes
```
