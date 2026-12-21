# Recovery during unannounced changes (exploratory pilot)

This pilot was not pre-registered in the [experiment log](../notes.md), and two confounds limit it. The shared gyro threshold was calibrated at the original gain; at 1.25 it fired before the push on 144 of 298 runs, against 39 adaptive, and on the 151 pushes where no arm alarmed early the falls were 45 adaptive against 47 fixed. No fixed 1.0 arm was run, although the adaptive gain sits at 1.0 when unloaded. [Stage M](../notes.md#stage-m-results-resultscontinuous-mjson-fresh-seeds-read-once) reran the comparison on fresh seeds with fixed 1.0, fixed 1.25 with its own calibrated alarm, and a pre-registered win rule. Adaptation beat the original gains (189 vs 240 falls of 588) and did not beat fixed 1.25 (189 vs 184). The result below does not hold once the alarm is calibrated for each gain.

The adaptive controller fell 85 times on 298 pushes, compared with 108 for the fixed 1.25 gain. It won in all six sequences and met both parts of the frozen comparison rule. The 23 fewer falls amount to 7.7 fewer per 100 pushes. These are six histories with the same condition order. The 298 pushes are correlated within histories.

| Push window | Paired pushes | Adaptive falls | Fixed falls | Saved | Caused |
|---|---:|---:|---:|---:|---:|
| All, including initial unloaded walking | 298 | 85 | 108 | 49 | 26 |
| First five attempts after a change | 180 | 58 | 64 | 25 | 19 |
| First attempt only | 36 | 13 | 10 | 3 | 6 |
| Sixth attempt, after five updates | 36 | 6 | 14 | 9 | 1 |

Windows overlap. Success came with a transition cost. On the first push after a change, the learner still had its old gain. On the sixth push, 31 of 36 adaptive knee readings were within tolerance compared with 3 of 36 fixed readings. Different attempts use different push seeds. Only comparisons within the same attempt are paired.

| Phase | Pushes | Adaptive falls | Fixed falls |
|---|---:|---:|---:|
| Initial unloaded | 45 | 10 | 17 |
| Add 6 kg | 41 | 7 | 6 |
| Increase to 14 kg | 41 | 5 | 6 |
| Remove load | 41 | 5 | 14 |
| Reduce floor friction | 43 | 28 | 28 |
| Add 14 kg on slippery floor | 40 | 20 | 21 |
| Restore normal floor and remove load | 47 | 10 | 16 |

Excluding the first unloaded phase, the comparison is 75 versus 91 falls over 253 pushes. The two returns to normal walking contributed 15 of those 16 net saves. The isolated change in friction produced no net advantage. The rule has no explicit friction estimate.

## Failure audit

All 193 failed method runs reproduced at their original alarm and fall ticks. Both controllers fell on 59 of the same pushes. Each failure was replayed with three alternative actions. At least one alternative kept the robot upright in 25 of 85 adaptive failures and 50 of 108 fixed failures. The other 60 adaptive and 58 fixed failures persisted under every tested alternative. The [individual replay ledger](continuous-failures.md) gives each seed, condition, direction, timing and successful alternatives. Replaying only failures cannot measure the cost of applying those alternatives to successful cases.

The fixed controller triggered before force onset on 144 pushes and the adaptive one on 39. The recovery fires only once, so an early trigger can leave a later push unanswered. On the 144 cases where fixed triggered early, adaptive had 39 falls and fixed had 61. This exploratory grouping accounts for 22 of the 23 net saves. Gain also changes gait, so isolating alarm timing would require a separate comparison. The shared threshold may disadvantage fixed gains. A calibrated fixed-gain detector would be a stronger comparator.

No failed run missed its alarm entirely. Adaptive fell on 37 of 84 pushes in the world −Y sector, versus 35 fixed. Lower friction remains difficult, with 48 adaptive falls in 83 pushes. The five-update result applies to this specific G1 simulation, the chosen joint feedback, and the tested sequence.

## Two ways of testing continuity

**Push sequences.** Each sequence begins at the original joint gains. Conditions change after six to eight trials. The evaluator knows the schedule. The update takes only the last gain, an observed knee angle and a reference from the earlier unloaded walks. It receives no signal when a condition changes. There is one carried number, the gain. Each trial resets the physical pose, walking network state and noise stream so a previous fall cannot terminate the experiment. The adaptive gain persists even after a fall. The fixed comparison uses 1.25 throughout.

The adaptive rule uses the mean noisy angle of both knees from seconds one to two of the completed trial. It adds 0.9 times the difference from the unloaded reference of 0.6881 radians, ignores errors within 0.035 radians and clips the result to 1–1.5. It applies that gain on the next trial. An incomplete measurement leaves the gain alone. The current push occurs after the measurement window. The learner observes no alternative outcome and gets no feedback from the test fall label. This tests adaptation from posture error.

Each matched 10-second trial uses a 0.8 m/s forward command, estimated contact, full simulated sensor noise and the same gyro threshold and quicker response. The 200 ms push delivers a 1.25 m/s impulse per unit mass. A point payload sits at the pelvis inertial centre. The floor coefficient changes from 1.0 to 0.35. For each pair, the external force, onset, direction and sensor noise sequence match. The different gains can change the gait before the push.

The protocol was frozen before the runs. A win requires fewer adaptive falls overall and on the first push after five completed trials following each switch. The sixth push also measures whether knee error is within 0.035 radians. The initial unloaded phase counts in the overall comparison and is excluded from switch counts. Each of six independent sequences follows the same condition order with randomized durations. Repeated trials within one sequence share a learning history.

**Uninterrupted walking.** Six further paired runs change the physical model mid-stride at irregular intervals of seven to nine seconds. Physics and walking-controller state persist. The gain updates every second after the first second. There are no pushes or recovery interventions here. This tests posture regulation during uninterrupted walking. The first partial window crossing a switch can influence the learner. Only the evaluator excludes it when counting the next six complete windows.

Neither method fell during uninterrupted walking. The learner was within tolerance on 35 of 36 sixth windows, the fixed setting on 6 of 36. Average absolute knee error across full measured windows was 0.0488 vs 0.1158 radians. Average forward-command tracking error was 0.1018 vs 0.1062 m/s. The one adaptive miss was seed 679001 when 14 kg was added on the lower-friction floor. Error reached +0.0446 rad in the sixth window and returned to −0.0155 rad in the seventh. [Continuous sensor summaries](../../results/continuous-walk.json)

## Reproduction

This study's simulation code is kept at git tag `archive-v1`, not on `main`: run `git checkout archive-v1` before the commands below. Its results and this page stay on `main`.

Use the [local simulator setup](../reproduce.md) and run from the repository root.

```sh
python -m robot.continuous --stage pilot --workers 3
python -m report.continuous_walk
python -m report.check_continuous
python -m pytest tests/test_continuous.py -q
```

The first command checkpoints each sequence in `data/humanoid/validation/continuous/`. Compare its result.json with the [archived trials](../../results/continuous.json). The second command writes the uninterrupted trace. The checker reconstructs the archived decisions and counts. The tests also compare the entire [fall ledger](continuous-failures.md) to the saved replays.
