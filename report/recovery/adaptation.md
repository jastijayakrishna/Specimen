# Can a G1 correct a bad velocity reading in five walks?

A simulated G1 is commanded straight ahead at 0.8 m/s. Its recovery layer starts receiving estimated horizontal velocity in a rotated coordinate frame. The original walker, gyro trigger and physical push stay the same. The rotation is injected after estimating velocity, so the walking network itself still sees its ordinary inputs. This isolates one software interface fault.

## Results

All eight practice sequences selected the inverse rotation after the first walk. The estimator kept that choice through five. The 90° study passed the five-try rule. At 180° it beat fresh in two blocks and tied in two, short of the required three wins. Both faults improved over frozen reuse in all four blocks.

Mean falls on the same 48 test pushes within each fault are shown below. Each column freezes what was known after that many practice walks. Practice falls count all 20 target walks across four blocks per method. Reuse is evaluated on those same practice seeds as a reference and needs no new training.

| Error | Method | 0 walks | 1 walk | 3 walks | 5 walks | Practice falls / 20 |
|---|---|---:|---:|---:|---:|---:|
| 180° | Reuse | 17.5 | 17.5 | 17.5 | 17.5 | 11 |
| 180° | Memory | 17.5 | 21.5 | 17.5 | 17.5 | 11 |
| 180° | Fresh | 24 | 20 | 17 | 17.5 | 8 |
| 180° | Fall-only | 17.5 | 13 | 13 | 12 | 10 |
| 180° | Adapt | 17.5 | 12 | 12 | 12 | 8 |
| 90° | Reuse | 13.5 | 13.5 | 13.5 | 13.5 | 4 |
| 90° | Memory | 13.5 | 13.5 | 13.5 | 13.5 | 5 |
| 90° | Fresh | 24 | 18.75 | 14.5 | 16.75 | 8 |
| 90° | Fall-only | 13.5 | 14.25 | 14 | 15 | 6 |
| 90° | Adapt | 13.5 | 7 | 7 | 7 | 4 |

Compared with reuse, adaptation prevented 7 falls and caused 3 with the quicker response at 180°. With the stiff response it prevented 9 and caused 2. At 90° these counts were 7 and 2, then 9 and 1. Each source winner occurred twice. These are 48 paired cases per fault, with repeated scoring of the same cases across policies. All 96 pushed episodes triggered the gyro alarm. No alarm fired on the 32 quiet walks.

The estimated reductions versus reuse were 11.5 falls per 100 at 180° and 13.5 at 90°. Exploratory 95% intervals were 2.1–21.9 and 5.2–22.9 respectively. For each fault, average paired differences across the four policies within each seed, then bootstrap the 48 seed averages 10,000 times with NumPy default_rng(112). These intervals describe push variation for these fixed policies. The two faults used different pushes, so their raw fall counts cannot isolate the effect of rotation size.

## One save and one harm

On the first practice walk (621000), the forward command was +0.8 m/s and the measured mean was approximately (−0.604, +0.060) m/s. The learner selected a half turn. On test push 622000, the quicker response fell before correction and stayed up after. On 622018, it stayed up before correction and fell after. Both corrected outcomes matched a separate replay with normal sensing. The simulator test checks both cases.

The experiment demonstrates calibration of a specific sensor interface during known straight walking. We supplied four possible rotations, a forward reference and a clean observation period before the push. The learner has no evidence here for handling arbitrary rotations, changing terrain, weak motors or new movement skills. Recovery practice and adaptation are separate. Fresh also gets the direction estimator, so beating fresh measures the value of bringing a previously selected recovery. The two-choice fall-only rule was designed to handle a reversal and cannot apply a quarter turn.

## What learns

The robot already has a recovery selected from 32 earlier pushes at 0.4 m/s in each of four [source runs](speed-transfer.md). It now estimates one new quantity, the orientation of its velocity reading. During seconds 1–2 of a walk it averages valid contact-based readings. After the walk, it averages those observations across completed walks and chooses the quarter turn that points the result most nearly forward. A mean below 0.1 m/s or a nonfinite estimate defaults to identity. It applies the correction to the next recovery command. The learner sees neither the injected angle nor the results of untried actions.

This is self-supervised calibration. The known straight-ahead command provides the reference. A fall is unnecessary for this update. A separate fall-only learner reverses its mapping after each alarmed fall and keeps it after success. That hand-designed binary rule can only choose between 0° and 180°.

## Protocol

- A development screen used eight pushes starting at 620000 with the 180° fault. A separate joint-gain screen failed to give usable post-push alarms at 1.5 times the normal gains. Neither screen contributes test cases.
- Four independent five-walk practice sequences per fault, then 48 shared, fresh pushes and 16 quiet episodes per fault. The 90° replication uses a separate seed range. Snapshots at 0, 1, 3 and 5 completed walks are frozen before evaluation. Each method observes one selected action per practice episode. Identical branches share computation.
- MuJoCo G1, estimated foot contact, full simulated sensor noise, calibrated gyro threshold, 200 ms horizontal force with impulse per mass of 1.25 m/s, ten-second episode. The same starting state and noise are used for each alternative at the alarm.
- Reuse keeps the source winner. Memory continues Thompson sampling with source counts. Fresh uses the same direction calibration as adaptation and learns the recovery choice from scratch with Thompson sampling. Adapt keeps the source winner and updates direction. Fall-only keeps the source winner and updates direction from alarmed failures.
- The pilot passes if adaptation at five reduces falls by at least five per 100 against each of reuse and fresh, wins in at least three of four blocks against each, and causes zero additional quiet falls. The original 180° rule was recorded with practice before evaluation. The 90° run also saves its protocol before practice.

## Reproduction

This study's simulation code is kept at git tag `archive-v1`, not on `main`: run `git checkout archive-v1` before the commands below. Its results and this page stay on `main`.

Run from the checkout root with the [simulator assets installed](../reproduce.md).

```sh
python -m robot.adapt --degrees 180
python -m robot.adapt --degrees 90
python -m pytest -o addopts= tests/test_adapt.py -q
```

Each simulation writes its protocol, frozen policies, checkpoints and result under `data/humanoid/validation/frame-adaptation/<degrees>/`. The tests reconstruct the decisions and scores in the [180° archive](../../results/adapt-180.json) and [90° archive](../../results/adapt-90.json). CPU times may vary.
