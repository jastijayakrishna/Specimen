# Catch feasibility pilot (laptop, 2026-11-10)

All numbers were regenerated on 2026-11-12 from the same recordings. The first results predated the fix that makes a training seed fix a detector exactly, and the three result files had come from different runs of the code. Intervals are now exact binomial ones. The physics checks have no training seed and did not change; the Catch numbers moved, and the conclusions did not.

## Summary

- **The sensing pipeline works.** From joint torques alone, the robot's estimate of a known 5 N push on its hand is 4.999 N. With nothing touching it, the estimate is 0.02–0.04 N.
- **Best detector:** hand-built physics checks fused with a Catch variant whose expectation is learned from the job's own successful runs and which reads only the gripper. On the two grasp jobs it catches 96–99% of drops and 90–100% of bump failures at 0–8% false alarms, at every sensor-error level and training seed tested.
- **Catch as written in the spec is not reliable.** Across five training seeds its drop catch rate ranges from 40% to 85% on PickCube and from 0% to 76% on StackCube.
- **The hand-built physics checks are a strong baseline:** 99% of drops on both grasp jobs, 98% of PickCube bump failures, but only 46% of StackCube bump failures.
- **Feel is blind to PushCube's failures.** No detector catches more than about a fifth of them. The hand presses the table with about 31 N whether or not the cube is in the right place.
- **This is not a Phase 1 result.** The robot replays recorded demos and never reacts, the simulator is the CPU one, and the best detector was chosen after seeing these test episodes.

## What was run

- **Jobs:** the three practice jobs, PickCube, PushCube and StackCube. New jobs were not touched.
- **Episodes:** 1,520 replays of ManiSkill's motion-planner demos, each recorded at 100 Hz.

  | Set | Demos per job | Use |
  |---|---|---|
  | train | 200 | detector training (successful runs only) |
  | calib | 40 | alarm thresholds (successful runs only) |
  | clean | 100 | false alarms |
  | drop | 100 | a held object is taken out of the fingers (grasp jobs only) |
  | bump | 100 | the object jumps 3–5 cm just before the hand reaches it |

- **Leave one job out:** for each job, detectors are trained on the other two jobs. The left-out job supplies only successful runs: 40 for thresholds, and 50 for the "own expectation" variants.
- **Sensor error levels 0, 1, 2, 4:** level 1 is the spec's nominal error model (wrong link masses, unmodelled friction, noise, drift, lag); other levels scale it.
- **Caught in time:** the first alarm comes after the mishap and no later than 0.5 s after the trouble starts. An alarm before the mishap is a false alarm.
- **Trouble starts:**
  - at the drop itself;
  - after a bump, at the first unplanned contact, or when the gripper starts to close on nothing;
  - in PushCube, at the first contact or at the time by which 90% of normal runs have made contact.

## Detectors

| Name | What it is |
|---|---|
| Physics checks | four hand-built channels (force with an open gripper, closing on nothing, fingers moving in after a grasp, pushing without moving), scaled on successful runs |
| Catch, as specified | network F reads the contact state from feel; network E predicts it from commands; both trained on the other two jobs |
| Catch, job's own expectation | F from the other two jobs; E trained on 50 successful runs of the left-out job to predict what F reports. No truth labels and no failures from that job |
| …gripper signals only | the same, with F reading only gripper width and the grasped flag |
| …plus fingertip sensor | the same, with a simulated fingertip force sensor added |
| Fused | alarm when either part alarms; each part gets half the false-alarm budget |

## Findings

### 1. The best detector combines both ideas

Error level 1, mean of three training seeds:

| Detector | PickCube drops | PickCube bumps | StackCube drops | StackCube bumps | False alarms (Pick / Stack) |
|---|---|---|---|---|---|
| Physics checks | 99% | 98% | 99% | 46% | 1% / 1% |
| Catch, own expectation, gripper only | 99% | 85% | 89% | 85% | 3% / 9% |
| Both fused | 99% | 100% | 97% | 98% | 4% / 1% |

- The fused detector holds from error level 0 to level 4: 96–99% of drops and 90–100% of bump failures on both jobs (full table below).
- Its false alarms on PickCube are 5–8% at levels 0, 2 and 4, at or above the 5% target.

### 2. Catch as specified is unstable

Error level 1, five training seeds (mean, lowest–highest):

| Detector | PickCube drops | StackCube drops | StackCube bumps |
|---|---|---|---|
| Catch, as specified | 60% (40–85) | 45% (0–76) | 15% (0–37) |
| Catch, own expectation, all signals | 82% (60–97) | 22% (2–64) | 68% (40–85) |
| Catch, own expectation, gripper only | 99% (99–99) | 88% (88–89) | 87% (78–92) |

Two causes:
- **Coverage.** Two training jobs don't contain the third job's normal behaviours. PushCube works with a closed, empty gripper; StackCube releases its cube. A shared expectation treats those as failures. Learning the expectation from the job's own successful runs removes this.
- **Arm-force features.** They make the feel network fragile across jobs and error levels. Removing them gave the only stable Catch variant.

### 3. Why arm forces hurt here

- **The objects are light.** A cube weighs 0.63 N, and a real Franka's force accuracy is about 0.8 N.
- **The simulator adds a false force of about 1.6 N at the hand whenever the gripper squeezes an object** (step 0L). A network can learn that artefact as its sign of "holding", which would not transfer to a real robot.
- **Gripper width is the dependable sign of holding:** when the object leaves, the fingers close.

### 4. Reaction time

- Physics checks react to a drop in 0.07–0.09 s.
- Gripper-only Catch takes 0.09–0.23 s.
- With a fingertip sensor, Catch reacts in 0.03 s and catches 99% of PickCube drops and 100% of its bump failures.

### 5. Naming the failure

- On the two grasp jobs, the physics checks name every caught failure correctly at level 1.
- Catch names caught drops correctly in most variants, and caught bump failures less reliably (31–95%, depending on the variant).

### 6. PushCube

- Bump failures there are a cube pushed off course or missed. Every detector stays at or below 20%, and the physics checks false-alarm on 12% of runs.
- The feel network trained on the other two jobs reads PushCube's contact states wrongly (0% balanced accuracy). With all three jobs in training it reaches 98%, but detection still only reaches 8%.
- This is the regime where a camera should lead. It matches hypothesis H1 in the spec.

## What this means for Phase 1

1. **Change Catch's expectation network to be job-specific** (spec amendment A11). It is trained on the job's own successful runs to predict the feel network's output.
2. **Report gripper-only Catch as a main row,** next to the all-signals version. Arm forces should earn their place on heavier objects and in contact-rich jobs; the heavy condition (cube mass × 25) is the place to test that.
3. **Treat the physics checks as the bar to beat,** and the fused detector as the candidate for the go/no-go rule.
4. **Expect feel to miss failures that happen before contact.** The camera detectors and the fusion row are there for those.
5. **Fix the false-alarm overshoot** before Phase 1's final test: 40 calibration runs leave the rate anywhere from 0% to 16%.

## Limits

- **Open-loop replays.** The robot replays a demo and never reacts. A trained policy will behave differently after a mishap.
- **CPU simulator.** Phase 1 results come from the GPU simulator.
- **Selection after the fact.** Catch's design was changed twice after looking at these results (job-specific expectation, then gripper-only), and the fused detector was chosen on these test episodes. Its numbers are optimistic until confirmed on other jobs.
- **Three jobs, two mishaps.** Bump and drop only; none of the seven conditions.
- **One simulator artefact is known** (the false grasp force); there may be others.
- **Catch's feel network is trained with contact labels from the simulator.**

# Tables

## Best variant: all error levels and seeds

| Run | Job | Detector | False alarms | Drops caught | Bump failures caught | Reaction (drop) |
|---|---|---|---|---|---|---|
| level 0, seed 0 | PickCube | Physics checks | 6% | 95% | 100% | +0.07 s |
| level 0, seed 0 | PickCube | Catch, own expectation, gripper only | 3% | 99% | 84% | +0.09 s |
| level 0, seed 0 | PickCube | Both fused | 6% | 98% | 100% | +0.07 s |
| level 0, seed 0 | PushCube | Physics checks | 12% | – | 12% | – |
| level 0, seed 0 | PushCube | Catch, own expectation, gripper only | 4% | – | 0% | – |
| level 0, seed 0 | PushCube | Both fused | 7% | – | 12% | – |
| level 0, seed 0 | StackCube | Physics checks | 1% | 99% | 51% | +0.09 s |
| level 0, seed 0 | StackCube | Catch, own expectation, gripper only | 11% | 88% | 90% | +0.23 s |
| level 0, seed 0 | StackCube | Both fused | 0% | 99% | 98% | +0.23 s |
| level 1, seed 0 | PickCube | Physics checks | 1% | 99% | 98% | +0.07 s |
| level 1, seed 0 | PickCube | Catch, own expectation, gripper only | 3% | 99% | 93% | +0.15 s |
| level 1, seed 0 | PickCube | Both fused | 4% | 99% | 100% | +0.07 s |
| level 1, seed 0 | PushCube | Physics checks | 12% | – | 12% | – |
| level 1, seed 0 | PushCube | Catch, own expectation, gripper only | 0% | – | 0% | – |
| level 1, seed 0 | PushCube | Both fused | 7% | – | 10% | – |
| level 1, seed 0 | StackCube | Physics checks | 1% | 99% | 46% | +0.08 s |
| level 1, seed 0 | StackCube | Catch, own expectation, gripper only | 9% | 88% | 90% | +0.16 s |
| level 1, seed 0 | StackCube | Both fused | 2% | 96% | 98% | +0.09 s |
| level 2, seed 0 | PickCube | Physics checks | 8% | 98% | 97% | +0.07 s |
| level 2, seed 0 | PickCube | Catch, own expectation, gripper only | 3% | 99% | 82% | +0.12 s |
| level 2, seed 0 | PickCube | Both fused | 5% | 98% | 100% | +0.07 s |
| level 2, seed 0 | PushCube | Physics checks | 12% | – | 12% | – |
| level 2, seed 0 | PushCube | Catch, own expectation, gripper only | 0% | – | 0% | – |
| level 2, seed 0 | PushCube | Both fused | 7% | – | 12% | – |
| level 2, seed 0 | StackCube | Physics checks | 1% | 99% | 43% | +0.09 s |
| level 2, seed 0 | StackCube | Catch, own expectation, gripper only | 11% | 88% | 92% | +0.13 s |
| level 2, seed 0 | StackCube | Both fused | 1% | 98% | 98% | +0.10 s |
| level 4, seed 0 | PickCube | Physics checks | 10% | 98% | 92% | +0.07 s |
| level 4, seed 0 | PickCube | Catch, own expectation, gripper only | 3% | 99% | 84% | +0.12 s |
| level 4, seed 0 | PickCube | Both fused | 8% | 98% | 100% | +0.07 s |
| level 4, seed 0 | PushCube | Physics checks | 12% | – | 12% | – |
| level 4, seed 0 | PushCube | Catch, own expectation, gripper only | 3% | – | 0% | – |
| level 4, seed 0 | PushCube | Both fused | 8% | – | 8% | – |
| level 4, seed 0 | StackCube | Physics checks | 3% | 97% | 42% | +0.09 s |
| level 4, seed 0 | StackCube | Catch, own expectation, gripper only | 12% | 90% | 92% | +0.12 s |
| level 4, seed 0 | StackCube | Both fused | 1% | 98% | 90% | +0.12 s |
| level 1, seed 1 | PickCube | Physics checks | 1% | 99% | 98% | +0.07 s |
| level 1, seed 1 | PickCube | Catch, own expectation, gripper only | 3% | 99% | 71% | +0.18 s |
| level 1, seed 1 | PickCube | Both fused | 4% | 99% | 100% | +0.07 s |
| level 1, seed 1 | PushCube | Physics checks | 12% | – | 12% | – |
| level 1, seed 1 | PushCube | Catch, own expectation, gripper only | 6% | – | 0% | – |
| level 1, seed 1 | PushCube | Both fused | 13% | – | 10% | – |
| level 1, seed 1 | StackCube | Physics checks | 1% | 99% | 46% | +0.08 s |
| level 1, seed 1 | StackCube | Catch, own expectation, gripper only | 10% | 89% | 78% | +0.19 s |
| level 1, seed 1 | StackCube | Both fused | 1% | 98% | 98% | +0.09 s |
| level 1, seed 2 | PickCube | Physics checks | 1% | 99% | 98% | +0.07 s |
| level 1, seed 2 | PickCube | Catch, own expectation, gripper only | 3% | 99% | 91% | +0.16 s |
| level 1, seed 2 | PickCube | Both fused | 4% | 99% | 100% | +0.07 s |
| level 1, seed 2 | PushCube | Physics checks | 12% | – | 12% | – |
| level 1, seed 2 | PushCube | Catch, own expectation, gripper only | 1% | – | 0% | – |
| level 1, seed 2 | PushCube | Both fused | 8% | – | 12% | – |
| level 1, seed 2 | StackCube | Physics checks | 1% | 99% | 46% | +0.08 s |
| level 1, seed 2 | StackCube | Catch, own expectation, gripper only | 9% | 89% | 88% | +0.18 s |
| level 1, seed 2 | StackCube | Both fused | 1% | 98% | 98% | +0.09 s |

## Seed study (error level 1)

Seeds: 0, 1, 2, 3, 4. Each cell is the mean over seeds, with the lowest and highest seed in brackets.

## Alarm after 30 ms above threshold (the spec's rule)

| Detector | Job | False alarms | Drops caught | Bump failures caught |
|---|---|---|---|---|
| Physics checks | PickCube | 1% (1–1) | 99% (99–99) | 98% (98–98) |
| Physics checks | PushCube | 12% (12–12) | – | 12% (12–12) |
| Physics checks | StackCube | 1% (1–1) | 99% (99–99) | 46% (46–46) |
| Catch, as specified | PickCube | 2% (1–4) | 60% (40–85) | 100% (100–100) |
| Catch, as specified | PushCube | 3% (0–7) | – | 2% (0–8) |
| Catch, as specified | StackCube | 6% (0–11) | 45% (0–76) | 15% (0–37) |
| Catch, job's own expectation | PickCube | 3% (2–3) | 82% (60–97) | 100% (99–100) |
| Catch, job's own expectation | PushCube | 4% (1–7) | – | 8% (4–14) |
| Catch, job's own expectation | StackCube | 10% (7–12) | 22% (2–64) | 68% (40–85) |
| same, gripper signals only | PickCube | 3% (3–3) | 99% (99–99) | 80% (71–93) |
| same, gripper signals only | PushCube | 5% (0–9) | – | 0% (0–0) |
| same, gripper signals only | StackCube | 11% (9–16) | 88% (88–89) | 87% (78–92) |
| same, plus fingertip sensor | PickCube | 3% (3–3) | 99% (99–100) | 100% (98–100) |
| same, plus fingertip sensor | PushCube | 3% (1–5) | – | 7% (2–10) |
| same, plus fingertip sensor | StackCube | 9% (8–10) | 89% (87–91) | 84% (68–97) |
| Catch (own expectation) + physics checks | PickCube | 3% (2–3) | 99% (98–99) | 99% (98–100) |
| Catch (own expectation) + physics checks | PushCube | 8% (7–9) | – | 16% (14–16) |
| Catch (own expectation) + physics checks | StackCube | 4% (1–7) | 96% (93–99) | 67% (43–98) |

## Alarm after 100 ms above threshold

| Detector | Job | False alarms | Drops caught | Bump failures caught |
|---|---|---|---|---|
| Physics checks | PickCube | 6% (6–6) | 97% (97–97) | 94% (94–94) |
| Physics checks | PushCube | 11% (11–11) | – | 0% (0–0) |
| Physics checks | StackCube | 4% (4–4) | 97% (97–97) | 38% (38–38) |
| Catch, as specified | PickCube | 0% (0–1) | 30% (22–42) | 94% (93–94) |
| Catch, as specified | PushCube | 5% (1–9) | – | 4% (0–10) |
| Catch, as specified | StackCube | 5% (2–9) | 34% (14–49) | 3% (0–7) |
| Catch, job's own expectation | PickCube | 2% (1–5) | 85% (62–97) | 96% (93–98) |
| Catch, job's own expectation | PushCube | 5% (3–9) | – | 9% (0–20) |
| Catch, job's own expectation | StackCube | 9% (6–12) | 80% (36–97) | 79% (55–89) |
| same, gripper signals only | PickCube | 4% (0–12) | 95% (88–99) | 81% (72–87) |
| same, gripper signals only | PushCube | 3% (3–4) | – | 0% (0–0) |
| same, gripper signals only | StackCube | 6% (1–15) | 100% (100–100) | 60% (56–66) |
| same, plus fingertip sensor | PickCube | 2% (0–4) | 99% (98–100) | 100% (100–100) |
| same, plus fingertip sensor | PushCube | 4% (1–5) | – | 2% (0–6) |
| same, plus fingertip sensor | StackCube | 7% (4–11) | 98% (97–99) | 78% (57–93) |

## Episodes

| Job | Clean test runs | Drops applied → failed | Bumps applied → failed | Bump failure kinds |
|---|---|---|---|---|
| PickCube-v1 | 100 | 86 → 86 | 100 → 97 | 44 contact, 53 missed grasp |
| PushCube-v1 | 100 | no grasp | 100 → 49 | 34 contact, 15 never reached |
| StackCube-v1 | 100 | 100 → 100 | 100 → 99 | 50 contact, 49 missed grasp |

## Nominal error level (1), thresholds from 40 successful runs

**PickCube-v1** (left out of training)

| Detector | False alarms | Drops caught in time | Bump failures caught in time | Reaction (drop) | Names right (drop / bump) |
|---|---|---|---|---|---|
| Physics checks | 1% | 99% (94–100) | 98% (93–100) | +0.07 s | 100% / 100% |
| Catch, as specified | 4% | 71% (60–80) | 100% (96–100) | +0.24 s | 100% / 72% |
| Catch, job's own expectation | 3% | 88% (80–94) | 99% (94–100) | +0.24 s | 100% / 75% |
| same, hand force only (no joint torques) | 3% | 79% (69–87) | 96% (90–99) | +0.28 s | 100% / 57% |
| same, gripper signals only | 3% | 99% (94–100) | 93% (86–97) | +0.15 s | 100% / 59% |
| same, plus fingertip sensor | 3% | 99% (94–100) | 100% (96–100) | +0.03 s | 84% / 84% |
| Catch (own expectation) + physics checks | 3% | 99% (94–100) | 98% (93–100) | +0.07 s | – / – |
| Catch (as specified) + physics checks | 1% | 99% (94–100) | 99% (94–100) | +0.07 s | – / – |
| Catch, trained on all three jobs | 4% | 98% (92–100) | 100% (96–100) | +0.23 s | 100% / 62% |
| Catch as specified, gripper signals only | 3% | 99% (94–100) | 87% (78–93) | +0.17 s | 100% / 63% |
| Catch as specified, plus fingertip sensor | 2% | 91% (82–96) | 100% (96–100) | +0.03 s | 82% / 84% |

**PushCube-v1** (left out of training)

| Detector | False alarms | Drops caught in time | Bump failures caught in time | Reaction (drop) | Names right (drop / bump) |
|---|---|---|---|---|---|
| Physics checks | 12% | – | 12% (5–25) | – | – / 0% |
| Catch, as specified | 0% | – | 0% (0–7) | – | – / – |
| Catch, job's own expectation | 3% | – | 14% (6–27) | – | – / 14% |
| same, hand force only (no joint torques) | 6% | – | 20% (10–34) | – | – / 100% |
| same, gripper signals only | 0% | – | 0% (0–7) | – | – / – |
| same, plus fingertip sensor | 3% | – | 6% (1–17) | – | – / 0% |
| Catch (own expectation) + physics checks | 9% | – | 16% (7–30) | – | – / – |
| Catch (as specified) + physics checks | 7% | – | 12% (5–25) | – | – / – |
| Catch, trained on all three jobs | 2% | – | 8% (2–20) | – | – / 75% |
| Catch as specified, gripper signals only | 3% | – | 0% (0–7) | – | – / – |
| Catch as specified, plus fingertip sensor | 0% | – | 0% (0–7) | – | – / – |

**StackCube-v1** (left out of training)

| Detector | False alarms | Drops caught in time | Bump failures caught in time | Reaction (drop) | Names right (drop / bump) |
|---|---|---|---|---|---|
| Physics checks | 1% | 99% (95–100) | 46% (36–57) | +0.08 s | 100% / 100% |
| Catch, as specified | 11% | 62% (52–72) | 13% (7–21) | +0.24 s | 100% / 31% |
| Catch, job's own expectation | 10% | 64% (54–73) | 84% (75–90) | +0.23 s | 100% / 78% |
| same, hand force only (no joint torques) | 5% | 2% (0–7) | 14% (8–23) | +0.34 s | 100% / 43% |
| same, gripper signals only | 9% | 88% (80–94) | 90% (82–95) | +0.16 s | 100% / 55% |
| same, plus fingertip sensor | 8% | 89% (81–94) | 94% (87–98) | +0.03 s | 48% / 60% |
| Catch (own expectation) + physics checks | 1% | 99% (95–100) | 46% (36–57) | +0.09 s | – / – |
| Catch (as specified) + physics checks | 8% | 93% (86–97) | 47% (37–58) | +0.09 s | – / – |
| Catch, trained on all three jobs | 3% | 63% (53–72) | 99% (95–100) | +0.25 s | 100% / 55% |
| Catch as specified, gripper signals only | 4% | 75% (65–83) | 61% (50–70) | +0.31 s | 37% / 82% |
| Catch as specified, plus fingertip sensor | 7% | 93% (86–97) | 96% (90–99) | +0.07 s | 61% / 95% |

## Drops caught in time, by error level (calibrated thresholds)

| Detector | Job | level 0 | level 1 | level 2 | level 4 |
|---|---|---|---|---|---|
| Physics checks | PickCube | 95% | 99% | 98% | 98% |
| Physics checks | StackCube | 99% | 99% | 99% | 97% |
| Catch, as specified | PickCube | 40% | 71% | 51% | 56% |
| Catch, as specified | StackCube | 88% | 62% | 3% | 36% |
| Catch, job's own expectation | PickCube | 85% | 88% | 83% | 71% |
| Catch, job's own expectation | StackCube | 85% | 64% | 0% | 50% |
| same, hand force only (no joint torques) | PickCube | 98% | 79% | 37% | 41% |
| same, hand force only (no joint torques) | StackCube | 25% | 2% | 15% | 7% |
| Catch (own expectation) + physics checks | PickCube | 97% | 99% | 98% | 98% |
| Catch (own expectation) + physics checks | StackCube | 60% | 99% | 99% | 99% |

## Bump failures caught in time, by error level (calibrated thresholds)

| Detector | Job | level 0 | level 1 | level 2 | level 4 |
|---|---|---|---|---|---|
| Physics checks | PickCube | 100% | 98% | 97% | 92% |
| Physics checks | PushCube | 12% | 12% | 12% | 12% |
| Physics checks | StackCube | 51% | 46% | 43% | 42% |
| Catch, as specified | PickCube | 4% | 100% | 99% | 98% |
| Catch, as specified | PushCube | 0% | 0% | 0% | 10% |
| Catch, as specified | StackCube | 83% | 13% | 16% | 28% |
| Catch, job's own expectation | PickCube | 100% | 99% | 99% | 98% |
| Catch, job's own expectation | PushCube | 0% | 14% | 10% | 18% |
| Catch, job's own expectation | StackCube | 8% | 84% | 30% | 64% |
| same, hand force only (no joint torques) | PickCube | 85% | 96% | 99% | 95% |
| same, hand force only (no joint torques) | PushCube | 2% | 20% | 2% | 12% |
| same, hand force only (no joint torques) | StackCube | 3% | 14% | 8% | 17% |
| Catch (own expectation) + physics checks | PickCube | 100% | 98% | 97% | 98% |
| Catch (own expectation) + physics checks | PushCube | 12% | 16% | 16% | 14% |
| Catch (own expectation) + physics checks | StackCube | 43% | 46% | 44% | 45% |

## False alarms on successful runs, by error level (calibrated thresholds)

| Detector | Job | level 0 | level 1 | level 2 | level 4 |
|---|---|---|---|---|---|
| Physics checks | PickCube | 6% | 1% | 8% | 10% |
| Physics checks | PushCube | 12% | 12% | 12% | 12% |
| Physics checks | StackCube | 1% | 1% | 1% | 3% |
| Catch, as specified | PickCube | 3% | 4% | 1% | 3% |
| Catch, as specified | PushCube | 0% | 0% | 0% | 4% |
| Catch, as specified | StackCube | 3% | 11% | 1% | 10% |
| Catch, job's own expectation | PickCube | 9% | 3% | 2% | 4% |
| Catch, job's own expectation | PushCube | 3% | 3% | 7% | 5% |
| Catch, job's own expectation | StackCube | 8% | 10% | 2% | 10% |
| same, hand force only (no joint torques) | PickCube | 4% | 3% | 2% | 1% |
| same, hand force only (no joint torques) | PushCube | 2% | 6% | 2% | 4% |
| same, hand force only (no joint torques) | StackCube | 10% | 5% | 3% | 2% |
| Catch (own expectation) + physics checks | PickCube | 6% | 3% | 2% | 8% |
| Catch (own expectation) + physics checks | PushCube | 8% | 9% | 9% | 8% |
| Catch (own expectation) + physics checks | StackCube | 4% | 1% | 1% | 1% |

## Drops caught in time at exactly 5% false alarms on the test runs

| Detector | Job | level 0 | level 1 | level 2 | level 4 |
|---|---|---|---|---|---|
| Physics checks | PickCube | 98% | 99% | 98% | 98% |
| Physics checks | StackCube | 99% | 89% | 91% | 90% |
| Catch, as specified | PickCube | 38% | 72% | 66% | 65% |
| Catch, as specified | StackCube | 87% | 38% | 5% | 33% |
| Catch, job's own expectation | PickCube | 83% | 90% | 77% | 70% |
| Catch, job's own expectation | StackCube | 83% | 10% | 0% | 29% |
| same, hand force only (no joint torques) | PickCube | 93% | 79% | 38% | 42% |
| same, hand force only (no joint torques) | StackCube | 24% | 2% | 25% | 13% |
| Catch (own expectation) + physics checks | PickCube | 98% | 98% | 98% | 98% |
| Catch (own expectation) + physics checks | StackCube | 83% | 95% | 97% | 93% |

## Bump failures caught in time at exactly 5% false alarms on the test runs

| Detector | Job | level 0 | level 1 | level 2 | level 4 |
|---|---|---|---|---|---|
| Physics checks | PickCube | 100% | 100% | 97% | 92% |
| Physics checks | PushCube | 12% | 12% | 12% | 12% |
| Physics checks | StackCube | 51% | 46% | 49% | 47% |
| Catch, as specified | PickCube | 5% | 100% | 99% | 98% |
| Catch, as specified | PushCube | 0% | 2% | 0% | 12% |
| Catch, as specified | StackCube | 83% | 11% | 18% | 21% |
| Catch, job's own expectation | PickCube | 100% | 99% | 99% | 98% |
| Catch, job's own expectation | PushCube | 0% | 14% | 8% | 18% |
| Catch, job's own expectation | StackCube | 0% | 65% | 37% | 47% |
| same, hand force only (no joint torques) | PickCube | 85% | 100% | 99% | 97% |
| same, hand force only (no joint torques) | PushCube | 4% | 18% | 8% | 12% |
| same, hand force only (no joint torques) | StackCube | 1% | 21% | 64% | 84% |
| Catch (own expectation) + physics checks | PickCube | 100% | 98% | 97% | 98% |
| Catch (own expectation) + physics checks | PushCube | 12% | 14% | 16% | 14% |
| Catch (own expectation) + physics checks | StackCube | 43% | 93% | 55% | 48% |

## How well the feel network reads the true contact state (balanced accuracy)

| Feel network | Job | level 0 | level 1 | level 2 | level 4 |
|---|---|---|---|---|---|
| Catch, as specified | PickCube | 59% | 66% | 68% | 77% |
| Catch, as specified | PushCube | 0% | 0% | 0% | 0% |
| Catch, as specified | StackCube | 53% | 61% | 60% | 63% |
| same, hand force only (no joint torques) | PickCube | 63% | 62% | 67% | 78% |
| same, hand force only (no joint torques) | PushCube | 1% | 0% | 0% | 0% |
| same, hand force only (no joint torques) | StackCube | 40% | 59% | 59% | 60% |
| Catch as specified, gripper signals only | PickCube | – | 61% | – | – |
| Catch as specified, gripper signals only | PushCube | – | 0% | – | – |
| Catch as specified, gripper signals only | StackCube | – | 54% | – | – |
| Catch as specified, plus fingertip sensor | PickCube | – | 73% | – | – |
| Catch as specified, plus fingertip sensor | PushCube | – | 81% | – | – |
| Catch as specified, plus fingertip sensor | StackCube | – | 67% | – | – |
| Catch, trained on all three jobs | PickCube | – | 90% | – | – |
| Catch, trained on all three jobs | PushCube | – | 98% | – | – |
| Catch, trained on all three jobs | StackCube | – | 88% | – | – |
