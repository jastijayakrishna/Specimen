# Catch feasibility pilot (laptop, 2026-11-10)

## Summary

- **The sensing pipeline works.** From joint torques alone, the robot's estimate of a known 5 N push on its hand is 4.999 N. With nothing touching it, the estimate is 0.02–0.04 N.
- **Best detector:** hand-built physics checks fused with a Catch variant whose expectation is learned from the job's own successful runs and which reads only the gripper. On the two grasp jobs it catches 95–100% of drops and bump failures at 0–8% false alarms, at every sensor-error level and training seed tested.
- **Catch as written in the spec is not reliable.** Across five training seeds its drop catch rate ranges from 30% to 77% on PickCube and from 7% to 64% on StackCube.
- **The hand-built physics checks are a strong baseline:** 99% of drops on both grasp jobs, 98% of PickCube bump failures, but only 46% of StackCube bump failures.
- **Feel is blind to PushCube's failures.** No detector catches more than about a quarter of them. The hand presses the table with about 31 N whether or not the cube is in the right place.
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
| Catch, own expectation, gripper only | 100% | 73% | 89% | 90% | 2% / 9% |
| Both fused | 99% | 100% | 98% | 97% | 2% / 1% |

- The fused detector holds from error level 0 to level 4: 97–99% of drops and 96–100% of bump failures on both jobs (full table below).
- Its false alarms on PickCube are 5–8% at levels 0, 2 and 4, at or above the 5% target.

### 2. Catch as specified is unstable

Error level 1, five training seeds (mean, lowest–highest):

| Detector | PickCube drops | StackCube drops | StackCube bumps |
|---|---|---|---|
| Catch, as specified | 56% (30–77) | 38% (7–64) | 22% (10–31) |
| Catch, own expectation, all signals | 70% (38–92) | 3% (0–7) | 54% (31–94) |
| Catch, own expectation, gripper only | 100% (99–100) | 88% (88–89) | 89% (88–91) |

Two causes:
- **Coverage.** Two training jobs don't contain the third job's normal behaviours. PushCube works with a closed, empty gripper; StackCube releases its cube. A shared expectation treats those as failures. Learning the expectation from the job's own successful runs removes this.
- **Arm-force features.** They make the feel network fragile across jobs and error levels. Removing them gave the only stable Catch variant.

### 3. Why arm forces hurt here

- **The objects are light.** A cube weighs 0.63 N, and a real Franka's force accuracy is about 0.8 N.
- **The simulator adds a false force of about 1.6 N at the hand whenever the gripper squeezes an object** (step 0L). A network can learn that artefact as its sign of "holding", which would not transfer to a real robot.
- **Gripper width is the dependable sign of holding:** when the object leaves, the fingers close.

### 4. Reaction time

- Physics checks react to a drop in 0.07–0.09 s.
- Gripper-only Catch takes 0.10–0.22 s.
- With a fingertip sensor, Catch reacts in 0.03 s and catches 100% of PickCube drops and bump failures.

### 5. Naming the failure

- On the two grasp jobs, the physics checks name every caught failure correctly at level 1.
- Catch names caught drops correctly in most variants, and caught bump failures less reliably (29–92%, depending on the variant).

### 6. PushCube

- Bump failures there are a cube pushed off course or missed. Every detector stays at or below 24%, and the physics checks false-alarm on 12% of runs.
- The feel network trained on the other two jobs reads PushCube's contact states wrongly (0% balanced accuracy). With all three jobs in training it reaches 98%, but detection still only reaches 24%.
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
| level 0, seed 0 | PickCube | Catch, own expectation, gripper only | 3% | 98% | 93% | +0.19 s |
| level 0, seed 0 | PickCube | Both fused | 6% | 98% | 100% | +0.07 s |
| level 0, seed 0 | PushCube | Physics checks | 12% | – | 12% | – |
| level 0, seed 0 | PushCube | Catch, own expectation, gripper only | 4% | – | 0% | – |
| level 0, seed 0 | PushCube | Both fused | 8% | – | 12% | – |
| level 0, seed 0 | StackCube | Physics checks | 1% | 99% | 51% | +0.09 s |
| level 0, seed 0 | StackCube | Catch, own expectation, gripper only | 10% | 88% | 92% | +0.15 s |
| level 0, seed 0 | StackCube | Both fused | 0% | 99% | 98% | +0.15 s |
| level 1, seed 0 | PickCube | Physics checks | 1% | 99% | 98% | +0.07 s |
| level 1, seed 0 | PickCube | Catch, own expectation, gripper only | 3% | 99% | 72% | +0.22 s |
| level 1, seed 0 | PickCube | Both fused | 4% | 99% | 100% | +0.07 s |
| level 1, seed 0 | PushCube | Physics checks | 12% | – | 12% | – |
| level 1, seed 0 | PushCube | Catch, own expectation, gripper only | 16% | – | 0% | – |
| level 1, seed 0 | PushCube | Both fused | 9% | – | 10% | – |
| level 1, seed 0 | StackCube | Physics checks | 1% | 99% | 46% | +0.08 s |
| level 1, seed 0 | StackCube | Catch, own expectation, gripper only | 9% | 88% | 91% | +0.14 s |
| level 1, seed 0 | StackCube | Both fused | 1% | 98% | 98% | +0.09 s |
| level 2, seed 0 | PickCube | Physics checks | 8% | 98% | 97% | +0.07 s |
| level 2, seed 0 | PickCube | Catch, own expectation, gripper only | 3% | 99% | 72% | +0.14 s |
| level 2, seed 0 | PickCube | Both fused | 5% | 98% | 100% | +0.07 s |
| level 2, seed 0 | PushCube | Physics checks | 12% | – | 12% | – |
| level 2, seed 0 | PushCube | Catch, own expectation, gripper only | 4% | – | 0% | – |
| level 2, seed 0 | PushCube | Both fused | 8% | – | 12% | – |
| level 2, seed 0 | StackCube | Physics checks | 1% | 99% | 43% | +0.09 s |
| level 2, seed 0 | StackCube | Catch, own expectation, gripper only | 9% | 88% | 92% | +0.11 s |
| level 2, seed 0 | StackCube | Both fused | 1% | 98% | 98% | +0.10 s |
| level 4, seed 0 | PickCube | Physics checks | 10% | 98% | 92% | +0.07 s |
| level 4, seed 0 | PickCube | Catch, own expectation, gripper only | 3% | 98% | 68% | +0.13 s |
| level 4, seed 0 | PickCube | Both fused | 8% | 97% | 99% | +0.07 s |
| level 4, seed 0 | PushCube | Physics checks | 12% | – | 12% | – |
| level 4, seed 0 | PushCube | Catch, own expectation, gripper only | 2% | – | 0% | – |
| level 4, seed 0 | PushCube | Both fused | 9% | – | 12% | – |
| level 4, seed 0 | StackCube | Physics checks | 3% | 97% | 42% | +0.09 s |
| level 4, seed 0 | StackCube | Catch, own expectation, gripper only | 7% | 91% | 88% | +0.10 s |
| level 4, seed 0 | StackCube | Both fused | 1% | 99% | 96% | +0.11 s |
| level 1, seed 1 | PickCube | Physics checks | 1% | 99% | 98% | +0.07 s |
| level 1, seed 1 | PickCube | Catch, own expectation, gripper only | 2% | 100% | 74% | +0.22 s |
| level 1, seed 1 | PickCube | Both fused | 1% | 99% | 100% | +0.07 s |
| level 1, seed 1 | PushCube | Physics checks | 12% | – | 12% | – |
| level 1, seed 1 | PushCube | Catch, own expectation, gripper only | 5% | – | 0% | – |
| level 1, seed 1 | PushCube | Both fused | 10% | – | 12% | – |
| level 1, seed 1 | StackCube | Physics checks | 1% | 99% | 46% | +0.08 s |
| level 1, seed 1 | StackCube | Catch, own expectation, gripper only | 9% | 90% | 90% | +0.14 s |
| level 1, seed 1 | StackCube | Both fused | 1% | 98% | 98% | +0.09 s |
| level 1, seed 2 | PickCube | Physics checks | 1% | 99% | 98% | +0.07 s |
| level 1, seed 2 | PickCube | Catch, own expectation, gripper only | 1% | 100% | 72% | +0.17 s |
| level 1, seed 2 | PickCube | Both fused | 2% | 99% | 100% | +0.07 s |
| level 1, seed 2 | PushCube | Physics checks | 12% | – | 12% | – |
| level 1, seed 2 | PushCube | Catch, own expectation, gripper only | 3% | – | 0% | – |
| level 1, seed 2 | PushCube | Both fused | 10% | – | 12% | – |
| level 1, seed 2 | StackCube | Physics checks | 1% | 99% | 46% | +0.08 s |
| level 1, seed 2 | StackCube | Catch, own expectation, gripper only | 9% | 88% | 90% | +0.16 s |
| level 1, seed 2 | StackCube | Both fused | 1% | 98% | 95% | +0.09 s |

## Seed study (error level 1)

Seeds: 0, 1, 2, 3, 4. Each cell is the mean over seeds, with the lowest and highest seed in brackets.

## Alarm after 30 ms above threshold (the spec's rule)

| Detector | Job | False alarms | Drops caught | Bump failures caught |
|---|---|---|---|---|
| Physics checks | PickCube | 1% (1–1) | 99% (99–99) | 98% (98–98) |
| Physics checks | PushCube | 12% (12–12) | – | 12% (12–12) |
| Physics checks | StackCube | 1% (1–1) | 99% (99–99) | 46% (46–46) |
| Catch, as specified | PickCube | 1% (1–2) | 56% (30–77) | 99% (98–100) |
| Catch, as specified | PushCube | 3% (0–8) | – | 5% (0–12) |
| Catch, as specified | StackCube | 7% (3–10) | 38% (7–64) | 22% (10–31) |
| Catch, job's own expectation | PickCube | 3% (2–3) | 70% (38–92) | 99% (98–100) |
| Catch, job's own expectation | PushCube | 3% (1–5) | – | 7% (2–18) |
| Catch, job's own expectation | StackCube | 5% (2–8) | 3% (0–7) | 54% (31–94) |
| same, gripper signals only | PickCube | 2% (0–3) | 100% (99–100) | 78% (71–91) |
| same, gripper signals only | PushCube | 5% (2–8) | – | 0% (0–0) |
| same, gripper signals only | StackCube | 9% (9–10) | 88% (88–89) | 89% (88–91) |
| same, plus fingertip sensor | PickCube | 3% (3–3) | 100% (99–100) | 100% (100–100) |
| same, plus fingertip sensor | PushCube | 4% (2–10) | – | 3% (0–16) |
| same, plus fingertip sensor | StackCube | 8% (2–10) | 91% (87–99) | 74% (62–94) |
| Catch (own expectation) + physics checks | PickCube | 3% (3–3) | 98% (98–99) | 99% (98–100) |
| Catch (own expectation) + physics checks | PushCube | 8% (7–8) | – | 15% (14–16) |
| Catch (own expectation) + physics checks | StackCube | 3% (1–5) | 97% (94–99) | 49% (44–58) |

## Alarm after 100 ms above threshold

| Detector | Job | False alarms | Drops caught | Bump failures caught |
|---|---|---|---|---|
| Physics checks | PickCube | 6% (6–6) | 97% (97–97) | 94% (94–94) |
| Physics checks | PushCube | 11% (11–11) | – | 0% (0–0) |
| Physics checks | StackCube | 4% (4–4) | 97% (97–97) | 38% (38–38) |
| Catch, as specified | PickCube | 1% (0–1) | 31% (22–45) | 91% (85–95) |
| Catch, as specified | PushCube | 6% (1–12) | – | 11% (0–16) |
| Catch, as specified | StackCube | 7% (1–11) | 25% (11–40) | 12% (2–28) |
| Catch, job's own expectation | PickCube | 3% (1–6) | 71% (38–92) | 96% (94–97) |
| Catch, job's own expectation | PushCube | 4% (0–8) | – | 8% (2–20) |
| Catch, job's own expectation | StackCube | 8% (5–11) | 45% (15–62) | 88% (88–89) |
| same, gripper signals only | PickCube | 6% (0–14) | 94% (86–100) | 77% (64–85) |
| same, gripper signals only | PushCube | 4% (0–7) | – | 0% (0–0) |
| same, gripper signals only | StackCube | 2% (1–4) | 100% (100–100) | 59% (58–60) |
| same, plus fingertip sensor | PickCube | 1% (0–5) | 100% (98–100) | 100% (100–100) |
| same, plus fingertip sensor | PushCube | 4% (1–7) | – | 1% (0–6) |
| same, plus fingertip sensor | StackCube | 7% (4–14) | 97% (95–99) | 89% (79–94) |

## Episodes

| Job | Clean test runs | Drops applied → failed | Bumps applied → failed | Bump failure kinds |
|---|---|---|---|---|
| PickCube-v1 | 100 | 86 → 86 | 100 → 97 | 53 missed grasp, 44 contact |
| PushCube-v1 | 100 | no grasp | 100 → 49 | 15 never reached, 34 contact |
| StackCube-v1 | 100 | 100 → 100 | 100 → 99 | 50 contact, 49 missed grasp |

## Nominal error level (1), thresholds from 40 successful runs

**PickCube-v1** (left out of training)

| Detector | False alarms | Drops caught in time | Bump failures caught in time | Reaction (drop) | Names right (drop / bump) |
|---|---|---|---|---|---|
| Physics checks | 1% | 99% (97–100) | 98% (95–100) | +0.07 s | 100% / 100% |
| Catch, as specified | 0% | 84% (76–92) | 100% (100–100) | +0.23 s | 100% / 68% |
| Catch, job's own expectation | 2% | 92% (86–97) | 98% (95–100) | +0.23 s | 100% / 68% |
| same, hand force only (no joint torques) | 1% | 91% (84–97) | 94% (89–98) | +0.28 s | 100% / 58% |
| same, gripper signals only | 3% | 98% (94–100) | 92% (86–97) | +0.17 s | 100% / 60% |
| same, plus fingertip sensor | 3% | 100% (100–100) | 100% (100–100) | +0.03 s | 84% / 92% |
| Catch (own expectation) + physics checks | 3% | 99% (97–100) | 98% (95–100) | +0.07 s | – / – |
| Catch (as specified) + physics checks | 1% | 99% (97–100) | 98% (95–100) | +0.07 s | – / – |
| Catch, trained on all three jobs | 4% | 60% (50–71) | 98% (95–100) | +0.28 s | 100% / 92% |
| Catch as specified, gripper signals only | 4% | 77% (67–86) | 87% (79–93) | +0.18 s | 95% / 63% |
| Catch as specified, plus fingertip sensor | 1% | 100% (100–100) | 100% (100–100) | +0.03 s | 84% / 97% |

**PushCube-v1** (left out of training)

| Detector | False alarms | Drops caught in time | Bump failures caught in time | Reaction (drop) | Names right (drop / bump) |
|---|---|---|---|---|---|
| Physics checks | 12% | – | 12% (4–22) | – | – / 0% |
| Catch, as specified | 0% | – | 6% (0–14) | – | – / 0% |
| Catch, job's own expectation | 1% | – | 6% (0–12) | – | – / 0% |
| same, hand force only (no joint torques) | 4% | – | 12% (4–22) | – | – / 100% |
| same, gripper signals only | 9% | – | 0% (0–0) | – | – / – |
| same, plus fingertip sensor | 3% | – | 10% (2–20) | – | – / 0% |
| Catch (own expectation) + physics checks | 8% | – | 16% (6–27) | – | – / – |
| Catch (as specified) + physics checks | 7% | – | 14% (6–24) | – | – / – |
| Catch, trained on all three jobs | 1% | – | 24% (12–37) | – | – / 92% |
| Catch as specified, gripper signals only | 10% | – | 0% (0–0) | – | – / – |
| Catch as specified, plus fingertip sensor | 0% | – | 0% (0–0) | – | – / – |

**StackCube-v1** (left out of training)

| Detector | False alarms | Drops caught in time | Bump failures caught in time | Reaction (drop) | Names right (drop / bump) |
|---|---|---|---|---|---|
| Physics checks | 1% | 99% (97–100) | 46% (37–57) | +0.08 s | 100% / 100% |
| Catch, as specified | 7% | 64% (54–73) | 10% (5–16) | +0.25 s | 100% / 50% |
| Catch, job's own expectation | 7% | 6% (2–11) | 94% (89–98) | +0.47 s | 100% / 89% |
| same, hand force only (no joint torques) | 0% | 0% (0–0) | 45% (36–56) | – | – / 29% |
| same, gripper signals only | 9% | 89% (83–95) | 91% (85–96) | +0.16 s | 100% / 54% |
| same, plus fingertip sensor | 10% | 87% (80–93) | 94% (89–98) | +0.03 s | 47% / 85% |
| Catch (own expectation) + physics checks | 4% | 98% (95–100) | 58% (48–68) | +0.09 s | – / – |
| Catch (as specified) + physics checks | 7% | 94% (89–98) | 48% (39–59) | +0.09 s | – / – |
| Catch, trained on all three jobs | 3% | 70% (61–79) | 97% (93–100) | +0.27 s | 100% / 71% |
| Catch as specified, gripper signals only | 0% | 100% (100–100) | 63% (53–72) | +0.21 s | 100% / 79% |
| Catch as specified, plus fingertip sensor | 7% | 99% (97–100) | 45% (35–55) | +0.07 s | 65% / 100% |

## Drops caught in time, by error level (calibrated thresholds)

| Detector | Job | level 0 | level 1 | level 2 | level 4 |
|---|---|---|---|---|---|
| Physics checks | PickCube | 95% | 99% | 98% | 98% |
| Physics checks | StackCube | 99% | 99% | 99% | 97% |
| Catch, as specified | PickCube | 78% | 84% | 34% | 40% |
| Catch, as specified | StackCube | 0% | 64% | 0% | 30% |
| Catch, job's own expectation | PickCube | 93% | 92% | 48% | 47% |
| Catch, job's own expectation | StackCube | 96% | 6% | 0% | 7% |
| same, hand force only (no joint torques) | PickCube | 98% | 91% | 52% | 55% |
| same, hand force only (no joint torques) | StackCube | 37% | 0% | 0% | 8% |
| Catch (own expectation) + physics checks | PickCube | 95% | 99% | 98% | 98% |
| Catch (own expectation) + physics checks | StackCube | 96% | 98% | 99% | 98% |

## Bump failures caught in time, by error level (calibrated thresholds)

| Detector | Job | level 0 | level 1 | level 2 | level 4 |
|---|---|---|---|---|---|
| Physics checks | PickCube | 100% | 98% | 97% | 92% |
| Physics checks | PushCube | 12% | 12% | 12% | 12% |
| Physics checks | StackCube | 51% | 46% | 43% | 42% |
| Catch, as specified | PickCube | 65% | 100% | 97% | 98% |
| Catch, as specified | PushCube | 0% | 6% | 0% | 0% |
| Catch, as specified | StackCube | 0% | 10% | 17% | 36% |
| Catch, job's own expectation | PickCube | 93% | 98% | 97% | 97% |
| Catch, job's own expectation | PushCube | 8% | 6% | 2% | 12% |
| Catch, job's own expectation | StackCube | 6% | 94% | 30% | 27% |
| same, hand force only (no joint torques) | PickCube | 92% | 94% | 96% | 97% |
| same, hand force only (no joint torques) | PushCube | 22% | 12% | 10% | 12% |
| same, hand force only (no joint torques) | StackCube | 10% | 45% | 8% | 5% |
| Catch (own expectation) + physics checks | PickCube | 100% | 98% | 97% | 97% |
| Catch (own expectation) + physics checks | PushCube | 18% | 16% | 14% | 12% |
| Catch (own expectation) + physics checks | StackCube | 43% | 58% | 43% | 46% |

## False alarms on successful runs, by error level (calibrated thresholds)

| Detector | Job | level 0 | level 1 | level 2 | level 4 |
|---|---|---|---|---|---|
| Physics checks | PickCube | 6% | 1% | 8% | 10% |
| Physics checks | PushCube | 12% | 12% | 12% | 12% |
| Physics checks | StackCube | 1% | 1% | 1% | 3% |
| Catch, as specified | PickCube | 3% | 0% | 0% | 1% |
| Catch, as specified | PushCube | 0% | 0% | 0% | 4% |
| Catch, as specified | StackCube | 0% | 7% | 2% | 16% |
| Catch, job's own expectation | PickCube | 4% | 2% | 3% | 3% |
| Catch, job's own expectation | PushCube | 11% | 1% | 7% | 4% |
| Catch, job's own expectation | StackCube | 8% | 7% | 1% | 6% |
| same, hand force only (no joint torques) | PickCube | 4% | 1% | 1% | 3% |
| same, hand force only (no joint torques) | PushCube | 6% | 4% | 5% | 3% |
| same, hand force only (no joint torques) | StackCube | 4% | 0% | 3% | 2% |
| Catch (own expectation) + physics checks | PickCube | 6% | 3% | 4% | 8% |
| Catch (own expectation) + physics checks | PushCube | 12% | 8% | 9% | 8% |
| Catch (own expectation) + physics checks | StackCube | 7% | 4% | 1% | 2% |

## Drops caught in time at exactly 5% false alarms on the test runs

| Detector | Job | level 0 | level 1 | level 2 | level 4 |
|---|---|---|---|---|---|
| Physics checks | PickCube | 98% | 99% | 98% | 98% |
| Physics checks | StackCube | 99% | 89% | 91% | 90% |
| Catch, as specified | PickCube | 76% | 92% | 42% | 43% |
| Catch, as specified | StackCube | 89% | 59% | 5% | 23% |
| Catch, job's own expectation | PickCube | 92% | 90% | 50% | 52% |
| Catch, job's own expectation | StackCube | 96% | 5% | 0% | 8% |
| same, hand force only (no joint torques) | PickCube | 93% | 92% | 63% | 57% |
| same, hand force only (no joint torques) | StackCube | 37% | 15% | 5% | 13% |
| Catch (own expectation) + physics checks | PickCube | 98% | 98% | 98% | 98% |
| Catch (own expectation) + physics checks | StackCube | 96% | 97% | 95% | 95% |

## Bump failures caught in time at exactly 5% false alarms on the test runs

| Detector | Job | level 0 | level 1 | level 2 | level 4 |
|---|---|---|---|---|---|
| Physics checks | PickCube | 100% | 100% | 97% | 92% |
| Physics checks | PushCube | 12% | 12% | 12% | 12% |
| Physics checks | StackCube | 51% | 46% | 49% | 47% |
| Catch, as specified | PickCube | 65% | 100% | 100% | 98% |
| Catch, as specified | PushCube | 0% | 8% | 0% | 0% |
| Catch, as specified | StackCube | 17% | 9% | 27% | 30% |
| Catch, job's own expectation | PickCube | 96% | 100% | 100% | 98% |
| Catch, job's own expectation | PushCube | 6% | 6% | 2% | 12% |
| Catch, job's own expectation | StackCube | 4% | 79% | 59% | 27% |
| same, hand force only (no joint torques) | PickCube | 95% | 99% | 98% | 97% |
| same, hand force only (no joint torques) | PushCube | 18% | 18% | 14% | 12% |
| same, hand force only (no joint torques) | StackCube | 12% | 96% | 39% | 11% |
| Catch (own expectation) + physics checks | PickCube | 100% | 100% | 97% | 97% |
| Catch (own expectation) + physics checks | PushCube | 16% | 16% | 12% | 12% |
| Catch (own expectation) + physics checks | StackCube | 43% | 80% | 48% | 46% |

## How well the feel network reads the true contact state (balanced accuracy)

| Feel network | Job | level 0 | level 1 | level 2 | level 4 |
|---|---|---|---|---|---|
| Catch, as specified | PickCube | 68% | 74% | 70% | 77% |
| Catch, as specified | PushCube | 0% | 0% | 0% | 0% |
| Catch, as specified | StackCube | 50% | 57% | 54% | 62% |
| same, hand force only (no joint torques) | PickCube | 65% | 66% | 73% | 81% |
| same, hand force only (no joint torques) | PushCube | 3% | 0% | 0% | 0% |
| same, hand force only (no joint torques) | StackCube | 41% | 60% | 57% | 55% |
| Catch as specified, gripper signals only | PickCube | – | 62% | – | – |
| Catch as specified, gripper signals only | PushCube | – | 0% | – | – |
| Catch as specified, gripper signals only | StackCube | – | 56% | – | – |
| Catch as specified, plus fingertip sensor | PickCube | – | 82% | – | – |
| Catch as specified, plus fingertip sensor | PushCube | – | 80% | – | – |
| Catch as specified, plus fingertip sensor | StackCube | – | 68% | – | – |
| Catch, trained on all three jobs | PickCube | – | 82% | – | – |
| Catch, trained on all three jobs | PushCube | – | 98% | – | – |
| Catch, trained on all three jobs | StackCube | – | 79% | – | – |
