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
