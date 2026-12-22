# When should a frozen walker intervene?

## Protocol fixed before simulation

Stage I supplies the first search response for each robot. Its six settings stay frozen. Compare the unchanged walker, the same response triggered by gyro tilt rate, and the same response triggered by the gait-cycle velocity change. Give each rule one intervention at most. Score every episode from reset through 10 seconds, with the first fall terminal. A missed trigger follows the unchanged trajectory.

**Pilot.** Reuse 12 Stage I push seeds per robot, four at each of the original three strengths. Run all four combinations of exact or torque-estimated contact and off or full training sensor noise. Fit each contact estimate from the first 50 original quiet runs. For each sensor setting, calibrate both triggers on 20 separate quiet episodes to one alarm apiece. Reuse pilot calibration seeds across sensor settings to make those comparisons paired. The pilot characterizes the sensor change and keeps the fresh protocol below fixed.

**Fresh test.** Run both robots with estimated contact and full training noise. Apply a horizontal pelvis force over 200 ms with the same total impulse per unit mass as the original velocity steps. Evaluate 60 fresh disturbed episodes per robot, 20 per severity. The G1 levels are 1.5, 2 and 2.5 m/s impulse per unit mass. The H1 levels are 1, 1.5 and 2 m/s. Calibrate both triggers on 60 independent quiet episodes per robot with a target of three alarms each. Set aside 40 additional quiet episodes per robot for measurement. G1 starts at seeds 330000 (calibration), 330100 (quiet test), and 330200 (disturbed test). H1 adds 1000 to each.

**Readout.** Report falls per 100 episodes, paired prevented and caused falls versus carry on, missed triggers and falls on misses, and pre-disturbance alarms. The primary comparison is Specimen versus gyro on disturbed episodes, with a paired 95% bootstrap interval. Each robot passes if Specimen reduces falls by at least five per 100, the interval excludes zero in its favor, it causes zero additional quiet falls, and the mean increase in horizontal command-tracking error on quiet pairs that both stay upright is at most 0.05 m/s. Measure tracking error from second 2 to second 10 against the original command, with simulator velocity used only as the outcome reference. Report fall outcomes alongside tracking among survivors.

The 60-case test is designed to screen for a large effect on these two checkpoints. Whole episodes and independent quiet samples are the units of analysis. Report both robots and all pilot settings regardless of outcome. Hardware validity remains a separate question.

## Matched-budget search pilot

After both intervention tests finish, run G1 in the same estimated-contact and sensor-noise setting. Compare the Stage I Thompson rule with a shorter evolutionary schedule, a static collection of the same starting candidates allocated round-robin, and the Stage J contextual six-parameter policy. Use two paired practice seed blocks per method, starting at 340000 and 341000, with 96 search and 48 confirmation episodes per block. Draw the impulse per unit mass uniformly between 1.5 and 2.5 m/s and reserve every fifth search episode for carry on. Select each fixed finalist using the lower beta posterior bound after at least three alarmed tries. Give the finalist and carry on 24 separate confirmation episodes each. Freeze the action rule after search and adopt on a one-sided Fisher test at 0.05. Count falls throughout practice. Then score each adopted rule or its carry-on fallback on seeds 342000–342035, cycling through the same three severities as the validation study. The smaller budget and one platform make this a pilot of practical performance at that budget.

Commands from the repository root:

```bash
python -I robot/recovery/validation.py pilot
python -I robot/recovery/validation.py fresh
python -I robot/compare_search.py   # at git tag archive-v1
```

The archived results below stay in `results/`. New runs save checkpoints, frozen plans, trial rows, and complete summaries in `data/humanoid/validation/current/`. Restart the same command to continue. Checkpoints are written after every eight episodes, so a process kill may require rerunning up to one batch. Use a new `--run-dir` if an input or the simulation code changes. Search requires both complete validation cohorts. To use the archived validation inputs for a new search, pass `--validation results/validation-fresh.json`. New search runs also report the finalist's held-out fall count as a diagnostic. The confirmed policy or carry-on fallback remains the primary result.

## Severity screen for the next study

Run `python -I robot/recovery/validation.py screen` before committing an experimental budget. Screen 200 ms forces at 0.5, 0.75, 1.0, 1.25, 1.5, and 1.75 m/s impulse per unit mass on the unchanged policy with full training sensor noise. Use eight episodes per strength and robot starting at seeds 350000 and 351000. The screen accepts a candidate severity with two to six falls out of eight. These are development seeds. Follow up with independent feasibility cases before freezing a confirmatory study. The archived experiment keeps its original protocol and files.

| Impulse per unit mass (m/s) | G1 falls / 8 | H1 falls / 8 |
|---|---:|---:|
| 0.50 | 0 | 0 |
| 0.75 | 0 | 3 |
| 1.00 | 1 | 2 |
| 1.25 | 3 | 4 |
| 1.50 | 8 | 5 |
| 1.75 | 7 | 8 |

Benchmark around 1.25 m/s on G1 and use the 0.75–1.50 m/s window on H1 for the independent feasibility check. The small screen supports choosing where to sample. Its fall rates are too uncertain to size a confirmatory test.

Before collecting a new holdout, check the baseline and a fixed gyro-triggered response on independent development cases. Keep severity bands where both outcomes occur and the fixed response has room to help. A useful next study would cross contact estimation and sensor noise under the **same** finite-duration disturbance. Estimate paired discordance on feasibility cases and size the comparison for a five-per-100 improvement, or report the minimum effect the available budget can resolve. Keep the original trial counts and adoption rule fixed for any reproduction of the archived study.

[Follow-up with independent feasibility seeds and crossed sensor conditions](sensor-factorial.md)

## Results

### Sensor pilot on the original velocity kicks

Each cell lists falls for carry on / gyro / Specimen out of 12. These cases were previously used in Stage I.

| Sensor setting | G1 | H1 |
|---|---:|---:|
| Exact contact, noise off | 10 / 7 / 5 | 4 / 5 / 2 |
| Estimated contact, noise off | 10 / 6 / 6 | 4 / 5 / 2 |
| Exact contact, full noise | 8 / 5 / 4 | 4 / 4 / 4 |
| Estimated contact, full noise | 8 / 5 / 5 | 4 / 5 / 4 |

On G1, estimated contact alone erased the two-fall advantage over gyro. On H1, noise alone erased the three-fall advantage. These are descriptive findings from 12 paired cases per robot. [Pilot summary](../../results/validation-pilot.json)

### Fresh finite-duration forces with estimated contact and noise

Both triggers fired on 3 of 60 calibration episodes per robot. The disturbed test used an independent 60 cases per robot, and the quiet test used another 40.

| Robot | Carry-on falls | Gyro falls | Specimen falls | Specimen minus gyro, percentage points (paired 95% interval) |
|---|---:|---:|---:|---:|
| G1 | 56 (93.3 per 100) | 46 (76.7) | 47 (78.3) | +1.7 (−6.7 to +10.0) |
| H1 | 39 (65.0 per 100) | 31 (51.7) | 33 (55.0) | +3.3 (−8.3 to +15.0) |

| Robot and trigger | Prevented / caused vs carry on | No alarm | Alarm before push | Quiet alarms / 40 | Quiet tracking cost, all / alarmed (m/s) |
|---|---:|---:|---:|---:|---:|
| G1 gyro | 10 / 0 | 0 | 2 | 2 | 0.002 / 0.042 |
| G1 Specimen | 9 / 0 | 0 | 0 | 3 | 0.016 / 0.213 |
| H1 gyro | 9 / 1 | 0 | 1 | 5 | 0.011 / 0.091 |
| H1 Specimen | 10 / 4 | 9 | 0 | 2 | 0.005 / 0.099 |

No quiet episode fell, and none of the nine H1 cases where Specimen missed fell under carry on. Neither robot passed the predeclared Specimen-versus-gyro rule. The numerical gap between the triggers came entirely from the weakest tested force on each robot. The 20 strongest G1 cases all fell under every rule. The fresh study changes sensing and disturbance together, so it cannot isolate the cause of the lost trigger advantage. [Fresh-test summary](../../results/validation-fresh.json)

### G1 matched-budget search pilot

Each of the two seed blocks used 144 practice episodes per method. Each confirmation comparison had 24 episodes with the finalist and 24 with carry on.

| Method | Practice falls, seed 340000 / 341000 | Confirmation falls, finalist / carry on | Adopted blocks | Held-out falls per block |
|---|---:|---:|---:|---:|
| Thompson | 134 / 131 | 21 / 23 and 22 / 24 | 0 / 2 | 36 / 36 |
| Static | 134 / 128 | 22 / 23 and 21 / 24 | 0 / 2 | 36 / 36 |
| Contextual | 135 / 127 | 23 / 23 and 21 / 24 | 0 / 2 | 36 / 36 |

All six runs used the carry-on fallback at test. The identical holdout counts measure that fallback in a high-fall setting. The experiment gives practice costs and confirmation results at this budget. It leaves the relative effectiveness of the unadopted finalists open. [Search comparison data](../../results/search-comparison.json)

The reproducibility rerun reproduced every archived search result and also evaluated each rejected finalist on the same 36 holdout cases. Thompson finalists fell 33 and 33 times, static finalists fell 31 and 30 times, and contextual finalists fell 33 and 33 times. These are diagnostic comparisons on the shared, high-fall holdout. The adopted-policy result and the original confirmation rule are unchanged.
