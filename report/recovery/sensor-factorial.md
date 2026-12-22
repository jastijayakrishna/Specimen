# Sensor study under a common disturbance

## Protocol fixed before simulation

Keep the first Stage I response and each pretrained walker frozen. Compare carry on, gyro-triggered recovery, and Specimen-triggered recovery on the same episodes, using the same response within each sensor condition. Apply a 200 ms horizontal pelvis force throughout the study. Score the first fall on a common ten-second clock, including misses. Contact changes the felt velocity used by the response as well as the monitor. Full sensor noise also reaches the walking policy. The factorial therefore measures the effect of each factor on the evaluated system, including those dependencies.

**Development only.** Run 16 episodes at each of 1.15, 1.25 and 1.35 m/s impulse per unit mass on G1, and 0.80, 1.15 and 1.50 on H1, starting at seeds 360000 and 361000. Use estimated contact, full training noise, and the already calibrated thresholds from the archived force study. A severity qualifies if the carry-on fall fraction is between 25% and 75% inclusive and gyro has at least two net fewer falls. Choose the qualifying severity closest to a 50% carry-on fall fraction, with lower severity breaking ties. If none qualify, choose the closest severity and label that robot's holdout exploratory.

**Sample planning.** At the selected severity, use the smoothed feasibility discordance fraction `(discordant + 1)/(16 + 2)` for gyro versus Specimen, bounded below by the target effect. Plan for 80% power at a true paired risk difference of five percentage points, using the exact two-sided conditional McNemar rejection rule at 0.05. Average its conditional rejection probability over the number of discordant pairs. Round up to a multiple of 16, with a minimum of 96 and a compute cap of 256 disturbed episodes per robot. Report the planned power at the actual count and the approximate 80%-power effect if capped. Power is a planning estimate and depends on the feasibility discordance estimate. Freeze the plan on disk before starting the holdout.

**Holdout.** Start fresh disturbed seeds at 370000 and 371000. Make the full-noise/estimated-contact comparison primary. Use its first 64 episodes as matched cases across the other three sensor cells, covering exact or estimated contact and noise off or on. Reuse the same 60 quiet calibration seeds per robot across cells, with separate per-cell thresholds targeting three alarms apiece. The archived estimated-contact/full-noise calibration already meets this rule. Measure false alarms, unintended falls, and horizontal tracking cost on 40 quiet cases per cell at disjoint seeds starting at 370500 and 371500.

**Readout.** Report the primary paired difference, its paired 95% interval, and the exact McNemar p-value by robot. The predeclared improvement requires at least five points fewer falls than gyro, an interval excluding zero in that direction, no quiet falls caused versus carry on, and mean quiet tracking cost at most 0.05 m/s. Report the matched 64-case contact, noise, and interaction contrasts as exploratory estimates. Publish negative and capped results with the same fields.

Commands from the checkout root:

```bash
python -I robot/recovery/sensor_factorial.py
```

The runner saves the frozen plan, per-episode rows, and results under `data/humanoid/validation/sensor-factorial/`. Restart the same command to resume. A completed run verifies the saved results against the recorded episodes. To run a separate reproduction, choose a new `--run-dir`.

Power planning references [Approximating Power of the Unconditional Test for Correlated Binary Pairs](https://pmc.ncbi.nlm.nih.gov/articles/PMC3898531/) and the paired binary outcome analysis in [Zhang et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5738522/), consulted November 26, 2026.

## Feasibility and frozen power plan

Falls are carry on / gyro / Specimen out of 16 in each development cell. Bold marks the severity selected before the holdout.

| Robot | Force impulse per unit mass (m/s) | Development falls |
|---|---:|---:|
| G1 | 1.15 | 1 / 0 / 3 |
| G1 | **1.25** | **6 / 2 / 3** |
| G1 | 1.35 | 11 / 6 / 5 |
| H1 | 0.80 | 2 / 3 / 2 |
| H1 | 1.15 | 5 / 1 / 6 |
| H1 | **1.50** | **10 / 5 / 7** |

| Robot | Estimated pairs for 80% power at 5 points | Actual cap | Power at 5 points under the planning estimate | Effect at 80% power under the cap |
|---|---:|---:|---:|---:|
| G1 | 1,088 | 256 | 24.7% | 10.4 points |
| H1 | 912 | 256 | 28.9% | 9.5 points |

The primary result estimates performance at the selected point on each robot’s force curve. The planning uncertainty is substantial because each severity supplied only 16 development pairs.

## Holdout results

In the primary estimated-contact, full-noise condition, both triggers helped versus carrying on. Gyro had fewer falls than Specimen on both robots. Specimen missed the predeclared improvement rule.

| Robot | Carry on | Gyro | Specimen | Specimen minus gyro, percentage points (paired 95% interval) | Paired rescues / harms from switching gyro to Specimen |
|---|---:|---:|---:|---:|---:|
| G1 | 114/256 | 32/256 | 71/256 | +15.2 (+10.2 to +20.7) | 7 / 46 |
| H1 | 173/256 | 78/256 | 120/256 | +16.4 (+10.2 to +22.7) | 15 / 57 |

On the independent 40 quiet cases per robot in the primary condition, neither robot fell. G1 had zero gyro alarms and one Specimen alarm. H1 had zero alarms from either trigger. The G1 Specimen intervention added 0.0045 m/s of mean tracking error on its alarmed episode.

The crossed comparison used the same 64 fresh disturbances in every cell per robot. Cells give falls for gyro / Specimen.

| Contact and noise | G1 | H1 |
|---|---:|---:|
| Exact, noise off | 11 / 10 | 24 / 21 |
| Estimated, noise off | 12 / 8 | 23 / 18 |
| Exact, noise on | 12 / 12 | 22 / 32 |
| Estimated, noise on | 11 / 19 | 22 / 28 |

Noise reduced Specimen's advantage over gyro by 10.2 points on G1 (exploratory paired 95% interval −20.3 to −0.8) and 18.8 points on H1 (−32.8 to −4.7), averaged over contact settings. Estimated contact alone did not show a consistent loss across robots. G1 showed a larger noise penalty under estimated contact than exact contact. These are exploratory contrasts at a single selected severity and checkpoint per robot.

On the primary holdout, a hindsight choice across carry on, gyro, and Specimen could save at most seven extra G1 cases (2.7 points) and 18 H1 cases (7.0 points) versus gyro. This is a descriptive ceiling for these three evaluated options on these episodes. For G1, improving beyond the five-point target on these cases would require another action or timing option.

The bundled [1,312 episode records](../../results/sensor-factorial-trials.csv) include feasibility, disturbed, and quiet cases. The [frozen plan and result bundle](../../results/sensor-factorial.json) includes paired intervals, misses, fall counts, and tracking costs. Check the paired counts and factorial point estimates with the Python standard library:

```bash
python report/recovery/check_sensor_factorial.py
```

## Next experiment for a research portfolio

**Question.** Can the monitor learn when the existing response will help, given that the walker can sometimes recover by itself and the intervention can also cause a fall?

**First diagnostic.** On the 64 shared H1 cases with exact contact, the median Specimen alarm after force onset moved from 60 ms with noise off to 360 ms with noise on. Gyro moved from 100 to 120 ms. These medians include post-onset alarms only. Separate monitor-only noise from walker-input noise, then compare the standard gyro threshold with a gyro trigger delayed by a predeclared amount. Keep the response fixed. This tests whether delay can reproduce the loss before spending on a new detector or controller.

1. Save a decision snapshot using a trigger selected on development data. Roll out carry on and the same frozen response from that snapshot. Measure the four paired outcomes, including episodes where acting created a fall. Repeat at a small, fixed set of eligible decision times if the question is timing. Use simulator state for the offline forks and outcomes. Restrict the evaluated gate to the signals available on the robot.
2. Compare a calibrated gyro threshold, a capture-point-inspired stability margin, and a small model that estimates the difference in fall risk between the two actions. Use the same response and quiet calibration procedure for all rules. Record each rule's falls prevented, falls caused, false interventions, tracking cost, and intervention latency on an untouched holdout.
3. Estimate the hindsight ceiling over the evaluated actions before fitting a larger model. If the fixed response seldom helps on suitable states, improve the response. If the same response frequently helps on some states and harms others, measure how much of that difference the small gate captures on fresh seeds. Show one paired rescue and one paired harm in the research demo.

Capture-point methods provide a physics-based baseline for recoverability. Predictive safety filters and SAFE establish relevant precedents for monitoring or intervening around a learned policy. The proposed contribution is a paired measurement of whether a specific intervention helps, with both its benefits and harms visible. If estimated velocity is the main limitation, contact-aided IMU/leg-kinematics fusion is an established estimator baseline. [Pratt et al.](https://www.cs.cmu.edu/~cga/legs/Pratt_Goswami_Humanoids2006.pdf) · [Wabersich and Zeilinger](https://arxiv.org/abs/1812.05506) · [Gu et al.](https://arxiv.org/abs/2506.09937) · [Bloesch et al.](https://www.research-collection.ethz.ch/items/19015a04-ae67-4874-9560-74148c7120c1)
