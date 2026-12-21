# G1 transfer failure audit

The [individual fall ledger](../../results/speed-transfer-failures.csv) accounts for all **194** recorded falls in the original pilot. Each row identifies the trial, action, force direction, alarm, first threshold crossing and which alternatives survived that same push. The optimized rerun matched every published seed, onset, alarm, fall and quiet tracking measurement. The [follow-up records](../../results/speed-transfer-audit.json) include two separate candidate decisions and their fresh evaluation cases.

## Where recovery failed

| Original cohort | Recorded falls | A different action survived | All four actions fell |
|---|---:|---:|---:|
| Force selection, both speeds | 20 | 12 | 8 |
| Slower-speed practice | 35 | 26 | 9 |
| Faster-speed practice with memory | 18 | 14 | 4 |
| Faster-speed practice from scratch | 22 | 18 | 4 |
| Faster-speed test, all four actions | 99 | 75 | 24 |
| Quiet walks | 0 | 0 | 0 |

The denominators count failed actions. Multiple actions can fail on the same push. For practice we replayed the 63 distinct failed cases with the whole menu **after** learning ended. Each replay had to reproduce the originally tried action's terminal row, height, tilt and alarm. The alternatives establish what could have helped in simulation. A learner facing a new push has to choose before seeing those outcomes.

Of 96 test pushes, 47 stayed upright under all four actions. On 43 the choice changed the outcome, and on six every action fell. The gyro fired on all 96, with a median delay of 200 ms and a range of 80–1,000 ms. In 80 of the 99 failed test branches the first recorded fall crossed the tilt limit alone, in 10 the height limit alone, and in nine both. These measurements locate the fall. They do not identify a particular joint or contact as its cause.

| Force direction in the horizontal world frame | Test pushes | Carry-on falls | Quicker-gait falls | Every move fell |
|---|---:|---:|---:|---:|
| +X | 27 | 21 | 2 | 1 |
| +Y | 18 | 9 | 2 | 1 |
| −X | 35 | 2 | 2 | 0 |
| −Y | 16 | 9 | 6 | 4 |

Each sector is 90 degrees wide, centred on the named axis. The −Y sector had the largest remaining fall rate under quicker, 6/16. The direction is simulator truth for diagnosis. It was never an input to the learner. The small sector counts make this a lead for another experiment.

### The six pushes that defeated the whole menu

| Seed | World direction | Actual alarm delay | Quicker fell after alarm | Acting on the first force step | Stage I response at the real alarm |
|---:|---:|---:|---:|---|---|
| 410015 | 291° | 220 ms | 0.38 s | All fell | Fell |
| 410036 | 252° | 140 ms | 0.62 s | All fell | Fell |
| 410044 | 284° | 220 ms | 0.38 s | All fell | Fell |
| 410049 | 327° | 240 ms | 2.24 s | Stiff stayed up | Stayed up |
| 410053 | 71° | 140 ms | 0.44 s | All fell | Fell |
| 410091 | 261° | 200 ms | 0.36 s | All fell | Fell |

All six stayed upright with zero external force on the same seeds and noise. Seed 410049 was sensitive to both timing and the choice of move. For the other five, moving the start earlier alone was insufficient, as was replacing the move at the real alarm. The data leave open foot placement, contact loss and the limits of a frozen controller. The cheapest next physical test is to log stance foot, lateral foot placement relative to the pelvis and the next touchdown, then vary a lateral stepping response on development seeds. Test it on untouched pushes in both lateral directions and report falls it causes as well as prevents.

An exploratory replay measured how far the whole-body centre of mass projected beyond the furthest foot–floor contact in the push direction. At 200 ms after the alarm, four of the five unresolved cases had contact and projected **18–30 cm** past it. The fifth had no penetrating or touching foot contact on that sample. Five of six successful comparison walks also had no such contact at that instant. Each had been matched without replacement to a failed seed by circular distance in force direction and gait phase at alarm. All twelve reproduced the original quicker-gait outcome. A single contact snapshot consequently gives too little information to choose a rescue. The per-pair records include measurements at the alarm, 100 ms and 200 ms.

## Why additional practice did little

On the development cases, quicker had the fewest falls at **both** speeds (one in 12 apiece). The original feasibility screen required recoverable falls, which permits this outcome. Frozen reuse and memory subsequently made identical choices at all 16 measured checkpoints. A future claim about learning to *switch* needs a separate development check that the original move actually loses to another move in the new condition, followed by an untouched evaluation.

In the second original fresh block, the faster learner selected quicker at 10 trials and carry on at 20. At 20 it had seen two falls in six carry-on tries and four in eleven quicker tries. After adding the flat prior the estimated survival probabilities were 62.5% and 61.5%. That one-point lead switched the selected move, producing 41 instead of 12 falls on the original 96 test pushes. Each practice action was tried on different pushes; sparse, unequal samples can reverse a close ranking.

## What the fresh tests decided

* **Physical response.** On 96 new pushes, carry on fell 43 times, quick 43, stiff 24, quicker 14 and Stage I 15. Against quicker, Stage I prevented four falls and caused five (exact paired p = 1.0). There were zero alarms on 32 new quiet walks. Keep quicker as the comparison for this task. Seed 410049 alone would have given the opposite impression.
* **Choice after practice.** The lower-bound selector and the existing mean selector chose identical actions at all 12 checkpoints across four new practice blocks. Both again selected carry on in one block at 20 trials. The proposed change yielded zero net benefit. Keep the current selector and measure the cost of extra independent confirmation trials for close rankings before changing it.

## What used the CPU

A profile of three four-action development pushes and one quiet case using the original three separate baselines took 13.04 seconds. There were 40,480 MuJoCo physics steps (7.15 seconds inside `mj_step`) and 4,048 controller calls (2.26 seconds in the Torch call implementation itself). The controller runs at 50 Hz and recalculates joint torques for each of the ten 500 Hz physics steps per action. Both rates and the episode horizon were preserved.

The quiet evaluator now runs one common baseline and restores the same snapshot for each move only if the gyro fires. An identical seed and action in the two target learners now uses the earlier outcome. Both learners still receive exactly one observation per practice trial. The cache is local to one matched block at the same force, speed, threshold and sensor settings. This saved 64 complete quiet simulations and 32 duplicate practice simulations on the archived workload. Joint position and velocity views are also reused inside the physics step. Their values update with MuJoCo on every substep.

| Measured trial CPU seconds | Original published run | Baseline rerun | Audited rerun |
|---|---:|---:|---:|
| Force selection | 79.9 | 74.2 | 68.5 |
| Source practice | 153.0 | 134.1 | 136.8 |
| Target practice with memory | 71.4 | 76.4 | 94.7 |
| Target practice from scratch | 65.5 | 81.4 | 48.4 |
| Paired push evaluation | 226.6 | 407.7 | 566.1 |
| Quiet evaluation | 137.1 | 355.7 | 90.6 |
| **Total** | **733.4** | **1,129.5** | **1,005.1** |

The full reruns overlapped with other local work. Total trial CPU was 11.0% lower than the same-session baseline rerun, and higher than the original published measurement. The 96-push evaluation still requires four trajectories after each alarm. Its cost increased in the overlapping full reruns. In a separate same-process check with eight seeds per condition and alternating implementation order, the eight quiet cases took **9.48 → 3.13 CPU seconds** and the eight pushed cases **7.53 → 6.88 CPU seconds**. All paired outcomes matched. The clearest repeatable saving is removing redundant simulations. CPU time alone cannot establish a drop in electricity use.

## Reproduction

This study's simulation code is kept at git tag `archive-v1`, not on `main`: run `git checkout archive-v1` before the commands below. Its results and this page stay on `main`.

From the checkout root, run the simulator with the pinned G1 assets. The audit checks each archived field other than runtime, rejects mismatched replay outcomes and exports a row per originally observed fall.

```powershell
.\.venv\Scripts\python.exe -B -m robot.speed_transfer --run-dir data/humanoid/validation/audit-replay
.\.venv\Scripts\python.exe -B report/audit_speed_transfer.py --run-dir data/humanoid/validation/audit-followup
.\.venv\Scripts\python.exe -B report/audit_speed_transfer.py --run-dir data/humanoid/validation/audit-followup --export-from-rerun data/humanoid/validation/audit-replay
```

The regression tests cover both quiet conditions (an alarm and no alarm), shared trial accounting, restoration on resume and ledger coverage. The previously published [pilot data](../../results/speed-transfer.json) retain SHA-256 `4418ae98b5571e2f14a92be7205cfb90893718ce6661ee7ec3ee666fa2bd2093`.

## Questions fixed before the new test runs

Keep the published speed-transfer result and its four actions frozen. Replay each failed practice case with the full original menu to distinguish a poor choice from a case where all four moves fell. On published holdout pushes where all four failed, also try acting immediately after the first force step. This timing diagnostic uses simulator knowledge of onset. It tests an explanation and is unavailable to the deployed gyro controller.

Test one previously learned, frozen six-parameter Stage I response as a fifth option against the stronger published fixed baseline, quicker. Use the same G1, commanded 0.8 m/s, full noise, estimated contact, gyro threshold, 1.25 m/s force impulse per mass and ten-second horizon. Evaluate on fresh seeds 420000–420095 and 421000–421031 (quiet). Recommend replacing quicker only with at least five percentage points fewer falls, a two-sided exact paired McNemar p below 0.05, no new quiet falls against carry on, and mean quiet tracking cost at most 0.05 m/s on surviving pairs.

Test a second change separately. Sparse practice lets a lightly tried response win on its mean alone. Compare the 10th percentile of each beta posterior against the original posterior mean for selecting the frozen action. Exploration remains identical. Practice from scratch for 20 pushes in each of four fresh blocks beginning at 422000, 423000, 424000 and 425000. Evaluate both choices at 5, 10 and 20 trials on the same fresh 96 pushes. The primary endpoint is 20. Recommend the new selector only with at least five fewer falls per 100 on average, a win in at least three blocks and zero additional quiet falls against carry on. The four fitted policies share evaluation seeds.
