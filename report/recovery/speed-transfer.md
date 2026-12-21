# Does recovery practice transfer to faster walking?

Across four independent practice runs, the recovery learned at 0.4 m/s averaged **12.5 falls on 96 test pushes** at 0.8 m/s before any faster-speed practice. Starting fresh averaged **39 falls on those same pushes after five tries**. Updating the learner with its earlier experience retained gave the same recovery choices as simply reusing the source winner at every measured checkpoint.

| New-speed practice pushes available | Reuse unchanged | Remember and adapt | Start fresh |
|---:|---:|---:|---:|
| 0 | 12.50 | 12.50 | 41.00 |
| 5 | 12.50 | 12.50 | 39.00 |
| 10 | 12.50 | 12.50 | 17.50 |
| 20 | 12.50 | 12.50 | 19.25 |

Entries are mean **falls out of 96**. Fractional counts come from averaging four separately trained policies. The same 96 push seeds were used throughout. The two source winners were the quicker gait and the stiff response, selected by two practice runs apiece. Starting fresh used carry on at zero tries because the four actions had equal prior scores. The small increase from 10 to 20 tries came from changes in the chosen actions on a shared test set.

![Falls per 100 fresh pushes at each practice checkpoint](speed-transfer.png)

The [bundled trial data](../../results/speed-transfer.json) contain the frozen choices, costs and individual outcomes. Rebuild the figure from those records with `python report/recovery/rebuild_speed_transfer_figure.py`.

## What the result cost

The 1.25 m/s impulse qualified at both speeds. Carry on fell on 3 of 12 development cases at each speed. On the 96 target test pushes, the gyro alarm fired after force onset or on the onset row in every case. At five tries, memory beat fresh in all four blocks by an average of **27.6 fewer falls per 100 pushes**. An exploratory paired bootstrap interval was 19.0 to 36.7 fewer per 100, resampling the 96 push seeds together across the four frozen policies (10,000 draws). This interval describes variation in test pushes for these particular trained policies.

Against carrying on, the quicker response prevented 30 falls and caused one, while the stiff response prevented 32 and caused four. On 32 quiet walks there were zero alarms and zero falls. The measured change in tracking error was zero since the recovery never activated. The pilot met its predeclared five-try rule.

| Practice across four blocks | Pushes | Falls during practice | Measured CPU seconds |
|---|---:|---:|---:|
| Initial practice at 0.4 m/s, shared by reuse and memory | 128 | 35 | 153.0 |
| Faster-speed practice with memory | 80 | 18 | 71.4 |
| Faster-speed practice from scratch | 80 | 22 | 65.5 |
| Frozen reuse, additional faster-speed practice | 0 | 0 | 0 |

Trial measurements across screening, practice and evaluation summed to 733.4 CPU seconds. They exclude setup and prior training of the walking controller. The 0.4 to 0.8 m/s command change rewarded reusing an existing move. Continuing to update the action counts added practice cost and left all the evaluated choices unchanged. A separate study could first check on development cases whether a new condition favours a different recovery, then test how quickly the learner switches on fresh cases. This pilot covers one simulated G1, one selected force strength and four available responses.

## Pilot protocol

The G1 walks straight at a commanded 0.4 m/s during source practice and 0.8 m/s in the target task. Both use the same frozen walking controller, estimated foot contact, full training noise, archived gyro threshold, 200 ms horizontal force, and ten-second episode clock. Only the recovery choice learns. The menu is carry on, faster steps, stiffer joints with half the felt velocity as the command, or the earlier quicker gait response. These hand-designed moves use earlier research experience.

On 12 disjoint development seeds, try force impulses per unit mass of 1.25, 1.35, 1.15, 1.45, 1.05, and 1.55 m/s in that order. Stop at the first strength where both speeds show 3–9 carry-on falls and at least one of those falls can be prevented by a menu action. If none qualify, leave the holdout closed.

Run four independent practice blocks. Each gets 32 source pushes. Reuse freezes the source winner, memory keeps the source action counts and continues learning, and fresh starts with empty counts. Both adapting learners get 20 target pushes, one action each, on identical target seeds with matched random seeds for exploration. With a flat beta prior for each response, Thompson sampling selects the practice action. Only alarms update action counts. Every episode counts toward cost. The action with highest posterior mean is frozen for evaluation, with ties broken in menu order. Carry on therefore starts as the fresh learner's default.

Freeze all choices at 0, 5, 10 and 20 target trials before opening 96 fresh pushed episodes and 32 separate quiet walks. Every practice block and checkpoint shares the same evaluation cases. The primary comparison is memory against fresh after five trials. A positive pilot requires at least five fewer falls per 100 averaged across blocks, a reduction in at least three blocks, and no extra quiet falls against carry on for memory at five. Compare frozen reuse separately to identify any benefit from updating on the new task. Report practice falls and CPU time, and report quiet horizontal tracking cost on pairs where both finish upright. This is a feasibility pilot with a fixed compute budget.

The simulation code is kept at git tag `archive-v1`, not on `main`. After `git checkout archive-v1`, run from the checkout root with `python -B -m robot.speed_transfer`. The audited runner uses `data/humanoid/validation/speed-transfer-audited/`. The original local recording is in `data/humanoid/validation/speed-transfer/`. Restart the same command to resume, or select a new directory with `--run-dir`. Both learners are charged a practice attempt for a shared case. When their seed and action match, the second record logs zero additional simulation CPU time and the original duration in `shared_cpu_s`. The [failure and timing audit](speed-transfer-audit.md) examines individual cases and compares the two implementations.
