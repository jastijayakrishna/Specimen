# Failures and how they were fixed

Every test in this project was written down before it ran, so some failed. Each failure was handled the same way:

1. **Find the cause, with evidence.** Only practice data, throwaway seeds or pushes already read are used, and the checks are labelled exploratory.
2. **Write down the simplest fix that removes that cause** and commit its test before any fresh seed runs.
3. **Test the fix on fresh pushes.** The comparison is paired: every option is replayed from the same saved simulator state.

The protocols and full numbers are in the [experiment log](../notes.md). Falls are counted on fresh test pushes; "saved / caused" counts the pushes where only one of the two options fell.

## Fixed

| Failure | Cause found | Fix | Result |
|---|---|---|---|
| **Learned joint moves made things worse under a 20 ms motor delay** ([Stage S](../notes.md#stage-s-results-resultsdelayjson-fresh-seeds-read-once)): 1,289 falls against 1,156 for the recovery without them, of 2,048 | The delay itself. The delay also makes the alarm fire later, so that was checked separately: at matched alarm times the moves still hurt (318 against 277 of 609). Predicting the joints 20 ms ahead did not help (212 against 215). The moves had only ever practised without delay. | Practise the same moves, by the same recipe, with the delay ([Stage U](../notes.md#stage-u-results-resultsdelay-movesjson-fresh-seeds-read-once)) | **1,189 → 892** of 2,048 under the delay (422 saved / 125 caused, p 1 × 10⁻³⁸) |
| **The learned per-push choice caused falls**: 92 pushes the best single recovery survived ([Stage N2](../notes.md#stage-n2-results-resultsselector-n2json-fresh-seeds-read-once)) | Not the walker's memory: re-syncing it at hand-back changed 19 of 2,048 outcomes, both ways ([Stage T](../notes.md#stage-t-results-resultshandbackjson-fresh-seeds-read-once)). Cross-validated on practice, the caused falls came from switching on small predicted differences. | Switch away from the default only when its predicted fall chance is lower by more than 0.05, a margin chosen on practice ([Stage V](../notes.md#stage-v-results-resultsgatejson-fresh-seeds-read-once)) | Caused falls **81 → 41** (p 2 × 10⁻¹²); total falls unchanged (504 → 509 of 2,048), still below the default's 607 |
| **Recoveries fell after handing control back** to the walker | The falls came slowly, a median 0.9 s after hand-back, with no gyro spike: re-arming the gyro alarm caught 1 of 29. The tilt of the robot's own gravity reading passed its quiet-walk level before all 29. | Once the first recovery lets go, run the default recovery once more if the sensed lean passes the level 3 of 60 quiet walks reach ([Stage Z](../notes.md#stage-z-results-resultssecond-recoveryjson-fresh-seeds-read-once)) | **506 → 475** of 2,048 for the gated choice (33 saved / 2 caused, p 4 × 10⁻⁸); 616 → 600 for the default alone |
| **The per-push choice did no better than one fixed recovery** ([Stage N](../notes.md#stage-n-results-resultsselectorjson-fresh-seeds-read-once)): 43 saved / 31 caused on 512 H1 pushes, p 0.20 | Too little practice. Cross-validated falls were still dropping as practice grew. | The same learner with 8,000 practice pushes instead of 2,000, and a 2,048-push test ([Stage N2](../notes.md#stage-n2-results-resultsselector-n2json-fresh-seeds-read-once)) | **645 → 518** of 2,048 (p 4 × 10⁻¹³) |
| **Noticing a hidden change did not beat the best fixed action** ([Stage O](../notes.md#stage-o-results-resultsnoticejson-fresh-seeds-read-once)): 47 saved / 33 caused of 600, p 0.15 | The test was too small for the effect it showed. | The same learner with 6,000 practice episodes and a 2,400-episode test sized for that effect ([Stage O2](../notes.md#stage-o2-results-resultsnotice-o2json-fresh-seeds-read-once)) | **1,183 → 1,110** of 2,400 (p 9 × 10⁻⁷) |
| **The per-push choice caused falls under a 20 ms motor delay** ([Stage S](../notes.md#stage-s-results-resultsdelayjson-fresh-seeds-read-once)): 194 caused against 62 prevented | It was learned without the delay | Learn it with the delay, from 8,000 pushes, and gate it ([Stage X](../notes.md#stage-x-results-resultsdelay-choicejson-fresh-seeds-read-once)) | Caused falls **194 → 0**. No gain either: 1,181 against 1,181 for the default, since every other response on the menu was found without the delay and falls 37–93% more under it |
| **A weak knee was not handled** (Stage O2): told the condition, the robot still could not do better | It matters only under load (42% → 51–58% falls), and the menu could not combine the knee's fix with the load's. Making up the knee's gain cut falls from 65 to 56 of 300 throwaway loaded pushes. | Two corrections that raise every gain ×1.5 and make up one knee's lost gain; the same noticing learner chooses among 21 actions ([Stage O3](../notes.md#stage-o3-results-resultskneejson-fresh-seeds-read-once)) | **1,121 → 1,084** of 2,400 (115 saved / 78 caused, p 0.009), all of it in loaded episodes with a weak knee (436 → 394) |
| **A slippery floor was not handled** ([Stage O2](../notes.md#stage-o2-results-resultsnotice-o2json-fresh-seeds-read-once)) | A missing remedy, not a noticing failure. The floor nearly quadruples falls under push (18% → 65%), but the G1 never falls on it unpushed (0 of 30 walks). None of 48 random recoveries from a wider six-knob box beat picking the best of 48 by chance. | Joint-level moves, by Stage P's recipe, practised on the slippery floor ([Stage SF](../notes.md#stage-sf-results-resultsslip-movesjson-fresh-seeds-read-once)) | **640 → 467** of 1,019 (222 saved / 49 caused, p 2 × 10⁻²⁷). The noticing learner does not yet choose these moves itself |
| **The faster velocity alarm broke under sensor noise** ([sensor study](sensor-factorial.md)): it beat the gyro with exact sensing, then lost with noise (H1 120 against 78 falls of 256) | Noise delayed the H1 velocity alarm from 60 to 360 ms | Use the plain gyro alarm, calibrated on quiet walks, for every later stage | Every later result uses it |

All together, on fresh H1 pushes under noisy sensing, falls went from 30.1% with the best single recovery to **23.2%**: the choice switches only on clear evidence, and the second recovery catches falls after hand-back. Separately, under a 20 ms motor delay, the moves learned with the delay keep their gain.

## Clips

For each fix, one fresh test push is played from the same saved state at the alarm, without the fix and with it. The push shown is the first test seed, in seed order, on which only the fix stays up; this rule was fixed before any picture was seen. Every replay must reproduce the outcome recorded in the trials, or [`robot/recovery/clips.py`](../../robot/recovery/clips.py) stops. Each caption gives how often each outcome happened.

**Learning the moves with the motor delay** (Stage U)

![H1 under a 20 ms motor delay: moves learned without the delay fall, moves learned with it stay up](fix_delay.gif)

**Switching only on clear evidence** (Stage V)

![H1: the choice made on a small predicted difference falls, the gated choice stays up](fix_gate.gif)

**A second recovery when the robot still leans** (Stage Z). The fall without it comes several seconds after the push.

![H1: the first recovery alone falls late, after handing control back; with the second recovery it stays up](fix_second_recovery.gif)

**Arms freed for balance** (Stage W). This is a new ability rather than a fix: the G1's walker was trained with its arms welded to its torso.

![G1: with its arms held still it falls; with the learned arm moves it stays up](arms.gif)

## Not a failure after all

| Looked like | What it is |
|---|---|
| The walker runs its joints about 2× faster than the H1's motors are rated for | With each motor's torque-speed limit enforced, it still walks (0 of 60 quiet falls) and both learned parts still meet their rules on 2,048 fresh pushes: choice 600 → 520, moves 600 → 342 ([Stage SL](../notes.md#stage-sl-results-resultsspeedjson-fresh-seeds-read-once)). |
| Learned moves cause falls (for example 125 of 2,048 in Stage U) | Mostly chaos. Re-running the same controller with only the sensor-noise stream changed flips about 1 push in 6: 142 of 800 throwaway pushes, 81 one way and 61 the other. The moves caused 43 there and prevented 162. The net gain is the measure. |

## Diagnosed, not yet fixed

| Failure | Cause found so far |
|---|---|
| No gain from the per-push choice under the delay (Stage X) | The menu's responses were all found without the delay. Searching for them with the delay, as Stage U did for the moves, would likely give only a small gain over the moves learned with the delay, so it is not planned. |

## Rules adopted so these do not recur

- **Practise in every setting you will be tested in.** The delay failure came from moves that had only ever practised without delay.
- **A learned switch needs clear evidence to leave the default.** The gate is now part of the per-push choice.
- **Watch the robot after a recovery lets go.** That moment is not safe by default.
- **Size each test from the effect a pilot showed.** Two first tests failed only for being too small.
- **Check every alarm under realistic noise before relying on it.**
- **Report the noise-only flip rate next to any count of caused falls.**
- **Keep failures in the record:** each failed test above is still reported with its numbers.
