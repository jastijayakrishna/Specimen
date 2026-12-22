# Specimen · What the push-recovery result depends on

Jaya Krishna J · Independent robotics research · November 2026

This note asks three questions about the searched recovery (Result 1 in the [learned-recovery report](README.md)). The protocol was written in `report/notes.md` (Stage J) before these seeds were run. The response is each robot's first search, not the search with the fewest falls.

## G1

On the quiet runs held out from the velocity threshold, the velocity alarm fired on 7 of 150 runs. The gyro threshold matched to that count fired on 7.

All outcomes below use the first 10 seconds of the episode. A miss follows the original policy.

| Trigger | Alarms / runs | Falls, response | Falls, carry on | Prevented | Caused | Falls on misses |
|---|---:|---:|---:|---:|---:|---:|
| velocity | 600 / 600 | 102 | 275 | 185 | 12 | 0 |
| gyro | 593 / 600 | 128 | 275 | 156 | 9 | 0 |
| blind | 34 / 600 | 272 | 275 | 7 | 4 | 266 |

The original alarm-conditioned analysis also favored the velocity trigger, with 185 falls prevented compared with 156 for gyro and 7 for blind on their respective alarmed runs.

Falls on the paired pushes, one knob put back to off:

| | carry_on | intact | forward | sideways | clock | torques | hold_s | ease_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Falls | 275 | 102 | 92 | 122 | 225 | 225 | 275 | 105 |

Residual practices (reported falls use the adopted rule; the mean action is the unfiltered policy):

- Practice 0: adopted True, reported falls 126 of 600, mean-action falls 126.
- Practice 1: adopted True, reported falls 123 of 600, mean-action falls 123.
- Practice 2: adopted True, reported falls 156 of 600, mean-action falls 156.

Estimated contact used the ankle_roll torque (balanced accuracy 0.98 on the fit runs). With full training noise, carry on fell 292 times and the frozen response 165 times.

Mishap-free runs, cost of acting when the trigger fires:

- velocity: 3 alarms in 150 runs, falls caused 0.
- gyro: 8 alarms in 150 runs, falls caused 0.
- blind: 10 alarms in 150 runs, falls caused 0.

## H1

On the quiet runs held out from the velocity threshold, the velocity alarm fired on 7 of 150 runs. The gyro threshold matched to that count fired on 7.

All outcomes below use the first 10 seconds of the episode. A miss follows the original policy.

| Trigger | Alarms / runs | Falls, response | Falls, carry on | Prevented | Caused | Falls on misses |
|---|---:|---:|---:|---:|---:|---:|
| velocity | 600 / 600 | 97 | 253 | 160 | 4 | 0 |
| gyro | 587 / 600 | 147 | 253 | 117 | 11 | 0 |
| blind | 26 / 600 | 250 | 253 | 6 | 3 | 246 |

The original alarm-conditioned analysis also favored the velocity trigger, with 156 falls prevented compared with 113 for gyro and 6 for blind on their respective alarmed runs.

Falls on the paired pushes, one knob put back to off:

| | carry_on | intact | forward | sideways | clock | torques | hold_s | ease_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Falls | 253 | 97 | 85 | 100 | 287 | 118 | 253 | 100 |

Residual practices (reported falls use the adopted rule; the mean action is the unfiltered policy):

- Practice 0: adopted True, reported falls 137 of 600, mean-action falls 137.
- Practice 1: adopted True, reported falls 150 of 600, mean-action falls 150.
- Practice 2: adopted True, reported falls 98 of 600, mean-action falls 98.

Estimated contact used the ankle_pitch torque (balanced accuracy 0.97 on the fit runs). With full training noise, carry on fell 254 times and the frozen response 185 times.

Mishap-free runs, cost of acting when the trigger fires:

- velocity: 4 alarms in 150 runs, falls caused 0.
- gyro: 7 alarms in 150 runs, falls caused 0.
- blind: 10 alarms in 150 runs, falls caused 0.

## What would change the claim

The velocity trigger is doing work only if it prevents more falls than the gyro trigger and the blind trigger at the same false-alarm rate. The six-number search is a serious baseline only if its test falls are in the same range as the residual that had the same 2,000 pushes and the same adoption rule. The published fall counts use exact simulator foot forces; the contact section is the count under an estimate and the policy's training noise.

Rebuild: `python -m robot.recovery.claim` writes `results/claim.json` from the saved trials. It does not resimulate.
