# Lateral recovery on G1 at 0.8 m/s (exploratory)

Screened four challengers against open-loop `quicker` on 108 development pushes (`400000`–`403031`), selected `lateral_capture_ema`, and evaluated paired outcomes on two 96-push cohorts (`410000`–`410095` and `420000`–`420095`, 192 pushes total) plus 64 quiet walks.
These cohorts are not untouched: `410000` was the speed-transfer pilot and `420000` its audit, so `quicker` had already been scored on both. Only the challenger was new to them.
Despite its name, `lateral_capture_ema` computes no capture point: it is a hand-tuned sideways command from smoothed sideways velocity and roll.

Result: null. Pooled over 192 pushes, `quicker` 26 falls vs `lateral_capture_ema` 24 (McNemar p=0.77).

## Development selection (108 pushes)

| Action | Total falls | `-Y` sector falls |
|---|---:|---:|
| `carry_on` | 41 | 11 |
| `quicker` | 7 | 3 |
| `sideways_full_quicker` | 7 | 1 |
| `eased_quicker` | 9 | 3 |
| `sideways_full_eased` | 7 | 0 |
| `lateral_capture_ema` | 6 | 1 |

## Test cohorts (192 paired pushes, 1.25 m/s at 0.8 m/s)

| Cohort | Runs | Carry on | `quicker` | `lateral_capture_ema` | `lateral_capture_ema` vs `quicker` (prevented / caused, p) | `-Y` falls (`quicker` -> `lateral_capture_ema`) |
|---|---:|---:|---:|---:|---|---|
| Original pilot (`410000`) | 96 | 41 | 12 | 11 | 4 / 3 (p=1) | 6 -> 6 (of 16) |
| Audit fresh (`420000`) | 96 | 43 | 14 | 13 | 3 / 2 (p=1) | 11 -> 10 (of 28) |
| Pooled (192 pushes) | 192 | 84 | 26 | 24 | 7 / 5 (p=0.7744) | 17 -> 16 (of 44) |

Quiet walks: 0 alarms and 0 falls caused across 64 episodes.

Reproduce: `git checkout archive-v1`, then `python -m robot.lateral_recovery`. The simulation code is kept at that tag, not on `main`.
