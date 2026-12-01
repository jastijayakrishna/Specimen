# Lateral recovery on G1 at 0.8 m/s

Screened four challengers against open-loop `quicker` on 108 disjoint development pushes (`400000`–`403031`), selected `lateral_capture_ema`, and evaluated paired outcomes on both untouched 96-push cohorts (`410000`–`410095` and `420000`–`420095`, 192 pushes total) plus 64 quiet walks.

## Development selection (108 pushes)

| Action | Total falls | `-Y` sector falls |
|---|---:|---:|
| `carry_on` | 41 | 11 |
| `quicker` | 7 | 3 |
| `sideways_full_quicker` | 7 | 1 |
| `eased_quicker` | 9 | 3 |
| `sideways_full_eased` | 7 | 0 |
| `lateral_capture_ema` | 6 | 1 |

## Untouched holdout results (192 paired pushes, 1.25 m/s at 0.8 m/s)

| Cohort | Runs | Carry on | `quicker` | `lateral_capture_ema` | `lateral_capture_ema` vs `quicker` (prevented / caused, p) | `-Y` falls (`quicker` -> `lateral_capture_ema`) |
|---|---:|---:|---:|---:|---|---|
| Original pilot (`410000`) | 96 | 41 | 12 | 11 | 4 / 3 (p=1) | 6 -> 6 (of 16) |
| Audit fresh (`420000`) | 96 | 43 | 14 | 13 | 3 / 2 (p=1) | 11 -> 10 (of 28) |
| Pooled (192 pushes) | 192 | 84 | 26 | 24 | 7 / 5 (p=0.7744) | 17 -> 16 (of 44) |

Quiet walks: 0 alarms and 0 falls caused across 64 episodes.

Reproduce: `python -m robot.lateral_recovery`.
