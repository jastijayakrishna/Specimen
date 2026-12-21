# Smoothed leg odometry and gyro fusion (exploratory)

An exploratory follow-up, designed after the [sensor study](sensor-factorial.md) had reported its results and scored on the same 256 episodes of its `both` condition (estimated foot contact, full training sensor noise, frozen Stage I `self_found_0` response, 3/60 quiet false-alarm calibration). It was not planned before those episodes were seen.

*Smoothed odometry* is the leg-kinematics velocity passed through a first-order low-pass filter (gain 0.35) and rotated by the gyro's yaw rate. The model has no accelerometer. *Fused* fires when the larger of that score and the gyro score, each divided by its median peak on the quiet calibration runs, crosses one calibrated threshold.

Fusion recovers most of what noise took from the raw velocity trigger (71 to 37 falls on G1, 120 to 84 on H1), but the plain gyro trigger still has the fewest falls on both robots (32 and 78). The fused trigger does not improve on gyro.

| Robot | Carry on | Gyro | Raw velocity | Smoothed odometry | Fused (odometry + gyro) | Fused vs raw velocity (paired 95% CI, McNemar p) | Fused vs gyro (paired 95% CI, McNemar p) |
|---|---:|---:|---:|---:|---:|---|---|
| G1 | 114/256 | 32/256 | 71/256 | 58/256 | 37/256 | -13.3 pts (-19.1 to -8.2, p=5.378e-06) | +2.0 pts (-1.6 to +5.5, p=0.3833) |
| H1 | 173/256 | 78/256 | 120/256 | 101/256 | 84/256 | -14.1 pts (-20.3 to -7.8, p=2.569e-05) | +2.3 pts (-1.2 to +6.2, p=0.2863) |

## Latency, misses, and quiet cost

| Robot & trigger | Alarms / 256 | Median post-onset delay (ms) | Quiet alarms / 40 | Quiet falls caused | Quiet tracking cost (m/s) |
|---|---:|---:|---:|---:|---:|
| G1 gyro | 255 / 256 | 200 | 0 / 40 | 0 | 0.0000 |
| G1 raw velocity | 241 / 256 | 400 | 1 / 40 | 0 | 0.0001 |
| G1 smoothed odometry | 252 / 256 | 300 | 1 / 40 | 0 | 0.0001 |
| G1 fused | 256 / 256 | 200 | 1 / 40 | 0 | 0.0001 |
| H1 gyro | 256 / 256 | 120 | 0 / 40 | 0 | 0.0000 |
| H1 raw velocity | 243 / 256 | 380 | 0 / 40 | 0 | 0.0000 |
| H1 smoothed odometry | 256 / 256 | 220 | 2 / 40 | 0 | 0.0081 |
| H1 fused | 256 / 256 | 140 | 2 / 40 | 0 | 0.0081 |

## Isolating monitor noise from policy noise (first 64 episodes)

| Robot | Raw velocity (clean monitor -> noisy monitor, ms) | Smoothed odometry (noisy, ms) | Fused (noisy, ms) | Gyro (clean -> noisy, ms) |
|---|---|---|---|---|
| G1 | 80 -> 380 | 300 | 200 | 180 -> 200 |
| H1 | 80 -> 380 | 240 | 140 | 100 -> 120 |

Reproduce: `git checkout archive-v1`, then `python -m robot.fused_monitor`. The simulation code is kept at that tag, not on `main`.
