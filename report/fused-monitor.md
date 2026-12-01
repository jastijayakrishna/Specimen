# Complementary IMU-kinematics and gyro fusion on the 256-episode holdout

Pre-registered comparison on the exact [sensor-factorial](sensor-factorial.md) `both` condition (estimated foot contact, full training sensor noise, frozen Stage I `self_found_0` response, and 3/60 quiet false-alarm calibration).

| Robot | Carry on | Gyro | Raw velocity | IMU-kinematics | Fused (IMU + gyro) | Fused vs raw velocity (paired 95% CI, McNemar p) | Fused vs gyro (paired 95% CI, McNemar p) |
|---|---:|---:|---:|---:|---:|---|---|
| G1 | 114/256 | 32/256 | 71/256 | 58/256 | 37/256 | -13.3 pts (-19.1 to -8.2, p=5.378e-06) | +2.0 pts (-1.6 to +5.5, p=0.3833) |
| H1 | 173/256 | 78/256 | 120/256 | 101/256 | 84/256 | -14.1 pts (-20.3 to -7.8, p=2.569e-05) | +2.3 pts (-1.2 to +6.2, p=0.2863) |

## Latency, misses, and quiet cost

| Robot & trigger | Alarms / 256 | Median post-onset delay (ms) | Quiet alarms / 40 | Quiet falls caused | Quiet tracking cost (m/s) |
|---|---:|---:|---:|---:|---:|
| G1 gyro | 255 / 256 | 200 | 0 / 40 | 0 | 0.0000 |
| G1 raw_velocity | 241 / 256 | 400 | 1 / 40 | 0 | 0.0001 |
| G1 imu_kinematics | 252 / 256 | 300 | 1 / 40 | 0 | 0.0001 |
| G1 fused | 256 / 256 | 200 | 1 / 40 | 0 | 0.0001 |
| H1 gyro | 256 / 256 | 120 | 0 / 40 | 0 | 0.0000 |
| H1 raw_velocity | 243 / 256 | 380 | 0 / 40 | 0 | 0.0000 |
| H1 imu_kinematics | 256 / 256 | 220 | 2 / 40 | 0 | 0.0081 |
| H1 fused | 256 / 256 | 140 | 2 / 40 | 0 | 0.0081 |

## Isolating monitor noise from policy noise (first 64 episodes)

| Robot | Raw velocity (clean monitor -> noisy monitor, ms) | IMU-kinematics (noisy, ms) | Fused (noisy, ms) | Gyro (clean -> noisy, ms) |
|---|---|---|---|---|
| G1 | 80 -> 380 | 300 | 200 | 180 -> 200 |
| H1 | 80 -> 380 | 240 | 140 | 100 -> 120 |

Reproduce: `python -m robot.fused_monitor`.
