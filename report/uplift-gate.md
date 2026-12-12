# Counterfactual uplift gating around the frozen recovery response (exploratory)

Each robot trains calibrated L2-logistic counterfactual outcome models $\hat{P}(\text{fall}|x, \text{act})$ and $\hat{P}(\text{fall}|x, \text{carry\_on})$ (5-fold out-of-fold Platt scaling) on 160 paired episodes (`380000` / `381000`), benchmarks against a capture-point-inspired stability index $\|v_{xy}\| + \sqrt{gh_0}\|g_{xy}\|$ and Ridge uplift, and evaluates on the 256-episode [sensor-factorial](sensor-factorial.md) `both` episodes under the calibrated `gyro` alarm.
Those episodes are not untouched: the sensor study and the [fused-monitor](fused-monitor.md) study had already reported on them. The gate's training seeds are disjoint from them.

Result: null. Cross-validation chose to always act on both robots, so no gate improved on plain gyro-triggered recovery, and ranking the episodes the response hurts was weak on G1 and worse than chance on H1 (holdout harm AUROC G1 0.66, H1 0.35; 0.5 is chance).

| Robot | Carry on | Always act (gyro) | Capture-point gate | T-learner ($\tau=0$) | CV uplift gate | Oracle (carry/gyro) | Oracle (3-option) | Gate acted / 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G1 | 114/256 | 32/256 | 32/256 | 32/256 | 32/256 | 30/256 | 25/256 | 255 |
| H1 | 173/256 | 78/256 | 78/256 | 78/256 | 78/256 | 72/256 | 60/256 | 256 |

## Probability calibration & harm discrimination

| Robot | OOF Brier (carry / act) | Holdout Brier (carry / act) | Harm AUROC (holdout) | Selected $\tau$ | Quiet false interventions / falls |
|---|---|---|---|---:|---|
| G1 | 0.228 / 0.103 | 0.220 / 0.099 | 0.658 | always | 0/40 / 0 |
| H1 | 0.191 / 0.207 | 0.194 / 0.207 | 0.350 | always | 0/40 / 0 |

## Speed-transfer choice-sensitive benchmark (`0.8 m/s` G1, 108 dev pushes)

Calibrated 4-action outcome models (`carry_on`, `quick`, `stiff`, `quicker`) trained on 100 alarmed dev pushes (`400000`–`403031`; CV falls: `quicker` 7, raw argmin 7, fallback to `quicker`: True). Quiet walks (`64` runs): `0` alarms.

| Cohort | Runs (choice-sensitive) | Carry on | `quicker` | Binary uplift | Raw 4-action argmin | CV-gated selector | 4-action oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pilot holdout (`410000`) | 96 (43) | 41 | 12 | 12 | 12 | 12 | 6 |
| Audit holdout (`420000`) | 96 (46) | 43 | 14 | 14 | 14 | 14 | 10 |

Reproduce: `git checkout archive-v1`, then `python -m robot.uplift_gate`. The simulation code is kept at that tag, not on `main`.
