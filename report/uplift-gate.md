# Counterfactual uplift gating around the frozen recovery response

Each robot trains a Ridge uplift model $\hat{u}(x) = \hat{P}(\text{upright}|x, \text{act}) - \hat{P}(\text{upright}|x, \text{carry\_on})$ on 160 disjoint paired episodes (`380000` / `381000`), selects its decision threshold via 5-fold cross-validation, and evaluates once on the untouched 256-episode [sensor-factorial](sensor-factorial.md) `both` holdout under the calibrated `gyro` alarm.

| Robot | Carry on | Always act (gyro) | Uplift gate | Hindsight oracle | Gate acted / 256 | Gate vs always act (rescued / harmed, p) | Selected $\tau$ |
|---|---:|---:|---:|---:|---:|---|---:|
| G1 | 114/256 | 32/256 | 32/256 | 30/256 | 255 | 0 / 0 (p=1) | always |
| H1 | 173/256 | 78/256 | 78/256 | 72/256 | 256 | 0 / 0 (p=1) | always |

## Quiet walks (40 untouched episodes per robot)

| Robot | Interventions fired | Quiet falls caused | Mean tracking cost when acting (m/s) |
|---|---:|---:|---:|
| G1 | 0 / 40 | 0 | 0.0000 |
| H1 | 0 / 40 | 0 | 0.0000 |

Reproduce: `python -m robot.uplift_gate`.
