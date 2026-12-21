# Five walks with an unknown payload

G1 corrected its posture within five unpushed walks without receiving the payload mass. On 208 new pushes the learned gains cut falls from 82 to 17. A single fixed 25% increase also produced 17 falls. These trials support fast posture adaptation. They leave the added value of calibration for preventing falls unresolved.

## Paired outcomes after five walks

| Load | Learned gain | Original falls | Fixed falls | Learned falls | Saved / caused vs original | Saved / caused vs fixed |
|---|---:|---:|---:|---:|---:|---:|
| 6 kg | 1.160 | 17/104 | 9/104 | 8/104 | 12 / 3 | 6 / 5 |
| 14 kg | 1.442 | 65/104 | 8/104 | 9/104 | 56 / 0 | 4 / 5 |

The gain at 6 kg settled after the first update. At 14 kg it rose to 1.390 after one walk and 1.442 after three. Both loads met the rule against original gains. The paired p-values versus original were 0.0352 and 2.78e-17 respectively, before any correction for multiple comparisons. Both comparisons against fixed gave p = 1. The fixed and learned methods disagreed on 20 pushes, with ten wins each.

None of the three methods fell or triggered an alarm on the 32 quiet walks. At 6 kg mean velocity error was 0.098, 0.088 and 0.093 m/s for original, fixed and learned gains respectively. At 14 kg it was 0.234, 0.122 and 0.107 m/s. On the disturbed walks the fixed method triggered before the push three times at 6 kg. Those episodes count in the results.

## Failure investigation

The learned controller fell on 10 of the 55 pushes within 45 degrees of world -Y, compared with 7 of the other 153. This is an exploratory association. Each of the 17 failures had a gyro alarm after onset. Six pushes defeated all three gain settings.

Every learned failure reproduced at the same alarm and fall tick. From each alarm state I replayed carrying on, capping recovery stiffness at the original absolute 1.5 multiplier, and keeping the trained gain with a normal gait clock during recovery. At least one alternative rescued eight of the 17 cases. Nine defeated all alternatives. Selecting cases because the original fell hides the cost of changing actions, so I used 64 additional pushes (32 per load) for a separate check. [Failure ledger](../../results/payload-failures.json) · [Fresh checks](../../results/payload-confirm.json)

On the 64 fresh cases the learned response fell 9 times. Capping stiffness fell 8 times (3 saves, 2 harms), changing the clock fell 13 times (2 saves, 6 harms), and carrying on fell 21 times (1 save, 13 harms). A one-case improvement with two new harms gives too little evidence to adopt a universal cap. Both candidate changes remain diagnostic only.

## What the learner sees

A G1 walking straight at 0.8 m/s receives noisy knee angles. During each two-second practice walk it averages both knees over the final 50 controller ticks. It compares that reading to a reference from five unloaded walks. Excessive knee bend increases the next walk's proportional and damping gains together. The original walking network and the gyro alarm threshold stay frozen.

The update adds 0.9 times the signed angle error in radians to the previous multiplier, then clamps it to 1–1.5 and rounds to three decimals. Changes within 0.035 radians are ignored. I chose this feedback rule after a one-seed development screen at 0, 4, 8, 12 and 16 kg showed that knee flexion increased with load and decreased with gain. The learner receives only the previous gain, measured flexion and reference. It learns a compensation setting. It never receives a mass estimate, force label, reward from a test push or alternative branch outcome.

## Experiment

A point mass is added at the centre of mass of the simulated pelvis. This changes translational inertia and weight without adding a rotational moment about that centre. MuJoCo recomputes the model constants after each load change. The unloaded model weighs 32.11 kg. The evaluator knows the mass and uses the loaded total to normalize each 200 ms push to 1.25 m/s impulse per unit mass. For a given seed all three methods experience the same force, onset, direction and sensor noise sequence. The gains apply from the start of walking, so body states at the alarm can differ.

Five unpushed practice walks per load precede evaluation. Each load has its own 104 fresh pushes and 16 quiet walks scored over ten seconds. Every method uses the existing quicker response on the first gyro alarm, estimated foot contact and full simulation noise. The original uses gain 1, the fixed baseline uses 1.25 and the learner starts at 1 and retains its fifth update. The usual recovery stiffness multiplier of 1.5 applies on top of each setting.

The frozen engineering rule requires at least five fewer falls per 100 versus the original, zero quiet falls and no more than 0.05 m/s extra mean tracking error versus the original on surviving quiet walks. Paired tests use the exact two-sided binomial test on discordant cases. These are exploratory comparisons. There is one trained gain per load in the push experiment.

## Calibration repeatability

Eight additional sequences per condition each used five practice walks followed by a separate paired measurement. Mean absolute knee-angle error on those new walks fell from 0.2055 to 0.0106 radians at 6 kg and from 0.4682 to 0.0139 at 14 kg. All 16 loaded pairs improved. At zero load all eight sequences retained 1.0. The repeats measure posture only. [Repeated measurements](../../results/payload-repeat.json)

## Reproduction

This study's simulation code is kept at git tag `archive-v1`, not on `main`: run `git checkout archive-v1` before the commands below. Its results and this page stay on `main`.

From the checkout root with the [simulator assets](../reproduce.md) installed, run the following commands.

```sh
python -m robot.payload --workers 3
python -m report.check_payload --repeat
python -m report.check_payload --replay-failures --confirm
python -m pytest -o addopts= tests/test_payload.py -q
```

The first command checkpoints in `data/humanoid/validation/blind-payload/`. Compare its `result.json` with the [archived trials](../../results/payload.json). The audit reads the archive and verifies the decision history, timing, seed coverage and summary. Running the audit without flags skips the simulator.
