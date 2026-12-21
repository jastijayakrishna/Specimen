# Hidden fragility: a 32-second walking self-check (a simulation prototype)

**A humanoid with a worn or miscalibrated leg joint can walk normally and still fall far more often when pushed.** In simulation, most such faults (59–86% of dangerous motor and friction faults, 57–68% of dangerous encoder offsets) never show in quiet walking. In simulation, 32 s of a robot's own quiet walking, compared with a library of simulated faults, tells it that it has become fragile without a single fall, and usually which fault it is. This is a fault-atlas baseline for one robot model, not yet a product.

Everything here is simulation (MuJoCo, Unitree H1 and G1, their own LSTM walkers, realistic sensor noise and estimated contact). Every number comes from a test written down before it ran ([notes](notes.md)). Numbers are after the 2026-12-21 threshold fix: a danger exactly at the 10-point line now counts.

## The problem: danger the owner cannot see

Per robot, 216 random one-joint leg faults: a motor weaker by up to 70%, or friction up to twice the joint's normal torque. Each fault got 160 pushes of the same strength and 24 quiet walks of 10 s ([Stage ST](notes.md#stage-st-results-resultsstethoscopejson-fresh-seeds-read-once)).

| | H1 | G1 |
|---|---|---|
| Faults that raise push falls by ≥ 10 points (p < 0.05) | 66 | 93 |
| …of which never fell once in 24 quiet walks | **39 (59%)** | **80 (86%)** |

A robot that walks fine is not a robot that is fine. The usual checks, a walk test and fall logs, miss most dangerous faults.

## The check

1. **Readings.** The robot walks quietly for 32 s. Each second it records only what it already has:
   - how far the velocity its legs feel is from the command;
   - each leg joint's mean gap between target and measured angle, unsigned and signed.

   That is 21 numbers (H1) or 25 (G1). No extra sensors, no push, no fall.
2. **Scaling.** The readings are scaled by a healthy robot's.
3. **Look-up.** The robot finds the 5 most similar faults in a library of simulated faults, each push-tested in simulation, and reads off their mean increase in push falls.
4. **Flag.** If that increase is above 5 points, the robot is flagged for a push test or service.

Nothing is trained or tuned on the robot, and nothing is fitted: the method is a 5-nearest-neighbour look-up.

## Evidence

| Test (pre-registered) | Robot | Ranks danger (Spearman, hidden faults) | Hidden dangerous faults found | Healthy robots flagged | Harmless faults flagged |
|---|---|---|---|---|---|
| Stage ST's faults, held out ([ST-L](notes.md#stage-st-l-results-resultsfault-libraryjson-g1-read-once)) | G1 | 0.82 [0.76, 0.86] | 75 of 80 (94%) | 0% | 16% |
| **Fresh faults** ([ST-F](notes.md#stage-st-f-results-resultsfresh-faultsjson-fresh-faults-read-once)) | H1 | 0.62 [0.51, 0.71] | **16 of 16** | **0%** | 22% |
| | G1 | 0.77 [0.70, 0.81] | **54 of 60 (90%)** | **0%** | 28% |
| Encoder calibration offsets, ±0.2 rad, held out ([CO](notes.md#stage-co-results-resultscalibrationjson-fresh-seeds-read-once)) | H1 | 0.83 [0.75, 0.87] | 48 of 50 (96%) | 0% | 19% |
| | G1 | 0.73 [0.64, 0.81] | 20 of 24 (83%) | 0% | 9% |
| One 720-fault library of all three kinds: fresh single faults of any kind ([MX](notes.md#stage-mx-results-resultsmixed-faultsjson-fresh-faults-read-once)) | H1 | 0.63 [0.50, 0.73] | **13 of 17 (76%): failed** | 0% | 18% |
| | G1 | 0.66 [0.53, 0.76] | 29 of 32 (91%) | 0% | 17% |
| The same, two faults at once (none in the library) | H1 | **0.54 [0.29, 0.72]: failed** | **12 of 17 (71%): failed** | 0% | 18% |
| | G1 | 0.67 [0.46, 0.81] | 20 of 23 (87%) | 0% | 29% |
| Synthetic doubles added to the library, fresh doubles ([MP](notes.md#stage-mp-results-resultsfault-pairsjson-fresh-faults-read-once)) | H1 | 0.69 [0.56, 0.80] | **26 of 33 (79%): failed by one** | 0% | 22% |
| | G1 | 0.76 [0.65, 0.84] | 45 of 48 (94%) | 0% | 18% |

- **"Healthy robots flagged: 0%" holds only for robots built exactly to the model.** Every healthy test robot above has the model's exact masses, floor and flat ground; only its command and sensor noise differ. Healthy robots that differ from the model: see below.
- **Dangers above are measured against one healthy run.** Its luck shifts a whole stage by up to 7 points. Against the mean of 9 healthy runs ([Stage HB](notes.md#stage-hb-results-resultshealthy-baselinejson-read-once)), the hidden share is 50–64% (H1) and 71–84% (G1). The look-ups find 82–97% of hidden dangerous faults, with no healthy robot flagged (exploratory re-scoring).
- **Small counts.** Several pass-or-fail lines rest on 16–33 hidden dangerous faults. At 33, one standard error of an 80% share is about 2 faults, so 26 of 33 (failed) and 27 of 33 (would pass) are not different results. The H1 single faults of Stage MX passed at first (13 of 16) and fail after the threshold fix (13 of 17): one fault exactly at the 10-point line now counts as dangerous.

**More simulation makes it better** (exploratory, not pre-registered). The library is the lever: it improves steadily with size and has not saturated at 480 faults. Each library fault costs 160 simulated pushes and 24 quiet walks; 480 faults take about 1.5 hours on a laptop CPU.

| Library size | H1 found | G1 found |
|---|---|---|
| 60 | 35% | 71% |
| 240 | 77% | 90% |
| 479 | 90% | 92% |

## Healthy robots that differ from the model

120 healthy robots per model with one change no fault library holds: floor friction ±30%, a 1–3° slope, a 1–3 kg payload, every body's mass ±10%, or all four at once ([BV](notes.md#stage-bv-results-resultsbenignjson-read-once-h1-then-g1), [BM](notes.md#stage-bm-results-resultsbenign-massesjson-fresh-seeds-read-once), [BL](notes.md#stage-bl-results-resultsbenign-libraryjson-fresh-seeds-read-once-h1-then-g1)).

| | H1 | G1 |
|---|---|---|
| Safe changed robots flagged, fault library only (BV) | **0%** | **18%: failed.** A 2–3 kg load reads as weak ankles |
| Same, 24 distinct mass-varied robots (BM) | 0 of 20 | 1 of 21 |
| Known-harmless changes added to the library, fresh robots (BL) | 1% (4% re-scored, HB) | 1% |
| Fresh faults still found with them (BL, re-scored with HB) | 9 of 11 | 30 of 34 |

- **Floor, slope and mass changes are not mistaken for faults.** A payload is, on the G1, until the library holds payloads too. The library must hold the robot's normal operating changes, not only its faults.
- **Some danger is invisible to the check.** A slippery floor (friction × 0.72–0.75, +11 points) looked healthy. So did 7 robots whose masses differed by at most ±10% yet fell up to 21 points more often, and Stage BV's one shared H1 mass draw (+10 points). Neither is a joint fault, and quiet walking does not show either.
- **Comparing with the robot's own first walk did not help** in simulation (BM). On hardware it is still needed to remove the model-to-robot offset.
- **Left-right asymmetry is not a usable alarm yet.** With its line set on 25 reference windows, it flagged up to 38% of nominal G1 robots.

## What it could be used for, if it survives hardware

- **It needs no falls and no hardware time.** Every label comes from simulation; the robot only walks.
- **It runs anywhere the robot walks:** at boot, between tasks, after a repair or a firmware update.
- **It catches what the owner cannot see,** and ranks robots by how much danger they are in. A fleet operator can pull the riskiest robots first.
- **It says which fault it is.** A physics-style signature match named the exact joint and fault kind in 76% (H1) and 85% (G1) of fresh faults, against 45% for "the joint that deviates most".

## What it is not (brutally)

- **Simulation only.** Nothing has run on a real robot. Whether simulated fault signatures match real wear is the first open question. On hardware, the scaling would come from the real robot's own healthy walks.
- **Only the fault kinds simulated:** motor strength, friction and encoder offset. No backlash, heat, cable or sensor dropout. A fault kind missing from the library is recognised poorly. Encoder offsets looked up in a torque-and-friction library ranked at only 0.33–0.35, against 0.73–0.83 once offsets were in it. A joint kind never faulted in the library: 0.15–0.57.
- **Two faults at once are harder.** On the H1 the look-up named only the more visible fault and missed the other's danger. Adding synthetic doubles (sums of single faults, no extra simulation) to the library improved fresh doubles ([Stage MP](notes.md#stage-mp-results-resultsfault-pairsjson-fresh-faults-read-once)). On the H1, Spearman rose 0.58 → 0.69 and found 22 → 26 of 33; on the G1, 0.70 → 0.76 and 39 → 45 of 48. It still missed its 80% bar on the H1 by one fault, and both robots' small single-fault sets missed it too (8 of 11, 11 of 14). Most misses sit just under the flag line.
- **About 1 in 4–6 harmless faults is flagged too.** The flag means "push-test this robot", not "it will fall".
- **One push strength (1.25)**, for the walker without any recovery.
- **A chassis-specific atlas, not cross-joint learning.** Stage ST-L did not solve Stage ST's failure on joints never seen damaged (−0.45 on the H1). It side-stepped it by putting every joint's faults in the library, which a robot's maker can do for its own model.
- **The danger ranking is good, not perfect.** Δ from 160 pushes agrees with itself (split halves) to about 0.92–0.94; the look-up reaches 0.62–0.82.

## Is it new?

The parts are known:
- fault detection and isolation for legged robots: e.g. arXiv 2604.03397, 2606.25965, TOLEBI 2602.05596;
- joint-health-aware RL: 2610.41348;
- humanoid joint-offset calibration: 2609.02306, which shows offsets hurt balance;
- fall prediction.

What this adds is narrower: a systematic measurement of hidden fragility (faults invisible in nominal walking that degrade push recovery) across learned H1 and G1 walkers, and a test of how far quiet walking predicts it. In our search we did not find that measurement, but fault detection and actuator-degradation work in legged robots is large, and a closer prior study may exist. The clinical parallel is falls in older adults, where quiet gait measures miss the risk that perturbation tests reveal.

## Next steps

1. **A fresh test with averaged healthy baselines**, the library holding faults and harmless changes together.
2. **Hardware.** Record healthy quiet walks on a real H1 or G1, then add a known fault: a weight on the shank, a damping setting, or an encoder offset written in software. Compare each walk with that robot's own first healthy walks, not with the simulator's healthy walk. Check that the 32 s look-up moves as in simulation.
3. **A one-sidedness check.** Left-right asymmetry, fitted on healthy walks only, found 94–100% of hidden dangerous faults with no library (exploratory), but it also flags most harmless one-sided faults. It suits unseen fault kinds, as a first alarm before the look-up.
4. **A bigger library.** Add more fault kinds, two-fault combinations and more push strengths. It is only compute.
