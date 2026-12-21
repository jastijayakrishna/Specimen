# Is this robot still safe? Predicting a humanoid's hidden fall risk from its own quiet walking

**Jaya Krishna J** · independent research · simulation study (MuJoCo, Unitree H1 and G1) · December 2026

## Abstract

A legged robot with a worn or damaged joint can walk normally and still fall far more often when it is pushed. We measure this *hidden fragility* on two humanoids (Unitree H1 and G1) running their manufacturer's learned walking policies, unchanged, in simulation. Across hundreds of single-joint faults, 57% (H1) and 86% (G1) of the faults that make a robot significantly more likely to fall under a push never cause a fall in 24 quiet walks. A walk test does not reveal them. Comparing a robot's walking with a library of simulated faults predicts its danger well when the library already holds that kind of damage (Spearman 0.86 and 0.80), but poorly when it does not (0.38 and 0.24). We borrow a practice from bridge engineering instead: estimate the robot's physical changes from what it senses during 40 s of quiet walking, build a simulated *twin* with exactly those changes, and push the twin rather than the robot. With no fault library, the twin ranks danger at 0.85 (H1) and 0.89 (G1), close to the 0.93 and 0.92 that the measurement noise allows, finds 85% and 100% of the dangerous robots, and flags no healthy robot. Built on a model whose masses are off by up to 10% and whose floor grip is wrong, the twin ranks danger at 0.84 and 0.89. With wrong joint dynamics, contact stiffness and solver as well, it still flags 88% and 100% of the dangerous robots with at most 4% false alarms, but its ranking falls to 0.81 and 0.76, on the G1 by more than the 0.10 we allowed. All experiments were pre-registered and every result, including the failures, is recorded with the code that rebuilds it.

## 1. The problem: danger that a walk test cannot see

Humanoids are starting to work near people. When one has been dropped, repaired, or simply used for months, its owner needs to know whether it is still safe. The usual checks are a walk test and the fall log. Both ask whether the robot falls *now*; neither asks how close it is to falling when something unexpected happens.

We gave each simulated robot one random leg fault (a motor up to 70% weaker, or friction up to twice the joint's normal torque) and measured two things: whether it fell in 24 quiet walks, and how much more often it fell than a healthy robot under 160 identical pushes ([Stage ST](notes.md#stage-st-results-resultsstethoscopejson-fresh-seeds-read-once)).

| 216 faults per robot | H1 | G1 |
|---|---|---|
| Faults that raise push falls by at least 10 points (p < 0.05) | 63 | 93 |
| ...of which never fell in 24 quiet walks | **36 (57%)** | **80 (86%)** |

Most dangerous faults are invisible in normal walking. The share stays at 50–64% (H1) and 71–84% (G1) when the healthy reference is averaged over 9 noise streams ([Stage HB](notes.md#stage-hb-results-resultshealthy-baselinejson-read-once)). Some of the danger is pure luck: at this push strength 14% (H1) and 18% (G1) of single pushes fall on some noise draws and not on others ([Stage CF](notes.md#stage-cf-results-resultscoin-flipjson-fresh-seeds-read-once)). So danger is a property of a robot's *fall rate*, not of any single push, and we measure it over 160 pushes.

## 2. A library of past faults is not enough

A natural first answer is to compare the robot's quiet walking with a library of simulated faults whose danger is known. Each second of walking gives 21 (H1) or 25 (G1) numbers the robot already has: the error between commanded and felt velocity, and each leg joint's mean gap between target and measured angle. A 5-nearest-neighbour look-up over the first 32 s, in a library of 1,632 simulated robots, reads off the danger of the most similar ones ([report](hidden-fragility.md)).

It works when the library holds the right kind of damage, and fails when it does not. Left without the test robot's kind of change, its ranking of danger falls from 0.86 to 0.38 (H1) and from 0.80 to 0.24 (G1) (Section 5). Real robots break in ways no library anticipated, and a library must be rebuilt for every robot model. The question this study asks is whether danger can be predicted *without* a library of failures.

## 3. Method: push the twin, not the robot

Bridge engineers face the same problem. A bridge's load rating cannot be measured by loading it until it fails. Instead, they update a finite-element model from the bridge's everyday vibration and load-rate the model. We do the same for a walking robot.

```mermaid
flowchart LR
    A[Robot walks quietly<br>4 x 10 s] --> B[Estimate its physical changes<br>from what it senses]
    B --> C[Build a simulated twin<br>with exactly those changes]
    C --> D[Push the twin 160 times<br>in simulation]
    D --> E[Danger = twin's falls<br>minus a healthy robot's]
```

1. **Walk.** The robot walks quietly four times for 10 s. It records its joint angles and speeds, its IMU and its own motor commands, with realistic encoder and IMU noise (0.001 rad, 0.02 rad/s, 0.02 rad/s gyro, 0.05 m/s² accelerometer), smoothed by a 10 ms Gaussian.
2. **Estimate.** Inverse dynamics with the robot's nominal model gives the torque each joint *should* have needed. The difference from what the motor delivered is explained, by a linear program, as three kinds of physical change: each joint's loss of motor strength λ, each joint's extra dry friction c (N m), and a payload on the pelvis (kg). The estimate is corrected by the mean estimate of six known-healthy robots, as a maker would calibrate on new units ([Stage SN2](notes.md#stage-sn2-stage-sn-with-every-fixable-failure-fixed-identify_sensed2py-fixed-before-any-stage-sn2-seed-was-run)).
3. **Build.** The twin is the nominal model with exactly those changes. Nothing is fitted to danger and nothing is thresholded.
4. **Push.** The twin takes 160 pushes (a 200 ms force at the pelvis, 1.25 m/s of impulse per kg, at a random time and direction). Its danger is its fall rate minus a healthy robot's on the same pushes. A twin whose danger is above 5 points flags its robot for a check.

The twin needs no examples of failures. Any combination of weaker motors, stiffer joints and extra load, in any size, is covered by the same three parameters.

## 4. Experimental setup

- **Robots.** Unitree H1 (10 leg joints) and G1 (12) with their LSTM walking policies from `unitree_rl_gym`, trained by Unitree in Isaac Gym and run here in MuJoCo, unchanged.
- **Test robots.** 240 per walker: 24 healthy; 48 with one weaker motor (30–100% strength); 48 with one stiffer joint (friction up to twice its quiet torque); 24 carrying a 1–3 kg payload; 48 with two faults at once (each a weaker motor or a stiffer joint); 24 with a payload and a fault; 12 on a floor with 0.7–1.3 times the grip; 12 on a 1–3° slope. Each fault's joint and size are drawn at random. The robots scored are those that never fell in 24 quiet walks and are not healthy: 193 (H1) and 202 (G1), of which 34 and 40 are dangerous.
- **Danger.** A robot's 160 push outcomes minus the healthy robot's fall chance on the same pushes (averaged over 9 sensor-noise streams). Dangerous: at least 10 points more falls with a sign-flip p < 0.05. The robot and its twin are pushed with different random pushes, so they share no luck.
- **Best possible ranking.** Danger measured from 160 pushes is itself noisy. Ranking robots by the danger read from their even pushes against their odd pushes, stepped up to 160 pushes, gives the highest Spearman any method could reach: 0.93 (H1) and 0.92 (G1).
- **Baselines.** The 32 s look-up of Section 2, with the robot's kind of change in its library (*seen*) or removed from it (*unseen*).
- **Pre-registration.** The protocol, the verdicts and the expected outcome of every stage were committed before any of its test seeds was run ([notes](notes.md#stage-tw-each-robots-own-twin-identified-from-its-quiet-walking-and-pushed-in-simulation-twinpy-fixed-before-any-stage-tw-seed-was-run)). Results were read once.

## 5. Results

| | H1 | G1 |
|---|---|---|
| **Twin:** ranks danger (Spearman) | **0.85** | **0.89** |
| Look-up, kind seen | 0.86 | 0.80 |
| Look-up, kind unseen | 0.38 | 0.24 |
| Best possible (label noise) | 0.93 | 0.92 |
| Twin minus unseen look-up, 95% interval | +0.47 (+0.34, +0.60) | +0.65 (+0.49, +0.81) |
| Twin minus seen look-up, 95% interval | −0.01 (−0.08, +0.05) | +0.09 (+0.03, +0.16) |
| Dangerous robots found: twin / look-up seen / unseen | 85% / 85% / 18% | 100% / 90% / 45% |
| Healthy robots flagged by the twin | 0% | 0% |
| Safe changed robots (payload, floor, slope) flagged | 0% | 4% |
| Ranking on two faults at once and fault plus payload | 0.95 | 0.91 |

All four pre-registered verdicts were met on both robots ([results](notes.md#stage-tw-results-read-once-2026-12-20)). Without any example of a failure, the twin ranks danger as well as a library that holds the right kind of damage (better, on the G1), and close to what the measurement noise allows.

By kind of change (twin, Spearman and share of dangerous robots found):

| Kind | H1 | G1 |
|---|---|---|
| Weaker motor | 0.87, 8 of 8 | 0.93, 17 of 17 |
| Stiffer joint | **0.38, 7 of 12** | 0.82, 6 of 6 |
| Two faults at once | 0.86, 12 of 12 | 0.87, 16 of 16 |
| Fault plus payload | 0.92, 2 of 2 | 0.86, 1 of 1 |

## 6. Robustness: the twin's model is wrong

A maker never has the robot's exact model. Stage TM gives the whole pipeline a wrong one: every body's mass and inertia scaled by a random 0.9–1.1, and the floor's grip taken as 0.8 of the true value. The same quiet walks are identified with this model, the same 6 healthy robots calibrate it, the twins are built and pushed on it, and their danger is read against this model's own healthy robot.

| | H1 | G1 |
|---|---|---|
| Twin, wrong model (Spearman) | 0.84 | 0.89 |
| Twin, exact model | 0.85 | 0.89 |
| Wrong minus exact, 95% interval | −0.01 (−0.04, +0.02) | −0.00 (−0.04, +0.03) |
| Wrong minus unseen look-up, 95% interval | +0.46 (+0.33, +0.60) | +0.65 (+0.49, +0.80) |
| Dangerous found | 88% | 97.5% |
| Healthy flagged | 4% (1 of 24) | 0% |

All three pre-registered verdicts were met ([results](notes.md#stage-tm-results-resultstwin-mismatchjson-read-once-2026-12-21)). The model error barely reaches the ranking because it cancels twice. Calibrating on healthy robots that were identified with the same wrong model removes its shared offset from the fits: strengths moved by 0.004 on average, frictions by 0.05 N m. And the danger is a difference from the same model's healthy robot, whose fall chance moved by 6 points, as the twins' did. Every robot whose flag changed sits within 0.04 of the flag line on both models, which is the twin's own 160-push noise.

**Wrong physics as well (Stage TP).** A simulator also gets the joints' reflected inertia and damping, the contact stiffness and the solver wrong. Stage TP adds those errors to Stage TM's model: leg armature ×3, leg damping 1.0 N m s/rad (true 0.001), contact time constant 0.005 s (true 0.02), the implicit-fast integrator and the elliptic friction cone. This was the harshest of three screened levels under which the healthy walker still walks; it moves the healthy fall chance by −5 (H1) and +15 (G1) points. The robot's own walks stay in the true physics.

| | H1 | G1 |
|---|---|---|
| Twin, wrong physics (Spearman) | 0.81 | 0.76 |
| Wrong physics minus exact, 95% interval | −0.04 (−0.09, +0.01) | **−0.13 (−0.19, −0.07)** |
| Wrong physics minus unseen look-up | +0.43 (+0.30, +0.57) | +0.52 (+0.35, +0.70) |
| Dangerous found; healthy, safe changed flagged | 88%; 4%, 4% | 100%; 0%, 0% |

Two of three verdicts were met on both robots; the third (within 0.10 of the exact twin) was met on the H1 and missed on the G1 ([results](notes.md#stage-tp-results-resultstwin-physicsjson-read-once-2026-12-21)). The diagnosis is specific. The fits barely moved (strength 0.02, friction 0.3 N m), so identification is not the cause; the twin's simulation is. Among the faulted G1 robots the ranking held (0.87 → 0.81). Among its 48 safe changed robots it collapsed (0.89 → 0.13), because on the true G1 a payload makes the robot steadier and under the wrong physics the twin no longer shows it. The flag decision survived: every dangerous robot found, no healthy or safe robot flagged. Ordering robots that are not dangerous needs the model's dynamics to be right.

## 7. Where it fails, and why

- **Heavy friction in H1's knees and ankles.** All five dangerous robots the H1 twin missed have a stiff knee or ankle (danger +13 to +19 points; twin −7 to +3). The estimate puts the friction on the right joint every time but reads 48–55 N m as 10–16. Throwaway checks show why: past about 20 N m the estimate stops rising, at every smoothing width tried (σ = 1–5 steps), and the joint's tracking lag stays flat from 30 to 60 N m while the danger climbs from 0 to +15 points. With perfect, unsmoothed sensors the estimate still rises (32–47 N m at 50–60). This is an information limit of quiet walking with realistic sensors, not a bug, and it says how much better the encoders would have to be.
- **Weak or sticky.** On one joint, a weaker motor and extra friction look alike in quiet walking. The G1's three largest false alarms are robots whose sticky joint was read as partly weak too, which made the twin more fragile than the robot; most of its other false alarms sit just above the line, within the twin's own push-to-push noise.
- **Changes outside the twin's parameters.** A different floor or a slope is not one of the three estimated changes. Their twins read healthy; none of them was dangerous in this test, so this was never tested hard.
- **Luck.** One push in six to seven is a coin flip at this strength, so danger is a rate. The twin cannot beat the label ceiling of 0.92–0.93.

## 8. Limitations

- **Simulation only.** No real robot was used. The twin and the robot are simulated by the same engine; Section 6 makes the twin's masses, floor grip, joint inertia and damping, contact stiffness and solver wrong, but not the engine itself.
- **Three kinds of change.** Weaker motors, dry friction and payload. Backlash, encoder offsets, heat, cable damage and sensor faults are not in the twin's parameters.
- **One push strength (1.25)** and flat ground; one walking policy per robot.
- **The labels come from simulation** too. Whether simulated danger matches real danger is the open question that only hardware answers.

## 9. Related work

Fault detection and isolation for legged robots and joint-health-aware control are active areas (e.g. arXiv 2604.03397, 2606.25965, 2602.05596, 2610.41348), and identifying actuator parameters of humanoids from data is now common (e.g. arXiv 2612.10060, 2612.25700). Model updating from ambient vibration and load rating of the updated model is standard practice for bridges. Fail-safe behaviour of legged robots is recognised as an open gap (arXiv 2608.02809), and humanoid safety standards (ISO 25785-1) are still drafts. What this study adds is narrower: a measurement of how often damage that raises fall risk is invisible in normal walking, and a test of whether a twin identified from that walking can rank the hidden risk without any library of failures.

## 10. Reproducing the results

Every number above is rebuilt from saved trials by `pytest tests/test_rebuild.py` and checked on every push by CI. The simulations themselves are rerun with `python -m robot.twin` and `python -m robot.twin_mismatch` (about 2–5 hours each on a laptop CPU). The lab notebook, [notes.md](notes.md), holds every stage's pre-registration, result and diagnosis in the order they were run, failures included.
