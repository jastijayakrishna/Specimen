# Is this robot still safe? Predicting a humanoid's hidden fall risk from its own quiet walking

**Jaya Krishna J** · independent research · simulation study (MuJoCo and PhysX, Unitree H1 and G1) · December 2026

## Abstract

A legged robot with a worn or damaged joint can walk normally and still fall far more often when it is pushed. We measure this *hidden fragility* on two humanoids (Unitree H1 and G1) running their manufacturer's learned walking policies, unchanged, in simulation. Across hundreds of single-joint faults, 59% (H1) and 86% (G1) of the faults that make a robot significantly more likely to fall under a push never cause a fall in 24 quiet walks. A walk test does not reveal them. Comparing a robot's walking with a library of simulated faults predicts its danger well when the library already holds that kind of damage (Spearman 0.85 and 0.80), but poorly when it does not (0.39 and 0.24). We borrow a practice from bridge engineering instead: estimate the robot's physical changes from what it senses during 40 s of quiet walking, build a simulated *twin* with exactly those changes, and push the twin rather than the robot. With no fault library, the twin ranks danger at 0.83 (H1) and 0.87 (G1), against a label reliability of about 0.92, finds 28 of 33 and 40 of 40 dangerous robots, and flags none of 24 healthy ones; about half the robots it flags meet the strict danger rule, and nearly all the rest are damaged robots with a smaller rise in risk. On robots with faults and no payload it ranks at 0.71 and 0.80, and how many robots it flags depends partly on the sensor noise of the push test. Where push-tested damaged robots of the same kinds exist, a linear model on the same estimated changes ranks better on the H1 (0.91) and as well on the G1 (0.86); without them it ranks clearly worse than the twin (0.60 and 0.16). Built on a model whose masses are off by up to 10% and whose floor grip is wrong, the twin ranks danger at 0.83 and 0.87. With wrong joint dynamics, contact stiffness and solver as well, it still finds 91% and 98% of the dangerous robots and ranks at 0.81 and 0.78, but it misjudges safe robots: on the G1 it orders them poorly, and on the H1 it flags 15% of the safe robots on a different floor or slope, beyond the 10% we allowed. In the hardest test the robots run in a different physics engine (PhysX), each with its own masses, motors, encoder zeros and floor, and some with damage the twin cannot represent. The twin still ranks danger at 0.81 and 0.73, and an "I don't know" answer holds back 88% and 92% of the dangerous robots with unrepresentable damage; but healthy robots then differ so much in fall risk that 10 of 28 dangerous H1s pass, and most harmless G1s with unfamiliar damage are held back. Every stage's protocol and verdicts were fixed before its new simulations ran (the linear model was added afterwards), and every result, including the failures, is recorded with the code that rebuilds it. Finally, simulated robots whose joints wear out over a working life read the lost strength and added friction from the same quiet walking and correct their motor commands for it: at the end of the design life they fall on 26% and 24% of pushes instead of 61% on both walkers, at wear rates that are chosen, not measured (Section 9). All numbers but the last are from reruns after an audit found and fixed three code errors (Section 8, [erratum](../ERRATUM.md)).

## 1. The problem: danger that a walk test cannot see

Humanoids are starting to work near people. When one has been dropped, repaired, or simply used for months, its owner needs to know whether it is still safe. The usual checks are a walk test and the fall log. Both ask whether the robot falls *now*; neither asks how close it is to falling when something unexpected happens.

We gave each simulated robot one random leg fault (a motor up to 70% weaker, or friction up to twice the joint's normal torque) and measured two things: whether it fell in 24 quiet walks, and how much more often it fell than a healthy robot under 160 identical pushes ([Stage ST](notes.md#stage-st-results-resultsstethoscopejson-fresh-seeds-read-once)).

| 216 faults per robot | H1 | G1 |
|---|---|---|
| Faults that raise push falls by at least 10 points (p < 0.05) | 66 | 93 |
| ...of which never fell in 24 quiet walks | **39 (59%)** | **80 (86%)** |

Most dangerous faults pass a walk test. That does not mean walking carries no trace of them: every dangerous robot scored in Section 5 has a larger estimated change than any of the 24 healthy ones (33 of 33 and 40 of 40). What is hidden is not that something changed but how dangerous it is. Over this set of faults and four others, the share is 50–64% (H1) and 71–84% (G1) when the healthy reference is averaged over 9 noise streams ([Stage HB](notes.md#stage-hb-results-resultshealthy-baselinejson-read-once)). Some of the danger is pure luck. At this push strength, with no response, 34% (H1) and 23% (G1) of pushes on a healthy walker are coin flips: replayed 20 times from the moment its fall alarm fires, changing only the sensor noise, it falls on 10–90% of the replays ([Stage CF](notes.md#stage-cf-results-resultscoin-flipjson-fresh-seeds-read-once)). So danger is a property of a robot's *fall rate*, not of any single push, and we measure it over 160 pushes.

## 2. A library of past faults is not enough

A natural first answer is to compare the robot's quiet walking with a library of simulated faults whose danger is known. Each second of walking gives 21 (H1) or 25 (G1) numbers the robot already has: the error between commanded and felt velocity, and each leg joint's mean gap between target and measured angle. A 5-nearest-neighbour look-up over the first 32 s, in a library of 1,632 simulated robots, reads off the danger of the most similar ones ([report](hidden-fragility.md)).

It works when the library holds the right kind of damage, and fails when it does not. Left without the test robot's kind of change, its ranking of danger falls from 0.85 to 0.39 (H1) and from 0.80 to 0.24 (G1) (Section 5). Real robots break in ways no library anticipated, and a library must be rebuilt for every robot model. The question this study asks is whether danger can be predicted *without* a library of failures.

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
4. **Push.** The twin takes 160 pushes (a 200 ms force at the pelvis at a random time and direction, of 1.25 m/s of impulse per kg of the *unloaded* robot: the same force whatever it carries). Its danger is its fall rate minus a healthy robot's on the same pushes. A twin whose danger is above 5 points flags its robot for a check.

The twin needs no examples of failures. Any combination of weaker motors, stiffer joints and extra load, in any size, is covered by the same three parameters.

## 4. Experimental setup

- **Robots.** Unitree H1 (10 leg joints) and G1 (12) with their LSTM walking policies from `unitree_rl_gym`, trained by Unitree in Isaac Gym and run here in MuJoCo, unchanged.
- **Test robots.** 240 per walker: 24 healthy; 48 with one weaker motor (30–100% strength); 48 with one stiffer joint (friction up to twice its quiet torque); 24 carrying a 1–3 kg payload; 48 with two faults at once (each a weaker motor or a stiffer joint); 24 with a payload and a fault; 12 on a floor with 0.7–1.3 times the grip; 12 on a 1–3° slope. Each fault's joint and size are drawn at random. The robots scored are those that never fell in 24 quiet walks and are not healthy: 194 (H1) and 202 (G1), of which 33 and 40 are dangerous. Four robots (H1 3, G1 1) gave no estimate, because all four of their identification walks fell too early; each also fell in the 24 quiet walks, so none is scored. The 24 healthy robots are one model on different walks.
- **Danger.** A robot's 160 push outcomes minus the healthy robot's fall chance on the same pushes (averaged over 9 sensor-noise streams; 47% on the H1 and 46% on the G1). Dangerous: at least 10 points more falls with a sign-flip p < 0.05. The robot and its twin are pushed with different random pushes, so they share no luck.
- **Label reliability.** Danger measured from 160 pushes is itself noisy. Over 500 random splits of each robot's pushes into two halves, the Spearman between the halves' danger, stepped up to 160 pushes (Spearman-Brown), has median 0.92 (0.90–0.94, H1) and 0.92 (0.89–0.94, G1). This estimates how well the labels agree with themselves; it is not a bound. A perfect twin, itself measured with 160 pushes, would score about there; a prediction with no push noise could reach about its square root, 0.96.
- **Baselines.** The 32 s look-up of Section 2, with the robot's kind of change in its library (*seen*) or removed from it (*unseen*). Added after the results were read, and so exploratory: rankings from the same estimated changes with no push of a twin ([`twin_baselines.py`](../robot/twin_baselines.py)).
- **Pre-registration.** The protocol, the verdicts and the expected outcome of every stage were committed before any of its new simulations ran. The twin stages reuse Stage SN2's robots, quiet walks and fits, whose results had been read; what was fixed in advance is the twin, its pushes and the verdicts ([notes](notes.md#stage-tw-each-robots-own-twin-identified-from-its-quiet-walking-and-pushed-in-simulation-twinpy-fixed-before-any-stage-tw-seed-was-run)). Results were read once.

## 5. Results

![How well each method ranks the danger of robots that walk normally](safety.png)

*Each dot is how well a method orders robots from most to least dangerous (Spearman, 95% intervals), on robots that never fell while walking. The dashed line is how well two halves of the danger labels agree with each other.*

| | H1 | G1 |
|---|---|---|
| **Twin:** ranks danger (Spearman) | **0.83** | **0.87** |
| Look-up, kind seen | 0.85 | 0.80 |
| Look-up, kind unseen | 0.39 | 0.24 |
| Label reliability (random split halves) | 0.92 | 0.92 |
| Twin minus unseen look-up, 95% interval | +0.45 (+0.32, +0.58) | +0.63 (+0.47, +0.79) |
| Twin minus seen look-up, 95% interval | −0.01 (−0.08, +0.05) | +0.07 (+0.01, +0.14) |
| Dangerous robots found: twin / look-up seen / unseen | 85% / 85% / 18% | 100% / 90% / 45% |
| ...by the twin, with 95% intervals | 28 of 33 (68–95%) | 40 of 40 (91–100%) |
| Healthy robots flagged by the twin | 0 of 24 (0–14%) | 0 of 24 (0–14%) |
| Safe changed robots (payload, floor, slope) flagged | 2 of 48 (1–14%) | 2 of 48 (1–14%) |
| Flagged robots that are dangerous (precision) | 28 of 51, 55% (40–69%) | 40 of 77, 52% (40–63%) |
| Dangerous robots missed | 5 | 0 |
| Ranking on two faults at once and fault plus payload | 0.93 | 0.90 |

All four pre-registered verdicts were met on both robots ([results](notes.md#stage-tw2-results-resultstwin2json-read-once-2026-12-21); before the audit's fixes: [Stage TW](notes.md#stage-tw-results-read-once-2026-12-20)). Without any example of a failure, the twin ranks danger as well as a library that holds the right kind of damage (better, on the G1).

A flag is a request for a push test, not a verdict. Of the robots flagged that fall short of the strict danger rule, 91% (H1) and 86% (G1) do fall more often than a healthy robot (median +7.4 and +5.9 points), so they are mostly damaged robots just under the rule rather than healthy ones. And 160 twin pushes do not decide every robot: calling a robot flagged or cleared only when the 95% interval of its twin's danger lies wholly above or below the line, the H1 twin flags 21, clears 3 and leaves 9 of its 33 dangerous robots undecided (G1: 34, 0, 6), and leaves 69 of the other 161 undecided (G1: 95 of 162). More twin pushes on undecided robots are cheap, since they are simulated.

**One set of sensor noise moves the flags.** All twins are pushed with one stream of sensor noise, while the healthy fall rate they are compared with is a mean over nine. On that one stream a healthy robot itself falls 3.3 points more (G1) and 2.4 points less (H1) than its mean. On the same noise, the twins of 24 new healthy robots fall −0.2 points (−3.3 to 2.6; G1) and 2.5 points (−0.7 to 5.8; H1) more often than the healthy robot, so neither shows a clear bias. The ranking does not depend on this shift, but the flags do. With the luck taken off (exploratory), the G1's twin finds 38 of the 40 dangerous robots and 67% of its flags are dangerous, not 52%; the H1's finds 29 of 33 with 50%, not 55%.

**Payload makes the ranking look better.** Every robot gets the same push force, so a payload makes a robot steadier, and the twin sees that. Without the robots that carry one (exploratory), leaving 122 H1s and 130 G1s with faults alone:

| Spearman with danger, faults only (95% interval) | H1 | G1 |
|---|---|---|
| Twin | 0.71 (0.57–0.82) | 0.80 (0.73–0.85) |
| Look-up, kind seen / unseen | 0.80 / 0.05 | 0.73 / 0.12 |
| Linear model, trained on other robots' pushes | 0.88 | 0.79 |
| Linear model, no training robot sharing a kind of change | 0.28 | −0.04 |

So on the H1, methods that have seen the same kind of fault rank faults better than the twin does. Those that have not still rank far worse, on both robots.

**Does pushing the twin earn its cost?** The estimated changes alone, read by simpler rules (exploratory, [notes](notes.md#baselines-for-the-twin-twin_baselinespy-exploratory-2026-12-22)):

| Spearman with danger | H1 | G1 |
|---|---|---|
| Twin | 0.83 | 0.87 |
| Total size of the estimated changes | 0.55 | 0.35 |
| Linear model, trained on other robots' pushes (10-fold) | **0.91** | 0.86 |
| Linear model, no training robot sharing a kind of change | 0.60 | 0.16 |
| ...at the best of 36 settings, chosen on these same robots | 0.64 | 0.41 |
| Linear model, trained on twins only | 0.81 | 0.87 |
| Mean of the twin and that last model | 0.85 | **0.91** |

The model without the robot's kind of change was first given as 0.16 and −0.09, because a scaling fault of ours made it worse than it is ([erratum](../ERRATUM.md)). The twin still beats it, by 0.23 (0.13–0.34) on the H1 and 0.71 (0.57–0.84) on the G1, and beats its best setting by 0.20 (0.11–0.30) and 0.46 (0.34–0.59).

Three things follow. How much is wrong does not say how dangerous it is, so some model of danger is needed. Given push-tested damaged robots of the same kinds, a linear model beats the twin on the H1 (by 0.08, 95% interval 0.02–0.14) and flags 4 of the 5 dangerous robots the twin misses, at the price of 33 other robots flagged against 23. And the twin is the way to get such a model when no damaged robot has been pushed: its simulated pushes train a linear model about as good as the twins themselves.

By kind of change (twin, Spearman and share of dangerous robots found):

| Kind | H1 | G1 |
|---|---|---|
| Weaker motor | 0.91, 8 of 8 | 0.90, 17 of 17 |
| Stiffer joint | **0.38, 7 of 12** | 0.79, 6 of 6 |
| Two faults at once | 0.84, 12 of 12 | 0.84, 16 of 16 |
| Fault plus payload | 0.86, 1 of 1 | 0.77, 1 of 1 |

## 6. Robustness: the twin's model is wrong

A maker never has the robot's exact model. Stage TM gives the whole pipeline a wrong one: every body's mass and inertia scaled by a random 0.9–1.1, and the floor's grip taken as 0.8 of the true value. The same quiet walks are identified with this model, the same 6 healthy robots calibrate it, the twins are built and pushed on it, and their danger is read against this model's own healthy robot.

| | H1 | G1 |
|---|---|---|
| Twin, wrong model (Spearman) | 0.83 | 0.87 |
| Twin, exact model | 0.83 | 0.87 |
| Wrong minus exact, 95% interval | −0.00 (−0.04, +0.03) | +0.00 (−0.03, +0.04) |
| Wrong minus unseen look-up, 95% interval | +0.45 (+0.32, +0.58) | +0.63 (+0.48, +0.79) |
| Dangerous found | 91% | 100% |
| Healthy flagged | 0% | 0% |

All three pre-registered verdicts were met ([results](notes.md#stages-tm2-and-tp2-results-resultstwin-mismatch2json-resultstwin-physics2json-read-once-2026-12-21)). The model error barely reaches the ranking because it cancels twice. Calibrating on healthy robots that were identified with the same wrong model removes its shared offset from the fits: strengths moved by 0.004 on average, frictions by 0.05 N m (H1; G1 0.03). And the danger is a difference from the same model's healthy robot, whose fall chance moved by 5 (H1) and 7 (G1) points, as the twins' did. The healthy robots are not free of this: with the wrong physics of the next paragraph in the identification alone, 17% (H1) and 13% (G1) of them were flagged; on equal sensor noise it is 25% and 0% (rough counts), so only the H1 shows it. Every robot whose flag changed sits within 0.04 of the flag line on both models, which is the twin's own 160-push noise.

**Wrong physics as well (Stage TP).** A simulator also gets the joints' reflected inertia and damping, the contact stiffness and the solver wrong. Stage TP adds those errors to Stage TM's model: leg armature ×3, leg damping 1.0 N m s/rad (true 0.001), contact time constant 0.005 s (true 0.02), the implicit-fast integrator and the elliptic friction cone. This was the harshest of three screened levels under which the healthy walker still walks; it moves the healthy fall chance by −6 (H1) and +16 (G1) points. The robot's own walks stay in the true physics.

| | H1 | G1 |
|---|---|---|
| Twin, wrong physics (Spearman) | 0.81 | 0.78 |
| Wrong physics minus exact, 95% interval | −0.03 (−0.08, +0.03) | **−0.09 (−0.15, −0.03)** |
| Wrong physics minus unseen look-up | +0.42 (+0.29, +0.56) | +0.54 (+0.37, +0.71) |
| Dangerous found; healthy, safe changed flagged | 91%; 4%, **15%** | 98%; 0%, 0% |

The first verdict (beat the unseen look-up) was met on both robots; the ranking verdict (within 0.10 of the exact twin) was missed on the G1, and the flag verdict was missed on the H1 ([results](notes.md#stages-tm2-and-tp2-results-resultstwin-mismatch2json-resultstwin-physics2json-read-once-2026-12-21)). Both misses are about safe robots, and two further runs, each with only one of the two models wrong, separate the causes ([results](notes.md#stages-tx-fit-and-tx-sim-results-resultstwin-physics-fitjson-resultstwin-physics-simjson-read-once-2026-12-22)). On the G1 the simulation carries the loss (ranking 0.74 with only the simulator wrong, 0.85 with only the identification wrong). Among the faulted G1 robots the ranking held (0.85 → 0.81). Among its 48 safe changed robots it fell (0.88 → 0.32), because on the true G1 a payload makes the robot steadier and under the wrong physics the twin no longer shows it. On the H1, the wrong physics reads robots on a different floor or slope +0.035 too dangerous on average, and 7 of these 24 robots crossed the 0.05 line, none of them dangerous. The exact twin's +0.004 was partly luck: on equal sensor noise (exploratory, next paragraph) it reads +0.027 and the wrong physics +0.036. The identification carries more of the bias than the simulator (+0.052 with only it wrong, +0.015 with only the simulator wrong): wrong dynamics spread the fits, and since a twin keeps only the positive part of each estimated change, a wider spread around zero becomes simulated damage. Dangerous robots are still found. Ordering safe robots needs the simulator's dynamics to be right; clearing them needs the identification's spread to be calibrated out. Stage TC does that with healthy robots only: it subtracts the mean danger of the twins of 24 new healthy robots (+3.7 points on the H1 with wrong physics). The flag rule is then met on both robots, with 4% (H1) and 2% (G1) of safe changed robots flagged and 85% and 100% of dangerous ones found ([results](notes.md#stage-tc-results-resultstwin-calibratejson-read-once-2026-12-22)). It is a repair tested on the robots that motivated it.

**The G1's clean flags under wrong physics were partly luck** (found 2026-12-25, exploratory). On the noise its twins were pushed with, the wrong model's healthy G1 falls 5.9 points less often than its mean, which hid a bias. On the same noise, the twins of healthy robots fall 5.1 points (1.8 to 8.7) more often than the healthy robot, and on the H1 3.8 (0.4 to 7.3). Without that luck the uncalibrated G1 twin would have flagged 7 of 24 healthy and 13 of 48 safe changed robots, not 0. These counts are rough: the healthy twins sit almost on the flag line, and other draws of the pushes give 4–79% of the healthy ones. So with a wrong simulator the calibration on healthy robots is advisable on both walkers. It removes the bias and the luck together, so its results above stand.

**Another engine, a varied fleet and unknown damage (Stage XF).** The tests above still share an engine, a single healthy robot and a list of possible damage. Stage XF removes all three. The "real" robots run in PhysX; the identification and the twins stay in MuJoCo. Every robot is its own unit: masses ±10%, motors ±5%, encoder zeros ±0.01 rad, a little friction in every joint, floor grip ±20%. Beside weak motors and stiff joints, some have damage the twin has no parameter for: large encoder offsets, bent links, gear play, delay. Two limits are set on 40 healthy units alone, each turning away about 5% of new ones: one on the twin's danger (*flagged*), one on how unlike its twin the robot walks (*unsure*). The rest are *cleared*. The two limits together can turn away up to about 10%, and the 5% is not guaranteed, because the same 40 units also set the zero of every estimate. That reuse makes their spread 1 part in 40 too small. Widening both limits by as much clears 2 more harmless H1s and 1 more G1 and changes no verdict (exploratory). The real check is new healthy units: 45 of 47 were cleared (95% interval 85–99%).

| | H1 | G1 |
|---|---|---|
| Twin, damage it can represent (Spearman) | 0.81 (0.67–0.90) | 0.73 (0.59–0.83) |
| Twin, damage it cannot represent | 0.55 (0.37–0.71) | 0.35 (0.14–0.53) |
| Dangerous robots not cleared, damage it can represent | **18 of 28 (64%)** | 20 of 23 (87%) |
| Dangerous robots not cleared, damage it cannot represent | 15 of 17 (88%) | 12 of 13 (92%) |
| Healthy units cleared | 24 of 24 | 21 of 23 |
| Harmless damaged robots cleared, can / cannot represent | 81% / 45% | 74% / **14%** |

Of five pre-registered verdicts, each needing both walkers, three were met (the ranking, the unrepresentable damage and the healthy units) and two missed, in bold ([results](notes.md#stage-xf-results-resultsfleetjson-read-once-2026-12-22)). So the ranking does not depend on a shared simulator, though it is weaker on the G1 than in Section 5 (0.87). The H1 miss has two causes (exploratory). Healthy units already differ in fall risk, so the line that clears 95% of them lies at +12 points, while danger starts at +10; and the twin reads the dangerous H1s 7 points too low on average. A line at +10 would still clear 7 of the 10. The difference between healthy units is itself readable: among the 24 healthy H1s the twin ranks the true fall risk at 0.82 (exploratory; G1 0.43). The G1 miss is one of meaning: the *unsure* answer measures how unfamiliar a robot is, not how dangerous.

## 7. Where it fails, and why

- **Heavy friction in H1's knees and ankles.** All five dangerous robots the H1 twin missed have a stiff knee or ankle (danger +13 to +19 points; twin −7 to +3). The estimate puts the friction on the right joint every time but reads 48–55 N m as 10–16. Throwaway checks show why: past about 20 N m the estimate stops rising, at every smoothing width tried (σ = 1–5 steps), and the joint's tracking lag stays flat from 30 to 60 N m while the danger climbs from 0 to +15 points. With perfect, unsmoothed sensors the estimate still rises (32–47 N m at 50–60). So quiet walking with realistic sensors does not give the *size* of a large friction, and a twin built from the size it reads is too healthy. It does give the joint, and that is enough to rank most of these robots: the linear model of Section 5, which has learned that friction there is dangerous, flags 4 of the 5. A fix that needs no damaged robot was tried and mostly failed ([Stage TF](notes.md#stage-tf-results-resultstwin-fixjson-read-once-2026-12-22)): twins of known friction show which frictions a reading cannot tell apart, and the worst of them is pushed too. It raised the H1's found share from 85% to 97% on the original robots, but found only 18 of 28 dangerous robots (64%) in a fresh set with stiff knees and ankles.
- **Weak or sticky.** On one joint, a weaker motor and extra friction look alike in quiet walking. The G1's three largest false alarms are robots whose sticky joint was read as partly weak too, which made the twin more fragile than the robot; most of its other false alarms sit just above the line, within the twin's own push-to-push noise.
- **Changes outside the twin's parameters.** A different floor or a slope is not one of the three estimated changes. With the right physics their twins read healthy; with wrong physics the H1's read slightly dangerous (Section 6). None of them was dangerous in this test, so a dangerous floor was never tested.
- **Luck.** A quarter to a third of pushes are coin flips at this strength, so danger is a rate, and from 160 pushes the labels agree with themselves only to about 0.92.

## 8. Limitations

- **No fall was tested on a real robot.** Real recordings are used only to test the reading of wear (Section 10), and the wear in them is added by calculation. In the main test the twin and the robot share an engine; Section 6 makes the twin's settings wrong and then moves the robots to PhysX, which is still a simulator. The spread between units there is chosen, not measured on real robots.
- **Three kinds of change.** Weaker motors, dry friction and payload. Section 9's wear is chosen, not measured. Encoder offsets, bent links, gear play and delay are not in the twin's parameters and are only partly caught (Section 6); heat, cable damage and sensor faults are untested.
- **One push strength (1.25)** and flat ground; one walking policy per robot.
- **The labels come from simulation** too. Whether simulated danger matches real danger is the open question that only hardware answers.
- **One draw of each error.** Stages TM and TP each test one random wrong model, and TP changes the identification model and the twin's simulator together. Stages TX-FIT and TX-SIM separate the two: the G1's ranking loss is the simulator's, the H1's false flags mostly the identification's (Section 6).
- **Three code errors, found by an audit after Stages TW, TM and TP first ran** ([notes](notes.md#audit-of-2026-12-21-three-code-errors-fixed-and-stages-tw2-tm2-tp2-tx-fit-and-tx-sim-fixed-before-any-of-their-pushes-ran), [erratum](../ERRATUM.md)). After a payload or mass change, MuJoCo's derived mass constants were not recomputed; the identification read one simulator-only quantity (the floating base's friction force), which a real robot does not sense; and a danger exactly at the 10-point line was compared in floating point and missed. The numbers above are from the corrected reruns (Stages TW2, TM2, TP2), pre-registered before any of their pushes ran: only the 45 loaded robots per walker push differently, and the twin's ranking moved by 0.01–0.02. One scored G1 robot had one of its four identification walks end early; without it the G1's Spearman is 0.87 and every dangerous robot is still found.

## 9. The robot corrects its own wear (Stage AG)

Knowing that a robot has become dangerous helps only if something can be done about it. Stage AG asks whether a robot can keep itself safe as it wears, with nobody checking it.

**Robots.** 24 per walker, each its own PhysX unit (Section 6). Every leg joint loses motor strength (mean 10% by the design life, at most 50%), gains friction (mean half its quiet torque, at most twice) and loosens (gear play, mean 0.005 rad), in proportion to age. Temperature shifts motors and friction afresh at every check and every round of pushes. No published wear rates of legged robots' joints were found, so these are chosen, and age is a share of life.

**Reading and correcting.** Friction pushes against the motion, while a weak motor falls short in proportion to its effort, so two numbers per joint follow by least squares from the torque each joint needed, the torque it asked for and its direction, always against the same robot when new. Each check takes 40 s of ordinary walking and starts from the last reading. The robot then feeds forward 0.7 of the added friction and divides its command by what is left of the motor, never beyond the motor's original current limit. The push-recovery reflex of the earlier study works on top in every arm.

![Falls per 100 pushes over a robot's life](ageing.png)

| Falls per 100 pushes at 0 / 0.5 / 1 / 1.5 design lives | G1 | H1 |
|---|---|---|
| No correction | 14 / 30 / 61 / 88 | 22 / 21 / 61 / 82 |
| The fleet's average reading, the same for every robot | 14 / 22 / 37 / 55 | 22 / 24 / 34 / 59 |
| **Its own reading** | **14 / 18 / 26 / 37** | **22 / 20 / 24 / 33** |
| Its true wear (motor strength and friction) | 14 / 20 / 32 / 43 | 22 / 19 / 21 / 30 |
| Wear's extra falls removed by its own reading (95% interval over robots and pushes) | 71% (59–82%) | 89% (76–111%) |
| Its own reading against the fleet's, points | −10.9 (−16.0 to −5.8) | −13.5 (−19.6 to −7.4) |

All seven verdicts were met on both walkers ([results](notes.md#stage-ag-results-resultsageingjson-ag1ag6-and-ag7-each-read-once-2026-12-22-all-seven-verdicts-met)). The seventh was added after the first six were read. All robots shared the same 48 pushes, and the registered intervals left the luck of those pushes out; the intervals above include it. With them six verdicts still hold, and one does not on the H1: its own reading could be up to 5.4 points worse than its true wear, where 5 were allowed. The robots over-read their weakness, because some friction is taken for it, so they also corrected harder than the first "same for everyone" rival; that is why the G1's own reading beats its true wear. The rival in the table has the same strength joint by joint, and it still loses: what helps is each robot knowing which of its joints have worn.

**Without the reflex** the correction does the same job: robots with no push-recovery reflex go from 50 falls per 100 pushes when new to 63 (G1) and from 46 to 58 (H1) at 1.5 design lives if they correct their own wear, against 96 and 92 if they do not (78% of wear's falls removed on both).

**Is the reading needed at all?** Stage AR gave the same worn robots, on the same pushes, what a control engineer would try first, each at its best setting in practice ([results](notes.md#stage-ar-results-resultsageing-rivalsjson-read-once-2026-12-23-all-three-verdicts-met-on-both-walkers)):

| Wear's falls removed (95% interval over robots and pushes) | G1 | H1 |
|---|---|---|
| Every joint 1.5 times stiffer | 45% (32–57%) | 38% (19–55%) |
| An integral term on each joint's gap to its target | 11% (3–19%) | −22% (−48 to −10%) |
| Another robot's reading | 30% (18–42%) | 25% (6–42%) |
| **Its own reading** | **71% (59–82%)** | **89% (76–111%)** |

Stiffness is a serious rival once a robot is worn, but it takes a new G1 from 14 to 31 falls per 100 pushes. The integral term fails because a learned walker leaves a gap between target and angle on purpose: that gap is how it makes torque, and the term works against it. All three fall more than the robot's own reading, with intervals clear of zero on both walkers.

**Why not train one controller on worn robots?** That is what a robot company would do. Stage WR trains Unitree's whole G1 network further with PPO on 216,000 practice robots, each worn in its own way and pushed as in the test, then gives it Stage AG's robots and pushes ([results](notes.md#stage-wr-results-g1-resultsretrainedjson-read-once-2026-12-24-all-three-verdicts-met)).

![Falls over a G1's life under Unitree's controller, one trained on worn robots, one correcting its own wear, and both together](trained.png)

| Falls per 100 pushes, G1, at 0 / 0.5 / 1 / 1.5 design lives | |
|---|---|
| Unitree's walker, no correction | 14 / 30 / 61 / 88 |
| Trained further on worn robots | 5 / 12 / 37 / 77 |
| Unitree's walker, its own reading | 14 / 18 / 26 / 37 |
| **Trained, with its own reading** | **4 / 11 / 14 / 23** |

All three verdicts were met: training helps worn robots (−17.4 points, −20.9 to −14.2), the reading helps more over the three worn ages (−15.0 against the trained walker, −21.5 to −8.5), and it still helps the trained walker (−26.0, −32.1 to −20.1). But the reading does not win at every age: on new robots and at half of the design life the trained walker falls less, by 9.0 and 6.3 points. Training teaches a robot to catch itself; it does not tell the robot which joints have gone weak, or give them their torque back. The trained walker was trained in MuJoCo, without gear play. Tested there it loses to the reading as well, but mostly at 1.5 design lives: at the design life itself the difference there is not clear (−6.4 points, −13.9 to 1.2). The training is one run with about a tenth of the steps in Unitree's own recipe, and it was still improving when it stopped, so a longer one would be a stronger rival.

**Do healthy arms help?** Every robot above has its arms welded on, because Unitree's controller drives only the legs. Stage AM frees the G1's arms, which do not wear, on 32 new robots ([results](notes.md#stage-am-results-resultsarmsjson-read-once-2026-12-24-three-of-four-verdicts-met-am4-missed)):

| Falls per 100 pushes | New | Worn | Worn, legs corrected |
|---|---|---|---|
| Arms still | 25 | 60 | 33 |
| Both arms straight out for 1.5 s | 19 | 57 | 28 |
| Arms moved by a network trained on healthy robots | 16 | 55 | 27 |
| ... trained further on worn robots | 16 | 52 | 26 |

Arms help in every state but cannot stand in for the legs: the best arms alone remove 23% of wear's falls (16–32%), correcting the legs 76% (66–86%), and both together up to 95% (87–104%). One verdict was missed: once the legs are corrected, the network trained on healthy robots is not clearly better than simply putting both arms out (−1.0 points, −2.7 to 0.5).

**How much more wear is that?** Robots that correct themselves carry 2.4 times (G1, 2.0–3.1) and 2.3 times (H1, 2.1–2.8) the wear before they fall as often as those that do not (exploratory, from the same trials).

**Limits.** The twin that decides after each reading whether a robot may stay in service is weak on the G1: 13 of the 37 times it keeps one, that robot falls at least 10 points more often than a new G1 (H1: 3 of 43). These robots are close to the line, and a stricter line does not separate them better. Worn motors run hotter (1.8 and 1.6 times a new robot's heat at the design life), though as a whole robot less than without the correction. The heat moves to the worn joints, though: at half the design life 27% (G1) and 64% (H1) of joints run hotter with the correction than without, the worst by 1.8 times. Nothing breaks suddenly.

### Six ways to wear out (Stages AH and AH2)

The rates of wear above are chosen, and each robot's wear is drawn independently: if all robots wore out the same joints, a fleet's average would do better. Stage AH tries six kinds, all made of lost strength, constant friction and gear play, none of friction that grows with load or speed, on 16 fresh robots each, every robot with its own pushes.

![Falls at the end of the design life in six kinds of wear: a robot's own correction beats the fleet's average, which beats none, in all of them](worlds.png)

A robot's own reading falls less than no correction and less than the fleet's average in all twelve cells ([results](notes.md#stage-ah-results-resultsageing-worldsjson-read-once-2026-12-23-ah2-and-ah3-met-ah1-and-ah4-missed)). Two verdicts were missed:

- **One bad joint, G1: 49% of wear's falls removed, where half was needed.** The reading is right: in all 32 robots it names the bad joint at the first check (seen in the data, not a verdict set beforehand). The miss comes from the ankles: 8 of the 16 G1s drew a bad ankle, where 26% was removed, against 72% at hips and knees. With half its strength and that much friction, an ankle's motor soon reaches its limit. No H1 drew a bad ankle, so its 78% is not a fair comparison.
- **Heat.** If a joint wears faster the hotter its motor runs, the correction can feed on itself. On average joints wore 0.19 (G1) and 0.14 (H1) design lives more with it than without, and one G1 knee got 54.

Stage AH2 tried to stop that runaway on 32 fresh robots per walker, by never asking a motor for more than twice its torque. It cost nothing in falls (+1.2 and −1.0 points) and did not work: a robot's most worn joint still got 0.55 (G1, 0.26 to 0.93) and 0.26 (H1, −0.05 to 0.60) design lives more than without a correction, where the upper end had to be 0.5. Three of its four verdicts were missed on at least one walker ([results](notes.md#stage-ah2-results-resultsageing-cappedjson-read-once-2026-12-23-only-hc2-met-on-both-walkers-the-runaway-is-not-fixed)). Robots told their exact wear ran away as well, so the reading is not to blame: where heat wears joints, keeping a worn joint at work wears it faster. It is a trade between falls now and wear later, and such a joint should be replaced. Such joints can be seen coming: at half of the design life the readings rank the joints that will end with more than two design lives of wear at an area under the curve of 0.92 and 0.93, and simply watching each motor's heat does it at 0.98, partly because heat drives wear in this world (exploratory).

## 10. Reading wear from a real robot's signals (Stages RG, RG2 and RG3)

Everything so far is simulated. Public recordings of three real G1s ([Open-IO/humanoid-g1-odometry](https://huggingface.co/datasets/Open-IO/humanoid-g1-odometry), CC BY 4.0, from Qiu et al., arXiv 2610.25988) hold what the reader needs: joint angles, speeds, motor-torque estimates and the pelvis IMU. They hold no known wear and no falls, so two things can be tested: how much wear the reader sees where there should be none, minutes after its first reading, and whether it finds wear that is added to the recording by calculation (the torque the motors would have been asked for, had they made the same motion with worn joints). Two robots were for practice; the third is the test.

![Wear added to a real G1's signals against what the reader finds: close to the diagonal for friction, noisier for lost strength](real-g1.png)

| Test robot, 43 checks of 40 s | As first registered | Repaired |
|---|---|---|
| False loss / friction at hips and knees, nothing added | 0.25 / 0.37 | 0.09 / 0.10 |
| False friction at the ankles | 2.06 | 0.11 |
| Added friction read back, correlation: hips and knees / ankles | 0.81 / 0.03 | 0.96 / 0.90 |
| Added loss read back, correlation: hips and knees | 0.41 | 0.73 |
| Wear's falls removed when simulated G1s correct from these readings | 20% (0–37%) | 49% (39–61%) |

**It failed first.** All four verdicts of Stage RG were missed. The robot's very first recording has its torques and motion 35 ms out of step, and the first reading is kept for life. The repairs are to refuse a recording that is out of step by more than 20 ms, and to read the ankles only while their foot is in the air, where nothing else pushes on it. They were fixed before their results were read, but after this robot had been seen, so they are repairs and not a fresh test.

**Still missed:** the correction was to remove at least half of wear's falls at the lower end of the interval. It removes about half, so the line is missed, twice. Simulated sensors reach 71% on the same robots and pushes. More walking would help: with 5 minutes instead of 40 s the false wear at hips and knees halves, and then stays, because what is left is the model's error (exploratory). A robot must also be its own reference: started from another robot's first reading, the false loss is three to four times larger.

## 11. Related work


Fault detection and isolation for legged robots and joint-health-aware control are active areas (e.g. arXiv 2604.03397, 2606.25965, 2602.05596, 2610.41348), and identifying actuator and system parameters from data is now common (e.g. arXiv 2612.10060 on robot arms, 2612.25700 on humanoids). Model updating from ambient vibration and load rating of the updated model is standard practice for bridges. Fail-safe behaviour of humanoids is recognised as an open gap (arXiv 2608.02809), and humanoid safety standards (ISO 25785-1) are still drafts. Closest to this work, RAPT (arXiv 2602.01515) detects and diagnoses departures from nominal behaviour on a deployed humanoid, and Mungai, Prabhakaran and Grizzle (arXiv 2506.01141) predict an individual fall about a second ahead on Digit; neither asks how likely a robot that walks normally is to fall later. Friction and motor inertia have been identified on real legged robots, Digit (arXiv 2408.08830) and a B1 with an arm (arXiv 2602.16358), to improve control rather than to judge safety. **Adapting to wear is not new.** ShadowMimic (arXiv 2612.29589) identifies actuator changes from a G1's own logs and retrains its motion tracker for them, and URA (arXiv 2612.29055) improves trackers on a healthy and a heavily used G1 from minutes of its experience. Both update a network for each robot and are judged by tracking or completed motions. Here the network stays as it is, each joint gets two numbers, and the measure is falls under pushes over a simulated working life, against a fleet-wide correction.

What the study of hidden danger adds is narrower: a measurement of how often damage that raises fall risk passes a walk test, and a test of whether a twin identified from that walking can rank the hidden risk without any library of failures.

## 12. Reproducing the results

Every stage's results cited above are rebuilt from saved trials by `pytest tests/test_rebuild.py`, and CI checks this on every push. That includes the shares of hidden danger in Section 1. Not rebuilt are numbers called throwaway or practice, and some of the diagnoses marked exploratory; and not every number in the text is compared with the results automatically. The simulations themselves are rerun with `python -m robot.twin` and `python -m robot.twin_mismatch --stage tm2` (about 2–5 hours each on a laptop CPU), but each reads the runs of earlier stages from `data/`, which is not in the repository; [reproduce.md](reproduce.md) gives the order. The lab notebook, [notes.md](notes.md), holds every stage's pre-registration, result and diagnosis in the order they were run, failures included.
