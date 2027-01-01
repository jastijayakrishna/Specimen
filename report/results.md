# All results

[Back to the overview](../README.md)

The numbers behind the README, with every limit that was found. A "life" is a design life: a chosen amount of wear, not a number of years. Results 1 and 8 and the first parts of 5, 6 and 7 use **ideal motors**, which give at once exactly the torque that is asked for. Results 2, 3 and 4 and the parts of 5, 6 and 7 about everyday life use realistic ones.

## Results

![Falls per 100 pushes over a robot's life: without correction they climb to 88 and 82, with each robot correcting its own wear to 37 and 33](ageing.png)

***Ideal motors, nothing to carry.** 24 robots of each model, each built slightly differently. Shaded: 95% intervals over robots and pushes. All of them also use a push-recovery reflex from [earlier work](../README.md#earlier-work-and-other-studies).*

1. **Correcting its own wear keeps a robot safer (ideal motors).** At the end of the design life, robots fall on 26% (G1) and 24% (H1) of hard pushes instead of 61%. Put another way, a robot that corrects itself carries 2.4 times (G1) or 2.3 times (H1) the wear before it falls as often as one that does not (worked out after the test).
2. **It still helps with more realistic motors.** On 48 new robots the motors were slow, had limits close to Unitree's own torque-speed lines, and rubbed with friction that sticks and grows with load; the correction got late, noisy joint speeds. At the end of the design life a robot that corrects itself falls on 41% (G1) and 39% (H1) of the pushes instead of 79% and 78%. Over the worn ages it loses 59% (48 to 74) and 60% (50 to 71) of the falls that wear adds. This uses a repaired correction, which counts the friction that its own torque causes and drives worn joints up to 15% harder; in practice runs the extra torque gave most of the gain. It beats the first version clearly only on the G1.
3. **It still helps in everyday life, and in simulation the reading got much better.** On 48 more robots with those motors I added a load of up to 3 kg (G1) or 8 kg (H1) that the robot is not told about, readings that are a quarter of a design life old, and pushes from soft to hard. At the end of the design life robots fall on 48% (G1) and 35% (H1) of the pushes instead of 82% and 88%; over the worn ages they lose 53% (44 to 64) and 55% (48 to 62) of the falls that wear adds. A new reader tells wear from a load and a stuck joint from a weak one: 0.6% and 0.3% of its joint readings are badly wrong, against 14% and 18% before. (Badly wrong: off by more than 0.2 in lost strength, or by more than 0.75 of the joint's quiet torque in friction.) **But the better reading does not mean fewer falls,** and two of the six goals were missed. On the G1 the old, wrong reader does better (39%), probably because its mistakes make the robot push its worn joints harder. On the H1 the two do equally well, and the new one falls 3 per 100 more often than a robot told its true wear.
4. **A stronger correction helps the G1.** Driving every joint harder by the average wear that the robot reads, on 48 more robots in the same everyday life: at the design life G1s fall on 32% of the pushes instead of 47% with the correction of result 3 and 82% without one. Over the worn ages it removes 77% (65 to 92) of the falls that wear adds. On the H1 a gain is not shown, and its hardest-working motor carries 1.26 times the load, just over my limit of 1.25. On both robots it falls less than a robot that is simply stiffer (by 9.8 and 12.0 per 100), but the stiffer robot is easier on its worst motor.
5. **A robot's own reading beats the average of all robots clearly with ideal motors, but in everyday life only a little, and only on the G1.** With ideal motors, giving all robots of an age the same average correction works clearly less well (by 10.9 and 13.5 falls per 100), because I let each one wear differently. This held in all six kinds of wear I tried, on both robots. With realistic motors, loads and older readings the gap shrinks to 5.4 on the G1 and 1.6 on the H1 with the stronger correction, and only the G1's is clear; with the correction of result 3 it is clear on neither. **I had set a clear gain on both robots as the goal, and missed it.** With the untold controller from the second part of result 7 it is not clear on the G1 either (2.9, −1.0 to 6.5; worked out after the test).
6. **Simpler fixes do worse.** With ideal motors, making every joint stiffer removes 45% (G1) and 38% (H1) of the falls that wear adds, and makes a new G1 fall more than twice as often. **In everyday life with realistic motors stiffness is a serious rival:** it does not clearly harm a new robot, and on the G1 the correction of result 3 does no better than it (2.2 falls per 100 more, −1.7 to 6.6). There only the stronger correction of result 4 beats it. On the H1 both do (worked out after the test). The textbook integral term removes 11% on the G1 and adds falls on the H1. Reading its own wear removes 71% and 89%.
7. **It beats a controller trained on worn robots once joints are really worn, and the two together are best.** This is the strongest rival I could build: Unitree's whole network trained further on 216,000 worn robots, each pushed as in the test. The trained controller is better on new and half-worn G1s. From the end of the design life on, reading the wear is better, and a trained controller that also reads its wear falls least. This is one training run, on the G1 only, and the split by age was worked out after the test. The rival was trained in MuJoCo, without gear play, and tested in PhysX. Tested in MuJoCo it also loses overall, but at the design life itself the difference is not clear there (−6.4 points, −13.9 to 1.2).

   **In everyday life with realistic motors, training with the correction on beats the correction alone.** On 24 more G1s, a controller trained on worn robots that correct themselves falls on 32% of the pushes at the design life, against 41% for Unitree's with the same correction. Without the correction the trained one falls on 80%, but it never practised that way, so this is not the best that training alone can do. **A second training from another random start gained as much:** on another 24 robots it falls 8.4 per 100 less often than Unitree's (5.8 to 11.0) over the worn ages, and the first one 8.5 (5.6 to 11.4). **New robots gain as much as worn ones,** so this training makes the G1 steadier in general; it is not shown to take away falls that wear adds (worked out after the test). The same training on unworn robots was [planned but never run](notes.md#stage-nw-does-it-matter-that-the-practice-robots-were-worn-unwornpy-fixed-2026-12-29-before-the-training-the-last-simulated-stage), so whether the practice robots had to be worn is not known. **Telling the controller which joints are worn did not help:** it fell as often as one that was told nothing (+0.6 falls per 100, −1.8 to 3.4), not clearly less than with the average of all robots (−1.9, −5.9 to 2.1), and as often when it was told the wrong leg. All three were goals, and all three were missed. The training hardly taught the network to use the reading, so this does not show that a reading is useless to a controller. I dropped the idea. The told controller was trained once, the untold one twice, on the G1 only.

![Falls over a G1's life. Trained on worn robots: 5 when new, 77 at the end. Correcting its own wear: 14 and 37. Both: 4 and 23](trained.png)

8. **It names the broken part.** When only one joint went bad, the robot picked out the right one in 32 of 32 cases, at its first check.
9. **The reading works on a real robot's signals.** On recordings of a real G1, friction added to the signals is read back at a correlation of 0.96 at the hips and knees and 0.90 at the ankles, though 15% too small and 27% too large. Added loss of strength is read back less well, at 0.73 at the hips and knees. The reader had been repaired after this robot was first seen.

   **The better reader of result 3 is not better on real signals.** Unchanged, it takes the maker's slightly wrong body model for a load of −8.5 kg that is not there, and half of its hip and knee readings are badly wrong. Repaired, so that this error cancels, it is still badly wrong more often than the simple first reader when wear and a load are added (12.7% against 8.3%). All three goals of that test were missed; part of the error came from sensor glitches, and without them the first reader is still ahead (6.2% against 9.0%; worked out after the test). It wins in one case: on a robot that carries a load but has no wear, it gives fewer false alarms (4.7% against 8.2%; worked out after the test). On a real robot, use the first reader ([Stage RL](notes.md#stage-rl-results-resultsreal-g1-loadsjson-registered-read-once-2026-12-29-all-three-goals-missed)).

![Wear added to a real G1's signals against what the robot reads](real-g1.png)

## The same layer under other people's controllers

The main result is in the [README](../README.md#the-same-layer-under-other-peoples-controllers). Two settings, the joint stiffness and how high a foot must be lifted to count as lifted, were chosen in practice under these same controllers, on other robots.

Falls of worn robots, 576 walks per number, 64 robot designs under each controller, with motors that answer late and gradually:

| Controller | No correction | Only stiffer (2 times) | One average for all robots, stiffer | Average for this wear and age, stiffer | Own reading only | **Own reading, stiffer** | True wear, told, stiffer |
|---|---|---|---|---|---|---|---|
| Amazon, first (G1) | 67 | 48 | 44 | 39 | 15 | **15** | 17 |
| Amazon, second (G1) | 67 | 35 | 21 | 25 | 6 | **11** | 9 |
| Unitree, newer (G1) | 122 | 52 | 38 | 36 | 14 | **12** | 10 |
| DeepMind (G1) | 435 | 75 | 100 | 91 | 155 | **38** | 22 |
| FALCON (G1) | 89 | 99 | 83 | 78 | 44 | **66** | 59 |
| OpenTrack (G1) | 154 | 34 | 31 | 30 | 38 | **19** | 16 |
| Amazon, first (T1) | 43 | 35 | 39 | 38 | 43 | **40** | 34 |
| Amazon, second (T1) | 45 | 41 | 35 | 38 | 32 | **36** | 35 |
| **All eight** | 1022 | 419 | 391 | 375 | 347 | **237** | 202 |

"Stiffer" is 1.5 times the stiffness for every correction, the rivals' too, with the controllers' own damping. "Only stiffer" has 2 times, which did best for it in practice.

- **Reading its own wear beats one average correction for every robot:** 278 falls against 445 in 6,144 walks, new robots included. When two joints are bad it also beats an average that is told the kind of wear and the robot's age (153 against 265).
- **New robots are not harmed:** 41 falls with it and 41 without.
- **It still works with later motors, but the joints tremble more.** With torque 4 ms late, on 16 of these robots, worn ones fell 93 times instead of 345 (155 with joints only 1.5 times as stiff), and new ones 22 times with it and 22 without. It gave nothing there under FALCON (16 against 16) and one T1 controller (12 against 12). In a small practice check new robots' joints shook up to twice as much with the extra stiffness, most on the T1. With joints 2 times as stiff new robots fell 127 times. With ideal motors it was 71 instead of 300.
- **The extra stiffness is not always worth it.** Without DeepMind's controller, reading alone did as well (192 falls against 199). Under FALCON it did better (44 against 66), perhaps because FALCON is trained against outside forces; that is not tested.
- **Where it does not win.** When every joint wears, it is only just better than the average told the kind and the age (84 falls against 110). Up to half a design life it is no better than that average: the gain comes later. Under DeepMind's controller lost strength was read badly, and robots fell in 81 of their 448 check walks.
- **What it costs:** the worn motors ran 32% hotter than with no correction, in walks without a push. It is protection until the joint is replaced, not a way to run a dying motor for good.
- **What is missing:** loose gears, loads, the motors' speed limit, friction that grows with load, and joint speeds that reach the correction late, which the everyday test of results 3 and 4 does have. The two kinds of wear are chosen, not measured. Each robot read itself at the very age it was tested, not months before.
- **This is the second test.** The first gave 70%, but its motors answered at once, one joint had a wrong torque limit, and it raised the damping too, which in practice, with torque 4 ms late, made even new robots shake and fall under two of the controllers. Its numbers are in the [notebook](notes.md).
- **Practice only, no goals set:** under a ninth controller, [GMT](https://github.com/zixuan417/humanoid-general-motion-tracking), which copies human motions, 24 worn G1s fell in 89 of 96 runs, 45 with the average correction and 29 with their own reading (6 when new). With two bad joints the gain was smaller: 75, 55 and 37 (5 when new).

The closest work is [ReTone](https://arxiv.org/abs/2612.38709), which already adapts five frozen controllers and was shown on real robots. It is trained separately for each controller and robot; this layer is not trained. The two have not been compared.

## What the layer does when its reading is wrong

A robot can read itself wrongly, for example when it carries something nobody told it about, or when the software gives each leg the other's readings. So the layer now checks itself. Each joint's correction is used only as far as the wear it reads explains what that joint feels now and did not feel when new. The stiffness stays. 32 new robot designs walked under the same eight controllers, in another physics engine than the one the reader's model uses. Falls in 3,072 walks per number, new robots included:

| | No correction | Only stiffer (1.5 times) | Own reading, stiffer | **The same, checking itself** |
|---|---|---|---|---|
| Right readings | 638 | 260 | 155 | **153** |
| 10 kg it is not told about | 1783 | 658 | 651 | **535** |
| Maker's model wrong by up to 20% | 638 | 260 | 179 | **164** |
| Torque 4 ms late | 820 | 349 | 226 | **224** |
| The legs' readings exchanged | 638 | 260 | 346 | **266** |

- **All seven goals, public before the test ran, were met** ([Stage SS](notes.md)). With right readings the check costs no extra falls that show: worn robots fell 77% less often with it and without it.
- **The check adds little, and only under two of the faults:** the load and the exchanged readings. Over all four it is 1.7 fewer falls per 100 walks (1.2 to 2.2). The stiffness does most of the work. Late torque hardly spoiled the reading, so there was little to catch.
- **It beats simply being careful, by little.** Always using half of the correction was first tested with too little stiffness, which was not fair. In a second test on 32 new designs, with three goals public before it ran and all met, the fair version fell 1,221 times and the check 1,106 in 15,360 walks: 0.7 fewer per 100 (0.3 to 1.2). Nearly half of that gain is under Unitree's controller ([Stage FH](notes.md)).
- **When the reading is wrong it keeps the joints calmer than the layer without it.** With the untold 10 kg, worn joints shook 2.0 times as much as with no correction, 4.5 times without the check, 3.0 times with half of the correction and 1.3 times with the stiffness alone. That is from the six controllers under which a worn robot could stay up without a correction. Against half, the check was calmer under four of the eight controllers only.
- **It is not the cooler choice.** With right readings worn motors ran 33% hotter than with no correction, 24% with half of it and 16% with the stiffness alone.
- **New robots with a fault fell slightly more often than with stiffness alone:** 101 falls against 86 in 3,072 walks (worked out after the test).
- **On the T1 the reading gave nothing over stiffness,** with right readings: 53 falls of worn robots with both.
- **Warning: a joint that hardly moves is trusted blindly,** because it gives the check nothing to judge. That was 3.0% of the readings of worn robots' joints, and wrong readings do get through this way (worked out after the test). If the sensors' names were mixed up before the reading, the check would not notice either.
- **This does not show that the layer is safe.** Four faults were tried, at one size each, one at a time, in simulation. A fault that looks just like wear would be trusted.

## What it cannot do yet, in full

- **No fall was tested on a real robot.** The real recordings contain no known wear and no falls, so I added wear to their signals by calculation.
- **Tested once on real damage, on a robot arm, and it mostly missed.** A simpler reader of the same kind followed an arm whose gearbox really failed. It named the right joint in 9 of 15 motions (12 were needed) and gave false alarms in 10 (at most 3 allowed). In motions of about a second some joints hardly move, and their friction cannot be read ([results](notes.md#stage-gb-results-resultsgearboxjson-read-once-2026-12-25-one-of-three-verdicts-met)).
- **Realistic motors take part of the benefit away.** With ideal motors, correcting removes 71% (G1) and 89% (H1) of the falls that wear adds; with realistic ones 59% and 60%. Which result uses which is said at the top of this page. In practice runs with all of it three times as harsh, only 6% and 12% of wear's falls could still be removed. Some of their numbers are measured, others assumed; no real motor was compared with them, and the repaired correction knows the shape of their friction, which no real joint will match exactly ([Stage RM](notes.md#stage-rm-results-resultsageing-motorsjson-read-once-2026-12-26-three-of-four-verdicts-met)).
- **Loads are simple here.** The new reader knows that a load is one mass fixed to the trunk; a shifting backpack or a box in swinging hands is not tested. And H1s near the end of their life, carrying up to 8 kg, fell in 28 of 96 walks without any push.
- **The first reader reads heavy friction too small.** A joint that is nearly stuck looks like one with a weak motor. The new reader of result 3 mostly cures this in simulation, but on real signals it is no better (result 9). With the first one, where wear had added 30 N m or more to an H1's knee (40 on average), the robot read 22 on average and took part of the rest for lost strength (worked out after the test).
- **A nearly stuck joint can hardly be read until it is helped.** The new reader needs regular checks **with the correction on**: a joint held by its own friction hardly moves, so it says little about itself. In a trial on seven robots (exploratory), one single check at the end of the design life, without any correction, missed about half or more of the friction of the most worn joint on five of them. On the two stiffest knees, regular checks without the correction still missed more than half. A user who only reads, and never corrects, should expect this.
- **Real signals are noisier.** Simulated robots correcting from real readings lose about half of wear's falls (49%), against 71% with simulated sensors. My target was at least half with 95% confidence, and it was missed twice. A first try failed outright, because of one badly timed recording.
- **The trained rival could still get stronger.** It ran once, on the G1 only, with about a tenth of the steps in Unitree's own recipe, and it was still improving when it stopped.
- **The speed of wear is my choice.** The only wear test of a legged robot's joint I found ran two [3D-printed ones](https://arxiv.org/abs/2202.12395) for 57 hours: play grew by about 0.013 rad per joint on average, and efficiency fell by 3.5% and came back. That says little about a humanoid's metal gears over years, so a "design life" here is not a number of years.
- **Real wear may have another shape.** All six kinds are made of lost strength, constant friction and gear play. Friction that grows with load is only in the test with realistic motors; friction that grows with speed is in none. And if every robot wore out the same joints, a fleet's average would do better than it does here.
- **The correction reads joint speeds straight from the motors.** They carry 0.02 rad/s of noise, or 0.26 rad/s and 4 ms of delay in the test with realistic motors; the walking controllers get 1.5 rad/s.
- **If heat speeds up wear, correcting can wear a joint out faster.** Robots still fell less, but a few joints ran away. A limit on the correction did not stop it, and neither did knowing the wear perfectly. Such a joint needs replacing, not correcting.
- **Deciding when to retire a worn robot is still weak on the G1.** A simulated copy of the robot, worn as it reads itself, is pushed to decide. In 13 of the 37 cases where it kept a worn G1 working, that robot was already falling at least 10 points more often than a new one.
- **Healthy arms help too.** In a separate test, a worn G1 that also threw out its arms fell less than with the leg correction alone, so this correction is not all that can be done ([on another branch](https://github.com/jastijayakrishna/Specimen/blob/safety-study/report/notes.md)).

## Where each result comes from

| Where to look | What it does |
|---|---|
| [`robot/demo.py`](../robot/demo.py) | One robot in about two minutes: it wears out, reads itself, and is pushed with and without its correction |
| [`robot/ageing.py`](../robot/ageing.py) | Robots that wear out, read their wear and correct for it |
| [`robot/ageing_motors.py`](../robot/ageing_motors.py) · [`robot/motors.py`](../robot/motors.py) | The same with realistic motors, and those motors |
| [`robot/ageing_everyday.py`](../robot/ageing_everyday.py) | Everyday life: loads, old readings, soft and hard pushes, and the new reader |
| [`robot/ageing_stronger.py`](../robot/ageing_stronger.py) · [`robot/ageing_calendar.py`](../robot/ageing_calendar.py) | The stronger correction, and the same with the average reading of all robots |
| [`robot/real_g1.py`](../robot/real_g1.py) | The same reading on recordings of real G1s |
| [`robot/real_g1_loads.py`](../robot/real_g1_loads.py) | The new reader on the same recordings, with a load added: no better than the first |
| [`robot/ageing_rivals.py`](../robot/ageing_rivals.py) | The simpler fixes that need no reading |
| [`robot/retrained.py`](../robot/retrained.py) | The rival: Unitree's controller trained further on worn robots |
| [`robot/informed.py`](../robot/informed.py) | A controller trained on robots that correct themselves, told its wear or not; telling did not help |
| [`robot/repeated.py`](../robot/repeated.py) | The untold one trained a second time, from another random start: the same gain |
| [`robot/layer.py`](../robot/layer.py) · [`robot/brains.py`](../robot/brains.py) | The correction under eight controllers made by others, and those controllers |
| [`robot/stop.py`](../robot/stop.py) | The check, and its test with four kinds of wrong readings |
| [`robot/wear_layer.cpp`](../robot/wear_layer.cpp) | The correction and the check in C++, for a robot's own control loop; a test holds it to the Python code |
| [`robot/gmt.py`](../robot/gmt.py) | Practice under a ninth controller, GMT, which copies human motions |
| [`robot/ageing_worlds.py`](../robot/ageing_worlds.py) | Six different ways of wearing out |
| [`robot/gearbox.py`](../robot/gearbox.py) | The test on a robot arm whose gearbox really failed |
| [`robot/sensing.py`](../robot/sensing.py) | From a robot's own sensors to the torque each joint needed |
| [`robot/simulated.py`](../robot/simulated.py) · [`robot/physx.py`](../robot/physx.py) | The worn robot, and the physics engine it walks in |
| [`robot/walker.py`](../robot/walker.py) | Unitree's own walking controller, unchanged, with realistic sensor noise |
| [`results/`](../results/) · [`tests/`](../tests/) | Every result with its saved trials, and the tests that rebuild them |
