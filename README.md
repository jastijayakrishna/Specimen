# Robots that feel themselves wearing out

**A humanoid that reads its own wear from ordinary walking, corrects for it, and falls less.** Falls are simulated on the Unitree G1 and H1; the reading is also tested on recordings of real G1s.

**Jaya Krishna J** · Independent robotics research · [**Paper (PDF)**](report/paper.pdf) · [Lab notebook](report/notes.md)

[![Research artifact](https://github.com/jastijayakrishna/Specimen/actions/workflows/research-artifact.yml/badge.svg?branch=main)](https://github.com/jastijayakrishna/Specimen/actions/workflows/research-artifact.yml)

![The same push on the same G1: when new it stays up, worn without the correction it falls, worn with the correction it stays up](report/ageing.gif)

*The same robot and the same push, three times. "Worn" means every leg joint at the end of its design life. This is one push, picked by a [fixed rule](report/render_video.py); the chart below is the average over 24 robots.*

## The problem

Joints wear. Motors weaken, gears stiffen, and a humanoid can still **walk normally while it becomes far more likely to fall** when someone bumps into it. In my [earlier study](https://github.com/jastijayakrishna/Specimen/tree/safety-study), most of the single faults that made a robot more dangerous (59% on the H1, 86% on the G1) never once made it fall in 24 ordinary walks. Watching it walk does not reveal the danger.

## The idea

```mermaid
flowchart LR
    A[Walk normally<br>for 40 s] --> B[Read each joint's<br>lost strength and<br>added friction]
    B --> C[Ask the motors for<br>what wear took away]
    C --> D[Falls less<br>when pushed]
```

The robot uses only what it already senses: joint angles and speeds, its IMU and its own motor commands. No extra sensors, no push test on the real robot, no retraining of its walking controller.

## The results

![Falls per 100 pushes over a robot's life: without correction they climb to 88 and 82, with each robot correcting its own wear to 37 and 33](report/ageing.png)

*24 robots of each model, each built slightly differently. Shaded: 95% intervals over robots and pushes. All of them also use a push-recovery reflex from [earlier work](#earlier-work-and-other-studies).*

1. **Correcting its own wear keeps a robot safer.** At the end of the design life, robots fall on 26% (G1) and 24% (H1) of hard pushes instead of 61%. Put another way, a robot that corrects itself carries 2.4 times (G1) or 2.3 times (H1) the wear before it falls as often as one that does not (worked out after the test).
2. **It still helps with more realistic motors.** On 48 new robots the motors were slow, had limits close to Unitree's own torque-speed lines, and rubbed with friction that sticks and grows with load; the correction got late, noisy joint speeds. At the end of the design life a robot that corrects itself falls on 41% (G1) and 39% (H1) of the pushes instead of 79% and 78%. Over the worn ages it loses 59% (48 to 74) and 60% (50 to 71) of the falls that wear adds. This uses a repaired correction, which counts the friction that its own torque causes and drives worn joints up to 15% harder; in practice runs the extra torque gave most of the gain. It beats the first version clearly only on the G1.
3. **It still helps in everyday life, and the reading got much better.** On 48 more robots with those motors I added a load of up to 3 kg (G1) or 8 kg (H1) that the robot is not told about, readings that are a quarter of a design life old, and pushes from soft to hard. At the end of the design life robots fall on 48% (G1) and 35% (H1) of the pushes instead of 82% and 88%; over the worn ages they lose 53% (44 to 64) and 55% (48 to 62) of the falls that wear adds. A new reader tells wear from a load and a stuck joint from a weak one: 0.6% and 0.3% of its joint readings are badly wrong, against 14% and 18% before. (Badly wrong: off by more than 0.2 in lost strength, or by more than 0.75 of the joint's quiet torque in friction.) **But the better reading does not mean fewer falls,** and two of the six goals were missed. On the G1 the old, wrong reader does better (39%), probably because its mistakes make the robot push its worn joints harder. On the H1 the two do equally well, and the new one falls 3 per 100 more often than a robot told its true wear.
4. **A stronger correction helps the G1.** Driving every joint harder by the average wear that the robot reads, on 48 more robots in the same everyday life: at the design life G1s fall on 32% of the pushes instead of 47% with the correction of result 3 and 82% without one. Over the worn ages it removes 77% (65 to 92) of the falls that wear adds. On the H1 a gain is not shown, and its hardest-working motor carries 1.26 times the load, just over my limit of 1.25. On both robots it falls less than a robot that is simply stiffer (by 9.8 and 12.0 per 100), but the stiffer robot is easier on its worst motor.
5. **A robot's own reading beats the average of all robots clearly with ideal motors, but in everyday life only a little, and only on the G1.** With ideal motors, giving all robots of an age the same average correction works clearly less well (by 10.9 and 13.5 falls per 100), because I let each one wear differently. This held in all six kinds of wear I tried, on both robots. With realistic motors, loads and older readings the gap shrinks to 5.4 on the G1 and 1.6 on the H1 with the stronger correction, and only the G1's is clear; with the correction of result 3 it is clear on neither. **I had set a clear gain on both robots as the goal, and missed it.** With the untold controller from the second part of result 7 it is not clear on the G1 either (2.9, −1.0 to 6.5; worked out after the test).
6. **Simpler fixes do worse.** With ideal motors, making every joint stiffer removes 45% (G1) and 38% (H1) of the falls that wear adds, and makes a new G1 fall more than twice as often. **In everyday life with realistic motors stiffness is a serious rival:** it does not clearly harm a new robot, and on the G1 the correction of result 3 does no better than it (2.2 falls per 100 more, −1.7 to 6.6). There only the stronger correction of result 4 beats it. On the H1 both do (worked out after the test). The textbook integral term removes 11% on the G1 and adds falls on the H1. Reading its own wear removes 71% and 89%.
7. **It beats a controller trained on worn robots once joints are really worn, and the two together are best.** This is the strongest rival I could build: Unitree's whole network trained further on 216,000 worn robots, each pushed as in the test. The trained controller is better on new and half-worn G1s. From the end of the design life on, reading the wear is better, and a trained controller that also reads its wear falls least. This is one training run, on the G1 only, and the split by age was worked out after the test. The rival was trained in MuJoCo, without gear play, and tested in PhysX. Tested in MuJoCo it also loses overall, but at the design life itself the difference is not clear there (−6.4 points, −13.9 to 1.2).

   **In everyday life with realistic motors, training with the correction on beats the correction alone.** On 24 more G1s, a controller trained on worn robots that correct themselves falls on 32% of the pushes at the design life, against 41% for Unitree's with the same correction. Without the correction the trained one falls on 80%, but it never practised that way, so this is not the best that training alone can do. **A second training from another random start gained as much:** on another 24 robots it falls 8.4 per 100 less often than Unitree's (5.8 to 11.0) over the worn ages, and the first one 8.5 (5.6 to 11.4). **New robots gain as much as worn ones,** so this training makes the G1 steadier in general; it is not shown to take away falls that wear adds (worked out after the test). I did not test the same training on unworn robots. **Telling the controller which joints are worn did not help:** it fell as often as one that was told nothing (+0.6 falls per 100, −1.8 to 3.4), not clearly less than with the average of all robots (−1.9, −5.9 to 2.1), and as often when it was told the wrong leg. All three were goals, and all three were missed. The training hardly taught the network to use the reading, so this does not show that a reading is useless to a controller. I dropped the idea. The told controller was trained once, the untold one twice, on the G1 only.

![Falls over a G1's life. Trained on worn robots: 5 when new, 77 at the end. Correcting its own wear: 14 and 37. Both: 4 and 23](report/trained.png)

8. **It names the broken part.** When only one joint went bad, the robot picked out the right one in 32 of 32 cases, at its first check.
9. **The reading works on a real robot's signals.** On recordings of a real G1, friction added to the signals is read back at a correlation of 0.96 at the hips and knees and 0.90 at the ankles, though 15% too small and 27% too large. The reader had been repaired after this robot was first seen.

![Wear added to a real G1's signals against what the robot reads](report/real-g1.png)

## What it cannot do yet

- **No fall was tested on a real robot.** The real recordings contain no known wear and no falls, so I added wear to their signals by calculation.
- **Tested once on real damage, on a robot arm, and it mostly missed.** A simpler reader of the same kind followed an arm whose gearbox really failed. It named the right joint in 9 of 15 motions (12 were needed) and gave false alarms in 10 (at most 3 allowed). In motions of about a second some joints hardly move, and their friction cannot be read ([results](report/notes.md#stage-gb-results-resultsgearboxjson-read-once-2026-12-25-one-of-three-verdicts-met)).
- **Realistic motors take part of the benefit away.** With ideal motors, correcting removes 71% (G1) and 89% (H1) of the falls that wear adds; with realistic ones 59% and 60%. Results 2, 3 and 4 and the second half of 5 use realistic motors, every other simulated result on this page ideal ones. In practice runs with all of it three times as harsh, only 6% and 12% of wear's falls could still be removed. Some of their numbers are measured, others assumed; no real motor was compared with them, and the repaired correction knows the shape of their friction, which no real joint will match exactly ([Stage RM](report/notes.md#stage-rm-results-resultsageing-motorsjson-read-once-2026-12-26-three-of-four-verdicts-met)).
- **Loads are simple here.** The new reader knows that a load is one mass fixed to the trunk; a shifting backpack or a box in swinging hands is not tested. And H1s near the end of their life, carrying up to 8 kg, fell in 28 of 96 walks without any push.
- **The first reader reads heavy friction too small.** A joint that is nearly stuck looks like one with a weak motor. The new reader of result 3 mostly cures this in simulation; it has not been tried on the real recordings. With the first one, where wear had added 30 N m or more to an H1's knee (40 on average), the robot read 22 on average and took part of the rest for lost strength (worked out after the test).
- **Real signals are noisier.** Simulated robots correcting from real readings lose about half of wear's falls (49%), against 71% with simulated sensors. My target was at least half with 95% confidence, and it was missed twice. A first try failed outright, because of one badly timed recording.
- **The trained rival could still get stronger.** It ran once, on the G1 only, with about a tenth of the steps in Unitree's own recipe, and it was still improving when it stopped.
- **The speed of wear is my choice.** I found no published wear rates for legged robots' joints, so a "design life" here is not a number of years.
- **Real wear may have another shape.** All six kinds are made of lost strength, constant friction and gear play. Friction that grows with load is only in the test with realistic motors; friction that grows with speed is in none. And if every robot wore out the same joints, a fleet's average would do better than it does here.
- **The correction reads joint speeds straight from the motors.** They carry 0.02 rad/s of noise, or 0.26 rad/s and 4 ms of delay in the test with realistic motors; the walking controllers get 1.5 rad/s.
- **If heat speeds up wear, correcting can wear a joint out faster.** Robots still fell less, but a few joints ran away. A limit on the correction did not stop it, and neither did knowing the wear perfectly. Such a joint needs replacing, not correcting.
- **Deciding when to retire a worn robot is still weak on the G1.** A simulated copy of the robot, worn as it reads itself, is pushed to decide. In 13 of the 37 cases where it kept a worn G1 working, that robot was already falling at least 10 points more often than a new one.
- **Healthy arms help too.** In a separate test, a worn G1 that also threw out its arms fell less than with the leg correction alone, so this correction is not all that can be done ([on another branch](https://github.com/jastijayakrishna/Specimen/blob/safety-study/report/notes.md)).

## Why you can check it

Every main test's goal was written down and committed **before** it ran. Failed tests stay in the [lab notebook](report/notes.md), which calls results worked out afterwards "exploratory". The main results are rebuilt from saved trials by the test suite on every push; numbers from practice tests are not.

```bash
git clone https://github.com/unitreerobotics/unitree_rl_gym.git data/humanoid/unitree_rl_gym      # Unitree's own walkers
git -C data/humanoid/unitree_rl_gym checkout --detach 276801e46c5d433564f24658bac64f254b7d2d4b
uv sync --locked --group physx
uv run --no-sync python -m pytest
```

[Setup and full reruns](report/reproduce.md) · [Corrections to earlier numbers](ERRATUM.md)

| Where to look | What it does |
|---|---|
| [`robot/ageing.py`](robot/ageing.py) | Robots that wear out, read their wear and correct for it |
| [`robot/ageing_motors.py`](robot/ageing_motors.py) · [`robot/motors.py`](robot/motors.py) | The same with realistic motors, and those motors |
| [`robot/ageing_everyday.py`](robot/ageing_everyday.py) | Everyday life: loads, old readings, soft and hard pushes, and the new reader |
| [`robot/ageing_stronger.py`](robot/ageing_stronger.py) · [`robot/ageing_calendar.py`](robot/ageing_calendar.py) | The stronger correction, and the same with the average reading of all robots |
| [`robot/real_g1.py`](robot/real_g1.py) | The same reading on recordings of real G1s |
| [`robot/ageing_rivals.py`](robot/ageing_rivals.py) | The simpler fixes that need no reading |
| [`robot/retrained.py`](robot/retrained.py) | The rival: Unitree's controller trained further on worn robots |
| [`robot/informed.py`](robot/informed.py) | A controller trained on robots that correct themselves, told its wear or not; telling did not help |
| [`robot/repeated.py`](robot/repeated.py) | The untold one trained a second time, from another random start: the same gain |
| [`robot/ageing_worlds.py`](robot/ageing_worlds.py) | Six different ways of wearing out |
| [`robot/gearbox.py`](robot/gearbox.py) | The test on a robot arm whose gearbox really failed |
| [`robot/sensing.py`](robot/sensing.py) | From a robot's own sensors to the torque each joint needed |
| [`robot/simulated.py`](robot/simulated.py) · [`robot/physx.py`](robot/physx.py) | The worn robot, and the physics engine it walks in |
| [`robot/walker.py`](robot/walker.py) | Unitree's own walking controller, unchanged, with realistic sensor noise |
| [`results/`](results/) · [`tests/`](tests/) | Every result with its saved trials, and the tests that rebuild them |

## Earlier work and other studies

**By others.** Robots adapting to wear is not new: [ShadowMimic](https://arxiv.org/abs/2612.29589) and [URA](https://arxiv.org/abs/2612.29055) update a learned controller for each worn G1, and [SG-CPG](https://arxiv.org/abs/2609.25687) adds a learned response to one weak joint on a frozen four-legged walker. Here the controller stays as it is, each joint gets two numbers, and the measure is falls over a whole working life. The real recordings are from [Qiu et al.](https://arxiv.org/abs/2610.25988) ([data](https://huggingface.co/datasets/Open-IO/humanoid-g1-odometry), CC BY 4.0).

**By me, on other branches.** [`safety-study`](https://github.com/jastijayakrishna/Specimen/tree/safety-study) holds what this work grew out of: whether a robot that walks normally is still safe, judged by pushing a simulated twin of it, and whether healthy arms can help worn legs. The push-recovery reflex comes from a still earlier study, on the [`recovery-study` branch](https://github.com/jastijayakrishna/Specimen/tree/recovery-study). It taught the same walkers to catch themselves without retraining, cutting the H1's falls from 29% to 14% of 512 new pushes. [Read the report](https://github.com/jastijayakrishna/Specimen/blob/recovery-study/report/recovery/README.md).

[How to cite](CITATION.cff) · MIT licence
