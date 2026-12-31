# Robots that feel themselves wearing out

**A humanoid that reads its own wear from ordinary walking, corrects for it, and falls less.** Falls are simulated on the Unitree G1 and H1; the reading is also tested on recordings of real G1s.

**Jaya Krishna J** · Independent robotics research · [**Paper (PDF)**](report/paper.pdf) · [Lab notebook](report/notes.md)

[![Research artifact](https://github.com/jastijayakrishna/Specimen/actions/workflows/research-artifact.yml/badge.svg?branch=main)](https://github.com/jastijayakrishna/Specimen/actions/workflows/research-artifact.yml)

![The same push on the same G1: when new it stays up, worn without the correction it falls, worn with the correction it stays up](report/ageing.gif)

*The same robot and the same push, three times. "Worn" means every leg joint at the end of its design life. This is one push of the everyday test in the chart below, picked by a [fixed rule](report/render_video.py), with almost nothing to carry (at most 0.3 kg). It is one of the softer pushes: 0.95 m/s, where the test goes from 0.75 to 1.5.*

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

## Three main results

![Falls per 100 pushes over a robot's life in everyday use: without correction they climb to 96 and 99, with the average correction to 63 and 58, with each robot correcting its own wear to 56 and 55](report/everyday.png)

*Simulation. This is the everyday test, not the easy one: slow, limited, sticky motors; a load the robot is not told about; readings a quarter of a life old; pushes from soft to hard. The correction is the stronger of the two I tried ([result 4](report/results.md#results)); on the H1 it is not shown to beat the gentler one. 24 robots of each model. Shaded: 95% intervals over robots and pushes. All of them also use a push-recovery reflex from [earlier work](#earlier-work-and-other-studies).*

1. **It falls much less.** At the end of the design life the G1 falls on 32% of the pushes instead of 82%, the H1 on 44% instead of 81%. With ideal motors both do better still: 26% and 24% instead of 61%.
2. **The correction does most of the work; a robot's own reading adds a little.** A robot that is told the average wear of all robots its age does nearly as well: its own reading saves 5.4 more falls per 100 pushes on the G1, and on the H1 a gain is not shown. I had set a clear gain on both as the goal, and missed it.
3. **Added friction can be read from a real robot's signals; lost strength less well.** Both were added to recordings of a real G1 by calculation, and read back at the hips and knees at a correlation of 0.96 and 0.73. The reader had been repaired after this robot was first seen. The simplest reader is the best one there: a cleverer one that won in simulation lost on the real signals.

**Where it loses:** a controller [trained on 216,000 worn robots](report/results.md) is better while joints are new or half worn. Once they are really worn, reading the wear is better, and the two together are best (ideal motors, one training run, G1 only).

[All nine results, with every number and limit](report/results.md)

## The same layer under other people's controllers

Every controller assumes that a joint delivers the torque it asks for. Wear breaks that promise for all of them, so the correction should work *underneath* any controller. I put it, with no training and the same settings each time, under eight published walking controllers from five projects, on two robots: [Amazon's](https://github.com/amazon-far/holosoma) (two for the Unitree G1, two for the Booster T1), [Unitree's newer one](https://github.com/unitreerobotics/unitree_rl_lab), [Google DeepMind's](https://github.com/google-deepmind/mujoco_playground), [FALCON](https://github.com/LeCAR-Lab/FALCON) and [OpenTrack](https://github.com/GalaxyGeneralRobotics/OpenTrack). Two settings, the joint stiffness and how high a foot must be lifted to count as lifted, were chosen in practice under these same controllers, on other robots.

**Worn robots that read themselves and stiffen their joints fell 77% less often (95% interval 73 to 80, for these eight controllers), and 66% less often without DeepMind's controller, which gives half of the gain.** That is 1,022 falls down to 237, counting every fall, not only those that wear adds. **The gain is shown on the G1 only:** there it is 83%; on the T1, which hardly falls before one and a half design lives, it is 14% and may be chance. The test had [six goals](report/notes.md) (Stage UL), public before it ran, and all six were met. Simulation only.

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
- **What is missing:** loose gears, loads, the motors' speed limit, friction that grows with load, and joint speeds that reach the correction late, which the main results above do have. The two kinds of wear are chosen, not measured. Each robot read itself at the very age it was tested, not months before.
- **This is the second test.** The first gave 70%, but its motors answered at once, one joint had a wrong torque limit, and it raised the damping too, which in practice, with torque 4 ms late, made even new robots shake and fall under two of the controllers. Its numbers are in the [notebook](report/notes.md).
- **Practice only, no goals set:** under a ninth controller, [GMT](https://github.com/zixuan417/humanoid-general-motion-tracking), which copies human motions, 24 worn G1s fell in 89 of 96 runs, 45 with the average correction and 29 with their own reading (6 when new). With two bad joints the gain was smaller: 75, 55 and 37 (5 when new).

The closest work is [ReTone](https://arxiv.org/abs/2612.38709), which already adapts five frozen controllers and was shown on real robots. It is trained separately for each controller and robot; this layer is not trained. The two have not been compared.

Code: [the layer](robot/layer.py), [the eight controllers](robot/brains.py), [GMT](robot/gmt.py).

## See it yourself, in about two minutes

```bash
git clone https://github.com/jastijayakrishna/Specimen.git
cd Specimen
git clone https://github.com/unitreerobotics/unitree_rl_gym.git data/humanoid/unitree_rl_gym      # Unitree's own walkers
git -C data/humanoid/unitree_rl_gym checkout --detach 276801e46c5d433564f24658bac64f254b7d2d4b
uv sync --locked --group physx
uv run --no-sync python -m robot.demo
```

A new simulated G1 wears out, reads itself while it walks, and gets the same 24 pushes three times:

```text
                              lost strength    added friction (N m)
joint                           true    read         true    read
left_hip_pitch_joint              7%      4%          8.6    10.0
left_hip_roll_joint               2%      8%         12.3    12.4
left_hip_yaw_joint                4%     10%          5.5     5.5
left_knee_joint                   6%      4%          0.3     0.2
left_ankle_pitch_joint            0%     -0%          0.2     0.2
left_ankle_roll_joint            21%     19%          2.0     2.0
right_hip_pitch_joint             0%      2%          3.5     3.8
right_hip_roll_joint              8%      5%          2.2     2.4
right_hip_yaw_joint               0%      8%         10.8    11.1
right_knee_joint                  0%     -1%          1.0     0.9
right_ankle_pitch_joint           6%      9%          1.5     1.2
right_ankle_roll_joint            1%      3%          3.8     3.9

Falls in the same 24 pushes
  new                         5
  worn                       24
  worn, correcting itself     4
```

This is the first robot the program makes, not a chosen one, and it does better than average: over the 24 G1s of the everyday test the falls went from 82% to 32%, with readings a quarter of a life old instead of fresh ones. `--seed 2` makes another robot, `--robot h1` the H1. These numbers are from Windows; on Linux some digits differ a little, and the corrected robot falls 5 times.

## What it cannot do yet

- **No fall was tested on a real robot**, and the real recordings contain no known wear.
- **On real damage it mostly missed.** On a robot arm whose gearbox really failed, a simpler reader of the same kind named the right joint in 9 of 15 motions and gave false alarms in 10.
- **How fast real joints wear is not known.** A "design life" here is a chosen amount of wear, not a number of years.
- **If heat speeds up wear, correcting can wear a joint out faster.** Such a joint needs replacing, not correcting.

[The full list](report/results.md#what-it-cannot-do-yet-in-full)

## Use it on your robot

You need joint speeds, the torques you asked for, and a model of the robot. A few lines read each joint's lost strength and added friction: [the guide](report/your-robot.md).

## Why you can check it

Every main test's goal was written down and committed **before** it ran. Failed tests stay in the [lab notebook](report/notes.md), which calls results worked out afterwards "exploratory". The main results are rebuilt from saved trials by the test suite on every push; numbers from practice tests are not. After the setup above:

```bash
uv run --no-sync python -m pytest
```

[Setup and full reruns](report/reproduce.md) · [Corrections to earlier numbers](ERRATUM.md)

[All code, file by file](report/results.md#where-each-result-comes-from)

## Earlier work and other studies

**By others.** Robots adapting to wear is not new: [ShadowMimic](https://arxiv.org/abs/2612.29589) and [URA](https://arxiv.org/abs/2612.29055) update a learned controller for each worn G1, [ReTone](https://arxiv.org/abs/2612.38709) leaves the controller frozen, as I do, and learns to adapt the joints' stiffness beneath it, with tests on two real humanoids, and [SG-CPG](https://arxiv.org/abs/2609.25687) adds a learned response to one weak joint on a frozen four-legged walker. Here the controller stays as it is, each joint gets two numbers, and the measure is falls over a whole working life. The real recordings are from [Qiu et al.](https://arxiv.org/abs/2610.25988) ([data](https://huggingface.co/datasets/Open-IO/humanoid-g1-odometry), CC BY 4.0).

**By me, on other branches.** [`safety-study`](https://github.com/jastijayakrishna/Specimen/tree/safety-study) holds what this work grew out of: whether a robot that walks normally is still safe, judged by pushing a simulated twin of it, and whether healthy arms can help worn legs. The push-recovery reflex comes from a still earlier study, on the [`recovery-study` branch](https://github.com/jastijayakrishna/Specimen/tree/recovery-study). It taught the same walkers to catch themselves without retraining, cutting the H1's falls from 29% to 14% of 512 new pushes. [Read the report](https://github.com/jastijayakrishna/Specimen/blob/recovery-study/report/recovery/README.md).

[How to cite](CITATION.cff) · MIT licence
