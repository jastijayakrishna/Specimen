# A Learned Add-On Halves a Frozen Humanoid Walker's Push Falls Without Retraining It

**Jaya Krishna J** · Independent researcher

*Draft, 2026-12-16. Every number below is taken from `results/` and `report/notes.md` in the Specimen repository at commit `8ba1a34`.*

## Abstract

Humanoid walking policies are trained with reinforcement learning at a scale, and with a training setup, that their users usually cannot reproduce. When such a walker falls, retraining it is costly and changes every step of every walk. We ask whether a small learned layer can make a frozen walker recover from pushes instead. The layer acts only after a gyro alarm, calibrated on quiet walking alone, says the robot was pushed. It then steers the walker through six numbers that a search found (command, gait-clock pace, joint stiffness and timing) and adds learned offsets to the leg joint targets for 1.5 s. We test it on Unitree's H1 LSTM walker, which was trained with PPO and random pushes in Isaac Gym, running in MuJoCo with estimated foot contact and training-level sensor noise. On 512 fresh pushes, the learned joint offsets cut falls from 29.3% to 13.7% over the searched recovery alone (94 pushes saved, 14 caused, exact McNemar p = 1 × 10⁻¹⁵). With the same algorithm and budget, retraining the walker itself gave the same falls (82 vs 82 of 512), but it more than doubled the walker's velocity tracking error in normal walking, which the add-on leaves untouched by construction. The gain holds under the H1's motor torque and torque-speed limits without retraining. It does not hold under a 20 ms actuation delay, where the offsets caused more falls than they prevented; learning them with the delay present restored the gain (1,189 → 892 of 2,048). Every test was pre-registered, run once on fresh seeds, and judged by paired replays from the same simulator state.

## 1. Introduction

Learned walking controllers for humanoids are now usually trained with PPO [Schulman et al. 2017] in massively parallel GPU simulation [Rudin et al. 2022; Makoviychuk et al. 2021], with random pushes and sensor noise added so the policy learns to survive disturbances. The result is shipped as a single exported network. Its user gets the network, but usually not the reward, the training environment or the compute needed to retrain it. Even with them, retraining for better push recovery changes how the robot walks every time, not only when it is pushed.

We study the alternative: **keep the walker frozen and add a small learned layer that acts only when needed.** The layer is triggered by an alarm and has no effect on normal walking, so normal walking cannot get worse. The question is whether such a layer, learned only from simulated practice pushes and a fall-or-not outcome, can substantially reduce the falls of an already push-robust walker under realistic sensing.

The walkers we use are the Unitree H1 and G1 LSTM policies from `unitree_rl_gym`. Both were trained with PPO, sensor noise, and random pushes of up to 1.5 m/s every 5 s. Run in MuJoCo [Todorov et al. 2012] with training-level sensor noise, the H1 walker alone falls on 72.9% of 200 ms pushes of that same size (1,492 of 2,048). Our contributions:

1. **An add-on recovery layer for a frozen walker** (Section 3): a gyro alarm calibrated without falls; a six-number recovery found by Thompson sampling and adopted only if a confirmation test shows it beats doing nothing; and a 16-unit network, trained by evolution strategies, that adds bounded offsets to the leg joint targets after the alarm.
2. **A large gain on an already push-trained walker** (Section 5.1): falls from 29.3% to 13.7% over the searched recovery alone. With the same algorithm and budget, retraining the walker gives the same falls but more than doubles its normal-walking tracking error. The offsets react to each push: replayed as a fixed motion, they keep little of the gain.
3. **Tests against real-robot effects** (Section 5.2): the gain holds under motor torque and torque-speed limits without retraining. It fails under a 20 ms actuation delay, and practising with the delay fixes it.
4. **An evaluation protocol that keeps failures** (Section 4): pre-registered tests on fresh seeds, paired replays from the same saved simulator state, and exact tests on the pushes where two options disagree.

## 2. Related work

**Push recovery.** Stepping strategies place a foot so that the centre of mass can be brought to rest; the capture point formalises this [Pratt et al. 2006]. Learned whole-body recovery has been trained end to end [Yang et al. 2018]. The recovery our search finds acts like a capture-point step: it speeds up the gait clock so the next foot lands sooner.

**Robust walkers.** Push randomisation and domain randomisation during training are the standard way legged robots learn to survive disturbances [Rudin et al. 2022], and adaptation modules can infer hidden changes from recent sensing [Kumar et al. 2021]. Our walkers were trained this way; we improve them after training without retraining.

**Residual and add-on control.** Residual policy learning adds a learned correction to a fixed controller [Silver et al. 2018; Johannink et al. 2019]. Shielding overrides unsafe actions [Alshiekh et al. 2018], and Recovery RL hands control to a recovery policy when a learned risk estimate is high [Thananjeyan et al. 2021]. Fall prediction has been learned from sensing [Kalyanakrishnan and Goswami 2011]. Our layer combines an alarm, a searched recovery and a learned residual, all switched on only after the alarm, around a frozen recurrent walker.

**Evaluation.** Small numbers of seeds and unpaired comparisons make many reinforcement-learning results unreliable [Agarwal et al. 2021]. We use paired replays and exact tests, and pre-register each test.

The ingredients are known. What is new is the test of whether they make a frozen, push-trained humanoid walker recover under realistic sensing, motor limits and delay, judged by pre-registered paired replays.

## 3. Method

**Walker and robot.** The walker reads joint angles and speeds, the gyro, the gravity direction, its command, its last action and a gait clock (period 0.8 s), and outputs joint targets 50 times a second. Each motor follows its target with PD control. The add-on may change four things: the command, the gait clock's pace, a stiffness factor on the PD torques, and the joint targets themselves.

**Realistic sensing.** Foot contact is estimated from joint torque, fit on quiet walks, because the H1 has no foot force sensors. Every reading carries uniform noise at the level the walker was trained with. The fall rule (pelvis below 65% of walking height, or tilt above 0.8 rad) reads the simulator's truth, so noise fools only the robot, never the scoring.

**Alarm.** The score is the size of the roll-and-pitch gyro reading, averaged over 0.2 s. The alarm fires when that score has stayed above a threshold for 3 consecutive control steps. The threshold is set so that 3 of 60 quiet walks cross it. Calibration therefore needs no falls. A sensor study (four conditions: exact or estimated contact, with or without noise) chose the gyro over a faster alarm built from felt velocity: the velocity alarm won with exact sensing but lost under noise, which delayed it from 60 to 360 ms on the H1.

**Knob response.** A recovery is six numbers. Two gains turn the pelvis velocity felt by the legs into the walking command ("walk with the push"); the third sets the gait clock's pace; the fourth scales the PD torques; the last two set how long the recovery holds and how long it takes to ease back to normal. A population of candidates is searched by Thompson sampling, one try per practice push, with every fifth try given to doing nothing as a control. The finalist is then **adopted only if** it beats doing nothing over 500 further practice pushes (Fisher's exact test, p < 0.05). The H1 recovery used below (clock 1.69×, stiffness 1.11×, hold 2.58 s, ease 0.91 s) was found this way under realistic sensing.

**Learned joint moves.** After the alarm, the knob response runs as usual. For 1.5 s, a network reads joint angles and speeds, the gyro, the gravity reading, the felt velocity and the time since the alarm (32 numbers on the H1). Through 16 tanh units, it outputs an offset for each of the 10 leg joint targets, bounded to ±0.25 rad (about 700 weights). The output layer starts at zero, so training starts exactly at the knob response. The network is trained by antithetic evolution strategies [Salimans et al. 2017] with rank-shaped scores: population 48, noise 0.05, step 0.03, 80 generations, each on 60 practice alarm states drawn from 600. The score is 1 for staying up plus 0.5 × the share of the remaining run survived. Every 10 generations the mean network is scored on 200 held-out practice states, and the best one is kept. In total that is 80 × 48 × 60 = 230,400 simulated recoveries (the same recipe on the G1 took 3.4 hours on a laptop CPU, with no GPU). Practice pushes are drawn evenly over 1.0–1.6 m/s.

## 4. Evaluation protocol

**Pushes.** Each 10 s run has a seeded walking command (forward 0–1 m/s, sideways ±0.3 m/s, turning ±0.5 rad/s) and a 200 ms horizontal force on the pelvis at a seeded time between 2 and 6 s, from a seeded direction. A strength of 1.5 is a 1.5 m/s velocity change for the whole body. Test strength (H1 1.5, G1 1.25) was chosen by a screen so that doing nothing falls often enough for differences to show.

**Paired replays.** At the alarm, the complete simulator state is saved: physics, the LSTM's memory, the noise generator and the add-on's settings. Each option is played from that same state. Differences between options therefore come from the options, not from the push.

**Statistics.** For two options on the same pushes, we count *saved* (only the baseline fell) and *caused* (only the new option fell) pushes and apply the exact two-sided McNemar test. Stages with several comparisons use Bonferroni correction. We report 95% bootstrap intervals on the change in fall rate. Walking after a hard push is chaotic: re-running the same controller with only the sensor-noise stream changed flips about 1 push in 6. Caused falls are therefore expected even from a better controller, which is why the paired net count is the measure.

**Pre-registration.** For each stage, the seeds, sample size, comparison and success rule were written into an experiment log and committed before any test seed ran. Test seeds never overlap practice or earlier tests. Each test was read once. When a test missed its rule, the cause was found using practice data only, and the fix was tested on new fresh seeds.

## 5. Results

### 5.1 Learned joint moves on the H1

![One H1 test push (seed 847000), replayed three ways from the state saved at the gyro alarm. × marks a fall; here both falls are by height, before the tilt line (46°) is reached. Doing nothing nearly recovers, then falls 2.2 s after the alarm. The knob response falls sooner, after 0.8 s. With the learned moves, the tilt peaks at 12.4° just after the alarm, stays at or below 6.3° from 0.32 s on, and the robot walks on.](fig_push.png)

**Table 1.** H1, realistic sensing, 1.5 m/s pushes. Each block is one pre-registered test on its own fresh seeds.

| Test | Option | Falls | Saved / caused vs reference | p |
|---|---|---:|---:|---:|
| Search result (2,048 pushes) | Do nothing | 1,492 (72.9%) | | |
| | Knob response | 645 (31.5%) | | |
| **Joint moves** (512) | Knob response (reference) | 150 (29.3%) | | |
| | **+ learned moves** | **70 (13.7%)** | **94 / 14** | **1 × 10⁻¹⁵** |
| Alternatives (512) | Knob response alone | 146 | | |
| | + learned moves (reference) | 82 | | |
| | Retrained walker (same ES, same budget) + knob response | 82 | 65 / 65 | 1.0 |
| | + the learned moves replayed as a fixed motion | 139 | 71 / 14 | 2 × 10⁻¹⁰ |
| | + hip-and-ankle feedback, 6 gains tuned by random search | 169 | 99 / 12 | 3 × 10⁻¹⁸ |

The learned moves more than halve the falls left by the knob response: a 15.6-point drop (95% interval 11.9 to 19.5). Figure 1 shows a push they save. On this push the knob response is worse than doing nothing, which is why caused falls must be counted.

**What the moves do.** Averaged over the 1.5 s, the largest offsets are right hip roll (0.16 rad), left knee (0.15), left hip roll (0.12) and left ankle (0.12). In effect, both knees bend about 0.1 rad and both hips roll outward: the pelvis drops about 5 cm and the stance widens about 14 cm. That is a lower centre of mass over a wider base.

**Against retraining the walker.** The fairest rival gives the same evolution strategies and the same budget to the walker's own actor layers (2,410 weights). The two tie on push falls (82 vs 82), but on mostly different pushes (65 each way). The costs differ. Retraining more than doubled the walker's velocity tracking error on quiet walks (0.18 → 0.40 m/s) and the gyro alarm threshold its quiet walks give (0.437 → 0.893 rad/s), while the add-on cannot change quiet walking. This rival is retraining with evolution strategies from the shipped weights; continued PPO training in the original framework is untested (Section 6).

**The moves react to the push.** Replaying the average learned motion as a fixed trajectory kept little of the gain (139 vs 82 falls). The hip-and-ankle feedback baseline is weak: it fell more often than the knob response alone (169 vs 146).

![Validation score of the joint-move network during training (1 = stayed up, plus partial credit for surviving longer). The knob response alone scores 1.175. About 60% of the final gain is reached after 28,800 simulated recoveries.](fig_training.png)

### 5.2 Real-robot effects

The simulator model has no actuator limits, yet after a hard push every option asks for about twice the H1's rated torque. We therefore re-tested with the limits on, without retraining anything.

**Table 2.** H1, realistic sensing, 2,048 fresh 1.5 m/s pushes per test. "Knob" is the knob response alone; "moves" adds the learned joint moves.

| Setting | Knob | Moves | Saved / caused |
|---|---:|---:|---:|
| Torques clamped to rated limits | 622 | **285** | 392 / 55 |
| + each motor's torque-speed limit | 600 | **342** | 329 / 71 |
| + 20 ms actuation delay, moves not retrained | 1,156 | 1,289 | 244 / 377 (**worse**) |
| + 20 ms delay, moves learned with the delay | 1,189 | **892** | 422 / 125 |
| One network practised with and without the delay: with delay | 1,185 | **977** | 380 / 172 |
| — the same network: without delay | 681 | **359** | 426 / 104 |

The moves survive torque and torque-speed limits untouched. A 20 ms delay between deciding and acting broke them: they caused more falls than they prevented. An exploratory check traced this to the delay itself rather than to the later alarm the delay causes. Learning the moves with the delay present restored a large gain (p = 1 × 10⁻³⁸). One network practised alternately with and without the delay helps in both settings, slightly behind each specialist (913 and 320 falls). The lesson: practise in every condition the robot will be tested in.

### 5.3 The same recipe in new situations (G1)

The G1 walker was trained with its arms fixed to the torso. We freed the arms (shoulders and elbows), adjusting the body so that, held still, they leave falls unchanged (36 vs 37 of 100 pushes). The same recipe, aimed at the 8 arm joints, learned to swing both arms out sideways. It cut falls from 104 to 69 of 1,021 fresh pushes (58 saved / 23 caused, p = 1 × 10⁻⁴). On a slippery floor (friction 0.35), where none of 48 six-number recoveries beat chance, leg moves practised on that floor cut falls from 640 to 467 of 1,019 (222 / 49, p = 2 × 10⁻²⁷).

### 5.4 Walkers from another team and toolchain

To test whether the recipe depends on `unitree_rl_gym`, we ran its first stage on the Booster T1 joystick policy from MuJoCo Playground [Zakka et al. 2025]: a different robot, trained by a different team with Brax PPO in MJX, and a memoryless MLP rather than an LSTM. We ran it as its own sim2sim script does (a test reproduces that walk to within 1 µm) with its own training noise. Alarm calibration, the screen that sets the push strength, and three six-number searches were all unchanged. All three searches adopted a recovery. On 600 fresh pushes, falls went from 380 without help to 194 with the best recovery (190 saved / 4 caused, p = 5 × 10⁻⁵¹); the other two recoveries gave 220 and 195. The T1 falls at much weaker pushes than the Unitree walkers, because the push acts on its root body, which is its trunk, so push strengths are not comparable across robots. The same search, unchanged, carried to Playground's Unitree G1 walker (a different policy from the `unitree_rl_gym` G1) and its Berkeley Humanoid walker. On 600 fresh pushes each, falls went from 280 to 158 on the G1 (129 / 7, p = 4 × 10⁻³⁰) and from 519 to 430 on the Berkeley Humanoid (93 / 4, p = 5 × 10⁻²³). The second gain is smaller, at a push that felled 86.5% of unaided runs: the pre-registered screen's coarse grid set the test strength well above the intended 50%. On all three robots, every adopted recovery runs the gait faster and stiffens the joints, as on the Unitree walkers. The learned joint moves have not yet been run on these walkers.

### 5.5 Other results

The repository reports further pre-registered stages; we summarise them briefly. A network ensemble that picks one of eight recoveries per push, switching away from the default only when its predicted fall chance is lower by more than 0.05, plus a second recovery when the robot still leans after hand-back, brings H1 falls from 30.1% (best single recovery) to 23.2% of 2,048. Two first tests failed for lack of data (the per-push choice with 2,000 practice pushes; a learner that notices a hidden load from 1 s of walking, tested on 600 episodes). Both were met with more practice and larger tests.

## 6. Limitations

- **Simulation only.** The walkers were trained in Isaac Gym and tested in MuJoCo; no result is on hardware. The first hardware step needs no falls: calibrate the gyro alarm on quiet walks. A recovery found in simulation and only *confirmed* under realistic sensing was adopted at 135–179 practice falls, against 437–634 for a new search.
- **Practice cost.** 230,400 simulated recoveries is far beyond what hardware allows. How few real trials keep the gain is untested.
- **The retraining rival.** It used evolution strategies with the add-on's budget. Continued PPO training with push randomisation in the original framework, with a matched budget, is the stronger rival and is future work.
- **Few walkers.** The main results are on two walkers from `unitree_rl_gym`. On three more, trained with other tools (Section 5.4), only the six-number search has been tested. The searched recovery itself does not transfer between bodies (moving the G1's recovery to the H1 raised falls from 190 to 236), so each body needs its own search.
- **Hand-chosen spaces.** The recovery searches six hand-chosen numbers. The moves are bounded to ±0.25 rad for 1.5 s.
- **Untested.** Sensor delay, delays other than 0 and 20 ms, terrain, and measured rather than scripted pushes.

## 7. Conclusion

A frozen, push-trained humanoid walker can be made to fall much less after pushes without retraining it. A small layer acts only after an alarm calibrated without falls: a searched recovery, then learned joint offsets. Under realistic sensing it more than halves the H1's remaining falls, matches retraining the walker with the same budget without degrading normal walking, and survives motor limits. A control delay broke it, and practising with the delay fixed it. Every result is pre-registered, paired and reproducible on a laptop CPU.

## Reproducibility

The code, the experiment log with every pre-registration, every trial's outcome, and tests that re-simulate a sample of every archive are in the Specimen repository. `python replay.py` re-simulates a published push on a CPU and checks the alarm row and both fall times exactly.

## References

- Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., Bellemare, M. G. (2021). Deep reinforcement learning at the edge of the statistical precipice. *NeurIPS*.
- Alshiekh, M., Bloem, R., Ehlers, R., Könighofer, B., Niekum, S., Topcu, U. (2018). Safe reinforcement learning via shielding. *AAAI*.
- Johannink, T., Bahl, S., Nair, A., Luo, J., Kumar, A., Loskyll, M., Ojea, J. A., Solowjow, E., Levine, S. (2019). Residual reinforcement learning for robot control. *ICRA*.
- Kalyanakrishnan, S., Goswami, A. (2011). Learning to predict humanoid fall. *International Journal of Humanoid Robotics*.
- Kumar, A., Fu, Z., Pathak, D., Malik, J. (2021). RMA: Rapid motor adaptation for legged robots. *RSS*.
- Makoviychuk, V., et al. (2021). Isaac Gym: High performance GPU-based physics simulation for robot learning. *NeurIPS Datasets and Benchmarks*.
- Pratt, J., Carff, J., Drakunov, S., Goswami, A. (2006). Capture point: A step toward humanoid push recovery. *IEEE-RAS Humanoids*.
- Rudin, N., Hoeller, D., Reist, P., Hutter, M. (2022). Learning to walk in minutes using massively parallel deep reinforcement learning. *CoRL*.
- Salimans, T., Ho, J., Chen, X., Sidor, S., Sutskever, I. (2017). Evolution strategies as a scalable alternative to reinforcement learning. *arXiv:1703.03864*.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). Proximal policy optimization algorithms. *arXiv:1707.06347*.
- Silver, T., Allen, K., Tenenbaum, J., Kaelbling, L. (2018). Residual policy learning. *arXiv:1812.06298*.
- Thananjeyan, B., Balakrishna, A., Nair, S., Luo, M., Srinivasan, K., Hwang, M., Gonzalez, J. E., Ibarz, J., Finn, C., Goldberg, K. (2021). Recovery RL: Safe reinforcement learning with learned recovery zones. *IEEE RA-L*.
- Todorov, E., Erez, T., Tassa, Y. (2012). MuJoCo: A physics engine for model-based control. *IROS*.
- Yang, C., Yuan, K., Merkt, W., Komura, T., Vijayakumar, S., Li, Z. (2018). Learning whole-body motor skills for humanoids. *IEEE-RAS Humanoids*.
- Zakka, K., et al. (2025). MuJoCo Playground. *arXiv:2502.08844*.
