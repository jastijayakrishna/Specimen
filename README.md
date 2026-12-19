# Specimen: a frozen humanoid walker that learns to recover from its own falls

**Jaya Krishna J** · Independent robotics research

[![Research artifact](https://github.com/jastijayakrishna/Specimen/actions/workflows/research-artifact.yml/badge.svg?branch=main)](https://github.com/jastijayakrishna/Specimen/actions/workflows/research-artifact.yml)

**With its walker frozen, a Unitree H1 learned joint moves from its own simulated falls that cut falls from 29%, with an already-tuned recovery, to 14% on 512 fresh pushes, under noisy sensors.** Each test was written down before it ran.

[![One H1 push under realistic sensing, played three ways from the same state at the gyro alarm: doing nothing falls, the knob response falls, the knob response with learned joint moves stays up.](report/h1_moves.gif)](report/h1_moves.gif)

*One H1 push under realistic sensing, replayed three ways from the same state at the alarm. The push is the first test seed on which only the learned moves stay up; of 512 test pushes, the learned moves saved 94 that the knob response lost and lost 14 that it saved.*

In numbers, each on fresh pushes under noisy sensing:

- **Learned leg moves,** on top of a tuned recovery: H1 falls 29% → 14%. They still hold with the H1's motor torque limits (30% → 14%) and torque-speed limits (29% → 17%), nothing retrained.
- **Against retraining the walker** with the same budget: evolution strategies tied the add-on (82 against 82) but more than doubled the error of its normal walking; PPO, the walker's own training algorithm, fell less often than the add-on (140 against 169 of 1,024, p 0.050) and raised that error by only 7%. The two combine: learned on top of the PPO-retrained walker, the moves cut its falls 145 → 108 of 1,024 (p 2 × 10⁻⁵).
- **Whole recovery system** (a recovery chosen per push, then a second one if the robot still leans): H1 falls 30.1% → 23.2% of 2,048.
- **New situations, same recipe:** a slippery floor where no six-knob recovery helped, G1 falls 63% → 46%; arms freed from the torso, 10.2% → 6.8%.
- **A hidden 12 kg load and a weak knee,** noticed from the robot's own walking and corrected for.
- **A 32-second walking self-check for hidden damage.** Most simulated leg faults that make a robot fall more often under pushes never show in quiet walking (H1 57%, G1 86%). Looked up against a library of simulated faults, 32 s of the robot's own quiet walking found 68 of 74 such hidden faults on fresh faults of both robots, and flagged no healthy robot built exactly to the model. Healthy robots with a different floor, slope or masses were not flagged either. A payload was, on the G1, until the library also held harmless changes (1% flagged on fresh robots). [Summary](report/hidden-fragility.md) [Stage ST-F](report/notes.md#stage-st-f-results-resultsfresh-faultsjson-fresh-faults-read-once)
- **Failures fixed, not hidden:** under a 20 ms motor delay the learned parts first made things worse (56% → 63%); relearned with the delay, the moves cut falls 58% → 44%. [Every failure, its cause and its fix](report/failures-and-fixes.md).

## 1. Question and motivation

Walkers like Unitree's are trained with reinforcement learning in a GPU simulator, at a scale and with a reward their users usually cannot reproduce. Retraining such a walker for a new skill changes every step of every walk. The alternative tested here is an add-on: the walker stays frozen, and a small learned layer acts only after an alarm says the robot was pushed.

- **It is the asset one is given.** Only the exported policy exists here; its training environment, reward and scale belong to Isaac Gym. A lab running a vendor's or a certified controller is in the same position.
- **Normal walking is untouched by construction.** The add-on acts only after an alarm. Retraining the walker with evolution strategies and the same budget matched the add-on's push recovery but more than doubled its quiet-walk tracking error; PPO retraining raised it 7% and fell about as often (Result 6).
- **Parts carry across bodies.** The alarm moved from the G1 to the H1 after recalibration; the recovery did not (Result 2).

## 2. Setup

- **Robots and walkers.** Unitree G1 and H1 LSTM walking policies from `unitree_rl_gym`, trained in Isaac Gym and run here in MuJoCo, so every result is sim-to-sim. The walker weights never change.
- **Pushes.** 200 ms forces or velocity kicks at a random time, direction and strength, on flat ground; the robot has 10 s to stay up.
- **Realistic sensing** (used from Result 3 on): foot contact estimated from joint data instead of read from the simulator, sensor noise at the level the walkers were trained with, and an alarm that uses only the gyro.
- **No demonstrations or recovery datasets.** Everything learned comes from simulated practice pushes and whether the robot fell.

## 3. Method

```mermaid
flowchart LR
    S[Sensors: joint encoders, IMU,<br>estimated foot contact] --> W[Frozen LSTM walker]
    W -- joint targets --> SUM((+))
    SUM --> PD[PD control<br>gains × stiffness] --> R[Robot in MuJoCo]
    R --> S
    S --> A{Gyro alarm}
    A -- alarm --> C[Learned choice of<br>one of 8 recoveries]
    C --> K[Recovery for 1.5–3 s, then eased off:<br>walk with the felt push, faster gait clock,<br>stiffer joints]
    K -- command, gait clock --> W
    K -- stiffness --> PD
    A -- alarm --> J[Learned joint offsets<br>±0.25 rad for 1.5 s]
    J --> SUM
```

- **Alarm.** A gyro threshold, calibrated per robot so that 3 of 60 quiet walks cross it. Calibrating needs no falls.
- **Recovery.** Six numbers: how much of the felt push velocity becomes the walking command (forward, sideways), the gait clock's pace, a stiffness factor on the PD gains, how long to hold, how long to ease back. Found by Thompson sampling over practice pushes, and adopted only if it beats doing nothing on 500 further pushes. [`self_found.py`](robot/self_found.py)
- **Choice.** A small network ensemble trained on every recovery's practice outcomes predicts, from what the robot senses at the alarm, which recovery is least likely to fall. [`selector.py`](robot/selector.py)
- **Switching only on clear evidence.** The choice leaves the default recovery only if its predicted chance of a fall is lower by more than 0.05, a margin chosen on practice. [`gate.py`](robot/gate.py)
- **A second recovery.** Once the first recovery hands control back, the default recovery runs once more if the robot's sensed lean passes the level 3 of 60 quiet walks reach. [`second_recovery.py`](robot/second_recovery.py)
- **New moves.** A 16-unit network reads joint angles and speeds, the IMU and the felt velocity, and adds up to ±0.25 rad to each leg joint's target for 1.5 s after the alarm. Trained by evolution strategies. The same recipe trains arm moves on the G1 and moves for a slippery floor. [`new_moves.py`](robot/new_moves.py)
- **Noticing change.** After 1 s of walking, a network reads the robot's own walking signals and chooses a joint-gain correction and a recovery. [`notice.py`](robot/notice.py)

Words used below: the *knob response* is the best searched recovery (`realistic_0`); *hand-back* is the moment a recovery has fully eased off and the walker is alone in control again; *saved / caused* counts the pushes where only one of the two compared options fell; *realistic* means estimated foot contact, training-level sensor noise and the gyro alarm.

## 4. How each claim is tested

- **Pre-registered.** Seeds, sample size, comparison and success rule were committed to the [experiment log](report/notes.md) before each run. Results are read once.
- **Fresh pushes.** Test seeds never overlap practice or earlier tests; a test checks this.
- **Paired.** Every option is replayed from the same saved simulator state at the same alarm, so differences come from the response, not the push. Judged by exact McNemar or Fisher tests, Bonferroni-corrected when a stage makes several comparisons.
- **Failures stay in.** When a test missed its rule, the cause was diagnosed on practice data only and the fix tested on new fresh pushes. [Each failure, its cause, its fix and a clip of it](report/failures-and-fixes.md).

## 5. Results

| What the robot learned | Robot, setting | Fresh test pushes | Falls before | Falls after | Saved / caused | Verdict |
|---|---|---:|---:|---:|---:|---|
| **1. A recovery that steers the walker** | | | | | | |
| A recovery (6 numbers, trial and error) | G1, exact contact | 600 | 45.8% (275) | 15.3–19.2% (92–115) | | Met; hand-written best 20.8% |
| | H1, exact contact | 600 | 42.2% (253) | 16.3–20.0% (98–120) | | Met; hand-written best 30.3% |
| The same, realistic sensing | G1 | 256 | 41.4% (106) | 9.0–11.3% (23–29) | | Met; hand-written best 18.0%, tied at other forces |
| | H1 | 256 | 73.8% (189) | 31.6–45.7% (81–117) | | Met; hand-written best 56.6% |
| The same search on a walker from another team and toolchain | Booster T1 (MuJoCo Playground, Brax PPO, MLP), realistic | 600 | 63.3% (380), do nothing | 32.3–36.7% (194–220) | 190 / 4 (best) | Met: all three searches adopted a recovery. [Stage T1](report/notes.md#stage-t1-results-resultst1json-fresh-seeds-read-once) |
| Learned joint moves on that walker (Stage P recipe, unchanged) | Booster T1, realistic | 512 | 34.8% (178), knob response | **27.9% (143)** | 36 / 1 | Met, p 6 × 10⁻¹⁰. [Stage T1b](report/notes.md#stage-t1b-results-resultsnew-movesjson-fresh-seeds-read-once) |
| | Playground G1; Berkeley Humanoid, realistic | 512 each | 30.5% (156); 33.4% (171), knob response | **23.8% (122); 17.2% (88)** | 35 / 1; 92 / 9 | Met on both, p 1 × 10⁻⁹ and 2 × 10⁻¹⁸. [Stage T4](report/notes.md#stage-t4-results-resultsnew-movesjson-fresh-seeds-read-once) |
| | Unitree G1 (MuJoCo Playground), realistic | 600 | 46.7% (280), do nothing | 26.3–28.7% (158–172) | 129 / 7 (best) | Met. [Stage T2](report/notes.md#stages-t2-and-t3-results-resultspg_g1json-resultsbhjson-fresh-seeds-read-once) |
| | Berkeley Humanoid (MuJoCo Playground), realistic | 600 | 86.5% (519), do nothing | 71.7–77.8% (430–467) | 93 / 4 (best) | Met, a smaller gain at a push harder than intended. [Stage T3](report/notes.md#stages-t2-and-t3-results-resultspg_g1json-resultsbhjson-fresh-seeds-read-once) |
| | Berkeley Humanoid, finer screen (push near the half-fall point) | 600 | 57.8% (347), do nothing | **32.0–33.7% (192–202)** | 164 / 9 (best) | Met, p 5 × 10⁻³⁸: the earlier small gain came from the too-hard push. [Stage T3b](report/notes.md#stage-t3b-results-resultsbh2json-fresh-seeds-read-once) |
| **2. Which recovery fits each push** | | | | | | |
| Which recovery fits each push | H1, realistic | 2,048 | 31.5% (645), best single | 25.3% (518) | 219 / 92 | Met after a failed first test (needed 4× the practice) |
| The same choice, switching only on clear evidence | H1, realistic | 2,048 | 29.6% (607), best single | 24.9% (509) | 139 / 41 | Met: caused falls halved (81 → 41) at no cost in total falls (504 ungated). [Stage V](report/notes.md#stage-v-results-resultsgatejson-fresh-seeds-read-once) |
| A second recovery when the robot still leans after the first lets go | H1, realistic | 2,048 | 24.7% (506), gated choice | 23.2% (475) | 33 / 2 | Met; also for the best single recovery (616 → 600, 19 / 3). [Stage Z](report/notes.md#stage-z-results-resultssecond-recoveryjson-fresh-seeds-read-once) |
| **3. New joint-level moves** | | | | | | |
| New joint-level moves | H1, realistic | 512 | 29.3% (150), best recovery | 13.7% (70) | 94 / 14 | Met |
| The same moves against retraining the walker itself | H1, realistic | 512 | 16.0% (82), retrained walker | 16.0% (82) | 65 / 65 | Tie; retraining doubled quiet-walk tracking error |
| The same moves against retraining the walker with PPO | H1, realistic | 1,024 | 13.7% (140), PPO-retrained walker | 16.5% (169) | 88 / 117 | **Neither (p 0.050); PPO numerically better**, and it raised quiet-walk tracking error only 7% (0.182 → 0.194 m/s). An exploratory repeat on 400 more fresh 1.5 m/s pushes went the other way (58 vs 63, p 0.65): about equal. [Stage Q2](report/notes.md#stage-q2-results-resultsppojson-fresh-seeds-read-once), [repeat](report/notes.md#stage-q2-follow-up-exploratory-not-pre-registered-is-ppo-really-better-than-the-add-on) |
| The moves learned on top of the PPO-retrained walker | H1, realistic | 1,024 | 14.2% (145), PPO-retrained walker + knob response | **10.5% (108)** | 56 / 19 | Met, p 2 × 10⁻⁵: retraining and the add-on combine. Stage P's moves, learned on the shipped walker and unchanged, gave 115 (64 / 34). [Stage Q3](report/notes.md#stage-q3-results-resultsppo-movesjson-fresh-seeds-read-once) |
| Arm moves: the arms freed and swung to keep balance | G1, realistic | 1,021 | 10.2% (104), knob response | 6.8% (69) | 58 / 23 | Met. [Stage W](report/notes.md#stage-w-results-resultsarm-movesjson-fresh-seeds-read-once) |
| Joint moves learned on a slippery floor (friction 0.35) | G1, realistic | 1,019 | 62.8% (640), knob response | 45.8% (467) | 222 / 49 | Met: the first remedy for the floor. [Stage SF](report/notes.md#stage-sf-results-resultsslip-movesjson-fresh-seeds-read-once) |
| **4. Noticing hidden changes** | | | | | | |
| Notice a hidden load, slippery floor or weak motor, and correct for it | G1, realistic | 2,400 | 49.3% (1,183), best single | 46.3% (1,110) | 146 / 73 | Met after an underpowered first test; it learned to sense the load only |
| The same, given a remedy for a weak knee under load | G1, realistic | 2,400 | 46.7% (1,121), without the remedy | 45.2% (1,084) | 115 / 78 | Met; the gain is all in loaded episodes with a weak knee (436 → 394). [Stage O3](report/notes.md#stage-o3-results-resultskneejson-fresh-seeds-read-once) |
| The same, given the slippery floor's joint moves | G1, realistic | 2,400 | 42.9% (1,030), without the moves | 41.0% (984) | 158 / 112 | Met, p 0.006; a small gain, all on the slippery floor without the load (388 → 340). [Stage O4](report/notes.md#stage-o4-results-resultsnotice-movesjson-fresh-seeds-read-once) |
| **5. Real-robot effects, nothing retrained, then fixed** | | | | | | |
| Both, torques clamped to the H1's rated limits (not retrained) | H1, realistic | 2,048 | 30.4% (622) | choice 25.1% (515); moves 13.9% (285) | 197 / 90; 392 / 55 | Met |
| Both, also with each motor's torque-speed limit (not retrained) | H1, realistic | 2,048 | 29.3% (600) | choice 25.4% (520); moves 16.7% (342) | 166 / 86; 329 / 71 | Met. [Stage SL](report/notes.md#stage-sl-results-resultsspeedjson-fresh-seeds-read-once) |
| Both, torque limits and a 20 ms actuation delay (not retrained) | H1, realistic | 2,048 | 56.4% (1,156) | choice 62.9% (1,288); moves 63.0% (1,289) | 62 / 194; 244 / 377 | **Not met: both caused more falls than they prevented** |
| The moves learned again with the delay | H1, realistic, torque limits and 20 ms delay | 2,048 | 58.1% (1,189), knob response | 43.6% (892) | 422 / 125 | Met. [Stage U](report/notes.md#stage-u-results-resultsdelay-movesjson-fresh-seeds-read-once) |
| One network of moves practised both with and without the delay | H1, realistic, torque limits | 2,048 + 2,048 | 57.9% / 33.3% (1,185 / 681), knob response | 47.7% / 17.5% (977 / 359) | 380 / 172; 426 / 104 | Met in both settings; slightly behind each specialist (913, 320). [Stage Y](report/notes.md#stage-y-results-resultsmixed-movesjson-fresh-seeds-read-once) |
| The choice learned again with the delay, gated | H1, realistic, torque limits and 20 ms delay | 2,048 | 57.7% (1,181), best single | 57.7% (1,181) | 0 / 0 | Not met: a tie. The harm is gone (194 caused before, none now), but the menu offers nothing better under the delay. [Stage X](report/notes.md#stage-x-results-resultsdelay-choicejson-fresh-seeds-read-once) |

"Before" is the comparison each test was set against; "saved / caused" counts pushes where only one of the two fell. 7–43% of pushes fall on some replays and stand on others when only the sensor-noise stream changes, and only 1–10% with exact sensors ([Stage CF](report/notes.md#stage-cf-results-resultscoin-flipjson-fresh-seeds-read-once)), so caused falls are expected even from a better controller; the net count is the measure. Each test uses its own fresh, non-overlapping push seeds, so the same option's count differs slightly between rows (Stage P's moves fall on 70 of 512, Stage Q's test of the same moves on 82 of 512).

<details>
<summary><b>Each result in detail</b></summary>

1. **A searched recovery halves falls on both robots, by stepping faster and stiffening.** The adopted recoveries run the gait clock 1.6–2.5× faster, partly walk with the push, and stiffen the joints by up to 1.9× for 1.5–3 s before easing back: like a capture-point step, they put a foot under the centre of mass sooner. Turning off one knob at a time shows the clock and the stiffness do most of the work (G1 falls 102 → 225 with either off; H1 97 → 287 without the clock, 118 without the stiffness). The hand-written baselines are single guesses held for 1 s. A linear REINFORCE residual with the same 2,000 binary outcomes did no better, but REINFORCE is high-variance with a binary reward, so this is a weak baseline. [Ablation and baselines](report/claim.md)
2. **The alarm transfers across bodies; the recovery does not.** The same alarm worked on the H1 after recalibrating its threshold, but the G1's best recovery raised H1 falls from 190 to 236. Each body needs its own search. [Cross-body test](report/notes.md#stage-f-results-resultsh1json-fresh-seeds-read-once)
3. **The search still works under realistic sensing, and it can stay in the easy simulator.** All six searches adopted a recovery, and each had fewer test falls than the hand-written one at the test force; at two other forces the G1's only tie it. Recoveries found with exact sensing and only confirmed under realistic sensing were all adopted, at 135–179 practice falls each against 437–634 for a new search. [Results](report/realistic-search.md)
4. **The robot learns which recovery fits each push, once it switches only on clear evidence and checks itself after hand-back.** With 2,000 practice pushes the choice was no better than the best single recovery (139 vs 151 of 512, p 0.20); with 8,000 it cut falls from 645 to 518 of 2,048 fresh pushes (p 4 × 10⁻¹³). It also fell on 92 pushes the single recovery survived. Giving the walker fresh memory at hand-back did not explain them (19 of 2,048 outcomes changed, 11 / 8); switching only when the predicted fall chance is lower by more than 0.05 halved them (81 → 41, p 2 × 10⁻¹²) with total falls unchanged (509 against 504). The falls left after hand-back came slowly, about 0.9 s later, with no gyro spike but with a lean the robot senses; running the default recovery once more when that lean passes its quiet-walk level cut falls from 506 to 475 (33 saved / 2 caused, p 4 × 10⁻⁸). On those 2,048 fresh pushes the whole system falls on 23.2%, against 30.1% for the best single recovery alone. [First choice](report/notes.md#stage-n2-results-resultsselector-n2json-fresh-seeds-read-once), [hand-back test](report/notes.md#stage-t-results-resultshandbackjson-fresh-seeds-read-once), [gate](report/notes.md#stage-v-results-resultsgatejson-fresh-seeds-read-once), [second recovery](report/notes.md#stage-z-results-resultssecond-recoveryjson-fresh-seeds-read-once)
5. **Learned joint-level moves halve the H1's remaining falls, by crouching and widening its stance.** Evolution strategies trained the network from 800 practice push scenarios: 80 generations × 48 candidates × 60 pushes, **230,400 simulated recoveries** (the same recipe on the G1's slippery floor took 3.4 hours on a laptop CPU, with no GPU). On 512 fresh pushes, falls went from 150 to 70 (p 1 × 10⁻¹⁵). Its moves bend both knees about 0.1 rad and roll both hips outward, which lowers the pelvis about 5 cm and widens the stance about 14 cm over the 1.5 s: a lower centre of mass over a wider base. [Results](report/notes.md#stage-p-results-resultsnew-movesjson-fresh-seeds-read-once)
6. **The learned moves tie retraining the walker with evolution strategies, fall slightly short of PPO retraining but add to it, and react to the push.** Retrained with PPO, its own training algorithm, and the same budget, the walker fell less often than with the add-on (140 vs 169 of 1,024; p 0.050, so "neither" by the rule fixed in advance), and its quiet-walk tracking error rose only 7%. [Stage Q2](report/notes.md#stage-q2-results-resultsppojson-fresh-seeds-read-once) Learned again on top of the PPO-retrained walker, the moves cut its falls from 145 to 108 of 1,024 fresh pushes (56 saved / 19 caused, p 2 × 10⁻⁵); Stage P's moves, learned on the shipped walker and unchanged, did about as well (115); on 1,024 more fresh pushes they did not (123 against the knob response's 131, p 0.48), and on the evolution-strategies walker they nearly doubled its falls (149 → 278): learned moves belong to the walker they were learned on ([Stage RT](report/notes.md#stage-rt-results-resultsreflex-transferjson-fresh-seeds-read-once)). [Stage Q3](report/notes.md#stage-q3-results-resultsppo-movesjson-fresh-seeds-read-once) On 512 fresh H1 pushes, the same evolution strategies and budget applied to the walker's own actor layers (2,410 numbers) gave exactly as many falls as the add-on (82 vs 82; 65 saved and 65 caused each way), but the retrained walker's velocity tracking error on quiet walks more than doubled (0.18 → 0.40 m/s); the add-on cannot change quiet walking. Replayed as a fixed trajectory, the moves kept little of their gain (139 falls against 82, p 2 × 10⁻¹⁰), so they respond to each push. A six-gain hip-and-ankle feedback tuned by random search did worse than no moves at all (169 vs 146), so beating it is a weak result. [Results](report/notes.md#stage-q-results-resultsbaselinesjson-fresh-seeds-read-once)
7. **The same recipe learns moves for situations the walker was never trained for: free arms and a slippery floor.** The G1's walker was trained with its arms welded to its torso. Freed (shoulders and elbows) and held at rest, they barely change its falls (36 against 37 of 100 checking pushes); a network trained to move them for 1.5 s after the alarm swings both arms out to the sides, about 1.1–1.2 rad of shoulder roll at the peak, and cut falls from 104 to 69 of the 1,021 fresh pushes that raised the alarm (58 saved / 23 caused, p 1 × 10⁻⁴). On a slippery floor (friction 0.35) pushes nearly quadruple the G1's falls, and none of 48 recoveries from a wider six-knob box did better than picking the best of 48 by chance; leg moves practised on that floor cut falls from 640 to 467 of 1,019 fresh pushes (222 saved / 49 caused, p 2 × 10⁻²⁷). [Arms](report/notes.md#stage-w-results-resultsarm-movesjson-fresh-seeds-read-once), [slippery floor](report/notes.md#stage-sf-results-resultsslip-movesjson-fresh-seeds-read-once)
8. **The robot notices a hidden load and a weak knee from its own walking and corrects for them.** Each G1 episode hides a 12 kg load or not, a slippery floor or not, and a weakened knee motor or not. After 1 s of walking, the learned correction cut falls against the best single choice from 1,183 to 1,110 of 2,400 fresh episodes (p 9 × 10⁻⁷), as well as a policy told the hidden condition (1,115). It raised its gains more when loaded on 1,244 of 1,249 loaded episodes and less on 1,150 of 1,151 unloaded ones. The weak knee only mattered under load, where the menu could not combine the knee's fix with the load's; given that combination, falls went from 1,121 to 1,084 (p 0.009), all of it in loaded episodes with a weak knee (436 → 394). None of its gain corrections helps on the slippery floor. Given the floor's moves (Result 7) as a choice, falls went from 1,030 to 984 of 2,400 (p 0.006), all on the slippery floor without the load; with the load the moves do not help. The first test, 600 episodes, was too small (267 vs 281, p 0.15). [Load](report/notes.md#stage-o2-results-resultsnotice-o2json-fresh-seeds-read-once), [weak knee](report/notes.md#stage-o3-results-resultskneejson-fresh-seeds-read-once)

</details>

## 6. Real-world issues: what was tested

| Issue on a real robot | What was done | Result |
|---|---|---|
| No foot force sensors | Contact estimated from joint data | All learned results above hold with it |
| Sensor noise | Noise at the walkers' training level on every reading | Results hold; it broke the faster velocity alarm (below) |
| Which alarm survives real sensing | Paired four-condition study: exact or estimated contact × noise or none, velocity alarm vs gyro | **Negative.** With exact forces the velocity alarm beat the gyro (G1 102 vs 128 falls, H1 97 vs 147); with noise and estimated contact the gyro won (G1 32 vs 71, H1 78 vs 120 of 256). Noise delayed the H1 velocity alarm from 60 to 360 ms. [Study](report/sensor-factorial.md) |
| Motor torque limits | Torques clamped to the H1's URDF limits, nothing retrained | Choice and moves both still met their rules on 2,048 fresh pushes. Unclamped, every option asks for about 2× the rated torque after a hard push. [Stage R](report/notes.md#stage-r-results-resultslimitsjson-fresh-seeds-read-once) |
| Joint speed limits | Each leg motor on its torque-speed line up to the URDF speed limit, on top of the torque limits; nothing retrained | Choice and moves both still met their rules on 2,048 fresh pushes (best single 600 falls; choice 520; moves 342). Unlimited, the walker asks for about 2× the rated speeds; limited, it still walks (0 of 60 quiet falls). [Stage SL](report/notes.md#stage-sl-results-resultsspeedjson-fresh-seeds-read-once) |
| Hidden changes: load, slippery floor, weak motor | Hidden per episode | Load and, given a combined correction, weak knee noticed and corrected; the floor's joint moves (Result 7), once on the menu, help only without the load (Result 8) |
| Hidden damage: weak or stiff knee | One left-knee change at a time on the G1 and H1: strength 0.8 to 0.2, or friction 0.25 to 2× the knee's mean torque; 512 pushes and 60 quiet walks per level | Five levels raise push falls (up to 34%) yet never fell in 60 quiet walks, so the owner cannot see them. The robot's own velocity tracking and joint target gaps reveal all of them, and point to the left knee in 9 of 11 flagged levels. [Stage DV](report/notes.md#stage-dv-results-resultshidden-damagejson-fresh-seeds-read-once) |
| Hidden damage at any leg joint | 216 random one-joint faults per robot (torque 0.3–1×, or friction up to 2× the joint's mean torque), 160 pushes and 24 quiet walks each; then 240 fresh faults per robot looked up against them | Hidden danger is common: 36 of 63 dangerous H1 faults and 80 of 93 G1 faults never fell in quiet walking. A 5-nearest look-up of 32 s of quiet walking in the simulated-fault library ranks fresh faults' danger at Spearman 0.62 (H1) and 0.77 (G1), finds 14 of 14 and 54 of 60 hidden dangerous faults, and flags no healthy robot; it also flags about a quarter of harmless faults. [Stage ST](report/notes.md#stage-st-results-resultsstethoscopejson-fresh-seeds-read-once), [Stage ST-F](report/notes.md#stage-st-f-results-resultsfresh-faultsjson-fresh-faults-read-once) |
| Encoder calibration error | 216 one-joint encoder offsets per robot, uniform on ±0.2 rad, judged as above | Hidden danger again: 47 of 70 dangerous H1 offsets and 20 of 38 G1 offsets never fell in quiet walking. Looked up among the other offsets, 32 s rank them at 0.83 (H1) and 0.73 (G1), finding 45 of 47 and 16 of 20 with no healthy robot flagged; a library without offsets ranks them at only 0.33–0.35. [Stage CO](report/notes.md#stage-co-results-resultscalibrationjson-fresh-seeds-read-once) |
| A different body | Alarm and recovery moved from G1 to H1 | Alarm transfers after recalibration; recovery does not (Result 2) |
| Practice cost | Counted | Joint moves: 230,400 simulated recoveries, about 3.4 hours on a laptop CPU; 60% of the gain after 28,800. Confirming a carried-over recovery: about 150 falls |
| Control delay | Joint targets reach the motors 20 ms late, on top of the torque limits; first nothing retrained, then the moves learned again with the delay | **Negative, then fixed.** Not retrained, both learned parts caused more falls than they prevented (choice 1,288 and moves 1,289 against the knob response's 1,156, of 2,048). The knob response alone still cut falls from 1,626. **Fixed by learning the moves with the delay:** 892 falls against the knob response's 1,189 of 2,048 fresh pushes (p 1 × 10⁻³⁸). One network practised in turn with and without the delay helps in both settings ([Stage Y](report/notes.md#stage-y-results-resultsmixed-movesjson-fresh-seeds-read-once)). An exploratory check found the delay itself, not the later alarm it causes, to blame. [Stage S](report/notes.md#stage-s-results-resultsdelayjson-fresh-seeds-read-once), [Stage U](report/notes.md#stage-u-results-resultsdelay-movesjson-fresh-seeds-read-once) |
| Sensor delay | Not tested | |
| Real hardware | Not done | |

## 7. Related work

The ingredients are well known: capture-point stepping, residual policies, Thompson sampling and evolution strategies. What this project tests is whether they can make a frozen humanoid walker recover from pushes under realistic sensing, motor limits and actuation delay, judged by pre-registered paired replays with every failure kept in the record.

- Push recovery by stepping (capture point, Pratt et al., 2006) and learned whole-body recovery (Yang et al., 2018).
- Learned corrections on top of a fixed controller: residual policy learning (Silver et al., 2018; Johannink et al., 2019).
- Fall prediction (Kalyanakrishnan and Goswami, 2011).
- Walkers made robust by training with pushes and randomised dynamics (Rudin et al., 2022, the training framework `unitree_rl_gym` builds on), and adapting to hidden changes from recent sensing (rapid motor adaptation, Kumar et al., 2021).
- Learning that steps in only near failure: a shield that overrides unsafe actions (Alshiekh et al., 2018), and Recovery RL, which hands control to a learned recovery policy when a learned risk estimate is high (Thananjeyan et al., 2021).
- Evolution strategies (Salimans et al., 2017).

## 8. Limits and next steps

- **Simulation only.** Isaac Gym-trained policies run in MuJoCo. On hardware, the first step is cheap and safe: calibrate the gyro alarm on quiet walks, which needs no falls; then carry recoveries learned in simulation over and only confirm them in a harness ([Stage L](report/notes.md#stage-l-results-resultsrealistic-searchjson-under-carry_over-fresh-seeds-read-once)).
- **Practice cost.** No real robot practises 230,400 times, though in simulation that is about 3.4 hours on a laptop CPU. The plan is to learn in simulation with randomised dynamics, then measure how few hardware trials keep the gain.
- **Delay.** Moves learned without delay hurt under a 20 ms actuation delay; learned with it they help under it. One network practised in both settings helps in both, slightly less than each specialist. Delays other than 0 and 20 ms are untested.
- **Arms.** G1 only, at one push force where the knob response already falls on only 10% of pushes; the arm network reads no arm sensors, and arms together with leg moves are untested.
- **Untested real-world effects.** Sensor delay, terrain and measured (not scripted) pushes.
- **Walkers from other teams.** The six-knob search carried, unchanged, to three MuJoCo Playground walkers trained with other tools (Booster T1, Unitree G1, Berkeley Humanoid; Stages T1–T3). The learned joint moves carried to all three: falls 178 → 143 on the T1, 156 → 122 on the G1 and 171 → 88 on the Berkeley Humanoid, of 512 each (Stages T1b, T4).
- **Noticing is limited by the available corrections.** Even a policy told the condition gained little on the slippery floor. Joint moves practised on that floor help there, and the learner uses them, but not under a load (Stage O4).
- **Learned moves are tied to their walker.** On three H1 walkers from Unitree's weights, every set of moves helped the shipped walker, but only 2 of 6 transfers between walkers helped, and one doubled falls (Stage RT).
- **The self-check is simulated faults only:** torque loss, friction and encoder offsets, at one push strength, for the walker without a recovery; it flags about a quarter of harmless faults.
- **Hand-chosen spaces.** The recovery searches a six-number space chosen by hand; the joint moves are bounded to ±0.25 rad for 1.5 s.

Nine side studies, designed after the main results or scored on pushes already used, are not confirmatory; most are nulls or partial. [All of them, with their numbers](report/exploratory.md).

## 9. Reproduce

From the repository root with the project's Python environment active ([setup](report/reproduce.md#replay-one-published-pair-on-a-cpu)):

```bash
python replay.py               # G1; add h1 for the H1 trial
python replay.py --watch       # open the live 3D MuJoCo viewer
python -m robot.watch --robot h1 --seed 847000 --mishap force --strength 1.5 --noise 1 --estimated-contact --trigger gyro --action learned   # the final system on a published test push
python -m pytest               # fast tests
python -m pytest -m ""         # everything (about 20 min on a laptop CPU): also rebuilds every main result from its saved trials and re-simulates sample pushes from most stages
```

Each replay checks the alarm timing and both outcomes against the published trial. [Full setup and run commands](report/reproduce.md)

| Path | Contents |
|---|---|
| [`robot/walker.py`](robot/walker.py) | The frozen Unitree walker in MuJoCo: sensing, noise, mishaps, the fall rule, exact save and restore |
| [`robot/core.py`](robot/core.py) | What every stage shares: responses, pushes and forces, the walk to the gyro alarm, a response from it, quiet walks |
| [`robot/alarm.py`](robot/alarm.py), [`robot/sensors.py`](robot/sensors.py) | Alarm persistence and thresholds; streaming alarms and foot contact from joint torque |
| [`robot/stats.py`](robot/stats.py), [`robot/evolve.py`](robot/evolve.py) | Paired comparison (exact McNemar, bootstrap); evolution strategies that resume exactly |
| `robot/<stage>.py` | One file per stage, its protocol fixed beforehand in [`report/notes.md`](report/notes.md) |
| [`results/`](results/) | Saved outcomes and trial data |
| [`report/`](report/) | Experiment log, write-ups, figures and video |
| [`tests/`](tests/) | Tests |
