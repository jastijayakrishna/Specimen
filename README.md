# Specimen: a frozen humanoid walker that learns to recover from its own falls

**Jaya Krishna J** · Independent robotics research

[![Research artifact](https://github.com/jastijayakrishna/Specimen/actions/workflows/research-artifact.yml/badge.svg?branch=main)](https://github.com/jastijayakrishna/Specimen/actions/workflows/research-artifact.yml)

**With its walker frozen, a Unitree H1 learned joint moves from its own simulated falls that cut falls from 29% (its best recovery without them) to 14% on 512 fresh pushes, under noisy sensors.** Each test was written down before it ran.

[![One H1 push under realistic sensing, played three ways from the same state at the gyro alarm: doing nothing falls, the knob response falls, the knob response with learned joint moves stays up.](report/h1_moves.gif)](report/h1_moves.gif)

*One H1 push under realistic sensing, replayed three ways from the same state at the alarm. The push is the first test seed on which only the learned moves stay up; of 512 test pushes, the learned moves saved 94 that the knob response lost and lost 14 that it saved.*

## Abstract

A pretrained walking policy is often a fixed asset: trained elsewhere, at a scale its user cannot repeat, and trusted because it is not touched. This project asks whether a humanoid can keep that policy frozen and learn, only from its own simulated falls, to stop falling when pushed. On the Unitree G1 and H1 walkers in MuJoCo, the robot learns four things: **a recovery** to run when a gyro alarm fires, **which recovery fits each push**, **new joint-level moves** no person designed, and **whether it carries a hidden load**, correcting its joint gains to match. Each was judged by a test written down and committed before it ran, on fresh pushes, with every option replayed from the same saved simulator state. Under noisy sensors and estimated foot contact, the learned moves cut H1 falls from 29% to 14%, the result held with torques clamped to the H1's rated limits, and retraining the walker itself with the same budget did no better while degrading its normal walking. With a 20 ms actuation delay added, the moves learned without delay made things worse; learned again with the delay, they cut falls under it from 58% to 44%. With its welded arms freed, the G1 learned to swing them out to the sides after a push, cutting falls from 10.2% to 6.8%. Two first tests failed, as did a faster push detector, which lost to a plain gyro threshold once sensors were noisy, and a test of why recoveries fall after handing control back; all are reported.

## 1. Question and motivation

Walkers like Unitree's are trained with reinforcement learning in a GPU simulator, at a scale and with a reward their users usually cannot reproduce. Retraining such a walker for a new skill changes every step of every walk. The alternative tested here is an add-on: the walker stays frozen, and a small learned layer acts only after an alarm says the robot was pushed.

- **It is the asset one is given.** Only the exported policy exists here; its training environment, reward and scale belong to Isaac Gym. A lab running a vendor's or a certified controller is in the same position.
- **Normal walking is untouched by construction.** The add-on acts only after an alarm. Retraining the walker with the same budget matched the add-on's push recovery but more than doubled its quiet-walk tracking error (Result 7).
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
- **New moves.** A 16-unit network reads joint angles and speeds, the IMU and the felt velocity, and adds up to ±0.25 rad to each leg joint's target for 1.5 s after the alarm. Trained by evolution strategies. [`new_moves.py`](robot/new_moves.py)
- **Noticing change.** After 1 s of walking, a network reads the robot's own walking signals and chooses a joint-gain correction and a recovery. [`notice.py`](robot/notice.py)

## 4. How each claim is tested

- **Pre-registered.** Seeds, sample size, comparison and success rule were committed to the [experiment log](report/notes.md) before each run. Results are read once.
- **Fresh pushes.** Test seeds never overlap practice or earlier tests; a test checks this.
- **Paired.** Every option is replayed from the same saved simulator state at the same alarm, so differences come from the response, not the push. Judged by exact McNemar or Fisher tests, Bonferroni-corrected when a stage makes several comparisons.
- **Failures stay in.** When a test missed its rule, the cause was diagnosed on practice data only and the fix tested on new fresh pushes. [Each failure, its cause, its fix and a clip of it](report/failures-and-fixes.md).

## 5. Results

| What the robot learned | Robot, setting | Fresh test pushes | Falls before | Falls after | Saved / caused | Verdict |
|---|---|---:|---:|---:|---:|---|
| A recovery (6 numbers, trial and error) | G1, exact contact | 600 | 45.8% (275) | 15.3–19.2% (92–115) | | Met; hand-written best 20.8% |
| | H1, exact contact | 600 | 42.2% (253) | 16.3–20.0% (98–120) | | Met; hand-written best 30.3% |
| The same, realistic sensing | G1 | 256 | 41.4% (106) | 9.0–11.3% (23–29) | | Met; hand-written best 18.0%, tied at other forces |
| | H1 | 256 | 73.8% (189) | 31.6–45.7% (81–117) | | Met; hand-written best 56.6% |
| Which recovery fits each push | H1, realistic | 2,048 | 31.5% (645), best single | 25.3% (518) | 219 / 92 | Met after a failed first test (needed 4× the practice) |
| The same choice, switching only on clear evidence | H1, realistic | 2,048 | 29.6% (607), best single | 24.9% (509) | 139 / 41 | Met: caused falls halved (81 → 41) at no cost in total falls (504 ungated). [Stage V](report/notes.md#stage-v-results-resultsgatejson-fresh-seeds-read-once) |
| A second recovery when the robot still leans after the first lets go | H1, realistic | 2,048 | 24.7% (506), gated choice | 23.2% (475) | 33 / 2 | Met; also for the best single recovery (616 → 600, 19 / 3). [Stage Z](report/notes.md#stage-z-results-resultssecond-recoveryjson-fresh-seeds-read-once) |
| New joint-level moves | H1, realistic | 512 | 29.3% (150), best recovery | 13.7% (70) | 94 / 14 | Met |
| The same moves against retraining the walker itself | H1, realistic | 512 | 16.0% (82), retrained walker | 16.0% (82) | 65 / 65 | Tie; retraining doubled quiet-walk tracking error |
| Both, torques clamped to the H1's rated limits (not retrained) | H1, realistic | 2,048 | 30.4% (622) | choice 25.1% (515); moves 13.9% (285) | 197 / 90; 392 / 55 | Met |
| Both, also with each motor's torque-speed limit (not retrained) | H1, realistic | 2,048 | 29.3% (600) | choice 25.4% (520); moves 16.7% (342) | 166 / 86; 329 / 71 | Met. [Stage SL](report/notes.md#stage-sl-results-resultsspeedjson-fresh-seeds-read-once) |
| Both, torque limits and a 20 ms actuation delay (not retrained) | H1, realistic | 2,048 | 56.4% (1,156) | choice 62.9% (1,288); moves 63.0% (1,289) | 62 / 194; 244 / 377 | **Not met: both caused more falls than they prevented** |
| The moves learned again with the delay | H1, realistic, torque limits and 20 ms delay | 2,048 | 58.1% (1,189), knob response | 43.6% (892) | 422 / 125 | Met. [Stage U](report/notes.md#stage-u-results-resultsdelay-movesjson-fresh-seeds-read-once) |
| One network of moves practised both with and without the delay | H1, realistic, torque limits | 2,048 + 2,048 | 57.9% / 33.3% (1,185 / 681), knob response | 47.7% / 17.5% (977 / 359) | 380 / 172; 426 / 104 | Met in both settings; slightly behind each specialist (913, 320). [Stage Y](report/notes.md#stage-y-results-resultsmixed-movesjson-fresh-seeds-read-once) |
| The choice learned again with the delay, gated | H1, realistic, torque limits and 20 ms delay | 2,048 | 57.7% (1,181), best single | 57.7% (1,181) | 0 / 0 | Not met: a tie. The harm is gone (194 caused before, none now), but the menu offers nothing better under the delay. [Stage X](report/notes.md#stage-x-results-resultsdelay-choicejson-fresh-seeds-read-once) |
| Arm moves: the arms freed and swung to keep balance | G1, realistic | 1,024 | 10.2% (104), knob response | 6.8% (69) | 58 / 23 | Met. [Stage W](report/notes.md#stage-w-results-resultsarm-movesjson-fresh-seeds-read-once) |
| Joint moves learned on a slippery floor (friction 0.35) | G1, realistic | 1,019 | 62.8% (640), knob response | 45.8% (467) | 222 / 49 | Met: the first remedy for the floor. [Stage SF](report/notes.md#stage-sf-results-resultsslip-movesjson-fresh-seeds-read-once) |
| Notice a hidden load, slippery floor or weak motor, and correct for it | G1, realistic | 2,400 | 49.3% (1,183), best single | 46.3% (1,110) | 146 / 73 | Met after an underpowered first test; it learned to sense the load only |
| The same, given a remedy for a weak knee under load | G1, realistic | 2,400 | 46.7% (1,121), without the remedy | 45.2% (1,084) | 115 / 78 | Met; the gain is all in loaded episodes with a weak knee (436 → 394). [Stage O3](report/notes.md#stage-o3-results-resultskneejson-fresh-seeds-read-once) |

"Before" is the comparison each test was set against; "saved / caused" counts pushes where only one of the two fell.

1. **A searched recovery halves falls on both robots, by stepping faster and stiffening.** The adopted recoveries run the gait clock 1.6–2.5× faster, partly walk with the push, and stiffen the joints by up to 1.9× for 1.5–3 s before easing back: like a capture-point step, they put a foot under the centre of mass sooner. Turning off one knob at a time shows the clock and the stiffness do most of the work (G1 falls 102 → 225 with either off; H1 97 → 287 without the clock, 118 without the stiffness). The hand-written baselines are single guesses held for 1 s: on the G1 a gait clock ×2, stiffness ×1.5 and half the felt velocity as command; on the H1 a clock ×1.5 with the felt velocity as command. A linear REINFORCE residual with the same 2,000 binary outcomes did no better (G1 126 / 123 / 156, H1 137 / 150 / 98 of 600), but REINFORCE is high-variance with a binary reward, so this is a weak baseline. [Ablation and baselines](report/claim.md)
2. **The alarm transfers across bodies; the recovery does not.** The same alarm worked on the H1 after recalibrating its threshold, but the G1's best recovery raised H1 falls from 190 to 236. Each body needs its own search. [Cross-body test](report/notes.md#stage-f-results-resultsh1json-fresh-seeds-read-once)
3. **The search still works under realistic sensing, and it can stay in the easy simulator.** All six searches adopted a recovery, and each had fewer test falls than the hand-written one at the test force. At two other forces the G1's searched recoveries only tie its hand-written one; the H1's stay ahead. Recoveries found with exact sensing and only confirmed under realistic sensing were all adopted, at 135–179 practice falls each against 437–634 for a new search. [Results](report/realistic-search.md)
4. **With enough practice, the robot learns which recovery fits each push, but it also causes falls.** Trained on 2,000 practice pushes, the choice was not significantly better than the best single recovery (139 vs 151 of 512, p 0.20). The same learner on 8,000 cut falls on 2,048 fresh pushes from 645 to 518 (p 4 × 10⁻¹³), using six of the eight recoveries. It also fell on 92 pushes the single recovery survived: 65 while its chosen recovery was running and 27 after control returned to the walker, while only 9 of the 219 falls it prevented came after the single recovery's hand-back. The obvious explanation, that the walker's LSTM memory is out of step after its command was overridden, was tested and not supported: giving the walker at hand-back the memory it would have formed reading its own command changed 19 of 2,048 outcomes (11 / 8, p 0.65). What did work was making the choice switch only on clear evidence: it uses another recovery only when the predicted chance of a fall is lower by more than 0.05 (chosen on practice). On 2,048 fresh pushes that halved the falls it caused (81 → 41, p 2 × 10⁻¹²) with no change in total falls (509 against 504). The falls that remained after hand-back came slowly, about 0.9 s later, with no gyro spike but with a lean the robot can sense: running the default recovery once more when its sensed lean passed the quiet-walk level cut the gated choice's falls from 506 to 475 of 2,048 fresh pushes (33 saved / 2 caused, p 4 × 10⁻⁸). [Gated choice](report/notes.md#stage-v-results-resultsgatejson-fresh-seeds-read-once) [Hand-back test](report/notes.md#stage-t-results-resultshandbackjson-fresh-seeds-read-once) [Results](report/notes.md#stage-n2-results-resultsselector-n2json-fresh-seeds-read-once)
5. **Learned joint-level moves halve the H1's remaining falls, by crouching and widening its stance.** Evolution strategies trained the network from 800 practice push scenarios: 80 generations × 48 candidates × 60 pushes, **230,400 simulated recoveries**. On 512 fresh pushes, falls went from 150 to 70 (p 1 × 10⁻¹⁵). Its moves bend both knees about 0.1 rad and roll both hips outward, which lowers the pelvis about 5 cm and widens the stance about 14 cm over the 1.5 s: a lower centre of mass over a wider base. [Results](report/notes.md#stage-p-results-resultsnew-movesjson-fresh-seeds-read-once)
6. **The robot notices a hidden load from its own walking and corrects for it; it does not notice a slippery floor or a weak knee.** Each G1 episode hides a 12 kg load or not, a slippery floor or not, and a weakened knee motor or not. The learned correction cut falls against the best single choice from 1,183 to 1,110 of 2,400 fresh episodes (p 9 × 10⁻⁷), as well as a policy told the hidden condition (1,115). It raised its gains more when loaded on 1,244 of 1,249 loaded episodes and less on 1,150 of 1,151 unloaded ones; all its gain came from not over-stiffening when unloaded. None of its corrections helps on a slippery floor or with a weak knee, and it did not try them. The weak knee only mattered under load, where the menu could not combine the knee's fix with the load's; given that combination, the learner used it and cut falls from 1,121 to 1,084 of 2,400 fresh episodes (p 0.009), all of it in loaded episodes with a weak knee. The slippery floor needs a remedy no six-knob recovery offers; joint moves practised on it cut falls from 640 to 467 of 1,019 fresh pushes (p 2 × 10⁻²⁷), though the noticing learner does not yet choose them itself. The first test, 600 episodes, was too small (267 vs 281, p 0.15). [Results](report/notes.md#stage-o2-results-resultsnotice-o2json-fresh-seeds-read-once)
7. **The learned moves tie retraining the walker itself, without its cost to normal walking, and they react to the push.** On 512 fresh H1 pushes, the same evolution strategies and budget applied to the walker's own actor layers (2,410 numbers) gave exactly as many falls as the add-on (82 vs 82; 65 saved and 65 caused each way), but the retrained walker's velocity tracking error on quiet walks more than doubled (0.18 → 0.40 m/s); the add-on cannot change quiet walking. Replayed as a fixed trajectory, the moves kept little of their gain (139 falls against 82, p 2 × 10⁻¹⁰), so they respond to each push. A six-gain hip-and-ankle feedback tuned by random search in the same joint space did worse than no moves at all (169 vs 146), so beating it (p 3 × 10⁻¹⁸) is a weak result. [Results](report/notes.md#stage-q-results-resultsbaselinesjson-fresh-seeds-read-once)
8. **The G1 learned to use its arms for balance.** The G1's walker was trained with its arms welded to its torso. Freed (shoulders and elbows, with the trained body's mass and inertia at rest) and held at rest, they barely change the walker's falls (36 against 37 of 100 checking pushes); Stage P's recipe then trained a network to move them for 1.5 s after the alarm, on top of the knob response. On 1,024 fresh pushes it cut falls from 104 to 69 (58 saved / 23 caused, p 1 × 10⁻⁴). It swings both arms out to the sides, about 1.1–1.2 rad of shoulder roll at the peak. [Results](report/notes.md#stage-w-results-resultsarm-movesjson-fresh-seeds-read-once)

## 6. Real-world issues: what was tested

| Issue on a real robot | What was done | Result |
|---|---|---|
| No foot force sensors | Contact estimated from joint data | All learned results above hold with it |
| Sensor noise | Noise at the walkers' training level on every reading | Results hold; it broke the faster velocity alarm (below) |
| Which alarm survives real sensing | Paired four-condition study: exact or estimated contact × noise or none, velocity alarm vs gyro | **Negative.** With exact forces the velocity alarm beat the gyro (G1 102 vs 128 falls, H1 97 vs 147); with noise and estimated contact the gyro won (G1 32 vs 71, H1 78 vs 120 of 256). Noise delayed the H1 velocity alarm from 60 to 360 ms. [Study](report/sensor-factorial.md) |
| Motor torque limits | Torques clamped to the H1's URDF limits, nothing retrained | Choice and moves both still met their rules on 2,048 fresh pushes. Unclamped, every option asks for about 2× the rated torque after a hard push. [Stage R](report/notes.md#stage-r-results-resultslimitsjson-fresh-seeds-read-once) |
| Joint speed limits | Each leg motor on its torque-speed line up to the URDF speed limit, on top of the torque limits; nothing retrained | Choice and moves both still met their rules on 2,048 fresh pushes (best single 600 falls; choice 520; moves 342). Unlimited, the walker asks for about 2× the rated speeds; limited, it still walks (0 of 60 quiet falls). [Stage SL](report/notes.md#stage-sl-results-resultsspeedjson-fresh-seeds-read-once) |
| Hidden changes: load, slippery floor, weak motor | Hidden per episode | Load and, given a combined correction, weak knee noticed and corrected; floor has a remedy (joint moves) the learner does not yet choose (Result 6) |
| A different body | Alarm and recovery moved from G1 to H1 | Alarm transfers after recalibration; recovery does not (Result 2) |
| Practice cost | Counted | Joint moves: 230,400 simulated recoveries; 60% of the gain after 28,800. Confirming a carried-over recovery: about 150 falls |
| Control delay | Joint targets reach the motors 20 ms late, on top of the torque limits; first nothing retrained, then the moves learned again with the delay | **Negative, then fixed.** Not retrained, both learned parts caused more falls than they prevented (choice 1,288 and moves 1,289 against the knob response's 1,156, of 2,048). The knob response alone still cut falls from 1,626. **Fixed by learning the moves with the delay:** 892 falls against the knob response's 1,189 of 2,048 fresh pushes (p 1 × 10⁻³⁸). An exploratory check found the delay itself, not the later alarm it causes, to blame. [Stage S](report/notes.md#stage-s-results-resultsdelayjson-fresh-seeds-read-once), [Stage U](report/notes.md#stage-u-results-resultsdelay-movesjson-fresh-seeds-read-once) |
| Sensor delay | Not tested | |
| Real hardware | Not done | |

## 7. Related work

None of the parts is new. What this project adds is putting them together on one frozen walker under pre-registered, paired tests, and reporting what failed.

- Push recovery by stepping (capture point, Pratt et al., 2006) and learned whole-body recovery (Yang et al., 2018).
- Learned corrections on top of a fixed controller: residual policy learning (Silver et al., 2018; Johannink et al., 2019).
- Fall prediction (Kalyanakrishnan and Goswami, 2011).
- Walkers made robust by training with pushes and randomised dynamics (Rudin et al., 2022, the source of these policies), and adapting to hidden changes from recent sensing (rapid motor adaptation, Kumar et al., 2021).
- Evolution strategies (Salimans et al., 2017).

## 8. Limits and next steps

- **Simulation only.** Isaac Gym-trained policies run in MuJoCo. On hardware, the first step is cheap and safe: calibrate the gyro alarm on quiet walks, which needs no falls; then carry recoveries learned in simulation over and only confirm them in a harness ([Stage L](report/notes.md#stage-l-results-resultsrealistic-searchjson-under-carry_over-fresh-seeds-read-once)).
- **Practice cost.** No real robot practises 230,400 times. The plan is to learn in simulation with randomised dynamics, then measure how few hardware trials keep the gain.
- **Delay.** Moves learned without delay hurt under a 20 ms actuation delay; learned with it they help under it. One network practised in both settings helps in both, slightly less than each specialist. Delays other than 0 and 20 ms are untested.
- **Arms.** G1 only, at one push force where the knob response already falls on only 10% of pushes; the arm network reads no arm sensors, and arms together with leg moves are untested.
- **Untested real-world effects.** Sensor delay, terrain and measured (not scripted) pushes.
- **One walker per robot.** A walker trained by someone else would show the method does not depend on these two.
- **Noticing is limited by the available corrections.** Even a policy told the condition gained little on the slippery floor. Joint moves practised on that floor help there, but they are not yet on the noticing learner's menu.
- **Hand-chosen spaces.** The recovery searches a six-number space chosen by hand; the joint moves are bounded to ±0.25 rad for 1.5 s.

Nine side studies, designed after the main results or scored on pushes already used, are not confirmatory; most are nulls or partial. [All of them, with their numbers](report/exploratory.md).

## 9. Reproduce

From the repository root with the project's Python environment active ([setup](report/reproduce.md#replay-one-published-pair-on-a-cpu)):

```bash
python replay.py               # G1; add h1 for the H1 trial
python replay.py --watch       # open the live 3D MuJoCo viewer
python -m robot.watch --robot h1 --seed 847000 --mishap force --strength 1.5 --noise 1 --estimated-contact --trigger gyro --action learned   # the final system on a published test push
python -m pytest               # fast tests
python -m pytest -m ""         # everything (about 10 min): also rebuilds every result from its saved trials and re-simulates a sample of each archive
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
