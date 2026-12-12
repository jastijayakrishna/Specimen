# Specimen: a frozen humanoid walker that learns to recover from its own falls

**Jaya Krishna J** · Independent robotics research

A pretrained walking policy is often a fixed asset: trained elsewhere, at a scale its user cannot repeat, and trusted because it is not touched. Can a humanoid keep that policy frozen and learn, only from its own simulated falls, to stop falling when pushed? The robot learns four things here, each judged by a test written down and committed before it ran: **a recovery** to use at a push alarm, **which recovery fits each push**, **new joint-level moves** no person designed, and, from its own walking, **whether it is carrying a hidden load**, adjusting its joint gains to match. Where a test failed, the failure is reported, its cause diagnosed on practice data only, and a fix tested on fresh pushes.

All runs are in MuJoCo on a laptop CPU, with the Unitree G1 and H1 LSTM walkers from `unitree_rl_gym` (trained in Isaac Gym, so every result is sim-to-sim). No demonstrations or recovery datasets are used.

| What the robot learned | Robot, setting | Fresh test pushes | Falls before | Falls after | Saved / caused | Verdict |
|---|---|---:|---:|---:|---:|---|
| A recovery (6 numbers, trial and error) | G1, exact contact | 600 | 45.8% (275) | 15.3–19.2% (92–115) | | Met; hand-written best 20.8% |
| | H1, exact contact | 600 | 42.2% (253) | 16.3–20.0% (98–120) | | Met; hand-written best 30.3% |
| The same, realistic sensing | G1, estimated contact, noise, gyro alarm | 256 | 41.4% (106) | 9.0–11.3% (23–29) | | Met; hand-written best 18.0%, tied at other forces |
| | H1, same | 256 | 73.8% (189) | 31.6–45.7% (81–117) | | Met; hand-written best 56.6% |
| Which recovery fits each push | H1, realistic | 2,048 | 31.5% (645), best single | 25.3% (518) | 219 / 92 | Met after a failed first test (needed 4× the practice) |
| New joint-level moves | H1, realistic | 512 | 29.3% (150), best recovery | 13.7% (70) | 94 / 14 | Met |
| Both, with torques clamped to the H1's rated limits (not retrained) | H1, realistic | 2,048 | 30.4% (622) | choice 25.1% (515); moves 13.9% (285) | 197 / 90; 392 / 55 | Met |
| Notice a hidden load, slippery floor or weak motor, and correct for it | G1, realistic | 2,400 | 49.3% (1,183), best single | 46.3% (1,110) | 146 / 73 | Met after an underpowered first test; it learned to sense the load only |

"Before" is the comparison each test was set against; "saved / caused" counts pushes where only one of the two fell. Every comparison replays both options from the same saved simulator state at the same alarm, and is judged by an exact McNemar or Fisher test.

[![One H1 push under realistic sensing, played three ways from the same state at the gyro alarm: doing nothing falls, the knob response falls, the knob response with learned joint moves stays up.](report/h1_moves.gif)](report/h1_moves.gif)

*One H1 push under realistic sensing, replayed three ways from the same state at the alarm. The push is the first test seed on which only the learned moves stay up; of 512 test pushes, the learned moves saved 94 that the knob response lost and lost 14 that it saved. [Older video of the G1 with exact contact](report/push_pairs.mp4), including cases where acting caused a fall.*

## How it works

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

- **Alarm.** A gyro threshold, calibrated per robot so that 3 of 60 quiet walks cross it. (A leg-odometry detector was better with exact contact and lost under sensor noise; Finding 3.)
- **Recovery.** Six numbers: how much of the felt push velocity becomes the walking command (forward, sideways), the gait clock's pace, a stiffness factor on the PD gains, how long to hold, how long to ease back. Found by Thompson sampling over practice pushes; adopted only if it beats doing nothing on 500 further pushes (Fisher's exact test). [Code](robot/self_found.py)
- **Choice and new moves.** A network trained on every recovery's practice outcome predicts which one each push needs ([`selector.py`](robot/selector.py)). Another, trained by evolution strategies, adds offsets to each leg joint's target after the alarm ([`new_moves.py`](robot/new_moves.py)).
- **Evaluation.** Fresh seeds for every test, all options replayed from the same saved state, pre-registered success rules in the [experiment log](report/notes.md).

## Findings

1. **A searched recovery halves falls on both robots without touching the walker, by stepping faster and stiffening.** The adopted recoveries run the gait clock 1.6–2.5× faster, partly walk with the push, and stiffen the joints by up to 1.9× for 1.5–3 s before easing back: like a capture-point step, they put a foot under the centre of mass sooner. Turning off one knob at a time shows the clock and the stiffness do most of the work (G1 falls 102 → 225 with either off; H1 97 → 287 without the clock, 118 without the stiffness). The hand-written baselines are single guesses held for 1 s: on the G1 a gait clock ×2, stiffness ×1.5 and half the felt velocity as command; on the H1 a clock ×1.5 with the felt velocity as command. A linear REINFORCE residual with the same 2,000 binary outcomes did no better (G1 126 / 123 / 156, H1 137 / 150 / 98 of 600), but REINFORCE is high-variance with a binary reward, so this is a weak baseline. [Ablation and baselines](report/claim.md)
2. **The detector transfers across bodies; the recovery does not.** The same detector worked on the H1 after recalibrating its threshold, but the G1's best recovery raised H1 falls from 190 to 236. Each body needs its own search. [Cross-body test](report/notes.md)
3. **Negative: under realistic sensing, the velocity detector loses to a plain gyro threshold.** With exact foot forces it beats the gyro (G1 102 vs 128 falls, H1 97 vs 147). With estimated contact and the policy's training noise, a pre-registered validation missed its target, and a paired four-condition study found the gyro better (G1 32 vs 71, H1 78 vs 120 of 256). Noise delays the H1 velocity alarm from 60 to 360 ms. [Validation](report/validation.md#results) · [Sensor study](report/sensor-factorial.md)
4. **With the gyro alarm, the search still works under realistic sensing, and it can stay in the easy simulator.** All six searches adopted a recovery, and each had fewer test falls than the hand-written one at the test force. At two other forces the G1's searched recoveries only tie its hand-written one; the H1's stay ahead. Recoveries found with exact sensing and merely confirmed under realistic sensing were all adopted, at 135–179 falls each against 437–634 for a new search. [Results](report/realistic-search.md) · [Protocol](report/notes.md#stage-k-results-resultsrealistic-searchjson-fresh-seeds-read-once)
5. **Learned joint-level moves halve the H1's remaining falls, by crouching and widening its stance.** A 16-unit network reads joint angles and speeds, IMU and felt velocity and adds up to ±0.25 rad to each leg joint's target for 1.5 s after the alarm, on top of the best recovery. Evolution strategies trained it from 800 practice push scenarios: 80 generations × 48 candidates × 60 pushes, **230,400 simulated recoveries**. On 512 fresh pushes, falls went from 150 to 70 (p 1 × 10⁻¹⁵). Its moves bend both knees about 0.1 rad and roll both hips outward, which lowers the pelvis about 5 cm and widens the stance about 14 cm over the 1.5 s, a lower centre of mass over a wider base. [Results](report/notes.md#stage-p-results-resultsnew-movesjson-fresh-seeds-read-once) · [Hardware check](report/notes.md#hardware-check-of-the-h1-recoveries-inspect_movespy-resultsinspect-movesjson-exploratory)
6. **With enough practice, the robot learns which recovery fits each push, but it also causes falls.** Trained on 2,000 practice pushes, the choice was not significantly better than the best single recovery (139 vs 151 of 512, p 0.20); the same learner on 8,000 cut falls on 2,048 fresh pushes from 645 to 518 (p 4 × 10⁻¹³), using six of the eight recoveries. It also fell on 92 pushes the single recovery survived. 65 of those falls came while its chosen recovery was running and 27 after control returned to the walker, while only 9 of the 219 falls it prevented had come after the single recovery's hand-back. Hand-back is over-represented: the walker's LSTM memory, formed while its command and gait clock were overridden, may be out of step when control returns. That is untested. [Results](report/notes.md#stage-n2-results-resultsselector-n2json-fresh-seeds-read-once)
7. **The robot notices a hidden load from its own walking and corrects for it; it does not notice a slippery floor or a weak knee.** On the G1 each episode hides a 12 kg load or not, a slippery floor or not, and a weakened knee motor or not. After 1 s of walking, a learned choice of joint-gain correction and recovery cut falls against the best single choice from 1,183 to 1,110 of 2,400 fresh episodes (p 9 × 10⁻⁷), as well as a policy told the hidden condition (1,115). It raised its gains more when loaded on 1,244 of 1,249 loaded episodes and less on 1,150 of 1,151 unloaded ones, and all its gain came from not over-stiffening when unloaded. None of its corrections helps on a slippery floor or with a weak knee, and it did not try them. The first test, 600 episodes, was too small (267 vs 281, p 0.15); the 4× rerun was pre-registered. [Results](report/notes.md#stage-o2-results-resultsnotice-o2json-fresh-seeds-read-once)

## Why keep the walker frozen

- **It is the asset one is given.** Only the exported policy exists here; its training environment, reward and scale belong to Isaac Gym. A lab running a vendor's or a certified controller is in the same position.
- **Normal walking is untouched by construction.** The add-on acts only after an alarm; retraining changes every step of every walk.
- **It carries across bodies in part.** The detector transferred from the G1 to the H1 (Finding 2).

## Prior work

None of the parts is new. What this project adds is putting them together on one frozen walker under pre-registered, paired tests, and reporting what failed.

- Push recovery by stepping (capture point, Pratt et al., 2006) and learned whole-body recovery (Yang et al., 2018).
- Learned corrections on top of a fixed controller: residual policy learning (Silver et al., 2018; Johannink et al., 2019).
- Fall prediction (Kalyanakrishnan and Goswami, 2011).
- Walkers made robust by training with pushes and randomised dynamics (Rudin et al., 2022, the source of these policies), and adapting to hidden changes from recent sensing (rapid motor adaptation, Kumar et al., 2021).
- Evolution strategies (Salimans et al., 2017).

## Limits, and what I would do on a real robot

- **Motor limits.** The MuJoCo model clamps no torque, and after a hard push every option asks for about twice the H1's rated torque. With torques clamped to the URDF limits, the choice and the joint moves still held on 2,048 fresh pushes ([Stage R](report/notes.md#stage-r-results-resultslimitsjson-fresh-seeds-read-once)). Joint speeds exceed the URDF velocity limits about 2× even in quiet walking, and are not enforced.
- **Simulation only, sim-to-sim.** Isaac Gym-trained policies run in MuJoCo; the realistic setting adds only estimated contact, the policies' training noise and finite forces. On hardware, the first step is cheap and safe: calibrate the gyro alarm on quiet walks, which needs no falls. Then carry the recoveries learned in simulation over and only confirm them on the robot in a harness. In simulation that cost about 150 falls per response, against 437–634 to search afresh ([Stage L](report/notes.md#stage-l-results-resultsrealistic-searchjson-under-carry_over-fresh-seeds-read-once)).
- **Practice cost.** The joint moves used 230,400 simulated recoveries. They reached 60% of their validation gain after 28,800 and 94% after 115,200; no real robot practises that much. The plan is to learn in simulation with randomised dynamics, then measure how few hardware trials keep the gain.
- **Scripted disturbances, one walker per robot.** Pushes are 200 ms forces or velocity kicks on flat ground. Next: measured pushes from an instrumented stick, terrain, and a second walker.
- **Noticing hidden changes is limited by the available corrections.** Even a policy told the condition gained little. Next: joint moves that read the walk before the push.
- Findings 1–4 search a six-number space chosen by hand. The figure above uses exact simulated foot contact; Finding 4 is its realistic-sensing counterpart.

## Exploratory follow-ups

Nine side studies were designed after the main results or scored on pushes already used, so none is confirmatory: sensor fusion, a gate for when not to act, sideways recovery, hindsight headroom, frame and payload adaptation, unannounced changes, speed transfer and a hardware check. Most are nulls or partial; [all of them, with their numbers](report/exploratory.md).

## Run one replay

From the repository root with the project's Python environment active ([setup](report/reproduce.md#replay-one-published-pair-on-a-cpu)):

```bash
python replay.py               # G1; add h1 for the H1 trial
python replay.py --watch       # open the live 3D MuJoCo viewer
python -m robot.watch --robot g1 --mishap force --trigger gyro --action self_found_0
```

Each replay checks the alarm timing and both outcomes against the published trial. `python report/rebuild_recovery_figure.py` rebuilds the figure from the [1,200 bundled test cases](results/humanoid_recovery_trials.csv) and checks it against the saved summary, with no simulator needed. [Full setup and run commands](report/reproduce.md)

| Path | Contents |
|---|---|
| [`robot/`](robot/) | Simulator, detector, intervention and search code |
| [`results/`](results/) | Saved outcomes and trial data |
| [`report/`](report/) | Write-ups, figures, video and experiment log |
| [`tests/`](tests/) | Tests |
